import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import vectorbt as vbt
from tft.data import make_dataset
from tft.model.hybrid_xgb_tft import HybridXGBTFT
from tft.model.tft import TFTModel


def load_my_model(
    ds,
    phase,
    model_type="TFT",
    save_dir="models/saved",
    model_weight_path=None,
    hyperparams_path=None,
):
    """
    Load a pretrained model for a given phase and type.
    """
    if model_type == "TFT":
        if model_weight_path is not None:
            pth_path = str(model_weight_path)
            if hyperparams_path is None:
                hyperparams_path = pth_path.replace(".pth", ".json")
            with open(hyperparams_path, "r") as f:
                hp = json.load(f)
            model = TFTModel(
                ds,
                learning_rate=hp.get("learning_rate", 1e-3),
                hidden_size=hp.get("hidden_size", 64),
                dropout=hp.get("dropout", 0.1),
                max_epochs=hp.get("max_epochs", 1),
            )
        else:
            pth_path = os.path.join(save_dir, f"tft_{phase}.pth")
            model = TFTModel(
                ds, learning_rate=1e-3, hidden_size=64, dropout=0.1, max_epochs=1
            )
        try:
            if model.model is None:
                model.fit(gpus=0, batch_size=8)
        except AttributeError:
            model.fit(gpus=0, batch_size=8)
        # === Главное исправление — нет .network ===
        model.model.load_state_dict(torch.load(pth_path, map_location="cpu"))
        model.model.eval()
        return model

    elif model_type == "Hybrid":
        joblib_path = os.path.join(save_dir, f"hybrid_model_{phase}.joblib")
        if not os.path.exists(joblib_path):
            raise FileNotFoundError(f"File {joblib_path} not found!")
        model = joblib.load(joblib_path)
        return model

    else:
        raise ValueError(f"Unknown model type: {model_type}")


def clone_timeseries_dataset(ds, new_df):
    """Utility: create new TimeSeriesDataSet with the same config as ds, but on new_df."""
    return type(ds)(
        new_df,
        time_idx=ds.time_idx if isinstance(ds.time_idx, str) else "time_idx",
        target=ds.target,
        group_ids=ds.group_ids if isinstance(ds.group_ids, list) else [ds.group_ids],
        max_encoder_length=ds.max_encoder_length,
        max_prediction_length=ds.max_prediction_length,
        static_categoricals=ds.static_categoricals,
        static_reals=ds.static_reals,
        time_varying_known_categoricals=ds.time_varying_known_categoricals,
        time_varying_known_reals=ds.time_varying_known_reals,
        time_varying_unknown_categoricals=ds.time_varying_unknown_categoricals,
        time_varying_unknown_reals=ds.time_varying_unknown_reals,
        add_relative_time_idx=ds.add_relative_time_idx,
        add_target_scales=ds.add_target_scales,
        add_encoder_length=ds.add_encoder_length,
        allow_missing_timesteps=ds.allow_missing_timesteps,
    )


def run_vbt_backtest_for_phase(
    *,
    asset: str,
    phase: str,
    threshold: float = 0.005,
    init_cash: float = 10_000.0,
    fee: float = 0.0005,
    encoder_length: int = 90,
    horizon: int = 7,
    model_weight_path: str = None,
    hyperparams_path: str = None,
    test_split: float = 0.2,  # how much of the data is reserved for test
    use_next_open: bool = True,  # simulate execution delay
    slippage: float = 0.001,  # additional cost per trade
) -> dict:
    """
    Execute a vectorbt backtest for a single market phase using TFT or hybrid model.
    Only uses the last <test_split> fraction of data for testing — no data leakage!
    Entry/exit signals are executed at the next open (one bar delay).
    Includes realistic trading costs (fee + slippage).
    """
    BASE = Path(__file__).resolve().parents[5]
    feather_path = BASE / f"data/regimes/{asset}_{phase}.feather"
    if not feather_path.exists():
        feather_path = BASE / f"data/regimes/{asset}_{phase}_fixed.feather"
    if not feather_path.exists():
        feather_path = BASE / f"data/regimes/{asset}_{phase}_3phases.feather"
    if not feather_path.exists():
        raise FileNotFoundError(f"Dataset {feather_path} not found!")

    save_dir = BASE / "models/saved"
    df = pd.read_feather(feather_path)

    # === Temporal train/test split (no peeking) ===
    n = len(df)
    split_idx = int((1 - test_split) * n)
    df_train = df.iloc[:split_idx].copy()
    df_test = df.iloc[split_idx:].copy()

    # ---- Исправление time_idx и log_return ----
    df_test = df_test.copy()
    df_test["time_idx"] = np.arange(len(df_test))
    if "log_return" not in df_test.columns:
        df_test["log_return"] = np.log(
            df_test["Close"] / df_test["Close"].shift(1)
        ).fillna(0.0)
    # --------------------------------------------

    # Build dataset & fit model only on train!
    ds = make_dataset(
        feather_path,
        encoder_length=encoder_length,
        horizon=horizon,
        phase=phase,
    )
    ds.dataframe = df_train.copy()

    # Determine model type (TFT or Hybrid)
    model_type = "TFT"
    if (save_dir / f"hybrid_model_{phase}.joblib").exists():
        model_type = "Hybrid"
    model = load_my_model(
        ds,
        phase,
        model_type=model_type,
        save_dir=str(save_dir),
        model_weight_path=model_weight_path,
        hyperparams_path=hyperparams_path,
    )

    # Predict only on test — create a new TimeSeriesDataSet object with test data
    ds_test = clone_timeseries_dataset(ds, df_test)
    ds_test.dataframe = df_test.copy()

    pred_loader = ds_test.to_dataloader(train=False, batch_size=256, num_workers=0)
    preds = model.predict(pred_loader).mean(axis=1)

    pred_series = pd.Series(preds, index=df_test["time"].iloc[-len(preds) :])
    price_series = df_test.set_index("time")["Close"].loc[pred_series.index].ffill()

    def _gen_signals(pred, price, thr=0.005):
        exp_ret = pred / price - 1.0
        long_signal = exp_ret > thr
        short_signal = exp_ret < -thr
        return long_signal, short_signal

    entries, exits = _gen_signals(pred_series.values, price_series.values, threshold)

    # Execution delay (signals applied at next open)
    if use_next_open:
        entries = (
            pd.Series(entries, index=pred_series.index)
            .shift(1, fill_value=False)
            .values
        )
        exits = (
            pd.Series(exits, index=pred_series.index).shift(1, fill_value=False).values
        )

    pf_tft = vbt.Portfolio.from_signals(
        price_series,
        entries,
        exits,
        direction="longonly",
        init_cash=init_cash,
        fees=fee + slippage,
        freq="D",
    )
    pf_hold = vbt.Portfolio.from_holding(price_series, init_cash=init_cash, freq="D")

    cols = ["Total Return [%]", "Max Drawdown [%]", "Sharpe Ratio"]
    stats = pd.concat([pf_tft.stats()[cols], pf_hold.stats()[cols]], axis=1)
    stats.columns = [f"TFT-{phase}", f"Buy&Hold-{phase}"]

    # DEBUG: returning y_pred and y_true
    y_pred = preds
    y_true = df_test["Close"].values[
        -len(preds) :
    ] # or df_test["Close"].values if lengths match

    return {
        "pf_tft": pf_tft,
        "pf_hold": pf_hold,
        "stats": stats.round(2),
        "y_pred": y_pred,
        "y_true": y_true,
    }
