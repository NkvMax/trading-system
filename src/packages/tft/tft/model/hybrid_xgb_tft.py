import numpy as np
import pandas as pd
import xgboost as xgb
from pytorch_forecasting import TimeSeriesDataSet

from .tft import TFTModel


def create_windowed_dataset(df, features, target, encoder_length, horizon):
    X, y = [], []
    for i in range(len(df) - encoder_length - horizon + 1):
        X_window = df[features].iloc[i : i + encoder_length].values.flatten()
        y_window = (
            df[target].iloc[i + encoder_length : i + encoder_length + horizon].values
        )
        X.append(X_window)
        y.append(y_window)
    return np.array(X), np.array(y)


class HybridXGBTFT:
    def __init__(
        self,
        dataset: TimeSeriesDataSet,
        *,
        xgb_ratio: float = 0.7,
        xgb_params: dict | None = None,
        tft_params: dict | None = None,
        learning_rate: float = 1e-3,
        hidden_size: int = 64,
        dropout: float = 0.1,
        max_epochs: int = 30,
    ):
        self.dataset = dataset
        self.xgb_ratio = xgb_ratio
        self.xgb_params = xgb_params or {}
        self.tft_params = tft_params or {}
        self.learning_rate = learning_rate
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.max_epochs = max_epochs
        self.xgb_model: xgb.XGBRegressor | None = None
        self.tft_model: TFTModel | None = None
        self.features: list[str] = []

    @staticmethod
    def _raw_df(ds: TimeSeriesDataSet) -> pd.DataFrame:
        if hasattr(ds, "dataframe"):
            return ds.dataframe.copy()
        if isinstance(getattr(ds, "data", None), pd.DataFrame):
            return ds.data.copy()
        raise RuntimeError("Unable to extract source DataFrame from TimeSeriesDataSet.")

    def fit(
        self,
        encoder_length: int,
        horizon: int,
        gpus: int = 0,
        batch_size: int = 64,
        val_size: float = 0.2,
    ):
        """
        1. Split data into train/val (по времени!).
        2. Train XGB only on train, TFT only on train, validate на val.
        """
        df = self._raw_df(self.dataset)
        exclude = {"Close", "time", "phase", "phase_3", "time_idx", "asset_id"}
        self.features = [c for c in df.columns if c not in exclude]

        n = len(df)
        n_train = int((1 - val_size) * n)
        df_train = df.iloc[:n_train].copy()
        df_val = df.iloc[n_train:].copy()

        # Normalize target for XGB
        target_mean = df_train["Close"].mean()
        target_std = df_train["Close"].std()
        df_train["Close_norm"] = (df_train["Close"] - target_mean) / target_std

        # XGB windows (train only!)
        X_train, y_train = create_windowed_dataset(
            df_train, self.features, "Close_norm", encoder_length, horizon
        )
        self.xgb_model = xgb.XGBRegressor(**self.xgb_params)
        self.xgb_model.fit(X_train, y_train)

        # Generate XGB predictions for train set only (TFT stage)
        xgb_preds = self.xgb_model.predict(X_train)
        start_idx = encoder_length
        stop_idx = encoder_length + len(xgb_preds)
        df_tft_train = df_train.iloc[start_idx:stop_idx].copy().reset_index(drop=True)
        df_tft_train["time_idx"] = np.arange(len(df_tft_train))
        for h in range(horizon):
            df_tft_train[f"xgb_pred_{h}"] = xgb_preds[:, h]
        time_varying_known_reals = ["time_idx"] + [
            f"xgb_pred_{h}" for h in range(horizon)
        ]
        hybrid_ds_train = TimeSeriesDataSet(
            df_tft_train,
            time_idx="time_idx",
            target="Close",
            group_ids=["asset_id"],
            max_encoder_length=encoder_length,
            max_prediction_length=horizon,
            static_categoricals=["asset_id"],
            time_varying_known_reals=time_varying_known_reals,
            time_varying_unknown_reals=["Close", "Volume"],
            add_relative_time_idx=True,
            add_target_scales=True,
            allow_missing_timesteps=True,
        )
        hybrid_ds_train.dataframe = df_tft_train.copy()

        # Optional: for val/test — same pipeline, but without training
        self.tft_model = TFTModel(
            hybrid_ds_train,
            learning_rate=self.learning_rate,
            hidden_size=self.hidden_size,
            dropout=self.dropout,
            max_epochs=self.max_epochs,
            **self.tft_params,
        )
        self.tft_model.fit(gpus=gpus, batch_size=batch_size)
        self.dataset = hybrid_ds_train
        return self

    def predict(self, dataset: TimeSeriesDataSet | None = None, **tft_kwargs):
        ds = dataset or self.dataset
        if not hasattr(ds, "dataframe"):
            raise RuntimeError("Dataset must have .dataframe attribute.")
        tft_pred = self.tft_model.predict(ds, **tft_kwargs)
        if hasattr(tft_pred, "detach"):
            tft_pred = tft_pred.detach().cpu().numpy()
        if tft_pred.ndim == 3 and tft_pred.shape[2] == 1:
            tft_pred = tft_pred.squeeze(-1)
        df_pred = self._raw_df(ds)
        encoder_length = self.dataset.max_encoder_length
        horizon = self.dataset.max_prediction_length
        X, _ = create_windowed_dataset(
            df_pred, self.features, "Close", encoder_length, horizon
        )
        xgb_pred = self.xgb_model.predict(X)
        if xgb_pred.shape != tft_pred.shape:
            raise RuntimeError("xgb_pred and tft_pred shapes do not match!")
        result = self.xgb_ratio * xgb_pred + (1.0 - self.xgb_ratio) * tft_pred
        return result
