from pathlib import Path
import pandas as pd
import typer
from tft.config import TrainParams, XGBParams, YAMLConfig
from tft.model.hybrid_xgb_tft import HybridXGBTFT
from tft.utils import ensure_dir

app = typer.Typer()


@app.command()
def train_xgb_tft(
    asset: str = typer.Argument(...),
    phase: str | None = typer.Option(None),
    val_size: float = typer.Option(0.2, help="Fraction of validation set"),
):
    """
    CLI command to train the Hybrid XGBoost + TFT model with train/val split:
    1. Load data, split by time.
    2. Train XGB and TFT only on train set.
    """
    tp = TrainParams(asset=asset, phase=phase)
    xp = XGBParams(asset=asset, phase=phase)
    cfg = YAMLConfig.load(asset)
    df = pd.read_feather(Path(tp.asset + ".feather").parent / f"{asset}.feather")
    from pytorch_forecasting import TimeSeriesDataSet

    ds = TimeSeriesDataSet.from_dataset(
        df,
        time_idx="time_idx",
        target="Close",
        group_ids=["asset_id"],
        max_encoder_length=tp.encoder_length,
        max_prediction_length=tp.horizon,
        static_categoricals=["asset_id"],
        time_varying_known_reals=["time_idx"],
        time_varying_unknown_reals=["Close", "Volume"],
        add_relative_time_idx=True,
        add_target_scales=True,
        allow_missing_timesteps=True,
    )
    hy = HybridXGBTFT(
        ds,
        xgb_params=cfg.raw.get("xgb_params", xp.params),
        tft_params=cfg.raw.get("tft_params", {}),
    )
    hy.fit(
        encoder_length=tp.encoder_length,
        horizon=tp.horizon,
        gpus=tp.gpus,
        batch_size=tp.batch_size,
        val_size=val_size,
    )
    ensure_dir(xp.model_path().parent)
    hy.xgb_model.save_model(str(xp.model_path()))
    typer.echo(f"Saved XGB ->{xp.model_path()}")


if __name__ == "__main__":
    app()
