from pathlib import Path
import typer
from tft.config import TrainParams, YAMLConfig
from tft.data import make_dataset
from tft.model.inverted_tft import InvertedTFT
from tft.utils import ensure_dir
import numpy as np

app = typer.Typer()


@app.command()
def train_inverted_tft(
    asset: str = typer.Argument(...),
    phase: str | None = typer.Option(None),
    epochs: int = typer.Option(30),
    gpu: bool = typer.Option(False),
    val_size: float = typer.Option(0.1, help="Validation split fraction"),
):
    """
    CLI command to train an Inverted TFT model **with proper data splitting**:
    - Only train split is inverted, to avoid data leakage.
    """
    tp = TrainParams(asset=asset, phase=phase, epochs=epochs, gpus=int(gpu))
    full_ds = make_dataset(
        Path(tp.asset + ".feather").parent / f"{asset}.feather",
        encoder_length=tp.encoder_length,
        horizon=tp.horizon,
        phase=phase,
    )

    # Split dataset into train/validation (temporal split)
    n = len(full_ds.dataframe)
    n_train = int((1 - val_size) * n)
    df_train = full_ds.dataframe.iloc[:n_train].copy()
    df_val = full_ds.dataframe.iloc[n_train:].copy()

    # INVERT only the train target (no leakage!) 
    target_col = full_ds.target
    df_train[target_col] = -df_train[target_col]

    # (Optional) Rebuild log_return with .shift(1) to avoid peeking ahead
    if "log_return" in df_train.columns:
        df_train["log_return"] = (
            df_train["Close"].shift(1).apply(np.log)
            - df_train["Close"].shift(1).apply(np.log)
        ).fillna(0.0)
    if "log_return" in df_val.columns:
        df_val["log_return"] = (
            df_val["Close"].shift(1).apply(np.log)
            - df_val["Close"].shift(1).apply(np.log)
        ).fillna(0.0)

    # Build two datasets same parameters as original
    train_ds = full_ds.new_from_dataframe(df_train)
    val_ds = full_ds.new_from_dataframe(df_val)

    inv = InvertedTFT(
        train_ds,
        learning_rate=tp.learning_rate,
        hidden_size=tp.hidden_size,
        dropout=tp.dropout,
        max_epochs=tp.epochs,
    )
    inv.fit(
        gpus=tp.gpus,
        batch_size=tp.batch_size,
        val_dataloader=val_ds.to_dataloader(train=False),
    )
    path = tp.model_path().with_name(tp.model_path().stem + "_inv.ckpt")
    ensure_dir(path.parent)
    inv.inner.trainer.save_checkpoint(str(path))
    typer.echo(f"Saved Inverted TFT -> {path}")


if __name__ == "__main__":
    app()
