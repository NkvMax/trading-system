from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import numpy as np
import pandas as pd
from pytorch_forecasting import TimeSeriesDataSet


def _add_extra_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute additional features for the dataset:
    - log_return: logarithmic return of 'Close' price, only using past data (.shift(1))
    """
    df = df.copy()
    # Fair log_return: current close / last close
    df["log_return"] = np.log(df["Close"] / df["Close"].shift(1)).fillna(0.0)
    return df


def make_dataset(
    path: Union[str, Path],
    encoder_length: int,
    horizon: int,
    phase: str | None = None,
    split: str = "all",  # "all", "train", "test"
    test_size: float = 0.2,  # Fraction for test split if needed
    asset_id: str = None,  # Explicitly set asset_id (to avoid collisions)
) -> TimeSeriesDataSet:
    """
    Build a TimeSeriesDataSet for TFT training/testing:
    1. Load raw data from Feather or Parquet.
    2. Filter by market phase if provided.
    3. Sort by time and add time_idx & asset_id (can override).
    4. Add extra features (log_return).
    5. Optional: Split data into train/test.
    6. Instantiate TimeSeriesDataSet with appropriate fields.
    7. Attach the processed dataframe for inspection.
    """
    path = Path(path)
    df = pd.read_feather(path) if path.suffix == ".feather" else pd.read_parquet(path)
    if phase is not None and "phase" in df.columns:
        df = df[df["phase"] == phase]
        if df.empty:
            raise ValueError(f"No data for phase '{phase}' in {path.name}")
    df = df.sort_values("time").reset_index(drop=True)
    df["time_idx"] = np.arange(len(df))

    # Reliable asset_id by argument, or by stem, but not only by file name
    if asset_id is not None:
        df["asset_id"] = asset_id
    else:
        # For example, ETH-USD_bull_strong_fixed
        asset_str = path.stem.split("_")[0]
        df["asset_id"] = asset_str

    df = _add_extra_features(df)

    # Split train/test if required
    if split in ("train", "test"):
        n = len(df)
        idx = int((1 - test_size) * n)
        if split == "train":
            df = df.iloc[:idx].copy()
        else:
            df = df.iloc[idx:].copy()

    ts_dataset = TimeSeriesDataSet(
        df,
        time_idx="time_idx",
        target="Close",
        group_ids=["asset_id"],
        max_encoder_length=encoder_length,
        max_prediction_length=horizon,
        static_categoricals=["asset_id"],
        time_varying_known_reals=["time_idx", "log_return"],
        time_varying_unknown_reals=["Close", "Volume"],
        add_relative_time_idx=True,
        add_target_scales=True,
        allow_missing_timesteps=True,
    )

    ts_dataset.dataframe = df.copy()

    return ts_dataset


# To be completely fair: a function that returns train/test objects
def make_train_test_datasets(
    path: Union[str, Path],
    encoder_length: int,
    horizon: int,
    phase: str | None = None,
    test_size: float = 0.2,
    asset_id: str = None,
) -> Tuple[TimeSeriesDataSet, TimeSeriesDataSet]:
    """
    Quickly get fair train and test TimeSeriesDataSet.
    """
    train_ds = make_dataset(
        path,
        encoder_length=encoder_length,
        horizon=horizon,
        phase=phase,
        split="train",
        test_size=test_size,
        asset_id=asset_id,
    )
    test_ds = make_dataset(
        path,
        encoder_length=encoder_length,
        horizon=horizon,
        phase=phase,
        split="test",
        test_size=test_size,
        asset_id=asset_id,
    )
    return train_ds, test_ds
