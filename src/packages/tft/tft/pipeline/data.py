from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import resolve_phase_file


@dataclass
class DataBundle:
    df: pd.DataFrame
    df_train: pd.DataFrame
    df_val: pd.DataFrame
    df_test: pd.DataFrame
    features: list[str]
    masks: dict[str, pd.Series]
    phase_name: str
    phase_path: Path


def forward_sum(s: pd.Series, H: int) -> pd.Series:
    return s.shift(-1) if H <= 1 else s.rolling(H).sum().shift(-(H - 1))


def load_data(
    project_root: Path,
    asset: str,
    phase_hint: str,
    horizon: int,
    split: tuple[float, float, float],
) -> DataBundle:
    regimes_dir = project_root / "data" / "regimes"
    phase_path = resolve_phase_file(asset, phase_hint, regimes_dir)
    phase_name = phase_path.stem.replace(f"{asset}_", "")

    df = pd.read_feather(phase_path).copy()
    if not np.issubdtype(df["time"].dtype, np.datetime64):
        df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)
    df["log_return"] = np.log(df["Close"] / df["Close"].shift(1)).fillna(0.0)
    df["target"] = forward_sum(df["log_return"], horizon)
    df["label"] = (df["target"] > 0).astype(int)

    n = len(df)
    n_tr = int(n * split[0])
    n_va = int(n * split[1])
    df_train = df.iloc[:n_tr].copy()
    df_val = df.iloc[n_tr : n_tr + n_va].copy()
    df_test = df.iloc[n_tr + n_va :].copy()

    exclude = {"target", "true_h", "time_idx", "phase", "asset_id", "label"}
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    features = [
        c for c in num_cols if c not in exclude and df_train[c].nunique(dropna=True) > 1
    ]

    masks = {
        "tr": df_train["target"].notna(),
        "va": df_val["target"].notna(),
        "te": df_test["target"].notna(),
    }
    print(f"[FEATS] {len(features)} cols")
    return DataBundle(
        df, df_train, df_val, df_test, features, masks, phase_name, phase_path
    )
