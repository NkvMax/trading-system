from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import numpy as np
import pandas as pd
import xgboost as xgb


@dataclass
class XGBMeta:
    feature_names: list[str]
    horizon: int
    alpha: float
    beta: float
    thr_open: float
    thr_close: float


class XGBReturnModel:
    """Wrapper over XGBRegressor + metadata (calibration and input thresholds)."""

    def __init__(self, booster: xgb.XGBRegressor, meta: XGBMeta):
        self.model = booster
        self.meta = meta

    # API
    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path))
        meta_path = path.with_name(path.stem + "_meta.json")
        meta_path.write_text(json.dumps(asdict(self.meta), indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> "XGBReturnModel":
        path = Path(path)
        booster = xgb.XGBRegressor()
        booster.load_model(str(path))
        meta = json.loads(path.with_name(path.stem + "_meta.json").read_text())
        return cls(booster, XGBMeta(**meta))
