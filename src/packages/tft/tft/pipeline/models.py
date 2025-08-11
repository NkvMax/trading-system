from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from tqdm.auto import tqdm
from xgboost import XGBClassifier, XGBRegressor
from xgboost.callback import TrainingCallback

from .strategy import (
    apply_calibration_cls,
    apply_calibration_reg,
    calibrate_cls_prob_to_er,
    calibrate_reg,
)


class TqdmCallback(TrainingCallback):
    def __init__(self, total: int, desc: str = "XGB", enabled: bool = True):
        self.total = total
        self.desc = desc
        self.enabled = enabled
        self.pbar = None

    def before_training(self, model):
        if self.enabled:
            self.pbar = tqdm(total=self.total, desc=self.desc, leave=False)
        return model

    def after_iteration(self, model, epoch: int, evals_log: dict):
        if self.enabled and self.pbar is not None:
            self.pbar.update(1)
            try:
                ds = next(iter(evals_log))
                met = next(iter(evals_log[ds]))
                val = evals_log[ds][met][-1]
                self.pbar.set_postfix_str(f"{ds}-{met}:{val:.5f}")
            except Exception:
                pass
        return False

    def after_training(self, model):
        if self.enabled and self.pbar is not None:
            self.pbar.close()
        return model


# base params

XGB_BASE_REG = dict(
    n_estimators=1200,
    learning_rate=0.03,
    max_depth=4,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_alpha=0.0,
    reg_lambda=1.0,
    tree_method="hist",
    predictor="cpu_predictor",
    random_state=42,
    n_jobs=1,
    verbosity=0,
)
XGB_BASE_CLS = dict(
    n_estimators=1000,
    learning_rate=0.03,
    max_depth=4,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_alpha=0.0,
    reg_lambda=1.0,
    tree_method="hist",
    predictor="cpu_predictor",
    random_state=42,
    n_jobs=1,
    verbosity=0,
    objective="binary:logistic",
)


def _safe_fit_xgb(
    model, X_tr, y_tr, X_va, y_va, total_n, show_progress, desc, maximize
):
    callbacks = []
    try:
        from xgboost.callback import EarlyStopping

        callbacks.append(EarlyStopping(rounds=200, save_best=True, maximize=maximize))
    except Exception:
        pass
    callbacks.append(TqdmCallback(total=int(total_n), desc=desc, enabled=show_progress))
    # try callbacks (xgb>=2)
    try:
        model.fit(
            X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False, callbacks=callbacks
        )
        return model
    except TypeError:
        pass
    # try early_stopping_rounds (xgb<=1)
    try:
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            verbose=False,
            early_stopping_rounds=200,
        )
        return model
    except TypeError:
        pass
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return model


# registry


class NotImplementedModel(Exception): ...


def suggest_xgb_params(trial, task: str) -> Dict:
    if task == "reg":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 600, 2500, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 2.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 5.0),
            "gamma": trial.suggest_float("gamma", 0.0, 4.0),
        }
    return {
        "n_estimators": trial.suggest_int("n_estimators", 600, 2000, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 7),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 2.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 5.0),
        "gamma": trial.suggest_float("gamma", 0.0, 4.0),
    }


def fit_xgb(
    task: str,
    X_tr,
    y_tr,
    X_va,
    y_va,
    params,
    show_progress=True,
    desc="XGB",
    calib_method="isotonic",
):
    if task == "reg":
        mdl = XGBRegressor(**{**XGB_BASE_REG, **params})
        try:
            mdl.set_params(eval_metric="mae")
        except Exception:
            pass
        mdl = _safe_fit_xgb(
            mdl,
            X_tr,
            y_tr,
            X_va,
            y_va,
            params.get("n_estimators", 1000),
            show_progress,
            desc,
            maximize=False,
        )
        return mdl
    # cls
    base = XGBClassifier(**{**XGB_BASE_CLS, **params})
    try:
        base.set_params(eval_metric="logloss")
    except Exception:
        pass
    base = _safe_fit_xgb(
        base,
        X_tr,
        y_tr,
        X_va,
        y_va,
        params.get("n_estimators", 1000),
        show_progress,
        desc,
        maximize=True,
    )
    if calib_method in ("isotonic", "sigmoid"):
        calib = CalibratedClassifierCV(base, method=calib_method, cv="prefit")
        calib.fit(X_va, y_va)
        return calib
    return base


def predict_to_er(
    task: str, model, X_va, y_va_reg, times_va, clip_q: float, beta_cap: float
):
    """Return (er_series, calib_info_dict)."""
    from .strategy import agg_by_day

    if task == "reg":
        yhat = model.predict(X_va)
        calib = calibrate_reg(yhat, y_va_reg, beta_cap=beta_cap, clip_q=clip_q)
        yhat_adj = apply_calibration_reg(yhat, calib)
        er_val = agg_by_day(times_va, np.exp(yhat_adj) - 1.0, how="mean")
        return er_val, dict(task="reg", reg=calib)
    else:
        p = model.predict_proba(X_va)[:, 1]
        cmap = calibrate_cls_prob_to_er(p, y_va_reg, clip_q=clip_q)
        er_val = agg_by_day(
            times_va, np.exp(apply_calibration_cls(p, cmap)) - 1.0, how="mean"
        )
        return er_val, dict(task="cls", cls_map=cmap, method="isotonic")


# placeholders for future models


def get_model(name: str):
    if name == "xgb_model":
        return dict(
            suggest_params=suggest_xgb_params,
            fit=fit_xgb,
            predict_to_er=predict_to_er,
        )
    if name in ("tft_model", "tft_inverted_model", "hybrid_xgb_tft_model"):
        raise NotImplementedModel(f"Model '{name}' is not implemented yet")
    raise KeyError(f"Unknown model '{name}'")
