from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import vectorbt as vbt
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from tqdm.auto import tqdm

from .config import Defaults, find_project_root, make_run_dirs, save_json
from .data import load_data
from .models import get_model
from .strategy import (
    Policy,
    agg_by_day,
    make_policy,
    max_dd_from_pf,
    portfolio_from_policy,
    sharpe_from_returns,
)

# objective


def make_objective(
    task: str,
    data,
    model_api,
    horizon: int,
    n_splits: int,
    purge_steps: int,
    optuna_jobs: int,
    beta_cap: float = 3.0,
    clip_q: float = 0.995,
    min_trades: int = 3,
    max_trades: int = 60,
):
    def make_folds(df_tv: pd.DataFrame, n_splits: int):
        n = len(df_tv)
        split_points = np.linspace(int(n * 0.4), n - 1, n_splits + 1, dtype=int)
        folds = []
        for i in range(n_splits):
            val_start = split_points[i]
            val_end = split_points[i + 1]
            tr_end = max(val_start - purge_steps, 1)
            train_idx = np.arange(0, tr_end)
            val_idx = np.arange(val_start, val_end)
            if len(train_idx) > 100 and len(val_idx) > 30:
                folds.append((train_idx, val_idx))
        return folds

    df_tv = pd.concat([data.df_train, data.df_val], ignore_index=True)
    mask_tv = df_tv["target"].notna()
    X_all = df_tv.loc[mask_tv, data.features].values
    y_all_reg = df_tv.loc[mask_tv, "target"].values
    y_all_cls = df_tv.loc[mask_tv, "label"].values
    t_all = pd.to_datetime(df_tv.loc[mask_tv, "time"].values)
    p_all = df_tv.loc[mask_tv, "Close"].values
    folds = make_folds(df_tv.loc[mask_tv].reset_index(drop=True), n_splits)

    def _objective(trial: optuna.trial.Trial) -> float:
        if not folds:
            return -1e9

        xgb_params = model_api["suggest_params"](trial, task)

        pol = make_policy(
            dict(
                allow_short=trial.suggest_categorical("allow_short", [True, False]),
                position_sizing=False,
                max_lev=trial.suggest_float("max_lev", 0.5, 1.5),
                open_q=trial.suggest_float("open_q", 0.55, 0.95),
                open_p=trial.suggest_float("open_p", 0.70, 0.90),
                hyst_ratio=trial.suggest_float("hyst_ratio", 0.25, 0.75),
                vol_lb=trial.suggest_int("vol_lb", 10, 40),
                vol_pctl=trial.suggest_float("vol_pctl", 0.6, 0.95),
                regime_fast=trial.suggest_int("regime_fast", 10, 40),
                regime_slow=trial.suggest_int("regime_slow", 30, 120),
                fee=trial.suggest_float("fee", 0.0003, 0.0015),
                slippage=trial.suggest_float("slippage", 0.0003, 0.0015),
            )
        )

        calib_method = "isotonic" if task == "cls" else "none"

        scores = []
        for k, (tr_idx, va_idx) in enumerate(folds):
            X_tr, X_va = X_all[tr_idx], X_all[va_idx]
            y_tr_reg, y_va_reg = y_all_reg[tr_idx], y_all_reg[va_idx]
            y_tr_cls, y_va_cls = y_all_cls[tr_idx], y_all_cls[va_idx]
            t_va, p_va = t_all[va_idx], p_all[va_idx]

            if task == "reg":
                mdl = model_api["fit"](
                    task,
                    X_tr,
                    y_tr_reg,
                    X_va,
                    y_va_reg,
                    xgb_params,
                    show_progress=(optuna_jobs == 1),
                    desc=f"XGB-R{k + 1}",
                )
            else:
                mdl = model_api["fit"](
                    task,
                    X_tr,
                    y_tr_cls,
                    X_va,
                    y_va_cls,
                    xgb_params,
                    show_progress=(optuna_jobs == 1),
                    desc=f"XGB-C{k + 1}",
                    calib_method=calib_method,
                )

            er_val, _ = model_api["predict_to_er"](
                task, mdl, X_va, y_va_reg, t_va, clip_q, beta_cap
            )
            price_va = agg_by_day(t_va, p_va, how="last").reindex(er_val.index).ffill()
            pf = portfolio_from_policy(price_va, er_val, pol)
            sr = sharpe_from_returns(pf.returns().to_numpy())
            trades = int(np.array(pf.trades.count()).ravel()[0])

            if trades < min_trades:
                sr -= (min_trades - trades) * 0.5
            if trades > max_trades:
                sr -= (trades - max_trades) * 0.1

            scores.append(sr)
            trial.report(np.median(scores), step=k)
            if trial.should_prune():
                raise optuna.TrialPruned()

        score = float(np.median(scores))
        trial.set_user_attr("policy", pol.__dict__)
        trial.set_user_attr("calib_method", calib_method)
        return score

    return _objective


# run (optuna + train + test)


def run(model_name: str, cfg: Defaults):
    project_root = find_project_root(Path.cwd())
    print("[ROOT]", project_root)

    data = load_data(
        project_root, cfg.asset, cfg.phase_hint, cfg.horizon, cfg.test_split
    )
    paths = make_run_dirs(project_root, model_name, cfg.asset, data.phase_name)

    # model api
    model_api = get_model(model_name)

    # optuna in-memory
    best = None
    if cfg.use_optuna:
        sampler = TPESampler(seed=cfg.seed)
        pruner = MedianPruner(n_warmup_steps=2)
        study = optuna.create_study(
            direction="maximize", sampler=sampler, pruner=pruner
        )

        objective = make_objective(
            cfg.task,
            data,
            model_api,
            cfg.horizon,
            cfg.n_splits,
            max(1, cfg.horizon),
            cfg.n_jobs,
            beta_cap=3.0,
            clip_q=0.995,
        )

        total_trials = None if cfg.timeout_sec else cfg.n_trials
        pbar = tqdm(total=total_trials, desc="Optuna", leave=False)

        def _cb(st: optuna.Study, tr: optuna.trial.FrozenTrial):
            if total_trials is not None:
                pbar.update(1)
                try:
                    pbar.set_postfix_str(f"best={st.best_value:.3f}")
                except Exception:
                    pass

        try:
            study.optimize(
                objective,
                n_trials=None if cfg.timeout_sec else cfg.n_trials,
                timeout=cfg.timeout_sec,
                n_jobs=cfg.n_jobs,
                callbacks=[_cb],
                show_progress_bar=False,
            )
        finally:
            pbar.close()

        vals = [
            t.value
            for t in study.trials
            if t.state.name == "COMPLETE" and t.value is not None
        ]
        if vals:
            print(
                f"[OPTUNA] median over completed trials: {np.median(vals):.4f} (mean: {np.mean(vals):.4f}; n={len(vals)})"
            )
        print(f"[OPTUNA] best score (CV robust): {study.best_value:.4f}")

        pol = make_policy(study.best_trial.user_attrs["policy"])
        best = dict(
            best_value=study.best_value,
            best_params=study.best_params,
            best_policy=pol.__dict__,
            calib_method=study.best_trial.user_attrs.get("calib_method", "none"),
        )
        save_json(best, paths["artifacts"] / "optuna_best.json")

    # train on train/val and save
    from joblib import dump, load

    if cfg.task == "reg":
        X_tr = data.df_train.loc[data.masks["tr"], data.features].values
        y_tr = data.df_train.loc[data.masks["tr"], "target"].values
        X_va = data.df_val.loc[data.masks["va"], data.features].values
        y_va = data.df_val.loc[data.masks["va"], "target"].values
    else:
        X_tr = data.df_train.loc[data.masks["tr"], data.features].values
        y_tr = data.df_train.loc[data.masks["tr"], "label"].values
        X_va = data.df_val.loc[data.masks["va"], data.features].values
        y_va = data.df_val.loc[data.masks["va"], "label"].values
        y_va_er = data.df_val.loc[data.masks["va"], "target"].values

    params = best["best_params"] if best else {}
    calib_method = (best or {}).get("calib_method", "isotonic")

    mdl = model_api["fit"](
        cfg.task,
        X_tr,
        y_tr,
        X_va,
        y_va,
        params,
        show_progress=True,
        desc="XGB-Final",
        calib_method=calib_method,
    )

    model_path = paths["artifacts"] / f"{model_name}.joblib"
    dump(mdl, model_path)

    # calibration info on val
    if cfg.task == "reg":
        er_val, calib_info = model_api["predict_to_er"](
            cfg.task,
            mdl,
            X_va,
            data.df_val.loc[data.masks["va"], "target"].values,
            pd.to_datetime(data.df_val.loc[data.masks["va"], "time"].values),
            0.995,
            3.0,
        )
    else:
        er_val, calib_info = model_api["predict_to_er"](
            cfg.task,
            mdl,
            X_va,
            data.df_val.loc[data.masks["va"], "target"].values,
            pd.to_datetime(data.df_val.loc[data.masks["va"], "time"].values),
            0.995,
            3.0,
        )

    price_va = (
        agg_by_day(data.df_val["time"].values, data.df_val["Close"].values, how="last")
        .reindex(er_val.index)
        .ffill()
    )

    pol = make_policy((best or {}).get("best_policy", {}))
    pf_val = portfolio_from_policy(price_va, er_val, pol)
    sr_val = sharpe_from_returns(pf_val.returns().to_numpy())
    trades_val = int(np.array(pf_val.trades.count()).ravel()[0])
    print(f"[POLICY] val Sharpe={sr_val:.3f} trades={trades_val} policy={pol}")

    meta = dict(
        model=model_name,
        task=cfg.task,
        asset=cfg.asset,
        phase=data.phase_name,
        horizon=cfg.horizon,
        features=data.features,
        policy=pol.__dict__,
        calib_info=calib_info,
        versions=dict(vectorbt=vbt.__version__),
    )
    (paths["artifacts"] / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False)
    )

    # test inference + backtest
    X_te = data.df_test.loc[data.masks["te"], data.features].values
    t_te = pd.to_datetime(data.df_test.loc[data.masks["te"], "time"].values)
    p_te = data.df_test.loc[data.masks["te"], "Close"].values

    # reuse predict_to_er with val calibration info contained in meta (for reg just alpha/beta already in calib_info)
    if cfg.task == "reg":
        # run fresh prediction and clip by calib ranges computed on val
        yhat = mdl.predict(X_te)
        c = calib_info["reg"]
        lo, hi = c.get("low", -np.inf), c.get("high", np.inf)
        yhat_adj = np.clip(c["alpha"] + c["beta"] * yhat, lo, hi)
        er_test = agg_by_day(t_te, np.exp(yhat_adj) - 1.0, how="mean")
    else:
        p = mdl.predict_proba(X_te)[:, 1]
        cmap = calib_info.get("cls_map", None)
        from .strategy import apply_calibration_cls

        er_test = agg_by_day(
            t_te, np.exp(apply_calibration_cls(p, cmap)) - 1.0, how="mean"
        )

    price = agg_by_day(t_te, p_te, how="last").reindex(er_test.index).ffill()
    pf_model = portfolio_from_policy(price, er_test, pol)
    pf_bh = vbt.Portfolio.from_holding(price, init_cash=10_000.0, freq="D")

    stats = pd.DataFrame(
        {
            "Total Return [%]": [
                pf_model.total_return() * 100,
                pf_bh.total_return() * 100,
            ],
            "Max Drawdown [%]": [max_dd_from_pf(pf_model), max_dd_from_pf(pf_bh)],
            "Sharpe Ratio": [
                sharpe_from_returns(pf_model.returns().to_numpy()),
                sharpe_from_returns(pf_bh.returns().to_numpy()),
            ],
            "Trades": [
                int(np.array(pf_model.trades.count()).ravel()[0]),
                int(np.array(pf_bh.trades.count()).ravel()[0]),
            ],
        },
        index=[f"{model_name}-{data.phase_name}", f"Buy&Hold-{data.phase_name}"],
    ).round(6)
    print("\nBacktest (test split)\n", stats)

    # save predictions
    base_close = price.shift(1).ffill().values
    pred_price_step = base_close * np.exp(np.array(er_test.apply(np.log1p)))
    pred_csv = (
        paths["predictions"] / f"pred_{cfg.asset}_{data.phase_name}_{model_name}.csv"
    )
    pd.DataFrame(
        {
            "time": er_test.index,
            "er": er_test.values,
            "true_close": price.values,
            "pred_price_step": pred_price_step,
        }
    ).to_csv(pred_csv, index=False)

    # save plots (PNG)
    plt.figure(figsize=(14, 5))
    plt.plot(er_test.index, price.values, label="Actual", lw=2)
    plt.plot(er_test.index, pred_price_step, label="Predicted (H-cum)", lw=2)
    plt.title(f"{cfg.asset} — {data.phase_name} ({model_name}, H={cfg.horizon})")
    plt.legend()
    plt.grid(True)
    fig_path = paths["plots"] / "price_vs_pred.png"
    plt.savefig(fig_path, dpi=120)
    plt.close()

    try:
        pf_model.plot().save(paths["plots"] / "portfolio_equity.html")
        pf_model.trades.plot().save(paths["plots"] / "trades.html")
    except Exception as e:
        print(f"[WARN] plot saving failed: {e}")

    # save metrics & args
    save_json(
        stats.reset_index().to_dict(orient="list"), paths["artifacts"] / "metrics.json"
    )
    save_json(dict(cfg=Defaults().__dict__ | cfg.__dict__), paths["logs"] / "args.json")

    print(f"[SAVE] model -> {model_path.name}")
    print(f"[SAVE] meta  -> meta.json")
    print(f"[SAVE] preds -> {pred_csv.name}")
    print(f"[SAVE] plot  -> {fig_path.name}")
