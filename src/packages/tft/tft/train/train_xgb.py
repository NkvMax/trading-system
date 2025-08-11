from __future__ import annotations
import json, numpy as np, pandas as pd
from pathlib import Path

import sys
THIS = Path(__file__).resolve()
PKG_ROOT = THIS.parents[1]      # .../src/tft
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from tft.model.xgb_model import XGBReturnModel, XGBMeta  # type: ignore
import xgboost as xgb
import vectorbt as vbt


# utilities
def find_project_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "data" / "regimes").exists():
            return p
    return start

def forward_sum(s: pd.Series, H: int) -> pd.Series:
    if H <= 1:
        return s.shift(-1)
    return s.rolling(H).sum().shift(-(H - 1))

def pick_features(df: pd.DataFrame) -> list[str]:
    # take all numeric indicators, excluding obvious columns
    ban = {
        "time","Open","High","Low","Close","Volume","time_idx",
        "log_return","target","asset_id","phase",
        "true_h","phase_3"
    }
    cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in ban]
    return sorted(cols)


# education
def train_xgb(ASSET="ETH-USD", PHASE="weak_bear", HORIZON=3,
              n_estimators=800, max_depth=3, lr=0.05, subsample=0.8, colsample=0.8):
    PROJECT_ROOT = find_project_root(Path.cwd())
    regimes_dir  = PROJECT_ROOT / "data" / "regimes"
    save_dir     = PROJECT_ROOT / "models" / "saved"
    save_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_feather(regimes_dir / f"{ASSET}_{PHASE}.feather").copy()
    if not np.issubdtype(df["time"].dtype, np.datetime64):
        df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)
    df["log_return"] = np.log(df["Close"] / df["Close"].shift(1)).fillna(0.0)
    df["target"] = forward_sum(df["log_return"], HORIZON)

    # 60/20/20
    n = len(df); n_train = int(n*0.6); n_val = int(n*0.2)
    df_train = df.iloc[:n_train].copy()
    df_val   = df.iloc[n_train:n_train+n_val].copy()
    df_test  = df.iloc[n_train+n_val:].copy()

    feats = pick_features(df)
    print(f"[INFO] features ({len(feats)}):", feats[:10], "..." if len(feats)>10 else "")

    # preparation of matrices
    m_train = df_train["target"].notna()
    m_val   = df_val["target"].notna()

    X_tr, y_tr = df_train.loc[m_train, feats].values, df_train.loc[m_train, "target"].values
    X_va, y_va = df_val.loc[m_val,   feats].values, df_val.loc[m_val,   "target"].values

    # model
    reg = xgb.XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=lr,
        subsample=subsample,
        colsample_bytree=colsample,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=42,
    )
    reg.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

    # calibration (val) 
    yhat_val = reg.predict(X_va)
    std_hat, std_y = float(np.std(yhat_val)), float(np.std(y_va))
    rho = float(np.corrcoef(yhat_val, y_va)[0,1]) if std_hat>0 and std_y>0 else 0.0
    if rho < 0.1 or std_hat < 1e-8:
        alpha, beta = 0.0, 1.0
        print(f"[CALIB] low corr (rho={rho:.3f}); use raw preds")
    else:
        beta  = float(np.clip(rho * (std_y/(std_hat+1e-12)), -3.0, 3.0))
        alpha = float(y_va.mean() - beta * yhat_val.mean())
    print(f"[CALIB] alpha={alpha:.6f}, beta={beta:.3f}, rho={rho:.3f}")

    # threshold selection on val
    times_val = pd.to_datetime(df_val.loc[m_val, "time"].values)
    price_val = df_val.set_index("time")["Close"].reindex(times_val).ffill()
    yhat_val_adj = alpha + beta * yhat_val
    er_val = pd.Series(np.exp(yhat_val_adj) - 1.0, index=times_val, name="er")

    def _score(er, price, thr_open, thr_close):
        er = er.reindex(price.index)
        long_entries = (er > thr_open).reindex(price.index).fillna(False).shift(1, fill_value=False)
        long_exits   = (er < -thr_close).reindex(price.index).fillna(False).shift(1, fill_value=False)
        pf = vbt.Portfolio.from_signals(price, long_entries, long_exits,
                                        direction="longonly", init_cash=10_000.0,
                                        fees=0.0015, freq="D")
        trades = int(np.array(pf.trades.count()).ravel()[0])
        sharpe = float(pf.sharpe_ratio())
        if not np.isfinite(sharpe): sharpe = -1e9
        return sharpe, trades

    abs_val = np.abs(er_val.dropna())
    hi_q = float(np.quantile(abs_val, 0.80)) if len(abs_val) else 0.01
    low_thr = max(0.0002, hi_q * 0.05)
    cands = np.unique(np.concatenate([
        np.linspace(low_thr, max(low_thr*3, hi_q*0.1), 25),
        np.linspace(max(low_thr*3, hi_q*0.1), max(hi_q, low_thr*10), 25)
    ]))

    best_thr, best_sr, best_tr = None, -1e9, 0
    fallback_thr, fallback_sr, fallback_gap = None, -1e9, np.inf
    for thr in cands:
        sr, tr = _score(er_val, price_val, float(thr), float(0.5*thr))
        if 2 <= tr <= 12:
            if sr > best_sr:
                best_thr, best_sr, best_tr = float(thr), sr, tr
        else:
            gap = abs(tr - 2)
            if gap < fallback_gap or (gap == fallback_gap and sr > fallback_sr):
                fallback_thr, fallback_sr, fallback_gap = float(thr), sr, gap

    if best_thr is None:
        best_thr, best_sr = fallback_thr, fallback_sr
        best_tr = int(_score(er_val, price_val, best_thr, 0.5*best_thr)[1])

    thr_open, thr_close = float(best_thr), float(0.5*best_thr)
    print(f"[THRESH] open={thr_open:.5f}, close={thr_close:.5f} | Sharpe={best_sr:.2f}, trades={best_tr}")

    # save
    meta = XGBMeta(
        feature_names=feats, horizon=int(HORIZON),
        alpha=float(alpha), beta=float(beta),
        thr_open=float(thr_open), thr_close=float(thr_close)
    )
    wrapper = XGBReturnModel(reg, meta)
    mdl_path = save_dir / f"xgb_{ASSET}_{PHASE}.json"
    wrapper.save(mdl_path)
    print(f"[SAVE] {mdl_path} (+ _meta.json)")

    # quick diagnostics on test
    m_te = df_test["target"].notna()
    X_te, y_te = df_test.loc[m_te, feats].values, df_test.loc[m_te, "target"].values
    yhat_te = wrapper.predict(X_te)
    yhat_te_adj = meta.alpha + meta.beta * yhat_te
    mae = float(np.mean(np.abs(yhat_te_adj - y_te)))
    rmse = float(np.sqrt(np.mean((yhat_te_adj - y_te)**2)))
    hit = float(np.mean(np.sign(yhat_te_adj) == np.sign(y_te)))
    print(f"[TEST RET] MAE={mae:.5f} RMSE={rmse:.5f} HitRate={hit:.3f}")

    return mdl_path


if __name__ == "__main__":
    # examples: python -m tft.train.train_xgb
    train_xgb(ASSET="ETH-USD", PHASE="weak_bear", HORIZON=3)
