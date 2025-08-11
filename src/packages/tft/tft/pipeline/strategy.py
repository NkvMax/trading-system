from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import vectorbt as vbt

# metrics & helpers


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    mx, my = x.mean(), y.mean()
    vx, vy = x - mx, y - my
    sx, sy = float(np.sqrt((vx * vx).mean())), float(np.sqrt((vy * vy).mean()))
    if not np.isfinite(sx) or not np.isfinite(sy) or sx <= 1e-12 or sy <= 1e-12:
        return 0.0
    return float(((vx * vy).mean()) / (sx * sy))


def agg_by_day(times, values, how="mean"):
    if len(times) == 0:
        return pd.Series(dtype=float)
    tmp = pd.DataFrame({"day": pd.to_datetime(times).floor("D"), "val": values})
    g = tmp.groupby("day")["val"]
    return (g.mean() if how == "mean" else g.last()).sort_index()


def realized_vol(price: pd.Series, lb: int) -> pd.Series:
    logret = np.log(price / price.shift(1)).fillna(0.0)
    return logret.rolling(lb).std().bfill().fillna(0.0)


def sharpe_from_returns(
    rets: np.ndarray,
    periods_per_year: float = 365.0,
    risk_free_annual: float = 0.0,
    eps: float = 1e-12,
) -> float:
    r = np.asarray(rets, float)
    r = r[np.isfinite(r)]
    if r.size == 0:
        return 0.0
    if risk_free_annual:
        r = r - (risk_free_annual / periods_per_year)
    mu, sd = r.mean(), r.std()
    if not np.isfinite(sd) or sd <= eps:
        return 0.0
    return float(np.sqrt(periods_per_year) * mu / sd)


def max_dd_from_pf(pf: vbt.Portfolio) -> float:
    v = pf.value().astype(float).ffill()
    dd = v / v.cummax() - 1.0
    return float(-100.0 * dd.min())


# calibration


def calibrate_reg(yhat, y_true, beta_cap=3.0, clip_q=0.995):
    from .strategy import safe_corr

    rho = safe_corr(yhat, y_true)
    std_hat, std_y = float(np.std(yhat)), float(np.std(y_true))
    if rho < 0.1 or std_hat < 1e-12:
        alpha, beta = 0.0, 1.0
        print(f"[CALIB] low corr (rho={rho:.3f}), using raw predictions")
    else:
        beta = float(np.clip(rho * (std_y / (std_hat + 1e-12)), -beta_cap, beta_cap))
        alpha = float(np.mean(y_true) - beta * np.mean(yhat))
    if clip_q < 1:
        lo, hi = np.quantile(y_true, 1 - clip_q), np.quantile(y_true, clip_q)
    else:
        lo, hi = -np.inf, np.inf
    return dict(
        alpha=float(alpha),
        beta=float(beta),
        low=float(lo),
        high=float(hi),
        rho=float(rho),
    )


def apply_calibration_reg(y, calib):
    yadj = calib["alpha"] + calib["beta"] * y
    return np.clip(yadj, calib["low"], calib["high"])


def calibrate_cls_prob_to_er(p: np.ndarray, y_true_er: np.ndarray, clip_q=0.995):
    x = 2.0 * np.asarray(p) - 1.0
    y = np.asarray(y_true_er)
    if clip_q < 1:
        lo, hi = np.quantile(y, 1 - clip_q), np.quantile(y, clip_q)
        y = np.clip(y, lo, hi)
    if np.std(x) < 1e-12:
        a, b, rho = 0.0, 0.0, 0.0
    else:
        b, a = np.polyfit(x, y, 1)  # y = a + b * x
        rho = safe_corr(x, y)
    return dict(a=float(a), b=float(b), rho=float(rho))


def apply_calibration_cls(p: np.ndarray, calib: dict) -> np.ndarray:
    x = 2.0 * np.asarray(p) - 1.0
    return calib["a"] + calib["b"] * x


# trading policy


@dataclass
class Policy:
    allow_short: bool = True
    position_sizing: bool = False
    max_lev: float = 1.0
    open_q: float = 0.80
    open_p: float = 0.76
    hyst_ratio: float = 0.55
    vol_lb: int = 20
    vol_pctl: float = 0.85
    regime_fast: int = 30
    regime_slow: int = 90
    fee: float = 0.0005
    slippage: float = 0.0005


def make_policy(p: dict) -> Policy:
    return Policy(**{**Policy().__dict__, **p})


def _regime_masks(price: pd.Series, fast: int, slow: int):
    ma_f = price.ewm(span=max(2, int(fast)), min_periods=1, adjust=False).mean()
    ma_s = price.ewm(span=max(3, int(slow)), min_periods=1, adjust=False).mean()
    bull = ma_f > ma_s
    bear = ~bull
    return bull, bear


def portfolio_from_policy(
    price: pd.Series, er: pd.Series, pol: Policy
) -> vbt.Portfolio:
    """Create portfolio by policy: volatility filter, market mode, hysteresis."""
    # Volatility and tradability filter
    vol = realized_vol(price, pol.vol_lb)
    cap = vol.quantile(pol.vol_pctl)
    tradable = (vol <= cap).reindex(price.index).fillna(False).astype(bool)

    # Market mode
    bull, bear = _regime_masks(price, pol.regime_fast, pol.regime_slow)
    bull = bull.reindex(price.index).fillna(False).astype(bool)
    bear = bear.reindex(price.index).fillna(False).astype(bool)

    # Opening/closing thresholds
    er = pd.Series(er, index=price.index).astype(float)
    thr_open = (
        1e-5
        if er.dropna().empty
        else max(1e-5, float(np.quantile(np.abs(er.dropna()), pol.open_q)))
    )
    thr_close = max(0.0, thr_open * (1.0 - pol.hyst_ratio))

    # Signals
    le = ((er > thr_open) & bull & tradable).astype(bool)
    lx = (er < -thr_close).astype(bool)

    if pol.allow_short:
        se = ((er < -thr_open) & bear & tradable).astype(bool)
        sx = (er > thr_close).astype(bool)
    else:
        se = sx = None

    # Arguments for vectorbt
    kwargs = dict(
        close=price.astype(float),
        entries=le.shift(1, fill_value=False),
        exits=lx.shift(1, fill_value=False),
        init_cash=10_000.0,
        fees=pol.fee,
        slippage=pol.slippage,
        freq="D",
    )
    if pol.allow_short:
        kwargs.update(
            short_entries=se.shift(1, fill_value=False),
            short_exits=sx.shift(1, fill_value=False),
        )  # direction is not passed
    else:
        kwargs.update(direction="longonly")

    return vbt.Portfolio.from_signals(**kwargs)
