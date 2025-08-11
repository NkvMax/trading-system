"""
Low-level wrapper functions for `ta` / pandas-rolling.
Each function ***returns a DataFrame*** (dtype float32) with
one or more indicator columns.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import ta


def sma(close: pd.Series, window: int) -> pd.DataFrame:
    """
    Compute Simple Moving Average (SMA) over `window` periods for the `close` series.

    Returns:
        DataFrame with a single column `SMA_<window>` of dtype float32.
    """
    return pd.DataFrame(
        {f"SMA_{window}": close.rolling(window).mean().astype("float32")}
    )


def ema(close: pd.Series, window: int) -> pd.DataFrame:
    """
    Compute Exponential Moving Average (EMA) over `window` periods for the `close` series.

    Returns:
        DataFrame with a single column `EMA_<window>` of dtype float32.
    """
    return pd.DataFrame(
        {f"EMA_{window}": close.ewm(span=window, adjust=False).mean().astype("float32")}
    )


def bollinger(close: pd.Series, window: int = 20, n_std: float = 2.0) -> pd.DataFrame:
    """
    Compute Bollinger Bands (upper, lower, and %B) over `window` periods and `n_std` standard deviations.

    Returns:
        DataFrame with columns:
          - `BB_upper_<window>`
          - `BB_lower_<window>`
          - `BB_%B_<window>`
        All columns are dtype float32.
    """
    sma = close.rolling(window).mean()
    std = close.rolling(window).std()
    upper = sma + n_std * std
    lower = sma - n_std * std
    pct_b = (close - lower) / (upper - lower)
    return pd.DataFrame(
        {
            f"BB_upper_{window}": upper.astype("float32"),
            f"BB_lower_{window}": lower.astype("float32"),
            f"BB_%B_{window}": pct_b.astype("float32"),
        }
    )


def donchian(high: pd.Series, low: pd.Series, window: int = 20) -> pd.DataFrame:
    """
    Compute Donchian channel high, low, and width over `window` periods.

    Returns:
        DataFrame with columns:
          - `Donchian_high_<window>`
          - `Donchian_low_<window>`
          - `Donchian_width_<window>`
        All columns are dtype float32.
    """
    high_n = high.rolling(window).max()
    low_n = low.rolling(window).min()
    width = high_n - low_n
    return pd.DataFrame(
        {
            f"Donchian_high_{window}": high_n.astype("float32"),
            f"Donchian_low_{window}": low_n.astype("float32"),
            f"Donchian_width_{window}": width.astype("float32"),
        }
    )


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    """
    Compute MACD line, signal line, and histogram.

    Args:
        fast: window for the fast EMA
        slow: window for the slow EMA
        signal: window for the signal line

    Returns:
        DataFrame with columns:
          - `MACD_<fast>_<slow>`
          - `MACDs_<signal>`
          - `MACD_hist`
        All columns are dtype float32.
    """
    macd_line = ta.trend.macd(close, window_fast=fast, window_slow=slow, fillna=False)
    macd_signal = ta.trend.macd_signal(
        close, window_fast=fast, window_slow=slow, window_sign=signal, fillna=False
    )
    macd_hist = macd_line - macd_signal
    return pd.DataFrame(
        {
            f"MACD_{fast}_{slow}": macd_line.astype("float32"),
            f"MACDs_{signal}": macd_signal.astype("float32"),
            f"MACD_hist": macd_hist.astype("float32"),
        }
    )


def rsi(close: pd.Series, window: int = 14) -> pd.DataFrame:
    """
    Compute Relative Strength Index (RSI) over `window` periods for the `close` series.

    Returns:
        DataFrame with a single column `RSI_<window>` of dtype float32.
    """
    return pd.DataFrame(
        {f"RSI_{window}": ta.momentum.rsi(close, window=window).astype("float32")}
    )


def williams_r(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14
) -> pd.DataFrame:
    """
    Compute Williams %R over `window` periods.

    Returns:
        DataFrame with a single column `WILLR_<window>` of dtype float32.
    """
    w = ta.momentum.williams_r(high, low, close, lbp=window)
    return pd.DataFrame({f"WILLR_{window}": w.astype("float32")})


def stoch(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
    smooth_k: int = 3,
    smooth_d: int = 3,
) -> pd.DataFrame:
    """
    Compute Stochastic oscillator %K and %D.

    Args:
        window: lookback period
        smooth_k: smoothing window for %K
        smooth_d: smoothing window for %D

    Returns:
        DataFrame with columns `StochK_<window>` and `StochD_<window>`, dtype float32.
    """
    k = ta.momentum.stoch(high, low, close, window, smooth_k)
    d = ta.momentum.stoch_signal(high, low, close, window, smooth_k, smooth_d)
    return pd.DataFrame(
        {
            f"StochK_{window}": k.astype("float32"),
            f"StochD_{window}": d.astype("float32"),
        }
    )


def cci(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = 20
) -> pd.DataFrame:
    """
    Compute Commodity Channel Index (CCI) over `window` periods.

    Returns:
        DataFrame with a single column `CCI_<window>` of dtype float32.
    """
    return pd.DataFrame(
        {
            f"CCI_{window}": ta.trend.cci(high, low, close, window=window).astype(
                "float32"
            )
        }
    )


def adx(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14
) -> pd.DataFrame:
    """
    Compute Average Directional Index (ADX) over `window` periods.

    Returns:
        DataFrame with a single column `ADX_<window>` of dtype float32.
    """
    adx_val = ta.trend.adx(high, low, close, window=window)
    return pd.DataFrame({f"ADX_{window}": adx_val.astype("float32")})


def atr(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14
) -> pd.DataFrame:
    """
    Compute Average True Range (ATR) over `window` periods.

    Returns:
        DataFrame with a single column `ATR_<window>` of dtype float32.
    """
    atr_val = ta.volatility.average_true_range(high, low, close, window=window)
    return pd.DataFrame({f"ATR_{window}": atr_val.astype("float32")})


def roc(close: pd.Series, window: int = 10) -> pd.DataFrame:
    """
    Compute Rate of Change (ROC) over `window` periods for the `close` series.

    Returns:
        DataFrame with a single column `ROC_<window>` of dtype float32.
    """
    roc_val = close.pct_change(window)
    return pd.DataFrame({f"ROC_{window}": roc_val.astype("float32")})


def momentum(close: pd.Series, window: int = 10) -> pd.DataFrame:
    """
    Compute momentum (difference) over `window` periods for the `close` series.

    Returns:
        DataFrame with a single column `MOM_<window>` of dtype float32.
    """
    mom = close.diff(window)
    return pd.DataFrame({f"MOM_{window}": mom.astype("float32")})


def obv(close: pd.Series, volume: pd.Series) -> pd.DataFrame:
    """
    On-Balance Volume (OBV)
    Returns:
        DataFrame with single column 'OBV', dtype float32.
    """
    direction = np.sign(close.diff()).fillna(0)
    obv = (direction * volume).cumsum().astype("float32")
    return pd.DataFrame({"OBV": obv})


def accumulation_distribution(
    high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series
) -> pd.DataFrame:
    """
    Accumulation/Distribution (A/D) Line
    Returns:
        DataFrame with single column 'AD', dtype float32.
    """
    clv = ((close - low) - (high - close)) / (high - low).replace(0, np.nan)
    ad = (clv.fillna(0) * volume).cumsum().astype("float32")
    return pd.DataFrame({"AD": ad})


def chaikin_money_flow(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    window: int = 20,
) -> pd.DataFrame:
    """
    Chaikin Money Flow (CMF)
    Returns:
        DataFrame with single column 'CMF_<window>', dtype float32.
    """
    clv = ((close - low) - (high - close)) / (high - low).replace(0, np.nan)
    mfv = clv * volume
    cmf = mfv.rolling(window=window).sum() / volume.rolling(window=window).sum()
    return pd.DataFrame({f"CMF_{window}": cmf.astype("float32")})


def money_flow_index(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    window: int = 14,
) -> pd.DataFrame:
    """
    Money Flow Index (MFI)
    Returns:
        DataFrame with single column 'MFI_<window>', dtype float32.
    """
    tp = (high + low + close) / 3
    rmf = tp * volume
    pos_mf = rmf.where(tp.diff() > 0, 0).rolling(window).sum()
    neg_mf = rmf.where(tp.diff() < 0, 0).rolling(window).sum().abs()
    mfi = 100 - 100 / (1 + pos_mf / neg_mf.replace(0, np.nan))
    return pd.DataFrame({f"MFI_{window}": mfi.astype("float32")})


def nvi(close: pd.Series, volume: pd.Series) -> pd.DataFrame:
    """
    Negative Volume Index (NVI)
    Returns:
        DataFrame with single column 'NVI', dtype float32.
    """
    nvi = [1000]
    for i in range(1, len(close)):
        if volume.iloc[i] < volume.iloc[i - 1]:
            nvi.append(
                nvi[-1]
                + (close.iloc[i] - close.iloc[i - 1]) / close.iloc[i - 1] * nvi[-1]
            )
        else:
            nvi.append(nvi[-1])
    return pd.DataFrame({"NVI": np.array(nvi, dtype="float32")}, index=close.index)


def pvi(close: pd.Series, volume: pd.Series) -> pd.DataFrame:
    """
    Positive Volume Index (PVI)
    Returns:
        DataFrame with single column 'PVI', dtype float32.
    """
    pvi = [1000]
    for i in range(1, len(close)):
        if volume.iloc[i] > volume.iloc[i - 1]:
            pvi.append(
                pvi[-1]
                + (close.iloc[i] - close.iloc[i - 1]) / close.iloc[i - 1] * pvi[-1]
            )
        else:
            pvi.append(pvi[-1])
    return pd.DataFrame({"PVI": np.array(pvi, dtype="float32")}, index=close.index)


def trailing_max_drawdown(close: pd.Series, window: int = 30) -> pd.DataFrame:
    """
    Trailing Max Drawdown (%) over window
    Returns:
        DataFrame with single column 'MaxDD_<window>', dtype float32.
    """
    roll_max = close.rolling(window, min_periods=1).max()
    dd = (close - roll_max) / roll_max
    dd_win = dd.rolling(window, min_periods=1).min() * 100
    return pd.DataFrame({f"MaxDD_{window}": dd_win.astype("float32")})


def downside_stdev(close: pd.Series, window: int = 30) -> pd.DataFrame:
    """
    Downside Standard Deviation over window
    Returns:
        DataFrame with single column 'DownStdev_<window>', dtype float32.
    """
    diff = close.diff()
    downside = diff.where(diff < 0, 0)
    ds = downside.rolling(window).std()
    return pd.DataFrame({f"DownStdev_{window}": ds.astype("float32")})


def ulcer_index(close: pd.Series, window: int = 30) -> pd.DataFrame:
    """
    Ulcer Index (drawdown volatility)
    Returns:
        DataFrame with single column 'Ulcer_<window>', dtype float32.
    """
    roll_max = close.rolling(window, min_periods=1).max()
    dd = 100 * (close - roll_max) / roll_max
    ulcer = np.sqrt((dd**2).rolling(window).mean())
    return pd.DataFrame({f"Ulcer_{window}": ulcer.astype("float32")})


def pct_from_min(close: pd.Series, window: int = 200) -> pd.DataFrame:
    """
    % above local minimum (per window)
    Returns:
        DataFrame with single column 'PctFromMin_<window>', dtype float32.
    """
    roll_min = close.rolling(window, min_periods=1).min()
    pct = 100 * (close - roll_min) / roll_min
    return pd.DataFrame({f"PctFromMin_{window}": pct.astype("float32")})


def dist_to_low_boll(close: pd.Series, window: int = 20) -> pd.DataFrame:
    """
    Distance to Lower Bollinger Band (%)
    Returns:
        DataFrame with single column 'DistLowBoll_<window>', dtype float32.
    """
    ma = close.rolling(window).mean()
    std = close.rolling(window).std()
    lower = ma - 2 * std
    dist = 100 * (close - lower) / lower
    return pd.DataFrame({f"DistLowBoll_{window}": dist.astype("float32")})


def rolling_corr_btc(
    close: pd.Series, btc_close: pd.Series, window: int = 30
) -> pd.DataFrame:
    """
    Rolling correlation with BTC Close
    Returns:
        DataFrame with single column 'CorrBTC_<window>', dtype float32.
    """
    corr = close.rolling(window).corr(btc_close)
    return pd.DataFrame({f"CorrBTC_{window}": corr.astype("float32")})


def hour_of_day(datetime: pd.Series) -> pd.DataFrame:
    """
    Hour-of-day (cyclical features, for hourly)
    Returns:
        DataFrame with columns 'sin_hod', 'cos_hod'
    """
    hod = datetime.dt.hour
    return pd.DataFrame(
        {
            "sin_hod": np.sin(2 * np.pi * hod / 24).astype("float32"),
            "cos_hod": np.cos(2 * np.pi * hod / 24).astype("float32"),
        }
    )


def day_of_week(datetime: pd.Series) -> pd.DataFrame:
    """
    Day-of-week (cyclical features)
    Returns:
        DataFrame with columns 'sin_dow', 'cos_dow'
    """
    dow = datetime.dt.dayofweek
    return pd.DataFrame(
        {
            "sin_dow": np.sin(2 * np.pi * dow / 7).astype("float32"),
            "cos_dow": np.cos(2 * np.pi * dow / 7).astype("float32"),
        }
    )


def historical_volatility(close: pd.Series, window: int = 30) -> pd.DataFrame:
    """
    Annualized volatility (close-to-close returns)
    Returns:
        DataFrame with single column 'HV_<window>', dtype float32.
    """
    ret = np.log(close / close.shift(1))
    hv = ret.rolling(window).std() * np.sqrt(365)
    return pd.DataFrame({f"HV_{window}": hv.astype("float32")})


def atr_pct(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14
) -> pd.DataFrame:
    """
    ATR as % of Close
    Returns:
        DataFrame with single column 'ATRpct_<window>', dtype float32.
    """
    high_low = high - low
    high_close = np.abs(high - close.shift(1))
    low_close = np.abs(low - close.shift(1))
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = tr.rolling(window).mean()
    atr_pct = 100 * atr / close
    return pd.DataFrame({f"ATRpct_{window}": atr_pct.astype("float32")})


def bollinger_width(close: pd.Series, window: int = 20) -> pd.DataFrame:
    """
    Bollinger Band Width as % of Close
    Returns:
        DataFrame with single column 'BBW_<window>', dtype float32.
    """
    ma = close.rolling(window).mean()
    std = close.rolling(window).std()
    width = 4 * std / ma
    return pd.DataFrame({f"BBW_{window}": width.astype("float32")})
