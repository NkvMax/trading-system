"""
Single FEATURE_REGISTRY: name -> callable, kwargs by default.

Add new indicators in one line – they are immediately
available in FeatureBuilder and YAML config.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from . import indicators as I

FEATURE_REGISTRY: Dict[str, Callable[..., Any]] = {
    # sliding window averages
    "sma": I.sma,
    "ema": I.ema,
    # price bands / channels
    "bollinger": I.bollinger,
    "donchian": I.donchian,
    # oscillators
    "macd": I.macd,
    "rsi": I.rsi,
    "williams_r": I.williams_r,
    "stoch": I.stoch,
    "cci": I.cci,
    "adx": I.adx,
    # volatility / range
    "atr": I.atr,
    "atr_pct": I.atr_pct,
    "hv": I.historical_volatility,
    "bb_width": I.bollinger_width,
    "max_dd": I.trailing_max_drawdown,
    "ulcer": I.ulcer_index,
    "downside_stdev": I.downside_stdev,
    # momentum
    "roc": I.roc,
    "momentum": I.momentum,
    "pct_from_min": I.pct_from_min,
    "dist_to_low_boll": I.dist_to_low_boll,
    # volume / capital flow
    "obv": I.obv,
    "ad": I.accumulation_distribution,
    "cmf": I.chaikin_money_flow,
    "mfi": I.money_flow_index,
    "nvi": I.nvi,
    "pvi": I.pvi,
    # cross-asset features
    "rolling_corr_btc": I.rolling_corr_btc,
    # seasonality (for hourly data)
    "hour_of_day": I.hour_of_day,
    "day_of_week": I.day_of_week,
}
