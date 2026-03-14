"""
Shared utilities: log returns, annualization, winsorization.

All volatility values are in **variance** units internally (daily).
Convert to annualized vol only at the presentation layer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


TRADING_DAYS_PER_YEAR: int = 252


def log_returns(prices: pd.Series) -> pd.Series:
    """
    Compute log returns from a price series.

    r_t = ln(P_t / P_{t-1})

    Parameters
    ----------
    prices : pd.Series
        Time-indexed price series (adjusted close).

    Returns
    -------
    pd.Series
        Log returns, same index (first observation is NaN, dropped).
    """
    return np.log(prices / prices.shift(1)).dropna()


def annualize_variance(daily_var: float | np.ndarray | pd.Series) -> float | np.ndarray | pd.Series:
    """
    Convert daily variance to annualized variance.

    σ²_annual = σ²_daily × T  where T = 252

    Parameters
    ----------
    daily_var : float | array-like
        Daily variance (not standard deviation).

    Returns
    -------
    Annualized variance, same shape as input.
    """
    return daily_var * TRADING_DAYS_PER_YEAR


def annualize_vol(daily_var: float | np.ndarray | pd.Series) -> float | np.ndarray | pd.Series:
    """
    Convert daily variance to annualized volatility (standard deviation).

    σ_annual = sqrt(σ²_daily × T)

    Parameters
    ----------
    daily_var : float | array-like
        Daily variance.

    Returns
    -------
    Annualized volatility (standard deviation), same shape as input.
    """
    return np.sqrt(annualize_variance(daily_var))


def winsorize(
    series: pd.Series,
    lower: float = 0.001,
    upper: float = 0.999,
) -> pd.Series:
    """
    Winsorize a series at the given quantile bounds.

    Clips extreme values to the [lower, upper] quantile range to reduce
    the influence of outliers on model fitting.

    Parameters
    ----------
    series : pd.Series
    lower : float
        Lower quantile (default 0.1%).
    upper : float
        Upper quantile (default 99.9%).

    Returns
    -------
    pd.Series
        Winsorized series, same index.
    """
    lo = series.quantile(lower)
    hi = series.quantile(upper)
    return series.clip(lower=lo, upper=hi)


def realized_variance_proxy(returns: pd.Series) -> pd.Series:
    """
    Squared daily log return as a noisy proxy for daily realized variance.

    This is the simplest possible RV proxy and is used when intraday data
    is unavailable. It is unbiased but has very high variance as an estimator.

    Parameters
    ----------
    returns : pd.Series
        Daily log returns.

    Returns
    -------
    pd.Series
        Squared returns (daily variance proxy).
    """
    return returns ** 2
