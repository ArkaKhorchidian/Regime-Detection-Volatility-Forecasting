"""
Realized volatility estimators.

All estimators return **daily variance** (not annualized, not std dev).
Convert at the presentation layer via src.utils.annualize_vol().

Estimators implemented
----------------------
1. close_to_close_var   — standard rolling squared returns (noisy baseline)
2. parkinson_var        — range-based estimator (Parkinson 1980)
3. bipower_variation    — jump-robust RV (Barndorff-Nielsen & Shephard 2004)

References
----------
Parkinson, M. (1980). The extreme value method for estimating the variance of
  the rate of return. Journal of Business, 53(1), 61–65.

Barndorff-Nielsen, O.E. & Shephard, N. (2004). Power and bipower variation with
  stochastic volatility and jumps. Journal of Financial Econometrics, 2(1), 1–37.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def close_to_close_var(
    returns: pd.Series,
    window: int = 21,
) -> pd.Series:
    """
    Close-to-close realized variance: rolling window of squared log returns.

    RV_CC[t] = (1/n) * Σ_{i=t-n+1}^{t} r_i²

    This is the noisiest estimator but requires only a closing price series.
    It is the standard baseline against which more efficient estimators are compared.

    Parameters
    ----------
    returns : pd.Series
        Daily log returns.
    window : int
        Rolling window length in trading days (default 21 ≈ 1 month).

    Returns
    -------
    pd.Series
        Daily variance estimates (same index, NaN for first `window-1` obs).
    """
    return (returns ** 2).rolling(window).mean()


def parkinson_var(
    high: pd.Series,
    low: pd.Series,
) -> pd.Series:
    """
    Parkinson (1980) range-based variance estimator.

    Equation (1) of Parkinson (1980):
        RV_park[t] = (ln(H_t/L_t))² / (4 * ln(2))

    This estimator is ~5× more efficient than the close-to-close estimator
    for a pure diffusion process (no jumps, no drift). The efficiency gain
    comes from exploiting within-day price range information.

    Parameters
    ----------
    high : pd.Series
        Adjusted daily high prices.
    low : pd.Series
        Adjusted daily low prices.

    Returns
    -------
    pd.Series
        Daily Parkinson variance estimates, one per day (no rolling needed —
        each observation uses only that day's H/L range).

    Notes
    -----
    The estimator is biased in the presence of jumps and microstructure noise.
    It also ignores overnight gaps (open vs. prior close).
    """
    log_hl = np.log(high / low)
    return (log_hl ** 2) / (4.0 * np.log(2.0))


def bipower_variation(
    returns: pd.Series,
    window: int = 1,
) -> pd.Series:
    """
    Bipower variation (BPV) — jump-robust realized variance.

    From Barndorff-Nielsen & Shephard (2004), eq. (3):
        BV[t] = (π/2) * Σ |r_{t-j}| * |r_{t-j-1}|

    For daily data we use a single lag (window=1) and compute a
    rolling average over *window* days to smooth the estimate:
        BPV[t] = (π/2) * (1/n) * Σ_{i=t-n+1}^{t} |r_i| * |r_{i-1}|

    The key property:
        RV - BPV ≈ jump component of total quadratic variation.
    Large positive (RV - BPV) on a given day identifies a price jump.

    Parameters
    ----------
    returns : pd.Series
        Daily log returns.
    window : int
        Rolling window for smoothing adjacent products (default 1 = no smoothing,
        instantaneous BPV at the daily frequency).

    Returns
    -------
    pd.Series
        Daily BPV estimates (same index).
    """
    mu_1 = np.sqrt(np.pi / 2.0)  # E[|Z|] for Z ~ N(0,1)
    abs_r = returns.abs()
    adjacent_product = abs_r * abs_r.shift(1)
    if window == 1:
        return (mu_1 ** 2) * adjacent_product
    return (mu_1 ** 2) * adjacent_product.rolling(window).mean()


def jump_component(
    returns: pd.Series,
    high: pd.Series,
    low: pd.Series,
    window: int = 21,
) -> pd.DataFrame:
    """
    Decompose total variation into continuous (BPV) and jump components.

    Returns a DataFrame with columns:
    - rv_cc      : close-to-close rolling RV
    - bpv        : bipower variation (rolling)
    - jump       : max(rv_cc - bpv, 0)  — floored at zero
    - jump_ratio : jump / rv_cc

    High jump_ratio days are candidate jump events.

    Parameters
    ----------
    returns : pd.Series
    high, low : pd.Series
        Adjusted daily high/low prices.
    window : int
        Rolling window for rv_cc and bpv smoothing.
    """
    rv = close_to_close_var(returns, window=window)
    bpv = bipower_variation(returns, window=window)
    jump = np.maximum(rv - bpv, 0.0)
    ratio = jump / rv.replace(0, np.nan)

    return pd.DataFrame(
        {"rv_cc": rv, "bpv": bpv, "jump": jump, "jump_ratio": ratio},
        index=returns.index,
    )
