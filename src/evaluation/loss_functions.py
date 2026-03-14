"""
Volatility forecast loss functions.

Three loss functions are standard in the empirical volatility forecasting
literature:

1. MSE (Mean Squared Error)
   - Symmetric, penalises large errors quadratically.
   - Sensitive to outliers; driven by extreme events.

2. QLIKE (Quasi-Likelihood loss)
   - Asymmetric; the standard in academic vol forecasting.
   - Theoretically motivated: it is the objective implied by a Gaussian
     quasi-maximum likelihood estimator treating σ² as the parameter.
   - Robust to the choice of realized variance proxy (Patton 2011).

3. MAE (Mean Absolute Error)
   - Symmetric, robust to outliers.
   - Easier to interpret; in same units as variance.

**Primary metric**: QLIKE — per Patton (2011) and standard practice in the
volatility forecasting literature.

References
----------
Patton, A.J. (2011). Volatility forecast comparison using imperfect volatility
  proxies. Journal of Econometrics, 160(1), 246–256.

Hansen, P.R. & Lunde, A. (2006). Consistent ranking of volatility models.
  Journal of Econometrics, 131(1-2), 97–121.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def mse(
    forecast: np.ndarray | pd.Series,
    realized: np.ndarray | pd.Series,
) -> float:
    """
    Mean Squared Error between forecast and realized variance.

    MSE = (1/T) Σ_t (h_t - σ²_t)²

    Parameters
    ----------
    forecast : array-like
        One-step-ahead variance forecasts h_t.
    realized : array-like
        Realized variance proxy σ²_t (same units as forecast).

    Returns
    -------
    float
    """
    h = np.asarray(forecast, dtype=float)
    s = np.asarray(realized, dtype=float)
    _validate_shapes(h, s)
    return float(np.mean((h - s) ** 2))


def qlike(
    forecast: np.ndarray | pd.Series,
    realized: np.ndarray | pd.Series,
) -> float:
    """
    Quasi-Likelihood (QLIKE) loss for variance forecasts.

    Patton (2011), eq. (3):
        QLIKE = (1/T) Σ_t [ σ²_t / h_t - ln(σ²_t / h_t) - 1 ]

    Properties:
    - QLIKE ≥ 0 always; QLIKE = 0 iff h_t = σ²_t for all t.
    - Robust to scaling of the realized variance proxy.
    - Penalises under-forecasting (h_t < σ²_t) more severely than
      over-forecasting; appropriate for risk management applications.

    Parameters
    ----------
    forecast : array-like
        Variance forecasts h_t > 0.
    realized : array-like
        Realized variance proxy σ²_t > 0.

    Returns
    -------
    float
    """
    h = np.asarray(forecast, dtype=float)
    s = np.asarray(realized, dtype=float)
    _validate_shapes(h, s)
    _check_positive(h, "forecast")
    _check_positive(s, "realized")
    ratio = s / h
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def mae(
    forecast: np.ndarray | pd.Series,
    realized: np.ndarray | pd.Series,
) -> float:
    """
    Mean Absolute Error between forecast and realized variance.

    MAE = (1/T) Σ_t |h_t - σ²_t|

    Parameters
    ----------
    forecast : array-like
    realized : array-like

    Returns
    -------
    float
    """
    h = np.asarray(forecast, dtype=float)
    s = np.asarray(realized, dtype=float)
    _validate_shapes(h, s)
    return float(np.mean(np.abs(h - s)))


def all_losses(
    forecast: np.ndarray | pd.Series,
    realized: np.ndarray | pd.Series,
) -> dict[str, float]:
    """
    Compute all three loss functions in one call.

    Returns
    -------
    dict with keys: "mse", "qlike", "mae"
    """
    return {
        "mse": mse(forecast, realized),
        "qlike": qlike(forecast, realized),
        "mae": mae(forecast, realized),
    }


def per_period_loss(
    forecast: np.ndarray | pd.Series,
    realized: np.ndarray | pd.Series,
    loss: str = "qlike",
) -> np.ndarray:
    """
    Return the loss at each individual time step (not the mean).

    Required by the Diebold-Mariano test which operates on per-period
    loss differentials, not on the aggregate mean.

    Parameters
    ----------
    forecast, realized : array-like
    loss : str
        One of "mse", "qlike", "mae".

    Returns
    -------
    np.ndarray of shape (T,)
    """
    h = np.asarray(forecast, dtype=float)
    s = np.asarray(realized, dtype=float)
    _validate_shapes(h, s)

    if loss == "mse":
        return (h - s) ** 2
    elif loss == "qlike":
        _check_positive(h, "forecast")
        _check_positive(s, "realized")
        ratio = s / h
        return ratio - np.log(ratio) - 1.0
    elif loss == "mae":
        return np.abs(h - s)
    else:
        raise ValueError(f"Unknown loss '{loss}'. Choose from: mse, qlike, mae.")


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _validate_shapes(a: np.ndarray, b: np.ndarray) -> None:
    if a.shape != b.shape:
        raise ValueError(
            f"forecast and realized must have the same shape; "
            f"got {a.shape} vs {b.shape}"
        )


def _check_positive(arr: np.ndarray, name: str) -> None:
    if np.any(arr <= 0):
        n_bad = int((arr <= 0).sum())
        raise ValueError(
            f"'{name}' must be strictly positive (variance > 0); "
            f"found {n_bad} non-positive values."
        )
