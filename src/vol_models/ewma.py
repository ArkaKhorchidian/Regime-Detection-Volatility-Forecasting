"""
RiskMetrics EWMA volatility model.

The Exponentially Weighted Moving Average (EWMA) model is the simplest
parametric volatility model and serves as the baseline comparator.

Model specification (RiskMetrics, J.P. Morgan 1994):
    σ²_t = λ · σ²_{t-1} + (1-λ) · r²_{t-1}

The decay factor λ=0.94 is the industry-standard value for daily data,
calibrated by J.P. Morgan across a large cross-section of equity and FX series.

Key properties:
- Infinite memory (exponentially weighted), unlike a rolling window.
- No mean reversion: σ²_t follows an IGARCH(1,1) process with α+β=1.
- Single parameter λ; no MLE fitting required.
- Computationally trivial — O(T) per series.

Reference
---------
Morgan, J.P. (1994). RiskMetrics Technical Document (4th ed.).
J.P. Morgan & Reuters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


DEFAULT_LAMBDA: float = 0.94


class EWMAModel:
    """
    RiskMetrics EWMA volatility model.

    All internal quantities are in **variance** units (daily).
    Convert to annualised vol via :func:`src.utils.annualize_vol`.

    Parameters
    ----------
    lam : float
        Decay factor λ ∈ (0, 1). Default 0.94.
    """

    def __init__(self, lam: float = DEFAULT_LAMBDA) -> None:
        if not (0.0 < lam < 1.0):
            raise ValueError(f"λ must be in (0, 1); got {lam}")
        self.lam = lam
        self._var_series: pd.Series | None = None
        self._last_return: float | None = None

    def fit(self, returns: pd.Series) -> "EWMAModel":
        """
        Initialise the EWMA variance series from the return history.

        The initial variance σ²_0 is set to the sample variance of the first
        22 observations (one trading month), a common industry practice.

        Parameters
        ----------
        returns : pd.Series
            Daily log returns (training set).

        Returns
        -------
        self (for method chaining)
        """
        r = returns.values.astype(float)
        n = len(r)
        init_var = float(np.var(r[:22], ddof=1)) if n >= 22 else float(np.var(r, ddof=1))

        var = np.empty(n)
        var[0] = init_var
        lam = self.lam
        for t in range(1, n):
            var[t] = lam * var[t - 1] + (1.0 - lam) * r[t - 1] ** 2

        self._var_series = pd.Series(var, index=returns.index, name="ewma_var")
        # var[t] is σ²_{t|t-1}: it does not yet include r_t.  Keep the last
        # return so forecasts for T+1 can incorporate it.
        self._last_return = float(r[-1])
        return self

    def variance_series(self) -> pd.Series:
        """Return the in-sample variance estimates (daily, σ² units)."""
        if self._var_series is None:
            raise RuntimeError("Call .fit() first.")
        return self._var_series

    def forecast(self, h: int = 1) -> float:
        """
        One-step-ahead (or h-step-ahead) variance forecast.

        For EWMA the h-step forecast is constant:
            σ²_{T+h|T} = σ²_{T+1|T} = λ·σ²_T + (1-λ)·r²_T  for all h ≥ 1

        This is because EWMA is an IGARCH(1,1) process with no mean reversion.

        Parameters
        ----------
        h : int
            Forecast horizon (not used for EWMA — forecast is flat).

        Returns
        -------
        float
            Forecast variance (daily units).
        """
        if self._var_series is None:
            raise RuntimeError("Call .fit() first.")
        return self._next_variance()

    def _next_variance(self) -> float:
        """σ²_{T+1|T} = λ·σ²_{T|T-1} + (1-λ)·r_T² using the last fitted return."""
        last_var = float(self._var_series.iloc[-1])
        return self.lam * last_var + (1.0 - self.lam) * self._last_return ** 2

    def rolling_forecast(self, returns: pd.Series) -> pd.Series:
        """
        Produce one-step-ahead variance forecasts for an out-of-sample period.

        Given a return series, update the EWMA recursively and return σ²_{t|t-1}
        for each t in ``returns``.

        The model must have been fit on prior data first; the initial variance
        for the out-of-sample period is taken from the last in-sample estimate.

        Parameters
        ----------
        returns : pd.Series
            Out-of-sample daily log returns.

        Returns
        -------
        pd.Series
            One-step-ahead variance forecasts aligned with ``returns.index``.
        """
        if self._var_series is None:
            raise RuntimeError("Call .fit() first.")

        # First out-of-sample forecast must include the last in-sample return.
        prev_var = self._next_variance()
        r = returns.values.astype(float)
        lam = self.lam
        forecasts = np.empty(len(r))

        for t in range(len(r)):
            # Forecast for time t is made at time t-1 using r_{t-1}
            forecasts[t] = prev_var
            # Update for next step using current return
            prev_var = lam * prev_var + (1.0 - lam) * r[t] ** 2

        return pd.Series(forecasts, index=returns.index, name="ewma_forecast")

    def decay_weights(self, n: int) -> np.ndarray:
        """
        Return the EWMA weights for the most recent n observations.

        w_i = (1-λ) · λ^{n-1-i}  for i = 0, …, n-1
        (normalized so that weights sum to 1 minus the tail mass).

        Useful for verifying that weights sum approximately to 1.0.
        """
        i = np.arange(n)
        weights = (1.0 - self.lam) * self.lam ** (n - 1 - i)
        return weights
