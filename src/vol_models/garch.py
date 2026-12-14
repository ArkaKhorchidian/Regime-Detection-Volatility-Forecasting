"""
GARCH(1,1) volatility model via Kevin Sheppard's `arch` library.

Model specification (Bollerslev 1986, eq. 8):
    r_t = μ + ε_t,   ε_t = σ_t · z_t,   z_t ~ N(0,1)
    σ²_t = ω + α · ε²_{t-1} + β · σ²_{t-1}

Constraints:
    ω > 0,  α ≥ 0,  β ≥ 0,  α + β < 1  (covariance stationarity)

Key property — volatility persistence:
    α + β ≈ 0.95–0.99 for equity indices.
    As α+β → 1, shocks have longer memory (IGARCH limit).

References
----------
Engle, R.F. (1982). Autoregressive conditional heteroscedasticity with
  estimates of the variance of UK inflation. Econometrica, 50(4), 987–1007.

Bollerslev, T. (1986). Generalised autoregressive conditional
  heteroscedasticity. Journal of Econometrics, 31(3), 307–327.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

try:
    from arch import arch_model
    from arch.univariate.base import ARCHModelResult
except ImportError as exc:
    raise ImportError("arch is required: pip install arch") from exc


@dataclass
class GARCHResult:
    """Container for a fitted GARCH(1,1) model."""

    arch_result: ARCHModelResult
    returns: pd.Series        # scaled returns used for fitting (× 100)
    model_name: str = "GARCH(1,1)"

    @property
    def params(self) -> pd.Series:
        return self.arch_result.params

    @property
    def omega(self) -> float:
        return float(self.arch_result.params["omega"])

    @property
    def alpha(self) -> float:
        return float(self.arch_result.params["alpha[1]"])

    @property
    def beta(self) -> float:
        return float(self.arch_result.params["beta[1]"])

    @property
    def persistence(self) -> float:
        """α + β — must be < 1 for covariance stationarity."""
        return self.alpha + self.beta

    @property
    def log_likelihood(self) -> float:
        return float(self.arch_result.loglikelihood)

    @property
    def aic(self) -> float:
        return float(self.arch_result.aic)

    @property
    def bic(self) -> float:
        return float(self.arch_result.bic)

    def conditional_variance(self) -> pd.Series:
        """
        In-sample conditional variance in **daily** units (not scaled by 100²).

        The arch library fits on returns × 100 so we divide σ² by 100² = 10000.
        """
        raw = self.arch_result.conditional_volatility ** 2
        return (raw / 1e4).rename("garch_var")

    def summary_table(self) -> pd.DataFrame:
        """Return parameter estimates with SEs and t-stats."""
        summ = self.arch_result.summary()
        # Return a concise DataFrame
        return pd.DataFrame(
            {
                "param": self.arch_result.params.index,
                "value": self.arch_result.params.values,
                "std_err": self.arch_result.std_err.values,
                "t_stat": self.arch_result.tvalues.values,
                "p_value": self.arch_result.pvalues.values,
            }
        )


def fit_garch(
    returns: pd.Series,
    p: int = 1,
    q: int = 1,
    dist: str = "normal",
    random_state: int = 42,
) -> GARCHResult:
    """
    Fit GARCH(p, q) to daily log returns.

    Parameters
    ----------
    returns : pd.Series
        Daily log returns (NOT scaled — scaling is done internally).
    p : int
        ARCH order (number of lagged ε² terms). Default 1.
    q : int
        GARCH order (number of lagged σ² terms). Default 1.
    dist : str
        Error distribution: "normal", "t", "skewt". Default "normal".
    random_state : int
        Random seed passed to the arch optimizer.

    Returns
    -------
    GARCHResult

    Notes
    -----
    Returns are scaled by 100 before fitting (arch library convention).
    All variance outputs are rescaled back to natural log-return units
    (divided by 10,000) in GARCHResult.conditional_variance().
    """
    scaled = returns * 100

    model = arch_model(
        scaled,
        vol="Garch",
        p=p,
        q=q,
        dist=dist,
        rescale=False,
    )
    result = model.fit(
        disp="off",
        show_warning=False,
        options={"maxiter": 1000},
    )

    return GARCHResult(arch_result=result, returns=returns)


def rolling_forecast_garch(
    returns: pd.Series,
    train_size: int,
    refit_every: int = 1,
    p: int = 1,
    q: int = 1,
    dist: str = "normal",
) -> pd.Series:
    """
    Expanding-window one-step-ahead GARCH(1,1) variance forecasts.

    The model is initially fit on ``returns[:train_size]`` and then
    re-fit every ``refit_every`` steps on the expanding training window.
    At each step a single one-step-ahead variance forecast is produced.

    Parameters
    ----------
    returns : pd.Series
        Full return series (train + test).
    train_size : int
        Initial training window size.
    refit_every : int
        How often to refit the model (default 1 = refit every step, expensive
        but most accurate; set to 21 to refit monthly).
    p, q, dist : see fit_garch.

    Returns
    -------
    pd.Series
        One-step-ahead variance forecasts for the out-of-sample period
        (index: returns.index[train_size:]).
    """
    oos_index = returns.index[train_size:]
    forecasts = np.empty(len(oos_index))
    result = None

    for i, t in enumerate(range(train_size, len(returns))):
        scaled_train = returns.iloc[:t] * 100
        model = arch_model(scaled_train, vol="Garch", p=p, q=q, dist=dist, rescale=False)
        if result is None or i % refit_every == 0:
            result = model.fit(disp="off", show_warning=False, options={"maxiter": 500})
            fc = result.forecast(horizon=1, reindex=False)
        else:
            # Between refits keep the last estimated parameters but filter the
            # variance through all returns observed up to t-1.  Calling
            # result.forecast() on the old fit would return the forecast for
            # the refit date, i.e. ignore every return since then.
            fixed = model.fix(result.params)
            fc = fixed.forecast(horizon=1, reindex=False)
        # fc.variance is in (returns × 100)² units → divide by 10000
        forecasts[i] = float(fc.variance.iloc[-1, 0]) / 1e4

    return pd.Series(forecasts, index=oos_index, name="garch_forecast")
