"""
GJR-GARCH volatility model — asymmetric GARCH for the leverage effect.

Model specification (Glosten, Jagannathan & Runkle 1993, eq. 3):
    σ²_t = ω + (α + γ · I_{t-1}) · ε²_{t-1} + β · σ²_{t-1}

where  I_{t-1} = 1  if  ε_{t-1} < 0  (negative shock / bad news)
       I_{t-1} = 0  if  ε_{t-1} ≥ 0  (positive shock / good news)

Interpretation of γ:
    γ > 0: negative shocks amplify variance more than positive shocks
           of the same magnitude. This is the **leverage effect** documented
           for equity indices: bad news → higher forward vol.
    γ = 0: GJR-GARCH collapses to standard GARCH(1,1).

Constraints:
    ω > 0,  α ≥ 0,  β ≥ 0,  γ ≥ 0
    α + β + γ/2 < 1  (covariance stationarity for GJR-GARCH)

References
----------
Glosten, L., Jagannathan, R. & Runkle, D. (1993). On the relation between
  the expected value and the volatility of the nominal excess return on stocks.
  Journal of Finance, 48(5), 1779–1801.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    from arch import arch_model
    from arch.univariate.base import ARCHModelResult
except ImportError as exc:
    raise ImportError("arch is required: pip install arch") from exc


@dataclass
class GJRGARCHResult:
    """Container for a fitted GJR-GARCH model."""

    arch_result: ARCHModelResult
    returns: pd.Series
    model_name: str = "GJR-GARCH(1,1,1)"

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
    def gamma(self) -> float:
        """
        Leverage coefficient γ. Should be positive and statistically
        significant for equity indices.
        """
        return float(self.arch_result.params["gamma[1]"])

    @property
    def beta(self) -> float:
        return float(self.arch_result.params["beta[1]"])

    @property
    def persistence(self) -> float:
        """
        Effective persistence for GJR-GARCH:
            α + β + γ/2

        The γ/2 term arises because I_{t-1} = 1 with probability 1/2
        for a symmetric return distribution.
        """
        return self.alpha + self.beta + self.gamma / 2.0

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
        """In-sample conditional variance in daily units (natural log-return scale)."""
        raw = self.arch_result.conditional_volatility ** 2
        return (raw / 1e4).rename("gjr_garch_var")

    def summary_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "param": self.arch_result.params.index,
                "value": self.arch_result.params.values,
                "std_err": self.arch_result.std_err.values,
                "t_stat": self.arch_result.tvalues.values,
                "p_value": self.arch_result.pvalues.values,
            }
        )


def fit_gjr_garch(
    returns: pd.Series,
    p: int = 1,
    o: int = 1,
    q: int = 1,
    dist: str = "normal",
) -> GJRGARCHResult:
    """
    Fit GJR-GARCH(p, o, q) to daily log returns.

    In the arch library, the asymmetric order is specified via ``o``.
    The standard GJR-GARCH(1,1,1) has p=1, o=1, q=1.

    Parameters
    ----------
    returns : pd.Series
        Daily log returns.
    p : int
        ARCH order. Default 1.
    o : int
        Asymmetric (leverage) order. Default 1.
    q : int
        GARCH order. Default 1.
    dist : str
        Error distribution: "normal", "t", "skewt".

    Returns
    -------
    GJRGARCHResult
    """
    scaled = returns * 100

    model = arch_model(
        scaled,
        vol="GARCH",
        p=p,
        o=o,
        q=q,
        dist=dist,
        rescale=False,
    )
    result = model.fit(
        disp="off",
        show_warning=False,
        options={"maxiter": 1000},
    )

    return GJRGARCHResult(arch_result=result, returns=returns)


def rolling_forecast_gjr(
    returns: pd.Series,
    train_size: int,
    refit_every: int = 1,
    p: int = 1,
    o: int = 1,
    q: int = 1,
    dist: str = "normal",
) -> pd.Series:
    """
    Expanding-window one-step-ahead GJR-GARCH variance forecasts.

    Parameters
    ----------
    returns : pd.Series
        Full return series (train + test).
    train_size : int
        Initial training window size.
    refit_every : int
        Refit frequency (steps). Default 1.
    p, o, q, dist : see fit_gjr_garch.

    Returns
    -------
    pd.Series
        One-step-ahead variance forecasts for returns.index[train_size:].
    """
    oos_index = returns.index[train_size:]
    forecasts = np.empty(len(oos_index))
    result = None

    for i, t in enumerate(range(train_size, len(returns))):
        scaled_train = returns.iloc[:t] * 100
        model = arch_model(
            scaled_train, vol="GARCH", p=p, o=o, q=q, dist=dist, rescale=False
        )
        if result is None or i % refit_every == 0:
            result = model.fit(disp="off", show_warning=False, options={"maxiter": 500})
            fc = result.forecast(horizon=1, reindex=False)
        else:
            # Between refits keep the last estimated parameters but filter the
            # variance through all returns observed up to t-1 (see garch.py).
            fixed = model.fix(result.params)
            fc = fixed.forecast(horizon=1, reindex=False)
        forecasts[i] = float(fc.variance.iloc[-1, 0]) / 1e4

    return pd.Series(forecasts, index=oos_index, name="gjr_garch_forecast")
