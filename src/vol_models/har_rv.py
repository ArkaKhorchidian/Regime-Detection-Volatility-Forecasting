"""
HAR-RV (Heterogeneous Autoregression on Realized Variance) model.

Model specification (Corsi 2009, eq. 7):
    RV_d[t] = α + β_d · RV_d[t-1] + β_w · RV_w[t-1] + β_m · RV_m[t-1] + ε[t]

where:
    RV_d[t]   = daily realized variance at time t
    RV_w[t-1] = average daily RV over the past 5 trading days (1 week)
    RV_m[t-1] = average daily RV over the past 22 trading days (1 month)

Estimated by OLS (statsmodels). The model is linear and therefore admits
exact OLS inference. No iterative optimization is required.

Economic motivation (the heterogeneous market hypothesis):
    - Short-term traders respond to daily shocks  → β_d captures daily momentum
    - Weekly rebalancers respond to 5-day trends  → β_w captures medium-term clustering
    - Monthly allocators respond to monthly trends → β_m captures long-memory

This multi-scale structure is why HAR-RV captures the long-memory property
of realized variance without the computational overhead of fractionally
integrated GARCH models.

Reference
---------
Corsi, F. (2009). A simple approximate long-memory model for realized volatility.
  Journal of Financial Econometrics, 7(2), 174–196.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

try:
    import statsmodels.api as sm
    from statsmodels.regression.linear_model import RegressionResultsWrapper
except ImportError as exc:
    raise ImportError("statsmodels is required: pip install statsmodels") from exc


DAILY_WINDOW: int = 1
WEEKLY_WINDOW: int = 5
MONTHLY_WINDOW: int = 22


def har_features(rv: pd.Series) -> pd.DataFrame:
    """
    Construct HAR-RV feature matrix from a daily realized variance series.

    Features are lagged one period so that RV_d[t-1], RV_w[t-1], RV_m[t-1]
    do NOT contain any information from time t. No look-ahead contamination.

    Parameters
    ----------
    rv : pd.Series
        Daily realized variance (proxy or proper intraday RV).

    Returns
    -------
    pd.DataFrame
        Columns: rv_d (daily lag), rv_w (weekly average lag), rv_m (monthly lag).
        NaN rows at the start (due to rolling windows) are dropped.

    Notes
    -----
    rv_w and rv_m are simple arithmetic averages (not sums) over the respective
    windows, consistent with the original Corsi (2009) specification.
    """
    df = pd.DataFrame(index=rv.index)
    df["rv_d"] = rv.shift(1)                         # RV_{t-1}
    df["rv_w"] = rv.shift(1).rolling(WEEKLY_WINDOW).mean()   # avg RV_{t-5:t-1}
    df["rv_m"] = rv.shift(1).rolling(MONTHLY_WINDOW).mean()  # avg RV_{t-22:t-1}
    return df.dropna()


@dataclass
class HARRVResult:
    """Container for a fitted HAR-RV OLS model."""

    ols_result: RegressionResultsWrapper
    rv_train: pd.Series       # training RV used for fitting
    model_name: str = "HAR-RV"

    @property
    def params(self) -> pd.Series:
        return self.ols_result.params

    @property
    def alpha(self) -> float:
        return float(self.ols_result.params["const"])

    @property
    def beta_d(self) -> float:
        return float(self.ols_result.params["rv_d"])

    @property
    def beta_w(self) -> float:
        return float(self.ols_result.params["rv_w"])

    @property
    def beta_m(self) -> float:
        return float(self.ols_result.params["rv_m"])

    @property
    def r_squared(self) -> float:
        return float(self.ols_result.rsquared)

    @property
    def r_squared_adj(self) -> float:
        return float(self.ols_result.rsquared_adj)

    @property
    def log_likelihood(self) -> float:
        return float(self.ols_result.llf)

    @property
    def aic(self) -> float:
        return float(self.ols_result.aic)

    @property
    def bic(self) -> float:
        return float(self.ols_result.bic)

    def in_sample_forecast(self) -> pd.Series:
        """
        In-sample fitted values (σ²_t estimates on the training set).
        """
        X = har_features(self.rv_train)
        X_const = sm.add_constant(X)
        fitted = self.ols_result.predict(X_const)
        return pd.Series(fitted.values, index=X.index, name="har_rv_insample")

    def summary_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "param": self.ols_result.params.index,
                "value": self.ols_result.params.values,
                "std_err": self.ols_result.bse.values,
                "t_stat": self.ols_result.tvalues.values,
                "p_value": self.ols_result.pvalues.values,
            }
        )


def fit_har_rv(rv: pd.Series) -> HARRVResult:
    """
    Fit the HAR-RV model by OLS.

    Parameters
    ----------
    rv : pd.Series
        Daily realized variance (training set).

    Returns
    -------
    HARRVResult

    Notes
    -----
    Heteroscedasticity-consistent (HC3) standard errors are used because
    the residuals of an RV regression are typically heteroscedastic.
    """
    X = har_features(rv)
    y = rv.reindex(X.index)

    X_const = sm.add_constant(X)
    model = sm.OLS(y, X_const)
    result = model.fit(cov_type="HC3")

    return HARRVResult(ols_result=result, rv_train=rv)


def rolling_forecast_har(
    rv: pd.Series,
    train_size: int,
    refit_every: int = 1,
) -> pd.Series:
    """
    Expanding-window one-step-ahead HAR-RV variance forecasts.

    Parameters
    ----------
    rv : pd.Series
        Full realized variance series (train + test).
    train_size : int
        Initial training window size (number of obs).
    refit_every : int
        Refit frequency in steps. Default 1 = refit every period.
        Set to 22 for monthly refitting.

    Returns
    -------
    pd.Series
        One-step-ahead variance forecasts for rv.index[train_size:].
    """
    oos_index = rv.index[train_size:]
    forecasts = np.empty(len(oos_index))
    har_result = None

    for i, t in enumerate(range(train_size, len(rv))):
        if har_result is None or i % refit_every == 0:
            train_rv = rv.iloc[:t]
            har_result = fit_har_rv(train_rv)

        # Build the single feature row for time t
        # Features use information up to t-1 (no look-ahead)
        rv_d = float(rv.iloc[t - 1])
        rv_w = float(rv.iloc[max(0, t - WEEKLY_WINDOW) : t].mean())
        rv_m = float(rv.iloc[max(0, t - MONTHLY_WINDOW) : t].mean())

        x_new = np.array([1.0, rv_d, rv_w, rv_m])
        fc = float(x_new @ har_result.params.values)
        forecasts[i] = max(fc, 1e-10)  # floor at zero — variances must be positive

    return pd.Series(forecasts, index=oos_index, name="har_rv_forecast")
