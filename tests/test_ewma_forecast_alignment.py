"""EWMA forecasts must incorporate the last in-sample return."""

import numpy as np
import pandas as pd
import pytest

from src.vol_models.ewma import EWMAModel


@pytest.fixture(scope="module")
def returns() -> pd.Series:
    rng = np.random.default_rng(3)
    idx = pd.date_range("2016-01-04", periods=400, freq="B")
    return pd.Series(rng.normal(0, 0.01, 400), index=idx)


def test_rolling_forecast_matches_full_sample_recursion(returns):
    train, test = returns.iloc[:300], returns.iloc[300:]
    oos = EWMAModel().fit(train).rolling_forecast(test)
    # Fitting on the whole series gives σ²_{t|t-1} for every t; the
    # out-of-sample forecasts are exactly the same recursion continued.
    full = EWMAModel().fit(returns).variance_series().iloc[300:]
    np.testing.assert_allclose(oos.values, full.values, rtol=1e-12)


def test_forecast_reacts_to_last_return(returns):
    calm = returns.copy()
    shocked = returns.copy()
    shocked.iloc[-1] = -0.10
    f_calm = EWMAModel().fit(calm).forecast()
    f_shock = EWMAModel().fit(shocked).forecast()
    assert f_shock > f_calm + 0.05 * 0.10**2


def test_forecast_formula(returns):
    m = EWMAModel(lam=0.94).fit(returns)
    expected = 0.94 * m.variance_series().iloc[-1] + 0.06 * returns.iloc[-1] ** 2
    assert m.forecast() == pytest.approx(expected, rel=1e-12)
