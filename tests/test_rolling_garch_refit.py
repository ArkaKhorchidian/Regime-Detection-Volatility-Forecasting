"""Rolling GARCH/GJR forecasts must use new returns even between refits."""

import numpy as np
import pandas as pd
import pytest

from src.vol_models.garch import rolling_forecast_garch
from src.vol_models.gjr_garch import rolling_forecast_gjr

TRAIN = 500


@pytest.fixture(scope="module")
def returns_with_shock() -> pd.Series:
    rng = np.random.default_rng(7)
    n, omega, alpha, beta = TRAIN + 6, 2e-6, 0.08, 0.90
    r = np.empty(n)
    s2 = omega / (1 - alpha - beta)
    for t in range(n):
        r[t] = np.sqrt(s2) * rng.standard_normal()
        s2 = omega + alpha * r[t] ** 2 + beta * s2
    r[TRAIN] = -0.10  # a -10% day: first out-of-sample observation
    idx = pd.date_range("2012-01-02", periods=n, freq="B")
    return pd.Series(r, index=idx)


@pytest.mark.parametrize("fn", [rolling_forecast_garch, rolling_forecast_gjr])
def test_shock_moves_next_forecast_without_refit(fn, returns_with_shock):
    fc = fn(returns_with_shock, train_size=TRAIN, refit_every=5)
    # fc[0] is made before the shock, fc[1] after it (no refit in between).
    assert fc.iloc[1] > 5 * fc.iloc[0]


@pytest.mark.parametrize("fn", [rolling_forecast_garch, rolling_forecast_gjr])
def test_forecasts_are_not_frozen_between_refits(fn, returns_with_shock):
    fc = fn(returns_with_shock, train_size=TRAIN, refit_every=5)
    assert fc.iloc[:5].nunique() == 5


@pytest.mark.parametrize("fn", [rolling_forecast_garch, rolling_forecast_gjr])
def test_refit_steps_unchanged(fn, returns_with_shock):
    every = fn(returns_with_shock, train_size=TRAIN, refit_every=1)
    sparse = fn(returns_with_shock, train_size=TRAIN, refit_every=5)
    np.testing.assert_allclose(sparse.iloc[[0, 5]], every.iloc[[0, 5]], rtol=1e-8)
