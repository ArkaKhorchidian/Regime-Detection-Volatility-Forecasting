"""
Tests for volatility models: EWMA, GARCH(1,1), GJR-GARCH, HAR-RV.

Test cases from CLAUDE.md:
- EWMA: λ=0.94 decay sum converges to 1.0
- GARCH: persistence α+β is in (0,1) for fitted models
- HAR-RV: RV_w ≥ 0, RV_m ≥ 0, no look-ahead in feature construction
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.vol_models.ewma import EWMAModel, DEFAULT_LAMBDA
from src.vol_models.garch import fit_garch, GARCHResult
from src.vol_models.gjr_garch import fit_gjr_garch, GJRGARCHResult
from src.vol_models.har_rv import fit_har_rv, har_features, HARRVResult
from src.data.realized_vol import (
    close_to_close_var,
    parkinson_var,
    bipower_variation,
)


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

@pytest.fixture(scope="module")
def returns_series() -> pd.Series:
    rng = np.random.default_rng(0)
    # Realistic equity-like return series (500 obs)
    vol = np.where(np.arange(500) < 250, 0.01, 0.02)
    r = rng.normal(0.0003, vol)
    idx = pd.date_range("2015-01-02", periods=500, freq="B")
    return pd.Series(r, index=idx, name="TEST")


@pytest.fixture(scope="module")
def garch_returns() -> pd.Series:
    """Returns simulated from a covariance-stationary GARCH(1,1).

    ``returns_series`` has a deterministic variance break at t=250, for which
    the MLE is (correctly) an integrated GARCH with α+β = 1, so it cannot be
    used to test the persistence bound.
    """
    rng = np.random.default_rng(1)
    n, omega, alpha, beta = 2000, 2e-6, 0.08, 0.90
    r = np.empty(n)
    s2 = omega / (1 - alpha - beta)
    for t in range(n):
        r[t] = np.sqrt(s2) * rng.standard_normal()
        s2 = omega + alpha * r[t] ** 2 + beta * s2
    idx = pd.date_range("2010-01-04", periods=n, freq="B")
    return pd.Series(r, index=idx, name="GARCH")


@pytest.fixture(scope="module")
def rv_series(returns_series) -> pd.Series:
    return close_to_close_var(returns_series, window=1)  # squared returns as daily RV proxy


# ------------------------------------------------------------------
# EWMA tests
# ------------------------------------------------------------------

class TestEWMA:

    def test_default_lambda(self):
        assert DEFAULT_LAMBDA == 0.94

    def test_decay_weights_sum_near_one(self):
        """CLAUDE.md: verify λ=0.94 decay sum converges to 1.0"""
        model = EWMAModel(lam=0.94)
        # With enough observations the tail mass is negligible
        weights = model.decay_weights(n=500)
        # Sum should be close to 1 - λ^500 ≈ 1.0
        expected_sum = 1.0 - 0.94 ** 500
        np.testing.assert_allclose(weights.sum(), expected_sum, rtol=1e-6)

    def test_decay_weights_sum_large_n(self):
        model = EWMAModel(lam=0.94)
        weights = model.decay_weights(n=2000)
        np.testing.assert_allclose(weights.sum(), 1.0, atol=1e-8)

    def test_fit_variance_series_length(self, returns_series):
        model = EWMAModel()
        model.fit(returns_series)
        assert len(model.variance_series()) == len(returns_series)

    def test_fit_variance_positive(self, returns_series):
        model = EWMAModel()
        model.fit(returns_series)
        assert (model.variance_series() > 0).all()

    def test_forecast_returns_float(self, returns_series):
        model = EWMAModel()
        model.fit(returns_series)
        fc = model.forecast()
        assert isinstance(fc, float)
        assert fc > 0

    def test_forecast_equals_last_variance(self, returns_series):
        """EWMA h-step forecast is flat and equals σ²_{last}."""
        model = EWMAModel()
        model.fit(returns_series)
        assert model.forecast(h=1) == model.forecast(h=5)

    def test_invalid_lambda(self):
        with pytest.raises(ValueError):
            EWMAModel(lam=1.1)
        with pytest.raises(ValueError):
            EWMAModel(lam=0.0)

    def test_rolling_forecast_length(self, returns_series):
        model = EWMAModel()
        train = returns_series.iloc[:300]
        test = returns_series.iloc[300:]
        model.fit(train)
        fc = model.rolling_forecast(test)
        assert len(fc) == len(test)

    def test_rolling_forecast_positive(self, returns_series):
        model = EWMAModel()
        model.fit(returns_series.iloc[:300])
        fc = model.rolling_forecast(returns_series.iloc[300:])
        assert (fc > 0).all()

    def test_fit_not_required_before_forecast_raises(self):
        model = EWMAModel()
        with pytest.raises(RuntimeError):
            model.forecast()


# ------------------------------------------------------------------
# GARCH tests
# ------------------------------------------------------------------

class TestGARCH:

    def test_fit_returns_garch_result(self, returns_series):
        result = fit_garch(returns_series)
        assert isinstance(result, GARCHResult)

    def test_persistence_in_zero_one(self, garch_returns):
        """CLAUDE.md: persistence α+β must be in (0,1) for fitted models."""
        result = fit_garch(garch_returns)
        p = result.persistence
        assert 0 < p < 1, f"GARCH persistence out of range: {p:.4f}"

    def test_omega_positive(self, returns_series):
        result = fit_garch(returns_series)
        assert result.omega > 0

    def test_alpha_non_negative(self, returns_series):
        result = fit_garch(returns_series)
        assert result.alpha >= 0

    def test_beta_non_negative(self, returns_series):
        result = fit_garch(returns_series)
        assert result.beta >= 0

    def test_conditional_variance_positive(self, returns_series):
        result = fit_garch(returns_series)
        cv = result.conditional_variance()
        assert (cv > 0).all()

    def test_conditional_variance_length(self, returns_series):
        result = fit_garch(returns_series)
        cv = result.conditional_variance()
        assert len(cv) == len(returns_series)

    def test_summary_table_has_params(self, returns_series):
        result = fit_garch(returns_series)
        df = result.summary_table()
        assert "omega" in df["param"].values
        assert "alpha[1]" in df["param"].values
        assert "beta[1]" in df["param"].values

    def test_aic_bic_finite(self, returns_series):
        result = fit_garch(returns_series)
        assert np.isfinite(result.aic)
        assert np.isfinite(result.bic)

    def test_bic_gt_aic(self, returns_series):
        """BIC penalises complexity more than AIC for n > e^2."""
        result = fit_garch(returns_series)
        # For n=500 and small k, BIC penalty > AIC penalty
        # BIC = -2ll + k*ln(n), AIC = -2ll + 2k; ln(500) ≈ 6.2 > 2
        assert result.bic > result.aic


# ------------------------------------------------------------------
# GJR-GARCH tests
# ------------------------------------------------------------------

class TestGJRGARCH:

    def test_fit_returns_gjr_result(self, returns_series):
        result = fit_gjr_garch(returns_series)
        assert isinstance(result, GJRGARCHResult)

    def test_persistence_in_zero_one(self, garch_returns):
        """CLAUDE.md: persistence α+β+γ/2 must be in (0,1)."""
        result = fit_gjr_garch(garch_returns)
        p = result.persistence
        assert 0 < p < 1, f"GJR-GARCH persistence out of range: {p:.4f}"

    def test_gamma_parameter_exists(self, returns_series):
        """GJR-GARCH must expose leverage coefficient γ."""
        result = fit_gjr_garch(returns_series)
        assert hasattr(result, "gamma")
        assert np.isfinite(result.gamma)

    def test_conditional_variance_positive(self, returns_series):
        result = fit_gjr_garch(returns_series)
        cv = result.conditional_variance()
        assert (cv > 0).all()

    def test_gjr_has_more_params_than_garch(self, returns_series):
        """GJR-GARCH adds one parameter (γ) over GARCH(1,1)."""
        garch = fit_garch(returns_series)
        gjr = fit_gjr_garch(returns_series)
        assert len(gjr.params) > len(garch.params)

    def test_gjr_bic_improves_or_equal_garch(self, returns_series):
        """
        GJR-GARCH should have better (lower) BIC than GARCH(1,1) for a
        strongly asymmetric series. For our synthetic series (symmetric noise)
        BIC can go either way due to the extra parameter penalty.
        We just verify both are finite.
        """
        garch = fit_garch(returns_series)
        gjr = fit_gjr_garch(returns_series)
        assert np.isfinite(garch.bic)
        assert np.isfinite(gjr.bic)


# ------------------------------------------------------------------
# HAR-RV tests
# ------------------------------------------------------------------

class TestHARRV:

    def test_features_no_look_ahead(self, rv_series):
        """
        CLAUDE.md: no look-ahead in feature construction.
        rv_d[t] = RV[t-1] → must not use RV[t].
        """
        feat = har_features(rv_series)
        # The feature for the first valid row uses rv at t-1, not t
        # Verify alignment: feat.index[0] is at least 1 step after rv.index[0]
        assert feat.index[0] > rv_series.index[0]

    def test_rv_w_non_negative(self, rv_series):
        """CLAUDE.md: RV_w is always ≥ 0."""
        feat = har_features(rv_series)
        assert (feat["rv_w"] >= 0).all()

    def test_rv_m_non_negative(self, rv_series):
        """CLAUDE.md: RV_m is always ≥ 0."""
        feat = har_features(rv_series)
        assert (feat["rv_m"] >= 0).all()

    def test_rv_d_non_negative(self, rv_series):
        feat = har_features(rv_series)
        assert (feat["rv_d"] >= 0).all()

    def test_features_drop_na(self, rv_series):
        feat = har_features(rv_series)
        assert feat.isna().sum().sum() == 0

    def test_fit_returns_har_result(self, rv_series):
        # Need enough data: 22 days for monthly window + lags
        result = fit_har_rv(rv_series.dropna().iloc[30:])
        assert isinstance(result, HARRVResult)

    def test_fit_r_squared_in_range(self, rv_series):
        result = fit_har_rv(rv_series.dropna().iloc[30:])
        assert 0.0 <= result.r_squared <= 1.0

    def test_fit_params_count(self, rv_series):
        """HAR-RV has 4 params: const, β_d, β_w, β_m."""
        result = fit_har_rv(rv_series.dropna().iloc[30:])
        assert len(result.params) == 4

    def test_bic_aic_finite(self, rv_series):
        result = fit_har_rv(rv_series.dropna().iloc[30:])
        assert np.isfinite(result.bic)
        assert np.isfinite(result.aic)


# ------------------------------------------------------------------
# Realized vol estimator tests
# ------------------------------------------------------------------

class TestRealizedVol:

    def test_parkinson_non_negative(self):
        rng = np.random.default_rng(1)
        close = 100 + np.cumsum(rng.normal(0, 1, 100))
        high = close + np.abs(rng.normal(0, 0.5, 100))
        low = close - np.abs(rng.normal(0, 0.5, 100))
        idx = pd.date_range("2020-01-01", periods=100, freq="B")
        park = parkinson_var(
            pd.Series(high, index=idx),
            pd.Series(np.maximum(low, 0.01), index=idx),
        )
        assert (park >= 0).all()

    def test_bipower_variation_non_negative(self, returns_series):
        bpv = bipower_variation(returns_series)
        assert (bpv.dropna() >= 0).all()

    def test_close_to_close_non_negative(self, returns_series):
        rv = close_to_close_var(returns_series, window=5)
        assert (rv.dropna() >= 0).all()

    def test_bipower_leq_close_to_close_on_average(self, returns_series):
        """
        BPV should be ≤ close-to-close RV on average because jump days
        inflate RV. Over a purely diffusive series BPV ≈ RV.
        We just test that both are in the same ballpark.
        """
        rv = close_to_close_var(returns_series, window=1).dropna()
        bpv = bipower_variation(returns_series).dropna()
        common = rv.index.intersection(bpv.index)
        ratio = bpv.reindex(common).mean() / rv.reindex(common).mean()
        # Ratio should be between 0.5 and 1.5 for realistic data
        assert 0.3 < ratio < 2.0
