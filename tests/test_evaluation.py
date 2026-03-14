"""
Tests for evaluation framework: loss functions, DM test, rolling eval.

Test cases from CLAUDE.md:
- QLIKE: verify against known toy example (forecast = realized → QLIKE = 0)
- DM test: verify returns t-stat=0 and p=1.0 when loss_a == loss_b
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.loss_functions import mse, qlike, mae, all_losses, per_period_loss
from src.evaluation.dm_test import diebold_mariano, pairwise_dm_table, DMResult
from src.evaluation.rolling_eval import (
    train_test_split,
    evaluate_model,
    model_comparison_table,
    regime_conditioned_losses,
)


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

@pytest.fixture
def perfect_forecast() -> tuple[np.ndarray, np.ndarray]:
    """Forecast equals realized (no error)."""
    rv = np.abs(np.random.default_rng(1).normal(0, 1e-4, 200)) + 1e-6
    return rv.copy(), rv.copy()


@pytest.fixture
def noisy_forecast() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(2)
    rv = np.abs(rng.normal(0, 1e-4, 200)) + 1e-6
    fc = rv * (1 + rng.normal(0, 0.3, 200))
    fc = np.maximum(fc, 1e-9)
    return fc, rv


@pytest.fixture
def returns_for_eval() -> pd.Series:
    rng = np.random.default_rng(99)
    r = rng.normal(0, 0.01, 400)
    idx = pd.date_range("2015-01-02", periods=400, freq="B")
    return pd.Series(r, index=idx)


# ------------------------------------------------------------------
# Loss function tests
# ------------------------------------------------------------------

class TestLossFunctions:

    def test_qlike_perfect_forecast_is_zero(self, perfect_forecast):
        """CLAUDE.md: QLIKE = 0 when forecast = realized."""
        fc, rv = perfect_forecast
        result = qlike(fc, rv)
        np.testing.assert_allclose(result, 0.0, atol=1e-10)

    def test_qlike_non_negative(self, noisy_forecast):
        """QLIKE ≥ 0 always."""
        fc, rv = noisy_forecast
        assert qlike(fc, rv) >= 0

    def test_mse_perfect_is_zero(self, perfect_forecast):
        fc, rv = perfect_forecast
        np.testing.assert_allclose(mse(fc, rv), 0.0, atol=1e-20)

    def test_mae_perfect_is_zero(self, perfect_forecast):
        fc, rv = perfect_forecast
        np.testing.assert_allclose(mae(fc, rv), 0.0, atol=1e-20)

    def test_mse_non_negative(self, noisy_forecast):
        fc, rv = noisy_forecast
        assert mse(fc, rv) >= 0

    def test_mae_non_negative(self, noisy_forecast):
        fc, rv = noisy_forecast
        assert mae(fc, rv) >= 0

    def test_all_losses_keys(self, noisy_forecast):
        fc, rv = noisy_forecast
        losses = all_losses(fc, rv)
        assert set(losses.keys()) == {"mse", "qlike", "mae"}

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="same shape"):
            mse(np.ones(5), np.ones(6))

    def test_qlike_non_positive_forecast_raises(self):
        rv = np.ones(5) * 1e-4
        fc = np.array([-1e-4, 1e-4, 1e-4, 1e-4, 1e-4])
        with pytest.raises(ValueError, match="strictly positive"):
            qlike(fc, rv)

    def test_per_period_length(self, noisy_forecast):
        fc, rv = noisy_forecast
        pp = per_period_loss(fc, rv, loss="qlike")
        assert len(pp) == len(fc)

    def test_per_period_qlike_mean_equals_qlike(self, noisy_forecast):
        fc, rv = noisy_forecast
        pp = per_period_loss(fc, rv, loss="qlike")
        np.testing.assert_allclose(pp.mean(), qlike(fc, rv), rtol=1e-10)

    def test_per_period_invalid_loss_raises(self, noisy_forecast):
        fc, rv = noisy_forecast
        with pytest.raises(ValueError, match="Unknown loss"):
            per_period_loss(fc, rv, loss="huber")

    def test_qlike_penalises_underforecast_more_than_over(self):
        """
        QLIKE is asymmetric: under-forecasting (h < σ²) is penalised more
        than over-forecasting by the same ratio.
        """
        realized = np.array([1e-4])
        # Under-forecast: h = 0.5 × realized
        q_under = qlike(np.array([5e-5]), realized)
        # Over-forecast: h = 2 × realized
        q_over = qlike(np.array([2e-4]), realized)
        assert q_under > q_over


# ------------------------------------------------------------------
# Diebold-Mariano tests
# ------------------------------------------------------------------

class TestDieboldMariano:

    def test_identical_losses_dm_near_zero(self):
        """CLAUDE.md: DM t-stat ≈ 0 and p ≈ 1.0 when loss_a == loss_b."""
        rng = np.random.default_rng(7)
        loss = np.abs(rng.normal(0, 1, 300))
        result = diebold_mariano(loss, loss, h=1)
        np.testing.assert_allclose(result.dm_stat, 0.0, atol=1e-8)
        np.testing.assert_allclose(result.p_value, 1.0, atol=1e-8)

    def test_dm_result_namedtuple(self):
        rng = np.random.default_rng(8)
        la = np.abs(rng.normal(0, 1, 200))
        lb = la * 1.1
        result = diebold_mariano(la, lb)
        assert isinstance(result, DMResult)

    def test_better_model_positive_dm_means_b_better(self):
        rng = np.random.default_rng(9)
        la = np.abs(rng.normal(1.0, 0.1, 500))  # model A has higher loss
        lb = np.abs(rng.normal(0.5, 0.1, 500))  # model B is better
        result = diebold_mariano(la, lb)
        # DM stat > 0 means A is worse than B
        assert result.dm_stat > 0

    def test_dm_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="same length"):
            diebold_mariano(np.ones(10), np.ones(11))

    def test_dm_p_value_in_zero_one(self):
        rng = np.random.default_rng(10)
        la = rng.exponential(1.0, 200)
        lb = rng.exponential(1.2, 200)
        result = diebold_mariano(la, lb)
        assert 0.0 <= result.p_value <= 1.0

    def test_pairwise_dm_table_shape(self):
        rng = np.random.default_rng(11)
        loss_dict = {
            "EWMA": rng.exponential(1.0, 200),
            "GARCH": rng.exponential(0.9, 200),
            "HAR": rng.exponential(0.8, 200),
        }
        df = pairwise_dm_table(loss_dict)
        assert df.shape == (3, 3)

    def test_pairwise_dm_diagonal_is_nan(self):
        rng = np.random.default_rng(12)
        loss_dict = {
            "A": rng.exponential(1.0, 200),
            "B": rng.exponential(0.9, 200),
        }
        df = pairwise_dm_table(loss_dict)
        assert np.isnan(df.loc["A", "A"])
        assert np.isnan(df.loc["B", "B"])

    def test_dm_is_significant_method(self):
        rng = np.random.default_rng(13)
        # Very different losses → should be significant
        la = np.ones(500) * 2.0 + rng.normal(0, 0.01, 500)
        lb = np.ones(500) * 0.1 + rng.normal(0, 0.01, 500)
        result = diebold_mariano(la, lb)
        assert result.is_significant(alpha=0.05)


# ------------------------------------------------------------------
# Rolling evaluation tests
# ------------------------------------------------------------------

class TestRollingEval:

    def test_train_test_split_sizes(self, returns_for_eval):
        train, test = train_test_split(returns_for_eval, train_frac=0.7)
        assert len(train) == int(len(returns_for_eval) * 0.7)
        assert len(train) + len(test) == len(returns_for_eval)

    def test_train_test_no_overlap(self, returns_for_eval):
        train, test = train_test_split(returns_for_eval)
        assert len(train.index.intersection(test.index)) == 0

    def test_train_test_chronological(self, returns_for_eval):
        train, test = train_test_split(returns_for_eval)
        assert train.index.max() < test.index.min()

    def test_evaluate_model_keys(self, returns_for_eval):
        rng = np.random.default_rng(14)
        rv = (returns_for_eval ** 2)
        fc = pd.Series(
            np.abs(rng.normal(rv.mean(), rv.std(), len(rv))) + 1e-8,
            index=rv.index,
        )
        result = evaluate_model(fc, rv, model_name="test_model")
        assert set(result.keys()) == {"model", "n_obs", "mse", "qlike", "mae"}
        assert result["model"] == "test_model"
        assert result["n_obs"] == len(rv)

    def test_model_comparison_table_columns(self, returns_for_eval):
        rng = np.random.default_rng(15)
        rv = (returns_for_eval ** 2).rename("rv")
        fc1 = pd.Series(np.abs(rng.normal(1e-4, 2e-5, len(rv))) + 1e-8, index=rv.index)
        fc2 = pd.Series(np.abs(rng.normal(1e-4, 3e-5, len(rv))) + 1e-8, index=rv.index)
        table = model_comparison_table({"ModelA": fc1, "ModelB": fc2}, rv)
        assert "QLIKE" in table.columns
        assert "Rank" in table.columns
        assert len(table) == 2

    def test_model_comparison_ranks_ascending(self, returns_for_eval):
        rng = np.random.default_rng(16)
        rv = (returns_for_eval ** 2).rename("rv")
        # ModelA has lower QLIKE loss (better forecasts close to rv)
        fc1 = rv * (1 + rng.normal(0, 0.05, len(rv)))
        fc1 = fc1.clip(lower=1e-9)
        fc2 = rv * (1 + rng.normal(0, 0.5, len(rv)))
        fc2 = fc2.clip(lower=1e-9)
        table = model_comparison_table({"ModelA": fc1, "ModelB": fc2}, rv)
        ranks = table["Rank"].tolist()
        assert ranks == sorted(ranks)

    def test_regime_conditioned_losses_shape(self, returns_for_eval):
        rng = np.random.default_rng(17)
        rv = (returns_for_eval ** 2)
        fc = pd.Series(np.abs(rng.normal(rv.mean(), rv.std() * 0.1, len(rv))) + 1e-8, index=rv.index)
        regimes = pd.Series(
            np.where(np.arange(len(rv)) < len(rv) // 2, "low_vol", "high_vol"),
            index=rv.index,
        )
        table = regime_conditioned_losses({"Model": fc}, rv, regimes)
        assert table.shape[0] == 1  # one model
        assert "low_vol" in table.columns
        assert "high_vol" in table.columns
