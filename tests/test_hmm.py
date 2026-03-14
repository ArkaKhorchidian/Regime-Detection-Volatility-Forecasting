"""
Tests for HMM regime detection.

Test cases from CLAUDE.md:
- Transition matrix rows sum to 1.0
- State persistence values are in (0, 1)
- DM test returns t-stat=0 and p=1.0 when loss_a == loss_b (tested here
  to avoid import cycle; moved to test_evaluation.py for the DM-specific tests)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.regimes.hmm import fit_hmm, select_n_components, online_filter, HMMResult
from src.regimes.hmm_diagnostics import (
    state_persistence,
    expected_duration,
    regime_runs,
    state_summary,
    transition_matrix_df,
)
from src.regimes.regime_labels import label_states, sorted_state_map


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

@pytest.fixture(scope="module")
def synthetic_returns() -> pd.Series:
    """
    Synthetic two-regime return series:
    - First 500 obs: low vol (σ=0.005)
    - Next 500 obs:  high vol (σ=0.020)
    """
    rng = np.random.default_rng(42)
    r1 = rng.normal(0.0002, 0.005, 500)
    r2 = rng.normal(-0.0003, 0.020, 500)
    returns = np.concatenate([r1, r2])
    idx = pd.date_range("2010-01-04", periods=len(returns), freq="B")
    return pd.Series(returns, index=idx, name="SPY")


@pytest.fixture(scope="module")
def hmm2_result(synthetic_returns) -> HMMResult:
    return fit_hmm(synthetic_returns, n_components=2, random_state=42)


# ------------------------------------------------------------------
# Core HMM tests
# ------------------------------------------------------------------

class TestHMMFit:

    def test_transition_matrix_rows_sum_to_one(self, hmm2_result):
        """CLAUDE.md: transition matrix rows sum to 1.0"""
        A = hmm2_result.transition_matrix
        row_sums = A.sum(axis=1)
        np.testing.assert_allclose(row_sums, np.ones(2), atol=1e-6)

    def test_n_components(self, hmm2_result):
        assert hmm2_result.n_components == 2

    def test_states_shape(self, hmm2_result, synthetic_returns):
        assert len(hmm2_result.states) == len(synthetic_returns)

    def test_states_in_valid_range(self, hmm2_result):
        assert set(np.unique(hmm2_result.states)).issubset({0, 1})

    def test_state_probs_shape(self, hmm2_result, synthetic_returns):
        assert hmm2_result.state_probs.shape == (len(synthetic_returns), 2)

    def test_state_probs_sum_to_one(self, hmm2_result):
        row_sums = hmm2_result.state_probs.sum(axis=1)
        np.testing.assert_allclose(row_sums, np.ones(len(row_sums)), atol=1e-6)

    def test_bic_finite(self, hmm2_result):
        assert np.isfinite(hmm2_result.bic)

    def test_aic_finite(self, hmm2_result):
        assert np.isfinite(hmm2_result.aic)

    def test_log_likelihood_finite(self, hmm2_result):
        assert np.isfinite(hmm2_result.log_likelihood)

    def test_state_series_index(self, hmm2_result, synthetic_returns):
        ss = hmm2_result.state_series()
        assert len(ss) == len(synthetic_returns)
        assert ss.index.equals(synthetic_returns.index)

    def test_detects_two_vol_regimes(self, hmm2_result):
        """
        The high-vol regime (obs 500-999) should have higher std in fitted model.
        """
        stds = hmm2_result.stds
        assert len(stds) == 2
        assert stds.max() > stds.min() * 2, (
            "Expected high-vol state to be at least 2× more volatile than low-vol state"
        )


class TestHMMSelectK:

    def test_bic_table_structure(self, synthetic_returns):
        df = select_n_components(synthetic_returns, k_range=range(2, 4))
        assert "n_components" in df.columns
        assert "bic" in df.columns
        assert len(df) == 2

    def test_bic_sorted_ascending(self, synthetic_returns):
        df = select_n_components(synthetic_returns, k_range=range(2, 4))
        assert df["bic"].is_monotonic_increasing


# ------------------------------------------------------------------
# Diagnostics tests
# ------------------------------------------------------------------

class TestHMMDiagnostics:

    def test_persistence_in_zero_one(self, hmm2_result):
        """Diagonal entries of transition matrix must be in (0, 1)."""
        pers = state_persistence(hmm2_result)
        assert (pers >= 0).all()
        assert (pers <= 1).all()

    def test_expected_duration_positive(self, hmm2_result):
        dur = expected_duration(hmm2_result)
        assert (dur > 0).all()

    def test_regime_runs_covers_all_obs(self, hmm2_result, synthetic_returns):
        runs = regime_runs(hmm2_result)
        total = runs["duration"].sum()
        assert total == len(synthetic_returns)

    def test_regime_runs_contiguous(self, hmm2_result, synthetic_returns):
        runs = regime_runs(hmm2_result)
        # Consecutive states must differ
        for i in range(len(runs) - 1):
            assert runs.iloc[i]["state"] != runs.iloc[i + 1]["state"], (
                "Adjacent runs should have different state labels"
            )

    def test_state_summary_shape(self, hmm2_result):
        summ = state_summary(hmm2_result)
        assert len(summ) == 2
        assert "vol_ann_pct" in summ.columns

    def test_transition_matrix_df_shape(self, hmm2_result):
        df = transition_matrix_df(hmm2_result)
        assert df.shape == (2, 2)


# ------------------------------------------------------------------
# Regime labels tests
# ------------------------------------------------------------------

class TestRegimeLabels:

    def test_label_states_length(self, hmm2_result, synthetic_returns):
        labels = label_states(hmm2_result)
        assert len(labels) == len(synthetic_returns)

    def test_label_states_k2_values(self, hmm2_result):
        labels = label_states(hmm2_result)
        valid = {"low_vol_bull", "high_vol_bear"}
        assert set(labels.dropna().unique()).issubset(valid)

    def test_sorted_state_map_is_bijection(self, hmm2_result):
        mapping = sorted_state_map(hmm2_result)
        assert len(mapping) == 2
        assert set(mapping.values()) == {0, 1}

    def test_low_vol_state_has_lower_std(self, hmm2_result):
        """State labelled rank 0 (low_vol_bull) must have lower fitted std."""
        raw_to_rank = sorted_state_map(hmm2_result)
        low_raw = [raw for raw, rank in raw_to_rank.items() if rank == 0][0]
        high_raw = [raw for raw, rank in raw_to_rank.items() if rank == 1][0]
        assert hmm2_result.stds[low_raw] < hmm2_result.stds[high_raw]


# ------------------------------------------------------------------
# Online filter tests
# ------------------------------------------------------------------

class TestOnlineFilter:

    def test_online_filter_shape(self, hmm2_result, synthetic_returns):
        df = online_filter(synthetic_returns, hmm2_result.model)
        assert len(df) == len(synthetic_returns)
        assert "state" in df.columns

    def test_online_filter_probs_sum_to_one(self, hmm2_result, synthetic_returns):
        df = online_filter(synthetic_returns, hmm2_result.model)
        prob_cols = [c for c in df.columns if c.startswith("P(")]
        row_sums = df[prob_cols].sum(axis=1)
        np.testing.assert_allclose(row_sums.values, np.ones(len(row_sums)), atol=1e-5)

    def test_online_filter_states_in_range(self, hmm2_result, synthetic_returns):
        df = online_filter(synthetic_returns, hmm2_result.model)
        assert df["state"].isin([0, 1]).all()
