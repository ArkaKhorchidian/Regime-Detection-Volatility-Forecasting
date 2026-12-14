"""online_filter must survive returns far in the tails of every state."""

import numpy as np
import pandas as pd
import pytest
from hmmlearn import hmm

from src.regimes.hmm import online_filter


@pytest.fixture
def low_vol_model() -> hmm.GaussianHMM:
    # e.g. a short-duration bond ETF: 0.05% / 0.2% daily vol regimes
    m = hmm.GaussianHMM(n_components=2, covariance_type="full")
    m.n_features = 1
    m.startprob_ = np.array([0.5, 0.5])
    m.transmat_ = np.array([[0.98, 0.02], [0.05, 0.95]])
    m.means_ = np.array([[0.0], [0.0]])
    m.covars_ = np.array([[[0.0005**2]], [[0.002**2]]])
    return m


def test_filter_recovers_after_tail_event(low_vol_model):
    r = np.r_[np.full(5, 0.0003), [-0.10], np.full(5, 0.0003)]
    idx = pd.date_range("2020-03-02", periods=len(r), freq="B")
    out = online_filter(pd.Series(r, index=idx), low_vol_model)
    probs = out.drop(columns="state").to_numpy()

    assert np.all(np.isfinite(probs))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-12)
    # The -10% day belongs to the high-vol state ...
    assert out["state"].iloc[5] == 1
    # ... and the filter keeps working afterwards instead of freezing at zero.
    assert out["state"].iloc[-1] == 0


def test_matches_hmmlearn_forward_on_ordinary_data(low_vol_model):
    rng = np.random.default_rng(0)
    r = np.r_[rng.normal(0, 0.0005, 50), rng.normal(0, 0.002, 50)]
    idx = pd.date_range("2020-01-01", periods=len(r), freq="B")
    out = online_filter(pd.Series(r, index=idx), low_vol_model)
    # Filtered probability at the last step equals hmmlearn's posterior at
    # the last step (the smoother adds no future information there).
    last = low_vol_model.predict_proba(r.reshape(-1, 1))[-1]
    np.testing.assert_allclose(out.iloc[-1, :2].to_numpy(), last, rtol=1e-8)
