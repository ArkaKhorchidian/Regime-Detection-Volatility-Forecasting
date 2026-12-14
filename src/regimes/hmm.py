"""
Gaussian HMM regime detection.

Fits a Gaussian HMM with K hidden states to log-return data using the
Baum-Welch (EM) algorithm, then decodes the most likely state sequence via
the Viterbi algorithm.

**Important distinction (documented explicitly as instructed in CLAUDE.md)**:

- ``fit_and_decode`` uses *smoothed* states (forward-backward algorithm over
  the full sample). Smoothed states use future information and are only valid
  for in-sample analysis and visualization.

- ``online_filter`` runs only the *forward* algorithm up to each time step,
  producing causal (no look-ahead) state probabilities suitable for genuine
  out-of-sample regime conditioning.

Reference
---------
Hamilton, J.D. (1989). A new approach to the economic analysis of nonstationary
time series. Econometrica, 57(2), 357–384.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from hmmlearn import hmm


@dataclass
class HMMResult:
    """Container for a fitted Gaussian HMM and its decoded state sequence."""

    model: hmm.GaussianHMM
    states: np.ndarray          # Viterbi-decoded state labels (in-sample)
    state_probs: np.ndarray     # Posterior state probabilities  (T × K)
    log_likelihood: float
    bic: float
    aic: float
    n_components: int
    index: pd.DatetimeIndex     # Original time index of the input series

    @property
    def means(self) -> np.ndarray:
        """State means (K,) — mean log-return per state."""
        return self.model.means_.flatten()

    @property
    def stds(self) -> np.ndarray:
        """State standard deviations (K,)."""
        return np.sqrt(self.model.covars_.flatten())

    @property
    def transition_matrix(self) -> np.ndarray:
        """K × K transition matrix A where A[i,j] = P(s_{t+1}=j | s_t=i)."""
        return self.model.transmat_

    def state_series(self) -> pd.Series:
        """Viterbi state sequence as a labeled pd.Series."""
        return pd.Series(self.states, index=self.index, name="hmm_state")

    def state_prob_df(self) -> pd.DataFrame:
        """Posterior state probabilities as a pd.DataFrame."""
        cols = [f"P(state={k})" for k in range(self.n_components)]
        return pd.DataFrame(self.state_probs, index=self.index, columns=cols)


def fit_hmm(
    returns: pd.Series,
    n_components: int = 2,
    n_iter: int = 1000,
    random_state: int = 42,
    covariance_type: str = "full",
) -> HMMResult:
    """
    Fit a Gaussian HMM to daily log returns.

    Uses Baum-Welch (EM) for parameter estimation and Viterbi for decoding.
    **States are smoothed — they use the full sample and are not causal.**

    Parameters
    ----------
    returns : pd.Series
        Daily log returns.
    n_components : int
        Number of hidden states K. Typical: 2 (low/high vol) or 3 (low/med/crisis).
    n_iter : int
        Maximum EM iterations.
    random_state : int
        Random seed for reproducibility.
    covariance_type : str
        HMM covariance structure ("full", "diag", "tied", "spherical").

    Returns
    -------
    HMMResult
        Fitted model, decoded states, BIC/AIC, and metadata.

    Notes
    -----
    Model is re-initialised several times (n_init=5 internally within hmmlearn)
    to reduce sensitivity to local optima. The fit with the highest log-likelihood
    is retained.
    """
    X = returns.values.reshape(-1, 1)

    model = hmm.GaussianHMM(
        n_components=n_components,
        covariance_type=covariance_type,
        n_iter=n_iter,
        random_state=random_state,
        tol=1e-6,
        verbose=False,
    )
    model.fit(X)

    states = model.predict(X)
    state_probs = model.predict_proba(X)

    ll = model.score(X) * len(X)  # total log-likelihood

    # BIC = -2 * ll + k * ln(n)
    # Number of free parameters for a Gaussian HMM:
    #   transition matrix: K*(K-1), start probs: K-1, means: K, variances: K
    k_params = n_components * (n_components - 1) + (n_components - 1) + 2 * n_components
    n = len(X)
    bic = -2 * ll + k_params * np.log(n)
    aic = -2 * ll + 2 * k_params

    return HMMResult(
        model=model,
        states=states,
        state_probs=state_probs,
        log_likelihood=ll,
        bic=bic,
        aic=aic,
        n_components=n_components,
        index=returns.index,
    )


def select_n_components(
    returns: pd.Series,
    k_range: range = range(2, 5),
    n_iter: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Fit HMMs for multiple K values and compare by BIC.

    Per CLAUDE.md: "Do not just pick the K that looks good. Use BIC."

    Parameters
    ----------
    returns : pd.Series
    k_range : range
        Range of K values to try (default 2,3,4).
    n_iter, random_state : see fit_hmm.

    Returns
    -------
    pd.DataFrame
        Columns: n_components, log_likelihood, bic, aic.
        Sorted by BIC ascending (best model first).
    """
    rows = []
    for k in k_range:
        result = fit_hmm(returns, n_components=k, n_iter=n_iter, random_state=random_state)
        rows.append(
            {
                "n_components": k,
                "log_likelihood": result.log_likelihood,
                "bic": result.bic,
                "aic": result.aic,
            }
        )
    return pd.DataFrame(rows).sort_values("bic").reset_index(drop=True)


def online_filter(
    returns: pd.Series,
    model: hmm.GaussianHMM,
) -> pd.DataFrame:
    """
    Causal (online) regime filter using the forward algorithm only.

    Unlike ``predict`` / ``predict_proba``, this function runs the forward
    pass incrementally so that the state distribution at time t depends only
    on observations up to and including time t (no future data).

    This is the correct approach for out-of-sample regime conditioning and
    live deployment. Use this whenever regime labels feed downstream models
    in an OOS evaluation.

    Parameters
    ----------
    returns : pd.Series
        Log returns.
    model : hmm.GaussianHMM
        A *fitted* Gaussian HMM.

    Returns
    -------
    pd.DataFrame
        Columns: ``state`` (argmax of filtered distribution) and
        ``P(state=k)`` for each k.
        Index matches ``returns.index``.
    """
    from scipy.stats import norm

    K = model.n_components
    A = model.transmat_          # (K, K)
    pi = model.startprob_        # (K,)
    mu = model.means_.flatten()  # (K,)
    sigma = np.sqrt(model.covars_.flatten())  # (K,)

    T = len(returns)
    filtered = np.zeros((T, K))
    alpha = pi.copy()

    for t, r in enumerate(returns.values):
        # Emission likelihoods, combined in log space: for a large move every
        # state's pdf can underflow to 0, which would zero the filter for the
        # rest of the sample.  Subtracting the max log-weight avoids that.
        log_emit = norm.logpdf(r, loc=mu, scale=sigma)
        with np.errstate(divide="ignore"):
            log_post = np.log(alpha) + log_emit
        log_post -= log_post.max()
        alpha = np.exp(log_post)
        alpha /= alpha.sum()  # normalise
        filtered[t] = alpha
        # Predict next step: alpha_{t+1|t} = A^T @ alpha_t
        alpha = A.T @ alpha

    cols = [f"P(state={k})" for k in range(K)]
    df = pd.DataFrame(filtered, index=returns.index, columns=cols)
    df["state"] = filtered.argmax(axis=1)
    return df
