"""
Diebold-Mariano (1995) test for equal predictive accuracy.

The DM test formally compares the predictive accuracy of two competing
forecasting models by testing whether the expected loss differential is zero.

Null hypothesis H0: E[d_t] = 0,  where  d_t = L(e_{A,t}) - L(e_{B,t})

Two-sided test:
    Negative DM statistic → model A is *better* (lower loss) than model B.
    Positive DM statistic → model B is better.

The test statistic under H0 is asymptotically N(0,1).
We use the Harvey, Leybourne & Newbold (1997) finite-sample correction,
which improves size in small samples.

References
----------
Diebold, F.X. & Mariano, R.S. (1995). Comparing predictive accuracy.
  Journal of Business & Economic Statistics, 13(3), 253–263.

Harvey, D., Leybourne, S. & Newbold, P. (1997). Testing the equality of
  prediction mean squared errors. International Journal of Forecasting,
  13(2), 281–291.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats


class DMResult(NamedTuple):
    """Result of a Diebold-Mariano test."""

    dm_stat: float      # DM test statistic (HLN-corrected)
    p_value: float      # two-sided p-value
    mean_diff: float    # mean loss differential E[d_t]
    std_diff: float     # std dev of loss differential
    n_obs: int          # number of test observations
    h: int              # forecast horizon used for variance correction

    def is_significant(self, alpha: float = 0.05) -> bool:
        """Return True if the test rejects H0 at significance level alpha."""
        return self.p_value < alpha

    def better_model(self, label_a: str = "A", label_b: str = "B") -> str:
        """Return the name of the better model (lower expected loss)."""
        if self.p_value >= 0.05:
            return f"No significant difference (p={self.p_value:.3f})"
        return label_a if self.dm_stat < 0 else label_b

    def __repr__(self) -> str:
        return (
            f"DMResult(dm_stat={self.dm_stat:.4f}, p_value={self.p_value:.4f}, "
            f"mean_diff={self.mean_diff:.6g}, n={self.n_obs})"
        )


def diebold_mariano(
    loss_a: np.ndarray | pd.Series,
    loss_b: np.ndarray | pd.Series,
    h: int = 1,
    correction: bool = True,
) -> DMResult:
    """
    Diebold-Mariano (1995) test for equal predictive accuracy.

    H0: E[d_t] = 0  where  d_t = loss_a[t] - loss_b[t].

    Negative DM statistic → model A has lower expected loss → model A is better.

    Parameters
    ----------
    loss_a : array-like
        Per-period loss values for model A (T,).
    loss_b : array-like
        Per-period loss values for model B (T,).
    h : int
        Forecast horizon for variance correction (default 1 for one-step-ahead).
        For h > 1, the loss differential is autocorrelated up to lag h-1;
        the HAC variance estimator accounts for this.
    correction : bool
        If True (default), apply the Harvey–Leybourne–Newbold (1997)
        finite-sample size correction.

    Returns
    -------
    DMResult
        Named tuple with dm_stat, p_value, mean_diff, std_diff, n_obs, h.

    Notes
    -----
    Variance of d_t is estimated using a Newey-West HAC estimator with
    bandwidth = h-1 lags. For h=1 (one-step-ahead), no autocorrelation
    correction is needed and we use the simple sample variance.
    """
    la = np.asarray(loss_a, dtype=float)
    lb = np.asarray(loss_b, dtype=float)

    if la.shape != lb.shape:
        raise ValueError(
            f"loss_a and loss_b must have the same length; "
            f"got {la.shape} vs {lb.shape}"
        )

    d = la - lb  # loss differential
    T = len(d)
    d_bar = d.mean()

    # Newey-West HAC variance estimator
    gamma0 = np.mean(d ** 2) - d_bar ** 2  # biased variance
    if h > 1:
        # Sum autocovariances up to lag h-1
        gamma_sum = sum(
            (1.0 - k / h) * np.mean((d[k:] - d_bar) * (d[:-k] - d_bar))
            for k in range(1, h)
        )
        var_d = (gamma0 + 2 * gamma_sum) / T
    else:
        var_d = gamma0 / T

    var_d = max(var_d, 1e-20)  # numerical floor
    dm_raw = d_bar / np.sqrt(var_d)

    # Harvey–Leybourne–Newbold (1997) finite-sample correction
    if correction:
        # Multiply by sqrt((T + 1 - 2h + h(h-1)/T) / T)
        hln_factor = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
        dm_stat = dm_raw * hln_factor
        # Under H0 ~ t(T-1) distribution with HLN correction
        p_value = float(2 * stats.t.sf(np.abs(dm_stat), df=T - 1))
    else:
        dm_stat = dm_raw
        p_value = float(2 * stats.norm.sf(np.abs(dm_stat)))

    return DMResult(
        dm_stat=float(dm_stat),
        p_value=p_value,
        mean_diff=float(d_bar),
        std_diff=float(np.sqrt(gamma0)),
        n_obs=T,
        h=h,
    )


def pairwise_dm_table(
    loss_dict: dict[str, np.ndarray],
    h: int = 1,
    loss_name: str = "QLIKE",
) -> pd.DataFrame:
    """
    Compute DM test p-values for all pairs of models.

    Parameters
    ----------
    loss_dict : dict[str, np.ndarray]
        Keys are model names; values are per-period loss arrays.
    h : int
        Forecast horizon.
    loss_name : str
        Label for display.

    Returns
    -------
    pd.DataFrame
        Square matrix of p-values. Entry [i, j] is the DM p-value testing
        model i vs model j (H0: equal accuracy; H1: model i better than j
        if p < 0.05 and DM stat < 0).
    """
    models = list(loss_dict.keys())
    n = len(models)
    pvals = np.full((n, n), np.nan)

    for i, m_a in enumerate(models):
        for j, m_b in enumerate(models):
            if i == j:
                continue
            result = diebold_mariano(loss_dict[m_a], loss_dict[m_b], h=h)
            pvals[i, j] = result.p_value

    df = pd.DataFrame(pvals, index=models, columns=models)
    df.index.name = f"DM p-values ({loss_name})"
    return df
