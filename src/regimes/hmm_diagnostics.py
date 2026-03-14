"""
HMM diagnostics: state persistence, transition matrix analysis, regime duration.

Reference
---------
Hamilton, J.D. (1989). A new approach to the economic analysis of nonstationary
time series. Econometrica, 57(2), 357–384.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .hmm import HMMResult


def state_persistence(result: HMMResult) -> pd.Series:
    """
    Diagonal elements of the transition matrix A[i,i] = P(stay in state i).

    High diagonal → regime is persistent (expected duration = 1 / (1 - A[i,i])).

    Parameters
    ----------
    result : HMMResult

    Returns
    -------
    pd.Series
        Index: state labels. Values: persistence probabilities.
    """
    diag = np.diag(result.transition_matrix)
    return pd.Series(diag, index=[f"state_{k}" for k in range(result.n_components)], name="persistence")


def expected_duration(result: HMMResult) -> pd.Series:
    """
    Expected number of consecutive days spent in each state.

    E[duration | state i] = 1 / (1 - A[i,i])

    Parameters
    ----------
    result : HMMResult

    Returns
    -------
    pd.Series
        Index: state labels. Values: expected duration in trading days.
    """
    diag = np.diag(result.transition_matrix)
    dur = 1.0 / (1.0 - diag + 1e-12)
    return pd.Series(dur, index=[f"state_{k}" for k in range(result.n_components)], name="expected_duration_days")


def regime_runs(result: HMMResult) -> pd.DataFrame:
    """
    Extract all contiguous runs (episodes) for each state.

    Returns a DataFrame with one row per contiguous regime episode:
    - state : int
    - start : Timestamp
    - end   : Timestamp
    - duration : int (trading days)

    Useful for plotting regime bars on a price chart and computing
    the empirical duration distribution.
    """
    states = result.states
    index = result.index
    runs = []
    i = 0
    while i < len(states):
        j = i
        while j < len(states) and states[j] == states[i]:
            j += 1
        runs.append(
            {
                "state": int(states[i]),
                "start": index[i],
                "end": index[j - 1],
                "duration": j - i,
            }
        )
        i = j
    return pd.DataFrame(runs)


def duration_stats(result: HMMResult) -> pd.DataFrame:
    """
    Summary statistics of regime duration by state.

    Returns: mean, median, std, min, max duration in trading days.
    """
    runs = regime_runs(result)
    return (
        runs.groupby("state")["duration"]
        .agg(["mean", "median", "std", "min", "max"])
        .rename_axis("state")
        .reset_index()
    )


def transition_matrix_df(result: HMMResult) -> pd.DataFrame:
    """
    Return the transition matrix as a labeled pd.DataFrame.
    """
    labels = [f"state_{k}" for k in range(result.n_components)]
    return pd.DataFrame(
        result.transition_matrix,
        index=labels,
        columns=labels,
    )


def state_summary(result: HMMResult) -> pd.DataFrame:
    """
    Summary table: state, mean return (annualised %), annualised vol,
    persistence, expected duration.
    """
    TRADING_DAYS = 252
    means_ann = result.means * TRADING_DAYS * 100  # annualized %, percentage form
    stds_ann = result.stds * np.sqrt(TRADING_DAYS) * 100

    pers = np.diag(result.transition_matrix)
    exp_dur = 1.0 / (1.0 - pers + 1e-12)

    rows = []
    for k in range(result.n_components):
        rows.append(
            {
                "state": k,
                "mean_return_ann_pct": round(means_ann[k], 2),
                "vol_ann_pct": round(stds_ann[k], 2),
                "persistence": round(pers[k], 4),
                "expected_duration_days": round(exp_dur[k], 1),
            }
        )
    return pd.DataFrame(rows)
