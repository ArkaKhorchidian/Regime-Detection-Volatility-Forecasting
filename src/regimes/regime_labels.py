"""
Map raw HMM latent state integers to economically meaningful regime labels.

HMM states are inherently unordered integers; the mapping to "bull", "bear",
or "crisis" is done *post hoc* by sorting states on their fitted volatility
(standard deviation of returns within each state).

Convention
----------
States are always sorted by ascending annualised volatility:
  - K=2: state with lower vol → "low_vol_bull", higher vol → "high_vol_bear"
  - K=3: lowest → "low_vol", middle → "mid_vol", highest → "crisis"

The ordering is deterministic given the fitted HMM parameters and does not
depend on arbitrary state-integer assignment by the EM algorithm.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .hmm import HMMResult

# ------------------------------------------------------------------
# Default label sets
# ------------------------------------------------------------------
LABELS_K2 = {0: "low_vol_bull", 1: "high_vol_bear"}
LABELS_K3 = {0: "low_vol", 1: "mid_vol", 2: "crisis"}
LABELS_K4 = {0: "low_vol", 1: "mid_vol", 2: "high_vol", 3: "crisis"}

_DEFAULT_LABELS: dict[int, dict[int, str]] = {
    2: LABELS_K2,
    3: LABELS_K3,
    4: LABELS_K4,
}


def sorted_state_map(result: HMMResult) -> dict[int, int]:
    """
    Return a mapping from raw HMM state integers to volatility-rank integers.

    rank 0 = lowest annualised volatility state (most benign)
    rank K-1 = highest vol state (most stressed)

    Parameters
    ----------
    result : HMMResult

    Returns
    -------
    dict mapping {raw_state_int: rank_int}
    """
    stds = result.stds  # (K,) std devs of returns per state
    rank_order = np.argsort(stds)  # indices sorted by ascending vol
    return {int(raw): int(rank) for rank, raw in enumerate(rank_order)}


def label_states(
    result: HMMResult,
    custom_labels: dict[int, str] | None = None,
) -> pd.Series:
    """
    Map Viterbi-decoded state integers to descriptive economic regime labels.

    Parameters
    ----------
    result : HMMResult
        Fitted HMM with decoded states.
    custom_labels : dict[int, str] | None
        Override the default label mapping. Keys are *rank* integers
        (0 = lowest vol), values are label strings.
        If None, uses the built-in defaults for K=2,3,4.

    Returns
    -------
    pd.Series
        String regime labels, same index as the input return series.
    """
    K = result.n_components
    label_map = custom_labels or _DEFAULT_LABELS.get(K, {i: f"regime_{i}" for i in range(K)})

    raw_to_rank = sorted_state_map(result)
    # Compose: raw state → rank → label
    raw_to_label = {raw: label_map[rank] for raw, rank in raw_to_rank.items()}

    labels = pd.Series(result.states, index=result.index).map(raw_to_label)
    labels.name = "regime"
    return labels


def regime_color_map(result: HMMResult) -> dict[str, str]:
    """
    Return a color mapping for regime labels suitable for matplotlib/plotly.

    Colors:
    - low_vol_bull / low_vol → green (#2ca02c)
    - mid_vol                → orange (#ff7f0e)
    - high_vol_bear / crisis → red (#d62728)
    """
    K = result.n_components
    labels = _DEFAULT_LABELS.get(K, {i: f"regime_{i}" for i in range(K)})
    palette = ["#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]
    return {label: palette[rank % len(palette)] for rank, label in labels.items()}
