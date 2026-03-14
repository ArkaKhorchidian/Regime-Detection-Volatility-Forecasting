"""
Expanding-window out-of-sample evaluation framework.

Methodology (per CLAUDE.md):
    - Training: first 70% of data
    - Evaluation: remaining 30%, one-step-ahead forecasts only
    - NEVER refit on test data. Refit only when expanding the training window.
    - Realized variance proxy: squared daily return (close-to-close)

All models are evaluated under the same realized variance proxy and over
the same test period to ensure a fair comparison.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .loss_functions import all_losses, per_period_loss
from .dm_test import diebold_mariano, pairwise_dm_table


TRAIN_FRACTION: float = 0.70


def train_test_split(
    series: pd.Series,
    train_frac: float = TRAIN_FRACTION,
) -> tuple[pd.Series, pd.Series]:
    """
    Split a time series into training and test sets.

    Parameters
    ----------
    series : pd.Series
        Any time-indexed series (returns, RV, etc.).
    train_frac : float
        Fraction of observations for training. Default 0.70.

    Returns
    -------
    (train, test) pd.Series tuple.
    """
    n = len(series)
    cutoff = int(n * train_frac)
    return series.iloc[:cutoff], series.iloc[cutoff:]


def evaluate_model(
    forecast: pd.Series,
    realized: pd.Series,
    model_name: str = "model",
) -> dict[str, float]:
    """
    Evaluate a single model's forecast against realized variance.

    Parameters
    ----------
    forecast : pd.Series
        One-step-ahead variance forecasts (test period only).
    realized : pd.Series
        Realized variance proxy on the same dates.
    model_name : str
        Label for display.

    Returns
    -------
    dict with keys: model, n_obs, mse, qlike, mae.
    """
    common = forecast.index.intersection(realized.index)
    if len(common) == 0:
        raise ValueError("No overlapping dates between forecast and realized series.")

    fc = forecast.reindex(common).values
    rv = realized.reindex(common).values

    losses = all_losses(fc, rv)
    return {"model": model_name, "n_obs": len(common), **losses}


def model_comparison_table(
    forecasts: dict[str, pd.Series],
    realized: pd.Series,
    rank_by: str = "qlike",
) -> pd.DataFrame:
    """
    Build the model comparison table (per CLAUDE.md Section 5 template).

    Parameters
    ----------
    forecasts : dict[str, pd.Series]
        Keys are model names; values are one-step-ahead variance forecasts.
    realized : pd.Series
        Realized variance proxy.
    rank_by : str
        Loss function to use for ranking ("qlike", "mse", "mae").

    Returns
    -------
    pd.DataFrame
        Columns: Model, N, MSE (×10⁻⁶), QLIKE, MAE (×10⁻³), Rank.
        Sorted by rank_by ascending.
    """
    rows = []
    for name, fc in forecasts.items():
        row = evaluate_model(fc, realized, model_name=name)
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.sort_values(rank_by).reset_index(drop=True)
    df["rank"] = range(1, len(df) + 1)

    # Scale for display
    df["mse_scaled"] = df["mse"] * 1e6
    df["mae_scaled"] = df["mae"] * 1e3

    display = df[["model", "n_obs", "mse_scaled", "qlike", "mae_scaled", "rank"]].copy()
    display.columns = ["Model", "N", "MSE (×10⁻⁶)", "QLIKE", "MAE (×10⁻³)", "Rank"]
    return display


def regime_conditioned_losses(
    forecasts: dict[str, pd.Series],
    realized: pd.Series,
    regime_labels: pd.Series,
    loss: str = "qlike",
) -> pd.DataFrame:
    """
    Compute loss by regime — the 2D model × regime table from CLAUDE.md Section 6.

    Parameters
    ----------
    forecasts : dict[str, pd.Series]
    realized : pd.Series
    regime_labels : pd.Series
        String regime labels aligned with forecasts/realized.
    loss : str
        Loss function ("qlike", "mse", "mae").

    Returns
    -------
    pd.DataFrame
        Index: model names. Columns: regime labels. Values: mean loss.
    """
    regimes = regime_labels.dropna().unique()
    results = {}

    for model_name, fc in forecasts.items():
        row = {}
        for regime in regimes:
            mask = regime_labels == regime
            common = fc.index.intersection(realized.index).intersection(mask[mask].index)
            if len(common) < 5:
                row[regime] = np.nan
                continue
            l = per_period_loss(
                fc.reindex(common).values,
                realized.reindex(common).values,
                loss=loss,
            )
            row[regime] = float(np.mean(l))
        results[model_name] = row

    return pd.DataFrame(results).T


def full_evaluation(
    forecasts: dict[str, pd.Series],
    realized: pd.Series,
    regime_labels: pd.Series | None = None,
    primary_loss: str = "qlike",
) -> dict:
    """
    Run the complete out-of-sample evaluation suite:
    1. Model comparison table
    2. Pairwise Diebold-Mariano tests
    3. Regime-conditioned loss table (if regime_labels provided)

    Parameters
    ----------
    forecasts : dict[str, pd.Series]
    realized : pd.Series
    regime_labels : pd.Series | None
    primary_loss : str

    Returns
    -------
    dict with keys:
        - "comparison_table" : pd.DataFrame
        - "dm_table"         : pd.DataFrame
        - "per_period_losses": dict[str, np.ndarray]
        - "regime_table"     : pd.DataFrame | None
    """
    # Per-period losses for DM test
    common = None
    for fc in forecasts.values():
        idx = fc.index.intersection(realized.index)
        common = idx if common is None else common.intersection(idx)

    per_period = {}
    for name, fc in forecasts.items():
        per_period[name] = per_period_loss(
            fc.reindex(common).values,
            realized.reindex(common).values,
            loss=primary_loss,
        )

    comp_table = model_comparison_table(forecasts, realized, rank_by=primary_loss)
    dm_table = pairwise_dm_table(per_period, h=1, loss_name=primary_loss.upper())

    regime_table = None
    if regime_labels is not None:
        regime_table = regime_conditioned_losses(
            forecasts, realized, regime_labels, loss=primary_loss
        )

    return {
        "comparison_table": comp_table,
        "dm_table": dm_table,
        "per_period_losses": per_period,
        "regime_table": regime_table,
    }
