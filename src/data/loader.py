"""
Data loading and caching utilities.

Downloads daily OHLCV data via yfinance, caches to parquet in data/cache/,
and exposes clean log-return series ready for model fitting.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError as exc:
    raise ImportError("yfinance is required: pip install yfinance") from exc

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cache_path(ticker: str, start: str, end: str) -> Path:
    key = f"{ticker}_{start}_{end}"
    h = hashlib.md5(key.encode()).hexdigest()[:8]
    return CACHE_DIR / f"{ticker}_{h}.parquet"


def load_ohlcv(
    ticker: str,
    start: str = "2010-01-01",
    end: str | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Download (or load from cache) daily OHLCV for a single ticker.

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol, e.g. "SPY".
    start : str
        Start date, ISO format.
    end : str | None
        End date, ISO format. Defaults to today.
    use_cache : bool
        If True, check parquet cache before downloading.

    Returns
    -------
    pd.DataFrame
        Columns: Open, High, Low, Close, Adj Close, Volume.
        Index: DatetimeIndex (business days only, UTC tz stripped).
    """
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    cache = _cache_path(ticker, start, end)

    if use_cache and cache.exists():
        df = pd.read_parquet(cache)
    else:
        raw = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
        if raw.empty:
            raise ValueError(f"No data returned for ticker '{ticker}' ({start} – {end})")
        # Flatten multi-level columns if present (yfinance >=0.2.31)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw.index = pd.to_datetime(raw.index).tz_localize(None)
        df = raw.copy()
        if use_cache:
            df.to_parquet(cache)

    return df


def get_returns(
    ticker: str,
    start: str = "2010-01-01",
    end: str | None = None,
    use_cache: bool = True,
) -> pd.Series:
    """
    Return daily log returns for *ticker* using adjusted close prices.

    Parameters
    ----------
    ticker : str
    start, end, use_cache : see load_ohlcv.

    Returns
    -------
    pd.Series
        Log returns, name = ticker.
    """
    df = load_ohlcv(ticker, start=start, end=end, use_cache=use_cache)
    close_col = "Adj Close" if "Adj Close" in df.columns else "Close"
    prices = df[close_col].dropna()
    returns = np.log(prices / prices.shift(1)).dropna()
    returns.name = ticker
    return returns


def get_ohlc(
    ticker: str,
    start: str = "2010-01-01",
    end: str | None = None,
    use_cache: bool = True,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Return (open, high, low, close) adjusted price series.

    Used by Parkinson and bipower variation estimators that require
    intra-day high/low information.

    Returns
    -------
    Tuple of (Open, High, Low, AdjClose) pd.Series.
    """
    df = load_ohlcv(ticker, start=start, end=end, use_cache=use_cache)
    adj = df["Adj Close"] if "Adj Close" in df.columns else df["Close"]
    # Scale O/H/L by the adj close ratio to get adjusted OHLC
    ratio = adj / df["Close"]
    return (
        (df["Open"] * ratio).dropna(),
        (df["High"] * ratio).dropna(),
        (df["Low"] * ratio).dropna(),
        adj.dropna(),
    )
