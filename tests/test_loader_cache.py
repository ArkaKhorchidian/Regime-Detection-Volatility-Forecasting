"""load_ohlcv's parquet cache must work with the declared dependencies."""

import numpy as np
import pandas as pd

import src.data.loader as loader


def _fake_download(ticker, start, end, auto_adjust, progress):
    idx = pd.date_range(start, periods=5, freq="B")
    px = 100 + np.arange(5.0)
    return pd.DataFrame(
        {"Open": px, "High": px + 1, "Low": px - 1, "Close": px,
         "Adj Close": px, "Volume": np.full(5, 1_000)},
        index=idx,
    )


def test_cache_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(loader.yf, "download", _fake_download)

    first = loader.load_ohlcv("SPY", start="2020-01-01", end="2020-01-10")
    assert any(tmp_path.glob("SPY_*.parquet"))

    # Second call must be served from the parquet cache.
    monkeypatch.setattr(loader.yf, "download", lambda *a, **k: 1 / 0)
    second = loader.load_ohlcv("SPY", start="2020-01-01", end="2020-01-10")
    pd.testing.assert_frame_equal(first, second, check_freq=False)

    r = loader.get_returns("SPY", start="2020-01-01", end="2020-01-10")
    assert len(r) == 4
