"""The price cache brings the history and the end that are asked for. Offline: made-up prices."""

import sys
import types

import pandas as pd
import pytest

from newsmood.targets import get_ohlcv

LISTED = "2021-03-01"  # no sessions before


@pytest.fixture
def downloads(monkeypatch):
    """The (start, end) of each download, answered from a made-up price history."""
    asked = []
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    index = pd.bdate_range(LISTED, today)
    history = pd.DataFrame(
        {c: range(1, len(index) + 1) for c in ("Open", "High", "Low", "Close", "Volume")},
        index=index,
    )

    def download(ticker, *, start, end, **kwargs):
        asked.append((start, end))
        stop = pd.Timestamp(end) if end else today + pd.Timedelta(days=1)
        rows = (history.index >= pd.Timestamp(start)) & (history.index < stop)
        return history[rows].copy()

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=download))
    return asked


def test_an_earlier_start_brings_the_earlier_history(downloads, tmp_path):
    get_ohlcv("SPY", start="2024-01-01", end="2024-03-01", cache_root=str(tmp_path))
    prices = get_ohlcv("SPY", start="2022-01-03", end="2022-03-01", cache_root=str(tmp_path))
    assert prices.index.min() == pd.Timestamp("2022-01-03")
    assert prices.index.max() == pd.Timestamp("2022-03-01")
    assert len(downloads) == 2
    again = get_ohlcv("SPY", start="2022-02-01", end="2024-02-01", cache_root=str(tmp_path))
    assert len(downloads) == 2 and len(again) == len(pd.bdate_range("2022-02-01", "2024-02-01"))


def test_a_start_before_the_listing_is_asked_for_once(downloads, tmp_path):
    for start in ("2020-01-01", "2020-01-01", "2020-06-01"):
        prices = get_ohlcv("NEW", start=start, end="2021-06-01", cache_root=str(tmp_path))
        assert prices.index.min() == pd.Timestamp(LISTED)
    assert len(downloads) == 1
    # still so after the tail has been brought up to date
    get_ohlcv("NEW", start="2020-01-01", end="2022-06-01", cache_root=str(tmp_path))
    get_ohlcv("NEW", start="2020-01-01", end="2022-06-01", cache_root=str(tmp_path))
    assert len(downloads) == 2


def test_a_cache_of_an_earlier_version_is_completed(downloads, tmp_path):
    old = get_ohlcv("SPY", start="2024-01-01", end="2024-03-01", cache_root=str(tmp_path))
    old.to_parquet(tmp_path / "SPY.parquet")  # says nothing of what it was fetched for
    prices = get_ohlcv("SPY", start="2023-01-02", end="2024-02-01", cache_root=str(tmp_path))
    assert prices.index.min() == pd.Timestamp("2023-01-02")


def test_a_later_period_leaves_no_gap(downloads, tmp_path):
    for start, end in [("2021-06-01", "2021-09-01"), ("2023-01-02", "2023-03-01")]:
        get_ohlcv("SPY", start=start, end=end, cache_root=str(tmp_path))
    prices = get_ohlcv("SPY", start="2021-06-01", end="2023-02-28", cache_root=str(tmp_path))
    assert len(prices) == len(pd.bdate_range("2021-06-01", "2023-02-28"))
    assert len(downloads) == 2


def test_a_gap_that_an_earlier_version_left_is_filled(downloads, tmp_path):
    whole = get_ohlcv("SPY", start="2021-06-01", end="2023-03-01", cache_root=str(tmp_path))
    whole.drop(whole.loc["2022"].index).to_parquet(tmp_path / "SPY.parquet")
    for _ in range(2):
        prices = get_ohlcv("SPY", start="2022-06-01", end="2023-02-01", cache_root=str(tmp_path))
        assert len(prices) == len(pd.bdate_range("2022-06-01", "2023-02-01"))
    assert len(downloads) == 2
    prices = get_ohlcv("SPY", start="2021-06-01", end="2023-02-01", cache_root=str(tmp_path))
    assert len(prices) == len(pd.bdate_range("2021-06-01", "2023-02-01"))


def test_a_failed_refresh_leaves_the_prices_that_are_there(
    downloads, tmp_path, monkeypatch, caplog
):
    old = get_ohlcv("SPY", start="2024-01-01", end="2024-03-01", cache_root=str(tmp_path))
    old.to_parquet(tmp_path / "SPY.parquet")  # as an earlier version left it

    def fail(*args, **kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr(sys.modules["yfinance"], "download", fail)
    asked = dict(end="2024-02-15", cache_root=str(tmp_path))
    prices = get_ohlcv("SPY", start="2024-01-02", **asked)
    assert len(prices) == len(pd.bdate_range("2024-01-02", "2024-02-15"))
    assert "may be missing" in caplog.text
    with pytest.raises(ConnectionError):  # older prices are not there
        get_ohlcv("SPY", start="2023-01-02", **asked)
    # yfinance itself answers most failures with an empty frame
    monkeypatch.setattr(sys.modules["yfinance"], "download", lambda *a, **k: pd.DataFrame())
    caplog.clear()
    prices = get_ohlcv("SPY", start="2023-01-02", **asked)
    assert prices.index.min() == pd.Timestamp("2024-01-01")
    assert "may be missing" in caplog.text


def test_no_start_with_a_cache_of_an_earlier_version(downloads, tmp_path):
    old = get_ohlcv("SPY", start="2024-01-01", end="2024-03-01", cache_root=str(tmp_path))
    old.to_parquet(tmp_path / "SPY.parquet")
    prices = get_ohlcv("SPY", start=None, end="2024-02-15", cache_root=str(tmp_path))
    assert len(prices) == len(pd.bdate_range("2024-01-01", "2024-02-15"))


def test_no_end_twice(downloads, tmp_path):
    first = get_ohlcv("SPY", start="2024-01-01", cache_root=str(tmp_path))
    second = get_ohlcv("SPY", start="2024-01-01", cache_root=str(tmp_path))
    assert first.equals(second) and len(first) > 200


def test_bounds_with_a_timezone(downloads, tmp_path):
    bounds = dict(
        start=pd.Timestamp("2024-01-02", tz="US/Eastern"),
        end=pd.Timestamp("2024-03-01", tz="US/Eastern"),
    )
    for _ in range(2):
        prices = get_ohlcv("SPY", **bounds, cache_root=str(tmp_path))
        assert prices.index.min() == pd.Timestamp("2024-01-02")
    assert len(downloads) == 1
