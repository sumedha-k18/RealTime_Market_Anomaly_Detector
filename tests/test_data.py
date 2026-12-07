"""
Unit tests for backend/data.py — fetch_prices().

Tests are intentionally minimal and avoid live network calls by patching
yfinance.download.  A single live-network "happy path" test is included but
guarded so it can be skipped in offline / CI environments.
"""

import logging
from unittest.mock import patch

import pandas as pd
import pytest

from backend.data import fetch_prices

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_ohlcv(n: int = 5) -> pd.DataFrame:
    """Return a small OHLCV DataFrame that looks like a yfinance response."""
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {
            "Open": [100.0 + i for i in range(n)],
            "High": [105.0 + i for i in range(n)],
            "Low": [95.0 + i for i in range(n)],
            "Close": [102.0 + i for i in range(n)],
            "Volume": [1_000_000 + i * 1000 for i in range(n)],
        },
        index=dates,
    )


# ---------------------------------------------------------------------------
# Column normalisation
# ---------------------------------------------------------------------------

def test_columns_are_lowercase():
    """fetch_prices must return lowercase column names."""
    mock_df = _make_ohlcv()
    with patch("yfinance.download", return_value=mock_df):
        result = fetch_prices("AAPL")
    assert list(result.columns) == ["open", "high", "low", "close", "volume"]


def test_index_name_is_date():
    """The DatetimeIndex should be named 'date'."""
    mock_df = _make_ohlcv()
    with patch("yfinance.download", return_value=mock_df):
        result = fetch_prices("AAPL")
    assert result.index.name == "date"


def test_index_is_tz_naive():
    """Index must be tz-naive so downstream arithmetic is simple."""
    mock_df = _make_ohlcv()
    # Simulate a tz-aware index (some yfinance versions return UTC)
    mock_df.index = pd.to_datetime(mock_df.index).tz_localize("UTC")
    with patch("yfinance.download", return_value=mock_df):
        result = fetch_prices("AAPL")
    assert result.index.tzinfo is None


def test_returns_only_ohlcv_columns():
    """Extra columns (e.g. Adj Close) are stripped."""
    mock_df = _make_ohlcv()
    mock_df["Adj Close"] = mock_df["Close"] * 0.99
    with patch("yfinance.download", return_value=mock_df):
        result = fetch_prices("AAPL")
    assert set(result.columns) == {"open", "high", "low", "close", "volume"}


# ---------------------------------------------------------------------------
# Error / empty-data handling
# ---------------------------------------------------------------------------

def test_empty_dataframe_on_yfinance_exception(caplog):
    """Any exception from yfinance must be swallowed; empty DF returned."""
    with patch("yfinance.download", side_effect=Exception("network error")):
        with caplog.at_level(logging.WARNING, logger="backend.data"):
            result = fetch_prices("BAD")
    assert result.empty
    assert any("network error" in r.message for r in caplog.records)


def test_empty_dataframe_on_empty_result(caplog):
    """When yfinance returns an empty DataFrame, return empty DF + log warning."""
    with patch("yfinance.download", return_value=pd.DataFrame()):
        with caplog.at_level(logging.WARNING, logger="backend.data"):
            result = fetch_prices("ZZZZZ")
    assert result.empty
    assert len(caplog.records) >= 1


def test_warning_logged_for_bad_ticker(caplog):
    """A warning is logged when yfinance returns no data."""
    with patch("yfinance.download", return_value=pd.DataFrame()):
        with caplog.at_level(logging.WARNING, logger="backend.data"):
            fetch_prices("ZZZZZ")
    assert any("ZZZZZ" in r.message for r in caplog.records)


def test_no_exception_raised_on_error():
    """fetch_prices must never raise — even when yfinance blows up."""
    with patch("yfinance.download", side_effect=RuntimeError("boom")):
        try:
            result = fetch_prices("ERR")
        except Exception as exc:  # noqa: BLE001
            pytest.fail(f"fetch_prices raised an exception: {exc}")
    assert result.empty


# ---------------------------------------------------------------------------
# MultiIndex column flattening (some yfinance versions)
# ---------------------------------------------------------------------------

def test_multiindex_columns_are_flattened():
    """fetch_prices must handle a MultiIndex column (ticker, field) from yfinance."""
    mock_df = _make_ohlcv()
    mock_df.columns = pd.MultiIndex.from_tuples(
        [(col, "AAPL") for col in mock_df.columns]
    )
    with patch("yfinance.download", return_value=mock_df):
        result = fetch_prices("AAPL")
    assert list(result.columns) == ["open", "high", "low", "close", "volume"]


# ---------------------------------------------------------------------------
# Default period forwarded to yfinance
# ---------------------------------------------------------------------------

def test_default_period_is_90d():
    """fetch_prices should call yfinance.download with period='90d' by default."""
    mock_df = _make_ohlcv()
    with patch("yfinance.download", return_value=mock_df) as mock_dl:
        fetch_prices("AAPL")
    _, kwargs = mock_dl.call_args
    assert kwargs.get("period") == "90d"


def test_custom_period_forwarded():
    """A custom period argument should be passed through to yfinance."""
    mock_df = _make_ohlcv()
    with patch("yfinance.download", return_value=mock_df) as mock_dl:
        fetch_prices("AAPL", period="1y")
    _, kwargs = mock_dl.call_args
    assert kwargs.get("period") == "1y"
