"""
tests/test_indicators.py — Unit and property-based tests for indicators.py.

Property 1: RSI is bounded — every non-NaN RSI value is in [0, 100].
    

Property 2: Bollinger Band ordering — bb_lower ≤ bb_middle ≤ bb_upper for
    every non-NaN row.
"""

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.pandas import column, data_frames, range_indexes

from backend.indicators import compute_indicators


# ── Helpers ──────────────────────────────────────────────────────────────────


def make_prices(closes: list[float]) -> pd.DataFrame:
    """Build a minimal prices DataFrame from a list of close prices."""
    return pd.DataFrame(
        {"open": closes, "high": closes, "low": closes, "close": closes, "volume": [1_000_000] * len(closes)},
        index=pd.date_range("2024-01-01", periods=len(closes), freq="D"),
    )


# ── Unit Tests ────────────────────────────────────────────────────────────────


class TestComputeIndicatorsBasic:
    def test_returns_same_dataframe_object(self):
        """compute_indicators should mutate and return the same DataFrame."""
        prices = make_prices(list(range(1, 31)))
        result = compute_indicators(prices)
        assert result is prices

    def test_all_indicator_columns_present(self):
        """All five indicator columns must be added regardless of row count."""
        prices = make_prices([100.0] * 5)
        compute_indicators(prices)
        for col in ("rsi", "bb_upper", "bb_middle", "bb_lower", "sma"):
            assert col in prices.columns, f"Missing column: {col}"

    def test_empty_dataframe_returns_nan_columns(self):
        """An empty DataFrame should get NaN indicator columns without crashing."""
        prices = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        result = compute_indicators(prices)
        for col in ("rsi", "bb_upper", "bb_middle", "bb_lower", "sma"):
            assert col in result.columns

    def test_missing_close_column_returns_nan_columns(self):
        """A DataFrame without a 'close' column should get NaN columns gracefully."""
        prices = pd.DataFrame({"open": [1, 2, 3]})
        result = compute_indicators(prices)
        for col in ("rsi", "bb_upper", "bb_middle", "bb_lower", "sma"):
            assert col in result.columns

    def test_insufficient_rows_for_rsi_produces_nan(self):
        """With fewer than 14 bars, all RSI values should be NaN."""
        prices = make_prices([100.0 + i for i in range(13)])
        compute_indicators(prices)
        assert prices["rsi"].isna().all(), "RSI should be all NaN when fewer than 14 bars"

    def test_insufficient_rows_for_bb_and_sma_produces_nan(self):
        """With fewer than 20 bars, Bollinger Bands and SMA should be all NaN."""
        prices = make_prices([100.0 + i for i in range(19)])
        compute_indicators(prices)
        for col in ("bb_upper", "bb_middle", "bb_lower", "sma"):
            assert prices[col].isna().all(), f"{col} should be all NaN when fewer than 20 bars"

    def test_rsi_first_valid_row_at_14(self):
        """The first non-NaN RSI value should appear at index 14 (0-based)."""
        prices = make_prices([100.0 + i for i in range(30)])
        compute_indicators(prices)
        # Rows 0-13 (first 14 rows) — diff gives NaN at row 0, so EWM needs
        # 14 non-NaN diffs which first appear at row 14.
        assert prices["rsi"].iloc[:14].isna().all()
        assert not math.isnan(prices["rsi"].iloc[14])

    def test_sma_first_valid_row_at_19(self):
        """The first non-NaN SMA value should appear at index 19 (0-based)."""
        prices = make_prices([100.0 + i for i in range(30)])
        compute_indicators(prices)
        assert prices["sma"].iloc[:19].isna().all()
        assert not math.isnan(prices["sma"].iloc[19])

    def test_sma_equals_rolling_mean(self):
        """SMA should equal a 20-period rolling mean on the close series."""
        closes = [float(i) for i in range(1, 41)]
        prices = make_prices(closes)
        compute_indicators(prices)
        expected = pd.Series(closes).rolling(window=20, min_periods=20).mean()
        pd.testing.assert_series_equal(
            prices["sma"].reset_index(drop=True),
            expected,
            check_names=False,
        )

    def test_bb_middle_equals_sma(self):
        """Bollinger middle band should be identical to the 20-period SMA."""
        prices = make_prices([100.0 + i * 0.5 for i in range(40)])
        compute_indicators(prices)
        pd.testing.assert_series_equal(prices["bb_middle"], prices["sma"], check_names=False)

    def test_rsi_all_gains_equals_100(self):
        """A strictly increasing price series should eventually produce RSI ≈ 100."""
        prices = make_prices([float(i) for i in range(1, 51)])
        compute_indicators(prices)
        valid_rsi = prices["rsi"].dropna()
        assert (valid_rsi >= 99.0).all(), "RSI should be ~100 for a strictly rising series"

    def test_rsi_all_losses_equals_0(self):
        """A strictly decreasing price series should eventually produce RSI ≈ 0."""
        prices = make_prices([float(50 - i) for i in range(50)])
        compute_indicators(prices)
        valid_rsi = prices["rsi"].dropna()
        assert (valid_rsi <= 1.0).all(), "RSI should be ~0 for a strictly falling series"

    def test_bb_width_zero_for_constant_prices(self):
        """For a constant price series, upper and lower bands should equal the middle."""
        prices = make_prices([50.0] * 30)
        compute_indicators(prices)
        valid = prices.dropna(subset=["bb_upper"])
        assert (valid["bb_upper"] == valid["bb_middle"]).all()
        assert (valid["bb_lower"] == valid["bb_middle"]).all()


# ── Property-Based Tests ──────────────────────────────────────────────────────

# Strategy: generate a list of positive floats that represents close prices.
# We use floats bounded to a realistic range to avoid overflow/NaN pollution.
_close_strategy = st.lists(
    st.floats(min_value=0.01, max_value=1_000_000.0, allow_nan=False, allow_infinity=False),
    min_size=14,
    max_size=200,
)


@given(_close_strategy)
@settings(max_examples=200)
def test_property_rsi_bounded(closes):
    """
    Property 1: RSI is bounded
    For any price series with at least 14 bars, every non-NaN RSI value
    must be in the closed interval [0, 100].

    """
    prices = make_prices(closes)
    compute_indicators(prices)
    valid_rsi = prices["rsi"].dropna()
    assert (valid_rsi >= 0.0).all() and (valid_rsi <= 100.0).all(), (
        f"RSI out of [0, 100]: min={valid_rsi.min()}, max={valid_rsi.max()}"
    )


@given(
    st.lists(
        st.floats(min_value=0.01, max_value=1_000_000.0, allow_nan=False, allow_infinity=False),
        min_size=20,
        max_size=200,
    )
)
@settings(max_examples=200)
def test_property_bollinger_band_ordering(closes):
    """
    Property 2: Bollinger Band ordering
    For any price series with at least 20 bars, bb_lower ≤ bb_middle ≤ bb_upper
    for every non-NaN row.

    """
    prices = make_prices(closes)
    compute_indicators(prices)
    valid = prices.dropna(subset=["bb_upper", "bb_middle", "bb_lower"])
    assert (valid["bb_lower"] <= valid["bb_middle"]).all(), (
        "bb_lower > bb_middle on some rows"
    )
    assert (valid["bb_middle"] <= valid["bb_upper"]).all(), (
        "bb_middle > bb_upper on some rows"
    )
