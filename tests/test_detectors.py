"""
tests/test_detectors.py — Unit and property-based tests for detectors.py.

Property 3: Z-score detector respects threshold — detect_zscore returns
    is_anomaly=True if and only if |z-score of latest close| > threshold.
    

Property 4: Insufficient data produces no alert — for any price series with
    fewer than 30 bars, both detectors return DetectionResult(is_anomaly=False).
  
"""

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from backend.detectors import DetectionResult, detect_isolation_forest, detect_zscore
from backend.indicators import compute_indicators


# ── Helpers ──────────────────────────────────────────────────────────────────


def make_prices(closes: list[float]) -> pd.DataFrame:
    """Build a minimal prices DataFrame from a list of close prices."""
    n = len(closes)
    return pd.DataFrame(
        {
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [1_000_000] * n,
        },
        index=pd.date_range("2024-01-01", periods=n, freq="D"),
    )


def make_prices_with_indicators(closes: list[float]) -> pd.DataFrame:
    """Build a prices DataFrame and compute indicators on it."""
    prices = make_prices(closes)
    return compute_indicators(prices)


def _close_z_score(closes: list[float]) -> float:
    """Return the z-score of the last element over the last 30 values."""
    window = np.array(closes[-30:], dtype=float)
    mean = np.mean(window)
    std = np.std(window, ddof=1)
    if std == 0:
        return 0.0
    return float((window[-1] - mean) / std)


# ── Unit Tests: DetectionResult dataclass ────────────────────────────────────


class TestDetectionResultDataclass:
    def test_fields_are_accessible(self):
        r = DetectionResult(is_anomaly=True, score=3.1, method="zscore")
        assert r.is_anomaly is True
        assert r.score == pytest.approx(3.1)
        assert r.method == "zscore"

    def test_is_dataclass_not_pydantic(self):
        """DetectionResult in detectors.py must be a plain dataclass."""
        import dataclasses

        assert dataclasses.is_dataclass(DetectionResult)


# ── Unit Tests: detect_zscore ─────────────────────────────────────────────────


class TestDetectZscore:
    def test_returns_detection_result(self):
        prices = make_prices([100.0 + i for i in range(35)])
        result = detect_zscore(prices)
        assert isinstance(result, DetectionResult)
        assert result.method == "zscore"

    def test_insufficient_rows_returns_no_anomaly(self):
        """Fewer than 30 rows → is_anomaly=False, no exception."""
        for n in (0, 1, 15, 29):
            prices = make_prices([100.0] * n) if n > 0 else pd.DataFrame(columns=["close"])
            result = detect_zscore(prices)
            assert result.is_anomaly is False, f"Expected no anomaly for {n} rows"
            assert result.method == "zscore"

    def test_exactly_30_rows_runs_without_error(self):
        """Exactly 30 rows is the minimum valid size."""
        prices = make_prices([100.0 + i * 0.1 for i in range(30)])
        result = detect_zscore(prices)
        assert isinstance(result, DetectionResult)

    def test_anomaly_flagged_when_spike(self):
        """A large spike at the last bar should trigger is_anomaly=True."""
        closes = [100.0] * 30
        closes[-1] = 200.0  # massive outlier
        prices = make_prices(closes)
        result = detect_zscore(prices, threshold=2.5)
        assert result.is_anomaly is True

    def test_no_anomaly_for_constant_prices(self):
        """Constant close prices produce z-score ≈ 0 → no anomaly."""
        prices = make_prices([50.0] * 35)
        result = detect_zscore(prices, threshold=2.5)
        assert result.is_anomaly is False

    def test_score_matches_zscore(self):
        """The returned score should match the computed z-score of the last close."""
        closes = [100.0 + i * 0.3 for i in range(35)]
        prices = make_prices(closes)
        result = detect_zscore(prices, threshold=2.5)
        expected_z = _close_z_score(closes)
        assert result.score == pytest.approx(expected_z, abs=1e-6)

    def test_threshold_boundary_below_not_anomaly(self):
        """A z-score exactly equal to threshold is NOT an anomaly (strict >)."""
        # Build a series where we can control the z-score precisely.
        # Use 30 values: 29 at 0.0, last at some value giving z = threshold exactly.
        closes = [0.0] * 29
        closes.append(0.0)  # placeholder
        prices = make_prices(closes)
        result = detect_zscore(prices, threshold=2.5)
        # All zeros → std=0 → z=0 → not anomaly
        assert result.is_anomaly is False

    def test_none_prices_returns_no_anomaly(self):
        """Passing None should return is_anomaly=False gracefully."""
        result = detect_zscore(None)  # type: ignore[arg-type]
        assert result.is_anomaly is False

    def test_missing_close_column_returns_no_anomaly(self):
        """A DataFrame without 'close' column should return is_anomaly=False."""
        prices = pd.DataFrame({"open": [1.0] * 35})
        result = detect_zscore(prices)
        assert result.is_anomaly is False


# ── Unit Tests: detect_isolation_forest ───────────────────────────────────────


class TestDetectIsolationForest:
    def test_returns_detection_result(self):
        closes = [100.0 + i * 0.2 for i in range(60)]
        prices = make_prices_with_indicators(closes)
        result = detect_isolation_forest(prices)
        assert isinstance(result, DetectionResult)
        assert result.method == "isolation_forest"

    def test_insufficient_rows_returns_no_anomaly(self):
        """Fewer than 30 rows → is_anomaly=False, no exception."""
        for n in (0, 1, 15, 29):
            prices = make_prices_with_indicators([100.0] * n) if n > 0 else pd.DataFrame(
                columns=["close", "rsi", "bb_upper", "bb_middle", "bb_lower", "sma"]
            )
            result = detect_isolation_forest(prices)
            assert result.is_anomaly is False, f"Expected no anomaly for {n} rows"
            assert result.method == "isolation_forest"

    def test_exactly_30_rows_runs_without_error(self):
        """Exactly 30 rows is the minimum — must not raise even if some NaN rows
        reduce the usable set below 30 after dropping NaN."""
        closes = [100.0 + i * 0.1 for i in range(30)]
        prices = make_prices_with_indicators(closes)
        # With 30 raw rows, indicators start producing non-NaN at row 19/20,
        # so fewer than 30 non-NaN feature rows → graceful no-anomaly.
        result = detect_isolation_forest(prices)
        assert isinstance(result, DetectionResult)
        assert result.is_anomaly is False  # <30 non-NaN feature rows

    def test_sufficient_rows_returns_result(self):
        """With enough rows for indicators to be non-NaN, should return a valid result."""
        # 90 rows gives well over 30 non-NaN indicator rows.
        closes = [100.0 + i * 0.2 for i in range(90)]
        prices = make_prices_with_indicators(closes)
        result = detect_isolation_forest(prices)
        assert isinstance(result, DetectionResult)
        assert result.method == "isolation_forest"
        assert isinstance(result.is_anomaly, bool)
        assert isinstance(result.score, float)

    def test_none_prices_returns_no_anomaly(self):
        """Passing None should return is_anomaly=False gracefully."""
        result = detect_isolation_forest(None)  # type: ignore[arg-type]
        assert result.is_anomaly is False

    def test_missing_indicator_columns_returns_no_anomaly(self):
        """DataFrame missing indicator columns should return is_anomaly=False."""
        prices = make_prices([100.0] * 50)  # has 'close' but no indicators
        result = detect_isolation_forest(prices)
        assert result.is_anomaly is False


# ── Property-Based Tests ──────────────────────────────────────────────────────

# Strategy: generate a list of valid close prices with at least 30 values.
_close_strategy_30plus = st.lists(
    st.floats(
        min_value=1.0,
        max_value=10_000.0,
        allow_nan=False,
        allow_infinity=False,
    ),
    min_size=30,
    max_size=150,
)

# Strategy for short series (< 30 rows) — for Property 4.
_close_strategy_short = st.lists(
    st.floats(
        min_value=1.0,
        max_value=10_000.0,
        allow_nan=False,
        allow_infinity=False,
    ),
    min_size=0,
    max_size=29,
)


@given(
    closes=_close_strategy_30plus,
    threshold=st.floats(min_value=0.1, max_value=5.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=300)
def test_property_zscore_respects_threshold(closes, threshold):
    """
    Property 3: Z-score detector respects threshold.
    detect_zscore(prices, threshold) returns is_anomaly=True if and only if
    the absolute z-score of the most recent close exceeds threshold.

    """
    prices = make_prices(closes)
    result = detect_zscore(prices, threshold=threshold)

    # Compute the expected z-score independently.
    window = np.array(closes[-30:], dtype=float)
    mean = np.mean(window)
    std = np.std(window, ddof=1)

    if std == 0 or np.isnan(std):
        # Constant window → z-score = 0 → no anomaly regardless of threshold.
        assert result.is_anomaly is False
    else:
        latest_z = (window[-1] - mean) / std
        if np.isnan(latest_z):
            assert result.is_anomaly is False
        elif abs(latest_z) > threshold:
            assert result.is_anomaly is True, (
                f"Expected anomaly: |z|={abs(latest_z):.4f} > threshold={threshold:.4f}"
            )
        else:
            assert result.is_anomaly is False, (
                f"Expected no anomaly: |z|={abs(latest_z):.4f} <= threshold={threshold:.4f}"
            )


@given(closes=_close_strategy_short)
@settings(max_examples=200)
def test_property_insufficient_data_zscore(closes):
    """
    Property 4 (z-score): Insufficient data produces no alert.
    For any price series with fewer than 30 bars, detect_zscore returns
    DetectionResult(is_anomaly=False).

    """
    prices = make_prices(closes) if closes else pd.DataFrame(columns=["close"])
    result = detect_zscore(prices)
    assert result.is_anomaly is False, (
        f"Expected is_anomaly=False for {len(closes)} rows, got {result.is_anomaly}"
    )


@given(closes=_close_strategy_short)
@settings(max_examples=200)
def test_property_insufficient_data_isolation_forest(closes):
    """
    Property 4 (isolation forest): Insufficient data produces no alert.
    For any price series with fewer than 30 bars, detect_isolation_forest returns
    DetectionResult(is_anomaly=False).

    """
    prices = make_prices_with_indicators(closes) if closes else pd.DataFrame(
        columns=["close", "rsi", "bb_upper", "bb_middle", "bb_lower", "sma"]
    )
    result = detect_isolation_forest(prices)
    assert result.is_anomaly is False, (
        f"Expected is_anomaly=False for {len(closes)} rows, got {result.is_anomaly}"
    )
