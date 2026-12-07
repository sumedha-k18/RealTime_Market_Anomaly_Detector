"""
detectors.py — Anomaly detection strategies for the Market Anomaly Detector.

Provides two detection methods:
  - detect_zscore: flags when the latest close's z-score (30-day rolling) exceeds a threshold
  - detect_isolation_forest: flags when IsolationForest scores the latest row as an outlier

Both functions return DetectionResult(is_anomaly=False) when fewer than 30 rows are available.

Note: DetectionResult here is a plain Python dataclass (internal computation result).
The Pydantic DetectionResult in models.py is the API-layer schema.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import IsolationForest

logger = logging.getLogger(__name__)

# Minimum number of rows required before any detector will run.
_MIN_ROWS = 30

# Feature columns used by the Isolation Forest detector.
_IF_FEATURE_COLS = ["rsi", "bb_upper", "bb_middle", "bb_lower", "sma"]


@dataclass
class DetectionResult:
    """Internal result returned by both detector functions.

    Attributes
    ----------
    is_anomaly : bool
        True when the detector has flagged the most recent observation.
    score : float
        The raw numeric score produced by the detector
        (z-score for zscore method; decision-function value for isolation_forest).
    method : str
        Name of the detection method used ("zscore" or "isolation_forest").
    """

    is_anomaly: bool
    score: float
    method: str


def detect_zscore(
    prices: pd.DataFrame, threshold: float = 2.5
) -> DetectionResult:
    """Compute z-score of close over a 30-day rolling window.

    Returns DetectionResult(is_anomaly, score, method="zscore").
    Returns is_anomaly=False without raising if fewer than 30 rows are available.

    Parameters
    ----------
    prices : pd.DataFrame
        DataFrame with at least a 'close' column indexed by date.
    threshold : float
        Absolute z-score value above which an anomaly is flagged (default 2.5).

    Returns
    -------
    DetectionResult
        is_anomaly=True iff |z-score of latest close| > threshold.
    """
    if prices is None or len(prices) < _MIN_ROWS or "close" not in prices.columns:
        logger.debug(
            "detect_zscore: fewer than %d rows — skipping detection.", _MIN_ROWS
        )
        return DetectionResult(is_anomaly=False, score=0.0, method="zscore")

    close = prices["close"]

    # Rolling statistics over a 30-day window (require exactly 30 observations).
    rolling = close.rolling(window=_MIN_ROWS, min_periods=_MIN_ROWS)
    rolling_mean = rolling.mean()
    rolling_std = rolling.std(ddof=1)

    # Compute z-score for each row.
    zscore = (close - rolling_mean) / rolling_std

    # Examine only the most recent observation.
    latest_z = zscore.iloc[-1]

    # Guard against NaN (can occur if std is 0 or window not yet full).
    if pd.isna(latest_z):
        logger.debug("detect_zscore: latest z-score is NaN — returning is_anomaly=False.")
        return DetectionResult(is_anomaly=False, score=0.0, method="zscore")

    is_anomaly = bool(abs(latest_z) > threshold)
    return DetectionResult(is_anomaly=is_anomaly, score=float(latest_z), method="zscore")


def detect_isolation_forest(prices: pd.DataFrame) -> DetectionResult:
    """Train IsolationForest on indicator columns and score the latest row.

    Returns DetectionResult(is_anomaly, score, method="isolation_forest").
    Returns is_anomaly=False without raising if fewer than 30 rows are available.

    Feature columns used: rsi, bb_upper, bb_middle, bb_lower, sma.
    NaN rows are dropped before training and scoring.
    The latest available (non-NaN) row is scored.

    Parameters
    ----------
    prices : pd.DataFrame
        DataFrame that includes the indicator columns produced by compute_indicators().

    Returns
    -------
    DetectionResult
        is_anomaly=True if IsolationForest predicts -1 for the latest row.
    """
    if prices is None or len(prices) < _MIN_ROWS:
        logger.debug(
            "detect_isolation_forest: fewer than %d rows — skipping detection.",
            _MIN_ROWS,
        )
        return DetectionResult(is_anomaly=False, score=0.0, method="isolation_forest")

    # Check that all required feature columns exist.
    missing = [col for col in _IF_FEATURE_COLS if col not in prices.columns]
    if missing:
        logger.warning(
            "detect_isolation_forest: missing indicator columns %s — returning is_anomaly=False.",
            missing,
        )
        return DetectionResult(is_anomaly=False, score=0.0, method="isolation_forest")

    # Work only with the feature columns; drop rows with any NaN.
    features = prices[_IF_FEATURE_COLS].dropna()

    if len(features) < _MIN_ROWS:
        logger.debug(
            "detect_isolation_forest: only %d non-NaN rows after dropping NaN — skipping.",
            len(features),
        )
        return DetectionResult(is_anomaly=False, score=0.0, method="isolation_forest")

    model = IsolationForest(contamination="auto", random_state=42)
    model.fit(features)

    # Score the last row.
    last_row = features.iloc[[-1]]
    prediction = model.predict(last_row)[0]          # 1 = inlier, -1 = outlier
    score = float(model.decision_function(last_row)[0])  # negative = more anomalous

    is_anomaly = prediction == -1
    return DetectionResult(
        is_anomaly=bool(is_anomaly), score=score, method="isolation_forest"
    )
