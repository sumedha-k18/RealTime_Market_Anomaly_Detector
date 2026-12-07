"""
main.py — FastAPI application entry point for the Market Anomaly Detector.

Routes:
  POST /analyze  — fetch prices, compute indicators, run detector, save alert
  GET  /alerts   — retrieve stored alerts, newest first, with optional ticker filter
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy.orm import Session

# Load .env before anything that reads environment variables (e.g. database.py).
load_dotenv()

from backend.database import Base, engine, get_db  # noqa: E402
from backend.data import fetch_prices  # noqa: E402
from backend.indicators import compute_indicators  # noqa: E402
from backend.detectors import detect_zscore, detect_isolation_forest  # noqa: E402
from backend.models import (  # noqa: E402
    Alert,
    AlertSchema,
    AnalyzeRequest,
    AnalyzeResponse,
    DetectionResult,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan — create tables on startup
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create all DB tables at startup (idempotent via CREATE TABLE IF NOT EXISTS)."""
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables ensured.")
    yield
    # Nothing to tear down for this MVP.


app = FastAPI(
    title="Market Anomaly Detector API",
    version="0.1.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# POST /analyze
# ---------------------------------------------------------------------------


@app.post("/analyze")
async def analyze(
    request: AnalyzeRequest,
    db: Session = Depends(get_db),
) -> AnalyzeResponse:
    """
    Fetches prices, computes indicators, runs the selected detector,
    saves an Alert if flagged, and returns the full payload.
    """
    # 1. Fetch prices
    prices_df = fetch_prices(request.ticker)

    # 2. Handle empty / insufficient data
    if prices_df.empty:
        return AnalyzeResponse(
            ticker=request.ticker,
            prices=[],
            detection=DetectionResult(
                is_anomaly=False,
                score=0.0,
                method=request.method,
            ),
            alert=None,
        )

    # 3. Compute technical indicators (mutates prices_df in place)
    prices_df = compute_indicators(prices_df)

    # 4. Run the selected detector
    if request.method == "zscore":
        raw_detection = detect_zscore(prices_df, threshold=request.threshold)
    else:
        raw_detection = detect_isolation_forest(prices_df)

    # Convert internal dataclass → Pydantic schema
    detection = DetectionResult(
        is_anomaly=raw_detection.is_anomaly,
        score=raw_detection.score,
        method=raw_detection.method,
    )

    # 5. Persist alert if flagged
    alert_schema: AlertSchema | None = None
    if detection.is_anomaly:
        now = datetime.now(tz=timezone.utc).replace(tzinfo=None)  # store as naive UTC
        db_alert = Alert(
            ticker=request.ticker,
            timestamp=now,
            method=detection.method,
            score=detection.score,
        )
        try:
            db.add(db_alert)
            db.commit()
            db.refresh(db_alert)
            alert_schema = AlertSchema.model_validate(db_alert)
            logger.info(
                "Alert saved for ticker=%s method=%s score=%.4f",
                request.ticker,
                detection.method,
                detection.score,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "DB write failed for ticker=%s: %s — continuing without saving alert.",
                request.ticker,
                exc,
            )
            db.rollback()

    # 6. Serialise prices DataFrame to a list of dicts
    # Reset index so 'date' becomes a regular column, then convert to ISO strings.
    prices_df_out = prices_df.reset_index()
    prices_df_out["date"] = prices_df_out["date"].astype(str)
    prices_list = prices_df_out.to_dict(orient="records")

    return AnalyzeResponse(
        ticker=request.ticker,
        prices=prices_list,
        detection=detection,
        alert=alert_schema,
    )


# ---------------------------------------------------------------------------
# GET /alerts
# ---------------------------------------------------------------------------


@app.get("/alerts")
async def get_alerts(
    ticker: str | None = None,
    db: Session = Depends(get_db),
) -> list[AlertSchema]:
    """
    Returns stored alerts ordered by timestamp descending.
    Optionally filtered by ticker (exact match).
    """
    query = db.query(Alert).order_by(Alert.timestamp.desc())

    if ticker is not None:
        query = query.filter(Alert.ticker == ticker)

    alerts = query.all()
    return [AlertSchema.model_validate(a) for a in alerts]
