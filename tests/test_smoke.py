"""
tests/test_smoke.py — Smoke tests for the Market Anomaly Detector API.

Uses FastAPI's TestClient (no live server required) with:
  - SQLite in-memory via DATABASE_URL env var to avoid needing PostgreSQL
  - Mocked backend.data.fetch_prices to avoid real network calls

Tests:
  1. test_happy_path_zscore        — POST /analyze with zscore, 90-bar mock data → HTTP 200, non-empty prices
  2. test_happy_path_isolation_forest — POST /analyze with isolation_forest, 90-bar mock data → HTTP 200, non-empty prices
  3. test_bad_ticker               — POST /analyze with empty DataFrame mock → HTTP 200, empty prices, is_anomaly=False
  4. test_short_history            — POST /analyze with 15-row mock → HTTP 200, is_anomaly=False, no Alert in DB

"""

from __future__ import annotations

import os
import sys

# ---------------------------------------------------------------------------
# IMPORTANT: Set DATABASE_URL *before* any backend imports so that
# backend.database.py reads it when the module is first loaded.
# ---------------------------------------------------------------------------
os.environ.setdefault("DATABASE_URL", "sqlite:///./test_smoke.db")

import importlib
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker


# ---------------------------------------------------------------------------
# Helpers: fake price DataFrames
# ---------------------------------------------------------------------------


def _make_ohlcv(n: int, base_price: float = 150.0) -> pd.DataFrame:
    """Return a minimal OHLCV DataFrame with *n* rows."""
    closes = [base_price + i * 0.1 for i in range(n)]
    idx = pd.date_range("2023-01-01", periods=n, freq="D", name="date")
    return pd.DataFrame(
        {
            "open": closes,
            "high": [c + 1 for c in closes],
            "low": [c - 1 for c in closes],
            "close": closes,
            "volume": [1_000_000] * n,
        },
        index=idx,
    )


# ---------------------------------------------------------------------------
# Session-scoped fixture: SQLite engine + app wiring
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def test_db_url():
    return "sqlite:///./test_smoke.db"


@pytest.fixture(scope="session")
def sqlite_engine(test_db_url):
    """Create an in-memory-ish SQLite engine for the test session."""
    engine = create_engine(test_db_url, connect_args={"check_same_thread": False})
    return engine


@pytest.fixture(scope="session")
def db_session_factory(sqlite_engine):
    return sessionmaker(bind=sqlite_engine)


@pytest.fixture(scope="session", autouse=True)
def setup_db(sqlite_engine):
    """Create all tables at session start; drop the file afterwards."""
    # Need to import Base *after* DATABASE_URL is set.
    import importlib
    import backend.database as db_module

    # Re-point the module's engine to our SQLite engine so create_all works.
    db_module.engine = sqlite_engine
    db_module.SessionLocal = sessionmaker(bind=sqlite_engine)

    from backend.models import Alert  # noqa: F401 — registers the model with Base
    from backend.database import Base

    Base.metadata.create_all(bind=sqlite_engine)

    yield

    Base.metadata.drop_all(bind=sqlite_engine)


@pytest.fixture(scope="session")
def client(setup_db, sqlite_engine, db_session_factory):
    """
    Returns a FastAPI TestClient with get_db overridden to use the SQLite DB.
    The lifespan (which calls create_all) is compatible with SQLite.
    """
    import backend.database as db_module
    from fastapi.testclient import TestClient

    # Ensure app uses our SQLite engine in the lifespan create_all call.
    db_module.engine = sqlite_engine
    db_module.SessionLocal = sessionmaker(bind=sqlite_engine)

    # Import app *after* patching so the lifespan sees the updated engine.
    # Force a fresh import in case it was cached with the old engine.
    if "backend.main" in sys.modules:
        importlib.reload(sys.modules["backend.main"])

    from backend.main import app
    from backend.database import get_db

    def override_get_db():
        db = db_session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Cleanup: remove the SQLite test DB file after the session
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def cleanup_db_file():
    yield
    db_path = Path("test_smoke.db")
    if db_path.exists():
        db_path.unlink()


# ---------------------------------------------------------------------------
# Test 1 & 2: Happy path — z-score and isolation forest
# ---------------------------------------------------------------------------


def test_happy_path_zscore(client):
    """
    POST /analyze with method=zscore and a mocked 90-bar DataFrame
    should return HTTP 200 and a non-empty prices list.

    """
    mock_df = _make_ohlcv(90)

    with patch("backend.main.fetch_prices", return_value=mock_df):
        response = client.post(
            "/analyze",
            json={"ticker": "AAPL", "method": "zscore", "threshold": 2.5},
        )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["ticker"] == "AAPL"
    assert len(data["prices"]) > 0, "Expected non-empty prices list"
    assert "is_anomaly" in data["detection"]
    assert "score" in data["detection"]
    assert "method" in data["detection"]
    assert data["detection"]["method"] == "zscore"


def test_happy_path_isolation_forest(client):
    """
    POST /analyze with method=isolation_forest and a mocked 90-bar DataFrame
    should return HTTP 200 and a non-empty prices list.

    """
    mock_df = _make_ohlcv(90)

    with patch("backend.main.fetch_prices", return_value=mock_df):
        response = client.post(
            "/analyze",
            json={"ticker": "AAPL", "method": "isolation_forest", "threshold": 2.5},
        )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["ticker"] == "AAPL"
    assert len(data["prices"]) > 0, "Expected non-empty prices list"
    assert data["detection"]["method"] == "isolation_forest"


# ---------------------------------------------------------------------------
# Test 3: Bad ticker — empty DataFrame from fetch_prices
# ---------------------------------------------------------------------------


def test_bad_ticker(client):
    """
    POST /analyze when fetch_prices returns an empty DataFrame (simulating
    an unknown ticker like ZZZZZ) should return:
      - HTTP 200
      - Empty prices list
      - is_anomaly=False

    """
    with patch("backend.main.fetch_prices", return_value=pd.DataFrame()):
        response = client.post(
            "/analyze",
            json={"ticker": "ZZZZZ", "method": "zscore", "threshold": 2.5},
        )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["ticker"] == "ZZZZZ"
    assert data["prices"] == [], f"Expected empty prices list, got {data['prices']}"
    assert data["detection"]["is_anomaly"] is False
    assert data["alert"] is None


# ---------------------------------------------------------------------------
# Test 4: Short history — 15 bars, no anomaly, no Alert written to DB
# ---------------------------------------------------------------------------


def test_short_history(client, db_session_factory):
    """
    POST /analyze when fetch_prices returns a 15-row DataFrame (fewer than
    the 30-bar minimum) should return:
      - HTTP 200
      - is_anomaly=False  (detector skips with <30 rows)
      - No Alert persisted to the database

    """
    mock_df = _make_ohlcv(15, base_price=200.0)
    ticker = "NEWCO"

    # Count alerts for this ticker before the call.
    from backend.models import Alert

    with db_session_factory() as session:
        before = session.query(Alert).filter(Alert.ticker == ticker).count()

    with patch("backend.main.fetch_prices", return_value=mock_df):
        response = client.post(
            "/analyze",
            json={"ticker": ticker, "method": "zscore", "threshold": 2.5},
        )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["detection"]["is_anomaly"] is False, (
        f"Expected is_anomaly=False for short history, got {data['detection']}"
    )
    assert data["alert"] is None, "No alert should be returned for short history"

    # Confirm no new Alert row was written.
    with db_session_factory() as session:
        after = session.query(Alert).filter(Alert.ticker == ticker).count()

    assert after == before, (
        f"Expected no new Alert row in DB for <30 bars, but count went {before} → {after}"
    )


# ---------------------------------------------------------------------------
# Import smoke checks
# ---------------------------------------------------------------------------


def test_backend_imports():
    """All backend modules must import without errors."""
    import backend.main  # noqa: F401
    import backend.data  # noqa: F401
    import backend.indicators  # noqa: F401
    import backend.detectors  # noqa: F401
    import backend.models  # noqa: F401
    import backend.database  # noqa: F401


def test_frontend_imports():
    """The Streamlit frontend app module must import without errors."""
    import frontend.app  # noqa: F401
    from frontend.app import main  # noqa: F401

    assert callable(main)
