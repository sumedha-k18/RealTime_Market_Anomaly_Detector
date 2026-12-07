from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict
from sqlalchemy import Column, DateTime, Float, Integer, String

from backend.database import Base


# ---------------------------------------------------------------------------
# SQLAlchemy ORM model
# ---------------------------------------------------------------------------


class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ticker = Column(String(20), nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False)
    method = Column(String(50), nullable=False)
    score = Column(Float, nullable=False)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class AnalyzeRequest(BaseModel):
    ticker: str
    method: Literal["zscore", "isolation_forest"]
    threshold: float = 2.5  # only used for zscore


class DetectionResult(BaseModel):
    is_anomaly: bool
    score: float
    method: str


class AlertSchema(BaseModel):
    id: int
    ticker: str
    timestamp: datetime
    method: str
    score: float

    model_config = ConfigDict(from_attributes=True)


class AnalyzeResponse(BaseModel):
    ticker: str
    prices: list[dict]  # [{date, close, rsi, bb_upper, ...}, ...]
    detection: DetectionResult
    alert: AlertSchema | None
