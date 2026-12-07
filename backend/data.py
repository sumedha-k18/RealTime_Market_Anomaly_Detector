"""
data.py — yfinance price fetching for the Market Anomaly Detector.
"""

import logging

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def fetch_prices(ticker: str, period: str = "90d") -> pd.DataFrame:
    """
    Fetch daily OHLCV data for *ticker* over the given *period*.

    Returns a DataFrame with lowercase columns [open, high, low, close, volume]
    indexed by date (DatetimeIndex).  Returns an empty DataFrame (no columns)
    if yfinance raises an exception or returns no data.
    """
    try:
        raw: pd.DataFrame = yf.download(
            ticker,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("yfinance raised an error for ticker %r: %s", ticker, exc)
        return pd.DataFrame()

    if raw.empty:
        logger.warning("yfinance returned no data for ticker %r (period=%s)", ticker, period)
        return pd.DataFrame()

    # yfinance may return a MultiIndex column (ticker, field) when a single
    # ticker is requested with some versions — flatten to a plain Index.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    # Normalise to lowercase column names.
    raw.columns = [col.lower() for col in raw.columns]

    # Keep only the five OHLCV columns we care about.
    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        logger.warning(
            "yfinance response for %r is missing expected columns: %s",
            ticker,
            missing,
        )
        return pd.DataFrame()

    df = raw[required].copy()

    # Ensure the index is a clean DatetimeIndex (drop any timezone info so
    # downstream code doesn't have to worry about tz-aware arithmetic).
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"

    return df
