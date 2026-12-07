"""
indicators.py — Technical indicator computation for the Market Anomaly Detector.

Computes RSI-14, Bollinger Bands-20, and SMA-20 from a price DataFrame.
All indicators use NaN for rows where insufficient bars are available.
"""

import pandas as pd


def compute_indicators(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Adds columns: rsi, bb_upper, bb_middle, bb_lower, sma to the prices
    DataFrame. Returns the same DataFrame (with NaN where insufficient data).

    Parameters
    ----------
    prices : pd.DataFrame
        DataFrame with at least a 'close' column indexed by date.

    Returns
    -------
    pd.DataFrame
        The same DataFrame with the following columns added (or overwritten):
        - rsi        : 14-period RSI via Wilder's smoothing (EWM com=13)
        - bb_upper   : 20-period Bollinger upper band (mean + 2*std)
        - bb_middle  : 20-period Bollinger middle band (rolling mean)
        - bb_lower   : 20-period Bollinger lower band (mean - 2*std)
        - sma        : 20-period simple moving average of close

    Rows with insufficient history are left as NaN rather than producing
    partial/inaccurate values (min_periods equals the lookback period).
    """
    if prices.empty or "close" not in prices.columns:
        # Return with all indicator columns set to NaN
        for col in ("rsi", "bb_upper", "bb_middle", "bb_lower", "sma"):
            prices[col] = float("nan")
        return prices

    close = prices["close"]

    # ── RSI (14-period, Wilder's smoothing) ──────────────────────────────────
    # Wilder's smoothing is equivalent to EWM with com=13 (alpha = 1/14).
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # Use adjust=False to replicate the recursive Wilder formula exactly.
    # min_periods=14 ensures the first value only appears once 14 deltas exist.
    avg_gain = gain.ewm(com=13, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(com=13, adjust=False, min_periods=14).mean()

    # Avoid division by zero: when avg_loss == 0, RSI = 100.
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    prices["rsi"] = 100 - (100 / (1 + rs))
    # Where avg_loss is 0 (all gains), RSI should be 100.
    prices.loc[avg_loss == 0, "rsi"] = 100.0

    # ── Bollinger Bands (20-period, 2 std devs) ───────────────────────────────
    rolling_20 = close.rolling(window=20, min_periods=20)
    bb_middle = rolling_20.mean()
    bb_std = rolling_20.std(ddof=1)  # sample std, consistent with typical BB

    prices["bb_middle"] = bb_middle
    prices["bb_upper"] = bb_middle + 2 * bb_std
    prices["bb_lower"] = bb_middle - 2 * bb_std

    # ── SMA (20-period) ───────────────────────────────────────────────────────
    prices["sma"] = close.rolling(window=20, min_periods=20).mean()

    return prices
