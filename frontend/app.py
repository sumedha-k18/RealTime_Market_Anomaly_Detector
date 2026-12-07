"""
app.py — Streamlit dashboard for the Market Anomaly Detector.

Connects to the FastAPI backend (localhost:8000) to:
  - POST /analyze  → fetch prices, compute indicators, run detector
  - GET  /alerts   → retrieve alert history for a ticker

"""

from __future__ import annotations

import requests
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

API_URL = "http://localhost:8000"


# ---------------------------------------------------------------------------
# Chart rendering
# ---------------------------------------------------------------------------


def render_chart(prices: list[dict], detection: dict) -> None:
    """
    Renders a two-row Plotly figure:
      Row 1: Price line + SMA + Bollinger Bands + anomaly markers (red)
      Row 2: RSI with overbought/oversold reference lines

    """
    if not prices:
        st.info("No price data available to chart.")
        return

    # Extract series from the list of price dicts
    dates = [p["date"] for p in prices]
    closes = [p.get("close") for p in prices]
    smas = [p.get("sma") for p in prices]
    bb_upper = [p.get("bb_upper") for p in prices]
    bb_middle = [p.get("bb_middle") for p in prices]
    bb_lower = [p.get("bb_lower") for p in prices]
    rsis = [p.get("rsi") for p in prices]

    # --- Build subplot figure: price (row 1) + RSI (row 2) ---
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.7, 0.3],
        vertical_spacing=0.05,
        subplot_titles=("Price", "RSI (14)"),
    )

    # Close price line
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=closes,
            name="Close",
            line=dict(color="#1f77b4", width=1.5),
        ),
        row=1,
        col=1,
    )

    # SMA line
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=smas,
            name="SMA (20)",
            line=dict(color="#ff7f0e", width=1.2, dash="dot"),
        ),
        row=1,
        col=1,
    )

    # Bollinger Bands — upper and lower as a shaded band
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=bb_upper,
            name="BB Upper",
            line=dict(color="#aec7e8", width=0.8),
            showlegend=True,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=bb_lower,
            name="BB Lower",
            line=dict(color="#aec7e8", width=0.8),
            fill="tonexty",  # fills between upper and lower
            fillcolor="rgba(174, 199, 232, 0.2)",
            showlegend=True,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=bb_middle,
            name="BB Middle",
            line=dict(color="#9ecae1", width=0.8, dash="dash"),
        ),
        row=1,
        col=1,
    )

    # Anomaly marker — red dot at the most recent close if flagged
    if detection.get("is_anomaly") and dates and closes:
        fig.add_trace(
            go.Scatter(
                x=[dates[-1]],
                y=[closes[-1]],
                name="Anomaly",
                mode="markers",
                marker=dict(color="red", size=12, symbol="circle"),
            ),
            row=1,
            col=1,
        )

    # RSI line
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=rsis,
            name="RSI (14)",
            line=dict(color="#2ca02c", width=1.2),
        ),
        row=2,
        col=1,
    )

    # RSI reference lines at 70 (overbought) and 30 (oversold)
    for level, label, color in [(70, "Overbought", "rgba(255,0,0,0.4)"), (30, "Oversold", "rgba(0,0,255,0.4)")]:
        fig.add_hline(
            y=level,
            line=dict(color=color, width=1, dash="dash"),
            row=2,
            col=1,
            annotation_text=label,
            annotation_position="right",
        )

    fig.update_layout(
        height=600,
        margin=dict(l=40, r=40, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="Price (USD)", row=1, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=2, col=1)
    fig.update_xaxes(title_text="Date", row=2, col=1)

    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Alert banner
# ---------------------------------------------------------------------------


def show_alert_banner(alert: dict | None) -> None:
    """
    Displays a success or info banner depending on whether an alert was created.
    
    """
    if alert is None:
        st.info("No anomaly detected — no alert created.")
    else:
        st.warning(
            f"⚠️ Anomaly detected!  "
            f"Method: **{alert.get('method')}** | "
            f"Score: **{alert.get('score', 0):.4f}** | "
            f"Timestamp: {alert.get('timestamp', 'N/A')}"
        )


# ---------------------------------------------------------------------------
# Alert history table
# ---------------------------------------------------------------------------


def show_alert_history(ticker: str) -> None:
    """
    Calls GET /alerts?ticker=<ticker> and renders the results as a dataframe.
   
    """
    st.subheader("Alert History")
    if not ticker:
        st.caption("Enter a ticker symbol to load alert history.")
        return

    try:
        resp = requests.get(f"{API_URL}/alerts", params={"ticker": ticker}, timeout=10)
        if resp.ok:
            alerts = resp.json()
            if alerts:
                st.dataframe(alerts, use_container_width=True)
            else:
                st.caption(f"No alerts found for **{ticker}**.")
        else:
            # Attempt to surface a descriptive error from the API
            try:
                detail = resp.json().get("detail", "API error")
            except Exception:
                detail = f"HTTP {resp.status_code}"
            st.error(f"Could not load alert history: {detail}")
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach the API server. Make sure the backend is running at http://localhost:8000.")
    except Exception:
        # Never expose a raw stack trace to the UI 
        st.error("An unexpected error occurred while loading alert history.")


# ---------------------------------------------------------------------------
# Main app layout
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="Market Anomaly Detector",
        page_icon="📈",
        layout="wide",
    )
    st.title("📈 Market Anomaly Detector")
    st.caption("Enter a ticker, choose a detection method, and click **Run Analysis**.")

    # ----------------------------------------------------------------
    # Sidebar controls
    # ----------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Configuration")

        ticker = st.text_input(
            "Ticker Symbol",
            value="AAPL",
            placeholder="e.g. AAPL, MSFT, TSLA",
        ).strip().upper()

        method_label = st.radio(
            "Detection Method",
            options=["Z-Score", "Isolation Forest"],
            index=0,
        )
        # Map display label → API value
        method = "zscore" if method_label == "Z-Score" else "isolation_forest"

        # Threshold slider is only meaningful for z-score
        threshold = 2.5
        if method == "zscore":
            threshold = st.slider(
                "Z-Score Threshold",
                min_value=1.0,
                max_value=4.0,
                value=2.5,
                step=0.1,
                help="Flag an anomaly when |z-score| exceeds this value.",
            )

        run_clicked = st.button("🚀 Run Analysis", use_container_width=True)

    # ----------------------------------------------------------------
    # Main content area
    # ----------------------------------------------------------------

    if run_clicked:
        if not ticker:
            st.error("Please enter a ticker symbol before running analysis.")
        else:
            payload = {
                "ticker": ticker,
                "method": method,
                "threshold": threshold,
            }

            with st.spinner(f"Analysing {ticker}…"):
                try:
                    resp = requests.post(
                        f"{API_URL}/analyze",
                        json=payload,
                        timeout=30,  # yfinance can be slow
                    )

                    if resp.ok:
                        data = resp.json()

                        # Render price + indicator + RSI chart 
                        render_chart(data["prices"], data["detection"])

                        # Show detection result banner 
                        show_alert_banner(data.get("alert"))

                        # Detection metadata expander
                        with st.expander("Detection details"):
                            detection = data["detection"]
                            st.write(f"**Method:** {detection.get('method')}")
                            st.write(f"**Score:** {detection.get('score', 0):.4f}")
                            st.write(f"**Anomaly flagged:** {detection.get('is_anomaly')}")

                    else:
                        # Surface API error without stack trace (Requirement 6.4)
                        try:
                            detail = resp.json().get("detail", "API error")
                        except Exception:
                            detail = f"HTTP {resp.status_code}"
                        st.error(f"Analysis failed: {detail}")

                except requests.exceptions.ConnectionError:
                    st.error(
                        "Cannot reach the API server. "
                        "Make sure the backend is running at http://localhost:8000."
                    )
                except requests.exceptions.Timeout:
                    st.error("Request timed out. The backend may be overloaded — try again.")
                except Exception:
                    # Never expose a raw stack trace to the UI 
                    st.error("An unexpected error occurred. Please try again.")

    # ----------------------------------------------------------------
    # Alert history — always visible 
    # ----------------------------------------------------------------
    st.divider()
    show_alert_history(ticker)


if __name__ == "__main__":
    main()
