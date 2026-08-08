"""Plotly visualizations for commodity analytics."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from commodity_rag.analytics.indicators import add_indicators


def commodity_dashboard_figure(
    prices: pd.DataFrame,
    commodity: str,
    forecast: pd.DataFrame | None = None,
) -> go.Figure:
    """Create a Bloomberg-style commodity chart for one commodity."""
    frame = prices.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame[frame["commodity"].astype(str).str.lower() == commodity.lower()].dropna(subset=["date", "close"])
    frame = add_indicators(frame).sort_values("date")

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.58, 0.2, 0.22],
        subplot_titles=("Price, MA50, MA200, Forecast Cone", "RSI", "Volatility"),
    )

    fig.add_trace(go.Scatter(x=frame["date"], y=frame["close"], name="Price", line=dict(color="#f5b342", width=2)), row=1, col=1)
    if "ma_50" in frame:
        fig.add_trace(go.Scatter(x=frame["date"], y=frame["ma_50"], name="MA50", line=dict(color="#3fa7d6", width=1.5)), row=1, col=1)
    if "ma_200" in frame:
        fig.add_trace(go.Scatter(x=frame["date"], y=frame["ma_200"], name="MA200", line=dict(color="#f95738", width=1.5)), row=1, col=1)

    if forecast is not None and not forecast.empty:
        forecast_frame = forecast.copy()
        forecast_frame["date"] = pd.to_datetime(forecast_frame["date"], errors="coerce")
        fig.add_trace(go.Scatter(x=forecast_frame["date"], y=forecast_frame["bull"], name="Bull", line=dict(color="#33c481", dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=forecast_frame["date"], y=forecast_frame["base"], name="Base", line=dict(color="#ffffff", dash="dash")), row=1, col=1)
        fig.add_trace(go.Scatter(x=forecast_frame["date"], y=forecast_frame["bear"], name="Bear", line=dict(color="#ff5c5c", dash="dot")), row=1, col=1)

    rsi_col = next((column for column in frame.columns if column.startswith("rsi_")), None)
    if rsi_col:
        fig.add_trace(go.Scatter(x=frame["date"], y=frame[rsi_col], name="RSI", line=dict(color="#b8f7ff")), row=2, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color="#888", row=2, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="#888", row=2, col=1)

    vol_col = "volatility_60" if "volatility_60" in frame else next((column for column in frame.columns if column.startswith("volatility_")), None)
    if vol_col:
        fig.add_trace(go.Scatter(x=frame["date"], y=frame[vol_col], name="Volatility", line=dict(color="#d6b3ff")), row=3, col=1)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111111",
        plot_bgcolor="#111111",
        font=dict(color="#e6e6e6", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=30, r=20, t=70, b=30),
        height=720,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#2a2a2a")
    fig.update_yaxes(showgrid=True, gridcolor="#2a2a2a")
    return fig

