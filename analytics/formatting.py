"""Formatting helpers for UI-ready analytics tables."""

from __future__ import annotations

import pandas as pd


def format_forecast_table(forecast: pd.DataFrame | None) -> pd.DataFrame:
    """Return a display-safe forecast table without scientific notation."""
    if forecast is None or forecast.empty:
        return pd.DataFrame(columns=["month", "bear", "base", "bull"])

    table = forecast.copy()
    table["month"] = pd.to_datetime(table["date"], errors="coerce").dt.strftime("%Y-%m")
    for column in ["bear", "base", "bull"]:
        if column in table.columns:
            numeric = pd.to_numeric(table[column], errors="coerce").clip(lower=0)
            table[column] = numeric.map(
                lambda value: "" if pd.isna(value) else f"{float(value):,.2f}"
            )
    return table[[column for column in ["month", "bear", "base", "bull"] if column in table.columns]]


def forecast_markdown(forecast: pd.DataFrame | None) -> str:
    """Format forecast as markdown table for LLM prompt context."""
    table = format_forecast_table(forecast)
    if table.empty:
        return "None provided."
    return table.to_markdown(index=False, disable_numparse=True)

