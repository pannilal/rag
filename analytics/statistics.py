"""Statistical analytics and commodity comparison."""

from __future__ import annotations

import pandas as pd


def summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize price, return, volatility, and drawdown by commodity."""
    frame = df.copy()
    if "return" not in frame.columns:
        frame["return"] = frame.groupby("commodity")["close"].pct_change()
    grouped = frame.groupby("commodity", dropna=False)
    return grouped.agg(
        observations=("close", "count"),
        start_date=("date", "min"),
        end_date=("date", "max"),
        latest_close=("close", "last"),
        average_close=("close", "mean"),
        min_close=("close", "min"),
        max_close=("close", "max"),
        average_return=("return", "mean"),
        return_volatility=("return", "std"),
    ).reset_index()


def seasonality(df: pd.DataFrame) -> pd.DataFrame:
    """Average monthly return by commodity."""
    frame = df.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["month"] = frame["date"].dt.month
    frame["return"] = frame.groupby("commodity")["close"].pct_change()
    return frame.groupby(["commodity", "month"], dropna=False)["return"].mean().reset_index()


def correlation(df: pd.DataFrame) -> pd.DataFrame:
    """Correlation matrix across commodity returns."""
    frame = df.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    wide = frame.pivot_table(index="date", columns="commodity", values="close", aggfunc="last").sort_index()
    return wide.pct_change().corr()


def latest_snapshot(df: pd.DataFrame, commodity: str | None = None, rows: int = 5) -> pd.DataFrame:
    """Return latest rows for one commodity or all commodities."""
    frame = df.copy()
    if commodity and commodity != "All":
        frame = frame[frame["commodity"].astype(str).str.lower() == commodity.lower()]
    return frame.sort_values("date").tail(rows)

