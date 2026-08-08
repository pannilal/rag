"""Commodity technical indicators."""

from __future__ import annotations

import numpy as np
import pandas as pd


def returns(df: pd.DataFrame, price_col: str = "close") -> pd.Series:
    return df[price_col].pct_change()


def volatility(df: pd.DataFrame, window: int = 20, price_col: str = "close", annualization: int = 252) -> pd.Series:
    return returns(df, price_col).rolling(window).std() * (annualization**0.5)


def moving_average(df: pd.DataFrame, window: int, price_col: str = "close") -> pd.Series:
    return df[price_col].rolling(window).mean()


def rsi(df: pd.DataFrame, window: int = 14, price_col: str = "close") -> pd.Series:
    delta = df[price_col].diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = -delta.clip(upper=0).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    output = 100 - (100 / (1 + rs))
    output = output.mask((loss == 0) & (gain > 0), 100)
    output = output.mask((loss == 0) & (gain == 0), 50)
    return output


def drawdown(df: pd.DataFrame, price_col: str = "close") -> pd.Series:
    running_max = df[price_col].cummax()
    return (df[price_col] / running_max) - 1


def add_indicators(
    df: pd.DataFrame,
    ma_windows: tuple[int, ...] = (20, 50, 100, 200),
    vol_windows: tuple[int, ...] = (20, 60, 120),
    rsi_window: int = 14,
) -> pd.DataFrame:
    """Return a copy with returns, volatility, moving averages, RSI, drawdown."""
    output = df.sort_values("date").copy()
    output["return"] = returns(output)
    output["drawdown"] = drawdown(output)
    output[f"rsi_{rsi_window}"] = rsi(output, rsi_window)
    for window in ma_windows:
        output[f"ma_{window}"] = moving_average(output, window)
    for window in vol_windows:
        output[f"volatility_{window}"] = volatility(output, window)
    return output
