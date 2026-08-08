import pandas as pd

from commodity_rag.analytics.indicators import add_indicators, drawdown, rsi
from commodity_rag.analytics.statistics import correlation, seasonality, summary_statistics


def sample_prices():
    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    return pd.DataFrame(
        {
            "date": list(dates) * 2,
            "close": list(range(100, 140)) + list(range(200, 240)),
            "open": list(range(100, 140)) + list(range(200, 240)),
            "high": list(range(101, 141)) + list(range(201, 241)),
            "low": list(range(99, 139)) + list(range(199, 239)),
            "volume": [1000] * 80,
            "commodity": ["Wheat"] * 40 + ["Corn"] * 40,
        }
    )


def test_indicators_are_added():
    enriched = add_indicators(sample_prices(), ma_windows=(5,), vol_windows=(5,), rsi_window=5)

    assert "return" in enriched.columns
    assert "ma_5" in enriched.columns
    assert "volatility_5" in enriched.columns
    assert "rsi_5" in enriched.columns
    assert "drawdown" in enriched.columns


def test_statistics_outputs():
    prices = sample_prices()

    assert set(summary_statistics(prices)["commodity"]) == {"Wheat", "Corn"}
    assert not seasonality(prices).empty
    assert correlation(prices).shape == (2, 2)
    assert drawdown(prices[prices["commodity"] == "Wheat"]).min() == 0
    assert rsi(prices[prices["commodity"] == "Wheat"], window=5).dropna().iloc[-1] > 90

