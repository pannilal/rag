import pandas as pd

from commodity_rag.rag.pipeline import CommodityRAGPipeline


def test_forecast_cone_is_bounded_for_extreme_history():
    dates = pd.date_range("2020-01-01", periods=72, freq="MS")
    prices = [100.0]
    for index in range(1, len(dates)):
        jump = 4.0 if index % 12 == 0 else 1.05
        prices.append(prices[-1] * jump)
    frame = pd.DataFrame({"date": dates, "close": prices, "commodity": "Copper"})

    forecast = CommodityRAGPipeline._forecast_cone(frame, months=12)

    assert forecast is not None
    last_price = frame["close"].iloc[-1]
    assert forecast[["bear", "base", "bull"]].max().max() <= round(last_price * 3.0, 4)
    assert forecast[["bear", "base", "bull"]].min().min() >= round(last_price * 0.25, 4)
    assert (forecast["bear"] <= forecast["base"]).all()
    assert (forecast["base"] <= forecast["bull"]).all()
