import pandas as pd

from commodity_rag.analytics.formatting import forecast_markdown, format_forecast_table


def test_forecast_table_avoids_scientific_notation():
    forecast = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-03-01"]),
            "bear": [-1745230.0],
            "base": [5900.07],
            "bull": [1757030.0],
        }
    )

    table = format_forecast_table(forecast)

    assert table["month"].iloc[0] == "2026-03"
    assert table["bear"].iloc[0] == "0.00"
    assert table["base"].iloc[0] == "5,900.07"
    assert "e+" not in forecast_markdown(forecast).lower()
