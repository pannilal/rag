import pandas as pd

from commodity_rag.ingestion.excel_loader import PriceDataLoader


def test_normalize_ohlcv_dataframe():
    loader = PriceDataLoader()
    raw = pd.DataFrame(
        {
            "Date": ["2024-01-01", "2024-01-02"],
            "Open": [10, 11],
            "High": [12, 13],
            "Low": [9, 10],
            "Close": [11, 12],
            "Volume": [100, 150],
        }
    )

    cleaned = loader.normalize_dataframe(raw, commodity="Wheat")

    assert list(cleaned.columns) == ["date", "open", "high", "low", "close", "volume", "commodity"]
    assert cleaned["commodity"].iloc[0] == "Wheat"
    assert cleaned["close"].iloc[-1] == 12


def test_normalize_long_format_dataframe():
    loader = PriceDataLoader()
    raw = pd.DataFrame(
        {
            "Date": ["2024-01-01", "2024-02-01"],
            "Commodity": ["Corn", "Corn"],
            "Value": [200.0, 210.0],
        }
    )

    cleaned = loader.normalize_dataframe(raw)

    assert cleaned["commodity"].iloc[0] == "Corn"
    assert cleaned["close"].iloc[1] == 210.0


def test_normalize_world_bank_dataset_columns():
    loader = PriceDataLoader()
    raw = pd.DataFrame(
        {
            "date": ["1960-01-01", "1960-02-01"],
            "commodity_name": ["Aluminum", "Aluminum"],
            "price_nominal_usd": [511.47, 512.00],
            "unit": ["($/mt)", "($/mt)"],
        }
    )

    cleaned = loader.normalize_dataframe(raw)

    assert cleaned["commodity"].iloc[0] == "Aluminum"
    assert cleaned["close"].iloc[-1] == 512.00


def test_normalize_wide_dataset_with_commodity_price_columns():
    loader = PriceDataLoader()
    raw = pd.DataFrame(
        {
            "Date": ["2024-01-01", "2024-02-01"],
            "Copper": [8450.0, 8525.0],
            "Wheat": [242.0, 251.5],
            "Source": ["local", "local"],
        }
    )

    cleaned = loader.normalize_dataframe(raw)

    assert set(cleaned["commodity"]) == {"Copper", "Wheat"}
    assert cleaned.loc[cleaned["commodity"] == "Copper", "close"].tolist() == [8450.0, 8525.0]
    assert cleaned.loc[cleaned["commodity"] == "Wheat", "close"].tolist() == [242.0, 251.5]


def test_normalize_year_month_single_price_file_uses_default_commodity():
    loader = PriceDataLoader()
    raw = pd.DataFrame(
        {
            "Year": [2024, 2024],
            "Month": [1, 2],
            "Price": [8400.0, 8500.0],
        }
    )

    cleaned = loader.normalize_dataframe(raw, commodity="Copper")

    assert cleaned["date"].dt.strftime("%Y-%m-%d").tolist() == ["2024-01-01", "2024-02-01"]
    assert cleaned["commodity"].tolist() == ["Copper", "Copper"]
    assert cleaned["close"].tolist() == [8400.0, 8500.0]


def test_normalize_long_price_file_preserves_product_column():
    loader = PriceDataLoader()
    raw = pd.DataFrame(
        {
            "Date": ["2024-01-01", "2024-02-01"],
            "Product": ["Copper", "Copper"],
            "Close": [8450.0, 8525.0],
        }
    )

    cleaned = loader.normalize_dataframe(raw, commodity="Fallback")

    assert cleaned["commodity"].tolist() == ["Copper", "Copper"]
    assert cleaned["close"].tolist() == [8450.0, 8525.0]
