import numpy as np
import pandas as pd

from commodity_rag.analytics.report import (
    build_chat_markdown,
    build_full_report_html,
    build_report_html,
    collect_market_tables,
)


def _sample_prices(commodity: str = "Wheat", periods: int = 48) -> pd.DataFrame:
    dates = pd.date_range("2021-01-01", periods=periods, freq="MS")
    rng = np.random.default_rng(7)
    close = 100 + np.cumsum(rng.normal(0.5, 2.0, size=periods))
    return pd.DataFrame(
        {
            "date": dates,
            "commodity": commodity,
            "open": close,
            "high": close + 1.5,
            "low": close - 1.5,
            "close": close,
            "volume": rng.integers(1000, 5000, size=periods),
        }
    )


def test_build_chat_markdown_includes_roles_and_content():
    messages = [
        {"role": "user", "content": "What is the wheat outlook?"},
        {"role": "assistant", "content": "**Wheat Briefing**\nStable."},
    ]
    markdown = build_chat_markdown(messages)
    assert "## User" in markdown
    assert "## Ask AgPulse" in markdown
    assert "What is the wheat outlook?" in markdown
    assert "Wheat Briefing" in markdown


def test_build_chat_markdown_handles_empty():
    assert "No conversation yet" in build_chat_markdown([])


def test_markdown_subset_is_rendered():
    html = build_report_html(
        title="T",
        question="q",
        answer_markdown="**Header**\n- one\n- two\n\nPlain text.",
        figures=[],
        tables=[],
    )
    assert "<h3>Header</h3>" in html
    assert "<li>one</li>" in html
    assert "<li>two</li>" in html
    assert "<p>Plain text.</p>" in html


def _sample_forecast(periods: int = 12) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=periods, freq="MS")
    base = np.linspace(150, 165, periods)
    return pd.DataFrame(
        {
            "date": dates,
            "bear": base * 0.9,
            "base": base,
            "bull": base * 1.1,
            "model": "trend_momentum_mean_reversion",
        }
    )


def test_collect_market_tables_includes_forecast():
    prices = _sample_prices()
    forecast = _sample_forecast()
    tables = collect_market_tables(prices, "Wheat", forecast)
    labels = [label for label, _ in tables]
    assert "Summary Statistics" in labels
    assert "Latest Market Snapshot" in labels
    assert "12-Month Forecast Cone" in labels


def test_full_report_contains_graphs_market_data_and_forecast():
    prices = _sample_prices()
    forecast = _sample_forecast()
    html = build_full_report_html(
        question="Generate a report for wheat",
        answer_markdown="**Wheat Briefing**\nStable conditions.",
        prices=prices,
        commodity="Wheat",
        forecast=forecast,
    )
    assert "<!DOCTYPE html>" in html
    assert "Market Data" in html
    assert "Graphs &amp; Forecast" in html
    assert "Forecast Cone" in html
    assert "plotly" in html.lower()


def test_full_report_notes_when_no_price_evidence():
    html = build_full_report_html(
        question="Generate a report",
        answer_markdown="No data.",
        prices=pd.DataFrame(),
        commodity=None,
        forecast=None,
    )
    assert "Report Data Notice" in html
