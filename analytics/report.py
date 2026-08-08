"""Offline report and chat export builders for Ask AgPulse.

These helpers produce fully self-contained, offline artifacts:

- ``build_chat_markdown`` serializes the whole conversation for download.
- ``build_full_report_html`` assembles a standalone HTML institutional report
  in which market-data tables, the price/indicator graphs, and the forecast
  cone are always included.

No internet access is required: Plotly is embedded inline once per document.
"""

from __future__ import annotations

import html
import re
from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from commodity_rag.analytics.formatting import format_forecast_table
from commodity_rag.analytics.indicators import add_indicators
from commodity_rag.analytics.statistics import (
    latest_snapshot,
    seasonality,
    summary_statistics,
)
from commodity_rag.analytics.visualization import commodity_dashboard_figure


def _markdown_to_html(text: str) -> str:
    """Render the limited markdown subset used by analyst answers."""
    if not text:
        return "<p>No analyst narrative is available.</p>"

    def inline(value: str) -> str:
        escaped = html.escape(value)
        return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)

    html_blocks: list[str] = []
    list_items: list[str] = []
    paragraph: list[str] = []

    def flush_list() -> None:
        if list_items:
            html_blocks.append("<ul>" + "".join(f"<li>{item}</li>" for item in list_items) + "</ul>")
            list_items.clear()

    def flush_paragraph() -> None:
        if paragraph:
            html_blocks.append("<p>" + "<br>".join(paragraph) + "</p>")
            paragraph.clear()

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            flush_list()
            flush_paragraph()
            continue
        if stripped.startswith("- "):
            flush_paragraph()
            list_items.append(inline(stripped[2:]))
            continue
        if stripped.startswith("**") and stripped.endswith("**") and stripped.count("**") == 2:
            flush_list()
            flush_paragraph()
            html_blocks.append(f"<h3>{inline(stripped[2:-2])}</h3>")
            continue
        flush_list()
        paragraph.append(inline(stripped))

    flush_list()
    flush_paragraph()
    return "\n".join(html_blocks) or "<p>No analyst narrative is available.</p>"


def _figure_html(fig: go.Figure, include_js: bool) -> str:
    return pio.to_html(
        fig,
        include_plotlyjs="inline" if include_js else False,
        full_html=False,
        default_width="100%",
        config={"displaylogo": False, "responsive": True},
    )


def _table_html(frame: pd.DataFrame) -> str:
    if frame is None or frame.empty:
        return "<p class='muted'>No data available.</p>"
    return frame.to_html(index=False, border=0, classes="report-table", na_rep="-")


def build_chat_markdown(messages: list[dict], title: str = "Ask AgPulse Conversation") -> str:
    """Serialize the conversation to markdown for download."""
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [f"# {title}", "", f"_Exported {generated_at}_", ""]
    if not messages:
        lines.append("_No conversation yet._")
        return "\n".join(lines)
    for message in messages:
        role = str(message.get("role", "")).strip().lower()
        speaker = "User" if role == "user" else "Ask AgPulse"
        lines.append(f"## {speaker}")
        lines.append("")
        lines.append(str(message.get("content", "")).strip())
        lines.append("")
    return "\n".join(lines).strip() + "\n"


_REPORT_STYLE = """
:root { color-scheme: light dark; }
body { font-family: 'Segoe UI', Arial, sans-serif; margin: 0; padding: 2rem 2.5rem;
       background: #0b0f14; color: #e8eef5; }
h1 { font-size: 1.8rem; margin: 0 0 0.25rem; }
h2 { font-size: 1.25rem; margin: 2rem 0 0.75rem; border-bottom: 1px solid #263241; padding-bottom: 0.3rem; }
h3 { font-size: 1.05rem; margin: 1.2rem 0 0.4rem; color: #f5b342; }
p, li { line-height: 1.55; }
.meta { color: #9fb0c3; font-size: 0.9rem; margin-bottom: 1.5rem; }
.meta span { margin-right: 1.25rem; }
.muted { color: #9fb0c3; font-style: italic; }
.report-table { border-collapse: collapse; width: 100%; margin: 0.5rem 0 1rem; font-size: 0.85rem; }
.report-table th, .report-table td { border: 1px solid #263241; padding: 0.4rem 0.6rem; text-align: right; }
.report-table th { background: #121821; color: #e8eef5; text-align: left; }
.report-table td:first-child, .report-table th:first-child { text-align: left; }
.figure { margin: 0.75rem 0 1.75rem; }
.footer { margin-top: 2.5rem; color: #6f8197; font-size: 0.8rem; border-top: 1px solid #263241; padding-top: 0.75rem; }
"""


def build_report_html(
    *,
    title: str,
    question: str,
    answer_markdown: str,
    figures: list[tuple[str, go.Figure]],
    tables: list[tuple[str, pd.DataFrame]],
    metadata: dict[str, str] | None = None,
    generated_at: str | None = None,
) -> str:
    """Assemble a standalone HTML report from narrative, figures, and tables."""
    generated_at = generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    meta_items = {"Generated": generated_at, **(metadata or {})}
    meta_html = "".join(
        f"<span><strong>{html.escape(str(key))}:</strong> {html.escape(str(value))}</span>"
        for key, value in meta_items.items()
    )

    sections: list[str] = [
        f"<h1>{html.escape(title)}</h1>",
        f"<div class='meta'>{meta_html}</div>",
    ]
    if question:
        sections.append("<h2>Question</h2>")
        sections.append(f"<p>{html.escape(question)}</p>")

    sections.append("<h2>Analyst Briefing</h2>")
    sections.append(_markdown_to_html(answer_markdown))

    if tables:
        sections.append("<h2>Market Data</h2>")
        for label, frame in tables:
            sections.append(f"<h3>{html.escape(label)}</h3>")
            sections.append(_table_html(frame))

    if figures:
        sections.append("<h2>Graphs &amp; Forecast</h2>")
        include_js = True
        for label, fig in figures:
            sections.append(f"<h3>{html.escape(label)}</h3>")
            sections.append(f"<div class='figure'>{_figure_html(fig, include_js)}</div>")
            include_js = False

    sections.append(
        "<div class='footer'>Generated offline by Ask AgPulse. Figures and tables are derived "
        "from local evidence only. Forecast cones are bounded statistical estimates, not research-report forecasts.</div>"
    )

    body = "\n".join(sections)
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{html.escape(title)}</title><style>{_REPORT_STYLE}</style></head>"
        f"<body>{body}</body></html>"
    )


def collect_market_tables(
    prices: pd.DataFrame | None,
    commodity: str | None,
    forecast: pd.DataFrame | None = None,
) -> list[tuple[str, pd.DataFrame]]:
    """Build the compulsory market-data and forecast tables for a report."""
    tables: list[tuple[str, pd.DataFrame]] = []
    if prices is not None and not prices.empty:
        frame = prices.copy()
        if commodity:
            frame = frame[frame["commodity"].astype(str).str.lower() == commodity.lower()]
        if not frame.empty:
            enriched = add_indicators(frame)
            tables.append(("Summary Statistics", summary_statistics(enriched)))
            tables.append(("Latest Market Snapshot", latest_snapshot(enriched, rows=10)))
            tables.append(("Seasonality (avg monthly return)", seasonality(enriched)))
    if forecast is not None and not forecast.empty:
        tables.append(("12-Month Forecast Cone", format_forecast_table(forecast)))
    return tables


def build_full_report_html(
    *,
    question: str,
    answer_markdown: str,
    prices: pd.DataFrame | None,
    commodity: str | None,
    forecast: pd.DataFrame | None,
    extra_figures: list[tuple[str, go.Figure]] | None = None,
    metadata: dict[str, str] | None = None,
    title: str | None = None,
    generated_at: str | None = None,
) -> str:
    """Assemble the institutional report with compulsory graphs, forecast, and market data.

    Market-data tables, the price/indicator dashboard graph, and the forecast
    cone are always included whenever local price evidence exists for the
    commodity. Callers should compute ``forecast`` even when the original
    question did not request it so the report always carries forward-looking
    bounds.
    """
    report_title = title or (f"{commodity} Intelligence Report" if commodity else "Ask AgPulse Intelligence Report")
    figures: list[tuple[str, go.Figure]] = []

    has_prices = prices is not None and not prices.empty and bool(commodity)
    if has_prices:
        commodity_frame = prices[prices["commodity"].astype(str).str.lower() == str(commodity).lower()]
        if not commodity_frame.empty:
            figures.append(
                (
                    "Price, Moving Averages, Forecast Cone, RSI & Volatility",
                    commodity_dashboard_figure(prices, str(commodity), forecast=forecast),
                )
            )

    figures.extend(extra_figures or [])
    tables = collect_market_tables(prices, commodity, forecast)

    report_metadata = dict(metadata or {})
    if commodity:
        report_metadata.setdefault("Commodity", commodity)

    if not tables:
        answer_markdown = (
            f"{answer_markdown}\n\n"
            "**Report Data Notice**\nNo local price evidence was available, so market-data "
            "tables, graphs, and the forecast cone could not be generated for this report."
        )

    return build_report_html(
        title=report_title,
        question=question,
        answer_markdown=answer_markdown,
        figures=figures,
        tables=tables,
        metadata=report_metadata,
        generated_at=generated_at,
    )
