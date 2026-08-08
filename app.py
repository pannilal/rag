"""Streamlit application for Commodity RAG."""

from __future__ import annotations

import sys
from pathlib import Path
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from commodity_rag.analytics.indicators import add_indicators
from commodity_rag.analytics.formatting import format_forecast_table
from commodity_rag.analytics.report import build_chat_markdown, build_full_report_html
from commodity_rag.analytics.statistics import correlation, latest_snapshot, seasonality, summary_statistics
from commodity_rag.analytics.visualization import commodity_dashboard_figure
from commodity_rag.config import settings
from commodity_rag.ingestion.excel_loader import PriceDataLoader
from commodity_rag.rag.commodity import resolve_commodity
from commodity_rag.rag.pipeline import CommodityRAGPipeline
from commodity_rag.utils.logger import logger


@st.cache_data(show_spinner=False)
def load_prices() -> pd.DataFrame:
    loader = PriceDataLoader(settings)
    frames = loader.load_directory(settings.paths.resolved_data_dir)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames.values(), ignore_index=True)


def source_link(path_value: object) -> str | None:
    if not path_value:
        return None
    try:
        return Path(str(path_value)).resolve().as_uri()
    except ValueError:
        return None


def query_requests_sentiment(question: str) -> bool:
    text = question.lower()
    return any(
        term in text
        for term in (
            "sentiment",
            "bullish",
            "bearish",
            "market mood",
            "tone",
            "positive",
            "negative",
            "risk appetite",
        )
    )


def query_requests_forecast(question: str) -> bool:
    text = question.lower()
    return any(
        term in text
        for term in (
            "forecast",
            "predict",
            "projection",
            "project",
            "next month",
            "next quarter",
            "next year",
            "coming month",
            "coming quarter",
            "coming year",
            "12 month",
            "scenario",
            "what if",
        )
    )


def price_window_for_query(question: str, prices: pd.DataFrame) -> pd.DataFrame:
    if prices.empty or "date" not in prices.columns:
        return prices

    frame = prices.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    text = question.lower()
    max_date = frame["date"].max()
    if pd.isna(max_date):
        return frame

    if "5 year" in text or "five year" in text:
        return frame[frame["date"] >= max_date - pd.DateOffset(years=5)]
    if "3 year" in text or "three year" in text:
        return frame[frame["date"] >= max_date - pd.DateOffset(years=3)]
    if "last year" in text:
        year = int(max_date.year) - 1
        return frame[frame["date"].dt.year == year]

    years = [int(value) for value in re.findall(r"\b(19\d{2}|20\d{2})\b", text)]
    if years:
        return frame[frame["date"].dt.year.isin(years)]
    return frame


def apply_theme(theme_mode: str) -> None:
    palette = {
        "Dark": {
            "bg": "#0b0f14",
            "text": "#e8eef5",
            "panel": "#121821",
            "border": "#263241",
        },
        "Light": {
            "bg": "#f7f9fc",
            "text": "#101828",
            "panel": "#ffffff",
            "border": "#d7dee8",
        },
    }[theme_mode]
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: {palette["bg"]};
            color: {palette["text"]};
        }}
        [data-testid="stSidebar"] {{
            background: {palette["panel"]};
            border-right: 1px solid {palette["border"]};
        }}
        [data-testid="stMetric"] {{
            background: {palette["panel"]};
            border: 1px solid {palette["border"]};
            padding: 0.75rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def chart_template(theme_mode: str) -> str:
    return "plotly_dark" if theme_mode == "Dark" else "plotly_white"


def apply_plot_theme(fig: go.Figure, theme_mode: str) -> go.Figure:
    if theme_mode == "Light":
        fig.update_layout(
            template="plotly_white",
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            font=dict(color="#101828"),
        )
        fig.update_xaxes(gridcolor="#e5e7eb")
        fig.update_yaxes(gridcolor="#e5e7eb")
    return fig


def confidence_gauge(score: int, theme_mode: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "%"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#36c98e" if score >= 80 else "#f5b342" if score >= 60 else "#f95738"},
                "steps": [
                    {"range": [0, 40], "color": "#4f1f27"},
                    {"range": [40, 60], "color": "#5a4524"},
                    {"range": [60, 80], "color": "#334b35"},
                    {"range": [80, 100], "color": "#164332"},
                ],
            },
            title={"text": "Evidence Confidence"},
        )
    )
    fig.update_layout(template=chart_template(theme_mode), height=210, margin=dict(l=20, r=20, t=35, b=10))
    return apply_plot_theme(fig, theme_mode)


def evidence_hierarchy_figure(active_label: str | None, theme_mode: str) -> go.Figure:
    labels = ["Database", "Reports", "Equations", "Reasoning", "Inference"]
    bands = ["95-100", "80-95", "60-80", "40-60", "<40"]
    scores = [98, 88, 70, 50, 30]
    active_level = None
    if active_label and active_label.startswith("Level "):
        active_level = active_label.split(" ", 2)[1]
    colors = [
        "#36c98e" if active_level == str(index) else "#3b4654"
        for index in range(1, 6)
    ]
    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"Level {idx}: {band}%" for idx, band in enumerate(bands, start=1)],
            textposition="inside",
            hovertemplate="%{y}<br>%{text}<extra></extra>",
        )
    )
    fig.update_layout(
        template=chart_template(theme_mode),
        height=250,
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis=dict(range=[0, 100], title="Confidence band"),
        yaxis=dict(autorange="reversed", title=""),
        showlegend=False,
    )
    return apply_plot_theme(fig, theme_mode)


def export_filename(question: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", question.lower()).strip("_")
    return f"{slug[:64] or 'ask_agpulse_report'}.txt"


def query_requests_report(question: str) -> bool:
    text = question.lower()
    return any(
        term in text
        for term in (
            "generate a report",
            "generate report",
            "create a report",
            "create report",
            "make a report",
            "build a report",
            "full report",
            "download a report",
            "download report",
            "produce a report",
        )
    )


def report_filename(question: str, commodity: str | None) -> str:
    base = commodity or question or "ask_agpulse"
    slug = re.sub(r"[^a-z0-9]+", "_", base.lower()).strip("_")
    return f"{slug[:48] or 'ask_agpulse'}_report.html"


def build_report_bytes(
    question: str,
    result,
    prices: pd.DataFrame,
    commodity: str | None,
    theme_mode: str,
) -> bytes:
    """Build a standalone HTML report with compulsory graphs, forecast, and market data."""
    report_commodity = commodity
    commodity_prices = None
    if prices is not None and not prices.empty and "commodity" in prices.columns:
        if not report_commodity:
            available = prices["commodity"].dropna().astype(str)
            report_commodity = available.iloc[0] if not available.empty else None
        if report_commodity:
            commodity_prices = prices[prices["commodity"].astype(str).str.lower() == report_commodity.lower()]

    forecast = result.forecast
    if (forecast is None or forecast.empty) and commodity_prices is not None and not commodity_prices.empty:
        forecast = CommodityRAGPipeline._forecast_cone(commodity_prices)

    extra_figures = []
    metadata: dict[str, str] = {}
    if result.confidence is not None:
        extra_figures.append(("Evidence Confidence", confidence_gauge(result.confidence.score, theme_mode)))
        metadata["Confidence"] = f"{result.confidence.score}%"
    if result.evidence_decision is not None:
        extra_figures.append(
            ("Evidence Hierarchy", evidence_hierarchy_figure(result.evidence_decision.label, theme_mode))
        )
        metadata["Evidence Level"] = result.evidence_decision.label.split(" - ", 1)[0]

    html_report = build_full_report_html(
        question=question,
        answer_markdown=result.answer,
        prices=prices,
        commodity=report_commodity,
        forecast=forecast,
        extra_figures=extra_figures,
        metadata=metadata,
    )
    return html_report.encode("utf-8")


def main() -> None:
    settings.initialize_runtime()
    st.set_page_config(page_title=settings.ui.page_title, page_icon=settings.ui.page_icon, layout="wide")

    prices = load_prices()
    commodities = ["All"]
    if not prices.empty and "commodity" in prices.columns:
        commodities.extend(sorted(prices["commodity"].dropna().astype(str).unique().tolist()))
    with st.sidebar:
        st.header("Ask AgPulse")
        theme_mode = st.radio("Theme", ("Dark", "Light"), horizontal=True)
        st.header("Analysis")
        selected_commodity = st.selectbox("Commodity", commodities)
        top_k = 5
        st.caption(
            f"Local Ollama: {'enabled' if settings.llm.enabled else 'disabled'} "
            f"({settings.llm.model_name})"
        )
        st.caption("Forecasting, sentiment, and date windows are selected from the question.")
        demo_mode = True
    apply_theme(theme_mode)
    st.title("Ask AgPulse")
    st.caption("Offline Evidence-Based Commodity Analyst | Local OCR + Local Ollama")

    analysis_prices = prices.copy()
    if not analysis_prices.empty:
        analysis_prices["date"] = pd.to_datetime(analysis_prices["date"], errors="coerce")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "active_commodity" not in st.session_state:
        st.session_state.active_commodity = None
    if "last_enable_forecasting" not in st.session_state:
        st.session_state.last_enable_forecasting = False
    if "pending_followup" not in st.session_state:
        st.session_state.pending_followup = None

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask about commodity prices, trends, reports, risks, or outlook")
    if not question and st.session_state.pending_followup:
        question = st.session_state.pending_followup
        st.session_state.pending_followup = None
    if question:
        active_commodity = resolve_commodity(
            selected_commodity,
            question,
            commodities,
            previous_commodity=st.session_state.active_commodity,
        )
        st.session_state.active_commodity = active_commodity
        st.session_state.messages.append({"role": "user", "content": question})
        report_requested = query_requests_report(question)
        enable_forecasting = query_requests_forecast(question) or report_requested
        enable_sentiment = query_requests_sentiment(question)
        routed_prices = price_window_for_query(question, analysis_prices)
        st.session_state.last_enable_forecasting = enable_forecasting
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Building analyst response..."):
                    sentiment_analyzer = None
                    if enable_sentiment:
                        try:
                            from commodity_rag.sentiment.finbert_sentiment import FinBERTSentimentAnalyzer

                            sentiment_analyzer = FinBERTSentimentAnalyzer(settings)
                        except Exception:
                            logger.exception("Local sentiment model could not be loaded.")
                            st.warning("Sentiment was requested, but the local sentiment model is unavailable.")
                    pipeline = CommodityRAGPipeline(settings, sentiment=sentiment_analyzer)
                    result = pipeline.answer(
                        question,
                        commodity=active_commodity,
                        prices=routed_prices,
                        top_k=top_k,
                        enable_forecasting=enable_forecasting,
                    )
                badge_cols = st.columns(2)
                if result.confidence:
                    badge_cols[0].metric("Confidence", f"{result.confidence.score}%")
                if result.evidence_decision:
                    badge_cols[1].metric(
                        "Evidence Level",
                        result.evidence_decision.label.split(" - ", 1)[0],
                        result.response_mode.replace("_", " ").title(),
                    )
                else:
                    badge_cols[1].caption("Local Ollama evidence synthesis")
                if result.confidence:
                    st.plotly_chart(confidence_gauge(result.confidence.score, theme_mode), use_container_width=True)
                st.markdown(result.answer)
                st.session_state.messages.append({"role": "assistant", "content": result.answer})

                if result.follow_ups:
                    st.caption("Suggested next analyses")
                    suggestion_cols = st.columns(len(result.follow_ups))
                    for index, suggestion in enumerate(result.follow_ups):
                        if suggestion_cols[index].button(
                            suggestion,
                            key=f"followup_{len(st.session_state.messages)}_{index}",
                            use_container_width=True,
                        ):
                            st.session_state.pending_followup = suggestion
                            st.rerun()

                st.download_button(
                    "Export Analyst Report",
                    data=result.answer.encode("utf-8"),
                    file_name=export_filename(question),
                    mime="text/plain",
                    use_container_width=True,
                )
                report_bytes = build_report_bytes(
                    question, result, analysis_prices, active_commodity, theme_mode
                )
                st.download_button(
                    "Generate Full Report (HTML)",
                    data=report_bytes,
                    file_name=report_filename(question, active_commodity),
                    mime="text/html",
                    use_container_width=True,
                    key=f"report_{len(st.session_state.messages)}",
                )
                if report_requested:
                    st.success(
                        "Full report generated with market data, graphs, and forecast. "
                        "Use the 'Generate Full Report (HTML)' button above to download it."
                    )

                if result.forecast is not None and not result.forecast.empty:
                    st.subheader("Month-wise Forecast")
                    st.dataframe(format_forecast_table(result.forecast), use_container_width=True, hide_index=True)

                if result.sources:
                    with st.expander("Sources", expanded=True):
                        for source in result.sources:
                            meta = source["metadata"]
                            file_name = meta.get("document_name") or meta.get("file_name")
                            page_number = meta.get("page") or meta.get("page_number")
                            source_file = meta.get("source") or meta.get("source_file")
                            score = float(source.get("score", 0.0) or 0.0)
                            if file_name and page_number:
                                link = source_link(source_file)
                                if link:
                                    st.markdown(f"- [{file_name}]({link}) (Page {page_number}) - Score {score:.2f}")
                                else:
                                    st.markdown(f"- `{file_name}` (Page {page_number}) - Score {score:.2f}")

                if result.analytics is not None or result.confidence is not None:
                    with st.expander("Analytics", expanded=False):
                        if result.analytics is not None:
                            st.dataframe(result.analytics, use_container_width=True)
                        if result.confidence is not None:
                            st.markdown("**Confidence Derived From**")
                            for reason in result.confidence.reasons:
                                st.markdown(f"- {reason}")
                if result.evidence_decision is not None:
                    with st.expander("Evidence Hierarchy", expanded=False):
                        st.plotly_chart(
                            evidence_hierarchy_figure(result.evidence_decision.label, theme_mode),
                            use_container_width=True,
                        )
                        st.markdown(
                            f"**Decision:** {result.evidence_decision.label}. "
                            f"{result.evidence_decision.rationale}"
                        )
            except Exception as exc:
                logger.exception("Analysis failed.")
                if demo_mode:
                    message = "The analysis could not be completed. Please verify data availability and try again."
                    st.error(message)
                    st.session_state.messages.append({"role": "assistant", "content": message})
                else:
                    raise exc

    if not prices.empty:
        display_commodity = selected_commodity if selected_commodity != "All" else st.session_state.active_commodity
        st.subheader(f"Market Data{f' - {display_commodity}' if display_commodity else ''}")
        filtered = analysis_prices.copy()
        filtered = filtered if not display_commodity else filtered[filtered["commodity"].astype(str) == display_commodity]
        if not filtered.empty:
            enriched = add_indicators(filtered)
            col1, col2 = st.columns(2)
            with col1:
                st.dataframe(summary_statistics(enriched), use_container_width=True)
                st.dataframe(latest_snapshot(enriched, rows=10), use_container_width=True)
            with col2:
                st.dataframe(seasonality(enriched), use_container_width=True)
                if selected_commodity == "All":
                    st.dataframe(correlation(enriched), use_container_width=True)
            if settings.ui.enable_plots:
                if display_commodity:
                    forecast_frame = (
                        CommodityRAGPipeline._forecast_cone(filtered)
                        if st.session_state.last_enable_forecasting
                        else None
                    )
                    if forecast_frame is not None and not forecast_frame.empty:
                        st.subheader("Forecast")
                        st.dataframe(format_forecast_table(forecast_frame), use_container_width=True, hide_index=True)
                    st.plotly_chart(
                        apply_plot_theme(
                            commodity_dashboard_figure(filtered, display_commodity, forecast=forecast_frame),
                            theme_mode,
                        ),
                        use_container_width=True,
                    )
                else:
                    st.info("Ask about a commodity or select one to view the institutional analytics dashboard.")
    if st.session_state.messages:
        st.divider()
        st.download_button(
            "Download Chat",
            data=build_chat_markdown(st.session_state.messages).encode("utf-8"),
            file_name="ask_agpulse_chat.md",
            mime="text/markdown",
            use_container_width=True,
        )

    if "demo_mode" in locals() and demo_mode:
        st.caption("Generated by Commodity Intelligence Platform")


if __name__ == "__main__":
    main()
