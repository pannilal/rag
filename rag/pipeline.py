"""Offline evidence-based commodity analyst pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from commodity_rag.analyst.evidence import EvidenceDecision, EvidenceHierarchyEngine, EvidencePackage
from commodity_rag.analyst.query import QueryUnderstandingEngine
from commodity_rag.analyst.response import ResponsePlanner
from commodity_rag.analyst.structured_store import StructuredDataStore, StructuredEvidence
from commodity_rag.analytics.confidence import ConfidenceBreakdown, calculate_confidence
from commodity_rag.analytics.indicators import add_indicators
from commodity_rag.analytics.statistics import latest_snapshot, summary_statistics
from commodity_rag.config import AppSettings, settings
from commodity_rag.llm.ollama_client import OllamaClient
from commodity_rag.rag.retriever import CommodityRetriever
from commodity_rag.sentiment.finbert_sentiment import FinBERTSentimentAnalyzer, SentimentSummary



@dataclass(frozen=True)
class RAGAnswer:
    answer: str
    sources: list[dict]
    analytics: pd.DataFrame | None
    sentiment: SentimentSummary | None
    confidence: ConfidenceBreakdown | None = None
    forecast: pd.DataFrame | None = None
    evidence_decision: EvidenceDecision | None = None
    response_mode: str = "analyst_briefing"
    follow_ups: list[str] = field(default_factory=list)


class CommodityRAGPipeline:
    """Question -> evidence hierarchy -> local analyst synthesis."""

    max_source_chars = 1200

    def __init__(
        self,
        config: AppSettings = settings,
        retriever: CommodityRetriever | None = None,
        sentiment: FinBERTSentimentAnalyzer | None = None,
    ) -> None:
        self.config = config
        self.retriever = retriever or CommodityRetriever(config)
        self.sentiment = sentiment
        self.query_engine = QueryUnderstandingEngine()
        self.evidence_engine = EvidenceHierarchyEngine()
        self.response_planner = ResponsePlanner()
        self.llm_client = OllamaClient(config)

    def answer(
        self,
        question: str,
        commodity: str | None = None,
        prices: pd.DataFrame | None = None,
        top_k: int | None = None,
        enable_forecasting: bool = False,
    ) -> RAGAnswer:
        selected_commodity = None if commodity in {None, "All"} else commodity
        available_commodities = []
        if prices is not None and not prices.empty and "commodity" in prices.columns:
            available_commodities = sorted(prices["commodity"].dropna().astype(str).unique().tolist())
        understanding = self.query_engine.understand(question, available_commodities=available_commodities)
        selected_commodity = understanding.commodity or selected_commodity

        analytics = self._analytics_for(prices, selected_commodity)
        commodity_prices = self._prices_for(prices, selected_commodity)
        structured = StructuredDataStore(self.config, prices=prices).find(
            selected_commodity,
            understanding.attribute,
            country=understanding.country,
            marketing_year=understanding.marketing_year,
        )
        sources = []
        if structured is None or not structured.has_data:
            sources = self.retriever.retrieve(question, commodity=selected_commodity, top_k=top_k or 5)
        forecast = self._forecast_cone(commodity_prices) if enable_forecasting else None
        sentiment_summary = self._sentiment_for(sources)
        confidence = calculate_confidence(commodity_prices, sources, sentiment_summary, forecast)
        decision = self.evidence_engine.decide(
            understanding,
            structured,
            sources,
            forecast,
            allow_reasoning=self.config.llm.enabled,
        )
        if decision.level.value >= 5:
            confidence = self._cap_low_confidence(confidence)
        package = EvidencePackage(
            understanding=understanding,
            decision=decision,
            structured=structured,
            reports=sources,
            forecast=forecast,
            analytics=analytics,
            limitations=[] if structured or sources or (forecast is not None and not forecast.empty) else [
                "No matching local AgPulse structured data, indexed reports, or forecast equation output was found."
            ],
        )
        plan = self.response_planner.plan(package)

        deterministic_response = (
            self._insufficient_evidence_answer(
                selected_commodity,
                sentiment_summary,
                confidence,
                analytics=analytics,
                prices=commodity_prices,
                forecast=forecast,
            )
            if decision.level.value >= 5
            else self._synthesize_answer(
                package,
                prices=commodity_prices,
                sentiment=sentiment_summary,
                confidence=confidence,
            )
        )
        llm_answer = None
        if self.config.llm.enabled and self._has_llm_evidence(package, commodity_prices):
            llm_answer = self.llm_client.query(
                self._build_evidence_prompt(
                    package,
                    question=question,
                    prices=commodity_prices,
                    confidence=confidence,
                    deterministic_answer=deterministic_response,
                ),
                system_prompt=self._ollama_system_prompt(),
            )

        response = llm_answer or deterministic_response
        return RAGAnswer(
            answer=response,
            sources=sources,
            analytics=analytics,
            sentiment=sentiment_summary,
            confidence=confidence,
            forecast=forecast,
            evidence_decision=decision,
            response_mode=plan.mode,
            follow_ups=plan.follow_ups,
        )

    @staticmethod
    def _ollama_system_prompt() -> str:
        return (
            "You are Ask AgPulse, a senior agricultural commodity analyst. "
            "This system is used in a financial institution, so unsupported claims are prohibited. "
            "Use only the evidence packet provided by the application. "
            "Do not use general model knowledge, internet knowledge, or unstated assumptions. "
            "If the evidence is limited, provide a cautious low-confidence assessment rather than a hard refusal. "
            "Never estimate, extrapolate, or infer beyond the supplied structured data, reports, equations, "
            "price history, and confidence evidence. "
            "Do not provide precise production, demand, trade, price-target, or forecast values unless they appear in the evidence packet. "
            "Keep citations exactly as provided."
        )

    @staticmethod
    def _has_llm_evidence(package: EvidencePackage, prices: pd.DataFrame | None) -> bool:
        return bool(
            (package.structured is not None and package.structured.has_data)
            or package.reports
            or (package.forecast is not None and not package.forecast.empty)
            or (prices is not None and not prices.empty and package.understanding.attribute == "prices")
        )

    def _build_evidence_prompt(
        self,
        package: EvidencePackage,
        question: str,
        prices: pd.DataFrame | None,
        confidence: ConfidenceBreakdown | None,
        deterministic_answer: str,
    ) -> str:
        lines = [
            f"User question: {question}",
            f"Commodity: {package.understanding.commodity or 'not specified'}",
            f"Country: {package.understanding.country or 'not specified'}",
            f"Marketing year: {package.understanding.marketing_year or 'not specified'}",
            f"Attribute: {package.understanding.attribute or 'not specified'}",
            "",
            "Evidence hierarchy decision:",
            f"{package.decision.label}; confidence {package.decision.confidence}%; {package.decision.rationale}",
            "",
            "Structured evidence:",
        ]

        if package.structured is not None and package.structured.has_data:
            lines.append(f"Source: {package.structured.source}")
            lines.append(package.structured.frame.head(12).to_string(index=False))
        else:
            lines.append("None.")

        lines.extend(["", "Report evidence:"])
        if package.reports:
            for index, source in enumerate(package.reports[:5], start=1):
                meta = source.get("metadata", {})
                file_name = meta.get("file_name") or meta.get("document_name") or "report"
                page = meta.get("page_number") or meta.get("page") or "unknown"
                text = self._trim_source_text(source.get("text", ""), 900)
                lines.append(f"[Source {index}: {file_name} page {page}] {text}")
        else:
            lines.append("None.")

        lines.extend(["", "Forecast evidence:"])
        if package.forecast is not None and not package.forecast.empty:
            lines.append(package.forecast.head(12).to_string(index=False))
        else:
            lines.append("None.")

        lines.extend(["", "Price history evidence:"])
        if prices is not None and not prices.empty:
            lines.append(self._format_price_analysis(prices, package.analytics))
        else:
            lines.append("None.")

        lines.extend(["", "Confidence evidence:", self._format_confidence(confidence)])
        lines.extend(["", "Deterministic baseline answer:", deterministic_answer])
        lines.extend(
            [
                "",
                "Task:",
                "Write a concise evidence-based conversational analyst answer.",
                "Preserve the evidence hierarchy and source citations.",
                "Do not add claims that are absent from the evidence packet.",
                "If the evidence packet does not prove the answer, label the answer low confidence and explain what evidence is missing.",
            ]
        )
        return "\n".join(lines)

    @staticmethod
    def _build_prompt(
        question: str,
        commodity: str | None,
        sources: list[dict],
        analytics: pd.DataFrame | None = None,
        sentiment: SentimentSummary | None = None,
    ) -> str:
        """Backward-compatible evidence prompt for tests and legacy callers."""

        lines = [
            f"User question: {question}",
            f"Commodity: {commodity or 'not specified'}",
            "",
            "Sources / Report evidence:",
        ]
        if sources:
            for index, source in enumerate(sources[:5], start=1):
                meta = source.get("metadata", {})
                file_name = meta.get("file_name") or meta.get("document_name") or "report"
                page = meta.get("page_number") or meta.get("page") or "unknown"
                text = CommodityRAGPipeline._trim_source_text(source.get("text", ""), 900)
                lines.append(f"[Source {index}: {file_name} page {page}] {text}")
        else:
            lines.append("No indexed sources retrieved.")
        if analytics is not None and not analytics.empty:
            lines.extend(["", "Analytics evidence:", analytics.to_string(index=False)])
        if sentiment is not None:
            lines.extend(["", "Sentiment evidence:", f"{sentiment.label}; {sentiment.consistency_display}"])
        lines.extend(
            [
                "",
                "Rules:",
                "Use only the evidence above.",
                "Do not use internet knowledge or unstated model knowledge.",
                "Cite claims with the listed source file and page number.",
                "Do not make up citations.",
                "If evidence is limited, label the answer low confidence and state limitations.",
            ]
        )
        return "\n".join(lines)


    def _analytics_for(self, prices: pd.DataFrame | None, commodity: str | None) -> pd.DataFrame | None:
        if prices is None or prices.empty:
            return None
        frame = prices.copy()
        if commodity and commodity != "All":
            frame = frame[frame["commodity"].astype(str).str.lower() == commodity.lower()]
        if frame.empty:
            return None
        enriched = add_indicators(frame)
        return summary_statistics(enriched).merge(
            latest_snapshot(enriched, rows=1)[["commodity", "close", "return", "drawdown"]],
            on="commodity",
            how="left",
            suffixes=("", "_latest"),
        )

    def _prices_for(self, prices: pd.DataFrame | None, commodity: str | None) -> pd.DataFrame | None:
        if prices is None or prices.empty:
            return None
        frame = prices.copy()
        if commodity:
            frame = frame[frame["commodity"].astype(str).str.lower() == commodity.lower()]
        return frame if not frame.empty else None

    def _sentiment_for(self, sources: list[dict]) -> SentimentSummary | None:
        if not self.sentiment:
            return None
        return self.sentiment.analyze_sources(sources)

    def _synthesize_answer(
        self,
        package: EvidencePackage,
        prices: pd.DataFrame | None,
        sentiment: SentimentSummary | None,
        confidence: ConfidenceBreakdown | None,
    ) -> str:
        plan = self.response_planner.plan(package)
        title = package.understanding.commodity or "Commodity"
        sections = [
            f"**{title} Intelligence Briefing**",
            "",
            "**Executive Summary**",
            self._executive_summary(package, prices),
            "",
            "**Evidence Level**",
            f"{package.decision.label}. Confidence: {package.decision.confidence}%. {package.decision.rationale}",
            "",
            "**Price Analysis**",
            self._format_price_analysis(prices, package.analytics),
            "",
            "**Historical Analogues**",
            self._format_historical_analogues(prices),
            "",
            "**Sentiment**",
            self._format_sentiment(sentiment),
            "",
            "**Drivers**",
            self._format_drivers(package),
            "",
            "**Risks**",
            self._format_risks(package, prices),
            "",
            "**Forecast**",
            self._format_forecast(package.forecast),
            "",
            "**Confidence**",
            self._format_confidence(confidence),
            "",
            "**Sources**",
            self._format_sources(package),
            "",
            "**Suggested Next Analyses**",
            "\n".join(f"- {item}" for item in plan.follow_ups),
        ]
        if package.limitations:
            sections.extend(["", "**Limitations**", "\n".join(f"- {item}" for item in package.limitations)])
        return "\n".join(sections).strip()

    def _executive_summary(self, package: EvidencePackage, prices: pd.DataFrame | None) -> str:
        if package.structured is not None and package.structured.has_data:
            return self._format_structured_summary(package.structured)
        if package.reports:
            lead = package.reports[0]
            meta = lead.get("metadata", {})
            source = meta.get("document_name") or meta.get("file_name") or "indexed AgPulse report"
            page = meta.get("page_number") or meta.get("page")
            page_text = f" page {page}" if page else ""
            return (
                f"The strongest local report evidence comes from {source}{page_text}. "
                f"{self._trim_source_text(lead.get('text', ''), 450)}"
            )
        if package.forecast is not None and not package.forecast.empty:
            return "No database or report evidence matched. The response is limited to local forecast equation output."
        if prices is not None and not prices.empty:
            return "No report evidence matched. Local price history is available and used only as market context."
        return "No local AgPulse evidence matched this question. I cannot answer it reliably offline."

    @staticmethod
    def _format_structured_summary(structured: StructuredEvidence) -> str:
        frame = structured.frame.copy()
        if frame.empty:
            return "No structured rows available."
        row = frame.iloc[-1]
        if "value" in frame.columns:
            unit = f" {row.get('unit')}" if "unit" in frame.columns and pd.notna(row.get("unit")) else ""
            return f"Structured evidence shows {structured.attribute}: {row.get('value')}{unit} from {structured.source}."
        numeric_cols = [col for col in frame.columns if pd.api.types.is_numeric_dtype(frame[col])]
        if numeric_cols:
            col = numeric_cols[-1]
            return f"Structured evidence shows {col}: {row.get(col)} from {structured.source}."
        return f"Structured evidence found {len(frame)} matching rows in {structured.source}."

    @staticmethod
    def _format_sentiment(sentiment: SentimentSummary | None) -> str:
        if sentiment is None:
            return "Not requested for this analysis."
        if not sentiment.has_evidence:
            return "No commodity-specific report sentiment available."
        return (
            f"{sentiment.label}. {sentiment.consistency_display}. "
            f"{sentiment.reports_analyzed} reports analyzed. Score: {sentiment.score:.3f}. "
            f"Trend: {sentiment.trend}."
        )

    def _format_drivers(self, package: EvidencePackage) -> str:
        if package.structured is not None and package.structured.has_data:
            return "Drivers are not inferred beyond the matching structured AgPulse record."
        if package.reports:
            excerpts = [self._trim_source_text(item.get("text", ""), 260) for item in package.reports[:3]]
            return "\n".join(f"- {excerpt}" for excerpt in excerpts if excerpt)
        return "No local AgPulse report drivers were retrieved."

    @staticmethod
    def _format_risks(package: EvidencePackage, prices: pd.DataFrame | None) -> str:
        if package.reports:
            return "Risk assessment is limited to the retrieved report excerpts shown in Sources."
        if prices is not None and not prices.empty:
            return "Use local volatility, drawdown, and forecast cone as market-risk context only."
        return "No local evidence is available to assess risk."

    @staticmethod
    def _format_sources(package: EvidencePackage) -> str:
        lines = []
        if package.structured is not None and package.structured.has_data:
            lines.append(f"- Structured data: {package.structured.source}")
        for source in package.reports:
            meta = source.get("metadata", {})
            name = meta.get("document_name") or meta.get("file_name") or "Indexed report"
            page = meta.get("page_number") or meta.get("page")
            score = float(source.get("score", 0.0) or 0.0)
            lines.append(f"- {name}{f' page {page}' if page else ''}; retrieval score {score:.2f}")
        if package.forecast is not None and not package.forecast.empty:
            lines.append("- Local forecast equation output")
        return "\n".join(lines) if lines else "No local indexed sources retrieved."

    @staticmethod
    def _trim_source_text(text: str, max_chars: int | None = None) -> str:
        clean_text = " ".join((text or "").split())
        limit = max_chars or CommodityRAGPipeline.max_source_chars
        if len(clean_text) <= limit:
            return clean_text
        return clean_text[:limit].rsplit(" ", 1)[0] + "..."

    @staticmethod
    def _format_confidence(confidence: ConfidenceBreakdown | None) -> str:
        if confidence is None:
            return "Confidence Score: Not available"
        reasons = "\n".join(f"- {reason}" for reason in confidence.reasons)
        return (
            f"Confidence Score: {confidence.score}%\n"
            "Derived from:\n"
            f"{reasons}\n"
            f"Historical Coverage={confidence.historical_coverage}/25, "
            f"Research Coverage={confidence.research_coverage}/25, "
            f"Sentiment Consistency={confidence.sentiment_consistency}/20, "
            f"Forecast Agreement={confidence.forecast_agreement}/20, "
            f"Retrieval Similarity={confidence.retrieval_similarity}/10"
        )

    @staticmethod
    def _cap_low_confidence(confidence: ConfidenceBreakdown | None) -> ConfidenceBreakdown:
        if confidence is None:
            return ConfidenceBreakdown(
                score=25,
                historical_coverage=0,
                research_coverage=0,
                sentiment_consistency=0,
                forecast_agreement=0,
                retrieval_similarity=0,
                reasons=["Level 5 limited evidence"],
            )
        reasons = [*confidence.reasons, "Level 5 limited evidence cap applied"]
        return ConfidenceBreakdown(
            score=max(20, min(confidence.score, 35)),
            historical_coverage=confidence.historical_coverage,
            research_coverage=confidence.research_coverage,
            sentiment_consistency=confidence.sentiment_consistency,
            forecast_agreement=confidence.forecast_agreement,
            retrieval_similarity=confidence.retrieval_similarity,
            reasons=reasons,
        )

    @staticmethod
    def _insufficient_evidence_answer(
        commodity: str | None,
        sentiment: SentimentSummary | None,
        confidence: ConfidenceBreakdown | None,
        analytics: pd.DataFrame | None = None,
        prices: pd.DataFrame | None = None,
        forecast: pd.DataFrame | None = None,
    ) -> str:
        title = f"{commodity} Intelligence Briefing" if commodity else "Commodity Intelligence Briefing"
        evidence_line = (
            f"Only limited {commodity.lower()}-specific evidence was retrieved from indexed documents."
            if commodity
            else "Only limited indexed research evidence was retrieved from indexed documents."
        )
        price_text = CommodityRAGPipeline._format_price_analysis(prices, analytics)
        analogue_text = CommodityRAGPipeline._format_historical_analogues(prices)
        forecast_text = CommodityRAGPipeline._format_forecast(forecast)
        sentiment_text = (
            f"{sentiment.label}\n{sentiment.consistency_display}\n"
            f"{sentiment.reports_analyzed} reports analyzed\nSentiment score: {sentiment.score:.3f}"
            if sentiment and sentiment.has_evidence
            else "Market Sentiment\nNo commodity-specific report sentiment available.\nNo retrieved reports were analyzed."
            if sentiment
            else "Market Sentiment\nNot requested by this query."
        )
        confidence_text = CommodityRAGPipeline._format_confidence(confidence)
        return f"""
**{title}**

**Executive Summary**
{evidence_line}
Low confidence assessment: Ask AgPulse does not have enough local AgPulse evidence to provide a firm institutional view. The cautious read below is limited to available local market data and missing-evidence checks.

**Price Analysis**
{price_text}

**Historical Analogues**
{analogue_text}

**Sentiment**
{sentiment_text}

**Drivers**
Fundamental drivers cannot be stated with confidence because no directly relevant indexed AgPulse report evidence was retrieved. Treat any directional interpretation as incomplete until production, demand, trade, stock, and report evidence is loaded.

**Risks**
Evidence risk is high. Research-risk evidence is unavailable because no indexed report sources were retrieved. Use price analysis and volatility measures as market-risk context only, not as a complete risk view.

**Forecast**
{forecast_text}

**Confidence**
{confidence_text}

**Sources**
No indexed sources retrieved. Confidence is intentionally low.
""".strip()

    @staticmethod
    def _format_price_analysis(prices: pd.DataFrame | None, analytics: pd.DataFrame | None) -> str:
        if prices is None or prices.empty:
            return "No commodity-specific price history is available."
        frame = prices.dropna(subset=["date", "close"]).sort_values("date").copy()
        if frame.empty:
            return "No commodity-specific price history is available."
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        enriched = add_indicators(frame)
        latest = enriched.dropna(subset=["close"]).iloc[-1]
        start_date = frame["date"].min().date()
        end_date = frame["date"].max().date()
        years = max(0.0, (frame["date"].max() - frame["date"].min()).days / 365.25)
        first_close = float(frame["close"].iloc[0])
        latest_close = float(latest["close"])
        cagr = ((latest_close / first_close) ** (1 / years) - 1) if first_close > 0 and years > 0 else np.nan
        one_year_return = frame["close"].pct_change(12).iloc[-1] if len(frame) > 12 else np.nan
        latest_return = latest.get("return", np.nan)
        drawdown = latest.get("drawdown", np.nan)
        rsi_col = next((column for column in enriched.columns if column.startswith("rsi_")), None)
        rsi_value = latest.get(rsi_col, np.nan) if rsi_col else np.nan
        ma_50 = latest.get("ma_50", np.nan)
        ma_200 = latest.get("ma_200", np.nan)
        vol_col = "volatility_60" if "volatility_60" in enriched.columns else next(
            (column for column in enriched.columns if column.startswith("volatility_")),
            None,
        )
        volatility = latest.get(vol_col, np.nan) if vol_col else np.nan
        return "\n".join(
            [
                f"Coverage: {start_date} to {end_date} ({years:.1f} years).",
                f"Latest close: {latest_close:,.2f}.",
                f"Latest period return: {CommodityRAGPipeline._format_pct(latest_return)}.",
                f"12-month return: {CommodityRAGPipeline._format_pct(one_year_return)}.",
                f"Long-run CAGR: {CommodityRAGPipeline._format_pct(cagr)}.",
                f"Volatility: {CommodityRAGPipeline._format_pct(volatility)}.",
                f"Drawdown from peak: {CommodityRAGPipeline._format_pct(drawdown)}.",
                f"RSI: {CommodityRAGPipeline._format_number(rsi_value)}.",
                f"MA50: {CommodityRAGPipeline._format_number(ma_50)}; MA200: {CommodityRAGPipeline._format_number(ma_200)}.",
            ]
        )

    @staticmethod
    def _format_historical_analogues(prices: pd.DataFrame | None) -> str:
        if prices is None or prices.empty:
            return "No commodity-specific price history is available."
        frame = prices.dropna(subset=["date", "close"]).sort_values("date").copy()
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame["year"] = frame["date"].dt.year
        annual = frame.groupby("year")["close"].agg(["first", "last"]).dropna()
        if len(annual) < 3:
            return "Not enough annual history to identify historical analogues."
        annual["return"] = annual["last"] / annual["first"] - 1
        best = annual["return"].nlargest(2)
        worst = annual["return"].nsmallest(2)
        best_text = ", ".join(f"{int(year)} ({CommodityRAGPipeline._format_pct(value)})" for year, value in best.items())
        worst_text = ", ".join(f"{int(year)} ({CommodityRAGPipeline._format_pct(value)})" for year, value in worst.items())
        return f"Strongest annual analogues: {best_text}. Weakest annual analogues: {worst_text}."

    @staticmethod
    def _format_forecast(forecast: pd.DataFrame | None) -> str:
        if forecast is None or forecast.empty:
            return "Forecasting was not requested or there is insufficient price history for a forecast cone."
        last_row = forecast.sort_values("date").iloc[-1]
        date_value = pd.to_datetime(last_row["date"]).date()
        return (
            f"12-month forecast cone ending {date_value}: "
            f"Bear {float(last_row['bear']):,.2f}, "
            f"Base {float(last_row['base']):,.2f}, "
            f"Bull {float(last_row['bull']):,.2f}. "
            "This is a bounded statistical forecast from historical prices, not a research-report forecast."
        )

    @staticmethod
    def _format_pct(value: object) -> str:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return "N/A"
        if not np.isfinite(numeric):
            return "N/A"
        return f"{numeric:.2%}"

    @staticmethod
    def _format_number(value: object) -> str:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return "N/A"
        if not np.isfinite(numeric):
            return "N/A"
        return f"{numeric:,.2f}"

    @staticmethod
    def _forecast_cone(prices: pd.DataFrame | None, months: int = 12) -> pd.DataFrame | None:
        if prices is None or prices.empty:
            return None
        frame = prices.dropna(subset=["date", "close"]).sort_values("date").copy()
        if len(frame) < 24:
            return None
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        monthly = frame.set_index("date")["close"].resample("MS").last().dropna()
        if len(monthly) < 24:
            return None
        monthly = monthly[monthly > 0]
        if len(monthly) < 24:
            return None
        log_returns = np.log(monthly / monthly.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()
        if log_returns.empty:
            return None
        recent_returns = log_returns.tail(min(60, len(log_returns)))
        lower_q, upper_q = recent_returns.quantile([0.05, 0.95])
        recent_returns = recent_returns.clip(lower=lower_q, upper=upper_q)
        drift = float(np.clip(recent_returns.mean(), -settings.forecasting.max_monthly_drift, settings.forecasting.max_monthly_drift))
        vol = float(np.clip(recent_returns.std() or 0.0, 0.0, settings.forecasting.max_monthly_volatility))
        last = float(monthly.iloc[-1])
        floor = round(max(0.0001, last * settings.forecasting.min_forecast_multiple), 4)
        ceiling = round(max(floor, last * settings.forecasting.max_forecast_multiple), 4)
        dates = pd.date_range(monthly.index.max() + pd.offsets.MonthBegin(1), periods=months, freq="MS")
        rows = []
        for step, date in enumerate(dates, start=1):
            base = last * float(np.exp(drift * step))
            spread = min(0.85, vol * (step**0.5))
            bear = base * float(np.exp(-1.28 * spread))
            bull = base * float(np.exp(1.28 * spread))
            rows.append(
                {
                    "date": date,
                    "bear": round(float(np.clip(bear, floor, ceiling)), 4),
                    "base": round(float(np.clip(base, floor, ceiling)), 4),
                    "bull": round(float(np.clip(bull, floor, ceiling)), 4),
                    "model": "trend_momentum_mean_reversion",
                }
            )
        return pd.DataFrame(rows)
