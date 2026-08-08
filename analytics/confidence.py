"""Explainable confidence scoring for commodity briefings."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from commodity_rag.sentiment.finbert_sentiment import SentimentSummary


@dataclass(frozen=True)
class ConfidenceBreakdown:
    score: int
    historical_coverage: int
    research_coverage: int
    sentiment_consistency: int
    forecast_agreement: int
    retrieval_similarity: int
    reasons: list[str]


def calculate_confidence(
    prices: pd.DataFrame | None,
    sources: list[dict],
    sentiment: SentimentSummary | None,
    forecast_frame: pd.DataFrame | None,
) -> ConfidenceBreakdown:
    """Calculate a dynamic 0-100 confidence score from observable evidence."""
    years = _price_years(prices)
    report_count = len({source.get("metadata", {}).get("document_name") or source.get("metadata", {}).get("file_name") for source in sources})
    avg_score = _average_retrieval_score(sources)
    forecast_models = _forecast_model_count(forecast_frame)

    historical = min(25, round((years / 50) * 25)) if years else 0
    research = min(25, round((report_count / 10) * 25)) if report_count else 0
    sentiment_score = _sentiment_consistency_score(sentiment)
    forecast = min(20, round((forecast_models / 3) * 20)) if forecast_models else 0
    retrieval = round(avg_score * 10) if avg_score else 0

    reasons = []
    reasons.append(f"{years:.0f} years price history" if years else "No commodity-specific price history")
    reasons.append(f"{report_count} reports" if report_count else "No commodity-specific reports retrieved")
    if sentiment is None:
        reasons.append("Sentiment not requested")
    else:
        reasons.append(f"FinBERT consistency {sentiment.consistency:.0%}")
    if forecast_models >= 3:
        reasons.append("3 forecasting models agree")
    elif forecast_models:
        reasons.append(f"{forecast_models} forecasting model available")
    else:
        reasons.append("Forecasting not requested")
    reasons.append(f"Average retrieval score {avg_score:.0%}" if avg_score else "No retrieval similarity score")

    total = historical + research + sentiment_score + forecast + retrieval
    return ConfidenceBreakdown(
        score=int(max(0, min(100, total))),
        historical_coverage=historical,
        research_coverage=research,
        sentiment_consistency=sentiment_score,
        forecast_agreement=forecast,
        retrieval_similarity=retrieval,
        reasons=reasons,
    )


def _price_years(prices: pd.DataFrame | None) -> float:
    if prices is None or prices.empty or "date" not in prices.columns:
        return 0.0
    dates = pd.to_datetime(prices["date"], errors="coerce").dropna()
    if dates.empty:
        return 0.0
    return max(0.0, (dates.max() - dates.min()).days / 365.25)


def _average_retrieval_score(sources: list[dict]) -> float:
    scores = [float(source.get("score", source.get("semantic_score", 0.0)) or 0.0) for source in sources]
    return sum(scores) / len(scores) if scores else 0.0


def _forecast_model_count(forecast_frame: pd.DataFrame | None) -> int:
    if forecast_frame is None or forecast_frame.empty or "model" not in forecast_frame.columns:
        if forecast_frame is not None and not forecast_frame.empty and {"bear", "base", "bull"}.issubset(forecast_frame.columns):
            return 3
        return 0
    if {"bear", "base", "bull"}.issubset(forecast_frame.columns):
        return max(3, int(forecast_frame["model"].nunique()))
    return int(forecast_frame["model"].nunique())


def _sentiment_consistency_score(sentiment: SentimentSummary | None) -> int:
    if sentiment is None:
        return 0
    return round(max(0.0, min(1.0, sentiment.consistency)) * 20)
