"""FinBERT sentiment analysis for commodity reports."""

from __future__ import annotations

from dataclasses import dataclass

from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

from commodity_rag.config import AppSettings, settings


@dataclass(frozen=True)
class SentimentSummary:
    label: str
    score: float
    bullish: float
    neutral: float
    bearish: float
    reports_analyzed: int = 0
    consistency: float = 0.0
    trend: str = "No dated report trend available."

    @property
    def has_evidence(self) -> bool:
        """Return True when sentiment was computed from at least one report chunk."""
        return self.reports_analyzed > 0

    @property
    def consistency_display(self) -> str:
        """Human-friendly confidence display for UI and prompts."""
        return f"{self.consistency:.0%}" if self.has_evidence else "N/A"


class FinBERTSentimentAnalyzer:
    """Aggregate report sentiment into Bullish, Neutral, or Bearish."""

    def __init__(self, config: AppSettings = settings) -> None:
        self.config = config
        tokenizer = AutoTokenizer.from_pretrained(
            config.sentiment.model_name,
            local_files_only=True,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            config.sentiment.model_name,
            local_files_only=True,
        )
        self.classifier = pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            truncation=True,
            max_length=config.sentiment.max_tokens,
            top_k=None,
        )

    def analyze(self, texts: list[str]) -> SentimentSummary:
        if not texts:
            return SentimentSummary(label="Neutral", score=0.0, bullish=0.0, neutral=1.0, bearish=0.0)

        totals = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
        count = 0
        for text in texts:
            predictions = self._flatten_predictions(self.classifier(text[:4000]))
            if not predictions:
                continue
            for item in predictions:
                label = self._normalize_label(str(item.get("label", "")))
                if label in totals:
                    totals[label] += float(item.get("score", 0.0))
            count += 1
        if count == 0:
            return SentimentSummary(label="Neutral", score=0.0, bullish=0.0, neutral=1.0, bearish=0.0)

        bullish = totals["positive"] / count
        neutral = totals["neutral"] / count
        bearish = totals["negative"] / count
        score = bullish - bearish
        if score >= self.config.sentiment.bullish_threshold:
            label = "Bullish"
        elif score <= self.config.sentiment.bearish_threshold:
            label = "Bearish"
        else:
            label = "Neutral"
        consistency = max(bullish, neutral, bearish)
        return SentimentSummary(
            label=label,
            score=score,
            bullish=bullish,
            neutral=neutral,
            bearish=bearish,
            reports_analyzed=len(texts),
            consistency=consistency,
        )

    def analyze_sources(self, sources: list[dict]) -> SentimentSummary:
        """Analyze retrieved chunks and summarize report-level sentiment."""
        texts = [source.get("text", "") for source in sources if source.get("text")]
        if not texts:
            return SentimentSummary(label="Neutral", score=0.0, bullish=0.0, neutral=1.0, bearish=0.0)
        summary = self.analyze(texts)
        report_names = {
            source.get("metadata", {}).get("document_name") or source.get("metadata", {}).get("file_name")
            for source in sources
            if source.get("metadata", {}).get("document_name") or source.get("metadata", {}).get("file_name")
        }
        return SentimentSummary(
            label=summary.label,
            score=summary.score,
            bullish=summary.bullish,
            neutral=summary.neutral,
            bearish=summary.bearish,
            reports_analyzed=len(report_names) or len(texts),
            consistency=summary.consistency,
            trend=self._trend_over_time(sources),
        )

    @staticmethod
    def disabled_message() -> str:
        return (
            "Market Sentiment\n"
            "Not requested for this analysis.\n"
            "Enable Sentiment Analysis to include analyst opinions."
        )

    @staticmethod
    def _trend_over_time(sources: list[dict]) -> str:
        dated = [source for source in sources if source.get("metadata", {}).get("date")]
        if len(dated) < 2:
            return "No dated report trend available."
        first = min(dated, key=lambda source: str(source.get("metadata", {}).get("date")))
        last = max(dated, key=lambda source: str(source.get("metadata", {}).get("date")))
        return (
            f"Evidence spans {first.get('metadata', {}).get('date')} to "
            f"{last.get('metadata', {}).get('date')}."
        )

    @staticmethod
    def _flatten_predictions(predictions: object) -> list[dict]:
        if isinstance(predictions, dict):
            return [predictions]
        if not isinstance(predictions, list):
            return []
        flattened: list[dict] = []
        for item in predictions:
            if isinstance(item, dict):
                flattened.append(item)
            elif isinstance(item, list):
                flattened.extend(entry for entry in item if isinstance(entry, dict))
        return flattened

    @staticmethod
    def _normalize_label(label: str) -> str:
        normalized = label.strip().lower()
        aliases = {
            "label_0": "negative",
            "label_1": "neutral",
            "label_2": "positive",
            "bearish": "negative",
            "bullish": "positive",
        }
        return aliases.get(normalized, normalized)
