"""Evidence hierarchy and response planning for Ask AgPulse."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import pandas as pd

from commodity_rag.analyst.query import QueryUnderstanding
from commodity_rag.analyst.structured_store import StructuredEvidence


class EvidenceLevel(IntEnum):
    STRUCTURED_DATABASE = 1
    AGPULSE_REPORTS = 2
    FORECAST_EQUATIONS = 3
    ANALYTICAL_REASONING = 4
    LLM_REASONING = 4
    INFERENCE = 5


CONFIDENCE_BANDS = {
    EvidenceLevel.STRUCTURED_DATABASE: (95, 100),
    EvidenceLevel.AGPULSE_REPORTS: (80, 95),
    EvidenceLevel.FORECAST_EQUATIONS: (60, 80),
    EvidenceLevel.ANALYTICAL_REASONING: (40, 60),
    EvidenceLevel.INFERENCE: (0, 39),
}


@dataclass(frozen=True)
class EvidenceDecision:
    level: EvidenceLevel
    confidence: int
    label: str
    rationale: str


@dataclass(frozen=True)
class EvidencePackage:
    understanding: QueryUnderstanding
    decision: EvidenceDecision
    structured: StructuredEvidence | None = None
    reports: list[dict] = field(default_factory=list)
    forecast: pd.DataFrame | None = None
    analytics: pd.DataFrame | None = None
    limitations: list[str] = field(default_factory=list)


class EvidenceHierarchyEngine:
    """Select the highest-confidence evidence tier that can answer a query."""

    def decide(
        self,
        understanding: QueryUnderstanding,
        structured: StructuredEvidence | None,
        reports: list[dict],
        forecast: pd.DataFrame | None,
        allow_reasoning: bool = True,
    ) -> EvidenceDecision:
        if structured is not None and structured.has_data:
            return EvidenceDecision(
                level=EvidenceLevel.STRUCTURED_DATABASE,
                confidence=98,
                label="Level 1 - Structured databases",
                rationale="Direct local structured AgPulse data matched the requested commodity, attribute, and filters.",
            )
        if reports:
            score = self._report_confidence(reports)
            return EvidenceDecision(
                level=EvidenceLevel.AGPULSE_REPORTS,
                confidence=score,
                label="Level 2 - AgPulse reports",
                rationale="No direct structured record matched; answer is grounded in retrieved AgPulse report excerpts.",
            )
        if forecast is not None and not forecast.empty:
            return EvidenceDecision(
                level=EvidenceLevel.FORECAST_EQUATIONS,
                confidence=70,
                label="Level 3 - Forecast equations",
                rationale="No direct database or report answer matched; scenario output comes from local forecast equations.",
            )
        return EvidenceDecision(
            level=EvidenceLevel.INFERENCE,
            confidence=30,
            label="Level 5 - Limited inference",
            rationale="Evidence is limited. The system may provide only a cautious qualitative assessment with explicit limitations.",
        )

    @staticmethod
    def _report_confidence(reports: list[dict]) -> int:
        unique_reports = len({item.get("metadata", {}).get("document_name") or item.get("metadata", {}).get("file_name") for item in reports})
        avg_score = sum(float(item.get("score", 0.0) or 0.0) for item in reports) / max(1, len(reports))
        confidence = 82 + min(8, unique_reports * 2) + min(5, round(avg_score * 5))
        return max(80, min(95, confidence))
