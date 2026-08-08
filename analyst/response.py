"""Deterministic response planning helpers for Ask AgPulse."""

from __future__ import annotations

from dataclasses import dataclass

from commodity_rag.analyst.evidence import EvidenceLevel, EvidencePackage
from commodity_rag.analyst.query import QueryIntent


@dataclass(frozen=True)
class PlannedResponse:
    mode: str
    follow_ups: list[str]


class ResponsePlanner:
    """Choose analyst output shape and optional next analyses."""

    def plan(self, package: EvidencePackage) -> PlannedResponse:
        intent = package.understanding.intent
        if intent == QueryIntent.COMPARISON:
            mode = "comparison"
        elif intent == QueryIntent.TREND:
            mode = "trend"
        elif intent == QueryIntent.SCENARIO:
            mode = "scenario"
        elif intent == QueryIntent.REPORT_GENERATION:
            mode = "institutional_report"
        elif intent == QueryIntent.MULTI_DOCUMENT:
            mode = "comparative_analysis"
        elif package.decision.level == EvidenceLevel.STRUCTURED_DATABASE:
            mode = "direct_answer"
        else:
            mode = "analyst_briefing"
        return PlannedResponse(mode=mode, follow_ups=self._follow_ups(package))

    @staticmethod
    def _follow_ups(package: EvidencePackage) -> list[str]:
        commodity = package.understanding.commodity or "this commodity"
        attribute = package.understanding.attribute
        suggestions = [
            f"Compare {commodity} with last year",
            f"Assess import requirements for {commodity}",
            f"Show price implications for {commodity}",
        ]
        if attribute == "prices":
            suggestions[1] = f"Explain supply-demand drivers for {commodity}"
        if package.decision.level.value >= EvidenceLevel.ANALYTICAL_REASONING.value:
            suggestions = [f"Identify missing AgPulse evidence for {commodity}", *suggestions[:2]]
        return suggestions[:3]
