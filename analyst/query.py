"""Dictionary-driven query understanding for Ask AgPulse."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable


class QueryIntent(str, Enum):
    DIRECT_DATA = "Direct Data"
    COMPARISON = "Comparison"
    TREND = "Trend"
    MULTI_DOCUMENT = "Multi-document"
    MARKET_EXPLANATION = "Market explanation"
    SCENARIO = "Scenario"
    REPORT_GENERATION = "Report generation"


COMMODITY_ALIASES: dict[str, tuple[str, ...]] = {
    "Chickpeas": ("chana", "kabuli", "garbanzo", "chickpea", "chickpeas"),
    "Urad": ("black gram", "urad", "matpe", "blackgram"),
    "Wheat": ("wheat",),
    "Corn": ("corn", "maize"),
    "Soybeans": ("soybean", "soybeans", "soya bean", "soyabean"),
    "Rice": ("rice",),
    "Cotton": ("cotton",),
    "Sugar": ("sugar",),
    "Coffee": ("coffee",),
    "Cocoa": ("cocoa",),
    "Copper": ("copper",),
}

COUNTRY_ALIASES: dict[str, tuple[str, ...]] = {
    "India": ("india", "indian"),
    "Australia": ("australia", "australian"),
    "Canada": ("canada", "canadian"),
    "United States": ("united states", "usa", "u.s.", "us"),
    "Myanmar": ("myanmar", "burma"),
    "China": ("china", "chinese"),
    "Brazil": ("brazil", "brazilian"),
}

ATTRIBUTE_ALIASES: dict[str, tuple[str, ...]] = {
    "production": ("production", "output", "crop"),
    "demand": ("demand", "consumption", "use"),
    "imports": ("import", "imports", "import requirement", "inbound"),
    "exports": ("export", "exports", "shipments", "outbound"),
    "stocks": ("stock", "stocks", "inventory", "inventories", "carryout"),
    "prices": ("price", "prices", "close", "settlement", "market"),
    "trade_flows": ("trade flow", "trade flows", "flow", "flows"),
    "yield": ("yield", "yields"),
}


@dataclass(frozen=True)
class QueryUnderstanding:
    raw_query: str
    commodity: str | None = None
    country: str | None = None
    marketing_year: str | None = None
    attribute: str | None = None
    intent: QueryIntent = QueryIntent.MARKET_EXPLANATION
    normalized_terms: dict[str, str] = field(default_factory=dict)


class QueryUnderstandingEngine:
    """Parse analyst queries before retrieval or reasoning."""

    def __init__(
        self,
        commodity_aliases: dict[str, tuple[str, ...]] | None = None,
        country_aliases: dict[str, tuple[str, ...]] | None = None,
        attribute_aliases: dict[str, tuple[str, ...]] | None = None,
    ) -> None:
        self.commodity_aliases = commodity_aliases or COMMODITY_ALIASES
        self.country_aliases = country_aliases or COUNTRY_ALIASES
        self.attribute_aliases = attribute_aliases or ATTRIBUTE_ALIASES

    def understand(
        self,
        query: str,
        available_commodities: Iterable[str] = (),
        previous: QueryUnderstanding | None = None,
    ) -> QueryUnderstanding:
        text = self._normalized_text(query)
        commodity = self._match_alias(text, self._combined_commodities(available_commodities))
        country = self._match_alias(text, self.country_aliases)
        attribute = self._match_alias(text, self.attribute_aliases)
        marketing_year = self._marketing_year(text)
        intent = self._intent(text, attribute)

        if previous:
            commodity = commodity or previous.commodity
            country = country or previous.country
            marketing_year = marketing_year or previous.marketing_year
            attribute = attribute or previous.attribute

        normalized_terms = {
            key: value
            for key, value in {
                "commodity": commodity,
                "country": country,
                "marketing_year": marketing_year,
                "attribute": attribute,
                "intent": intent.value,
            }.items()
            if value
        }
        return QueryUnderstanding(
            raw_query=query,
            commodity=commodity,
            country=country,
            marketing_year=marketing_year,
            attribute=attribute,
            intent=intent,
            normalized_terms=normalized_terms,
        )

    def _combined_commodities(self, available: Iterable[str]) -> dict[str, tuple[str, ...]]:
        aliases = dict(self.commodity_aliases)
        for commodity in available:
            if not commodity or commodity == "All":
                continue
            aliases.setdefault(str(commodity), (str(commodity).lower(),))
        return aliases

    def _intent(self, text: str, attribute: str | None) -> QueryIntent:
        if any(term in text for term in ("report", "brief", "write-up", "generate")):
            return QueryIntent.REPORT_GENERATION
        if any(term in text for term in ("scenario", "if ", "what happens", "sensitivity")):
            return QueryIntent.SCENARIO
        if any(term in text for term in ("compare", "versus", " vs ", "last year", "5 year average", "five year average")):
            return QueryIntent.COMPARISON
        if any(term in text for term in ("trend", "momentum", "chart", "graph", "plot")):
            return QueryIntent.TREND
        if any(term in text for term in ("reports", "documents", "sources", "across")):
            return QueryIntent.MULTI_DOCUMENT
        if attribute and any(term in text for term in ("what is", "how much", "show", "give me")):
            return QueryIntent.DIRECT_DATA
        return QueryIntent.MARKET_EXPLANATION

    @staticmethod
    def _match_alias(text: str, aliases: dict[str, tuple[str, ...]]) -> str | None:
        matches: list[tuple[int, str]] = []
        padded = f" {text} "
        for canonical, values in aliases.items():
            for alias in values:
                normalized = QueryUnderstandingEngine._normalized_text(alias)
                if f" {normalized} " in padded:
                    matches.append((len(normalized), canonical))
        return sorted(matches, reverse=True)[0][1] if matches else None

    @staticmethod
    def _marketing_year(text: str) -> str | None:
        slash_year = re.search(r"\b(20\d{2})\s*/\s*(\d{2})\b", text)
        if slash_year:
            return f"{slash_year.group(1)}/{slash_year.group(2)}"
        single_year = re.search(r"\b(20\d{2})\b", text)
        if single_year:
            year = int(single_year.group(1))
            return f"{year}/{str(year + 1)[-2:]}"
        if "current year" in text:
            return "current year"
        if "last year" in text:
            return "last year"
        if "5 year average" in text or "five year average" in text:
            return "5-year average"
        return None

    @staticmethod
    def _normalized_text(value: str) -> str:
        return re.sub(r"[^a-z0-9/]+", " ", value.lower()).strip()
