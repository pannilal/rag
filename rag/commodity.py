"""Commodity name resolution helpers."""

from __future__ import annotations

import re
from collections.abc import Iterable


def infer_commodity_from_text(text: str, commodities: Iterable[str]) -> str | None:
    """Infer the most specific commodity mentioned in user text.

    Matching is intentionally conservative: it only returns a commodity when a
    full commodity token or phrase appears in the text. This prevents accidental
    routing to unrelated markets.
    """
    if not text:
        return None

    candidates = [commodity for commodity in commodities if commodity and commodity != "All"]
    normalized_text = f" {re.sub(r'[^a-z0-9]+', ' ', text.lower())} "
    matches: list[tuple[int, str]] = []

    for commodity in candidates:
        normalized_commodity = re.sub(r"[^a-z0-9]+", " ", commodity.lower()).strip()
        if not normalized_commodity:
            continue
        pattern = f" {normalized_commodity} "
        if pattern in normalized_text:
            matches.append((len(normalized_commodity), commodity))

    if not matches:
        return None
    return sorted(matches, reverse=True)[0][1]


def resolve_commodity(
    selected_commodity: str | None,
    question: str,
    commodities: Iterable[str],
    previous_commodity: str | None = None,
) -> str | None:
    """Resolve selected, inferred, or previous commodity for a chat turn."""
    if selected_commodity and selected_commodity != "All":
        return selected_commodity
    inferred = infer_commodity_from_text(question, commodities)
    if inferred:
        return inferred
    return previous_commodity if previous_commodity and previous_commodity != "All" else None

