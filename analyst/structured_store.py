"""Structured evidence access over AgPulse CSV and Excel datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from commodity_rag.config import AppSettings, settings


@dataclass(frozen=True)
class StructuredEvidence:
    frame: pd.DataFrame
    source: str
    attribute: str

    @property
    def has_data(self) -> bool:
        return not self.frame.empty


class StructuredDataStore:
    """Read-only structured evidence layer.

    The store scans local AgPulse data files only. It does not call SQL, web
    services, or external APIs.
    """

    def __init__(self, config: AppSettings = settings, prices: pd.DataFrame | None = None) -> None:
        self.config = config
        self._prices = prices

    def find(
        self,
        commodity: str | None,
        attribute: str | None,
        country: str | None = None,
        marketing_year: str | None = None,
    ) -> StructuredEvidence | None:
        if attribute == "prices":
            return self._price_evidence(commodity)
        return self._generic_file_evidence(commodity, attribute, country, marketing_year)

    def _price_evidence(self, commodity: str | None) -> StructuredEvidence | None:
        if self._prices is None or self._prices.empty:
            return None
        frame = self._prices.copy()
        if commodity and "commodity" in frame.columns:
            frame = frame[frame["commodity"].astype(str).str.lower() == commodity.lower()]
        if frame.empty:
            return None
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame = frame.dropna(subset=["date", "close"]).sort_values("date")
        return StructuredEvidence(frame=frame.tail(120), source="local price datasets", attribute="prices")

    def _generic_file_evidence(
        self,
        commodity: str | None,
        attribute: str | None,
        country: str | None,
        marketing_year: str | None,
    ) -> StructuredEvidence | None:
        if not any([commodity, attribute, country, marketing_year]):
            return None
        root = self.config.paths.resolved_data_dir
        if not root.exists():
            return None
        candidates = [*root.rglob("*.csv"), *root.rglob("*.xlsx"), *root.rglob("*.xls")]
        for path in sorted(candidates):
            frame = self._read_table(path)
            if frame is None or frame.empty:
                continue
            matched = self._filter(frame, commodity, attribute, country, marketing_year)
            if matched is not None and not matched.empty:
                return StructuredEvidence(frame=matched.head(50), source=str(path), attribute=attribute or "structured")
        return None

    def _filter(
        self,
        frame: pd.DataFrame,
        commodity: str | None,
        attribute: str | None,
        country: str | None,
        marketing_year: str | None,
    ) -> pd.DataFrame | None:
        df = frame.copy()
        df.columns = [self._normalize_column(column) for column in df.columns]
        if commodity:
            commodity_cols = [col for col in df.columns if col in {"commodity", "crop", "product"}]
            if commodity_cols:
                df = df[df[commodity_cols[0]].astype(str).str.lower().str.contains(commodity.lower(), na=False)]
        if country:
            country_cols = [col for col in df.columns if col in {"country", "origin", "destination", "market"}]
            if country_cols:
                df = df[df[country_cols[0]].astype(str).str.lower().str.contains(country.lower(), na=False)]
        if marketing_year:
            year_cols = [col for col in df.columns if col in {"marketing_year", "market_year", "year"}]
            if year_cols:
                df = df[df[year_cols[0]].astype(str).str.contains(marketing_year, case=False, na=False)]
        if attribute and attribute not in df.columns:
            alias_cols = [col for col in df.columns if attribute.rstrip("s") in col]
            if alias_cols:
                keep = [col for col in df.columns if col in {"commodity", "country", "marketing_year", "market_year", "year"}]
                df = df[[*keep, alias_cols[0]]]
        return df if not df.empty else None

    @staticmethod
    def _read_table(path: Path) -> pd.DataFrame | None:
        try:
            if path.suffix.lower() == ".csv":
                return pd.read_csv(path)
            sheets = pd.read_excel(path, sheet_name=None)
            return pd.concat(sheets.values(), ignore_index=True)
        except Exception:
            return None

    @staticmethod
    def _normalize_column(column: object) -> str:
        return str(column).strip().lower().replace(" ", "_").replace("-", "_")
