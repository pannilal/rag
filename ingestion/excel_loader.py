"""Excel and CSV price ingestion."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from commodity_rag.config import AppSettings, settings


class PriceDataLoader:
    """Load and normalize commodity price histories from Excel or CSV files."""

    def __init__(self, config: AppSettings = settings) -> None:
        self.config = config

    def load_file(self, path: str | Path, commodity: str | None = None) -> dict[str, pd.DataFrame]:
        """Load all sheets from Excel or one table from CSV."""
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Price file not found: {file_path}")

        suffix = file_path.suffix.lower()
        if suffix in {".xlsx", ".xls"}:
            sheets = pd.read_excel(file_path, sheet_name=None)
        elif suffix == ".csv":
            sheets = {"data": pd.read_csv(file_path)}
        else:
            raise ValueError(f"Unsupported price file format: {file_path.suffix}")

        cleaned: dict[str, pd.DataFrame] = {}
        for sheet_name, frame in sheets.items():
            normalized = self.normalize_dataframe(frame, commodity=commodity or self.infer_commodity(file_path, sheet_name))
            if not normalized.empty:
                cleaned[sheet_name] = normalized
        return cleaned

    def load_directory(self, directory: str | Path) -> dict[str, pd.DataFrame]:
        """Load all supported price files below a directory."""
        root = Path(directory)
        output: dict[str, pd.DataFrame] = {}
        for path in sorted([*root.rglob("*.xlsx"), *root.rglob("*.xls"), *root.rglob("*.csv")]):
            for sheet_name, frame in self.load_file(path).items():
                key = f"{path.stem}:{sheet_name}"
                output[key] = frame
        return output

    def normalize_dataframe(self, frame: pd.DataFrame, commodity: str = "Unknown") -> pd.DataFrame:
        """Normalize date, OHLCV columns, and commodity fields."""
        if frame.empty:
            return pd.DataFrame()

        df = frame.copy()
        df.columns = [self._normalize_column(column) for column in df.columns]
        df = self._combine_year_month_columns(df)

        long_format = self._normalize_world_bank_long_format(df, default_commodity=commodity)
        if long_format is not None:
            return long_format

        wide_format = self._normalize_wide_price_format(df, default_commodity=commodity)
        if wide_format is not None:
            return wide_format

        date_col = self._find_date_column(df)
        rename_map = self._build_ohlcv_rename_map(df)
        df = df.rename(columns=rename_map)

        required = {"date", "close"}
        if date_col:
            df = df.rename(columns={date_col: "date"})
        missing = required - set(df.columns)
        if missing:
            return pd.DataFrame()

        commodity_col = next(
            (col for col in df.columns if col in {"commodity", "commodity_name", "name", "series", "indicator", "product", "crop"}),
            None,
        )
        keep_cols = [column for column in ["date", "open", "high", "low", "close", "volume", commodity_col] if column and column in df.columns]
        df = df[keep_cols].copy()
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        for column in [col for col in keep_cols if col != "date"]:
            if column != commodity_col:
                df[column] = pd.to_numeric(df[column], errors="coerce")

        df = df.dropna(subset=["date", "close"]).sort_values("date")
        if commodity_col:
            df["commodity"] = self._clean_commodity_series(df[commodity_col], commodity)
            df = df.drop(columns=[commodity_col])
            df = df.drop_duplicates(subset=["date", "commodity"])
        else:
            df = df.drop_duplicates(subset=["date"])
            df["commodity"] = commodity
        return df.reset_index(drop=True)

    def save_cleaned(self, frames: dict[str, pd.DataFrame]) -> list[Path]:
        """Persist cleaned frames as parquet when available, otherwise CSV."""
        self.config.paths.cleaned_prices_dir.mkdir(parents=True, exist_ok=True)
        saved: list[Path] = []
        for name, frame in frames.items():
            safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
            parquet_path = self.config.paths.cleaned_prices_dir / f"{safe_name}.parquet"
            try:
                frame.to_parquet(parquet_path, index=False)
                saved.append(parquet_path)
            except Exception:
                csv_path = self.config.paths.cleaned_prices_dir / f"{safe_name}.csv"
                frame.to_csv(csv_path, index=False)
                saved.append(csv_path)
        return saved

    def _normalize_world_bank_long_format(self, df: pd.DataFrame, default_commodity: str) -> pd.DataFrame | None:
        date_col = self._find_date_column(df)
        commodity_col = next(
            (
                col
                for col in df.columns
                if col in {"commodity", "commodity_name", "name", "series", "indicator", "product", "crop"}
            ),
            None,
        )
        value_col = next(
            (
                col
                for col in df.columns
                if col in {"price", "price_nominal_usd", "value", "close", "settlement", "settle"}
            ),
            None,
        )
        has_standard_ohlc = "close" in df.columns and any(col in df.columns for col in ("open", "high", "low"))
        if has_standard_ohlc:
            return None
        if not date_col or not value_col:
            return None

        output = df.rename(columns={date_col: "date", value_col: "close"}).copy()
        output["date"] = pd.to_datetime(output["date"], errors="coerce")
        output["close"] = pd.to_numeric(output["close"], errors="coerce")
        output = output.dropna(subset=["date", "close"])
        if output.empty:
            return None
        output["commodity"] = (
            self._clean_commodity_series(output[commodity_col], default_commodity)
            if commodity_col
            else default_commodity
        )
        for column in ["open", "high", "low"]:
            if column not in output.columns:
                output[column] = output["close"]
        if "volume" not in output.columns:
            output["volume"] = pd.NA
        return output[["date", "open", "high", "low", "close", "volume", "commodity"]].sort_values("date").reset_index(drop=True)

    def _normalize_wide_price_format(self, df: pd.DataFrame, default_commodity: str) -> pd.DataFrame | None:
        """Normalize date + many commodity price columns into long price history."""
        date_col = self._find_date_column(df)
        if not date_col:
            return None
        standard_price_columns = {"open", "high", "low", "close", "volume", "price", "value"}
        id_columns = {
            date_col,
            "year",
            "month",
            "country",
            "market",
            "unit",
            "currency",
            "frequency",
            "source",
        }
        value_columns = [
            column
            for column in df.columns
            if column not in id_columns
            and column not in standard_price_columns
            and pd.to_numeric(df[column], errors="coerce").notna().sum() > 0
        ]
        if len(value_columns) < 2:
            return None

        wide = df[[date_col, *value_columns]].copy().rename(columns={date_col: "date"})
        wide["date"] = pd.to_datetime(wide["date"], errors="coerce")
        melted = wide.melt(id_vars=["date"], value_vars=value_columns, var_name="commodity", value_name="close")
        melted["close"] = pd.to_numeric(melted["close"], errors="coerce")
        melted = melted.dropna(subset=["date", "close"])
        if melted.empty:
            return None
        melted["commodity"] = melted["commodity"].map(self._display_name_from_column)
        for column in ["open", "high", "low"]:
            melted[column] = melted["close"]
        melted["volume"] = pd.NA
        return melted[["date", "open", "high", "low", "close", "volume", "commodity"]].sort_values(["commodity", "date"]).reset_index(drop=True)

    @staticmethod
    def _combine_year_month_columns(df: pd.DataFrame) -> pd.DataFrame:
        if "date" in df.columns:
            return df
        if "year" not in df.columns:
            return df
        output = df.copy()
        if "month" in output.columns:
            dates = output["year"].astype(str).str.extract(r"(\d{4})")[0] + "-" + output["month"].astype(str) + "-01"
        else:
            dates = output["year"].astype(str).str.extract(r"(\d{4})")[0] + "-01-01"
        output["date"] = pd.to_datetime(dates, errors="coerce")
        return output

    def _find_date_column(self, df: pd.DataFrame) -> str | None:
        for candidate in self.config.ingestion.date_column_candidates:
            if candidate in df.columns:
                return candidate
        for column in df.columns:
            if "date" in column or column in {"year", "month"}:
                return column
        return None

    def _build_ohlcv_rename_map(self, df: pd.DataFrame) -> dict[str, str]:
        rename_map: dict[str, str] = {}
        for canonical, aliases in self.config.ingestion.price_column_aliases.items():
            for column in df.columns:
                if column in aliases:
                    rename_map[column] = canonical
        return rename_map

    @staticmethod
    def _normalize_column(column: object) -> str:
        return re.sub(r"[^a-z0-9]+", "_", str(column).strip().lower()).strip("_")

    @staticmethod
    def infer_commodity(path: Path, sheet_name: str = "") -> str:
        noise = {"data", "prices", "price", "sheet1", "sheet", "commodity", "commodities"}
        parts = [
            part
            for part in re.split(r"[_\-\s]+", f"{path.stem} {sheet_name}".lower())
            if part and part not in noise and not part.isdigit()
        ]
        name = " ".join(parts)
        return name.title() or "Unknown"

    @staticmethod
    def _display_name_from_column(column: object) -> str:
        text = str(column).replace("_", " ").replace("-", " ").strip()
        return text.title() or "Unknown"

    @staticmethod
    def _clean_commodity_series(series: pd.Series, fallback: str) -> pd.Series:
        cleaned = series.astype("string").str.strip()
        cleaned = cleaned.mask(cleaned.isna() | cleaned.str.lower().isin({"", "nan", "none"}), fallback)
        return cleaned.astype(str)
