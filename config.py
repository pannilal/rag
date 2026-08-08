"""Application configuration for the Ask AgPulse offline analyst.

The project intentionally keeps configuration in one place so ingestion,
analytics, retrieval, and UI can share the same defaults
without hard-coding paths or model names.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


Environment = Literal["local", "development", "staging", "production", "test"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


def _project_root() -> Path:
    """Return the repository root for the project package."""
    return Path(__file__).resolve().parent


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer.") from exc


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a float.") from exc


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Environment variable {name} must be a boolean value.")


@dataclass(frozen=True)
class PathSettings:
    """Filesystem locations used by the application."""

    project_root: Path = field(default_factory=_project_root)
    data_dir: Path = field(default_factory=lambda: Path(_env_str("COMMODITY_RAG_DATA_DIR", "Dataset")))
    reports_dir_name: str = field(default_factory=lambda: _env_str("COMMODITY_RAG_REPORTS_DIR", "reports"))
    prices_dir_name: str = field(default_factory=lambda: _env_str("COMMODITY_RAG_PRICES_DIR", "prices"))
    cleaned_prices_dir_name: str = field(
        default_factory=lambda: _env_str("COMMODITY_RAG_CLEANED_PRICES_DIR", "cleaned_prices")
    )
    chroma_dir_name: str = field(default_factory=lambda: _env_str("COMMODITY_RAG_CHROMA_DIR", "chroma"))
    logs_dir_name: str = field(default_factory=lambda: _env_str("COMMODITY_RAG_LOGS_DIR", "logs"))

    @property
    def resolved_data_dir(self) -> Path:
        return self.data_dir if self.data_dir.is_absolute() else self.project_root / self.data_dir

    @property
    def reports_dir(self) -> Path:
        return self.resolved_data_dir / self.reports_dir_name

    @property
    def prices_dir(self) -> Path:
        return self.resolved_data_dir / self.prices_dir_name

    @property
    def cleaned_prices_dir(self) -> Path:
        return self.resolved_data_dir / self.cleaned_prices_dir_name

    @property
    def chroma_dir(self) -> Path:
        return self.resolved_data_dir / self.chroma_dir_name

    @property
    def logs_dir(self) -> Path:
        return self.project_root / self.logs_dir_name

    def ensure_directories(self) -> None:
        """Create runtime directories if they do not exist."""
        for directory in (
            self.resolved_data_dir,
            self.reports_dir,
            self.prices_dir,
            self.cleaned_prices_dir,
            self.chroma_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class EmbeddingSettings:
    """Offline embedding configuration."""

    backend: Literal["local_hash", "local_sentence_transformer"] = field(
        default_factory=lambda: _env_str("COMMODITY_RAG_EMBEDDING_BACKEND", "local_hash")
    )  # type: ignore[assignment]
    model_name: str = field(
        default_factory=lambda: _env_str(
            "COMMODITY_RAG_EMBEDDING_MODEL",
            "local-hash-1024",
        )
    )
    local_model_dir: Path = field(
        default_factory=lambda: Path(_env_str("COMMODITY_RAG_LOCAL_EMBEDDING_MODEL_DIR", "models/bge-m3"))
    )
    hash_dimensions: int = field(default_factory=lambda: _env_int("COMMODITY_RAG_HASH_EMBEDDING_DIMENSIONS", 1024))
    batch_size: int = field(default_factory=lambda: _env_int("COMMODITY_RAG_EMBEDDING_BATCH_SIZE", 64))
    normalize_embeddings: bool = field(default_factory=lambda: _env_bool("COMMODITY_RAG_NORMALIZE_EMBEDDINGS", True))
    device: str = field(default_factory=lambda: _env_str("COMMODITY_RAG_EMBEDDING_DEVICE", "cpu"))


@dataclass(frozen=True)
class ChromaSettings:
    """Persistent ChromaDB settings."""

    collection_name: str = field(
        default_factory=lambda: _env_str("COMMODITY_RAG_CHROMA_COLLECTION", "commodity_research_local_hash_1024")
    )
    distance_metric: str = field(default_factory=lambda: _env_str("COMMODITY_RAG_CHROMA_DISTANCE", "cosine"))
    top_k: int = field(default_factory=lambda: _env_int("COMMODITY_RAG_TOP_K", 6))


@dataclass(frozen=True)
class IngestionSettings:
    """PDF and Excel ingestion defaults."""

    ocr_enabled: bool = field(default_factory=lambda: _env_bool("COMMODITY_RAG_OCR_ENABLED", True))
    ocr_engine: Literal["pytesseract"] = field(
        default_factory=lambda: _env_str("COMMODITY_RAG_OCR_ENGINE", "pytesseract")
    )  # type: ignore[assignment]
    ocr_dpi: int = field(default_factory=lambda: _env_int("COMMODITY_RAG_OCR_DPI", 180))
    tesseract_cmd: str = field(default_factory=lambda: _env_str("COMMODITY_RAG_TESSERACT_CMD", ""))
    chunk_size: int = field(default_factory=lambda: _env_int("COMMODITY_RAG_CHUNK_SIZE", 1000))
    chunk_overlap: int = field(default_factory=lambda: _env_int("COMMODITY_RAG_CHUNK_OVERLAP", 200))
    min_chunk_chars: int = field(default_factory=lambda: _env_int("COMMODITY_RAG_MIN_CHUNK_CHARS", 120))
    max_pdf_pages: int | None = field(
        default_factory=lambda: None
        if _env_str("COMMODITY_RAG_MAX_PDF_PAGES", "").strip() == ""
        else _env_int("COMMODITY_RAG_MAX_PDF_PAGES", 0)
    )
    date_column_candidates: tuple[str, ...] = (
        "date",
        "datetime",
        "time",
        "timestamp",
        "trade_date",
        "pricedate",
        "price_date",
        "observation_date",
        "period",
        "month",
    )
    price_column_aliases: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            "open": ("open", "opening", "open_price"),
            "high": ("high", "highest", "high_price"),
            "low": ("low", "lowest", "low_price"),
            "close": ("close", "closing", "settle", "settlement", "last", "close_price", "price", "value"),
            "volume": ("volume", "vol", "traded_volume"),
        }
    )

    def __post_init__(self) -> None:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("Chunk overlap must be smaller than chunk size.")


@dataclass(frozen=True)
class AnalyticsSettings:
    """Commodity analytics defaults."""

    trading_days_per_year: int = field(default_factory=lambda: _env_int("COMMODITY_RAG_TRADING_DAYS", 252))
    moving_average_windows: tuple[int, ...] = (20, 50, 100, 200)
    volatility_windows: tuple[int, ...] = (20, 60, 120)
    rsi_window: int = field(default_factory=lambda: _env_int("COMMODITY_RAG_RSI_WINDOW", 14))
    seasonality_frequency: str = field(default_factory=lambda: _env_str("COMMODITY_RAG_SEASONALITY_FREQ", "M"))


@dataclass(frozen=True)
class ForecastingSettings:
    """Forecasting configuration.

    Forecasting dependencies such as Prophet, XGBoost, and deep learning
    frameworks are optional. Modules should degrade gracefully when an optional
    backend is not installed.
    """

    default_horizons_months: tuple[int, ...] = (3, 6, 12)
    confidence_interval: float = field(default_factory=lambda: _env_float("COMMODITY_RAG_FORECAST_INTERVAL", 0.9))
    xgboost_lags: int = field(default_factory=lambda: _env_int("COMMODITY_RAG_XGBOOST_LAGS", 30))
    minimum_training_rows: int = field(default_factory=lambda: _env_int("COMMODITY_RAG_MIN_FORECAST_ROWS", 120))
    max_monthly_drift: float = field(default_factory=lambda: _env_float("COMMODITY_RAG_MAX_MONTHLY_DRIFT", 0.08))
    max_monthly_volatility: float = field(default_factory=lambda: _env_float("COMMODITY_RAG_MAX_MONTHLY_VOLATILITY", 0.18))
    max_forecast_multiple: float = field(default_factory=lambda: _env_float("COMMODITY_RAG_MAX_FORECAST_MULTIPLE", 3.0))
    min_forecast_multiple: float = field(default_factory=lambda: _env_float("COMMODITY_RAG_MIN_FORECAST_MULTIPLE", 0.25))


@dataclass(frozen=True)
class SentimentSettings:
    """FinBERT sentiment configuration."""

    model_name: str = field(
        default_factory=lambda: _env_str("COMMODITY_RAG_FINBERT_MODEL", "ProsusAI/finbert")
    )
    batch_size: int = field(default_factory=lambda: _env_int("COMMODITY_RAG_SENTIMENT_BATCH_SIZE", 16))
    max_tokens: int = field(default_factory=lambda: _env_int("COMMODITY_RAG_SENTIMENT_MAX_TOKENS", 512))
    bullish_threshold: float = field(default_factory=lambda: _env_float("COMMODITY_RAG_BULLISH_THRESHOLD", 0.15))
    bearish_threshold: float = field(default_factory=lambda: _env_float("COMMODITY_RAG_BEARISH_THRESHOLD", -0.15))


@dataclass(frozen=True)
class LLMSettings:
    """Offline local Ollama configuration."""

    api_url: str = field(
        default_factory=lambda: _env_str("COMMODITY_RAG_OLLAMA_URL", "http://localhost:11434/v1")
    )
    model_name: str = field(
        default_factory=lambda: _env_str("COMMODITY_RAG_OLLAMA_MODEL", "qwen3:70b")
    )
    enabled: bool = field(
        default_factory=lambda: _env_bool("COMMODITY_RAG_OLLAMA_ENABLED", True)
    )
    timeout: int = field(
        default_factory=lambda: _env_int("COMMODITY_RAG_OLLAMA_TIMEOUT", 60)
    )


@dataclass(frozen=True)
class UISettings:
    """Streamlit interface defaults."""

    page_title: str = "Ask AgPulse"
    page_icon: str = ":bar_chart:"
    max_chat_messages: int = field(default_factory=lambda: _env_int("COMMODITY_RAG_MAX_CHAT_MESSAGES", 50))
    enable_plots: bool = field(default_factory=lambda: _env_bool("COMMODITY_RAG_ENABLE_PLOTS", True))


@dataclass(frozen=True)
class LoggingSettings:
    """Logging configuration."""

    level: LogLevel = field(default_factory=lambda: _env_str("COMMODITY_RAG_LOG_LEVEL", "INFO").upper())  # type: ignore[assignment]
    log_to_file: bool = field(default_factory=lambda: _env_bool("COMMODITY_RAG_LOG_TO_FILE", True))
    filename: str = field(default_factory=lambda: _env_str("COMMODITY_RAG_LOG_FILE", "commodity_rag.log"))


@dataclass(frozen=True)
class AppSettings:
    """Top-level application settings."""

    environment: Environment = field(
        default_factory=lambda: _env_str("COMMODITY_RAG_ENV", "local").lower()
    )  # type: ignore[assignment]
    offline_mode: bool = field(default_factory=lambda: _env_bool("COMMODITY_RAG_OFFLINE_MODE", True))
    paths: PathSettings = field(default_factory=PathSettings)
    embeddings: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    chroma: ChromaSettings = field(default_factory=ChromaSettings)
    ingestion: IngestionSettings = field(default_factory=IngestionSettings)
    analytics: AnalyticsSettings = field(default_factory=AnalyticsSettings)
    forecasting: ForecastingSettings = field(default_factory=ForecastingSettings)
    sentiment: SentimentSettings = field(default_factory=SentimentSettings)
    llm: LLMSettings = field(default_factory=LLMSettings)
    ui: UISettings = field(default_factory=UISettings)
    logging: LoggingSettings = field(default_factory=LoggingSettings)

    def initialize_runtime(self) -> None:
        """Prepare local directories needed by the application."""
        self.paths.ensure_directories()



settings = AppSettings()

