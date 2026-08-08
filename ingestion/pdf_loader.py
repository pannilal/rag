"""PDF ingestion using PyMuPDF."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable

import fitz
from commodity_rag.config import AppSettings, settings
from commodity_rag.ingestion.chunker import TextChunk, TextChunker
from commodity_rag.utils.logger import logger


@dataclass(frozen=True)
class PDFPage:
    """Extracted text for one PDF page."""

    text: str
    metadata: dict


class PDFLoader:
    """Load text and metadata from PDFs.

    OCR is local-only. It first uses embedded PDF text, then OCR cache, then
    PyTesseract if local OCR is enabled and installed.
    """

    def __init__(self, config: AppSettings = settings, chunker: TextChunker | None = None) -> None:
        self.config = config
        self.chunker = chunker or TextChunker(
            chunk_size=config.ingestion.chunk_size,
            overlap=config.ingestion.chunk_overlap,
            min_chars=config.ingestion.min_chunk_chars,
        )

    def load_pdf(self, path: str | Path, commodity: str | None = None) -> list[PDFPage]:
        """Extract text page-by-page from a PDF."""
        pdf_path = Path(path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        pages: list[PDFPage] = []
        with fitz.open(pdf_path) as document:
            max_pages = self.config.ingestion.max_pdf_pages or document.page_count
            for page_index in range(min(document.page_count, max_pages)):
                page = document.load_page(page_index)
                text = page.get_text("text").strip()
                if not text:
                    # Attempt to load from ocr_cache first
                    normalized_stem = re.sub(r"[^a-zA-Z0-9]+", "_", pdf_path.stem).strip("_").lower()
                    cache_dirs = [
                        self.config.paths.resolved_data_dir / "ocr_cache" / normalized_stem,
                        self.config.paths.resolved_data_dir / "ocr_cache" / pdf_path.stem,
                        self.config.paths.resolved_data_dir / "ocr_cache" / pdf_path.stem.replace(" ", "_"),
                    ]
                    for cache_dir in cache_dirs:
                        cache_file = cache_dir / f"page_{page_index + 1:04d}.txt"
                        if cache_file.exists():
                            try:
                                text = cache_file.read_text(encoding="utf-8").strip()
                                logger.info("Loaded OCR cached text for %s page %s.", pdf_path.name, page_index + 1)
                                break
                            except Exception as e:
                                logger.warning("Failed to read OCR cache file %s: %s", cache_file, e)

                if not text and self.config.ingestion.ocr_enabled:
                    text = self._attempt_ocr(page, pdf_path, page_index + 1)

                if not text:
                    logger.warning("Skipping scanned/empty page: %s page %s.", pdf_path, page_index + 1)
                    continue

                inferred_commodity = commodity or self.infer_commodity(pdf_path.name, text)
                inferred_date = self.infer_date(pdf_path.name)
                metadata = {
                    "source_file": str(pdf_path),
                    "source": str(pdf_path),
                    "file_name": pdf_path.name,
                    "document_name": pdf_path.name,
                    "page_number": page_index + 1,
                    "page": page_index + 1,
                    "commodity": inferred_commodity,
                    "date": inferred_date,
                    "document_type": "research_report",
                    "country": "",
                    "marketing_year": "",
                    "author": "",
                    "report": pdf_path.stem,
                }
                pages.append(PDFPage(text=text, metadata=metadata))
        return pages

    def _attempt_ocr(self, page: fitz.Page, pdf_path: Path, page_num: int) -> str:
        """Attempt local OCR extraction using PyTesseract only."""
        try:
            pix = page.get_pixmap(dpi=self.config.ingestion.ocr_dpi)
            img_data = pix.tobytes("png")

            try:
                import io

                import pytesseract
                from PIL import Image

                if self.config.ingestion.tesseract_cmd:
                    pytesseract.pytesseract.tesseract_cmd = self.config.ingestion.tesseract_cmd
                img = Image.open(io.BytesIO(img_data))
                text = pytesseract.image_to_string(img).strip()
                if text:
                    logger.info("Successfully extracted text via PyTesseract OCR for %s page %s.", pdf_path.name, page_num)
                    return text
            except ImportError:
                logger.warning("PyTesseract/Pillow not installed; OCR unavailable for %s page %s.", pdf_path.name, page_num)
                pass
            except Exception as e:
                logger.warning("PyTesseract OCR failed on page %s: %s", page_num, e)
        except Exception as e:
            logger.error("Failed to render page image for OCR on %s page %s: %s", pdf_path.name, page_num, e)
            
        return ""

    def load_directory(self, directory: str | Path, commodity: str | None = None) -> list[PDFPage]:
        """Load every PDF below a directory."""
        root = Path(directory)
        pages: list[PDFPage] = []
        for pdf_path in sorted(root.rglob("*.pdf")):
            try:
                pages.extend(self.load_pdf(pdf_path, commodity=commodity))
            except Exception:
                logger.exception("Failed to load PDF: %s", pdf_path)
        return pages

    def load_and_chunk(self, paths: Iterable[str | Path], commodity: str | None = None) -> list[TextChunk]:
        """Load PDFs and return chunks ready for embedding."""
        chunks: list[TextChunk] = []
        for path in paths:
            for page in self.load_pdf(path, commodity=commodity):
                chunks.extend(self.chunker.split_text(page.text, page.metadata))
        return chunks

    @staticmethod
    def infer_commodity(filename: str, text: str = "") -> str:
        """Infer a commodity tag from filename and page text."""
        stem = Path(filename).stem.lower()
        candidates = [
            "wheat",
            "corn",
            "maize",
            "soybean",
            "soybeans",
            "rice",
            "coffee",
            "cocoa",
            "cotton",
            "sugar",
            "crude",
            "oil",
            "gold",
            "silver",
            "copper",
            "natural gas",
            "gas",
        ]
        for commodity in candidates:
            if commodity.replace(" ", "_") in stem or commodity in stem:
                return commodity.title()

        text_lower = text.lower()
        scores = {
            commodity: len(re.findall(rf"\b{re.escape(commodity)}\b", text_lower))
            for commodity in candidates
        }
        best_commodity, best_score = max(scores.items(), key=lambda item: item[1])
        if best_score > 0:
            return best_commodity.title()
        return "General"

    @staticmethod
    def infer_date(filename: str) -> str | None:
        """Infer a date string from a filename if one is present."""
        match = re.search(r"(20\d{2}|19\d{2})[-_ ]?([01]\d)?[-_ ]?([0-3]\d)?", filename)
        if not match:
            return None
        year = int(match.group(1))
        month = int(match.group(2) or 1)
        day = int(match.group(3) or 1)
        try:
            return date(year, month, day).isoformat()
        except ValueError:
            return f"{year:04d}-01-01"


