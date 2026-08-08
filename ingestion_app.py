"""Standalone Streamlit app for report and price ingestion.

This app is intentionally separate from the analyst chat app. It does not live
under Streamlit's `pages/` directory, so it will not appear in or connect to the
main Ask AgPulse analyst sidebar.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from commodity_rag.config import settings
from commodity_rag.embeddings.embedder import SentenceTransformerEmbedder
from commodity_rag.ingestion.excel_loader import PriceDataLoader
from commodity_rag.ingestion.pdf_loader import PDFLoader
from commodity_rag.vectorstore.chroma_store import ChromaVectorStore


@st.cache_resource
def get_embedder() -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(settings)


@st.cache_resource
def get_store() -> ChromaVectorStore:
    return ChromaVectorStore(settings)


def save_upload(uploaded_file, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / uploaded_file.name
    target.write_bytes(uploaded_file.getbuffer())
    return target


def ingest_reports(paths: list[Path], commodity: str | None, reembed: bool = False) -> int:
    loader = PDFLoader(settings)
    chunks = loader.load_and_chunk(paths, commodity=commodity)
    store = get_store()
    if reembed:
        store.reset()
    embeddings = get_embedder().embed_documents([chunk.text for chunk in chunks])
    return store.upsert_chunks(chunks, embeddings)


def main() -> None:
    settings.initialize_runtime()
    st.set_page_config(page_title="Ask AgPulse Data Ingestion", page_icon=":inbox_tray:", layout="wide")
    st.title("Ask AgPulse Data Ingestion")

    with st.sidebar:
        st.header("Ingestion Controls")
        commodity = st.text_input("Commodity tag", value="")
        reembed = st.checkbox("Rebuild report index")

    report_col, price_col = st.columns(2)

    with report_col:
        st.subheader("Research Reports")
        pdf_uploads = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
        if st.button("Ingest PDFs", use_container_width=True):
            paths = [save_upload(file, settings.paths.reports_dir) for file in pdf_uploads or []]
            if not paths:
                st.warning("No PDF files selected.")
            else:
                with st.spinner("Ingesting reports and updating vector index..."):
                    count = ingest_reports(paths, commodity.strip() or None, reembed=reembed)
                st.success(f"Ingested {count} report chunks.")

    with price_col:
        st.subheader("Price Files")
        price_uploads = st.file_uploader("Upload Excel or CSV files", type=["xlsx", "xls", "csv"], accept_multiple_files=True)
        if st.button("Save and Clean Price Files", use_container_width=True):
            paths = [save_upload(file, settings.paths.prices_dir) for file in price_uploads or []]
            if not paths:
                st.warning("No price files selected.")
            else:
                loader = PriceDataLoader(settings)
                cleaned = {}
                for path in paths:
                    cleaned.update(loader.load_file(path, commodity=commodity.strip() or None))
                saved = loader.save_cleaned(cleaned)
                st.success(f"Saved {len(paths)} raw files and {len(saved)} cleaned datasets.")

    st.divider()
    st.subheader("Storage")
    st.write(f"Reports: `{settings.paths.reports_dir}`")
    st.write(f"Prices: `{settings.paths.prices_dir}`")
    st.write(f"Cleaned prices: `{settings.paths.cleaned_prices_dir}`")
    st.write(f"Vector store: `{settings.paths.chroma_dir}`")


if __name__ == "__main__":
    main()
