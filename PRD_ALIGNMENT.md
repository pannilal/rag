# Ask AgPulse PRD and Infographic Alignment

This checklist maps the current implementation to the supplied Ask AgPulse PRD and infographic. Status terms:

- Implemented: present in code and available offline.
- Partial: implemented in a usable first version, with remaining enterprise hardening needed.
- Intentional update: PRD item changed by later user direction.
- Pending: not yet implemented.

## Architecture

- Evidence First hierarchy: Implemented in `commodity_rag/analyst/evidence.py`.
- Database > Reports > Equations > Reasoning > Inference: Implemented in `EvidenceHierarchyEngine.decide`.
- Low-evidence behavior: Implemented. The analyst gives a cautious low-confidence assessment instead of a hard refusal.
- No internet knowledge: Implemented in local Ollama prompt and localhost-only LLM client.
- Offline operation: Implemented for local data, ChromaDB, local embeddings, local OCR, and local Ollama.
- Conventional RAG avoidance: Partial. Retrieval exists, but the answer path is routed through query understanding, structured evidence, hierarchy decisions, forecast equations, confidence scoring, and analyst response planning.

## Technology Stack

- FastAPI backend: Pending.
- Streamlit frontend: Implemented.
- ChromaDB vector store: Implemented.
- BGE-M3 embeddings: Partial. Local sentence-transformer backend supports local models, but default is offline hash embeddings to avoid network/download requirements and dimension mismatch.
- Qwen3:70B via Ollama: Implemented as default local model.
- vLLM inference: Pending. Ollama is currently used by user request.
- Pandas and NumPy analytics: Implemented.
- Prophet and XGBoost forecasting: Partial. Requirements include them, while current fallback forecast cone is local statistical forecasting.
- FinBERT sentiment: Partial. Loaded only when query asks for sentiment and local model files are available.
- PyMuPDF PDF parsing: Implemented.
- OCR: Intentional update. Original PRD said no OCR; later user requested OCR. Local PyTesseract OCR is implemented.

## Data Sources and Ingestion

- Excel and CSV structured ingestion: Implemented.
- Flexible price dataset shapes: Implemented. Supports OHLCV, World Bank-style long files, `year`/`month` price files, commodity columns such as `Product` or `Crop`, and wide commodity-price sheets.
- Commodity and country metadata tagging: Partial. Report and price metadata are captured; dictionaries remain expandable.
- Marketing year and attribute parser: Partial. Query-side extraction exists; ingestion metadata can be expanded further.
- PyMuPDF report extraction: Implemented.
- OCR cache and local OCR fallback: Implemented.
- Chunking and metadata tagging: Implemented.
- ChromaDB storage: Implemented.
- SQL-free storage: Implemented.

## Query Understanding

- Pre-retrieval query classification: Implemented.
- Commodity extraction and aliases: Implemented with expandable dictionaries.
- Country, marketing year, attribute, and intent extraction: Partial.
- Context carryover for commodity: Implemented in Streamlit session state.
- Query-driven forecasting, sentiment, and date windows: Implemented. Sidebar resource toggles were removed.

## Evidence Hierarchy and Decision Flow

- Structured data first: Implemented.
- Report evidence second: Implemented.
- Forecast equation fallback: Implemented.
- Analytical/limited inference with low confidence: Implemented.
- Confidence bands by evidence quality: Implemented in hierarchy and confidence modules.
- Evidence hierarchy visualization: Implemented in Streamlit.
- Confidence gauge: Implemented in Streamlit.

## Response Planner and Analyst UX

- Direct answer, comparison, trend, scenario, multi-document, and report modes: Partial. Response planner detects modes; rendering is strongest for analyst briefings and forecasts.
- Plotly visualizations: Implemented.
- No manual sentiment/forecast/date toggles: Implemented.
- Suggested next analyses: Implemented.
- Source attribution: Implemented.
- Conversation panel: Implemented.
- Theme option: Implemented.
- Institutional report generation: Partial. Analyst briefing text is generated; full sectioned PDF/DOCX/PPTX generation remains pending.
- Export buttons: Partial. Local text export is available; PDF/DOCX/PPTX exporters are pending.

## Current Gaps

- FastAPI service layer.
- vLLM runtime option.
- Full PDF/DOCX/PPTX report exporters.
- More complete marketing-year and country normalization.
- Production/demand/trade/stocks structured loaders beyond flexible price ingestion.
- Stronger scenario matrix UI for multi-variable assumptions.
- Persistent multi-session memory beyond Streamlit session state.
