"""Retriever for commodity research chunks."""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime
from typing import TYPE_CHECKING

from commodity_rag.config import AppSettings, settings

if TYPE_CHECKING:
    from commodity_rag.embeddings.embedder import SentenceTransformerEmbedder
    from commodity_rag.vectorstore.chroma_store import ChromaVectorStore


class CommodityRetriever:
    """Embed user questions and retrieve relevant research report chunks."""

    top_k_default = 5

    def __init__(
        self,
        config: AppSettings = settings,
        embedder: "SentenceTransformerEmbedder | None" = None,
        store: "ChromaVectorStore | None" = None,
    ) -> None:
        self.config = config
        if store is None:
            from commodity_rag.vectorstore.chroma_store import ChromaVectorStore

            store = ChromaVectorStore(config)
        self.embedder = embedder
        self.store = store

    def retrieve(self, question: str, commodity: str | None = None, top_k: int | None = None) -> list[dict]:
        requested_k = top_k or self.top_k_default
        if self._index_is_empty():
            return []
        if self.embedder is None:
            from commodity_rag.embeddings.embedder import SentenceTransformerEmbedder

            self.embedder = SentenceTransformerEmbedder(self.config)
        embedding = self.embedder.embed_query(question)
        semantic_results = self.store.query(embedding, top_k=requested_k, commodity=commodity)
        lexical_pool = self._lexical_pool(commodity)
        bm25_scores = self._bm25(question, lexical_pool)

        merged: dict[str, dict] = {}
        for result in semantic_results:
            if not self._matches_commodity(result, commodity):
                continue
            merged[result["id"]] = {
                **result,
                "semantic_score": float(result.get("semantic_score", 0.0) or 0.0),
                "bm25_score": 0.0,
            }

        for result in lexical_pool:
            if not self._matches_commodity(result, commodity):
                continue
            item = merged.setdefault(
                result["id"],
                {**result, "distance": None, "semantic_score": 0.0, "bm25_score": 0.0},
            )
            item["bm25_score"] = bm25_scores.get(result["id"], 0.0)

        scored = []
        max_bm25 = max((item.get("bm25_score", 0.0) for item in merged.values()), default=0.0)
        for item in merged.values():
            bm25_score = (item.get("bm25_score", 0.0) / max_bm25) if max_bm25 else 0.0
            recency_score = self._recency_score(item.get("metadata", {}).get("date"))
            semantic_score = float(item.get("semantic_score", 0.0) or 0.0)
            score = (0.6 * semantic_score) + (0.3 * bm25_score) + (0.1 * recency_score)
            scored.append({**item, "score": max(0.0, min(1.0, score)), "recency_score": recency_score})

        return sorted(scored, key=lambda item: item["score"], reverse=True)[:requested_k]

    def _index_is_empty(self) -> bool:
        if not hasattr(self.store, "count"):
            return False
        try:
            return int(self.store.count()) == 0
        except Exception:
            return False

    def _lexical_pool(self, commodity: str | None) -> list[dict]:
        if not hasattr(self.store, "get_documents"):
            return []
        return self.store.get_documents(commodity=commodity, limit=5000)

    def _matches_commodity(self, item: dict, commodity: str | None) -> bool:
        if not commodity or commodity == "All":
            return True
        expected = commodity.strip().lower()
        metadata_commodity = str(item.get("metadata", {}).get("commodity", "")).strip().lower()
        return metadata_commodity == expected

    def _bm25(self, question: str, documents: list[dict]) -> dict[str, float]:
        query_terms = self._tokenize(question)
        if not query_terms or not documents:
            return {}
        doc_tokens = {item["id"]: self._tokenize(item.get("text", "")) for item in documents}
        doc_lengths = {doc_id: len(tokens) for doc_id, tokens in doc_tokens.items()}
        avg_doc_length = sum(doc_lengths.values()) / max(1, len(doc_lengths))
        document_frequency = Counter()
        for tokens in doc_tokens.values():
            document_frequency.update(set(tokens))

        total_docs = len(documents)
        k1 = 1.5
        b = 0.75
        scores: dict[str, float] = {}
        for doc_id, tokens in doc_tokens.items():
            term_counts = Counter(tokens)
            score = 0.0
            for term in query_terms:
                if term not in term_counts:
                    continue
                idf = math.log(1 + ((total_docs - document_frequency[term] + 0.5) / (document_frequency[term] + 0.5)))
                numerator = term_counts[term] * (k1 + 1)
                denominator = term_counts[term] + k1 * (1 - b + b * (doc_lengths[doc_id] / avg_doc_length))
                score += idf * (numerator / denominator)
            scores[doc_id] = score
        return scores

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-zA-Z][a-zA-Z0-9]+", text.lower())

    @staticmethod
    def _recency_score(value: object) -> float:
        if not value:
            return 0.3
        try:
            parsed = datetime.fromisoformat(str(value)[:10])
        except ValueError:
            return 0.3
        age_years = max(0.0, (datetime.utcnow() - parsed).days / 365.25)
        return max(0.0, min(1.0, 1.0 - (age_years / 10)))
