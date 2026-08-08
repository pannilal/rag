"""Offline embedding wrapper."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import numpy as np

from commodity_rag.config import AppSettings, settings


class SentenceTransformerEmbedder:
    """Batch embed text without network access."""

    def __init__(self, config: AppSettings = settings) -> None:
        self.config = config
        self.model = None
        if config.embeddings.backend == "local_sentence_transformer":
            from sentence_transformers import SentenceTransformer

            model_dir = config.embeddings.local_model_dir
            if not model_dir.is_absolute():
                model_dir = config.paths.project_root / model_dir
            if not model_dir.exists():
                raise RuntimeError(
                    f"Local embedding model directory not found: {model_dir}. "
                    "Use COMMODITY_RAG_EMBEDDING_BACKEND=local_hash or place model files there."
                )
            self.model = SentenceTransformer(
                str(model_dir),
                device=config.embeddings.device,
                local_files_only=True,
            )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document chunks in batches."""
        if not texts:
            return []
        if self.model is None:
            return [self._hash_embed(text) for text in texts]
        embeddings = self.model.encode(
            list(texts),
            batch_size=self.config.embeddings.batch_size,
            normalize_embeddings=self.config.embeddings.normalize_embeddings,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32).tolist()

    def embed_query(self, text: str) -> list[float]:
        """Embed a single retrieval query."""
        return self.embed_documents([text])[0]

    def _hash_embed(self, text: str) -> list[float]:
        dimensions = self.config.embeddings.hash_dimensions
        vector = np.zeros(dimensions, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % dimensions
            vector[index] += 1.0 if digest[4] % 2 == 0 else -1.0
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector = vector / norm
        return vector.tolist()
