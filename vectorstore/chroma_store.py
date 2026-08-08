"""Persistent ChromaDB vector store integration."""

from __future__ import annotations

from typing import Any

import chromadb

from commodity_rag.config import AppSettings, settings
from commodity_rag.ingestion.chunker import TextChunk


class ChromaVectorStore:
    """Store and query embedded report chunks in ChromaDB."""

    def __init__(self, config: AppSettings = settings) -> None:
        self.config = config
        self.config.paths.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.config.paths.chroma_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.config.chroma.collection_name,
            metadata={"hnsw:space": self.config.chroma.distance_metric},
        )

    def upsert_chunks(self, chunks: list[TextChunk], embeddings: list[list[float]]) -> int:
        """Upsert embedded chunks into Chroma."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return 0

        self.collection.upsert(
            ids=[chunk.id for chunk in chunks],
            embeddings=embeddings,
            documents=[chunk.text for chunk in chunks],
            metadatas=[self._clean_metadata(chunk.metadata) for chunk in chunks],
        )
        return len(chunks)

    def query(
        self,
        query_embedding: list[float],
        top_k: int | None = None,
        commodity: str | None = None,
        candidate_multiplier: int = 4,
    ) -> list[dict[str, Any]]:
        """Return top matching chunks with metadata and distances."""
        where = {"commodity": commodity} if commodity and commodity != "All" else None
        query_args = {
            "query_embeddings": [query_embedding],
            "n_results": (top_k or self.config.chroma.top_k) * candidate_multiplier,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            query_args["where"] = where
        result = self.collection.query(**query_args)
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        ids = result.get("ids", [[]])[0]
        return [
            {
                "id": ids[index],
                "text": documents[index],
                "metadata": metadatas[index],
                "distance": distances[index],
                "semantic_score": self._distance_to_score(distances[index]),
            }
            for index in range(len(documents))
        ]

    def get_documents(self, commodity: str | None = None, limit: int = 5000) -> list[dict[str, Any]]:
        """Fetch indexed documents for lexical retrieval."""
        where = {"commodity": commodity} if commodity and commodity != "All" else None
        get_args = {"limit": limit, "include": ["documents", "metadatas"]}
        if where:
            get_args["where"] = where
        result = self.collection.get(**get_args)
        ids = result.get("ids", [])
        documents = result.get("documents", [])
        metadatas = result.get("metadatas", [])
        return [
            {"id": ids[index], "text": documents[index], "metadata": metadatas[index]}
            for index in range(len(documents))
        ]

    def count(self) -> int:
        """Return number of stored chunks."""
        return int(self.collection.count())

    def reset(self) -> None:
        """Delete and recreate the collection for full re-embedding."""
        self.client.delete_collection(self.config.chroma.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.config.chroma.collection_name,
            metadata={"hnsw:space": self.config.chroma.distance_metric},
        )

    @staticmethod
    def _clean_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
        clean: dict[str, str | int | float | bool] = {}
        for key, value in metadata.items():
            if value is None:
                clean[key] = ""
            elif isinstance(value, (str, int, float, bool)):
                clean[key] = value
            else:
                clean[key] = str(value)
        return clean

    @staticmethod
    def _distance_to_score(distance: float | int | None) -> float:
        if distance is None:
            return 0.0
        return max(0.0, min(1.0, 1.0 - float(distance)))
