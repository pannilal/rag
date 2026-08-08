from commodity_rag.ingestion.chunker import TextChunk
from commodity_rag.rag.pipeline import CommodityRAGPipeline
from commodity_rag.rag.retriever import CommodityRetriever
import pandas as pd


class FakeEmbedder:
    def embed_query(self, text):
        return [1.0, 0.0]


class FakeStore:
    def count(self):
        return 1

    def query(self, query_embedding, top_k=None, commodity=None):
        return [
            {
                "id": "1",
                "text": "Wheat inventories tightened.",
                "metadata": {"commodity": commodity, "file_name": "report.pdf", "page_number": 2},
                "distance": 0.1,
            }
        ]

    def get_documents(self, commodity=None, limit=5000):
        return []


class EmptyStore:
    def count(self):
        return 0


class FailingEmbedder:
    def embed_query(self, text):
        raise AssertionError("Embedder should not be called for an empty index")


def test_retriever_uses_embedder_and_store():
    retriever = CommodityRetriever(embedder=FakeEmbedder(), store=FakeStore())
    results = retriever.retrieve("wheat outlook", commodity="Wheat", top_k=1)

    assert results[0]["metadata"]["commodity"] == "Wheat"
    assert "inventories" in results[0]["text"]


def test_retriever_skips_embedding_when_index_is_empty():
    retriever = CommodityRetriever(embedder=FailingEmbedder(), store=EmptyStore())

    assert retriever.retrieve("copper outlook", commodity="Copper") == []


def test_text_chunk_shape():
    chunk = TextChunk(id="abc", text="hello", metadata={"source_file": "x"})

    assert chunk.id == "abc"
    assert chunk.metadata["source_file"] == "x"


def test_prompt_omits_citations_without_sources():
    prompt = CommodityRAGPipeline._build_prompt(
        question="What is the outlook?",
        commodity="Wheat",
        sources=[],
        analytics=None,
        sentiment=None,
    )

    assert "No indexed sources retrieved" in prompt
    assert "Do not make up citations" in prompt
    assert "Sources" in prompt


def test_prompt_allows_only_real_source_citations():
    prompt = CommodityRAGPipeline._build_prompt(
        question="What is the outlook?",
        commodity="Wheat",
        sources=[
            {
                "text": "Supply is tight.",
                "metadata": {"file_name": "report.pdf", "page_number": 4},
            }
        ],
        analytics=None,
        sentiment=None,
    )

    assert "report.pdf page 4" in prompt
    assert "Do not make up citations" in prompt
    assert "Cite claims with the listed source file and page number" in prompt


def test_insufficient_evidence_answer_uses_price_and_forecast_data():
    dates = pd.date_range("2020-01-01", periods=72, freq="MS")
    prices = pd.DataFrame(
        {
            "date": dates,
            "close": [100 + index for index in range(len(dates))],
            "commodity": ["Copper"] * len(dates),
        }
    )
    forecast = CommodityRAGPipeline._forecast_cone(prices)
    answer = CommodityRAGPipeline._insufficient_evidence_answer(
        "Copper",
        sentiment=None,
        confidence=None,
        prices=prices,
        forecast=forecast,
    )

    assert "Latest close: 171.00" in answer
    assert "**Executive Summary**" in answer
    assert "**Historical Analogues**" in answer
    assert "12-month forecast cone" in answer
    assert "No indexed sources retrieved" in answer
    assert "No commodity-specific evidence retrieved." not in answer
