from commodity_rag.ingestion.chunker import TextChunker


def test_chunker_overlaps_text():
    chunker = TextChunker(chunk_size=10, overlap=2, min_chars=1)
    chunks = chunker.split_text("abcdefghijklmnopqrstuvwxyz", {"source_file": "a.pdf", "page_number": 1})

    assert len(chunks) > 1
    assert chunks[0].text[-2:] == chunks[1].text[:2]
    assert chunks[0].metadata["chunk_index"] == 0


def test_chunker_rejects_invalid_overlap():
    try:
        TextChunker(chunk_size=10, overlap=10)
    except ValueError as exc:
        assert "overlap" in str(exc)
    else:
        raise AssertionError("Expected ValueError")

