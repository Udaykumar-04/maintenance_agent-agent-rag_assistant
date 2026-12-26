import pytest

from task4_rag_assistant.chunking import load_chunks, split_text
from task4_rag_assistant.vector_store import VectorStore


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(100))
    chunks = split_text(text, size=80, overlap=20)
    assert all(len(c) <= 80 for c in chunks)
    assert chunks[1].split()[0] in chunks[0].split()
    assert set(text.split()) == set(" ".join(chunks).split())


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        split_text("a b", size=10, overlap=10)


def test_chunk_ids_are_unique():
    ids = [c.chunk_id for c in load_chunks()]
    assert len(ids) == len(set(ids))


def test_search_finds_the_right_document():
    top = VectorStore().search("conveyor belt slipping")[0]
    assert top["source"] == "conveyor_maintenance.txt"
