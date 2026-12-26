"""ChromaDB vector store with cosine similarity."""
import hashlib
from pathlib import Path

import chromadb
from chromadb.config import Settings

from common import config
from task4_rag_assistant.chunking import Chunk, load_chunks
from task4_rag_assistant.embeddings import embed_documents, embed_query


class VectorStore:
    def __init__(self, persist_dir: Path | None = None, docs_dir: Path | None = None):
        self.client = chromadb.PersistentClient(
            path=str(persist_dir or config.CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self._build(load_chunks(docs_dir))

    def _build(self, chunks: list[Chunk]):
        """Re-embed only when the documents, chunking or embedding model change."""
        model = "offline-hash" if config.MODE == "offline" else config.EMBED_MODEL
        content = model + "".join(c.chunk_id + c.text for c in chunks)
        # The name carries a content hash, so a changed corpus gets a new collection.
        name = "kb-" + hashlib.sha256(content.encode()).hexdigest()[:24]
        collection = self.client.get_or_create_collection(
            name, embedding_function=None, metadata={"hnsw:space": "cosine"}
        )
        if collection.count() != len(chunks):
            collection.upsert(
                ids=[c.chunk_id for c in chunks],
                documents=[c.text for c in chunks],
                embeddings=embed_documents([c.text for c in chunks]),
                metadatas=[{"source": c.source, "index": c.index} for c in chunks],
            )
        return collection

    def search(self, question: str, top_k: int | None = None) -> list[dict]:
        result = self.collection.query(
            query_embeddings=[embed_query(question)],
            n_results=min(top_k or config.TOP_K, self.collection.count()),
        )
        return [
            {"id": chunk_id, "source": meta["source"], "chunk": meta["index"],
             "text": text, "similarity": round(1 - distance, 3)}
            for chunk_id, text, meta, distance in zip(
                result["ids"][0], result["documents"][0],
                result["metadatas"][0], result["distances"][0])
        ]
