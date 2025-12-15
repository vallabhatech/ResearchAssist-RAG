"""Legacy in-process vector retriever (no longer used).

The active retriever implementation is `src.rag.qdrant_retriever.QdrantRetriever`.
This file is kept only to avoid breaking old imports and should not be
referenced by new code.
"""

from dataclasses import dataclass
from typing import List


@dataclass
class RetrievedChunk:
    """Minimal placeholder dataclass for backwards compatibility."""

    doc_id: str
    chunk_id: int
    text: str
    title: str
    categories: str
    score: float | None = None


class VectorRetriever:
    """Compatibility wrapper around QdrantRetriever for old FAISS-based interface.

    The new implementation no longer uses a local FAISS index and instead
    delegates to Qdrant. This class is here so that any legacy imports of
    `VectorRetriever` keep working.
    """

    def __init__(self, index, metadata, embedding_model):
        # Lazy import to avoid circular deps
        from src.ingestion.qdrant_indexer import get_qdrant_client
        from src.config.settings import QDRANT_COLLECTION_PAPERS
        from src.rag.qdrant_retriever import QdrantRetriever

        client = get_qdrant_client()
        self._delegate = QdrantRetriever(
            client=client,
            collection_name=QDRANT_COLLECTION_PAPERS,
            embedding_model=embedding_model,
            )
    
    def retrieve(self, query: str, k: int = 5) -> List[RetrievedChunk]:
        # Delegate to Qdrant-based retriever without user filtering
        return self._delegate.retrieve(query=query, k=k, user_id=None)
