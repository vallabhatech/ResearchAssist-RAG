"""Tests for Qdrant-based retriever."""
import pytest
import numpy as np
from unittest.mock import Mock

from src.rag.qdrant_retriever import QdrantRetriever, RetrievedChunk
from src.ingestion.embedder import EmbeddingModel
from qdrant_client import QdrantClient


@pytest.fixture
def mock_embedding_model():
    """Create a mock embedding model."""
    model = Mock(spec=EmbeddingModel)
    model.embed_query = Mock(return_value=np.random.rand(384).astype(np.float32))
    return model


@pytest.fixture
def mock_qdrant_client():
    """Create a mock Qdrant client."""
    return Mock(spec=QdrantClient)


def test_qdrant_retriever_init(mock_qdrant_client, mock_embedding_model):
    """Test QdrantRetriever initialization."""
    retriever = QdrantRetriever(mock_qdrant_client, "papers", mock_embedding_model)
    assert retriever.client is mock_qdrant_client
    assert retriever.collection_name == "papers"
    assert retriever.embedding_model is mock_embedding_model


def test_qdrant_retriever_retrieve(mock_qdrant_client, mock_embedding_model):
    """Test retrieval functionality with mocked Qdrant response."""
    retriever = QdrantRetriever(mock_qdrant_client, "papers", mock_embedding_model)

    # Mock Qdrant search results
    mock_result = Mock()
    mock_result.payload = {
        "doc_id": "doc_1",
        "chunk_id": 0,
        "chunk_text": "Chunk text for document 1",
        "title": "Title 1",
        "categories": "cs.LG",
    }
    mock_result.score = 0.95
    mock_qdrant_client.query_points.return_value.points = [mock_result]
    
    query = "test query"
    k = 3
    
    results = retriever.retrieve(query, k=k)
    
    # Should return at least one result
    assert len(results) == 1
    assert all(isinstance(chunk, RetrievedChunk) for chunk in results)
    
    chunk = results[0]
    assert chunk.doc_id == "doc_1"
    assert chunk.title == "Title 1"
    assert chunk.categories == "cs.LG"
    assert isinstance(chunk.score, float)
    
    # Verify that embedding model and client were called
    mock_embedding_model.embed_query.assert_called_once_with(query)
    mock_qdrant_client.query_points.assert_called_once()

