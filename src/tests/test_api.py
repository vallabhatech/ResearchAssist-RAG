"""Tests for FastAPI application."""
import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch

from src.api.main import app
from src.api.qdrant_dependencies import get_rag_pipeline
from src.rag.pipeline import RAGPipeline, RAGResponse, Citation


@pytest.fixture
def mock_rag_pipeline():
    """Create a mock RAG pipeline."""
    pipeline = Mock(spec=RAGPipeline)
    
    # Mock response
    mock_response = RAGResponse(
        answer="This is a test answer about machine learning.",
        citations=[
            Citation(doc_id="1234.5678", title="Test Paper", score=0.95),
            Citation(doc_id="2345.6789", title="Another Paper", score=0.87),
        ],
    )
    
    pipeline.answer_question = Mock(return_value=mock_response)
    return pipeline


@pytest.fixture
def client(mock_rag_pipeline):
    """Create a test client with mocked dependencies."""
    # Override the dependency
    app.dependency_overrides[get_rag_pipeline] = lambda: mock_rag_pipeline
    
    yield TestClient(app)
    
    # Clean up
    app.dependency_overrides = {}


def test_health_endpoint(client):
    """Test health check endpoint."""
    response = client.get("/health")
    
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_root_endpoint(client):
    """Test root endpoint."""
    response = client.get("/")
    
    assert response.status_code == 200
    data = response.json()
    assert "name" in data
    assert "version" in data
    assert "endpoints" in data


def test_rag_ask_endpoint(client, mock_rag_pipeline):
    """Test RAG ask endpoint."""
    question = "What is machine learning?"
    
    response = client.post(
        "/rag/ask",
        json={"question": question},
    )
    
    assert response.status_code == 200
    data = response.json()
    
    assert "answer" in data
    assert "citations" in data
    assert len(data["answer"]) > 0
    assert len(data["citations"]) > 0
    
    # Check citation structure
    citation = data["citations"][0]
    assert "doc_id" in citation
    assert "title" in citation
    assert "score" in citation
    
    # Verify pipeline was called
    mock_rag_pipeline.answer_question.assert_called_once()


def test_rag_ask_endpoint_empty_question(client, mock_rag_pipeline):
    """Test RAG ask endpoint with empty question."""
    response = client.post(
        "/rag/ask",
        json={"question": ""},
    )
    
    # Should still return 200 (validation happens in pipeline)
    assert response.status_code == 200


def test_rag_ask_endpoint_error_handling(client, mock_rag_pipeline):
    """Test error handling in RAG ask endpoint."""
    # Make pipeline raise an error
    mock_rag_pipeline.answer_question.side_effect = Exception("Test error")
    
    response = client.post(
        "/rag/ask",
        json={"question": "test question"},
    )
    
    assert response.status_code == 500
    assert "error" in response.json()["detail"].lower()


def test_rag_ask_with_conversation_id(client, mock_rag_pipeline):
    """Test RAG ask endpoint with conversation_id."""
    question = "What is deep learning?"
    conversation_id = "test-conv-123"
    
    response = client.post(
        "/rag/ask",
        json={"question": question, "conversation_id": conversation_id},
    )
    
    assert response.status_code == 200
    data = response.json()
    assert "conversation_id" in data
    assert data["conversation_id"] == conversation_id


def test_rag_ask_about_paper(client, mock_rag_pipeline):
    """Test ask about paper endpoint."""
    mock_rag_pipeline.answer_question.return_value = RAGResponse(
        answer="This paper discusses transformers.",
        citations=[Citation(doc_id="1234.5678", title="Test Paper", score=0.95)],
    )
    
    response = client.post(
        "/rag/ask_about_paper",
        json={"doc_id": "1234.5678", "question": "What is this paper about?"},
    )
    
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "citations" in data
    # Verify pipeline was called with doc_id_filter
    mock_rag_pipeline.answer_question.assert_called_once()
    call_kwargs = mock_rag_pipeline.answer_question.call_args[1]
    assert call_kwargs.get("doc_id_filter") == "1234.5678"


def test_search_endpoint(client, mock_rag_pipeline):
    """Test search endpoint."""
    mock_rag_pipeline.answer_question.return_value = RAGResponse(
        answer="Search results",
        citations=[
            Citation(doc_id="1234.5678", title="Test Paper 1", score=0.95),
            Citation(doc_id="2345.6789", title="Test Paper 2", score=0.87),
        ],
    )
    
    with patch('src.api.main.get_paper_manager') as mock_pm:
        mock_manager = Mock()
        mock_manager.get_paper_metadata.return_value = {
            "doc_id": "1234.5678",
            "title": "Test Paper 1",
            "abstract": "This is a test abstract.",
            "categories": "cs.AI",
        }
        mock_pm.return_value = mock_manager
        
        response = client.get("/search?q=machine learning")
        
        assert response.status_code == 200
        data = response.json()
        assert "results" in data
        assert "total" in data
        assert len(data["results"]) > 0


def test_paper_exists_endpoint(client):
    """Test paper exists endpoint."""
    with patch('src.api.main.get_paper_manager') as mock_pm:
        mock_manager = Mock()
        mock_manager.check_paper_exists.return_value = (True, "1234.5678", "matched_by_doc_id")
        mock_pm.return_value = mock_manager
        
        response = client.get("/papers/exists?doc_id=1234.5678")
        
        assert response.status_code == 200
        data = response.json()
        assert data["exists"] is True
        assert data["matched_doc_id"] == "1234.5678"
        assert data["reason"] == "matched_by_doc_id"


def test_paper_exists_not_found(client):
    """Test paper exists endpoint when paper not found."""
    with patch('src.api.main.get_paper_manager') as mock_pm:
        mock_manager = Mock()
        mock_manager.check_paper_exists.return_value = (False, None, "not_found")
        mock_pm.return_value = mock_manager
        
        response = client.get("/papers/exists?doc_id=nonexistent")
        
        assert response.status_code == 200
        data = response.json()
        assert data["exists"] is False
        assert data["reason"] == "not_found"


def test_paper_exists_missing_params(client):
    """Test paper exists endpoint with missing parameters."""
    response = client.get("/papers/exists")
    
    assert response.status_code == 400


def test_get_paper_metadata(client):
    """Test get paper metadata endpoint."""
    with patch('src.api.main.get_paper_manager') as mock_pm:
        mock_manager = Mock()
        mock_manager.get_paper_metadata.return_value = {
            "doc_id": "1234.5678",
            "title": "Test Paper",
            "abstract": "Test abstract",
            "categories": "cs.AI",
            "arxiv_url": "https://arxiv.org/abs/1234.5678",
            "pdf_url": "https://arxiv.org/pdf/1234.5678.pdf",
        }
        mock_pm.return_value = mock_manager
        
        response = client.get("/papers/1234.5678")
        
        assert response.status_code == 200
        data = response.json()
        assert data["doc_id"] == "1234.5678"
        assert data["title"] == "Test Paper"


def test_get_paper_metadata_not_found(client):
    """Test get paper metadata endpoint when paper not found."""
    with patch('src.api.main.get_paper_manager') as mock_pm:
        mock_manager = Mock()
        mock_manager.get_paper_metadata.return_value = None
        mock_pm.return_value = mock_manager
        
        response = client.get("/papers/nonexistent")
        
        assert response.status_code == 404


def test_conversations_list(client):
    """Test list conversations endpoint."""
    response = client.get("/conversations")
    
    assert response.status_code == 200
    data = response.json()
    assert "conversations" in data


def test_delete_conversation(client):
    """Test delete conversation endpoint."""
    # First create a conversation by asking a question
    with patch('src.api.main.get_conversation_manager') as mock_cm:
        mock_manager = Mock()
        mock_manager.delete_conversation.return_value = True
        mock_cm.return_value = mock_manager
        
        response = client.delete("/conversations/test-conv-123")
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "deleted"


def test_delete_conversation_not_found(client):
    """Test delete conversation endpoint when conversation not found."""
    with patch('src.api.main.get_conversation_manager') as mock_cm:
        mock_manager = Mock()
        mock_manager.delete_conversation.return_value = False
        mock_cm.return_value = mock_manager
        
        response = client.delete("/conversations/nonexistent")
        
        assert response.status_code == 404


def test_delete_all_conversations(client):
    """Test delete all conversations endpoint."""
    with patch('src.api.main.get_conversation_manager') as mock_cm:
        mock_manager = Mock()
        mock_manager.delete_all_conversations.return_value = 5
        mock_cm.return_value = mock_manager
        
        response = client.delete("/conversations")
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "deleted"
        assert data["count"] == 5

