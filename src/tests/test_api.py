"""API contract tests with authenticated users and mocked storage."""
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from src.api.auth import get_user_id
from src.api.main import app
from src.api.qdrant_dependencies import get_paper_manager, get_rag_pipeline
from src.rag.pipeline import Citation, RAGResponse


@pytest.fixture
def services():
    pipeline = Mock()
    pipeline.generator.classify_question_intent.return_value = 'rag'
    pipeline.answer_question.return_value = RAGResponse(
        answer='An answer.', citations=[Citation('1234.5678', 'Paper', .95)]
    )
    papers = Mock()
    conversations = Mock()
    conversations.create_conversation.return_value = 'conversation-1'
    conversations.get_conversation_history.return_value = []
    conversations.list_conversations.return_value = []
    app.dependency_overrides[get_user_id] = lambda: 'user-1'
    app.dependency_overrides[get_rag_pipeline] = lambda: pipeline
    app.dependency_overrides[get_paper_manager] = lambda: papers
    with patch('src.api.main.get_conversation_manager', return_value=conversations):
        yield pipeline, papers, conversations
    app.dependency_overrides.clear()


@pytest.fixture
def client(services):
    return TestClient(app)


def test_health_and_api_info(client):
    assert client.get('/health').json() == {'status': 'ok'}
    assert 'endpoints' in client.get('/api').json()
    assert client.get('/', follow_redirects=False).headers['location'] == '/app'
    assert client.get('/app').status_code == 200


def test_authentication_required():
    with TestClient(app) as client:
        assert client.get('/conversations').status_code == 401


def test_ask_returns_citations_and_user_scope(client, services):
    pipeline, _, conversations = services
    response = client.post('/rag/ask', json={'question': 'What is ML?'})
    assert response.status_code == 200
    assert response.json()['citations'][0]['doc_id'] == '1234.5678'
    assert response.json()['conversation_id'] == 'conversation-1'
    assert pipeline.answer_question.call_args.kwargs['user_id'] == 'user-1'
    assert conversations.add_message.call_count == 2


@pytest.mark.parametrize('question', ['', '   ', 'x' * 10001])
def test_invalid_questions_rejected(client, services, question):
    assert client.post('/rag/ask', json={'question': question}).status_code == 422
    services[0].answer_question.assert_not_called()


def test_ask_reports_generation_failure(client, services):
    services[0].answer_question.side_effect = RuntimeError('offline')
    response = client.post('/rag/ask', json={'question': 'What is ML?'})
    assert response.status_code == 200
    assert 'error' in response.json()['answer'].lower()
    assert response.json()['citations'] == []


def test_ask_about_paper_passes_filter(client, services):
    response = client.post('/rag/ask_about_paper', json={'doc_id': '1234.5678', 'question': 'Explain'})
    assert response.status_code == 200
    assert services[0].answer_question.call_args.kwargs['doc_id_filter'] == '1234.5678'


def test_search_and_metadata(client, services):
    papers = services[1]
    papers.search_papers_by_title_doi.return_value = [{'doc_id': '1234.5678', 'title': 'Paper'}]
    papers.get_paper_metadata.return_value = {'doc_id': '1234.5678', 'title': 'Paper'}
    response = client.get('/search', params={'q': 'Paper'})
    assert response.status_code == 200 and response.json()['total'] == 1
    assert client.get('/papers/1234.5678').json()['title'] == 'Paper'
    papers.get_paper_metadata.return_value = None
    assert client.get('/papers/missing').status_code == 404


def test_paper_exists_validation(client, services):
    services[1].check_paper_exists.return_value = (True, '1234.5678', 'matched_by_doc_id')
    assert client.get('/papers/exists', params={'doc_id': '1234.5678'}).json()['exists']
    assert client.get('/papers/exists').status_code == 400


def test_conversations(client, services):
    conversations = services[2]
    assert client.get('/conversations').json() == {'conversations': []}
    conversations.delete_conversation.return_value = True
    assert client.delete('/conversations/c1').json()['status'] == 'deleted'
    conversations.delete_conversation.return_value = False
    assert client.delete('/conversations/c1').status_code == 404
    conversations.delete_all_conversations.return_value = 5
    assert client.delete('/conversations').json()['count'] == 5
