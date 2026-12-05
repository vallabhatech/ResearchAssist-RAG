"""Offline regression tests for retrieval and answer boundaries."""
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.ingestion.chunker import chunk_documents
from src.rag.pipeline import RAGPipeline
from src.rag.qdrant_retriever import QdrantRetriever, RetrievedChunk


def test_chunking_empty_and_invalid_configuration():
    empty = pd.DataFrame(columns=['id', 'full_text'])
    assert list(chunk_documents(empty).columns) == [
        'doc_id', 'chunk_id', 'chunk_text', 'title', 'categories', 'abstract'
    ]
    with pytest.raises(ValueError):
        chunk_documents(empty, chunk_size=5, chunk_overlap=5)


def test_retrieval_failure_does_not_look_like_empty_results():
    client = Mock()
    client.query_points.side_effect = OSError('offline')
    embedder = Mock()
    embedder.embed_query.return_value = np.array([1., 0.])
    retriever = QdrantRetriever(client, 'papers', embedder)
    with pytest.raises(RuntimeError, match='Unable to retrieve'):
        retriever.retrieve('test')


def test_invalid_query_or_embedding():
    embedder = Mock()
    embedder.embed_query.return_value = np.array([0., 0.])
    retriever = QdrantRetriever(Mock(), 'papers', embedder)
    for query in ['', '  ', 'test']:
        with pytest.raises(ValueError):
            retriever.retrieve(query)


def test_citations_are_deduplicated_and_confined_to_exposed_context():
    first = RetrievedChunk('first', 0, 'a' * 16000, 'First', '', .9)
    second = RetrievedChunk('second', 0, 'b', 'Second', '', .8)
    retriever = Mock()
    retriever.retrieve.return_value = [first, second]
    generator = Mock()
    generator.generate_answer.return_value = 'Answer. [CITATIONS: first, first, second, fake]'
    result = RAGPipeline(retriever, generator).answer_question(' question ')
    assert result.answer == 'Answer.'
    assert [citation.doc_id for citation in result.citations] == ['first']
    assert len(generator.generate_answer.call_args.args[1]) == 1


def test_empty_search_skips_generation():
    retriever, generator = Mock(), Mock()
    retriever.retrieve.return_value = []
    result = RAGPipeline(retriever, generator).answer_question('question')
    assert not result.citations
    generator.generate_answer.assert_not_called()
