"""Exercise filtering through Qdrant's in-memory engine without external services."""
from unittest.mock import Mock

import numpy as np
from qdrant_client import QdrantClient, models

from src.rag.pipeline import RAGPipeline
from src.rag.qdrant_retriever import QdrantRetriever


def test_user_isolation_and_citations_with_in_memory_qdrant():
    client = QdrantClient(':memory:')
    client.create_collection('papers', vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    points = []
    for point_id, doc_id, owner in [(1, 'public', None), (2, 'alice-paper', 'alice'), (3, 'bob-paper', 'bob')]:
        payload = {'doc_id': doc_id, 'chunk_id': 0, 'chunk_text': doc_id,
                   'title': doc_id, 'categories': '', 'is_user_uploaded': owner is not None}
        if owner:
            payload['user_id'] = owner
        points.append(models.PointStruct(id=point_id, vector=[1., 0.], payload=payload))
    client.upsert('papers', points=points, wait=True)
    embedder = Mock()
    embedder.embed_query.return_value = np.array([1., 0.])
    retriever = QdrantRetriever(client, 'papers', embedder)
    assert {c.doc_id for c in retriever.retrieve('query', user_id='alice')} == {'public', 'alice-paper'}
    assert {c.doc_id for c in retriever.retrieve('query')} == {'public'}
    assert {c.doc_id for c in retriever.retrieve('query', user_id='alice', include_user_uploads=False)} == {'alice-paper'}
    generator = Mock()
    generator.generate_answer.return_value = 'Result [CITATIONS: alice-paper, bob-paper]'
    response = RAGPipeline(retriever, generator).answer_question('query', user_id='alice')
    assert [c.doc_id for c in response.citations] == ['alice-paper']
    client.close()
