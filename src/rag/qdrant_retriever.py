"""Qdrant vector retrieval logic."""
import numpy as np
from dataclasses import dataclass
from typing import List, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import PayloadSchemaType

from src.ingestion.embedder import EmbeddingModel
from src.config.settings import QDRANT_COLLECTION_PAPERS
import logging

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """Represents a retrieved chunk with metadata."""
    doc_id: str
    chunk_id: int
    text: str
    title: str
    categories: str
    score: float


class QdrantRetriever:
    """Retriever for vector similarity search using Qdrant."""
    
    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        embedding_model: EmbeddingModel,
    ):
        """
        Initialize the Qdrant retriever.
        
        Args:
            client: Qdrant client instance.
            collection_name: Name of the Qdrant collection.
            embedding_model: Embedding model for query encoding.
        """
        self.client = client
        self.collection_name = collection_name
        self.embedding_model = embedding_model
    
    def retrieve(
        self,
        query: str,
        k: int = 5,
        user_id: Optional[str] = None,
        doc_id_filter: Optional[str] = None,
        include_user_uploads: bool = True,
    ) -> List[RetrievedChunk]:
        """
        Retrieve top-k most similar chunks for a query.
        
        Args:
            query: Query text.
            k: Number of chunks to retrieve.
            user_id: Optional user ID to filter user-specific papers.
            doc_id_filter: Optional doc_id to restrict to a single paper.
            include_user_uploads: Whether to include user-uploaded papers.
            
        Returns:
            List of RetrievedChunk objects, sorted by similarity (highest first).
        """
        # Embed query
        query_embedding = self.embedding_model.embed_query(query)
        query_embedding = query_embedding.astype(np.float32)
        
        # Normalize embedding
        norm = np.linalg.norm(query_embedding)
        if norm > 0:
            query_embedding = query_embedding / norm
        
        # Build filter conditions
        filter_conditions = []
        
        # Filter by doc_id if specified
        if doc_id_filter:
            filter_conditions.append(
                models.FieldCondition(
                    key="doc_id",
                    match=models.MatchValue(value=doc_id_filter),
                )
            )
        
        # Filter for user-specific papers if user_id provided
        if user_id and include_user_uploads:
            # Include both shared arXiv papers and user's uploaded papers
            filter_conditions.append(
                models.Filter(
                    should=[
                        models.FieldCondition(
                            key="is_user_uploaded",
                            match=models.MatchValue(value=False),
                        ),
                        models.Filter(
                            must=[
                                models.FieldCondition(
                                    key="is_user_uploaded",
                                    match=models.MatchValue(value=True),
                                ),
                                models.FieldCondition(
                                    key="user_id",
                                    match=models.MatchValue(value=user_id),
                                ),
                            ]
                        ),
                    ]
                )
            )
        elif user_id and not include_user_uploads:
            # Only user's uploaded papers
            filter_conditions.append(
                models.Filter(
                    must=[
                        models.FieldCondition(
                            key="is_user_uploaded",
                            match=models.MatchValue(value=True),
                        ),
                        models.FieldCondition(
                            key="user_id",
                            match=models.MatchValue(value=user_id),
                        ),
                    ]
                )
            )
        else:
            # No user_id: only shared arXiv papers
            filter_conditions.append(
                models.FieldCondition(
                    key="is_user_uploaded",
                    match=models.MatchValue(value=False),
                )
            )
        
        # Ensure required payload index on is_user_uploaded exists (idempotent)
        try:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="is_user_uploaded",
                field_schema=PayloadSchemaType.BOOL,
            )
            logger.info(
                f"Ensured payload index on 'is_user_uploaded' for {self.collection_name}"
            )
        except Exception as index_err:
            # Index may already exist or server may not support payload indexes
            logger.warning(
                f"Could not ensure payload index on 'is_user_uploaded': {index_err}"
            )
        
        # Build final filter
        query_filter = None
        if filter_conditions:
            if len(filter_conditions) == 1:
                # Wrap single condition into a Filter for query_points API
                if isinstance(filter_conditions[0], models.Filter):
                    query_filter = filter_conditions[0]
                else:
                    query_filter = models.Filter(must=[filter_conditions[0]])
            else:
                query_filter = models.Filter(must=filter_conditions)
        
        # Search in Qdrant using query_points (compatible with current qdrant-client)
        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_embedding.tolist(),
                query_filter=query_filter,
                limit=k,
                with_payload=True,
                with_vectors=False,
                score_threshold=0.0,
            )
            # response may be a wrapper with .points or already a list
            search_results = getattr(response, "points", response)
        except Exception as e:
            logger.error(f"Error searching Qdrant: {e}")
            return []
        
        # Build RetrievedChunk objects
        retrieved_chunks = []
        for result in search_results:
            payload = result.payload
            retrieved_chunks.append(
                RetrievedChunk(
                    doc_id=payload.get("doc_id", ""),
                    chunk_id=int(payload.get("chunk_id", 0)),
                    text=payload.get("chunk_text", ""),
                    title=payload.get("title", ""),
                    categories=payload.get("categories", ""),
                    score=float(result.score),
                )
            )
        
        return retrieved_chunks

