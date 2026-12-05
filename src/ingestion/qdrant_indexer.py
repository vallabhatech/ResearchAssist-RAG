"""Qdrant vector index building and management."""
import numpy as np
import pandas as pd
from typing import Optional
import logging
import hashlib
import re
from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.http.models import Distance, VectorParams, PointStruct

from src.config.settings import (
    QDRANT_URL,
    QDRANT_API_KEY,
    QDRANT_COLLECTION_PAPERS,
    QDRANT_TIMEOUT,
)

logger = logging.getLogger(__name__)

# arXiv ID pattern for normalization
ARXIV_ID_PATTERN = re.compile(r"^(?:arxiv:)?(\d{4}\.\d{4,5})(?:v\d+)?$", re.IGNORECASE)


def normalize_arxiv_id(arxiv_id: Optional[str]) -> Optional[str]:
    """Return canonical arXiv ID without prefix/version (e.g., 'arXiv:2401.01234v2' -> '2401.01234')."""
    if not arxiv_id:
        return None
    match = ARXIV_ID_PATTERN.match(arxiv_id.strip())
    if not match:
        return None
    return match.group(1)


def get_qdrant_client() -> QdrantClient:
    """Get Qdrant client instance."""
    # Use configurable timeout so large ingestions don't fail with read timeouts.
    # Falls back to a sensible default via settings if env var is not set.
    client_kwargs = {"url": QDRANT_URL, "timeout": QDRANT_TIMEOUT}
    if QDRANT_API_KEY:
        client_kwargs["api_key"] = QDRANT_API_KEY
    
    return QdrantClient(**client_kwargs)


def ensure_collection_exists(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
) -> None:
    """
    Ensure Qdrant collection exists, create if it doesn't.
    
    Args:
        client: Qdrant client.
        collection_name: Name of the collection.
        vector_size: Dimension of vectors.
    """
    try:
        # Check if collection exists, create it if needed
        collections = client.get_collections().collections
        collection_names = [c.name for c in collections]
        
        if collection_name not in collection_names:
            logger.info(f"Creating Qdrant collection: {collection_name}")
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE,
                ),
            )
            logger.info(f"Collection {collection_name} created successfully")
        else:
            logger.info(f"Collection {collection_name} already exists")

        # Always ensure payload indexes for filtering
        try:
            from qdrant_client.http.models import PayloadSchemaType

            # Index on doc_id (keyword) - needed for filtering by paper ID
            client.create_payload_index(
                collection_name=collection_name,
                field_name="doc_id",
                field_schema=PayloadSchemaType.KEYWORD,
            )
            logger.info(f"Ensured payload index on 'doc_id' for {collection_name}")

            # Index on user_id (keyword)
            client.create_payload_index(
                collection_name=collection_name,
                field_name="user_id",
                field_schema=PayloadSchemaType.KEYWORD,
            )
            logger.info(f"Ensured payload index on 'user_id' for {collection_name}")

            # Index on is_user_uploaded (boolean)
            client.create_payload_index(
                collection_name=collection_name,
                field_name="is_user_uploaded",
                field_schema=PayloadSchemaType.BOOL,
            )
            logger.info(
                f"Ensured payload index on 'is_user_uploaded' for {collection_name}"
            )
        except Exception as index_err:
            # If index already exists or server doesn't support it, just log and continue
            logger.warning(f"Could not ensure payload indexes: {index_err}")
    except Exception as e:
        logger.error(f"Error ensuring collection exists: {e}")
        raise


def build_qdrant_index(
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
    collection_name: str = QDRANT_COLLECTION_PAPERS,
    user_id: Optional[str] = None,
) -> None:
    """
    Build a Qdrant index from embeddings and metadata.
    
    Args:
        embeddings: Numpy array of shape (n_chunks, embedding_dim) with normalized embeddings.
        metadata: DataFrame with columns: doc_id, chunk_id, chunk_text, title, categories.
        collection_name: Name of the Qdrant collection.
        user_id: Optional user ID for user-specific papers (None for shared arXiv papers).
    """
    if embeddings.ndim != 2 or not embeddings.shape[0] or not embeddings.shape[1]:
        raise ValueError("embeddings must be a nonempty two-dimensional array")
    if not np.isfinite(embeddings).all():
        raise ValueError("embeddings must be finite")
    n_chunks, embedding_dim = embeddings.shape
    
    if len(metadata) != n_chunks:
        raise ValueError(
            f"Metadata length ({len(metadata)}) doesn't match embeddings shape ({n_chunks})"
        )
    
    logger.info(f"Building Qdrant index for {n_chunks} chunks with dimension {embedding_dim}")
    
    # Get Qdrant client
    client = get_qdrant_client()
    
    # Ensure collection exists
    ensure_collection_exists(client, collection_name, embedding_dim)
    
    # Prepare points for batch upload
    points = []
    batch_size = 100
    
    for idx, (embedding, row) in enumerate(zip(embeddings, metadata.itertuples())):
        # Create point ID (unique identifier) - Qdrant requires integer or UUID
        # Use hash to convert string to integer while maintaining uniqueness
        point_id_str = (f"{row.doc_id}_{row.chunk_id}_{user_id}" if user_id
                        else f"{row.doc_id}_{row.chunk_id}")
        point_id = int(hashlib.md5(point_id_str.encode()).hexdigest(), 16) % (2**63)
        
        # Prepare payload (metadata)
        payload = {
            "doc_id": row.doc_id,
            "chunk_id": int(row.chunk_id),
            "chunk_text": str(row.chunk_text),
            "title": str(row.title),
            "categories": str(row.categories),
        }
        
        # Extract and store arXiv ID and DOI for pre-loaded papers
        # This ensures parity with newly uploaded papers
        doc_id = str(row.doc_id)
        arxiv_id = normalize_arxiv_id(doc_id)
        if arxiv_id:
            payload["arxiv_id"] = arxiv_id
            # Derive canonical DOI for arXiv papers
            payload["doi"] = f"10.48550/arXiv.{arxiv_id}"
        
        # Store abstract if available in metadata
        if hasattr(row, 'abstract') and row.abstract and str(row.abstract).strip():
            payload["abstract"] = str(row.abstract).strip()
        
        # Add user_id if provided (for user-specific papers)
        if user_id:
            payload["user_id"] = user_id
            payload["is_user_uploaded"] = True
        else:
            payload["is_user_uploaded"] = False
        
        # Convert embedding to list
        vector = embedding.tolist()
        
        points.append(
            PointStruct(
                id=point_id,
                vector=vector,
                payload=payload,
            )
        )
        
        # Upload in batches
        if len(points) >= batch_size:
            client.upsert(
                collection_name=collection_name,
                points=points,
            )
            logger.info(f"Uploaded {len(points)} points to Qdrant")
            points = []
    
    # Upload remaining points
    if points:
        client.upsert(
            collection_name=collection_name,
            points=points,
        )
        logger.info(f"Uploaded {len(points)} remaining points to Qdrant")
    
    logger.info(f"Qdrant index built successfully with {n_chunks} vectors in collection {collection_name}")


def delete_user_papers(
    client: QdrantClient,
    collection_name: str,
    user_id: str,
) -> int:
    """
    Delete all papers uploaded by a specific user.
    
    Args:
        client: Qdrant client.
        collection_name: Name of the collection.
        user_id: User ID.
        
    Returns:
        Number of points deleted.
    """
    try:
        # Delete points with user_id filter
        result = client.delete(
            collection_name=collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="user_id",
                            match=models.MatchValue(value=user_id),
                        ),
                        models.FieldCondition(
                            key="is_user_uploaded",
                            match=models.MatchValue(value=True),
                        ),
                    ]
                )
            ),
        )
        logger.info(f"Deleted user papers for user {user_id}")
        return result.operation_id if hasattr(result, 'operation_id') else 0
    except Exception as e:
        logger.error(f"Error deleting user papers: {e}")
        raise

