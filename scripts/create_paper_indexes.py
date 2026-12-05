#!/usr/bin/env python3
"""Script to create payload indexes on the papers collection in Qdrant."""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from qdrant_client import QdrantClient  # noqa: E402
from qdrant_client.http.models import PayloadSchemaType  # noqa: E402
from src.config.settings import QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION_PAPERS  # noqa: E402
import logging  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_indexes():
    """Create payload indexes on the papers collection."""
    # Initialize Qdrant client
    client_kwargs = {"url": QDRANT_URL}
    if QDRANT_API_KEY:
        client_kwargs["api_key"] = QDRANT_API_KEY
    
    client = QdrantClient(**client_kwargs)
    
    collection_name = QDRANT_COLLECTION_PAPERS
    
    # Check if collection exists
    collections = client.get_collections().collections
    collection_names = [c.name for c in collections]
    
    if collection_name not in collection_names:
        logger.error(f"Collection '{collection_name}' does not exist!")
        return False
    
    logger.info(f"Creating payload indexes on collection '{collection_name}'...")
    
    indexes_to_create = [
        ("doc_id", PayloadSchemaType.KEYWORD),
        ("user_id", PayloadSchemaType.KEYWORD),
        ("is_user_uploaded", PayloadSchemaType.BOOL),
    ]
    
    success_count = 0
    for field_name, schema_type in indexes_to_create:
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=schema_type,
            )
            logger.info(f"✓ Created index on '{field_name}' ({schema_type})")
            success_count += 1
        except Exception as e:
            if "already exists" in str(e).lower() or "duplicate" in str(e).lower():
                logger.info(f"→ Index on '{field_name}' already exists")
                success_count += 1
            else:
                logger.warning(f"✗ Failed to create index on '{field_name}': {e}")
    
    logger.info(f"\nCompleted: {success_count}/{len(indexes_to_create)} indexes created/verified")
    return success_count == len(indexes_to_create)


if __name__ == "__main__":
    try:
        success = create_indexes()
        sys.exit(0 if success else 1)
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        sys.exit(1)

