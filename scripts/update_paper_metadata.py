#!/usr/bin/env python3
"""Script to update existing papers in Qdrant with arxiv_id and doi fields."""
import os
import sys
import re
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from qdrant_client import QdrantClient
from src.config.settings import QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION_PAPERS
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# arXiv ID pattern for normalization
ARXIV_ID_PATTERN = re.compile(r"^(?:arxiv:)?(\d{4}\.\d{4,5})(?:v\d+)?$", re.IGNORECASE)


def normalize_arxiv_id(arxiv_id: str) -> str | None:
    """Return canonical arXiv ID without prefix/version."""
    if not arxiv_id:
        return None
    match = ARXIV_ID_PATTERN.match(arxiv_id.strip())
    if not match:
        return None
    return match.group(1)


def update_metadata():
    """Update existing papers with arxiv_id and doi fields."""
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
    
    logger.info(f"Updating metadata for papers in collection '{collection_name}'...")
    
    # Scroll through all points
    offset = None
    total_updated = 0
    batch_size = 100
    
    while True:
        # Get points
        result = client.scroll(
            collection_name=collection_name,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        
        points, next_offset = result
        
        if not points:
            break
        
        # Process each point
        updates = []
        for point in points:
            payload = point.payload or {}
            doc_id = payload.get("doc_id")
            
            if not doc_id:
                continue
            
            # Check if already has arxiv_id and doi
            has_arxiv_id = "arxiv_id" in payload and payload["arxiv_id"]
            has_doi = "doi" in payload and payload["doi"]
            
            if has_arxiv_id and has_doi:
                # Already updated
                continue
            
            # Try to extract arxiv_id from doc_id
            arxiv_id = normalize_arxiv_id(doc_id)
            
            if arxiv_id:
                # Prepare update
                new_payload = dict(payload)
                
                if not has_arxiv_id:
                    new_payload["arxiv_id"] = arxiv_id
                
                if not has_doi:
                    new_payload["doi"] = f"10.48550/arXiv.{arxiv_id}"
                
                updates.append({
                    "id": point.id,
                    "payload": new_payload,
                })
        
        # Apply updates in batch
        if updates:
            from qdrant_client.http.models import PointStruct
            
            # Use set_payload for efficient updates
            for update in updates:
                client.set_payload(
                    collection_name=collection_name,
                    payload=update["payload"],
                    points=[update["id"]],
                )
            
            total_updated += len(updates)
            logger.info(f"Updated {len(updates)} points (total: {total_updated})")
        
        # Move to next batch
        if next_offset is None:
            break
        offset = next_offset
    
    logger.info(f"Successfully updated {total_updated} points with arxiv_id and doi fields")
    return True


if __name__ == "__main__":
    success = update_metadata()
    sys.exit(0 if success else 1)

