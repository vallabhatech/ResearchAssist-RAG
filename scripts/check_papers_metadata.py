#!/usr/bin/env python3
"""Check which papers are missing metadata (arxiv_id, doi)."""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from qdrant_client import QdrantClient  # noqa: E402
from src.config.settings import QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION_PAPERS  # noqa: E402
import logging  # noqa: E402
import re  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# arXiv ID pattern
ARXIV_ID_PATTERN = re.compile(r"^(?:arxiv:)?(\d{4}\.\d{4,5})(?:v\d+)?$", re.IGNORECASE)


def normalize_arxiv_id(arxiv_id: str) -> str | None:
    """Return canonical arXiv ID without prefix/version."""
    if not arxiv_id:
        return None
    match = ARXIV_ID_PATTERN.match(arxiv_id.strip())
    if not match:
        return None
    return match.group(1)


def check_metadata():
    """Check papers for missing metadata."""
    # Initialize Qdrant client
    client_kwargs = {"url": QDRANT_URL}
    if QDRANT_API_KEY:
        client_kwargs["api_key"] = QDRANT_API_KEY
    
    client = QdrantClient(**client_kwargs)
    
    collection_name = QDRANT_COLLECTION_PAPERS
    
    logger.info(f"Checking papers in collection '{collection_name}'...")
    
    # Scroll through all points
    offset = None
    papers_by_doc_id = {}
    
    while True:
        result = client.scroll(
            collection_name=collection_name,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        
        points, next_offset = result
        
        if not points:
            break
        
        for point in points:
            payload = point.payload or {}
            doc_id = payload.get("doc_id")
            
            if not doc_id:
                continue
            
            # Collect unique papers
            if doc_id not in papers_by_doc_id:
                papers_by_doc_id[doc_id] = {
                    "doc_id": doc_id,
                    "title": payload.get("title", ""),
                    "arxiv_id": payload.get("arxiv_id"),
                    "doi": payload.get("doi"),
                    "is_user_uploaded": payload.get("is_user_uploaded", False),
                }
        
        if next_offset is None:
            break
        offset = next_offset
    
    logger.info(f"Found {len(papers_by_doc_id)} unique papers")
    
    # Analyze papers
    total = len(papers_by_doc_id)
    has_arxiv_id = 0
    has_doi = 0
    missing_both = 0
    doc_id_is_arxiv = 0
    
    missing_papers = []
    
    for doc_id, paper in papers_by_doc_id.items():
        has_arxiv = bool(paper["arxiv_id"])
        has_doi_field = bool(paper["doi"])
        doc_id_arxiv = normalize_arxiv_id(doc_id) is not None
        
        if has_arxiv:
            has_arxiv_id += 1
        if has_doi_field:
            has_doi += 1
        if doc_id_arxiv:
            doc_id_is_arxiv += 1
        
        if not has_arxiv and not has_doi_field and not doc_id_arxiv:
            missing_both += 1
            missing_papers.append(paper)
    
    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("Metadata Summary")
    logger.info("=" * 60)
    logger.info(f"Total papers: {total}")
    logger.info(f"Papers with arxiv_id field: {has_arxiv_id} ({has_arxiv_id/total*100:.1f}%)")
    logger.info(f"Papers with doi field: {has_doi} ({has_doi/total*100:.1f}%)")
    logger.info(f"Papers with arXiv doc_id: {doc_id_is_arxiv} ({doc_id_is_arxiv/total*100:.1f}%)")
    logger.info(f"Papers missing ALL identifiers: {missing_both} ({missing_both/total*100:.1f}%)")
    logger.info("=" * 60)
    
    if missing_papers:
        logger.warning(f"\n⚠️  Found {len(missing_papers)} papers without proper metadata:")
        for i, paper in enumerate(missing_papers[:10], 1):  # Show first 10
            logger.warning(f"  {i}. doc_id: {paper['doc_id']}")
            logger.warning(f"     title: {paper['title'][:60]}...")
            logger.warning(f"     is_user_uploaded: {paper['is_user_uploaded']}")
        
        if len(missing_papers) > 10:
            logger.warning(f"  ... and {len(missing_papers) - 10} more")
    else:
        logger.info("✅ All papers have proper metadata!")
    
    return missing_both == 0


if __name__ == "__main__":
    success = check_metadata()
    sys.exit(0 if success else 1)

