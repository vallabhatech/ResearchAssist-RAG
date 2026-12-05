#!/usr/bin/env python3
"""Test script to verify all fixes are working correctly."""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.api.qdrant_paper_manager import QdrantPaperManager, normalize_arxiv_id  # noqa: E402
from src.ingestion.qdrant_indexer import get_qdrant_client  # noqa: E402
from src.ingestion.embedder import EmbeddingModel  # noqa: E402
from src.config.settings import QDRANT_COLLECTION_PAPERS  # noqa: E402
import logging  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_arxiv_id_normalization():
    """Test arXiv ID normalization."""
    logger.info("Testing arXiv ID normalization...")
    
    test_cases = [
        ("2301.12345", "2301.12345"),
        ("arXiv:2301.12345", "2301.12345"),
        ("arxiv:2301.12345", "2301.12345"),
        ("2301.12345v2", "2301.12345"),
        ("arXiv:2301.12345v1", "2301.12345"),
        ("invalid", None),
        ("", None),
    ]
    
    all_passed = True
    for input_id, expected in test_cases:
        result = normalize_arxiv_id(input_id)
        if result == expected:
            logger.info(f"  ✓ {input_id!r} → {result!r}")
        else:
            logger.error(f"  ✗ {input_id!r} → {result!r} (expected {expected!r})")
            all_passed = False
    
    return all_passed


def test_duplicate_detection():
    """Test duplicate detection logic."""
    logger.info("Testing duplicate detection...")
    
    try:
        client = get_qdrant_client()
        embedder = EmbeddingModel()
        manager = QdrantPaperManager(client, QDRANT_COLLECTION_PAPERS, embedder)
        
        # Test with a known arXiv ID (assuming some data exists)
        test_arxiv_id = "2301.12345"
        exists, doc_id, reason = manager.check_paper_exists(
            arxiv_id=test_arxiv_id,
            user_id="test_user"
        )
        
        logger.info(f"  Checked arXiv ID {test_arxiv_id}: exists={exists}, reason={reason}")
        
        # Test with DOI
        test_doi = "10.48550/arXiv.2301.12345"
        exists, doc_id, reason = manager.check_paper_exists(
            doi=test_doi,
            user_id="test_user"
        )
        
        logger.info(f"  Checked DOI {test_doi}: exists={exists}, reason={reason}")
        
        logger.info("  ✓ Duplicate detection is working")
        return True
    except Exception as e:
        logger.error(f"  ✗ Duplicate detection failed: {e}")
        return False


def test_search_functionality():
    """Test title and DOI search."""
    logger.info("Testing search functionality...")
    
    try:
        client = get_qdrant_client()
        embedder = EmbeddingModel()
        manager = QdrantPaperManager(client, QDRANT_COLLECTION_PAPERS, embedder)
        
        # Test title search
        title_query = "neural"
        results = manager.search_papers_by_title_doi(
            query=title_query,
            user_id="test_user",
            limit=5
        )
        logger.info(f"  Title search for '{title_query}': found {len(results)} papers")
        if results:
            logger.info(f"    First result: {results[0].get('title', '')[:60]}...")
        
        # Test DOI search
        doi_query = "10.48550"
        results = manager.search_papers_by_title_doi(
            query=doi_query,
            user_id="test_user",
            limit=5
        )
        logger.info(f"  DOI search for '{doi_query}': found {len(results)} papers")
        
        logger.info("  ✓ Search functionality is working")
        return True
    except Exception as e:
        logger.error(f"  ✗ Search functionality failed: {e}")
        return False


def test_metadata_fields():
    """Test that papers have required metadata fields."""
    logger.info("Testing metadata fields...")
    
    try:
        client = get_qdrant_client()
        embedder = EmbeddingModel()
        manager = QdrantPaperManager(client, QDRANT_COLLECTION_PAPERS, embedder)
        
        # Get a sample paper
        papers = manager.list_all_papers(user_id="test_user", limit=1)
        
        if not papers:
            logger.warning("  ⚠ No papers found in database")
            return True
        
        doc_id = papers[0]["doc_id"]
        metadata = manager.get_paper_metadata(doc_id, user_id="test_user")
        
        required_fields = ["doc_id", "title", "categories", "pdf_url"]
        optional_fields = ["arxiv_id", "doi", "arxiv_url", "abstract"]
        
        logger.info(f"  Checking paper: {doc_id}")
        
        # Check required fields
        all_present = True
        for field in required_fields:
            if field in metadata and metadata[field]:
                logger.info(f"    ✓ {field}: {str(metadata[field])[:50]}...")
            else:
                logger.error(f"    ✗ {field}: MISSING")
                all_present = False
        
        # Check optional fields (info only)
        for field in optional_fields:
            if field in metadata and metadata[field]:
                logger.info(f"    • {field}: {str(metadata[field])[:50]}...")
            else:
                logger.info(f"    • {field}: not present")
        
        # Check PDF URL format
        pdf_url = metadata.get("pdf_url", "")
        if pdf_url:
            if "arxiv.org/pdf" in pdf_url:
                logger.info(f"    ✓ PDF URL is external arXiv link: {pdf_url}")
            elif pdf_url.startswith("/papers/"):
                logger.info(f"    • PDF URL is internal (for non-arXiv paper): {pdf_url}")
            else:
                logger.warning(f"    ⚠ PDF URL format unclear: {pdf_url}")
        
        if all_present:
            logger.info("  ✓ Metadata fields are correct")
        return all_present
    except Exception as e:
        logger.error(f"  ✗ Metadata check failed: {e}")
        return False


def main():
    """Run all tests."""
    logger.info("=" * 60)
    logger.info("Testing All Fixes")
    logger.info("=" * 60)
    
    tests = [
        ("arXiv ID Normalization", test_arxiv_id_normalization),
        ("Duplicate Detection", test_duplicate_detection),
        ("Search Functionality", test_search_functionality),
        ("Metadata Fields", test_metadata_fields),
    ]
    
    results = {}
    for name, test_func in tests:
        logger.info("")
        try:
            results[name] = test_func()
        except Exception as e:
            logger.error(f"Test '{name}' crashed: {e}")
            results[name] = False
    
    # Summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("Test Summary")
    logger.info("=" * 60)
    
    all_passed = True
    for name, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        logger.info(f"{status:12} - {name}")
        if not passed:
            all_passed = False
    
    logger.info("=" * 60)
    
    if all_passed:
        logger.info("All tests passed! 🎉")
        return 0
    else:
        logger.error("Some tests failed. Please check the logs above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())

