"""Qdrant-based paper management for uploading and checking papers with user isolation."""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List
import logging
import uuid
import hashlib
import requests
import re
from io import BytesIO

from src.config.settings import (
    QDRANT_COLLECTION_PAPERS,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_BATCH_SIZE,
)
from src.ingestion.chunker import chunk_documents
from src.ingestion.embedder import EmbeddingModel
from src.ingestion.qdrant_indexer import (
    get_qdrant_client,
    build_qdrant_index,
    ensure_collection_exists,
)
from qdrant_client import QdrantClient
from qdrant_client.http import models

logger = logging.getLogger(__name__)

# Try to import PDF processing libraries
try:
    import PyPDF2
    PDF_AVAILABLE = True
    PDF_LIB = "PyPDF2"
except ImportError:
    try:
        import pdfplumber
        PDF_AVAILABLE = True
        PDF_LIB = "pdfplumber"
    except ImportError:
        PDF_AVAILABLE = False
        PDF_LIB = None
        logger.warning("PDF processing libraries not available. Install PyPDF2 or pdfplumber for PDF upload support.")


ARXIV_ID_PATTERN = re.compile(r"^(?:arxiv:)?(\d{4}\.\d{4,5})(?:v\d+)?$", re.IGNORECASE)


def normalize_arxiv_id(arxiv_id: Optional[str]) -> Optional[str]:
    """Return canonical arXiv ID without prefix/version (e.g., 'arXiv:2401.01234v2' -> '2401.01234')."""
    if not arxiv_id:
        return None
    match = ARXIV_ID_PATTERN.match(arxiv_id.strip())
    if not match:
        return None
    return match.group(1)


class QdrantPaperManager:
    """Manages paper uploads and existence checks using Qdrant with user isolation."""
    
    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        embedder: EmbeddingModel,
    ):
        """
        Initialize paper manager.
        
        Args:
            client: Qdrant client.
            collection_name: Qdrant collection name.
            embedder: Embedding model.
        """
        self.client = client
        self.collection_name = collection_name
        self.embedder = embedder
    
    def check_paper_exists(
        self,
        doc_id: Optional[str] = None,
        doi: Optional[str] = None,
        title: Optional[str] = None,
        user_id: Optional[str] = None,
        arxiv_id: Optional[str] = None,
    ) -> Tuple[bool, Optional[str], str]:
        """
        Check if a paper already exists in the database.
        Checks across ALL papers (preloaded + uploaded) to prevent duplicates.
        
        Args:
            doc_id: Document ID (e.g., arxiv ID).
            doi: DOI.
            title: Title (for fuzzy matching).
            user_id: Optional user ID (for logging).
            arxiv_id: arXiv ID (optional, for better matching).
            
        Returns:
            Tuple of (exists: bool, matched_doc_id: Optional[str], reason: str).
        """
        # Normalize DOI for comparison
        def normalize_doi(doi_str: str) -> str:
            """Normalize DOI string for comparison."""
            if not doi_str:
                return ""
            normalized = doi_str.lower().replace(" ", "").replace("\n", "").replace("\t", "")
            if normalized.startswith("doi:"):
                normalized = normalized[4:]
            elif normalized.startswith("doi/"):
                normalized = normalized[4:]
            # Remove https://doi.org/ prefix
            if normalized.startswith("https://doi.org/"):
                normalized = normalized[16:]
            elif normalized.startswith("http://doi.org/"):
                normalized = normalized[15:]
            normalized = normalized.rstrip("/.")
            return normalized
        
        # Build filter to check ALL papers (both preloaded and uploaded)
        # We want to check across the entire database, not just user-specific
        filter_conditions = []
        
        # Always include both shared and user-specific papers for duplicate checking
        filter_conditions.append(
            models.Filter(
                should=[
                    models.FieldCondition(
                        key="is_user_uploaded",
                        match=models.MatchValue(value=False),
                    ),
                # Include all user-uploaded papers (not just current user's)
                            models.FieldCondition(
                                key="is_user_uploaded",
                                match=models.MatchValue(value=True),
                    ),
                ]
            )
        )
        
        query_filter = models.Filter(must=filter_conditions) if filter_conditions else None
        
        # Search for matching papers
        try:
            # Use scroll to find matching documents - get more results to check DOI/title
            results = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=1000,  # Check more papers for DOI/title matching
            )
            
            # Collect unique papers by doc_id
            seen_doc_ids = set()
            papers_by_doc_id = {}
            
            for point in results[0]:
                payload = point.payload
                doc_id_from_payload = payload.get("doc_id")
                if not doc_id_from_payload or doc_id_from_payload in seen_doc_ids:
                    continue
                seen_doc_ids.add(doc_id_from_payload)
                papers_by_doc_id[doc_id_from_payload] = payload
            
            # Normalize arXiv ID for comparison
            normalized_arxiv_id = normalize_arxiv_id(arxiv_id) if arxiv_id else None
            normalized_doc_id = normalize_arxiv_id(doc_id) if doc_id else None
            
            # Check by doc_id first (most reliable)
            if doc_id:
                if doc_id in papers_by_doc_id:
                    return True, doc_id, "matched_by_doc_id"
                # Also check normalized arXiv ID against doc_id
                if normalized_doc_id:
                    for paper_doc_id in papers_by_doc_id.keys():
                        if normalize_arxiv_id(paper_doc_id) == normalized_doc_id:
                            return True, paper_doc_id, "matched_by_doc_id"
            
            # Check by arXiv ID (normalized)
            if normalized_arxiv_id:
                for paper_doc_id, payload in papers_by_doc_id.items():
                    # Check against stored arxiv_id field
                    paper_arxiv = payload.get("arxiv_id")
                    if paper_arxiv and normalize_arxiv_id(paper_arxiv) == normalized_arxiv_id:
                        return True, paper_doc_id, "matched_by_arxiv_id"
                    # Check against doc_id (in case it's an arXiv ID)
                    if normalize_arxiv_id(paper_doc_id) == normalized_arxiv_id:
                        return True, paper_doc_id, "matched_by_arxiv_id"
            
            # Check by DOI (normalized)
            if doi:
                doi_normalized = normalize_doi(doi)
                for paper_doc_id, payload in papers_by_doc_id.items():
                    paper_doi = payload.get("doi")
                    if paper_doi:
                        paper_doi_normalized = normalize_doi(paper_doi)
                        if paper_doi_normalized and paper_doi_normalized == doi_normalized:
                            return True, paper_doc_id, "matched_by_doi"
            
            # Check by title (normalized, case-insensitive)
            if title:
                title_normalized = title.lower().strip()
                for paper_doc_id, payload in papers_by_doc_id.items():
                    paper_title = payload.get("title", "")
                    if paper_title:
                        paper_title_normalized = paper_title.lower().strip()
                        # Exact match or very close match
                        if (paper_title_normalized == title_normalized or
                            (len(title_normalized) > 20 and 
                             (title_normalized in paper_title_normalized or 
                              paper_title_normalized in title_normalized))):
                            return True, paper_doc_id, "matched_by_title"
        except Exception as e:
            logger.error(f"Error checking paper existence: {e}")
        
        return False, None, "not_found"
    
    def extract_text_from_pdf(self, pdf_bytes: bytes) -> str:
        """Extract text from PDF bytes."""
        if not PDF_AVAILABLE:
            raise ValueError("PDF processing library not available. Install PyPDF2 or pdfplumber.")
        
        try:
            if PDF_LIB == "pdfplumber":
                import pdfplumber
                text_parts = []
                with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
                    for page in pdf.pages:
                        text = page.extract_text()
                        if text:
                            text_parts.append(text)
                return "\n\n".join(text_parts)
            else:
                pdf_file = BytesIO(pdf_bytes)
                pdf_reader = PyPDF2.PdfReader(pdf_file)
                text_parts = []
                for page in pdf_reader.pages:
                    text = page.extract_text()
                    if text:
                        text_parts.append(text)
                return "\n\n".join(text_parts)
        except Exception as e:
            logger.error(f"Error extracting text from PDF: {e}")
            raise ValueError(f"Failed to extract text from PDF: {str(e)}")
    
    def download_pdf_from_url(self, url: str) -> bytes:
        """Download PDF from URL."""
        try:
            response = requests.get(url, timeout=30, allow_redirects=True)
            response.raise_for_status()
            content_type = response.headers.get("content-type", "").lower()
            if "pdf" not in content_type and not url.lower().endswith(".pdf"):
                logger.warning(f"URL may not be a PDF: {content_type}")
            return response.content
        except Exception as e:
            logger.error(f"Error downloading PDF from {url}: {e}")
            raise ValueError(f"Failed to download PDF from URL: {str(e)}")
    
    def process_arxiv_id(self, arxiv_id: str) -> Tuple[str, bytes]:
        """Process arXiv ID to get PDF."""
        arxiv_id = arxiv_id.strip().replace("arxiv:", "").replace("arXiv:", "")
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        logger.info(f"Downloading PDF for arXiv ID {arxiv_id} from {pdf_url}")
        pdf_bytes = self.download_pdf_from_url(pdf_url)
        return arxiv_id, pdf_bytes
    
    def add_paper(
        self,
        user_id: str,
        doc_id: str,
        title: str,
        full_text: str,
        categories: Optional[str] = None,
        abstract: Optional[str] = None,
        doi: Optional[str] = None,
        authors: Optional[str] = None,
        arxiv_id: Optional[str] = None,
    ) -> str:
        """
        Add a new paper to Qdrant (user-specific).
        
        Args:
            user_id: User ID.
            doc_id: Document ID.
            title: Paper title.
            full_text: Full text of the paper.
            categories: Categories (optional).
            abstract: Abstract (optional).
            doi: DOI (optional).
            authors: Authors (optional).
            
        Returns:
            doc_id.
        """
        # Check if already exists for this user
        exists, existing_id, _ = self.check_paper_exists(
            doc_id=doc_id,
            title=title,
            user_id=user_id,
        )
        if exists:
            raise ValueError(f"Paper already exists with doc_id: {existing_id}")
        
        logger.info(f"Adding paper for user {user_id}: {title} (doc_id: {doc_id})")
        
        # Create DataFrame for chunking
        paper_df = pd.DataFrame([{
            "id": doc_id,
            "title": title,
            "abstract": abstract or "",
            "categories": categories or "",
            "full_text": full_text,
        }])
        
        # Chunk the paper
        chunks_df = chunk_documents(
            paper_df,
            text_column="full_text",
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        
        # Generate embeddings
        logger.info(f"Generating embeddings for {len(chunks_df)} chunks")
        embeddings = self.embedder.embed_texts(
            chunks_df["chunk_text"].tolist(),
            batch_size=EMBEDDING_BATCH_SIZE,
        )
        
        # Normalize embeddings
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norms + 1e-8)
        embeddings = embeddings.astype(np.float32)
        
        # Ensure collection exists
        ensure_collection_exists(
            self.client,
            self.collection_name,
            embeddings.shape[1],
        )
        
        # Add to Qdrant with user_id
        points = []
        # Prefer a DOI if provided; otherwise, if we have an arXiv ID, generate the canonical arXiv DOI
        paper_doi = doi
        normalized_arxiv = normalize_arxiv_id(arxiv_id)
        if not paper_doi and normalized_arxiv:
            paper_doi = f"10.48550/arXiv.{normalized_arxiv}"
        
        for idx, (embedding, row) in enumerate(zip(embeddings, chunks_df.itertuples())):
            # Create point ID (unique identifier) - Qdrant requires integer or UUID
            # Use hash to convert string to integer while maintaining uniqueness
            point_id_str = f"{row.doc_id}_{row.chunk_id}_{user_id}"
            point_id = int(hashlib.md5(point_id_str.encode()).hexdigest(), 16) % (2**63)
            
            payload = {
                "doc_id": row.doc_id,
                "chunk_id": int(row.chunk_id),
                "chunk_text": str(row.chunk_text),
                "title": str(row.title),
                "categories": str(row.categories),
                "user_id": user_id,
                "is_user_uploaded": True,
            }
            
            if abstract:
                payload["abstract"] = abstract
            if paper_doi:
                payload["doi"] = paper_doi
            if authors:
                payload["authors"] = authors
            if normalized_arxiv:
                # Store normalized arXiv ID for later use in DOI/search derivation
                payload["arxiv_id"] = normalized_arxiv
            
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=embedding.tolist(),
                    payload=payload,
                )
            )
        
        # Upload in batches
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch,
            )
            logger.info(f"Uploaded batch {i//batch_size + 1} ({len(batch)} points)")
        
        logger.info(f"Successfully added paper {doc_id} with {len(chunks_df)} chunks for user {user_id}")
        return doc_id
    
    def get_paper_metadata(
        self,
        doc_id: str,
        user_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Get metadata for a paper.
        
        Args:
            doc_id: Document ID.
            user_id: Optional user ID to access user-specific papers.
            
        Returns:
            Dict with paper metadata, or None if not found.
        """
        # Build filter
        filter_conditions = [
            models.FieldCondition(
                key="doc_id",
                match=models.MatchValue(value=doc_id),
            ),
        ]
        
        # If user_id provided, include both shared and user-specific
        if user_id:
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
        else:
            # Only shared papers
            filter_conditions.append(
                models.FieldCondition(
                    key="is_user_uploaded",
                    match=models.MatchValue(value=False),
                )
            )
        
        query_filter = models.Filter(must=filter_conditions)
        
        # Get first chunk (all chunks have same metadata)
        results = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=query_filter,
            limit=1,
        )
        
        if not results[0]:
            return None
        
        payload = results[0][0].payload
        
        # Determine PDF URL and arXiv URL
        pdf_url = None
        arxiv_url = None
        is_user_uploaded = payload.get("is_user_uploaded", False)
        
        # Extract arXiv ID from doc_id or metadata
        arxiv_id = None
        
        # First, check if doc_id itself is an arXiv ID (with optional prefix/version)
        arxiv_id = normalize_arxiv_id(doc_id)
        
        # If not found in doc_id, check payload for arxiv_id field
        if not arxiv_id and "arxiv_id" in payload:
            arxiv_id = normalize_arxiv_id(payload["arxiv_id"])
        
        # If still not found, try to extract from title or abstract (for user-uploaded papers)
        if not arxiv_id:
            title_text = payload.get("title", "")
            abstract_text = payload.get("abstract", "")
            combined_text = (title_text + " " + abstract_text).lower()
            
            # Look for arXiv pattern in text (e.g., "arXiv:2301.01234" or "2301.01234")
            arxiv_match = re.search(r'arxiv[:\s]+(\d{4}\.\d{4,5})', combined_text, re.IGNORECASE)
            if arxiv_match:
                arxiv_id = arxiv_match.group(1)
        
        # If we have a valid arXiv ID, use arXiv URL for PDF (REQUIRED for all arXiv papers)
        if arxiv_id and ARXIV_ID_PATTERN.match(arxiv_id):
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            arxiv_url = f"https://arxiv.org/abs/{arxiv_id}"
        elif is_user_uploaded:
            # For user-uploaded papers without arXiv ID, use the API endpoint
            pdf_url = f"/papers/{doc_id}/pdf"
        
        # Prefer stored DOI; otherwise derive from arXiv ID when present
        doi = payload.get("doi")
        if not doi and arxiv_id and ARXIV_ID_PATTERN.match(arxiv_id):
            doi = f"10.48550/arXiv.{arxiv_id}"
        
        return {
            "doc_id": doc_id,
            "title": payload.get("title", ""),
            "abstract": payload.get("abstract", ""),
            "categories": payload.get("categories", ""),
            "arxiv_url": arxiv_url,
            "pdf_url": pdf_url,
            "doi": doi,
            "authors": payload.get("authors"),
            "arxiv_id": arxiv_id,
        }

    def list_all_papers(
        self,
        user_id: Optional[str] = None,
        limit: int = 10000,
    ) -> List[Dict[str, Any]]:
        """
        List all distinct papers (doc_id + title + categories) available to a user.
        
        Args:
            user_id: Optional user ID to include user-specific papers.
            limit: Maximum number of points to scroll (sufficient for most deployments).
        
        Returns:
            List of dicts with keys: doc_id, title, categories.
        """
        # Build filter similar to get_paper_metadata but without doc_id
        filter_conditions = []
        
        if user_id:
            # Include both shared and user-specific papers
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
        else:
            # Only shared papers
            filter_conditions.append(
                models.FieldCondition(
                    key="is_user_uploaded",
                    match=models.MatchValue(value=False),
                )
            )
        
        query_filter = models.Filter(must=filter_conditions) if filter_conditions else None
        
        # Scroll through collection and collect unique doc_ids
        all_papers: Dict[str, Dict[str, Any]] = {}
        
        try:
            points, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=limit,
            )
        except Exception as e:
            logger.error(f"Error scrolling papers for list_all_papers: {e}")
            return []
        
        for point in points:
            payload = point.payload or {}
            doc_id = payload.get("doc_id")
            if not doc_id:
                continue
            if doc_id not in all_papers:
                all_papers[doc_id] = {
                    "doc_id": doc_id,
                    "title": payload.get("title", ""),
                    "categories": payload.get("categories", ""),
                }
        
        # Return as sorted list by title for deterministic order
        return sorted(all_papers.values(), key=lambda p: p.get("title", "").lower())
    
    def search_papers_by_title_doi(
        self,
        query: str,
        user_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """
        Search papers by title or DOI (exact/prefix/contains matching).
        This is NOT semantic search - it's for finding specific papers.
        
        Args:
            query: Search query (title or DOI).
            user_id: Optional user ID to include user-specific papers.
            limit: Maximum number of papers to return.
        
        Returns:
            List of paper dicts with match_type and score for ranking.
        """
        # Normalize query
        query = query.strip()
        if not query:
            return []
        
        query_lower = query.lower()
        
        # Normalize DOI: remove spaces, convert to lowercase, handle different formats
        def normalize_doi(doi_str: str) -> str:
            """Normalize DOI string for comparison."""
            if not doi_str:
                return ""
            # Convert to lowercase and remove spaces
            normalized = doi_str.lower().replace(" ", "").replace("\n", "").replace("\t", "")
            # Remove https://doi.org/ or http://doi.org/ prefix
            if normalized.startswith("https://doi.org/"):
                normalized = normalized[16:]
            elif normalized.startswith("http://doi.org/"):
                normalized = normalized[15:]
            # Remove common prefixes like "doi:", "doi/", etc.
            if normalized.startswith("doi:"):
                normalized = normalized[4:]
            elif normalized.startswith("doi/"):
                normalized = normalized[4:]
            # Remove trailing slashes or dots
            normalized = normalized.rstrip("/.")
            return normalized
        
        # Derive a DOI if missing: arXiv papers have a canonical DOI of the form 10.48550/arXiv.<id>
        def derive_doi(payload: Dict[str, Any], doc_id: str) -> Optional[str]:
            payload_doi = payload.get("doi")
            if payload_doi:
                return payload_doi

            # Try to get arXiv ID from various sources
            arxiv_id = None

            # First, check if arxiv_id is stored in payload
            if payload.get("arxiv_id"):
                arxiv_id = normalize_arxiv_id(payload["arxiv_id"])

            # Then check if doc_id itself is an arXiv ID
            if not arxiv_id:
                arxiv_id = normalize_arxiv_id(doc_id)

            # If we have an arXiv ID, generate the canonical DOI
            if arxiv_id:
                return f"10.48550/arXiv.{arxiv_id}"

            return None
        
        # Check if query looks like a DOI
        # - Contains "10." and "/" (standard DOI format)
        # - Contains "doi.org" (full URL)
        # - Starts with "10." (bare DOI)
        # - Contains "arXiv." and looks like arXiv DOI
        is_doi_query = (
            ("10." in query and "/" in query) or  # Standard DOI: 10.xxxx/xxxx
            "doi.org" in query.lower() or         # Full URL: https://doi.org/10.xxxx/xxxx
            query.strip().startswith("10.") or    # Bare DOI: 10.xxxx/xxxx
            ("arXiv." in query and "/" in query)  # arXiv DOI: 10.48550/arXiv.xxxx.xxxx
        )
        query_doi_normalized = normalize_doi(query) if is_doi_query else None
        
        # Build filter for user papers
        filter_conditions = []
        if user_id:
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
        else:
            filter_conditions.append(
                models.FieldCondition(
                    key="is_user_uploaded",
                    match=models.MatchValue(value=False),
                )
            )
        
        query_filter = models.Filter(must=filter_conditions) if filter_conditions else None
        
        # Scroll through all papers
        all_papers: Dict[str, Dict[str, Any]] = {}
        
        try:
            points, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=10000,  # Get all papers, then filter
            )
        except Exception as e:
            logger.error(f"Error scrolling papers for search: {e}")
            return []
        
        # Collect unique papers with metadata
        for point in points:
            payload = point.payload or {}
            doc_id = payload.get("doc_id")
            if not doc_id:
                continue
            
            if doc_id not in all_papers:
                # Extract year from various possible fields
                year = payload.get("year")
                if not year:
                    # Try to extract from date fields
                    date_str = payload.get("published") or payload.get("date") or payload.get("published_date")
                    if date_str:
                        try:
                            # Try to parse year from date string
                            if isinstance(date_str, str):
                                year = int(date_str[:4]) if len(date_str) >= 4 else None
                            elif isinstance(date_str, (int, float)):
                                year = int(date_str)
                        except (ValueError, TypeError):
                            year = None
                
                derived_doi = derive_doi(payload, doc_id)
                derived_arxiv = normalize_arxiv_id(payload.get("arxiv_id"))
                if not derived_arxiv:
                    derived_arxiv = normalize_arxiv_id(doc_id)
                
                all_papers[doc_id] = {
                    "doc_id": doc_id,
                    "title": payload.get("title", ""),
                    "doi": derived_doi,
                    "arxiv_id": derived_arxiv,
                    "categories": payload.get("categories", ""),
                    "authors": payload.get("authors"),
                    "year": year,
                }
        
        # Now perform matching and ranking
        matches = []
        
        for doc_id, paper in all_papers.items():
            match_type = None
            score = 0.0
            
            # DOI search (if query looks like DOI)
            if is_doi_query and query_doi_normalized:
                paper_doi = paper.get("doi")
                if paper_doi:
                    paper_doi_normalized = normalize_doi(paper_doi)
                    if paper_doi_normalized:
                        # Exact match (normalized)
                        if paper_doi_normalized == query_doi_normalized:
                            match_type = "exact_doi"
                            score = 1.0
                        # Check if query is contained in paper DOI (for partial matches)
                        elif query_doi_normalized in paper_doi_normalized:
                            match_type = "contains_doi"
                            score = 0.7
                        # Check if paper DOI is contained in query (for partial matches)
                        elif paper_doi_normalized in query_doi_normalized:
                            match_type = "contains_doi"
                            score = 0.7
                        # Special case: if query is just the arXiv ID part, check if it matches
                        elif query_doi_normalized.replace("10.48550/arxiv.", "").replace("10.48550/arXiv.", "") == paper_doi_normalized.replace("10.48550/arxiv.", "").replace("10.48550/arXiv.", ""):
                            match_type = "arxiv_id_match"
                            score = 0.9
            
            # Title search (if not a DOI query, or if DOI query found no match)
            if not is_doi_query or (is_doi_query and not match_type):
                title = paper.get("title", "")
                title_lower = title.lower()
                
                if title_lower == query_lower:
                    match_type = "exact_title"
                    score = 1.0
                elif title_lower.startswith(query_lower):
                    match_type = "starts_with_title"
                    score = 0.85
                elif query_lower in title_lower:
                    match_type = "contains_title"
                    score = 0.7
            
            # Add to matches if matched
            if match_type:
                paper["match_type"] = match_type
                paper["score"] = score
                matches.append(paper)
        
        # Sort matches: by match_type priority, then by score, then by year (newest first)
        match_priority = {
            "exact_doi": 1,
            "exact_title": 2,
            "starts_with_title": 3,
            "contains_title": 4,
            "contains_doi": 5,
        }
        
        matches.sort(
            key=lambda p: (
                match_priority.get(p.get("match_type", ""), 99),
                -p.get("score", 0.0),
                -p.get("year", 0) if p.get("year") else 0,
            )
        )
        
        return matches[:limit]

