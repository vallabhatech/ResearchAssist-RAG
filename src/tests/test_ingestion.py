"""Tests for ingestion pipeline."""
import pytest
import pandas as pd
from pathlib import Path
import tempfile
import json

from src.ingestion.loader_arxiv import load_arxiv_dataset
from src.ingestion.chunker import chunk_documents


def create_sample_arxiv_json(tmp_path: Path) -> Path:
    """Create a sample arXiv JSON file for testing."""
    json_path = tmp_path / "sample_arxiv.json"
    
    sample_records = [
        {
            "id": "1234.5678",
            "title": "Test Paper on Machine Learning",
            "abstract": "This is a test abstract about machine learning. " * 20,  # Make it long enough to chunk
            "categories": "cs.LG cs.AI",
        },
        {
            "id": "2345.6789",
            "title": "Another Test Paper",
            "abstract": "This is another test abstract. " * 20,
            "categories": "cs.CV",
        },
        {
            "id": "3456.7890",
            "title": "Paper with Empty Abstract",
            "abstract": "",  # Should be filtered out
            "categories": "cs.DS",
        },
    ]
    
    with open(json_path, "w") as f:
        for record in sample_records:
            f.write(json.dumps(record) + "\n")
    
    return json_path


def test_load_arxiv_dataset(tmp_path):
    """Test loading arXiv dataset."""
    json_path = create_sample_arxiv_json(tmp_path)
    
    df = load_arxiv_dataset(json_path)
    
    # Should have 2 rows (one filtered out due to empty abstract)
    assert len(df) == 2
    assert "id" in df.columns
    assert "title" in df.columns
    assert "abstract" in df.columns
    assert "categories" in df.columns
    assert "full_text" in df.columns
    
    # Check that full_text is created correctly
    assert "Title:" in df.iloc[0]["full_text"]
    assert "Abstract:" in df.iloc[0]["full_text"]
    assert "Categories:" in df.iloc[0]["full_text"]


def test_chunk_documents():
    """Test document chunking."""
    # Create sample DataFrame
    df = pd.DataFrame({
        "id": ["1234.5678", "2345.6789"],
        "title": ["Test Paper 1", "Test Paper 2"],
        "abstract": ["Short abstract. " * 5, "Another short abstract. " * 5],
        "categories": ["cs.LG", "cs.CV"],
        "full_text": [
            "Title: Test Paper 1\n\nAbstract: " + "Short abstract. " * 50,  # Long enough to chunk
            "Title: Test Paper 2\n\nAbstract: " + "Another short abstract. " * 50,
        ],
    })
    
    chunks_df = chunk_documents(df, chunk_size=200, chunk_overlap=20)
    
    # Should have multiple chunks
    assert len(chunks_df) >= len(df)  # At least one chunk per document
    
    # Check required columns
    assert "doc_id" in chunks_df.columns
    assert "chunk_id" in chunks_df.columns
    assert "chunk_text" in chunks_df.columns
    assert "title" in chunks_df.columns
    assert "categories" in chunks_df.columns
    
    # Check that chunks are not empty
    assert all(len(chunk) > 0 for chunk in chunks_df["chunk_text"])
    
    # Check that chunk_id is sequential per document
    for doc_id in df["id"]:
        doc_chunks = chunks_df[chunks_df["doc_id"] == doc_id]
        assert len(doc_chunks) > 0
        chunk_ids = doc_chunks["chunk_id"].tolist()
        assert chunk_ids == sorted(chunk_ids)  # Should be sequential


def test_chunk_documents_no_empty_chunks():
    """Test that chunking doesn't create empty chunks."""
    df = pd.DataFrame({
        "id": ["1234.5678"],
        "title": ["Test Paper"],
        "abstract": ["Test abstract"],
        "categories": ["cs.LG"],
        "full_text": ["Title: Test Paper\n\nAbstract: Test abstract\n\nCategories: cs.LG"],
    })
    
    chunks_df = chunk_documents(df, chunk_size=1000, chunk_overlap=0)
    
    # Should have at least one chunk
    assert len(chunks_df) >= 1
    
    # No chunk should be empty
    assert all(len(chunk.strip()) > 0 for chunk in chunks_df["chunk_text"])

