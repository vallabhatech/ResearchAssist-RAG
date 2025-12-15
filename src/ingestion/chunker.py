"""Document chunking utilities."""
import pandas as pd
from typing import Optional
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    # Fallback for older langchain versions
    from langchain.text_splitter import RecursiveCharacterTextSplitter
import logging

logger = logging.getLogger(__name__)


def chunk_documents(
    df: pd.DataFrame,
    text_column: str = "full_text",
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> pd.DataFrame:
    """
    Split documents into overlapping chunks.
    
    Args:
        df: DataFrame with documents. Must have columns: id, title, categories, and text_column.
        text_column: Name of the column containing text to chunk.
        chunk_size: Maximum size of each chunk (in characters).
        chunk_overlap: Number of characters to overlap between chunks.
        
    Returns:
        DataFrame with columns: doc_id, chunk_id, chunk_text, title, categories.
    """
    logger.info(f"Chunking {len(df)} documents with chunk_size={chunk_size}, overlap={chunk_overlap}")
    
    # Initialize text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    
    chunk_records = []
    
    for idx, row in df.iterrows():
        doc_id = row["id"]
        title = row.get("title", "")
        categories = row.get("categories", "")
        abstract = row.get("abstract", "")
        text = row[text_column]
        
        # Split text into chunks
        chunks = text_splitter.split_text(text)
        
        # Create a record for each chunk
        for chunk_idx, chunk_text in enumerate(chunks):
            chunk_record = {
                "doc_id": doc_id,
                "chunk_id": chunk_idx,
                "chunk_text": chunk_text,
                "title": title,
                "categories": categories,
            }
            # Include abstract if available
            if abstract:
                chunk_record["abstract"] = abstract
            chunk_records.append(chunk_record)
        
        if (idx + 1) % 1000 == 0:
            logger.info(f"Processed {idx + 1} documents, created {len(chunk_records)} chunks so far")
    
    chunks_df = pd.DataFrame(chunk_records)
    
    logger.info(f"Created {len(chunks_df)} chunks from {len(df)} documents")
    logger.info(f"Average chunks per document: {len(chunks_df) / len(df):.2f}")
    
    return chunks_df

