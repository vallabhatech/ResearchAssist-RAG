#!/usr/bin/env python3
"""End-to-end ingestion script: load → chunk → embed → index."""
import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import (
    ARXIV_RAW_JSON,
    ARXIV_CHUNKS_PARQUET,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_BATCH_SIZE,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    INGEST_SAMPLE_SIZE,
)
from src.ingestion.loader_arxiv import load_arxiv_dataset
from src.ingestion.chunker import chunk_documents
from src.ingestion.embedder import EmbeddingModel
from src.ingestion.qdrant_indexer import build_qdrant_index
import pandas as pd
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    """Run the complete ingestion pipeline."""
    logger.info("Starting ingestion pipeline")
    
    # Step 1: Load raw dataset
    logger.info("=" * 60)
    logger.info("Step 1: Loading raw arXiv dataset")
    logger.info("=" * 60)
    df = load_arxiv_dataset(ARXIV_RAW_JSON)
    logger.info(f"Loaded {len(df)} documents")

    # Optional sampling to keep ingestion manageable on limited hardware
    if INGEST_SAMPLE_SIZE > 0:
        if len(df) > INGEST_SAMPLE_SIZE:
            logger.info(
                "Sampling first %s documents from %s total (configure INGEST_SAMPLE_SIZE to adjust)",
                INGEST_SAMPLE_SIZE,
                len(df),
            )
            df = df.head(INGEST_SAMPLE_SIZE).reset_index(drop=True)
            logger.info("Sampled dataset size: %s documents", len(df))
        else:
            logger.info(
                "INGEST_SAMPLE_SIZE (%s) is larger than total documents (%s). Using all documents.",
                INGEST_SAMPLE_SIZE,
                len(df),
            )
    
    # Step 2: Chunk documents
    logger.info("=" * 60)
    logger.info("Step 2: Chunking documents")
    logger.info("=" * 60)
    chunks_df = chunk_documents(
        df,
        text_column="full_text",
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    
    # Save chunks to parquet
    logger.info(f"Saving chunks to {ARXIV_CHUNKS_PARQUET}")
    ARXIV_CHUNKS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    chunks_df.to_parquet(ARXIV_CHUNKS_PARQUET, index=False)
    logger.info("Chunks saved successfully")
    
    # Step 3: Generate embeddings
    logger.info("=" * 60)
    logger.info("Step 3: Generating embeddings")
    logger.info("=" * 60)
    embedder = EmbeddingModel(model_name=EMBEDDING_MODEL_NAME)
    
    # Embed in batches
    chunk_texts = chunks_df["chunk_text"].tolist()
    logger.info(f"Embedding {len(chunk_texts)} chunks...")
    
    embeddings = embedder.embed_texts(chunk_texts, batch_size=EMBEDDING_BATCH_SIZE)
    logger.info(f"Generated embeddings with shape {embeddings.shape}")
    
    # Step 4: Build Qdrant index
    logger.info("=" * 60)
    logger.info("Step 4: Building Qdrant index")
    logger.info("=" * 60)
    
    # Prepare metadata (include chunk_text for retrieval)
    metadata = chunks_df[["doc_id", "chunk_id", "chunk_text", "title", "categories"]].copy()
    
    # Build Qdrant index (user_id=None for shared arXiv papers)
    build_qdrant_index(embeddings, metadata, user_id=None)
    
    logger.info("=" * 60)
    logger.info("Ingestion pipeline completed successfully!")
    logger.info("=" * 60)
    logger.info(f"Total documents: {len(df)}")
    logger.info(f"Total chunks: {len(chunks_df)}")
    logger.info(f"Embeddings shape: {embeddings.shape}")
    logger.info(f"All data uploaded to Qdrant collection")


if __name__ == "__main__":
    main()

