"""Global settings and configuration for ResearchAssist-RAG."""
import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent.parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# Raw dataset path
ARXIV_RAW_JSON = RAW_DATA_DIR / "arxiv-metadata-oai-snapshot.json"

# Processed data paths
ARXIV_CHUNKS_PARQUET = PROCESSED_DATA_DIR / "arxiv_chunks.parquet"

# Artifact paths
CHUNK_METADATA_PARQUET = ARTIFACTS_DIR / "chunk_metadata.parquet"

# Qdrant configuration
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", None)
QDRANT_COLLECTION_PAPERS = os.getenv("QDRANT_COLLECTION_PAPERS", "papers")
QDRANT_COLLECTION_CONVERSATIONS = os.getenv("QDRANT_COLLECTION_CONVERSATIONS", "conversations")
QDRANT_TIMEOUT = int(os.getenv("QDRANT_TIMEOUT", "30"))

# Evaluation data
QA_EVAL_SET_PATH = DATA_DIR / "qa_eval_set.json"

# Embedding configuration
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
)
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))

# Chunking configuration
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "64"))

# Retrieval configuration
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "5"))

# Ingestion configuration
INGEST_SAMPLE_SIZE = int(os.getenv("INGEST_SAMPLE_SIZE", "0"))  # 0 = full dataset

# LLM configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_API_BASE = os.getenv("OPENAI_API_BASE")  # Optional: for Azure OpenAI or custom endpoints
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")

# API configuration
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

# Ensure directories exist
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

