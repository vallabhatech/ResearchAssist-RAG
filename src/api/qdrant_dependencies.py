"""FastAPI dependencies for Qdrant-based system."""
import logging
from src.config.settings import (
    EMBEDDING_MODEL_NAME,
    LLM_PROVIDER,
    OPENAI_API_KEY,
    OPENAI_API_BASE,
    OPENAI_MODEL,
    QDRANT_COLLECTION_PAPERS,
)
from src.ingestion.embedder import EmbeddingModel
from src.ingestion.qdrant_indexer import get_qdrant_client
from src.rag.qdrant_retriever import QdrantRetriever
from src.rag.generator import LLMGenerator
from src.rag.pipeline import RAGPipeline
from src.api.qdrant_paper_manager import QdrantPaperManager
from src.api.qdrant_conversation_manager import get_conversation_manager

logger = logging.getLogger(__name__)

# Global cache for loaded components
_qdrant_client = None
_embedder = None
_retriever = None
_generator = None
_pipeline = None
_paper_manager = None


def get_qdrant_client_singleton():
    """Get Qdrant client (singleton)."""
    global _qdrant_client
    if _qdrant_client is None:
        logger.info("Initializing Qdrant client")
        _qdrant_client = get_qdrant_client()
    return _qdrant_client


def get_embedding_model() -> EmbeddingModel:
    """Initialize and return embedding model (singleton)."""
    global _embedder
    if _embedder is None:
        logger.info(f"Initializing embedding model: {EMBEDDING_MODEL_NAME}")
        _embedder = EmbeddingModel(model_name=EMBEDDING_MODEL_NAME)
    return _embedder


def get_retriever() -> QdrantRetriever:
    """Initialize and return Qdrant retriever (singleton)."""
    global _retriever
    if _retriever is None:
        client = get_qdrant_client_singleton()
        embedder = get_embedding_model()
        logger.info("Initializing Qdrant retriever")
        _retriever = QdrantRetriever(client, QDRANT_COLLECTION_PAPERS, embedder)
    return _retriever


def get_llm_generator() -> LLMGenerator:
    """Initialize and return LLM generator (singleton)."""
    global _generator
    if _generator is None:
        logger.info(f"Initializing LLM generator (provider: {LLM_PROVIDER})")
        _generator = LLMGenerator(
            model_name=OPENAI_MODEL,
            api_key=OPENAI_API_KEY,
            api_base=OPENAI_API_BASE,
            provider=LLM_PROVIDER,
        )
    return _generator


def get_rag_pipeline() -> RAGPipeline:
    """Initialize and return RAG pipeline (singleton)."""
    global _pipeline
    if _pipeline is None:
        retriever = get_retriever()
        generator = get_llm_generator()
        logger.info("Initializing RAG pipeline")
        _pipeline = RAGPipeline(retriever, generator)
    return _pipeline


def get_paper_manager() -> QdrantPaperManager:
    """Initialize and return Qdrant paper manager (singleton)."""
    global _paper_manager
    if _paper_manager is None:
        client = get_qdrant_client_singleton()
        embedder = get_embedding_model()
        logger.info("Initializing Qdrant paper manager")
        _paper_manager = QdrantPaperManager(client, QDRANT_COLLECTION_PAPERS, embedder)
    return _paper_manager

