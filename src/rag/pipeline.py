"""RAG pipeline combining retrieval and generation."""
from dataclasses import dataclass, replace
from typing import List, Optional, Dict, Union
import re
import logging
from src.rag.retriever import VectorRetriever
from src.rag.qdrant_retriever import QdrantRetriever
from src.rag.generator import LLMGenerator

logger = logging.getLogger(__name__)


@dataclass
class Citation:
    """Represents a citation to a source document."""
    doc_id: str
    title: str
    score: float | None = None


@dataclass
class RAGResponse:
    """Response from the RAG pipeline."""
    answer: str
    citations: List[Citation]


class RAGPipeline:
    """End-to-end RAG pipeline."""
    
    def __init__(
        self,
        retriever: Union[VectorRetriever, QdrantRetriever],
        generator: LLMGenerator,
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            retriever: Vector retriever instance (typically Qdrant-based).
            generator: LLM generator instance.
        """
        self.retriever = retriever
        self.generator = generator
        self.is_qdrant = isinstance(retriever, QdrantRetriever)
    
    def answer_question(
        self,
        question: str,
        k: int = 12,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        doc_id_filter: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> RAGResponse:
        """
        Answer a question using RAG.
        
        Args:
            question: User's question.
            k: Number of chunks to retrieve.
            conversation_history: Optional previous messages in the conversation.
            doc_id_filter: Optional doc_id to restrict retrieval to a single paper.
            user_id: Optional user ID for user-specific retrieval (Qdrant only).
            
        Returns:
            RAGResponse with answer and citations.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must not be empty")
        if k < 1:
            raise ValueError("k must be positive")
        question = question.strip()
        # Step 1: Retrieve relevant chunks
        if self.is_qdrant:
            # Qdrant retriever with user_id support
            retrieved_chunks = self.retriever.retrieve(
                query=question,
                k=k,
                user_id=user_id,
                doc_id_filter=doc_id_filter,
                include_user_uploads=True,
            )
        else:
            # Generic retriever (kept for backward compatibility in tests)
            retrieved_chunks = self.retriever.retrieve(question, k=k)
        
        if not retrieved_chunks:
            return RAGResponse(
                answer="I couldn't find any relevant information to answer your question.",
                citations=[],
            )
        
        # Limit context before generation so citations can only refer to exposed chunks.
        bounded_chunks = []
        remaining = 16000
        for chunk in retrieved_chunks:
            if remaining <= 0:
                break
            text = chunk.text[:remaining]
            if text.strip():
                bounded_chunks.append(replace(chunk, text=text))
                remaining -= len(text)
        retrieved_chunks = bounded_chunks
        if not retrieved_chunks:
            return RAGResponse(answer="I couldn't find any relevant information to answer your question.", citations=[])

        # Step 2: Generate answer using LLM
        answer = self.generator.generate_answer(question, retrieved_chunks, conversation_history)
        
        # Step 3: Extract citations from LLM answer
        # The LLM is instructed to include [CITATIONS: doc_id1, doc_id2, ...] at the end
        # We extract these doc_ids and only cite the documents the LLM actually used
        
        # Extract citations from answer
        citation_pattern = r'\[CITATIONS:\s*([^\]]+)\]'
        citation_match = re.search(citation_pattern, answer, re.IGNORECASE)
        
        # Clean answer by removing citation markers
        clean_answer = re.sub(citation_pattern, '', answer, flags=re.IGNORECASE).strip()
        
        citations = []
        if citation_match:
            cited_doc_ids_str = citation_match.group(1).strip()
            if cited_doc_ids_str.lower() != 'none' and cited_doc_ids_str:
                # Parse comma-separated doc_ids
                cited_doc_ids = [doc_id.strip() for doc_id in cited_doc_ids_str.split(',')]
                cited_doc_ids = [doc_id for doc_id in cited_doc_ids if doc_id]
                
                # Create a map of doc_id to chunk for quick lookup
                doc_id_to_chunk = {}
                for chunk in retrieved_chunks:
                    if chunk.doc_id not in doc_id_to_chunk:
                        doc_id_to_chunk[chunk.doc_id] = chunk
                    else:
                        # Keep chunk with higher score
                        if chunk.score is not None and (
                            doc_id_to_chunk[chunk.doc_id].score is None or 
                            chunk.score > doc_id_to_chunk[chunk.doc_id].score
                        ):
                            doc_id_to_chunk[chunk.doc_id] = chunk
                
                # Build citations only for doc_ids that LLM mentioned
                for doc_id in dict.fromkeys(cited_doc_ids):
                    if doc_id in doc_id_to_chunk:
                        chunk = doc_id_to_chunk[doc_id]
                        citations.append(
                            Citation(
                                doc_id=chunk.doc_id,
                                title=chunk.title,
                                score=chunk.score,
                            )
                        )
        
        # Use clean answer (without citation markers)
        answer = clean_answer
        
        return RAGResponse(
            answer=answer,
            citations=citations,
        )

