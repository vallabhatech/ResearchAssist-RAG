"""FastAPI application for ResearchAssist-RAG."""
from pathlib import Path
import logging
from typing import Optional
import uuid
import re

from fastapi import FastAPI, Depends, HTTPException, Request, UploadFile, File, Form, Query
from fastapi import Request as HTTPRequest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.templating import Jinja2Templates

from src.api.schemas import (
    QuestionRequest, AnswerResponse, Citation,
    PaperMetadata, PaperExistsRequest, PaperExistsResponse,
    PaperUploadRequest, PaperUploadResponse,
    PaperSummaryRequest, PaperSummaryResponse,
    SearchRequest, SearchResponse, SearchResult,
    AskAboutPaperRequest,
    RegisterRequest, LoginRequest, AuthResponse, UserInfo,
    ChangePasswordRequest, ChangePasswordResponse,
)
from src.api.qdrant_dependencies import get_rag_pipeline, get_paper_manager, get_retriever
from src.api.qdrant_conversation_manager import get_conversation_manager
from src.api.auth import get_user_id, get_optional_user_id
from src.api.user_manager import get_user_manager
from src.api.jwt_auth import create_access_token
from src.rag.pipeline import RAGPipeline, RAGResponse
from fastapi.responses import JSONResponse

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def extract_title_from_pdf_text(full_text: str) -> str:
    """
    Extract title from PDF text using multiple heuristics.

    This function implements a robust title extraction algorithm that:
    1. Looks for title-like patterns in the first part of the document
    2. Filters out common non-title content
    3. Validates title candidates based on various criteria
    """
    # Get first 100 lines (usually enough for title)
    lines = [line.strip() for line in full_text.split("\n")[:100] if line.strip()]

    # Skip lines that are clearly not titles
    skip_patterns = [
        "arxiv:", "doi:", "abstract", "introduction", "conclusion",
        "keywords", "author", "authors", "university", "department",
        "institute", "laboratory", "email", "@", "http", "www",
        "figure", "table", "references", "acknowledgments",
        "preprint", "submitted", "received", "accepted",
        "journal", "volume", "issue", "pages", "published",
        "copyright", "©", "proceedings", "conference",
        "workshop", "symposium", "colloquium"
    ]

    # Common title indicators (positive signals)
    title_indicators = [
        ":", "-", "–", "—",  # Title separators
        "?", "!", ".",      # Ending punctuation
        "quantum", "physics", "theory", "model", "method",  # Physics terms
        "neural", "network", "learning", "algorithm", "system",  # CS terms
        "analysis", "study", "investigation", "research",  # Academic terms
    ]

    candidates = []

    for i, line in enumerate(lines):
        line_lower = line.lower()
        line_len = len(line)

        # Skip obviously bad lines
        if line_len < 10 or line_len > 200:  # Too short or too long
            continue

        if any(pattern in line_lower for pattern in skip_patterns):
            continue

        # Skip lines that are all uppercase (likely headers)
        if line.isupper():
            continue

        # Skip lines with too many numbers (likely page numbers, dates, etc.)
        number_count = sum(c.isdigit() for c in line)
        if number_count > len(line) * 0.3:  # More than 30% numbers
            continue

        # Skip lines with many special characters
        special_chars = sum(not c.isalnum() and not c.isspace() for c in line)
        if special_chars > len(line) * 0.2:  # More than 20% special chars
            continue

        # Calculate title score based on various heuristics
        score = 0

        # Position bonus (earlier lines are more likely to be titles)
        score += max(0, 10 - i)

        # Length bonus (titles are usually 10-80 characters)
        if 10 <= line_len <= 80:
            score += 10
        elif 80 < line_len <= 120:
            score += 5

        # Capitalization score (titles often have proper capitalization)
        capitalized_words = sum(1 for word in line.split() if word and word[0].isupper())
        if capitalized_words >= len(line.split()) * 0.6:  # 60%+ words capitalized
            score += 5

        # Title indicator bonus
        if any(indicator in line_lower for indicator in title_indicators):
            score += 10

        # Colon bonus (common in academic titles)
        if ":" in line:
            score += 5

        # Penalty for ending with period (titles usually don't end with periods)
        if line.endswith("."):
            score -= 5

        candidates.append((line, score, i))

    # Sort by score (highest first), then by position (earliest first)
    candidates.sort(key=lambda x: (-x[1], x[2]))

    if candidates:
        best_title = candidates[0][0]
        logger.info(f"Extracted title: '{best_title}' (score: {candidates[0][1]})")
        return best_title

    # Fallback: use first non-empty line
    fallback_title = lines[0] if lines else "Untitled Paper"
    logger.warning(f"Could not extract title, using fallback: '{fallback_title}'")
    return fallback_title

# Create FastAPI app
app = FastAPI(
    title="ResearchAssist-RAG API",
    description="LLM-based Question Answering over Scientific Articles from arXiv",
    version="0.1.0",
)

# Templates (UI)
templates = Jinja2Templates(
    directory=str(Path(__file__).resolve().parent.parent / "web" / "templates")
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/auth/register", response_model=AuthResponse)
def register(request: RegisterRequest, http_request: HTTPRequest):
    """
    Register a new user.
    
    Args:
        request: Registration request with username, email, and password.
        
    Returns:
        AuthResponse with token and user info.
    """
    try:
        user_manager = get_user_manager()
        
        # Validate input
        if not request.username or len(request.username.strip()) < 3:
            raise HTTPException(
                status_code=400,
                detail="Username must be at least 3 characters long"
            )
        
        if not request.email or "@" not in request.email:
            raise HTTPException(
                status_code=400,
                detail="Invalid email address"
            )
        
        if not request.password or len(request.password) < 6:
            raise HTTPException(
                status_code=400,
                detail="Password must be at least 6 characters long"
            )
        
        # Register user
        user_data = user_manager.register_user(
            username=request.username,
            email=request.email,
            password=request.password,
        )
        
        # Create JWT token
        token = create_access_token(user_data["user_id"], user_data["username"])
        
        logger.info(f"User registered: {user_data['username']} ({user_data['user_id']})")
        
        response = AuthResponse(
            success=True,
            message="Registration successful",
            token=token,
            user_id=user_data["user_id"],
            username=user_data["username"],
        )
        
        # Set cookie with token
        import os
        # In Hugging Face Spaces, we need to handle cookies differently
        # Check multiple ways to detect Hugging Face Spaces:
        # 1. Environment variables
        # 2. Request host header
        # 3. Request URL
        host = http_request.headers.get("host", "") if http_request else ""
        url_str = str(http_request.url) if http_request else ""
        
        is_hf_space = (
            os.getenv("SPACE_ID") is not None or 
            os.getenv("SPACES_URL") is not None or
            os.getenv("SPACE_HOST") is not None or
            os.getenv("HF_SPACE", "").lower() == "true" or
            "huggingface.co" in host.lower() or
            "huggingface.co" in url_str.lower()
        )
        
        logger.info(f"Cookie settings - is_hf_space: {is_hf_space}, host: {host}, url: {url_str[:100] if url_str else 'N/A'}")
        
        json_response = JSONResponse(content=response.dict())
        
        # For Hugging Face Spaces, use secure=True and samesite="none"
        # For local development, use secure=False and samesite="lax"
        # Also allow forcing HF Space mode via HF_SPACE env var
        if is_hf_space:
            # Hugging Face Spaces uses HTTPS but cookies need special handling
            json_response.set_cookie(
                key="token",
                value=token,
                httponly=True,
                secure=True,  # HF Spaces uses HTTPS
                samesite="none",  # Required for cross-site cookies in HF Spaces
                max_age=60 * 60 * 24 * 7,  # 7 days
            )
            logger.info("Set cookie with HF Space settings (secure=True, samesite=none)")
        else:
            # Local development
            json_response.set_cookie(
                key="token",
                value=token,
                httponly=True,
                secure=False,  # Local development uses HTTP
                samesite="lax",
                max_age=60 * 60 * 24 * 7,  # 7 days
            )
            logger.info("Set cookie with local settings (secure=False, samesite=lax)")
        
        return json_response
    
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error during registration: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Registration failed: {str(e)}"
        )


@app.post("/auth/login", response_model=AuthResponse)
def login(request: LoginRequest, http_request: HTTPRequest):
    """
    Login a user.
    
    Args:
        request: Login request with username and password.
        
    Returns:
        AuthResponse with token and user info.
    """
    try:
        user_manager = get_user_manager()
        
        # Authenticate user
        user_data = user_manager.authenticate_user(
            username=request.username,
            password=request.password,
        )
        
        if not user_data:
            raise HTTPException(
                status_code=401,
                detail="Invalid username or password"
            )
        
        # Create JWT token
        token = create_access_token(user_data["user_id"], user_data["username"])
        
        logger.info(f"User logged in: {user_data['username']} ({user_data['user_id']})")
        
        response = AuthResponse(
            success=True,
            message="Login successful",
            token=token,
            user_id=user_data["user_id"],
            username=user_data["username"],
        )
        
        # Set cookie with token
        import os
        # In Hugging Face Spaces, we need to handle cookies differently
        # Check multiple ways to detect Hugging Face Spaces:
        # 1. Environment variables
        # 2. Request host header
        # 3. Request URL
        host = http_request.headers.get("host", "") if http_request else ""
        url_str = str(http_request.url) if http_request else ""
        
        is_hf_space = (
            os.getenv("SPACE_ID") is not None or 
            os.getenv("SPACES_URL") is not None or
            os.getenv("SPACE_HOST") is not None or
            os.getenv("HF_SPACE", "").lower() == "true" or
            "huggingface.co" in host.lower() or
            "huggingface.co" in url_str.lower()
        )
        
        logger.info(f"Cookie settings - is_hf_space: {is_hf_space}, host: {host}, url: {url_str[:100] if url_str else 'N/A'}")
        
        json_response = JSONResponse(content=response.dict())
        
        # For Hugging Face Spaces, use secure=True and samesite="none"
        # For local development, use secure=False and samesite="lax"
        # Also allow forcing HF Space mode via HF_SPACE env var
        if is_hf_space:
            # Hugging Face Spaces uses HTTPS but cookies need special handling
            json_response.set_cookie(
                key="token",
                value=token,
                httponly=True,
                secure=True,  # HF Spaces uses HTTPS
                samesite="none",  # Required for cross-site cookies in HF Spaces
                max_age=60 * 60 * 24 * 7,  # 7 days
            )
            logger.info("Set cookie with HF Space settings (secure=True, samesite=none)")
        else:
            # Local development
            json_response.set_cookie(
                key="token",
                value=token,
                httponly=True,
                secure=False,  # Local development uses HTTP
                samesite="lax",
                max_age=60 * 60 * 24 * 7,  # 7 days
            )
            logger.info("Set cookie with local settings (secure=False, samesite=lax)")
        
        return json_response
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during login: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Login failed: {str(e)}"
        )


@app.post("/auth/logout")
def logout(http_request: HTTPRequest = None):
    """Logout user by clearing token cookie."""
    import os
    host = http_request.headers.get("host", "") if http_request else ""
    url_str = str(http_request.url) if http_request else ""
    
    is_hf_space = (
        os.getenv("SPACE_ID") is not None or 
        os.getenv("SPACES_URL") is not None or
        os.getenv("SPACE_HOST") is not None or
        os.getenv("HF_SPACE", "").lower() == "true" or
        "huggingface.co" in host.lower() or
        "huggingface.co" in url_str.lower()
    )
    
    response = JSONResponse(content={"success": True, "message": "Logged out successfully"})
    
    # Delete cookie with same settings as when it was set
    if is_hf_space:
        response.delete_cookie(
            key="token",
            secure=True,
            samesite="none"
        )
    else:
        response.delete_cookie(
            key="token",
            secure=False,
            samesite="lax"
        )
    
    return response


@app.get("/auth/me", response_model=UserInfo)
def get_current_user(user_id: str = Depends(get_user_id)):
    """
    Get current user information.
    
    Args:
        user_id: User ID from authentication.
        
    Returns:
        User information.
    """
    try:
        user_manager = get_user_manager()
        user_data = user_manager.get_user_by_id(user_id)
        
        if not user_data:
            raise HTTPException(
                status_code=404,
                detail="User not found"
            )
        
        return UserInfo(
            user_id=user_data["user_id"],
            username=user_data["username"],
            email=user_data["email"],
            created_at=user_data.get("created_at"),
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting user info: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error getting user info: {str(e)}"
        )


@app.post("/auth/change-password", response_model=ChangePasswordResponse)
def change_password(
    request: ChangePasswordRequest,
    user_id: str = Depends(get_user_id),
):
    """
    Change user password.
    
    Args:
        request: Change password request with old and new password.
        user_id: User ID from authentication.
        
    Returns:
        ChangePasswordResponse indicating success or failure.
    """
    try:
        user_manager = get_user_manager()
        
        if len(request.new_password) < 6:
            raise HTTPException(
                status_code=400,
                detail="New password must be at least 6 characters long"
            )
        
        user_manager.change_password(
            user_id=user_id,
            old_password=request.old_password,
            new_password=request.new_password,
        )
        
        logger.info(f"Password changed for user: {user_id}")
        
        return ChangePasswordResponse(
            success=True,
            message="Password changed successfully",
        )
    
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error changing password: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error changing password: {str(e)}"
        )


@app.post("/rag/ask", response_model=AnswerResponse)
def rag_ask(
    request: QuestionRequest,
    user_id: str = Depends(get_user_id),
    pipeline: RAGPipeline = Depends(get_rag_pipeline),
    paper_manager = Depends(get_paper_manager),
):
    """
    Answer a question using RAG.
    
    Args:
        request: Question request with the question text and optional conversation_id.
        user_id: User ID from authentication.
        pipeline: RAG pipeline (injected dependency).
        
    Returns:
        Answer response with answer text and citations.
    """
    try:
        conversation_id = request.conversation_id
        conv_manager = get_conversation_manager()

        if not conversation_id:
            # Create new conversation if none provided
            conversation_id = conv_manager.create_conversation(user_id)
        
        logger.info(
            f"Received question (user_id={user_id}, conversation_id={conversation_id}): {request.question[:100]}..."
        )
        
        # Get conversation history (best-effort)
        try:
            conversation_history = conv_manager.get_conversation_history(user_id, conversation_id)
        except Exception as hist_err:
            logger.warning(f"Could not load conversation history for {conversation_id}: {hist_err}")
            conversation_history = []
        
        # Add user message to conversation; if conversation is missing, create a fresh one
        try:
            conv_manager.add_message(user_id, conversation_id, "user", request.question)
        except ValueError:
            logger.warning(f"Conversation {conversation_id} not found. Creating a new one.")
            conversation_id = conv_manager.create_conversation(user_id)
            conversation_history = []
            # Add message to the newly created conversation
            conv_manager.add_message(user_id, conversation_id, "user", request.question)
        
        # Classify question intent: casual, count_papers, or rag
        intent = "rag"
        try:
            intent = pipeline.generator.classify_question_intent(request.question)
        except Exception as intent_err:
            logger.warning(f"Could not classify question intent with LLM, defaulting to 'rag': {intent_err}")
        
        logger.info(
            f"Question classified as '{intent}' (user_id={user_id}, conversation_id={conversation_id}): {request.question[:100]}..."
        )
        
        # Handle casual questions (small talk, greetings, meta questions)
        if intent == "casual":
            try:
                # Generate conversational answer without retrieval
                answer = pipeline.generator.generate_conversational_answer(
                    request.question,
                    conversation_history=conversation_history,
                )
            except Exception as e:
                # Handle errors gracefully with user-friendly messages
                error_msg = str(e).lower()
                if "rate limit" in error_msg or "429" in error_msg or "quota" in error_msg:
                    logger.error(f"Rate limit/quota error for casual question: {e}")
                    answer = "Sorry, I am temporarily overloaded. Please try again in a moment."
                elif "context_window" in error_msg or "maximum context length" in error_msg:
                    logger.error(f"Context window exceeded for casual question: {e}")
                    answer = "I'm here to help! Could you rephrase your question?"
                else:
                    logger.error(f"Error generating conversational answer: {e}", exc_info=True)
                    answer = "I'm here to help! How can I assist you today?"
            
            # Save to conversation
            try:
                conv_manager.add_message(user_id, conversation_id, "assistant", answer)
            except Exception as msg_err:
                logger.warning(f"Could not append assistant casual message to conversation {conversation_id}: {msg_err}")
            
            logger.info(
                f"Casual question answered without retrieval (user_id={user_id}, conversation_id={conversation_id})"
            )
            
            return AnswerResponse(
                answer=answer,
                citations=[],  # No citations for casual questions
                conversation_id=conversation_id,
            )
        
        # Handle count_papers queries
        if intent == "count_papers":
            try:
                # Use Qdrant to get ALL distinct papers available to this user
                papers = paper_manager.list_all_papers(user_id=user_id)
            except Exception as pm_err:
                logger.error(f"Error listing all papers for count: {pm_err}", exc_info=True)
                papers = []

            paper_count = len(papers)

            if paper_count == 0:
                answer = "There are currently no papers in the knowledge base."
            elif paper_count == 1:
                answer = "There is 1 paper in the knowledge base."
            else:
                answer = f"There are {paper_count} papers in the knowledge base."

            # Record assistant message but do NOT attach citations for a pure count.
            try:
                conv_manager.add_message(user_id, conversation_id, "assistant", answer)
            except Exception as msg_err:
                logger.warning(
                    f"Could not append assistant count-papers message to conversation "
                    f"{conversation_id}: {msg_err}"
                )

            logger.info(
                f"Count-papers answered via LLM router (user_id={user_id}, conversation_id={conversation_id}, "
                f"paper_count={paper_count})"
            )

            return AnswerResponse(
                answer=answer,
                citations=[],
                conversation_id=conversation_id,
            )

        # Handle RAG questions (research/paper-related)
        try:
            # Get answer from pipeline (with user_id for Qdrant filtering)
            response: RAGResponse = pipeline.answer_question(
                request.question,
                conversation_history=conversation_history,
                user_id=user_id,
            )
            
            # Add assistant response to conversation (don't fail the whole request if this breaks)
            try:
                conv_manager.add_message(user_id, conversation_id, "assistant", response.answer)
            except Exception as msg_err:
                logger.warning(f"Could not append assistant message to conversation {conversation_id}: {msg_err}")
            
            # Log retrieval results
            top_doc_ids = [c.doc_id for c in response.citations[:3]]
            logger.info(
                f"RAG question answered (user_id={user_id}, conversation_id={conversation_id}, "
                f"top_doc_ids={top_doc_ids}, response_length={len(response.answer)})"
            )
            
            # Convert to API response format
            citations = [
                Citation(
                    doc_id=citation.doc_id,
                    title=citation.title,
                    score=citation.score,
                )
                for citation in response.citations
            ]
            
            return AnswerResponse(
                answer=response.answer,
                citations=citations,
                conversation_id=conversation_id,
            )
        except Exception as e:
            # Handle errors gracefully with user-friendly messages
            error_msg = str(e).lower()
            if "rate limit" in error_msg or "429" in error_msg or "quota" in error_msg:
                logger.error(f"Rate limit/quota error for RAG question: {e}")
                user_friendly_answer = "Sorry, I am temporarily overloaded. Please try again in a moment."
            elif "context_window" in error_msg or "maximum context length" in error_msg:
                logger.error(f"Context window exceeded for RAG question: {e}")
                user_friendly_answer = (
                    "I couldn't answer this request because the conversation is too long. "
                    "Please start a new chat or shorten your question."
                )
            else:
                logger.error(f"Error processing RAG question: {e}", exc_info=True)
                user_friendly_answer = "Sorry, I encountered an error processing your question. Please try again."
            
            # Save error message to conversation
            try:
                conv_manager.add_message(user_id, conversation_id, "assistant", user_friendly_answer)
            except Exception as msg_err:
                logger.warning(f"Could not append assistant error message to conversation {conversation_id}: {msg_err}")
            
            return AnswerResponse(
                answer=user_friendly_answer,
                citations=[],  # No citations on error
                conversation_id=conversation_id,
            )
    
    except Exception as e:
        # Handle all errors gracefully with user-friendly messages
        error_msg = str(e).lower()
        logger.error(f"Error processing question: {e}", exc_info=True)
        
        # Determine user-friendly message based on error type
        if "rate limit" in error_msg or "429" in error_msg or "quota" in error_msg:
            user_friendly_msg = "Sorry, I am temporarily overloaded. Please try again in a moment."
        elif "context_window" in error_msg or "maximum context length" in error_msg:
            user_friendly_msg = (
                "I couldn't answer this request because the conversation is too long. "
                "Please start a new chat or shorten your question."
            )
        else:
            user_friendly_msg = "Sorry, I encountered an error processing your question. Please try again."
        
        # Try to save error message to conversation if we have a conversation_id
        try:
            conv_manager = get_conversation_manager()
            if 'conversation_id' in locals() and conversation_id:
                conv_manager.add_message(user_id, conversation_id, "assistant", user_friendly_msg)
        except Exception:
            pass  # Ignore errors when saving error message
        
        # Return user-friendly error response instead of raising HTTPException
        return AnswerResponse(
            answer=user_friendly_msg,
            citations=[],
            conversation_id=request.conversation_id if hasattr(request, 'conversation_id') else None,
        )


@app.post("/rag/ask_about_paper", response_model=AnswerResponse)
def ask_about_paper(
    request: AskAboutPaperRequest,
    user_id: str = Depends(get_user_id),
    pipeline: RAGPipeline = Depends(get_rag_pipeline),
):
    """
    Ask a question about a specific paper.
    
    Args:
        request: Request with doc_id, question, and optional conversation_id.
        user_id: User ID from authentication.
        pipeline: RAG pipeline (injected dependency).
        
    Returns:
        Answer response with answer text and citations.
    """
    try:
        conversation_id = request.conversation_id
        if not conversation_id:
            conv_manager = get_conversation_manager()
            conversation_id = conv_manager.create_conversation(user_id)
        
        logger.info(
            f"Received question about paper {request.doc_id} "
            f"(user_id={user_id}, conversation_id={conversation_id}): {request.question[:100]}..."
        )
        
        # Get conversation history
        conv_manager = get_conversation_manager()
        conversation_history = conv_manager.get_conversation_history(user_id, conversation_id)
        
        # Add user message
        conv_manager.add_message(user_id, conversation_id, "user", request.question)
        
        # Get answer from pipeline (filtered to specific paper, with user_id)
        response: RAGResponse = pipeline.answer_question(
            request.question,
            doc_id_filter=request.doc_id,
            conversation_history=conversation_history,
            user_id=user_id,
        )
        
        # Add assistant response
        conv_manager.add_message(user_id, conversation_id, "assistant", response.answer)
        
        logger.info(
            f"Question about paper answered (user_id={user_id}, doc_id={request.doc_id}, "
            f"conversation_id={conversation_id}, response_length={len(response.answer)})"
        )
        
        citations = [
            Citation(
                doc_id=citation.doc_id,
                title=citation.title,
                score=citation.score,
            )
            for citation in response.citations
        ]
        
        return AnswerResponse(
            answer=response.answer,
            citations=citations,
            conversation_id=conversation_id,
        )
    
    except Exception as e:
        logger.error(f"Error processing question about paper: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error processing question about paper: {str(e)}"
        )


@app.get("/papers/exists", response_model=PaperExistsResponse)
def check_paper_exists(
    doc_id: Optional[str] = Query(None),
    doi: Optional[str] = Query(None),
    title: Optional[str] = Query(None),
    user_id: str = Depends(get_user_id),
    paper_manager = Depends(get_paper_manager),
):
    """
    Check if a paper exists in the database.
    
    Args:
        doc_id: Document ID.
        doi: DOI.
        title: Title.
        user_id: User ID from authentication.
        paper_manager: Paper manager (injected dependency).
        
    Returns:
        PaperExistsResponse indicating if paper exists and how it was matched.
    """
    try:
        if not any([doc_id, doi, title]):
            raise HTTPException(
                status_code=400,
                detail="At least one of doc_id, doi, or title must be provided"
            )
        
        exists, matched_doc_id, reason = paper_manager.check_paper_exists(
            doc_id=doc_id,
            doi=doi,
            title=title,
            user_id=user_id,
        )
        
        logger.info(f"Paper existence check (user_id={user_id}): exists={exists}, reason={reason}")
        
        return PaperExistsResponse(
            exists=exists,
            matched_doc_id=matched_doc_id,
            reason=reason,
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error checking paper existence: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error checking paper existence: {str(e)}"
        )


@app.post("/papers/upload", response_model=PaperUploadResponse)
async def upload_paper(
    file: Optional[UploadFile] = File(None),
    url: Optional[str] = Form(None),
    doi: Optional[str] = Form(None),
    arxiv_id: Optional[str] = Form(None),
    title: Optional[str] = Form(None),
    authors: Optional[str] = Form(None),
    categories: Optional[str] = Form(None),
    user_id: str = Depends(get_user_id),
    paper_manager = Depends(get_paper_manager),
):
    """
    Upload a new paper to the knowledge base.
    
    Can accept either:
    - A PDF file upload
    - A URL/DOI/arXiv ID to download the paper
    
    Args:
        file: PDF file (optional if url/arxiv_id provided).
        url: URL to PDF (optional if file provided).
        doi: DOI (optional).
        arxiv_id: arXiv ID (optional).
        title: Title (optional, will be extracted from PDF if not provided).
        authors: Authors (optional).
        categories: Categories (optional).
        paper_manager: Paper manager (injected dependency).
        
    Returns:
        PaperUploadResponse indicating success or if paper already exists.
    """
    try:
        pdf_bytes = None
        doc_id = None
        
        # Determine source and get PDF bytes
        if file:
            # PDF file upload
            if file.content_type not in ["application/pdf", "application/x-pdf"]:
                raise HTTPException(
                    status_code=400,
                    detail="File must be a PDF"
                )
            pdf_bytes = await file.read()
            logger.info(f"Received PDF file upload: {file.filename}")
            
            # Generate doc_id from filename or UUID
            if arxiv_id:
                doc_id = arxiv_id
            else:
                doc_id = str(uuid.uuid4())
        
        elif arxiv_id:
            # Download from arXiv
            doc_id, pdf_bytes = paper_manager.process_arxiv_id(arxiv_id)
            logger.info(f"Downloading paper from arXiv: {arxiv_id}")
        
        elif url:
            # Download from URL
            pdf_bytes = paper_manager.download_pdf_from_url(url)
            doc_id = str(uuid.uuid4())
            logger.info(f"Downloading paper from URL: {url}")
        
        else:
            raise HTTPException(
                status_code=400,
                detail="Either file, url, or arxiv_id must be provided"
            )
        
        # Check if paper already exists for this user
        exists, existing_id, reason = paper_manager.check_paper_exists(
            doc_id=doc_id,
            doi=doi,
            title=title,
            user_id=user_id,
            arxiv_id=arxiv_id,
        )
        
        if exists:
            logger.info(f"Paper already exists for user {user_id}: {existing_id} (matched by {reason})")
            return PaperUploadResponse(
                status="exists",
                doc_id=existing_id,
                message="This paper already exists in the database and will not be uploaded again.",
            )
        
        # Extract text from PDF
        full_text = paper_manager.extract_text_from_pdf(pdf_bytes)
        
        # Extract arXiv ID from text if not provided
        if not arxiv_id:
            # Look for arXiv ID pattern in the text (e.g., "arXiv:2301.01234" or "2301.01234")
            arxiv_pattern = re.compile(r'arxiv[:\s]+(\d{4}\.\d{4,5})', re.IGNORECASE)
            match = arxiv_pattern.search(full_text[:5000])  # Search in first 5000 chars
            if match:
                arxiv_id = match.group(1)
                logger.info(f"Extracted arXiv ID from PDF: {arxiv_id}")
        
        # Extract DOI from text if not provided
        if not doi:
            # Look for DOI pattern in the text (e.g., "DOI: 10.48550/arXiv.2512.00193" or "10.48550/arXiv.2512.00193")
            # DOI pattern: 10. followed by numbers/letters, then /, then more characters
            doi_pattern = re.compile(r'doi[:\s]*([10]\.[0-9]+/[^\s\)]+)', re.IGNORECASE)
            match = doi_pattern.search(full_text[:5000])  # Search in first 5000 chars
            if match:
                doi = match.group(1).strip()
                # Clean up DOI (remove trailing punctuation)
                doi = re.sub(r'[.,;:)\]]+$', '', doi)
                logger.info(f"Extracted DOI from PDF: {doi}")
        
        # Use provided title or extract from text
        if not title:
            title = extract_title_from_pdf_text(full_text)
        
        # Extract abstract from text if not provided
        abstract = None
        if full_text:
            # Try to find abstract section - look for "Abstract" keyword
            text_lower = full_text.lower()
            abstract_idx = text_lower.find("abstract")
            if abstract_idx != -1:
                # Extract text after "Abstract" keyword
                abstract_start = abstract_idx + len("abstract")
                # Skip common prefixes like "Abstract—", "Abstract:", etc.
                while abstract_start < len(full_text) and full_text[abstract_start] in ":—-\n ":
                    abstract_start += 1
                
                # Extract up to 2000 chars
                abstract_text = full_text[abstract_start:abstract_start + 2000]
                
                # Try to find end of abstract (look for keywords like "introduction", "1.", "keywords", etc.)
                end_markers = ["\n1.", "\n2.", "\nintroduction", "\nkeywords", "\n1 introduction", "\n2 introduction"]
                for marker in end_markers:
                    marker_idx = abstract_text.lower().find(marker.lower())
                    if marker_idx > 100:  # At least 100 chars
                        abstract_text = abstract_text[:marker_idx]
                        break
                
                # Clean up and limit
                abstract = abstract_text.strip()
                # Remove excessive whitespace
                abstract = " ".join(abstract.split())
                # Limit to 1000 chars
                if len(abstract) > 1000:
                    abstract = abstract[:1000] + "..."
        
        # Add paper to Qdrant (user-specific)
        added_doc_id = paper_manager.add_paper(
            user_id=user_id,
            doc_id=doc_id,
            title=title,
            full_text=full_text,
            categories=categories,
            authors=authors,
            doi=doi,
            abstract=abstract,
            arxiv_id=arxiv_id,
        )
        
        logger.info(f"Successfully added paper for user {user_id}: {added_doc_id}")
        
        return PaperUploadResponse(
            status="added",
            doc_id=added_doc_id,
            message="Paper successfully added to your knowledge base.",
        )
    
    except HTTPException:
        raise
    except ValueError as e:
        logger.error(f"Value error during paper upload: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error uploading paper: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error uploading paper: {str(e)}"
        )


@app.get("/papers/{doc_id}", response_model=PaperMetadata)
def get_paper_metadata(
    doc_id: str,
    user_id: str = Depends(get_user_id),
    paper_manager = Depends(get_paper_manager),
):
    """
    Get metadata for a paper.
    
    Args:
        doc_id: Document ID.
        user_id: User ID from authentication.
        paper_manager: Paper manager (injected dependency).
        
    Returns:
        PaperMetadata with paper information.
    """
    try:
        metadata = paper_manager.get_paper_metadata(doc_id, user_id=user_id)
        
        if not metadata:
            raise HTTPException(
                status_code=404,
                detail=f"Paper with doc_id '{doc_id}' not found"
            )
        
        logger.info(f"Retrieved metadata for paper (user_id={user_id}): {doc_id}")
        
        return PaperMetadata(**metadata)
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving paper metadata: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving paper metadata: {str(e)}"
        )


@app.get("/papers/{doc_id}/pdf")
def get_paper_pdf(
    doc_id: str,
    user_id: str = Depends(get_user_id),
    paper_manager = Depends(get_paper_manager),
):
    """
    Get PDF for a paper (redirect or stream).
    
    Args:
        doc_id: Document ID.
        user_id: User ID from authentication.
        paper_manager: Paper manager (injected dependency).
        
    Returns:
        Redirect to PDF URL or stream PDF file.
    """
    try:
        metadata = paper_manager.get_paper_metadata(doc_id, user_id=user_id)
        
        if not metadata:
            raise HTTPException(
                status_code=404,
                detail=f"Paper with doc_id '{doc_id}' not found"
            )
        
        pdf_url = metadata.get("pdf_url")
        
        if not pdf_url:
            raise HTTPException(
                status_code=404,
                detail=f"PDF URL not available for paper '{doc_id}'"
            )
        
        logger.info(f"Redirecting to PDF for paper (user_id={user_id}): {doc_id}")
        
        # Redirect to PDF URL
        return RedirectResponse(url=pdf_url)
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving paper PDF: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving paper PDF: {str(e)}"
        )


@app.post("/papers/{doc_id}/summary", response_model=PaperSummaryResponse)
def get_paper_summary(
    doc_id: str,
    user_id: str = Depends(get_user_id),
    pipeline: RAGPipeline = Depends(get_rag_pipeline),
    paper_manager = Depends(get_paper_manager),
):
    """
    Generate a summary for a paper.
    
    Args:
        doc_id: Document ID.
        user_id: User ID from authentication.
        pipeline: RAG pipeline (injected dependency).
        paper_manager: Paper manager (injected dependency).
        
    Returns:
        PaperSummaryResponse with summary.
    """
    try:
        metadata = paper_manager.get_paper_metadata(doc_id, user_id=user_id)
        
        if not metadata:
            raise HTTPException(
                status_code=404,
                detail=f"Paper with doc_id '{doc_id}' not found"
            )
        
        title = metadata.get("title", "Unknown Title")
        abstract = metadata.get("abstract", "")
        
        # Build context from abstract and retrieve some chunks
        question = "Summarize the main contributions, methods, and results of this paper."
        
        # Retrieve chunks from this paper (with user_id filtering)
        response: RAGResponse = pipeline.answer_question(
            question,
            doc_id_filter=doc_id,
            k=5,
            user_id=user_id,
        )
        
        # Use the answer as summary
        summary = response.answer
        
        # If we have an abstract, we can mention it
        source = "abstract+chunks" if abstract else "chunks"
        
        logger.info(f"Generated summary for paper (user_id={user_id}): {doc_id}")
        
        return PaperSummaryResponse(
            doc_id=doc_id,
            title=title,
            summary=summary,
            source=source,
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating paper summary: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error generating paper summary: {str(e)}"
        )


@app.get("/search", response_model=SearchResponse)
def search_papers(
    q: str = Query(..., description="Search query (title or DOI)"),
    max_results: int = Query(10, ge=1, le=100, description="Maximum number of results"),
    user_id: str = Depends(get_user_id),
    paper_manager = Depends(get_paper_manager),
):
    """
    Search papers by title or DOI (NOT semantic/RAG search).
    This endpoint is for finding specific papers, not for answering questions.
    
    Args:
        q: Search query (paper title or DOI).
        max_results: Maximum number of results.
        user_id: User ID from authentication.
        paper_manager: Paper manager (injected dependency).
        
    Returns:
        SearchResponse with search results.
    """
    try:
        logger.info(f"Paper search query (user_id={user_id}): {q[:100]}... (max_results={max_results})")
        
        # Use title/DOI search (NOT semantic/RAG)
        matches = paper_manager.search_papers_by_title_doi(
            query=q,
            user_id=user_id,
            limit=max_results,
        )
        
        # Convert to SearchResult format
        results = []
        for match in matches:
            doc_id = match["doc_id"]
            
            # Get full metadata for arxiv_id
            metadata = paper_manager.get_paper_metadata(doc_id, user_id=user_id)
            arxiv_id = None
            if metadata:
                # Extract arxiv_id from doc_id
                if doc_id.startswith("arXiv:"):
                    arxiv_id = doc_id
                elif doc_id and "." in doc_id and len(doc_id.split(".")) == 2:
                    # Format: YYYY.NNNN
                    arxiv_id = f"arXiv:{doc_id}"
            
            results.append(SearchResult(
                doc_id=doc_id,
                title=match["title"],
                snippet=None,  # No snippet for title/DOI search
                score=match.get("score"),
                match_type=match.get("match_type"),
                doi=match.get("doi"),
                arxiv_id=arxiv_id,
                year=match.get("year"),
            ))
        
        # Build response
        if len(results) == 0:
            message = (
                "No papers were found matching this title or DOI in the current database. "
                "Try entering the exact title or DOI. To ask content-related questions, use the chat assistant instead."
            )
        else:
            message = None
        
        logger.info(f"Paper search returned {len(results)} results for user {user_id}")
        
        return SearchResponse(
            query=q,
            results=results,
            total=len(results),
            message=message,
        )
    
    except Exception as e:
        logger.error(f"Error searching papers: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error searching papers: {str(e)}"
        )


@app.get("/conversations")
def list_conversations(user_id: str = Depends(get_user_id)):
    """List all conversations for the authenticated user."""
    try:
        conv_manager = get_conversation_manager()
        conversations = conv_manager.list_conversations(user_id)
        logger.info(f"Listed {len(conversations)} conversations for user {user_id}")
        return {"conversations": conversations}
    except Exception as e:
        logger.error(f"Error listing conversations: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error listing conversations: {str(e)}"
        )


@app.get("/conversations/{conversation_id}/messages")
def get_conversation_messages(
    conversation_id: str,
    user_id: str = Depends(get_user_id),
):
    """Get full message history for a specific conversation."""
    try:
        conv_manager = get_conversation_manager()
        messages = conv_manager.get_conversation_history(user_id, conversation_id)
        return {"messages": messages}
    except Exception as e:
        logger.error(f"Error getting conversation messages: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error getting conversation messages: {str(e)}"
        )


@app.delete("/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: str,
    user_id: str = Depends(get_user_id),
):
    """Delete a specific conversation."""
    try:
        conv_manager = get_conversation_manager()
        deleted = conv_manager.delete_conversation(user_id, conversation_id)
        
        if not deleted:
            raise HTTPException(
                status_code=404,
                detail=f"Conversation '{conversation_id}' not found"
            )
        
        logger.info(f"Deleted conversation {conversation_id} for user {user_id}")
        return {"status": "deleted", "conversation_id": conversation_id}
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting conversation: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error deleting conversation: {str(e)}"
        )


@app.delete("/conversations")
def delete_all_conversations(user_id: str = Depends(get_user_id)):
    """Delete all conversations for the authenticated user."""
    try:
        conv_manager = get_conversation_manager()
        count = conv_manager.delete_all_conversations(user_id)
        logger.info(f"Deleted all {count} conversations for user {user_id}")
        return {"status": "deleted", "count": count}
    except Exception as e:
        logger.error(f"Error deleting all conversations: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Error deleting all conversations: {str(e)}"
        )


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    """Serve the login/registration page."""
    return templates.TemplateResponse("login.html", {"request": request})


@app.get("/change-password", response_class=HTMLResponse)
def change_password_page(request: Request, user_id: Optional[str] = Depends(get_optional_user_id)):
    """Serve the change password page (requires authentication)."""
    if not user_id:
        return RedirectResponse(url="/login")
    return templates.TemplateResponse("change_password.html", {"request": request})


@app.get("/app", response_class=HTMLResponse)
def rag_ui(request: Request, user_id: Optional[str] = Depends(get_optional_user_id)):
    """Serve the chat web UI (no specific conversation)."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/app/{conversation_id}", response_class=HTMLResponse)
def rag_ui_conversation(request: Request, conversation_id: str, user_id: Optional[str] = Depends(get_optional_user_id)):
    """Serve the chat web UI for a specific conversation ID."""
    # Frontend will read conversation_id from the URL path
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/about", response_class=HTMLResponse)
def about_page(request: Request):
    """Serve the About/Documentation page."""
    return templates.TemplateResponse("about.html", {"request": request})


@app.get("/upload", response_class=HTMLResponse)
def upload_page(request: Request, user_id: Optional[str] = Depends(get_optional_user_id)):
    """Serve the Upload page. Authentication is optional - frontend will handle login prompts."""
    return templates.TemplateResponse("upload.html", {"request": request})


@app.get("/")
def root():
    """Root endpoint - redirects to main app."""
    return RedirectResponse(url="/app")


@app.get("/api", response_model=dict)
def api_info():
    """API information endpoint."""
    return {
        "name": "ResearchAssist-RAG API",
        "version": "0.1.0",
        "endpoints": {
            "health": "/health",
            "ask": "/rag/ask",
            "ask_about_paper": "/rag/ask_about_paper",
            "ui": "/app",
            "about": "/about",
            "upload": "/upload",
            "papers": {
                "exists": "/papers/exists",
                "upload": "/papers/upload",
                "get": "/papers/{doc_id}",
                "pdf": "/papers/{doc_id}/pdf",
                "summary": "/papers/{doc_id}/summary",
            },
            "search": "/search",
            "conversations": {
                "list": "/conversations",
                "delete": "/conversations/{conversation_id}",
                "delete_all": "/conversations",
            },
        },
    }

