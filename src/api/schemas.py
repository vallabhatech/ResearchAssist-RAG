"""Pydantic schemas for FastAPI requests and responses."""
from pydantic import BaseModel, Field, field_validator
from typing import List, Optional


class QuestionRequest(BaseModel):
    """Request schema for asking a question."""
    question: str = Field(min_length=1, max_length=10000)
    conversation_id: Optional[str] = None

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


class Citation(BaseModel):
    """Citation to a source document."""
    doc_id: str
    title: str
    score: Optional[float] = None


class AnswerResponse(BaseModel):
    """Response schema for RAG answer."""
    answer: str
    citations: List[Citation]
    conversation_id: Optional[str] = None


class PaperMetadata(BaseModel):
    """Paper metadata response."""
    doc_id: str
    title: str
    abstract: Optional[str] = None
    categories: Optional[str] = None
    arxiv_url: Optional[str] = None
    pdf_url: Optional[str] = None
    doi: Optional[str] = None
    authors: Optional[str] = None


class PaperExistsRequest(BaseModel):
    """Request to check if paper exists."""
    doc_id: Optional[str] = None
    doi: Optional[str] = None
    title: Optional[str] = None


class PaperExistsResponse(BaseModel):
    """Response for paper existence check."""
    exists: bool
    matched_doc_id: Optional[str] = None
    reason: str


class PaperUploadRequest(BaseModel):
    """Request to upload paper via link/identifier."""
    url: Optional[str] = None
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    title: Optional[str] = None
    authors: Optional[str] = None
    categories: Optional[str] = None


class PaperUploadResponse(BaseModel):
    """Response for paper upload."""
    status: str  # "added", "exists", "error"
    doc_id: Optional[str] = None
    message: str


class PaperSummaryRequest(BaseModel):
    """Request for paper summary."""
    doc_id: str


class PaperSummaryResponse(BaseModel):
    """Response for paper summary."""
    doc_id: str
    title: str
    summary: str
    source: str  # "abstract" or "abstract+chunks"


class SearchRequest(BaseModel):
    """Request for search."""
    q: str
    category: Optional[str] = None
    max_results: Optional[int] = 10


class SearchResult(BaseModel):
    """Single search result."""
    doc_id: str
    title: str
    snippet: Optional[str] = None  # Optional for title/DOI search
    score: Optional[float] = None
    match_type: Optional[str] = None  # "exact_title", "starts_with_title", "contains_title", "exact_doi", "contains_doi"
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    year: Optional[int] = None


class SearchResponse(BaseModel):
    """Response for search."""
    query: str
    results: List[SearchResult]
    total: int
    message: Optional[str] = None  # Message when no results found


class AskAboutPaperRequest(BaseModel):
    """Request to ask about a specific paper."""
    doc_id: str
    question: str
    conversation_id: Optional[str] = None


class ConversationMessage(BaseModel):
    """Single message in a conversation."""
    role: str  # "user" or "assistant"
    content: str
    timestamp: Optional[str] = None


class ConversationInfo(BaseModel):
    """Information about a conversation."""
    conversation_id: str
    display_name: str
    message_count: int


class RegisterRequest(BaseModel):
    """Request schema for user registration."""
    username: str
    email: str
    password: str


class LoginRequest(BaseModel):
    """Request schema for user login."""
    username: str
    password: str


class AuthResponse(BaseModel):
    """Response schema for authentication."""
    success: bool
    message: str
    token: Optional[str] = None
    user_id: Optional[str] = None
    username: Optional[str] = None


class UserInfo(BaseModel):
    """User information."""
    user_id: str
    username: str
    email: str
    created_at: Optional[str] = None


class ChangePasswordRequest(BaseModel):
    """Request schema for changing password."""
    old_password: str
    new_password: str


class ChangePasswordResponse(BaseModel):
    """Response schema for changing password."""
    success: bool
    message: str

