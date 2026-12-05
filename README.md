# ResearchAssist-RAG: LLM-based Question Answering over Scientific Articles

> **Development status:** This project remains a prototype and has not been verified against a live Qdrant instance or model service in this update. Set a unique `JWT_SECRET_KEY` of at least 32 characters before logging in. Passwords are stored using salted PBKDF2; legacy SHA-256 hashes are upgraded on successful login. Existing accounts that do not log in retain their legacy hashes until they do.

The RAG pipeline now rejects blank questions and invalid query embeddings, propagates Qdrant search failures, and limits retrieved text to 16,000 characters before generation. Citation IDs are restricted to documents actually included in that bounded context and are deduplicated. This is a character budget, not a model-token guarantee. Retrieved text is untrusted; LLM citations are not proof of factual support and should be checked against the original paper.

Indexing retains the existing shared point IDs and uses the existing user-upload ID convention for user-specific documents. Back up Qdrant before changing or reindexing data. No live Qdrant or LLM integration has been verified for this change.

Run the offline test suite with `python -m pytest -q` and lint with `ruff check .`. These tests mock external services; passing them does not establish retrieval quality or production readiness.

## 🚀 Try It Online

**Interactive Demo**: [https://huggingface.co/spaces/AeinKoupaei/researchassist-rag](https://huggingface.co/spaces/AeinKoupaei/researchassist-rag)

You can interact with the live application on Hugging Face Spaces:
- 💬 **Chat Interface**: Ask questions about scientific papers
- 🔍 **Paper Search**: Search for papers by title or DOI
- 📤 **Upload Papers**: Add new papers to the knowledge base
- 📄 **Paper Details**: View paper metadata and download PDFs
- 🎯 **Paper-Specific Q&A**: Ask questions about specific papers

The availability of this third-party demo has not been verified.

## Project Overview

ResearchAssist-RAG is an end-to-end system that:
- Ingests arXiv metadata (titles, abstracts, categories)
- Builds text chunks from documents
- Computes embeddings using sentence-transformers
- Uploads embeddings and metadata to a Qdrant vector database
- Implements a RAG pipeline (retrieval + LLM generation)
- Provides a FastAPI REST API for querying
- Features a modern web UI with multi-chat sessions
- Supports uploading new papers to extend the knowledge base
- Is containerized with Docker

## Features

### 💬 Multi-Chat Sessions
- Create and manage multiple separate chat sessions
- Each conversation maintains its own context
- Switch between chats easily using the sidebar
- Delete individual chats or clear all conversations

### 🔍 Paper Search
- Search by title or DOI (exact and fuzzy matching)
- Works for both pre-loaded and user-uploaded papers
- Semantic search over the knowledge base
- View search results with paper metadata

### 📄 Paper Management
- Upload PDF files directly
- Add papers by arXiv ID (automatic download)
- Add papers by URL or DOI
- Robust duplicate detection (by arXiv ID, DOI, or title)
- View detailed metadata for any paper
- Direct links to arXiv pages and PDFs
- Generate summaries of papers using the RAG pipeline

### 💡 Interactive Citations
- Citations in answers are clickable
- View paper details in a modal
- Download PDFs directly
- Generate summaries on demand
- Ask questions about specific papers

## Tech Stack

- **LLM/RAG**: OpenAI GPT models (configurable)
- **Embeddings**: sentence-transformers (all-MiniLM-L6-v2 by default)
- **Vector Database**: Qdrant (with user isolation support)
- **API Framework**: FastAPI
- **Data Processing**: pandas, pyarrow
- **Text Splitting**: LangChain
- **Authentication**: JWT-based authentication with user registration/login
- **Password Hashing**: Salted PBKDF2-HMAC-SHA256; legacy hashes migrate at login
- **Containerization**: Docker

## Architecture

The system follows this flow:

```
arXiv JSON → Loader → Cleaned DataFrame → Chunker → Text Chunks
                                                         ↓
Qdrant Collection ← Qdrant Indexer ← Embeddings ← Embedder ← Chunks
                                                         ↓
FastAPI ← RAG Pipeline ← Generator ← Qdrant Retriever ← Query
```

1. **Ingestion**: Raw arXiv JSON is loaded, cleaned, and split into chunks
2. **Embedding**: Chunks are embedded using sentence-transformers
3. **Indexing**: Embeddings and metadata are stored in a Qdrant collection
4. **Retrieval**: User queries are embedded and searched in Qdrant
5. **Generation**: Retrieved chunks are passed to an LLM to generate answers with citations
6. **API**: FastAPI serves the RAG pipeline via REST endpoints

## Quick Start

### Prerequisites

- Python 3.10 or higher
- Qdrant instance (local Docker or Qdrant Cloud)
- OpenAI API key (for LLM generation)

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/vallabhatech/ResearchAssist-RAG.git
   cd ResearchAssist-RAG
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**:
   Create a `.env` file:
   ```bash
   OPENAI_API_KEY=your_api_key_here
   QDRANT_URL=http://localhost:6333
   QDRANT_API_KEY=your_qdrant_key  # Optional, for Qdrant Cloud
   JWT_SECRET_KEY=<unique-random-secret-at-least-32-characters>  # Required for JWT authentication
   ```

### Setting up Qdrant

```bash
# Option 1: Using Docker (recommended for local)
docker run --rm -p 6333:6333 -p 6334:6334 qdrant/qdrant

# Option 2: Use Qdrant Cloud
# Sign up at https://cloud.qdrant.io and get your cluster URL
```

### Building the Index

After Qdrant is running, build the vector index:

```bash
python -m scripts.ingest_dataset
```

### Running the API

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`.

### Using the Web UI

Once the API is running, open the web UI at:
- **Root**: `http://localhost:8000/` (redirects to /app)
- **Chat Interface**: `http://localhost:8000/app` (requires login)
- **Login/Register**: `http://localhost:8000/login`
- **Upload Papers**: `http://localhost:8000/upload` (requires login)
- **Change Password**: `http://localhost:8000/change-password` (requires login)
- **About**: `http://localhost:8000/about`
- **API Docs**: `http://localhost:8000/docs`

**Note**: You need to register and login before using the chat or uploading papers. The system will prompt you to login when needed.

## Project Structure

```
researchassist-rag/
├── README.md
├── Dockerfile
├── requirements.txt
├── pyproject.toml
├── app.py
├── src/
│   ├── api/
│   │   ├── main.py              # FastAPI application
│   │   ├── schemas.py           # Pydantic models
│   │   ├── auth.py              # Authentication helpers
│   │   ├── jwt_auth.py          # JWT token management
│   │   ├── user_manager.py      # User management (registration, login)
│   │   ├── qdrant_dependencies.py
│   │   └── qdrant_paper_manager.py
│   ├── config/
│   │   └── settings.py          # Configuration
│   ├── ingestion/
│   │   ├── loader_arxiv.py
│   │   ├── chunker.py
│   │   ├── embedder.py
│   │   └── qdrant_indexer.py
│   ├── rag/
│   │   ├── pipeline.py         # RAG pipeline
│   │   ├── generator.py         # LLM generation
│   │   └── qdrant_retriever.py # Vector retrieval
│   └── web/
│       └── templates/           # HTML templates
│           ├── index.html        # Main chat UI
│           ├── upload.html       # Upload page
│           ├── about.html        # About page
│           ├── login.html        # Login/Registration page
│           └── change_password.html  # Change password page
└── scripts/
    ├── ingest_dataset.py
    └── update_paper_metadata.py
```

## Configuration

Configuration is managed through environment variables. Key settings:

- `OPENAI_API_KEY`: OpenAI API key (required)
- `OPENAI_MODEL`: Model name (default: `gpt-3.5-turbo`)
- `EMBEDDING_MODEL_NAME`: Embedding model (default: `sentence-transformers/all-MiniLM-L6-v2`)
- `QDRANT_URL`: Qdrant server URL (default: `http://localhost:6333`)
- `QDRANT_API_KEY`: Qdrant API key (optional, for Qdrant Cloud)
- `QDRANT_COLLECTION_PAPERS`: Papers collection name (default: `papers`)
- `QDRANT_COLLECTION_CONVERSATIONS`: Conversations collection name (default: `conversations`)
- `CHUNK_SIZE`: Size of text chunks (default: `512`)
- `CHUNK_OVERLAP`: Overlap between chunks (default: `64`)
- `RETRIEVAL_K`: Number of chunks to retrieve (default: `5`)
- `JWT_SECRET_KEY`: Unique signing secret, at least 32 characters (required for login)

## API Endpoints

### Core RAG
- `POST /rag/ask` - Ask a question (with conversation context)
- `POST /rag/ask_about_paper` - Ask about a specific paper

### Paper Management
- `GET /papers/exists` - Check if a paper exists
- `POST /papers/upload` - Upload a new paper
- `GET /papers/{doc_id}` - Get paper metadata
- `GET /papers/{doc_id}/pdf` - Get PDF (redirects to arXiv or internal)
- `POST /papers/{doc_id}/summary` - Generate paper summary

### Search
- `GET /search?q=...` - Search papers by title or DOI

### Conversations
- `GET /conversations` - List all conversations
- `GET /conversations/{id}/messages` - Get conversation history
- `DELETE /conversations/{id}` - Delete a conversation

### Authentication
- `POST /auth/register` - Register a new user
- `POST /auth/login` - Login user
- `POST /auth/logout` - Logout user
- `GET /auth/me` - Get current user information
- `POST /auth/change-password` - Change user password

### Web UI
- `GET /` - Root (redirects to /app)
- `GET /app` - Chat interface (requires authentication)
- `GET /app/{conversation_id}` - Chat interface for specific conversation
- `GET /upload` - Upload page (requires authentication)
- `GET /about` - About page
- `GET /login` - Login/Registration page
- `GET /change-password` - Change password page (requires authentication)
- `GET /docs` - API documentation (Swagger UI)

## User Authentication & Management

- **User Registration & Login**: Full user authentication system with JWT tokens
- **User-specific data**: Each user's uploaded papers and conversations are isolated
- **Shared arXiv papers**: All users can access the shared arXiv dataset
- **Password Management**: Users can change their passwords securely
- **User Profile Menu**: Dropdown menu with user info, change password, and logout options
- **Session Management**: Secure cookie-based authentication with JWT tokens

## Docker Deployment

### Build and Run

```bash
docker build -t researchassist-rag .
docker run -p 8000:7860 \
  -e OPENAI_API_KEY=your_key \
  -e QDRANT_URL=your_qdrant_url \
  -e JWT_SECRET_KEY=your_unique_secret_at_least_32_characters \
  researchassist-rag
```

### Docker Compose

```bash
docker run --rm -p 6333:6333 -p 6334:6334 qdrant/qdrant
```

## Testing

```bash
# Run tests
pytest src/tests/

# Run evaluation
python scripts/eval_rag.py
```

## License

This project is provided as-is for research and educational purposes.

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.
