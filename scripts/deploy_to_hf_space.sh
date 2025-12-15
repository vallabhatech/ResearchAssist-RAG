#!/bin/bash
# Script to deploy ResearchAssist-RAG to Hugging Face Space
# Usage: ./scripts/deploy_to_hf_space.sh

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Configuration
PROJECT_DIR="/Users/aeinkoupaei/Desktop/Projects/ResearchAssist-RAG"
SPACE_REPO_DIR="/Users/aeinkoupaei/Desktop/Projects/researchassist-rag"
SPACE_URL="https://huggingface.co/spaces/AeinKoupaei/researchassist-rag"

echo -e "${GREEN}🚀 ResearchAssist-RAG Deployment Script${NC}"
echo "=========================================="
echo ""

# Step 1: Check if Space repo exists
if [ ! -d "$SPACE_REPO_DIR" ]; then
    echo -e "${YELLOW}⚠️  Space repository not found. Cloning...${NC}"
    cd "$(dirname $SPACE_REPO_DIR)"
    git clone "$SPACE_URL"
    cd "$SPACE_REPO_DIR"
else
    echo -e "${GREEN}✅ Space repository found${NC}"
    cd "$SPACE_REPO_DIR"
    git pull origin main || true
fi

# Step 2: Backup old version (optional)
echo ""
echo -e "${YELLOW}📦 Creating backup branch...${NC}"
git checkout -b backup-$(date +%Y%m%d-%H%M%S) 2>/dev/null || echo "Backup branch already exists or not needed"
git checkout main

# Step 3: Copy project files
echo ""
echo -e "${GREEN}📋 Copying project files...${NC}"

# Essential files
cp "$PROJECT_DIR/Dockerfile" .
cp "$PROJECT_DIR/requirements.txt" .
cp "$PROJECT_DIR/pyproject.toml" .
cp "$PROJECT_DIR/README.md" .

# Create app.py if it doesn't exist
if [ ! -f "app.py" ]; then
    cat > app.py << 'EOF'
"""Entry point for Hugging Face Spaces."""
import os
import uvicorn
from src.api.main import app

if __name__ == "__main__":
    port = int(os.getenv("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
EOF
    echo "Created app.py"
fi

# Copy source code
echo "Copying src/ directory..."
rm -rf src/
cp -r "$PROJECT_DIR/src/" .

# Copy .dockerignore if exists
if [ -f "$PROJECT_DIR/.dockerignore" ]; then
    cp "$PROJECT_DIR/.dockerignore" .
fi

# Step 4: Create/update README.md for Space
echo ""
echo -e "${GREEN}📝 Creating Space README...${NC}"
cat > README.md << 'EOF'
---
title: ResearchAssist-RAG
emoji: 🔬
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
sdk_version: 3.0.0
---

# ResearchAssist-RAG

**LLM-based Question Answering over Scientific Articles from arXiv**

A production-ready RAG (Retrieval-Augmented Generation) system that answers questions about scientific articles using:
- **Qdrant** vector database for semantic search
- **Sentence Transformers** for embeddings
- **OpenAI GPT** for answer generation
- **FastAPI** for the web interface

## Features

- 🔍 **Semantic Search**: Find relevant papers using natural language queries
- 💬 **Multi-Chat Sessions**: Manage multiple conversation threads
- 📄 **Paper Upload**: Add new papers via PDF upload or arXiv ID
- 📊 **Citation Support**: Answers include proper citations to source papers
- 🎯 **Paper-Specific Q&A**: Ask questions about specific papers

## How It Works

1. **Ingestion**: Papers are chunked and embedded using sentence transformers
2. **Storage**: Embeddings stored in Qdrant vector database
3. **Retrieval**: User queries are embedded and matched against paper chunks
4. **Generation**: Retrieved context + query → LLM generates answer with citations

## Usage

### Web Interface
- **Main App**: `/app` - Chat interface
- **Upload Papers**: `/upload` - Add new papers
- **About**: `/about` - Documentation

### API Endpoints
- **Health Check**: `/health`
- **API Docs**: `/docs` (Swagger UI)
- **Ask Question**: `POST /rag/ask`
- **Search Papers**: `GET /search?q=query`

## Configuration

The app requires the following environment variables (set in Space settings):

### Required
- `QDRANT_URL` - Qdrant database URL (e.g., `https://your-cluster.qdrant.io`)
- `QDRANT_API_KEY` - Qdrant API key (if using Qdrant Cloud)
- `OPENAI_API_KEY` - OpenAI API key for LLM

### Optional
- `OPENAI_MODEL` - Model name (default: `gpt-3.5-turbo`)
- `EMBEDDING_MODEL_NAME` - Embedding model (default: `sentence-transformers/all-MiniLM-L6-v2`)
- `QDRANT_COLLECTION_PAPERS` - Collection name (default: `papers`)

## Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment variables
export QDRANT_URL=http://localhost:6333
export OPENAI_API_KEY=your_key

# Run API server
uvicorn src.api.main:app --reload
```

## Architecture

- **Backend**: FastAPI (Python)
- **Vector DB**: Qdrant
- **Embeddings**: Sentence Transformers
- **LLM**: OpenAI GPT
- **Frontend**: Jinja2 templates + vanilla JavaScript

## License

MIT License - See LICENSE file for details
EOF

# Step 5: Create .gitignore if not exists
if [ ! -f ".gitignore" ]; then
    echo ""
    echo -e "${GREEN}📝 Creating .gitignore...${NC}"
    cat > .gitignore << 'EOF'
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
ENV/
.venv

# Environment
.env
.env.local

# IDE
.vscode/
.idea/
*.swp
*.swo

# Data (too large for git)
data/raw/
artifacts/
*.parquet

# Logs
*.log
logs/

# OS
.DS_Store
Thumbs.db
EOF
fi

# Step 6: Show status
echo ""
echo -e "${GREEN}📊 Files ready for commit:${NC}"
git status --short

# Step 7: Ask for confirmation
echo ""
echo -e "${YELLOW}⚠️  Ready to commit and push to Space?${NC}"
echo "This will trigger a rebuild of your Space."
read -p "Continue? (y/n) " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]; then
    # Commit changes
    echo ""
    echo -e "${GREEN}💾 Committing changes...${NC}"
    git add .
    git commit -m "Deploy advanced ResearchAssist-RAG with Qdrant and FastAPI

- Migrated from basic prototype to production-ready version
- Added Qdrant vector database integration
- Implemented FastAPI backend with Jinja2 templates
- Added paper upload, search, and multi-chat features
- Configured for Hugging Face Spaces Docker deployment"

    # Push to Space
    echo ""
    echo -e "${GREEN}🚀 Pushing to Hugging Face Space...${NC}"
    git push origin main

    echo ""
    echo -e "${GREEN}✅ Deployment initiated!${NC}"
    echo ""
    echo "Next steps:"
    echo "1. Go to: $SPACE_URL"
    echo "2. Click 'Logs' tab to monitor build"
    echo "3. Set environment variables in Settings → Variables"
    echo "4. Wait for build to complete (~10-20 minutes)"
    echo "5. Test the app at: $SPACE_URL/app"
else
    echo ""
    echo -e "${YELLOW}⚠️  Deployment cancelled. Files are ready but not pushed.${NC}"
    echo "You can manually commit and push when ready:"
    echo "  cd $SPACE_REPO_DIR"
    echo "  git add ."
    echo "  git commit -m 'Deploy new version'"
    echo "  git push origin main"
fi

echo ""
echo -e "${GREEN}✨ Done!${NC}"

