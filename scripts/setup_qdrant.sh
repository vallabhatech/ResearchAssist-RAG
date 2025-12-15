#!/bin/bash
# Setup script for Qdrant (local development)

echo "Setting up Qdrant for ResearchAssist-RAG..."

# Check if Docker is available
if command -v docker &> /dev/null; then
    echo "Starting Qdrant with Docker..."
    docker run -d \
        --name qdrant \
        -p 6333:6333 \
        -p 6334:6334 \
        -v $(pwd)/qdrant_storage:/qdrant/storage \
        qdrant/qdrant
    
    echo "Qdrant is running at http://localhost:6333"
    echo "Dashboard: http://localhost:6333/dashboard"
    echo ""
    echo "To stop Qdrant: docker stop qdrant"
    echo "To remove Qdrant: docker rm qdrant"
else
    echo "Docker not found. Please install Docker or run Qdrant manually."
    echo ""
    echo "Alternative: Install Qdrant locally or use Qdrant Cloud"
    echo "See: https://qdrant.tech/documentation/quick-start/"
fi

