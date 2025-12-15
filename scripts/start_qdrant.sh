#!/bin/bash
# Start Qdrant (works with both Docker and local installation)

echo "Starting Qdrant..."

# Check if Docker is available
if command -v docker &> /dev/null; then
    echo "Using Docker..."
    
    # Check if container already exists
    if docker ps -a --format '{{.Names}}' | grep -q "^qdrant$"; then
        echo "Starting existing Qdrant container..."
        docker start qdrant
    else
        echo "Creating new Qdrant container..."
        docker run -d \
            --name qdrant \
            -p 6333:6333 \
            -p 6334:6334 \
            -v $(pwd)/qdrant_storage:/qdrant/storage \
            qdrant/qdrant
    fi
    
    echo "✓ Qdrant started with Docker"
    echo "  API: http://localhost:6333"
    echo "  Dashboard: http://localhost:6333/dashboard"
    
# Check if Qdrant is installed locally
elif command -v qdrant &> /dev/null; then
    echo "Using local Qdrant installation..."
    
    # Check if Qdrant is already running
    if pgrep -x "qdrant" > /dev/null; then
        echo "⚠ Qdrant is already running"
    else
        echo "Starting Qdrant..."
        qdrant &
        sleep 2
    fi
    
    echo "✓ Qdrant started locally"
    echo "  API: http://localhost:6333"
    echo "  Dashboard: http://localhost:6333/dashboard"
    
else
    echo "❌ Qdrant not found!"
    echo ""
    echo "Please install Qdrant using one of these methods:"
    echo ""
    echo "Option 1: Install Docker"
    echo "  Visit: https://www.docker.com/products/docker-desktop"
    echo ""
    echo "Option 2: Install Qdrant locally (macOS)"
    echo "  bash scripts/install_qdrant_macos.sh"
    echo ""
    echo "Option 3: Use Qdrant Cloud"
    echo "  Visit: https://cloud.qdrant.io"
    echo "  Then set QDRANT_URL and QDRANT_API_KEY in .env"
    exit 1
fi

