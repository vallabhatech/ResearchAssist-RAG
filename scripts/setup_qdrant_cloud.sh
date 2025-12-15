#!/bin/bash
# Setup guide for Qdrant Cloud (Free tier available)

echo "=========================================="
echo "Qdrant Cloud Setup Guide"
echo "=========================================="
echo ""
echo "Since Docker is not available, we recommend using Qdrant Cloud:"
echo ""
echo "1. Sign up for free at: https://cloud.qdrant.io"
echo "2. Create a free cluster"
echo "3. Get your cluster URL and API key"
echo "4. Add them to your .env file:"
echo ""
echo "   QDRANT_URL=https://your-cluster.qdrant.io"
echo "   QDRANT_API_KEY=your-api-key-here"
echo ""
echo "=========================================="
echo ""
echo "Alternative: Install Docker Desktop"
echo "  Visit: https://www.docker.com/products/docker-desktop"
echo "  Then run: bash scripts/setup_qdrant.sh"
echo ""

