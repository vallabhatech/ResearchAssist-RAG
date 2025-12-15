#!/bin/bash
# Install Qdrant binary for macOS

echo "Installing Qdrant binary for macOS..."

# Detect architecture
ARCH=$(uname -m)
if [ "$ARCH" == "arm64" ] || [ "$ARCH" == "aarch64" ]; then
    QDRANT_ARCH="arm64"
    echo "Detected: Apple Silicon (arm64)"
elif [ "$ARCH" == "x86_64" ]; then
    QDRANT_ARCH="amd64"
    echo "Detected: Intel (x86_64)"
else
    echo "❌ Unsupported architecture: $ARCH"
    exit 1
fi

# Create bin directory if it doesn't exist
mkdir -p bin

# Download Qdrant
QDRANT_VERSION="v1.16.1"
QDRANT_URL="https://github.com/qdrant/qdrant/releases/download/${QDRANT_VERSION}/qdrant-${QDRANT_ARCH}-macos.tar.gz"

echo "Downloading Qdrant ${QDRANT_VERSION} from:"
echo "  $QDRANT_URL"
curl -L -o /tmp/qdrant.tar.gz "$QDRANT_URL"

if [ $? -ne 0 ]; then
    echo "❌ Failed to download Qdrant"
    exit 1
fi

# Extract
echo "Extracting..."
cd bin
tar -xzf /tmp/qdrant.tar.gz
cd ..

# Make executable
chmod +x bin/qdrant

# Clean up
rm /tmp/qdrant.tar.gz

echo ""
echo "✓ Qdrant installed successfully in ./bin/qdrant"
echo ""
echo "To start Qdrant, run:"
echo "  ./bin/qdrant"
echo ""
echo "Or use the start script:"
echo "  bash scripts/start_qdrant.sh"
echo ""
echo "Qdrant will be available at:"
echo "  - API: http://localhost:6333"
echo "  - Dashboard: http://localhost:6333/dashboard"

