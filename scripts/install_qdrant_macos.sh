#!/bin/bash
# Install Qdrant on macOS using Homebrew

echo "Installing Qdrant on macOS..."

# Check if Homebrew is installed
if ! command -v brew &> /dev/null; then
    echo "❌ Homebrew not found. Please install Homebrew first:"
    echo "   /bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\""
    exit 1
fi

echo "✓ Homebrew found"

# Install Qdrant
echo "Installing Qdrant..."
brew install qdrant

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ Qdrant installed successfully!"
    echo ""
    echo "To start Qdrant, run:"
    echo "  qdrant"
    echo ""
    echo "Or run it in the background:"
    echo "  qdrant &"
    echo ""
    echo "Qdrant will be available at:"
    echo "  - API: http://localhost:6333"
    echo "  - Dashboard: http://localhost:6333/dashboard"
else
    echo "❌ Failed to install Qdrant"
    exit 1
fi

