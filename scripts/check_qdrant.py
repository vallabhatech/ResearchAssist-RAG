#!/usr/bin/env python3
"""Check Qdrant connection and collections."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.qdrant_indexer import get_qdrant_client
from src.config.settings import QDRANT_URL, QDRANT_COLLECTION_PAPERS, QDRANT_COLLECTION_CONVERSATIONS
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Check Qdrant status."""
    try:
        print(f"Connecting to Qdrant at {QDRANT_URL}...")
        client = get_qdrant_client()
        
        print(f"✓ Connected to Qdrant successfully!")
        print("")
        
        # Check collections
        collections = client.get_collections().collections
        collection_names = [c.name for c in collections]
        
        print(f"Collections found: {len(collection_names)}")
        for name in collection_names:
            try:
                info = client.get_collection(name)
                print(f"  - {name}: {info.points_count} points")
            except Exception as e:
                print(f"  - {name}: Error getting info - {e}")
        
        print("")
        
        # Check required collections
        if QDRANT_COLLECTION_PAPERS not in collection_names:
            print(f"⚠ Warning: Collection '{QDRANT_COLLECTION_PAPERS}' not found")
            print("  Run 'python scripts/ingest_dataset.py' to create it")
        else:
            info = client.get_collection(QDRANT_COLLECTION_PAPERS)
            print(f"✓ Papers collection: {info.points_count} points")
        
        if QDRANT_COLLECTION_CONVERSATIONS not in collection_names:
            print(f"✓ Conversations collection will be created on first use")
        else:
            info = client.get_collection(QDRANT_COLLECTION_CONVERSATIONS)
            print(f"✓ Conversations collection: {info.points_count} points")
        
        print("")
        print("✓ Qdrant is ready!")
        return 0
        
    except Exception as e:
        print(f"✗ Error connecting to Qdrant: {e}")
        print("")
        print("Troubleshooting:")
        print("  1. Check your .env file has QDRANT_URL and QDRANT_API_KEY")
        print("  2. Verify your Qdrant Cloud cluster is running")
        print("  3. Check your API key is correct")
        print("  4. Make sure your cluster URL starts with https://")
        return 1


if __name__ == "__main__":
    sys.exit(main())
