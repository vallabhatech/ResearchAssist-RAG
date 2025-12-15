"""Legacy in-process vector indexer (no longer used).

The ingestion pipeline now builds and uploads embeddings directly
to Qdrant via `src.ingestion.qdrant_indexer`. This module remains
only for historical reference and should not be used by new code.
"""
