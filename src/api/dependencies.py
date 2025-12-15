"""Legacy dependency module (kept for backwards compatibility).

The main application now uses Qdrant-based dependencies in
`src.api.qdrant_dependencies`. This module is intentionally minimal
and should not be used for new code.
"""

from src.api.qdrant_dependencies import get_rag_pipeline, get_paper_manager  # noqa: F401

