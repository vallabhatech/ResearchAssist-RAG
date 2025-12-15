#!/usr/bin/env python3
"""RAG evaluation script."""
import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import (
    QA_EVAL_SET_PATH,
    RETRIEVAL_K,
)
from src.api.qdrant_dependencies import get_rag_pipeline
from src.rag.evaluator import load_qa_eval_set, evaluate_rag_pipeline, print_evaluation_report

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    """Run RAG evaluation."""
    logger.info("Loading RAG pipeline (Qdrant-based) for evaluation")
    pipeline = get_rag_pipeline()
    
    # Load QA eval set
    logger.info(f"Loading QA evaluation set from {QA_EVAL_SET_PATH}")
    qa_set = load_qa_eval_set(QA_EVAL_SET_PATH)
    logger.info(f"Loaded {len(qa_set)} questions")
    
    # Run evaluation
    logger.info("Running evaluation...")
    metrics = evaluate_rag_pipeline(pipeline, qa_set, k=RETRIEVAL_K)
    
    # Print report
    print_evaluation_report(metrics)


if __name__ == "__main__":
    main()

