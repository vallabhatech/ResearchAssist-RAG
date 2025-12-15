"""RAG evaluation utilities."""
import json
from pathlib import Path
from typing import List, Dict, Any
from src.rag.pipeline import RAGPipeline, RAGResponse
import logging

logger = logging.getLogger(__name__)


def load_qa_eval_set(path: str | Path) -> List[Dict[str, Any]]:
    """
    Load QA evaluation set from JSON file.
    
    Args:
        path: Path to JSON file with QA pairs.
        
    Returns:
        List of dictionaries with question, expected_keywords, and note.
    """
    path = Path(path)
    with open(path, "r") as f:
        return json.load(f)


def check_keyword_presence(text: str, keywords: List[str]) -> float:
    """
    Check what fraction of expected keywords appear in the text (case-insensitive).
    
    Args:
        text: Text to check.
        keywords: List of expected keywords.
        
    Returns:
        Fraction of keywords found (0.0 to 1.0).
    """
    if not keywords:
        return 0.0
    
    text_lower = text.lower()
    found = sum(1 for keyword in keywords if keyword.lower() in text_lower)
    return found / len(keywords)


def evaluate_rag_pipeline(
    pipeline: RAGPipeline,
    qa_set: List[Dict[str, Any]],
    k: int = 5,
) -> Dict[str, Any]:
    """
    Evaluate RAG pipeline on a QA set.
    
    Args:
        pipeline: RAG pipeline to evaluate.
        qa_set: List of QA dictionaries with question and expected_keywords.
        k: Number of chunks to retrieve.
        
    Returns:
        Dictionary with evaluation metrics.
    """
    results = []
    
    for qa_item in qa_set:
        question = qa_item["question"]
        expected_keywords = qa_item.get("expected_keywords", [])
        
        # Get answer from pipeline
        response: RAGResponse = pipeline.answer_question(question, k=k)
        
        # Check keyword presence
        keyword_score = check_keyword_presence(response.answer, expected_keywords)
        
        # Check if citations are present
        has_citations = len(response.citations) > 0
        
        # Simple relevance check: check if any retrieved titles/categories contain keywords
        title_relevance = 0.0
        if response.citations:
            all_titles = " ".join([c.title for c in response.citations])
            # Note: categories are not in Citation model, so we skip them for now
            title_relevance = check_keyword_presence(
                all_titles,
                expected_keywords,
            )
        
        results.append({
            "question": question,
            "answer_length": len(response.answer),
            "num_citations": len(response.citations),
            "keyword_score": keyword_score,
            "title_relevance": title_relevance,
            "has_citations": has_citations,
        })
    
    # Aggregate metrics
    avg_keyword_score = sum(r["keyword_score"] for r in results) / len(results)
    avg_title_relevance = sum(r["title_relevance"] for r in results) / len(results)
    avg_citations = sum(r["num_citations"] for r in results) / len(results)
    citation_rate = sum(1 for r in results if r["has_citations"]) / len(results)
    
    return {
        "num_questions": len(qa_set),
        "avg_keyword_score": avg_keyword_score,
        "avg_title_relevance": avg_title_relevance,
        "avg_citations_per_answer": avg_citations,
        "citation_rate": citation_rate,
        "detailed_results": results,
    }


def print_evaluation_report(metrics: Dict[str, Any]) -> None:
    """
    Print a formatted evaluation report.
    
    Args:
        metrics: Dictionary with evaluation metrics from evaluate_rag_pipeline.
    """
    print("=" * 60)
    print("RAG Evaluation Report")
    print("=" * 60)
    print(f"Number of questions: {metrics['num_questions']}")
    print(f"Average keyword score: {metrics['avg_keyword_score']:.3f}")
    print(f"Average title relevance: {metrics['avg_title_relevance']:.3f}")
    print(f"Average citations per answer: {metrics['avg_citations_per_answer']:.2f}")
    print(f"Citation rate: {metrics['citation_rate']:.1%}")
    print("=" * 60)
    print("\nDetailed Results:")
    print("-" * 60)
    
    for i, result in enumerate(metrics["detailed_results"], 1):
        print(f"\nQuestion {i}: {result['question']}")
        print(f"  Keyword score: {result['keyword_score']:.3f}")
        print(f"  Title relevance: {result['title_relevance']:.3f}")
        print(f"  Citations: {result['num_citations']}")

