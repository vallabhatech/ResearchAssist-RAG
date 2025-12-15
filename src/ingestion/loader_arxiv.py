"""Loader for arXiv metadata JSON dataset."""
import json
import pandas as pd
from pathlib import Path
from typing import Optional
import logging

logger = logging.getLogger(__name__)


def load_arxiv_dataset(path: str | Path) -> pd.DataFrame:
    """
    Load and clean arXiv metadata from JSON file.
    
    The JSON file has one JSON object per line (JSONL format).
    
    Args:
        path: Path to the arXiv metadata JSON file.
        
    Returns:
        DataFrame with columns: id, title, abstract, categories, full_text.
    """
    path = Path(path)
    
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    
    logger.info(f"Loading arXiv dataset from {path}")
    
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            if line_num % 100000 == 0:
                logger.info(f"Processed {line_num} lines...")
            
            line = line.strip()
            if not line:
                continue
            
            try:
                record = json.loads(line)
                records.append(record)
            except json.JSONDecodeError as e:
                logger.warning(f"Skipping invalid JSON at line {line_num}: {e}")
                continue
    
    logger.info(f"Loaded {len(records)} records from JSON")
    
    # Convert to DataFrame
    df = pd.DataFrame(records)
    
    # Extract required fields
    required_fields = ["id", "title", "abstract", "categories"]
    missing_fields = [f for f in required_fields if f not in df.columns]
    if missing_fields:
        raise ValueError(f"Missing required fields in dataset: {missing_fields}")
    
    # Select only required columns
    df = df[required_fields].copy()
    
    # Drop rows with empty or null abstracts
    initial_count = len(df)
    df = df.dropna(subset=["abstract"])
    df = df[df["abstract"].str.strip() != ""]
    logger.info(f"Dropped {initial_count - len(df)} rows with empty abstracts")
    
    # Strip and normalize whitespace
    for col in ["title", "abstract", "categories"]:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].str.replace(r"\s+", " ", regex=True)
    
    # Create full_text field
    df["full_text"] = (
        "Title: " + df["title"] + "\n\nAbstract: " + df["abstract"] + 
        "\n\nCategories: " + df["categories"]
    )
    
    logger.info(f"Final dataset size: {len(df)} documents")
    
    return df

