"""Preprocessing and data validation utilities for ReviewSense.
Handles manual input validation, CSV loading, schema verification, and text cleaning.
"""

from __future__ import annotations

import re
from typing import Tuple, Optional
import pandas as pd


def clean_text(text: str) -> str:
    """Normalizes raw review text for NLP feature extraction.
    
    Performs:
    - Lowercasing
    - URL and email removal
    - Special character filtering (keeps standard alphanumeric and essential punctuation)
    - Whitespace normalization
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    cleaned = text.lower()
    
    # Remove URLs and web links
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)
    
    # Remove emails
    cleaned = re.sub(r"\S+@\S+", " ", cleaned)
    
    # Remove excessive punctuation and special symbols, keep basic letters/numbers/spaces
    cleaned = re.sub(r"[^a-z0-9\s.,'!?\-]", " ", cleaned)
    
    # Collapse multiple whitespaces
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def validate_manual_text(text: Any) -> Tuple[bool, str]:
    """Validates single manual review input.
    
    Returns:
        (is_valid, error_or_success_message)
    """
    if not isinstance(text, str) or not text.strip():
        return False, "Review text cannot be empty. Please enter at least one sentence."
    
    cleaned = clean_text(text)
    words = cleaned.split()
    if len(words) < 2:
        return False, "Review is too short. Please enter a meaningful review with at least 2 words."
    
    return True, "Valid review input."


def load_and_validate_csv(file_source) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Loads and validates a review dataset from an uploaded file or file path.
    
    Ensures:
    - File is a valid CSV
    - Contains required 'review_text' column (case-insensitive)
    - Drops blank or unusable review rows
    - Ensures auto-generated review_id if missing
    - Generates 'cleaned_review' while preserving 'original_review'
    
    Returns:
        (DataFrame, None) on success, or (None, error_message) on failure.
    """
    try:
        if isinstance(file_source, str):
            df = pd.read_csv(file_source)
        else:
            df = pd.read_csv(file_source)
    except pd.errors.EmptyDataError:
        return None, "The uploaded CSV file is empty (0 bytes or no columns)."
    except UnicodeDecodeError:
        try:
            if hasattr(file_source, "seek"):
                file_source.seek(0)
            df = pd.read_csv(file_source, encoding="latin1")
        except pd.errors.EmptyDataError:
            return None, "The uploaded CSV file is empty (0 bytes or no columns)."
        except Exception as e:
            return None, f"Could not decode CSV file: {str(e)}"
    except Exception as e:
        return None, f"Invalid or malformed CSV file: {str(e)}"

    if df.empty:
        return None, "The uploaded CSV file is empty."

    # Identify review column case-insensitively
    target_col = None
    for col in df.columns:
        if str(col).strip().lower() in ("review_text", "review", "reviews", "text", "comment"):
            target_col = col
            break

    if target_col is None:
        available_cols = ", ".join([f"'{c}'" for c in df.columns])
        return None, (
            f"Missing required column 'review_text'. Found columns: [{available_cols}]. "
            "Please ensure your CSV has a 'review_text' column."
        )

    # Standardize column name
    df = df.rename(columns={target_col: "original_review"})
    
    # Drop null / NaN review rows
    df = df.dropna(subset=["original_review"]).copy()
    
    # Cast to string and drop rows with empty/whitespace reviews
    df["original_review"] = df["original_review"].astype(str).str.strip()
    df = df[df["original_review"].str.len() > 0].copy()
    df = df[~df["original_review"].str.lower().isin(["nan", "null", "none"])].copy()
    
    # Clean text
    df["cleaned_review"] = df["original_review"].apply(clean_text)
    
    # Remove rows where cleaned text is trivial or empty
    df = df[df["cleaned_review"].str.split().str.len() >= 2].copy()
    
    if df.empty:
        return None, "No usable reviews found in the CSV after trimming and cleaning."

    # Ensure review_id exists
    id_col = None
    for col in df.columns:
        if str(col).strip().lower() in ("review_id", "id"):
            id_col = col
            break
            
    if id_col is None:
        df["review_id"] = range(1, len(df) + 1)
    else:
        df = df.rename(columns={id_col: "review_id"})

    df.reset_index(drop=True, inplace=True)
    return df, None
