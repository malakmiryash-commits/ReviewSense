"""Sentiment Analysis Module using NLTK VADER.
Provides sentiment scoring, classification, and batch dataframe processing.
"""

from __future__ import annotations

from typing import Dict, Any, List
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import pandas as pd


# Ensure VADER lexicon is downloaded safely without user intervention
def _ensure_vader_downloaded() -> None:
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)


_ensure_vader_downloaded()
_vader = SentimentIntensityAnalyzer()


def analyze_sentiment(text: str) -> Dict[str, Any]:
    """Analyzes the sentiment of a single review string.
    
    Returns:
        Dict containing:
            - 'label': 'Positive' | 'Negative' | 'Neutral'
            - 'compound': float (-1.0 to 1.0)
            - 'pos': float
            - 'neu': float
            - 'neg': float
    """
    if not isinstance(text, str) or not text.strip():
        return {
            "label": "Neutral",
            "compound": 0.0,
            "pos": 0.0,
            "neu": 1.0,
            "neg": 0.0,
        }

    scores = _vader.polarity_scores(text)
    compound = scores["compound"]

    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    return {
        "label": label,
        "compound": round(compound, 4),
        "pos": round(scores["pos"], 4),
        "neu": round(scores["neu"], 4),
        "neg": round(scores["neg"], 4),
    }


def enrich_with_sentiment(df: pd.DataFrame, text_column: str = "original_review") -> pd.DataFrame:
    """Enriches a pandas DataFrame with sentiment scores and labels.
    
    Adds columns:
    - 'sentiment_label'
    - 'sentiment_score' (compound)
    - 'sentiment_pos'
    - 'sentiment_neu'
    - 'sentiment_neg'
    """
    df = df.copy()
    sentiments = df[text_column].apply(analyze_sentiment).tolist()
    
    df["sentiment_label"] = [s["label"] for s in sentiments]
    df["sentiment_score"] = [s["compound"] for s in sentiments]
    df["sentiment_pos"] = [s["pos"] for s in sentiments]
    df["sentiment_neu"] = [s["neu"] for s in sentiments]
    df["sentiment_neg"] = [s["neg"] for s in sentiments]
    
    return df
