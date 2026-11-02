"""Aspect and Opinion Extraction Module for ReviewSense.
Uses a transparent, rule- and keyword-based approach to detect product aspects
and associated opinion phrases in customer reviews.
"""

from __future__ import annotations

import re
from typing import Dict, List, Any, Optional
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer

_vader = SentimentIntensityAnalyzer()

# Predefined Aspect Taxonomy with synonym keywords
ASPECT_TAXONOMY: Dict[str, List[str]] = {
    "Sound Quality": [
        "sound", "audio", "bass", "treble", "volume", "clarity", 
        "acoustics", "noise cancellation", "anc", "fidelity", 
        "soundstage", "muffled", "distortion", "highs", "vocal"
    ],
    "Battery & Power": [
        "battery", "charge", "charging", "playtime", "endurance", 
        "stamina", "usb-c", "fast charging", "drain", "drains"
    ],
    "Comfort & Ergonomics": [
        "comfort", "comfortable", "fit", "earcups", "cushion", "cushions", 
        "foam", "headband", "clamp", "clamping", "ear", "ears", "lightweight", 
        "heavy", "headache", "ergonomic", "wear"
    ],
    "Build & Durability": [
        "build", "durable", "durability", "plastic", "sturdy", "hinge", 
        "aluminum", "construction", "creak", "peeling", "broken", "flimsy", 
        "solid", "material"
    ],
    "Connectivity & Call": [
        "bluetooth", "connection", "connectivity", "pair", "pairing", 
        "multipoint", "range", "latency", "mic", "microphone", "call", "calls"
    ],
    "Price & Value": [
        "price", "cost", "value", "expensive", "cheap", "overpriced", 
        "affordable", "budget", "worth", "bargain"
    ],
    "Controls & Usability": [
        "button", "buttons", "touch", "sensor", "controls", "companion app", 
        "app", "settings", "switch"
    ],
}

# Common opinion sentiment adjectives and intensifiers
POSITIVE_OPINIONS = set([
    "exceptional", "incredible", "outstanding", "great", "excellent", "superb", 
    "fantastic", "sublime", "crisp", "punchy", "balanced", "solid", "sturdy", 
    "comfortable", "pleasant", "intuitive", "impressive", "clear", "good",
    "worth", "bargain", "fast", "easy", "lifesaver", "lightweight",
])

NEGATIVE_OPINIONS = set([
    "terrible", "awful", "horrible", "cheap", "flimsy", "mediocre", "underwhelming", 
    "poor", "muffled", "loose", "annoying", "irritating", "intolerable", "defective", 
    "overpriced", "awkward", "bad", "flat", "sticky", "clamping", "drains", "drain",
    "broken", "peeling", "heavy", "headache", "tight",
])

OPINION_MODIFIERS = POSITIVE_OPINIONS | NEGATIVE_OPINIONS


def extract_aspects_and_opinions(text: str) -> List[Dict[str, Any]]:
    """Extracts detected aspects, matched keywords, context clauses, and sentiment polarities.
    
    Returns:
        List of dicts:
        [
            {
                "aspect": "Sound Quality",
                "matched_terms": ["sound quality", "bass"],
                "snippet": "...sound quality on these headphones is truly exceptional...",
                "polarity": "Positive",
                "score": 0.65
            },
            ...
        ]
    """
    if not isinstance(text, str) or not text.strip():
        return []

    cleaned_lower = text.lower()
    # Split into clauses across sentence and contrastive conjunction boundaries
    clauses = [
        c.strip() for c in re.split(
            r"[.!?]+|;\s*|,\s*(?:but|however|although|whereas|yet)\b|\b(?:but|however|although|whereas|yet)\b",
            cleaned_lower,
        ) if c.strip()
    ]
    detected_aspects: List[Dict[str, Any]] = []

    for aspect_name, keywords in ASPECT_TAXONOMY.items():
        matched_keywords = []
        snippets = []
        
        for kw in keywords:
            # Check for keyword boundary matching
            pattern = r"\b" + re.escape(kw) + r"\b"
            if re.search(pattern, cleaned_lower):
                matched_keywords.append(kw)

        if matched_keywords:
            # Locate clauses mentioning the aspect
            for clause in clauses:
                if any(re.search(r"\b" + re.escape(kw) + r"\b", clause) for kw in matched_keywords):
                    snippets.append(clause)

            # Analyze sentiment specifically of the snippet context
            context_text = " ".join(snippets) if snippets else text
            context_scores = _vader.polarity_scores(context_text)
            compound = context_scores["compound"]

            # Fallback to opinion lexicon if VADER score is neutral
            if -0.05 < compound < 0.05:
                words = set(re.findall(r"\b\w+\b", context_text))
                pos_hits = len(words & POSITIVE_OPINIONS)
                neg_hits = len(words & NEGATIVE_OPINIONS)
                if pos_hits > neg_hits:
                    compound = 0.5
                elif neg_hits > pos_hits:
                    compound = -0.5

            if compound >= 0.05:
                polarity = "Positive"
            elif compound <= -0.05:
                polarity = "Negative"
            else:
                polarity = "Neutral"

            detected_aspects.append({
                "aspect": aspect_name,
                "matched_terms": sorted(list(set(matched_keywords))),
                "snippet": snippets[0] if snippets else "",
                "polarity": polarity,
                "score": round(compound, 3),
            })

    return detected_aspects


def format_aspects_summary(aspects: List[Dict[str, Any]]) -> str:
    """Formats detected aspects into a concise human-readable summary string."""
    if not aspects:
        return "None detected"
    items = [f"{a['aspect']} ({a['polarity']})" for a in aspects]
    return "; ".join(items)


def enrich_with_aspects(df: pd.DataFrame, text_column: str = "original_review") -> pd.DataFrame:
    """Enriches a DataFrame with extracted aspects."""
    df = df.copy()
    all_aspects = df[text_column].apply(extract_aspects_and_opinions)
    df["aspects_data"] = all_aspects
    df["aspects_summary"] = all_aspects.apply(format_aspects_summary)
    df["aspect_count"] = all_aspects.apply(len)
    return df
