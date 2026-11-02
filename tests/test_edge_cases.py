"""Formal Edge-Case Test Suite for ReviewSense (Phase 4).
Covers:
1. Empty and whitespace-only manual reviews.
2. Extremely short reviews.
3. Duplicate reviews.
4. Empty CSV files.
5. CSV files missing the review_text column.
6. Stop-word-only reviews that produce an empty TF-IDF vocabulary.
7. Very small datasets relative to the selected GMM cluster count.
8. Invalid or unsupported input values.
9. Non-English reviews and unsupported text.
10. Missing or malformed data.
"""

import io
import unittest
import pandas as pd
import numpy as np

from src.preprocessing import clean_text, validate_manual_text, load_and_validate_csv
from src.sentiment import analyze_sentiment, enrich_with_sentiment
from src.aspects import extract_aspects_and_opinions, enrich_with_aspects
from src.clustering import GMMReviewClusterer, enrich_with_clustering


class TestFormalEdgeCases(unittest.TestCase):

    # -------------------------------------------------------------------------
    # 1. Empty and whitespace-only manual reviews
    # -------------------------------------------------------------------------
    def test_01_empty_and_whitespace_reviews(self):
        empty_cases = ["", "   ", "\t", "\n\n   \t \n", "          "]
        for case in empty_cases:
            valid, msg = validate_manual_text(case)
            self.assertFalse(valid, f"Failed on empty case: {repr(case)}")
            self.assertIn("cannot be empty", msg)

            self.assertEqual(clean_text(case), "")

            sent = analyze_sentiment(case)
            self.assertEqual(sent["label"], "Neutral")
            self.assertEqual(sent["compound"], 0.0)

            aspects = extract_aspects_and_opinions(case)
            self.assertEqual(aspects, [])

    # -------------------------------------------------------------------------
    # 2. Extremely short reviews
    # -------------------------------------------------------------------------
    def test_02_extremely_short_reviews(self):
        short_cases = ["good", "Bad", "ok", "a", "1", "nice!"]
        for case in short_cases:
            valid, msg = validate_manual_text(case)
            self.assertFalse(valid, f"Short case should be rejected: {repr(case)}")
            self.assertIn("too short", msg)

        # CSV where all reviews are single-word / short
        csv_content = "review_id,review_text\n1,Good\n2,Bad\n3,OK\n4,Nice\n"
        df, err = load_and_validate_csv(io.StringIO(csv_content))
        self.assertIsNone(df)
        self.assertIn("No usable reviews found", err)

    # -------------------------------------------------------------------------
    # 3. Duplicate reviews
    # -------------------------------------------------------------------------
    def test_03_duplicate_reviews(self):
        # 12 identical reviews
        repeated_review = "The sound quality is truly exceptional with deep punchy bass."
        texts = [repeated_review] * 12

        clusterer = GMMReviewClusterer(n_clusters=2, random_state=42)
        labels, probs, coords, meta = clusterer.fit_and_predict(texts)

        self.assertEqual(len(labels), 12)
        self.assertEqual(probs.shape, (12, 2))
        self.assertEqual(coords.shape, (12, 2))
        # Total cluster size sum must match sample count
        self.assertEqual(sum(meta["cluster_sizes"].values()), 12)

    # -------------------------------------------------------------------------
    # 4. Empty CSV files
    # -------------------------------------------------------------------------
    def test_04_empty_csv_files(self):
        # 0-byte file
        df, err = load_and_validate_csv(io.StringIO(""))
        self.assertIsNone(df)
        self.assertIn("empty", err.lower())

        # Whitespace-only file
        df, err = load_and_validate_csv(io.StringIO("   \n\n\t  \n"))
        self.assertIsNone(df)
        self.assertIn("empty", err.lower())

        # Header-only CSV with no data rows
        df, err = load_and_validate_csv(io.StringIO("review_id,review_text\n"))
        self.assertIsNone(df)
        self.assertIn("empty", err.lower())

    # -------------------------------------------------------------------------
    # 5. CSV files missing the review_text column
    # -------------------------------------------------------------------------
    def test_05_missing_review_text_column(self):
        csv_no_text = "id,customer_name,rating,feedback_notes\n1,Alice,5,Great product\n"
        df, err = load_and_validate_csv(io.StringIO(csv_no_text))
        self.assertIsNone(df)
        self.assertIn("Missing required column 'review_text'", err)
        self.assertIn("customer_name", err)

        # Verify case-insensitive matching works for supported aliases
        csv_alias = "ID,Review\n1,The battery life is outstanding and durable.\n"
        df, err = load_and_validate_csv(io.StringIO(csv_alias))
        self.assertIsNone(err)
        self.assertEqual(len(df), 1)

    # -------------------------------------------------------------------------
    # 6. Stop-word-only reviews that produce an empty TF-IDF vocabulary
    # -------------------------------------------------------------------------
    def test_06_stop_word_only_reviews(self):
        stopword_texts = [
            "the is an in",
            "it was not to",
            "by for on at",
            "of that this with",
            "which who whom these",
        ]
        clusterer = GMMReviewClusterer(n_clusters=2)
        with self.assertRaises(ValueError) as ctx:
            clusterer.fit_and_predict(stopword_texts)

        self.assertIn("TF-IDF vocabulary is empty", str(ctx.exception))

    # -------------------------------------------------------------------------
    # 7. Very small datasets relative to the selected GMM cluster count
    # -------------------------------------------------------------------------
    def test_07_small_dataset_relative_to_k(self):
        texts = [
            "Great audio quality and clear treble.",
            "Terrible customer service and broken plastic hinge.",
        ]
        # Requesting 3 clusters with only 2 samples
        clusterer = GMMReviewClusterer(n_clusters=3)
        with self.assertRaises(ValueError) as ctx:
            clusterer.fit_and_predict(texts)

        self.assertIn("less than the requested number of clusters", str(ctx.exception))

        # Boundary condition: N == K (3 samples, K=3)
        texts_3 = texts + ["Comfortable earcups with soft memory foam."]
        labels, probs, coords, meta = clusterer.fit_and_predict(texts_3)
        self.assertEqual(len(labels), 3)
        self.assertEqual(probs.shape, (3, 3))

    # -------------------------------------------------------------------------
    # 8. Invalid or unsupported input values
    # -------------------------------------------------------------------------
    def test_08_invalid_input_types(self):
        invalid_inputs = [None, 12345, True, 3.14159, ["list"], {"dict": 1}, object()]
        for val in invalid_inputs:
            valid, msg = validate_manual_text(val)
            self.assertFalse(valid, f"Should reject type {type(val)}")

            cleaned = clean_text(val)
            self.assertEqual(cleaned, "")

            sent = analyze_sentiment(val)
            self.assertEqual(sent["label"], "Neutral")
            self.assertEqual(sent["compound"], 0.0)

            aspects = extract_aspects_and_opinions(val)
            self.assertEqual(aspects, [])

    # -------------------------------------------------------------------------
    # 9. Non-English reviews and unsupported text
    # -------------------------------------------------------------------------
    def test_09_non_english_and_unsupported_text(self):
        # Foreign non-Latin scripts
        chinese_review = "耳机音质非常好"
        hindi_review = "यह हेडफोन बहुत अच्छा है"
        arabic_review = "سماعات ممتازة جدا"
        emoji_review = "😀 🎉 🔥 👍 🎧"
        symbol_review = "!@#$%^&*()_+={};:<>?"

        for non_eng in [chinese_review, hindi_review, arabic_review, emoji_review, symbol_review]:
            valid, msg = validate_manual_text(non_eng)
            self.assertFalse(valid, f"Should reject non-Latin or symbol text: {non_eng}")

            cleaned = clean_text(non_eng)
            self.assertEqual(cleaned, "")

        # Mixed language text (English keywords with foreign terms)
        mixed_review = "The sound quality is 耳机音质 and the bass is fantastic."
        cleaned_mixed = clean_text(mixed_review)
        self.assertIn("sound quality", cleaned_mixed)
        self.assertIn("bass", cleaned_mixed)

        aspects_mixed = extract_aspects_and_opinions(mixed_review)
        detected_names = [a["aspect"] for a in aspects_mixed]
        self.assertIn("Sound Quality", detected_names)

    # -------------------------------------------------------------------------
    # 10. Missing or malformed data
    # -------------------------------------------------------------------------
    def test_10_missing_and_malformed_data(self):
        # CSV with null, empty, literal 'nan', and valid rows mixed
        csv_mixed = (
            "review_id,review_text\n"
            "1,The battery life is incredible lasting thirty hours.\n"
            "2,\n"
            "3,   \n"
            "4,NaN\n"
            "5,null\n"
            "6,None\n"
            "7,Super comfortable fit with soft ear cushions.\n"
            "8,Short\n"
            "9,Outstanding noise cancellation blocks all subway rumble.\n"
        )
        df, err = load_and_validate_csv(io.StringIO(csv_mixed))
        self.assertIsNone(err)
        self.assertIsNotNone(df)

        # Only rows 1, 7, 9 have >= 2 valid cleaned words
        self.assertEqual(len(df), 3)
        self.assertListEqual(df["review_id"].tolist(), [1, 7, 9])

        # Test batch enrichment on the sanitized DataFrame
        df_sent = enrich_with_sentiment(df)
        df_aspects = enrich_with_aspects(df_sent)
        self.assertEqual(len(df_aspects), 3)
        self.assertIn("aspects_summary", df_aspects.columns)


if __name__ == "__main__":
    unittest.main()
