"""Integration and unit tests for ReviewSense modules and pipeline."""

import os
import unittest
import pandas as pd
import numpy as np

from src.preprocessing import clean_text, validate_manual_text, load_and_validate_csv
from src.sentiment import analyze_sentiment, enrich_with_sentiment
from src.aspects import extract_aspects_and_opinions, enrich_with_aspects, ASPECT_TAXONOMY
from src.clustering import GMMReviewClusterer, enrich_with_clustering
from src.visualizations import (
    plot_sentiment_distribution,
    plot_aspect_frequencies,
    plot_cluster_sizes,
    plot_cluster_scatter_2d,
    plot_posterior_probabilities,
)


class TestReviewSensePipeline(unittest.TestCase):

    def setUp(self):
        self.sample_csv_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "data", "sample_reviews.csv"
        )

    def test_text_cleaning(self):
        raw = "Great battery life! Check out https://example.com/test & email us at help@test.com!!!"
        cleaned = clean_text(raw)
        self.assertNotIn("https", cleaned)
        self.assertNotIn("help@test.com", cleaned)
        self.assertIn("great battery life", cleaned)

    def test_manual_validation(self):
        valid, msg = validate_manual_text("")
        self.assertFalse(valid)

        valid, msg = validate_manual_text("word")
        self.assertFalse(valid)

        valid, msg = validate_manual_text("Great headphones with crystal clear sound.")
        self.assertTrue(valid)

    def test_csv_loading_and_validation(self):
        df, err = load_and_validate_csv(self.sample_csv_path)
        self.assertIsNone(err)
        self.assertIsNotNone(df)
        self.assertGreaterEqual(len(df), 20)
        self.assertIn("original_review", df.columns)
        self.assertIn("cleaned_review", df.columns)

    def test_sentiment_analysis(self):
        pos_res = analyze_sentiment("The sound quality is truly exceptional and amazing!")
        self.assertEqual(pos_res["label"], "Positive")
        self.assertGreater(pos_res["compound"], 0.05)

        neg_res = analyze_sentiment("Terrible build quality, cheap plastic and broke immediately.")
        self.assertEqual(neg_res["label"], "Negative")
        self.assertLess(neg_res["compound"], -0.05)

    def test_aspect_extraction(self):
        text = "The battery life is incredible lasting 40 hours, but the earcups clamp hard and hurt my ears."
        aspects = extract_aspects_and_opinions(text)
        detected_names = [a["aspect"] for a in aspects]
        
        self.assertIn("Battery & Power", detected_names)
        self.assertIn("Comfort & Ergonomics", detected_names)

        battery_asp = next(a for a in aspects if a["aspect"] == "Battery & Power")
        self.assertEqual(battery_asp["polarity"], "Positive")

        comfort_asp = next(a for a in aspects if a["aspect"] == "Comfort & Ergonomics")
        self.assertEqual(comfort_asp["polarity"], "Negative")

    def test_clustering_and_probabilities(self):
        df, _ = load_and_validate_csv(self.sample_csv_path)
        df = enrich_with_sentiment(df)
        df = enrich_with_aspects(df)

        K = 3
        df_clustered, meta, clusterer = enrich_with_clustering(df, n_clusters=K)

        self.assertEqual(meta["n_clusters"], K)
        self.assertIn("cluster_id", df_clustered.columns)
        self.assertIn("top_probability", df_clustered.columns)
        self.assertIn("all_probabilities", df_clustered.columns)

        # Check probability distributions
        for probs in df_clustered["all_probabilities"]:
            self.assertEqual(len(probs), K)
            self.assertAlmostEqual(sum(probs), 1.0, places=2)

        # Check 2D coordinates
        self.assertIn("coord_x", df_clustered.columns)
        self.assertIn("coord_y", df_clustered.columns)

    def test_visualizations(self):
        df, _ = load_and_validate_csv(self.sample_csv_path)
        df = enrich_with_sentiment(df)
        df = enrich_with_aspects(df)
        df, meta, _ = enrich_with_clustering(df, n_clusters=3)

        fig1 = plot_sentiment_distribution(df)
        self.assertIsNotNone(fig1)

        fig2 = plot_aspect_frequencies(df)
        self.assertIsNotNone(fig2)

        fig3 = plot_cluster_sizes(meta)
        self.assertIsNotNone(fig3)

        fig4 = plot_cluster_scatter_2d(df, meta)
        self.assertIsNotNone(fig4)

        fig5 = plot_posterior_probabilities(df, 3)
        self.assertIsNotNone(fig5)


if __name__ == "__main__":
    unittest.main()

