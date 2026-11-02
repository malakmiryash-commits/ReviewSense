"""Clustering Module for ReviewSense.
Implements TF-IDF vectorization, TruncatedSVD dimensionality reduction,
and Gaussian Mixture Model (GMM) soft clustering with posterior probabilities.
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.mixture import GaussianMixture


class GMMReviewClusterer:
    """Manages the NLP-to-GMM pipeline:
    TF-IDF Vectorization -> TruncatedSVD Reduction -> Gaussian Mixture Model Fitting.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        max_features: int = 400,
        svd_components: int = 6,
        random_state: int = 42,
    ):
        self.n_clusters = n_clusters
        self.max_features = max_features
        self.svd_components = svd_components
        self.random_state = random_state

        self.vectorizer: Optional[TfidfVectorizer] = None
        self.svd: Optional[TruncatedSVD] = None
        self.svd_2d: Optional[TruncatedSVD] = None
        self.gmm: Optional[GaussianMixture] = None
        self.feature_names: List[str] = []

    def fit_and_predict(
        self, texts: List[str]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        """Fits the vectorizer, SVD, and GMM on the provided review texts.

        Args:
            texts: List of cleaned or raw review strings.

        Returns:
            Tuple of:
            - cluster_labels: np.ndarray of shape (N,) with assigned cluster index
            - probabilities: np.ndarray of shape (N, K) with posterior probabilities
            - coords_2d: np.ndarray of shape (N, 2) for 2D visualization
            - metadata: Dict containing model info, cluster sizes, top terms, BIC, AIC
        """
        n_samples = len(texts)
        if n_samples < self.n_clusters:
            raise ValueError(
                f"Number of usable reviews ({n_samples}) is less than the requested "
                f"number of clusters ({self.n_clusters}). Please increase review count or reduce clusters."
            )

        # 1. TF-IDF Feature Extraction
        try:
            self.vectorizer = TfidfVectorizer(
                stop_words="english",
                max_features=self.max_features,
                ngram_range=(1, 2),
                min_df=1,
                sublinear_tf=True,
            )
            tfidf_matrix = self.vectorizer.fit_transform(texts)
            self.feature_names = self.vectorizer.get_feature_names_out().tolist()
        except ValueError as e:
            if "empty vocabulary" in str(e).lower():
                raise ValueError("TF-IDF vocabulary is empty. The input reviews contain only stop words or symbols.")
            raise

        if len(self.feature_names) == 0:
            raise ValueError("TF-IDF vocabulary is empty. The input reviews contain only stop words or symbols.")

        # 2. Dimensionality Reduction (TruncatedSVD for GMM stability)
        # Ensure svd_components is strictly < min(n_samples, n_features)
        max_possible_dim = max(1, min(n_samples - 1, tfidf_matrix.shape[1] - 1))
        actual_svd_dim = min(self.svd_components, max_possible_dim)
        
        self.svd = TruncatedSVD(n_components=actual_svd_dim, random_state=self.random_state)
        reduced_features = self.svd.fit_transform(tfidf_matrix)

        # 2D projection for visualization
        if max_possible_dim >= 2:
            self.svd_2d = TruncatedSVD(n_components=2, random_state=self.random_state)
            coords_2d = self.svd_2d.fit_transform(tfidf_matrix)
        else:
            coords_2d = np.hstack([reduced_features[:, :1], np.zeros((n_samples, 1))])

        # 3. Gaussian Mixture Model Fitting
        # Using covariance_type='diag' and reg_covar to prevent singular covariance matrices
        self.gmm = GaussianMixture(
            n_components=self.n_clusters,
            covariance_type="diag",
            reg_covar=1e-3,
            max_iter=200,
            random_state=self.random_state,
        )
        self.gmm.fit(reduced_features)

        # Posterior membership probabilities gamma_ik
        probabilities = self.gmm.predict_proba(reduced_features)
        # Cluster assignment via argmax
        cluster_labels = np.argmax(probabilities, axis=1)

        # Compute cluster keywords using TF-IDF representation
        cluster_keywords = self._extract_cluster_keywords(tfidf_matrix, cluster_labels)

        # Model diagnostics
        bic = float(self.gmm.bic(reduced_features))
        aic = float(self.gmm.aic(reduced_features))

        metadata = {
            "n_clusters": self.n_clusters,
            "n_samples": n_samples,
            "vocabulary_size": len(self.feature_names),
            "reduced_dimensions": actual_svd_dim,
            "cluster_keywords": cluster_keywords,
            "bic": round(bic, 2),
            "aic": round(aic, 2),
            "cluster_sizes": {int(k): int(np.sum(cluster_labels == k)) for k in range(self.n_clusters)},
        }

        return cluster_labels, probabilities, coords_2d, metadata

    def _extract_cluster_keywords(
        self, tfidf_matrix, cluster_labels: np.ndarray, top_n: int = 6
    ) -> Dict[int, List[str]]:
        """Finds top characteristic words for each cluster based on average TF-IDF weights."""
        cluster_keywords: Dict[int, List[str]] = {}
        dense_tfidf = tfidf_matrix.toarray()
        feature_names = np.array(self.feature_names)

        for k in range(self.n_clusters):
            idx = np.where(cluster_labels == k)[0]
            if len(idx) > 0:
                mean_tfidf = np.mean(dense_tfidf[idx], axis=0)
                top_indices = np.argsort(mean_tfidf)[::-1][:top_n]
                # Filter out terms with zero TF-IDF
                valid_indices = [i for i in top_indices if mean_tfidf[i] > 0]
                cluster_keywords[k] = feature_names[valid_indices].tolist()
            else:
                cluster_keywords[k] = []

        return cluster_keywords


def enrich_with_clustering(
    df: pd.DataFrame,
    text_column: str = "cleaned_review",
    n_clusters: int = 3,
    max_features: int = 400,
    svd_components: int = 6,
) -> Tuple[pd.DataFrame, Dict[str, Any], GMMReviewClusterer]:
    """Runs the complete clustering pipeline on a DataFrame.

    Adds columns:
    - 'cluster_id'
    - 'cluster_label_name' (e.g., 'Cluster 0: [sound, bass, clarity]')
    - 'top_probability' (highest posterior probability for the assigned cluster)
    - 'all_probabilities' (list of probabilities for all clusters)
    - 'coord_x', 'coord_y' (2D projection coordinates)
    """
    df = df.copy()
    texts = df[text_column].tolist()

    clusterer = GMMReviewClusterer(
        n_clusters=n_clusters,
        max_features=max_features,
        svd_components=svd_components,
    )
    labels, probs, coords_2d, metadata = clusterer.fit_and_predict(texts)

    df["cluster_id"] = labels
    df["coord_x"] = np.round(coords_2d[:, 0], 4)
    df["coord_y"] = np.round(coords_2d[:, 1], 4)
    df["top_probability"] = np.round(np.max(probs, axis=1), 4)
    df["all_probabilities"] = [list(np.round(p, 4)) for p in probs]

    # Add descriptive label based on top terms
    keywords = metadata["cluster_keywords"]
    df["cluster_label_name"] = df["cluster_id"].apply(
        lambda cid: f"Cluster {cid} ({', '.join(keywords.get(cid, [])[:3])})"
        if keywords.get(cid) else f"Cluster {cid}"
    )

    return df, metadata, clusterer
