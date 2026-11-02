"""ReviewSense — Interactive Streamlit Application
Academic ML Micro-Project: User Review Sentiment & Aspect Grouping using GMM.
"""

from __future__ import annotations

import os
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
import streamlit as st

# Suppress joblib wmic warning on Windows environments
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

# Import modular project components without duplicating logic
from src.preprocessing import clean_text, validate_manual_text, load_and_validate_csv
from src.sentiment import analyze_sentiment, enrich_with_sentiment
from src.aspects import (
    extract_aspects_and_opinions,
    enrich_with_aspects,
    ASPECT_TAXONOMY,
)
from src.clustering import enrich_with_clustering
from src.visualizations import (
    plot_sentiment_distribution,
    plot_aspect_frequencies,
    plot_cluster_sizes,
    plot_cluster_scatter_2d,
    plot_posterior_probabilities,
    PALETTE,
)

# -----------------------------------------------------------------------------
# Streamlit Application Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="ReviewSense — Sentiment & Aspect Grouping",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Professional CSS Styling for an academic analytics dashboard
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Hero Header */
    .hero-banner {
        padding: 1.75rem 2rem;
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        border-radius: 12px;
        color: #F8FAFC;
        margin-bottom: 1.5rem;
        border: 1px solid #334155;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        color: #FFFFFF;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: #94A3B8;
        margin-top: 0.4rem;
        margin-bottom: 0;
    }

    /* Metric Cards */
    .metric-card {
        background-color: #FFFFFF;
        border-radius: 10px;
        padding: 1.1rem 1.25rem;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        text-align: center;
    }
    .metric-label {
        font-size: 0.8rem;
        text-transform: uppercase;
        font-weight: 600;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .metric-value {
        font-size: 1.7rem;
        font-weight: 700;
        color: #0F172A;
    }

    /* Sentiment Badges */
    .badge-positive {
        display: inline-block;
        background-color: #ECFDF5;
        color: #065F46;
        border: 1px solid #A7F3D0;
        padding: 3px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-negative {
        display: inline-block;
        background-color: #FEF2F2;
        color: #991B1B;
        border: 1px solid #FECACA;
        padding: 3px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-neutral {
        display: inline-block;
        background-color: #FFFBEB;
        color: #92400E;
        border: 1px solid #FDE68A;
        padding: 3px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.85rem;
    }

    /* Aspect Box */
    .aspect-card {
        background-color: #F8FAFC;
        border-left: 4px solid #3B82F6;
        padding: 0.9rem 1.1rem;
        border-radius: 6px;
        margin-bottom: 0.75rem;
        border-top: 1px solid #E2E8F0;
        border-right: 1px solid #E2E8F0;
        border-bottom: 1px solid #E2E8F0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Presets for Quick Testing in Manual Analysis
# -----------------------------------------------------------------------------
PRESET_REVIEWS = [
    (
        "🎧 Positive Audio & Battery",
        "The sound quality on these headphones is truly exceptional with deep bass and crystal clear highs. Battery life is incredible, easily lasting over 35 hours on a single charge.",
    ),
    (
        "⚠️ Mixed Audio & Flimsy Build",
        "Rich audio profile with balanced treble and punchy bass, but the build quality feels cheap and plasticky. The hinge broke after just two weeks of use.",
    ),
    (
        "❌ Negative Ergonomics & Mic",
        "Earcups are too tight and clamp hard against my ears, causing terrible headaches after thirty minutes. The microphone quality is awful during calls.",
    ),
    (
        "📶 Seamless Connectivity & ANC",
        "Pairs instantly with both my phone and laptop via multipoint Bluetooth, and the noise cancellation blocks out distracting office chatter completely.",
    ),
]


def render_sentiment_badge(label: str) -> str:
    """Renders a styled HTML badge for sentiment labels."""
    if label == "Positive":
        return '<span class="badge-positive">● Positive</span>'
    elif label == "Negative":
        return '<span class="badge-negative">● Negative</span>'
    return '<span class="badge-neutral">● Neutral</span>'


# -----------------------------------------------------------------------------
# Sidebar Navigation
# -----------------------------------------------------------------------------
NAV_SECTIONS = ["Home", "Analyse Reviews", "Results & Dashboard"]

if "current_section" not in st.session_state:
    st.session_state["current_section"] = "Home"

with st.sidebar:
    st.image(
        "https://api.iconify.design/lucide:sparkles.svg?color=%233B82F6&width=36",
        width=36,
    )
    st.title("ReviewSense")
    st.caption("Academic ML Micro-Project: GMM Soft Clustering")
    st.markdown("---")

    st.subheader("Navigation")
    current_idx = NAV_SECTIONS.index(st.session_state["current_section"])
    selected_section = st.radio(
        "Go to Section:",
        NAV_SECTIONS,
        index=current_idx,
        label_visibility="collapsed",
    )
    st.session_state["current_section"] = selected_section

    st.markdown("---")
    st.markdown(
        "**Core Machine Learning Pipeline:**\n"
        "- **VADER Lexicon:** Polarity & context sentiment\n"
        "- **Rule-Based Taxonomy:** Aspect-opinion extraction\n"
        "- **TF-IDF + TruncatedSVD:** Feature extraction\n"
        r"- **Gaussian Mixture Model (GMM):** Soft clustering ($\gamma_{ik}$)"
    )


# =============================================================================
# SECTION 1: HOME
# =============================================================================
if st.session_state["current_section"] == "Home":
    st.markdown(
        """
        <div class="hero-banner">
            <h1 class="hero-title">ReviewSense</h1>
            <p class="hero-subtitle">
                User Review Sentiment & Aspect Grouping using Gaussian Mixture Models (GMM)
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        r"""
        ### 📌 Overview & Motivation
        Standard customer sentiment analysis often compresses an entire review into a single positive, 
        neutral, or negative score. In practice, however, real customer feedback contains fine-grained 
        opinions across multiple distinct product features:
        
        > *"The sound quality is incredible, but the battery life is terrible and the earcups hurt."*
        
        **ReviewSense** demonstrates how to parse, extract, and group customer feedback effectively:
        1. **Text Normalization & Sentiment:** Cleans review text and evaluates sentiment at the review level.
        2. **Aspect & Opinion Extraction:** Identifies specific mentioned product aspects (e.g., Sound, Battery, 
           Comfort, Build, Connectivity) and detects clause-level sentiment.
        3. **Unsupervised GMM Soft Clustering:** Fits a Gaussian Mixture Model on TF-IDF features to discover 
           latent review groupings with **posterior membership probabilities** ($\gamma_{ik}$), capturing topical overlap.
        """
    )

    st.markdown("---")
    st.subheader("Workflow Architecture")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-label">Stage 1: Ingestion & Validation</div>
                <div style="font-size: 1.05rem; font-weight: 600; color: #1E293B; margin-top: 0.5rem;">
                    Input Handling & Cleaning
                </div>
                <p style="font-size: 0.85rem; color: #64748B; margin-top: 0.4rem;">
                    Accepts single manual entries or CSV uploads; validates schema, removes noise, and retains original text.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-label">Stage 2: Sentiment & Aspects</div>
                <div style="font-size: 1.05rem; font-weight: 600; color: #1E293B; margin-top: 0.5rem;">
                    Aspect & Clause Extraction
                </div>
                <p style="font-size: 0.85rem; color: #64748B; margin-top: 0.4rem;">
                    Maps customer feedback to product taxonomies and computes local opinion polarity for each aspect.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-label">Stage 3: Soft Clustering</div>
                <div style="font-size: 1.05rem; font-weight: 600; color: #1E293B; margin-top: 0.5rem;">
                    TF-IDF + SVD + GMM
                </div>
                <p style="font-size: 0.85rem; color: #64748B; margin-top: 0.4rem;">
                    Fits GMM components to compute cluster assignments, cluster sizes, and posterior probabilities.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("Ready to Start?")
    st.write(
        "Proceed to **Analyse Reviews** to test an individual review or run the full batch pipeline on a dataset."
    )
    if st.button("Proceed to Analyse Reviews →", type="primary"):
        st.session_state["current_section"] = "Analyse Reviews"
        st.rerun()


# =============================================================================
# SECTION 2: ANALYSE REVIEWS
# =============================================================================
elif st.session_state["current_section"] == "Analyse Reviews":
    st.title("📝 Analyse Reviews")
    st.write(
        "Enter a single review for instant sentiment & aspect extraction, or process a batch of reviews via CSV."
    )

    analysis_mode = st.radio(
        "Select Analysis Mode:",
        ["Manual Review Input", "Batch CSV Upload"],
        horizontal=True,
    )

    st.markdown("---")

    # -------------------------------------------------------------------------
    # Mode 1: Manual Review Input
    # -------------------------------------------------------------------------
    if analysis_mode == "Manual Review Input":
        st.subheader("Manual Review Input")
        st.write("Type or paste a customer review, or choose a preset example below:")

        preset_choice = st.selectbox(
            "Load a Preset Example:",
            ["(Custom Input)"] + [p[0] for p in PRESET_REVIEWS],
        )

        preset_val = ""
        if preset_choice != "(Custom Input)":
            for label, sample_txt in PRESET_REVIEWS:
                if label == preset_choice:
                    preset_val = sample_txt
                    break

        manual_text = st.text_area(
            "Review Text:",
            value=preset_val,
            height=120,
            placeholder="e.g., The noise cancellation is fantastic for travel, but the battery drains fast and earcups clamp tight.",
        )

        if st.button("Analyse Review", type="primary"):
            is_valid, validation_msg = validate_manual_text(manual_text)

            if not is_valid:
                st.warning(f"⚠️ {validation_msg}")
            else:
                with st.spinner("Processing text, computing sentiment, and scanning aspects..."):
                    cleaned = clean_text(manual_text)
                    sentiment = analyze_sentiment(manual_text)
                    aspects = extract_aspects_and_opinions(manual_text)

                # Save to session state
                st.session_state["single_review_result"] = {
                    "original": manual_text,
                    "cleaned": cleaned,
                    "sentiment": sentiment,
                    "aspects": aspects,
                }
                st.success("✅ Analysis complete! View the results below or visit the Results & Dashboard section.")

        # Display Single Review Results if available
        if "single_review_result" in st.session_state:
            res = st.session_state["single_review_result"]
            st.markdown("---")
            st.markdown("### Analysis Summary")

            s1, s2, s3, s4 = st.columns(4)
            with s1:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">Sentiment Polarity</div>
                        <div style="margin-top: 0.35rem;">{render_sentiment_badge(res['sentiment']['label'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with s2:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">Compound Score</div>
                        <div class="metric-value">{res['sentiment']['compound']:+.3f}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with s3:
                pos_val = int(res['sentiment']['pos'] * 100)
                neg_val = int(res['sentiment']['neg'] * 100)
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">Pos / Neg Distribution</div>
                        <div style="font-size: 1.15rem; font-weight: 700; color: #1E293B; margin-top: 0.35rem;">
                            +{pos_val}% / -{neg_val}%
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with s4:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">Aspects Detected</div>
                        <div class="metric-value">{len(res['aspects'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("#### Detected Aspects & Context Opinions")
            if not res["aspects"]:
                st.info(
                    "No predefined product aspects were detected in this review. "
                    "The review may discuss general feedback outside the consumer electronics taxonomy."
                )
            else:
                for asp in res["aspects"]:
                    badge = render_sentiment_badge(asp["polarity"])
                    terms = ", ".join(asp["matched_terms"])
                    snippet = asp["snippet"] if asp["snippet"] else res["original"]
                    st.markdown(
                        f"""
                        <div class="aspect-card">
                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.3rem;">
                                <span style="font-weight: 700; font-size: 1.05rem; color: #0F172A;">
                                    📌 {asp['aspect']}
                                </span>
                                <span>{badge} &nbsp; <small style="color: #64748B;">score: {asp['score']:+.2f}</small></span>
                            </div>
                            <div style="font-size: 0.88rem; color: #475569; margin-bottom: 0.25rem;">
                                <strong>Matched Keywords:</strong> <code>{terms}</code>
                            </div>
                            <div style="font-size: 0.88rem; color: #334155; font-style: italic; background: #FFFFFF; padding: 0.4rem 0.6rem; border-radius: 4px; border: 1px dashed #CBD5E1;">
                                "{snippet}"
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            st.caption(
                "💡 **Note on GMM Clustering:** Gaussian Mixture Models fit statistical distributions across review collections. "
                "To see GMM clustering and membership probabilities, run **Batch CSV Upload**."
            )

    # -------------------------------------------------------------------------
    # Mode 2: Batch CSV Upload
    # -------------------------------------------------------------------------
    else:
        st.subheader("Batch Review CSV Upload")
        st.write(
            "Upload a CSV file containing customer reviews, or quickly load the built-in sample dataset."
        )

        col_up, col_sample = st.columns([2, 1])

        raw_df: Optional[pd.DataFrame] = None
        validation_error: Optional[str] = None

        with col_up:
            uploaded_file = st.file_uploader(
                "Upload CSV File:",
                type=["csv"],
                help="Accepts a standard CSV file with a 'review_text' column.",
            )
            st.caption("ℹ️ Required column: `review_text` (case-insensitive). Optional column: `review_id`.")

        with col_sample:
            st.markdown("**Or use sample dataset:**")
            load_sample = st.button("Load Built-in Sample CSV (40 Reviews)", use_container_width=True)

        sample_file_path = os.path.join(os.path.dirname(__file__), "data", "sample_reviews.csv")

        if load_sample and os.path.exists(sample_file_path):
            st.session_state["loaded_file_source"] = sample_file_path
        elif uploaded_file is not None:
            st.session_state["loaded_file_source"] = uploaded_file

        file_source = st.session_state.get("loaded_file_source", None)

        if file_source is not None:
            raw_df, validation_error = load_and_validate_csv(file_source)

            if validation_error:
                st.error(f"❌ {validation_error}")
            elif raw_df is not None:
                st.success(f"✅ CSV validated successfully: **{len(raw_df)}** usable reviews loaded.")

                with st.expander("👀 Preview Loaded Reviews", expanded=False):
                    st.dataframe(
                        raw_df[["review_id", "original_review"]].head(10),
                        use_container_width=True,
                        hide_index=True,
                    )

                st.markdown("#### Clustering Configuration")
                c_k, c_feat = st.columns(2)
                with c_k:
                    n_clusters = st.slider(
                        "Number of GMM Clusters (K):",
                        min_value=2,
                        max_value=min(6, max(2, len(raw_df) - 1)),
                        value=3,
                        help="Number of Gaussian Mixture components to fit.",
                    )
                with c_feat:
                    max_features = st.slider(
                        "Max TF-IDF Features:",
                        min_value=100,
                        max_value=800,
                        value=400,
                        step=50,
                    )

                if st.button("Run Batch Pipeline & GMM Clustering", type="primary"):
                    if len(raw_df) < n_clusters:
                        st.error(
                            f"Dataset contains {len(raw_df)} reviews, fewer than requested clusters ({n_clusters})."
                        )
                    else:
                        try:
                            with st.spinner("Running full pipeline: Sentiment → Aspects → TF-IDF → SVD → GMM..."):
                                df_sent = enrich_with_sentiment(raw_df, text_column="original_review")
                                df_aspects = enrich_with_aspects(df_sent, text_column="original_review")
                                df_clustered, metadata, clusterer = enrich_with_clustering(
                                    df_aspects,
                                    text_column="cleaned_review",
                                    n_clusters=n_clusters,
                                    max_features=max_features,
                                )

                            st.session_state["batch_results"] = {
                                "df": df_clustered,
                                "metadata": metadata,
                            }
                            st.success(
                                "🎉 Full batch analysis and GMM clustering complete! "
                                "Proceed to the Results & Dashboard section."
                            )
                            if st.button("View Results & Dashboard →"):
                                st.session_state["current_section"] = "Results & Dashboard"
                                st.rerun()
                        except ValueError as ve:
                            st.error(f"❌ Clustering could not proceed: {str(ve)}")
                        except Exception as e:
                            st.error(f"❌ Unexpected processing error: {str(e)}")


# =============================================================================
# SECTION 3: RESULTS & DASHBOARD
# =============================================================================
elif st.session_state["current_section"] == "Results & Dashboard":
    st.title("📊 Results & Dashboard")

    has_batch = "batch_results" in st.session_state
    has_single = "single_review_result" in st.session_state

    if not has_batch and not has_single:
        st.info(
            "ℹ️ No analysis has been executed yet. "
            "Please go to **Analyse Reviews** to analyze a single review or upload a CSV dataset."
        )
        if st.button("Go to Analyse Reviews →", type="primary"):
            st.session_state["current_section"] = "Analyse Reviews"
            st.rerun()

    else:
        # If batch results are available, show the comprehensive dashboard
        if has_batch:
            batch_data = st.session_state["batch_results"]
            df_results: pd.DataFrame = batch_data["df"]
            metadata: Dict[str, Any] = batch_data["metadata"]

            # Top KPI Summary Cards
            k1, k2, k3, k4, k5, k6 = st.columns(6)
            pos_pct = (df_results["sentiment_label"] == "Positive").mean() * 100
            neg_pct = (df_results["sentiment_label"] == "Negative").mean() * 100
            neu_pct = (df_results["sentiment_label"] == "Neutral").mean() * 100
            total_aspects = df_results["aspect_count"].sum()

            with k1:
                st.markdown(
                    f"""<div class="metric-card"><div class="metric-label">Total Reviews</div>
                    <div class="metric-value">{len(df_results)}</div></div>""",
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    f"""<div class="metric-card"><div class="metric-label">Positive</div>
                    <div class="metric-value" style="color: #10B981;">{pos_pct:.1f}%</div></div>""",
                    unsafe_allow_html=True,
                )
            with k3:
                st.markdown(
                    f"""<div class="metric-card"><div class="metric-label">Negative</div>
                    <div class="metric-value" style="color: #EF4444;">{neg_pct:.1f}%</div></div>""",
                    unsafe_allow_html=True,
                )
            with k4:
                st.markdown(
                    f"""<div class="metric-card"><div class="metric-label">Neutral</div>
                    <div class="metric-value" style="color: #F59E0B;">{neu_pct:.1f}%</div></div>""",
                    unsafe_allow_html=True,
                )
            with k5:
                st.markdown(
                    f"""<div class="metric-card"><div class="metric-label">Aspect Mentions</div>
                    <div class="metric-value">{total_aspects}</div></div>""",
                    unsafe_allow_html=True,
                )
            with k6:
                st.markdown(
                    f"""<div class="metric-card"><div class="metric-label">GMM Clusters</div>
                    <div class="metric-value" style="color: #3B82F6;">{metadata['n_clusters']}</div></div>""",
                    unsafe_allow_html=True,
                )

            st.markdown("---")

            # Dashboard Tabs
            tab_charts, tab_clusters, tab_explorer, tab_diagnostics = st.tabs(
                [
                    "📈 Visual Charts",
                    "🔬 GMM Cluster Exploration",
                    "📋 Enriched Results Table",
                    "⚙️ Model Diagnostics",
                ]
            )

            # TAB 1: Visual Charts
            with tab_charts:
                st.subheader("Visual Analytics")
                row1_c1, row1_c2 = st.columns(2)
                with row1_c1:
                    fig_sent = plot_sentiment_distribution(df_results)
                    st.plotly_chart(fig_sent, use_container_width=True)
                with row1_c2:
                    fig_asp = plot_aspect_frequencies(df_results)
                    st.plotly_chart(fig_asp, use_container_width=True)

                st.markdown("---")
                # 2D Latent Representation Scatter
                fig_scatter = plot_cluster_scatter_2d(df_results, metadata)
                st.plotly_chart(fig_scatter, use_container_width=True)

                row2_c1, row2_c2 = st.columns(2)
                with row2_c1:
                    fig_sizes = plot_cluster_sizes(metadata)
                    st.plotly_chart(fig_sizes, use_container_width=True)
                with row2_c2:
                    fig_probs = plot_posterior_probabilities(df_results, metadata["n_clusters"])
                    st.plotly_chart(fig_probs, use_container_width=True)

            # TAB 2: GMM Cluster Exploration
            with tab_clusters:
                st.subheader("GMM Cluster Interpretation & Exemplars")
                st.write(
                    "GMM soft clustering discovers review themes using numerical TF-IDF features. "
                    "Posterior probabilities $\\gamma_{ik}$ quantify the certainty of each review's assignment."
                )

                cluster_choices = [
                    f"Cluster {cid} ({', '.join(metadata['cluster_keywords'].get(cid, [])[:3])})"
                    for cid in range(metadata["n_clusters"])
                ]
                selected_c = st.selectbox("Select Cluster to Inspect:", cluster_choices)
                cid = int(selected_c.split()[1])

                c_subset = df_results[df_results["cluster_id"] == cid]
                c_kws = metadata["cluster_keywords"].get(cid, [])

                ci1, ci2 = st.columns([1, 2])
                with ci1:
                    st.markdown(
                        f"""
                        <div class="metric-card" style="text-align: left;">
                            <div class="metric-label">Cluster Profile</div>
                            <div style="font-size: 1.25rem; font-weight: 700; color: #0F172A; margin-bottom: 0.5rem;">
                                Cluster {cid}
                            </div>
                            <div><strong>Reviews:</strong> {len(c_subset)} ({len(c_subset)/len(df_results)*100:.1f}%)</div>
                            <div style="margin-top: 0.5rem;"><strong>Top Defining Terms:</strong></div>
                            <div style="margin-top: 0.3rem;">
                                {" ".join([f"<code>{w}</code>" for w in c_kws])}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with ci2:
                    st.markdown("##### Sentiment Distribution in Cluster")
                    c_sent = c_subset["sentiment_label"].value_counts()
                    st.bar_chart(c_sent, height=180)

                st.markdown(r"##### High-Confidence Exemplar Reviews (Highest $\gamma_{ik}$)")
                top_ex = c_subset.sort_values(by="top_probability", ascending=False).head(5)
                for _, ex_row in top_ex.iterrows():
                    conf = ex_row["top_probability"] * 100
                    s_badge = render_sentiment_badge(ex_row["sentiment_label"])
                    st.markdown(
                        f"""
                        <div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; padding: 0.85rem 1.1rem; border-radius: 8px; margin-bottom: 0.6rem;">
                            <div style="display: flex; justify-content: space-between; margin-bottom: 0.3rem;">
                                <span>{s_badge} &nbsp; <strong>Review #{ex_row['review_id']}</strong></span>
                                <span style="font-weight: 600; color: #3B82F6;">{conf:.1f}% Posterior Membership</span>
                            </div>
                            <div style="font-size: 0.95rem; color: #1E293B;">"{ex_row['original_review']}"</div>
                            <div style="font-size: 0.82rem; color: #64748B; margin-top: 0.3rem;">
                                <strong>Aspects:</strong> {ex_row['aspects_summary']}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            # TAB 3: Enriched Results Table
            with tab_explorer:
                st.subheader("Enriched Review Results")

                f1, f2, f3 = st.columns([1, 1, 2])
                with f1:
                    filter_c = st.selectbox(
                        "Filter by Cluster:",
                        ["All"] + [f"Cluster {i}" for i in range(metadata["n_clusters"])],
                    )
                with f2:
                    filter_s = st.selectbox(
                        "Filter by Sentiment:",
                        ["All", "Positive", "Negative", "Neutral"],
                    )
                with f3:
                    search_kw = st.text_input("Search Text:", placeholder="e.g., bass, battery, comfortable...")

                view_df = df_results.copy()
                if filter_c != "All":
                    c_idx = int(filter_c.split()[1])
                    view_df = view_df[view_df["cluster_id"] == c_idx]
                if filter_s != "All":
                    view_df = view_df[view_df["sentiment_label"] == filter_s]
                if search_kw.strip():
                    view_df = view_df[view_df["original_review"].str.lower().str.contains(search_kw.strip().lower())]

                st.write(f"Displaying **{len(view_df)}** of **{len(df_results)}** reviews:")

                out_cols = [
                    "review_id",
                    "original_review",
                    "sentiment_label",
                    "sentiment_score",
                    "aspects_summary",
                    "cluster_id",
                    "top_probability",
                ]
                st.dataframe(
                    view_df[out_cols].rename(
                        columns={
                            "review_id": "ID",
                            "original_review": "Original Review",
                            "sentiment_label": "Sentiment",
                            "sentiment_score": "Score",
                            "aspects_summary": "Extracted Aspects",
                            "cluster_id": "Cluster ID",
                            "top_probability": "Posterior Prob",
                        }
                    ),
                    use_container_width=True,
                    height=350,
                )

                # Export CSV button
                csv_bytes = df_results[out_cols].to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Enriched Results CSV",
                    data=csv_bytes,
                    file_name="ReviewSense_Analyzed_Dataset.csv",
                    mime="text/csv",
                )

            # TAB 4: Model Diagnostics
            with tab_diagnostics:
                st.subheader("Model Diagnostics & GMM Theory")
                st.markdown(
                    """
                    **Gaussian Mixture Models (GMM)** are probabilistic models assuming data points are generated from a 
                    mixture of Gaussian distributions. Posterior probabilities $\\gamma_{ik}$ quantify the degree of 
                    membership of review $i$ to cluster $k$:
                    $$\\gamma_{ik} = P(Z_i = k \\mid X_i) = \\frac{\\pi_k \\mathcal{N}(X_i \\mid \\mu_k, \\Sigma_k)}{\\sum_{j=1}^K \\pi_j \\mathcal{N}(X_i \\mid \\mu_j, \\Sigma_j)}$$
                    """
                )

                diag_df = pd.DataFrame(
                    [
                        ("Sample Size (N)", metadata["n_samples"]),
                        ("Number of Clusters (K)", metadata["n_clusters"]),
                        ("TF-IDF Vocabulary Size", metadata["vocabulary_size"]),
                        ("Latent TruncatedSVD Dimensions", metadata["reduced_dimensions"]),
                        ("Bayesian Information Criterion (BIC)", metadata["bic"]),
                        ("Akaike Information Criterion (AIC)", metadata["aic"]),
                        ("Covariance Matrix Type", "diagonal ('diag')"),
                        ("Covariance Regularization", "1e-3"),
                    ],
                    columns=["Metric / Hyperparameter", "Value"],
                )
                st.table(diag_df)

        # If only single review was analyzed
        elif has_single:
            st.subheader("Single Review Analysis Summary")
            st.info(
                "Currently displaying single review results. "
                "To explore batch charts, GMM cluster groupings, and posterior probabilities, run **Batch CSV Upload**."
            )
            s_res = st.session_state["single_review_result"]
            st.write("**Review:**", s_res["original"])
            st.write("**Sentiment:**", s_res["sentiment"]["label"], f"({s_res['sentiment']['compound']:+.3f})")
            st.write(
                "**Detected Aspects:**",
                ", ".join([f"{a['aspect']} ({a['polarity']})" for a in s_res["aspects"]]) if s_res["aspects"] else "None",
            )
