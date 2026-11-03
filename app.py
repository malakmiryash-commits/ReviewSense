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
    CLUSTER_COLORS,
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

# Professional Academic Design System & CSS Styling
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #1E293B;
    }
    
    code, pre {
        font-family: 'JetBrains Mono', monospace;
    }
    
    /* Academic Hero Banner */
    .academic-hero {
        padding: 2rem 2.2rem;
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        border-radius: 10px;
        color: #F8FAFC;
        margin-bottom: 1.6rem;
        border: 1px solid #334155;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    .hero-tag {
        display: inline-block;
        background-color: rgba(37, 99, 235, 0.25);
        color: #93C5FD;
        border: 1px solid rgba(59, 130, 246, 0.4);
        padding: 3px 10px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 2.15rem;
        font-weight: 700;
        margin: 0;
        color: #FFFFFF;
        letter-spacing: -0.025em;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 1.02rem;
        color: #CBD5E1;
        margin-top: 0.55rem;
        margin-bottom: 0;
        line-height: 1.5;
        max-width: 880px;
    }

    /* KPI Metric Cards */
    .kpi-container {
        background-color: #FFFFFF;
        border-radius: 8px;
        padding: 1.1rem 1.2rem;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
        text-align: center;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .kpi-container:hover {
        border-color: #CBD5E1;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.07);
    }
    .kpi-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        font-weight: 600;
        letter-spacing: 0.06em;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .kpi-val {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.1;
    }

    /* Sentiment Badges */
    .badge-pos {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        background-color: #ECFDF5;
        color: #065F46;
        border: 1px solid #A7F3D0;
        padding: 3px 11px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.82rem;
    }
    .badge-neg {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        background-color: #FEF2F2;
        color: #991B1B;
        border: 1px solid #FECACA;
        padding: 3px 11px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.82rem;
    }
    .badge-neu {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        background-color: #FFFBEB;
        color: #92400E;
        border: 1px solid #FDE68A;
        padding: 3px 11px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.82rem;
    }

    /* Aspect Card */
    .aspect-item-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #2563EB;
        border-radius: 6px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.8rem;
        box-shadow: 0 1px 2px rgba(0,0,0,0.03);
    }
    
    /* Academic Comparison Box */
    .comparison-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1.25rem 1.4rem;
        min-height: 135px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        margin-bottom: 1rem;
    }

    /* Workflow Cards */
    .workflow-card {
        background-color: #FFFFFF;
        border-radius: 8px;
        padding: 1.15rem 1.25rem;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
        text-align: left;
        min-height: 205px;
        display: flex;
        flex-direction: column;
        justify-content: flex-start;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .workflow-card:hover {
        border-color: #CBD5E1;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.07);
    }

    /* Action Cards under Ready to Begin */
    .action-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1.35rem 1.45rem;
        min-height: 125px;
        display: flex;
        flex-direction: column;
        justify-content: flex-start;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
        margin-bottom: 0.75rem;
    }

    /* Subtle Status Pill */
    .status-pill {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .status-pill-green {
        background-color: #ECFDF5;
        color: #047857;
        border: 1px solid #A7F3D0;
    }
    .status-pill-gray {
        background-color: #F1F5F9;
        color: #64748B;
        border: 1px solid #CBD5E1;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Curated Preset Test Reviews for Manual Inspection
# -----------------------------------------------------------------------------
PRESET_REVIEWS = [
    (
        "🎧 Positive Audio & Battery",
        "The sound quality on these headphones is truly exceptional with deep bass and crystal clear highs. Battery life is incredible, easily lasting over 35 hours on a single charge.",
    ),
    (
        "⚠️ Mixed Audio vs Flimsy Build (Contrastive)",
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
    (
        "💰 Value for Price & Budget",
        "At this budget price point, having active noise cancellation, comfortable memory foam cushions, and fast USB-C charging is fantastic value.",
    ),
]


def render_sentiment_badge(label: str) -> str:
    """Renders a styled, accessible HTML badge for sentiment labels."""
    if label == "Positive":
        return '<span class="badge-pos">● Positive</span>'
    elif label == "Negative":
        return '<span class="badge-neg">● Negative</span>'
    return '<span class="badge-neu">● Neutral</span>'


# -----------------------------------------------------------------------------
# Sidebar Navigation & System Status
# -----------------------------------------------------------------------------
NAV_SECTIONS = [
    "1. 🏠 Home & Pipeline Overview",
    "2. 📝 Analyse Reviews (Manual & Batch)",
    "3. 📊 Results & Interactive Dashboard",
]

if "current_section_idx" not in st.session_state:
    st.session_state["current_section_idx"] = 0

with st.sidebar:
    st.markdown(
        """
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 0.5rem;">
            <div style="background: #2563EB; width: 34px; height: 34px; border-radius: 8px; display: flex; align-items: center; justify-content: center; color: white; font-weight: 800; font-size: 1.1rem;">
                RS
            </div>
            <div>
                <div style="font-size: 1.15rem; font-weight: 700; color: #0F172A; line-height: 1.1;">ReviewSense</div>
                <div style="font-size: 0.72rem; color: #64748B; text-transform: uppercase; letter-spacing: 0.05em;">Academic ML System</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("**Navigation:**")
    selected_nav = st.radio(
        "Select Section:",
        NAV_SECTIONS,
        index=st.session_state["current_section_idx"],
        label_visibility="collapsed",
    )
    st.session_state["current_section_idx"] = NAV_SECTIONS.index(selected_nav)

    st.markdown("---")
    st.markdown("**Session State:**")
    has_batch = "batch_results" in st.session_state
    has_single = "single_review_result" in st.session_state

    if has_batch:
        n_cached = len(st.session_state["batch_results"]["df"])
        k_cached = st.session_state["batch_results"]["metadata"]["n_clusters"]
        st.markdown(
            f'<span class="status-pill status-pill-green">● Batch Dataset Loaded: {n_cached} reviews (K={k_cached})</span>',
            unsafe_allow_html=True,
        )
    elif has_single:
        st.markdown(
            '<span class="status-pill status-pill-green">● Single Review Cached</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="status-pill status-pill-gray">○ No Active Analysis Yet</span>',
            unsafe_allow_html=True,
        )

    if has_batch or has_single:
        if st.button("🔄 Clear Active Session", use_container_width=True):
            if "batch_results" in st.session_state:
                del st.session_state["batch_results"]
            if "single_review_result" in st.session_state:
                del st.session_state["single_review_result"]
            if "loaded_file_source" in st.session_state:
                del st.session_state["loaded_file_source"]
            st.rerun()

    st.markdown("---")
    st.markdown(
        """
        <div style="font-size: 0.78rem; color: #64748B; line-height: 1.5;">
            <strong>Primary Model:</strong> Gaussian Mixture Model (GMM)<br>
            <strong>Covariance:</strong> Diagonal (<code>reg_covar=1e-3</code>)<br>
            <strong>Features:</strong> TF-IDF + TruncatedSVD<br>
            <strong>Lexicon:</strong> NLTK VADER Rule-Based
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# SECTION 1: HOME & PIPELINE OVERVIEW
# =============================================================================
if st.session_state["current_section_idx"] == 0:
    st.markdown(
        """
        <div class="academic-hero">
            <span class="hero-tag">Academic Machine Learning Micro-Project</span>
            <h1 class="hero-title">ReviewSense</h1>
            <p class="hero-subtitle">
                Aspect-Level Opinion Extraction and Probabilistic Latent Review Grouping 
                using <strong>Gaussian Mixture Models (GMM)</strong>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Conceptual Problem Statement
    st.markdown("### 📌 Why Traditional Sentiment Fails")
    st.markdown(
        """
        Standard customer sentiment analysis flattens an entire review into a single positive, 
        neutral, or negative score. In consumer electronics, however, customer reviews almost always 
        feature **fine-grained, multi-aspect feedback** where one feature is praised while another is criticized:
        """
    )

    c_col1, c_col2 = st.columns(2)
    with c_col1:
        st.markdown(
            """
            <div class="comparison-card" style="border-left: 4px solid #DC2626;">
                <div style="font-weight: 700; color: #991B1B; font-size: 0.95rem; margin-bottom: 0.4rem;">
                    ❌ Traditional Coarse Sentiment
                </div>
                <div style="font-size: 0.9rem; font-style: italic; color: #475569; margin-bottom: 0.6rem;">
                    "The sound quality is incredible, but the headband feels cheap and broke immediately."
                </div>
                <div style="font-weight: 600; font-size: 0.85rem; color: #DC2626;">
                    Result: Neutral (Compound 0.00) — Critical feedback is lost.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_col2:
        st.markdown(
            """
            <div class="comparison-card" style="border-left: 4px solid #059669;">
                <div style="font-weight: 700; color: #065F46; font-size: 0.95rem; margin-bottom: 0.4rem;">
                    ✅ ReviewSense Fine-Grained ABSA & GMM
                </div>
                <div style="font-size: 0.9rem; font-style: italic; color: #475569; margin-bottom: 0.6rem;">
                    Isolates contrastive clauses and projects reviews into latent probabilistic clusters.
                </div>
                <div style="font-weight: 600; font-size: 0.85rem; color: #059669;">
                    Result: Sound (Positive +0.72) &nbsp;|&nbsp; Build (Negative -0.61) &nbsp;|&nbsp; Soft GMM Topic
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### 🔬 System Architecture & Mathematical Workflow")

    a1, a2, a3, a4 = st.columns(4)
    with a1:
        st.markdown(
            """
            <div class="workflow-card">
                <div class="kpi-label">Stage 1</div>
                <div style="font-weight: 700; font-size: 1.05rem; color: #0F172A; margin: 0.3rem 0;">
                    Preprocessing
                </div>
                <p style="font-size: 0.83rem; color: #64748B; margin: 0; line-height: 1.6;">
                    • URL & email filtering<br>
                    • Text normalization<br>
                    • Length & schema checks<br>
                    • Preserves original text
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            """
            <div class="workflow-card">
                <div class="kpi-label">Stage 2</div>
                <div style="font-weight: 700; font-size: 1.05rem; color: #0F172A; margin: 0.3rem 0;">
                    Aspect Extraction
                </div>
                <p style="font-size: 0.83rem; color: #64748B; margin: 0; line-height: 1.6;">
                    • 7-aspect domain taxonomy<br>
                    • Contrastive clause splitting<br>
                    • Local opinion sentiment<br>
                    • VADER polarity scoring
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a3:
        st.markdown(
            """
            <div class="workflow-card">
                <div class="kpi-label">Stage 3</div>
                <div style="font-weight: 700; font-size: 1.05rem; color: #0F172A; margin: 0.3rem 0;">
                    Vectorization
                </div>
                <p style="font-size: 0.83rem; color: #64748B; margin: 0; line-height: 1.6;">
                    • Sublinear TF-IDF n-grams<br>
                    • TruncatedSVD reduction<br>
                    • Dense latent space (2D–6D)<br>
                    • Regularized covariance
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a4:
        st.markdown(
            """
            <div class="workflow-card">
                <div class="kpi-label">Stage 4</div>
                <div style="font-weight: 700; font-size: 1.05rem; color: #0F172A; margin: 0.3rem 0;">
                    GMM Soft Clustering
                </div>
                <p style="font-size: 0.83rem; color: #64748B; margin: 0; line-height: 1.6;">
                    • Expectation-Maximization<br>
                    • Posterior probabilities (γ)<br>
                    • Cluster defining terms<br>
                    • AIC / BIC diagnostics
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### 🚀 Ready to Begin?")
    q1, q2 = st.columns(2)
    with q1:
        st.markdown(
            """
            <div class="action-card">
                <div style="font-weight: 700; font-size: 1.05rem; color: #0F172A; margin-bottom: 0.4rem;">
                    ✍️ Test a Single Review
                </div>
                <div style="font-size: 0.86rem; color: #64748B; line-height: 1.5;">
                    Enter any customer review to inspect text preprocessing, VADER polarity scores, and fine-grained aspect clause detection.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Start Single Review Analysis →", use_container_width=True, type="primary"):
            st.session_state["current_section_idx"] = 1
            st.session_state["sub_mode"] = "Manual Review Input"
            st.rerun()

    with q2:
        st.markdown(
            """
            <div class="action-card">
                <div style="font-weight: 700; font-size: 1.05rem; color: #0F172A; margin-bottom: 0.4rem;">
                    📊 Run Dataset Clustering & Dashboard
                </div>
                <div style="font-size: 0.86rem; color: #64748B; line-height: 1.5;">
                    Upload a CSV or load our curated 40-review headphone dataset to train GMM soft clustering and explore interactive visualizations.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Run Batch Dataset Pipeline →", use_container_width=True, type="primary"):
            st.session_state["current_section_idx"] = 1
            st.session_state["sub_mode"] = "Batch CSV Upload"
            st.rerun()


# =============================================================================
# SECTION 2: ANALYSE REVIEWS (MANUAL & BATCH)
# =============================================================================
elif st.session_state["current_section_idx"] == 1:
    st.markdown("## 📝 Analyse Reviews")
    st.markdown(
        "Choose whether you want to analyze an individual review in real time or train the full GMM model on a collection of reviews."
    )

    default_sub_idx = 0
    if st.session_state.get("sub_mode") == "Batch CSV Upload":
        default_sub_idx = 1

    analysis_mode = st.radio(
        "Select Workflow Mode:",
        ["✍️ Single Review (Manual Input)", "📁 Batch Review Dataset (CSV Upload)"],
        index=default_sub_idx,
        horizontal=True,
    )

    st.markdown("---")

    # -------------------------------------------------------------------------
    # Mode 1: Manual Review Input
    # -------------------------------------------------------------------------
    if "Single Review" in analysis_mode:
        st.subheader("Manual Review Analysis")
        st.caption("Inspect text cleaning, VADER polarity scoring, and clause-level aspect detection.")

        preset_choice = st.selectbox(
            "Load a Preset Example Review (or select Custom):",
            ["(Custom Review Input)"] + [p[0] for p in PRESET_REVIEWS],
        )

        preset_val = ""
        if preset_choice != "(Custom Review Input)":
            for label, sample_txt in PRESET_REVIEWS:
                if label == preset_choice:
                    preset_val = sample_txt
                    break

        manual_text = st.text_area(
            "Enter Review Text:",
            value=preset_val,
            height=125,
            placeholder="e.g., The noise cancellation is fantastic for travel, but the charging cable was missing from the box.",
        )

        char_count = len(manual_text)
        word_count = len(manual_text.strip().split()) if manual_text.strip() else 0
        st.markdown(
            f'<div style="text-align: right; font-size: 0.78rem; color: #94A3B8; margin-top: -0.4rem; margin-bottom: 0.8rem;">Characters: {char_count} &nbsp;|&nbsp; Words: {word_count}</div>',
            unsafe_allow_html=True,
        )

        c_btn, _ = st.columns([1, 3])
        with c_btn:
            run_manual = st.button("Analyse Review", type="primary", use_container_width=True)

        if run_manual or (manual_text.strip() and "single_review_result" not in st.session_state):
            is_valid, validation_msg = validate_manual_text(manual_text)

            if not is_valid:
                st.warning(f"⚠️ {validation_msg}")
            else:
                with st.spinner("Analyzing text, computing polarity, and extracting aspect opinions..."):
                    cleaned = clean_text(manual_text)
                    sentiment = analyze_sentiment(manual_text)
                    aspects = extract_aspects_and_opinions(manual_text)

                st.session_state["single_review_result"] = {
                    "original": manual_text,
                    "cleaned": cleaned,
                    "sentiment": sentiment,
                    "aspects": aspects,
                }

        if "single_review_result" in st.session_state:
            res = st.session_state["single_review_result"]
            st.markdown("---")
            st.markdown("### 🔎 Analysis Results")

            s1, s2, s3, s4 = st.columns(4)
            with s1:
                st.markdown(
                    f"""
                    <div class="kpi-container">
                        <div class="kpi-label">Sentiment Classification</div>
                        <div style="margin-top: 0.4rem;">{render_sentiment_badge(res['sentiment']['label'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with s2:
                st.markdown(
                    f"""
                    <div class="kpi-container">
                        <div class="kpi-label">Compound Score</div>
                        <div class="kpi-val">{res['sentiment']['compound']:+.3f}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with s3:
                pos_pct = int(res['sentiment']['pos'] * 100)
                neg_pct = int(res['sentiment']['neg'] * 100)
                st.markdown(
                    f"""
                    <div class="kpi-container">
                        <div class="kpi-label">Pos / Neg Ratio</div>
                        <div style="font-size: 1.25rem; font-weight: 700; color: #1E293B; margin-top: 0.35rem;">
                            +{pos_pct}% / -{neg_pct}%
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with s4:
                st.markdown(
                    f"""
                    <div class="kpi-container">
                        <div class="kpi-label">Aspects Detected</div>
                        <div class="kpi-val">{len(res['aspects'])}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("#### Detected Product Aspects & Opinion Clauses")
            if not res["aspects"]:
                st.info(
                    "ℹ️ No predefined product aspects were detected in this review. "
                    "The review discusses general feedback outside the consumer audio taxonomy."
                )
            else:
                for asp in res["aspects"]:
                    badge = render_sentiment_badge(asp["polarity"])
                    terms = ", ".join(asp["matched_terms"])
                    snippet = asp["snippet"] if asp["snippet"] else res["original"]
                    st.markdown(
                        f"""
                        <div class="aspect-item-card">
                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.35rem;">
                                <span style="font-weight: 700; font-size: 1.05rem; color: #0F172A;">
                                    🎧 {asp['aspect']}
                                </span>
                                <div>{badge} &nbsp; <small style="color: #64748B;">polarity: {asp['score']:+.2f}</small></div>
                            </div>
                            <div style="font-size: 0.85rem; color: #475569; margin-bottom: 0.35rem;">
                                <strong>Matched Keywords:</strong> <code>{terms}</code>
                            </div>
                            <div style="font-size: 0.88rem; color: #1E293B; font-style: italic; background: #F8FAFC; padding: 0.5rem 0.75rem; border-radius: 6px; border: 1px dashed #CBD5E1;">
                                "{snippet}"
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            with st.expander("🔍 Preprocessing Inspection (Original vs. Cleaned)", expanded=False):
                st.write("**Original Text:**", res["original"])
                st.write("**Cleaned / Normalized Text:**", res["cleaned"])

            st.caption(
                "💡 **Academic Note:** GMM requires a dataset batch to fit statistical probability distributions. "
                "Switch to **Batch Review Dataset (CSV Upload)** to train GMM and view clustering results."
            )

    # -------------------------------------------------------------------------
    # Mode 2: Batch CSV Upload
    # -------------------------------------------------------------------------
    else:
        st.subheader("Batch Dataset Ingestion & GMM Configuration")
        st.caption("Upload your own CSV or load our verified 40-review dataset to train the GMM model.")

        col_src1, col_src2 = st.columns([2, 1])

        raw_df: Optional[pd.DataFrame] = None
        validation_error: Optional[str] = None

        with col_src1:
            uploaded_file = st.file_uploader(
                "Upload Review CSV File:",
                type=["csv"],
                help="Requires a 'review_text' column.",
            )
            st.caption("ℹ️ Required column: `review_text` (case-insensitive).")

        with col_src2:
            st.markdown("**Or Quick-Load Demonstration:**")
            load_sample = st.button("📂 Load Built-in Sample CSV (40 Reviews)", use_container_width=True)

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
                st.success(f"✅ Verified CSV: **{len(raw_df)}** usable reviews loaded.")

                with st.expander("👀 Inspect Data Preview (First 10 Rows)", expanded=False):
                    st.dataframe(
                        raw_df[["review_id", "original_review"]].head(10),
                        use_container_width=True,
                        hide_index=True,
                    )

                st.markdown("#### Model Hyperparameters")
                hp1, hp2, hp3 = st.columns(3)
                with hp1:
                    n_clusters = st.slider(
                        "GMM Clusters (K):",
                        min_value=2,
                        max_value=min(6, max(2, len(raw_df) - 1)),
                        value=3,
                        help="Number of Gaussian Mixture components to fit.",
                    )
                with hp2:
                    max_features = st.slider(
                        "Max TF-IDF Features:",
                        min_value=100,
                        max_value=800,
                        value=400,
                        step=50,
                        help="Maximum vocabulary dimension before reduction.",
                    )
                with hp3:
                    svd_components = st.slider(
                        "SVD Latent Dimensions:",
                        min_value=2,
                        max_value=min(10, max(2, len(raw_df) - 1)),
                        value=min(6, max(2, len(raw_df) - 1)),
                        help="Number of dense TruncatedSVD components passed to GMM.",
                    )

                if st.button("🚀 Run Full Pipeline & Fit GMM", type="primary", use_container_width=True):
                    if len(raw_df) < n_clusters:
                        st.error(
                            f"Dataset contains {len(raw_df)} reviews, fewer than requested clusters ({n_clusters})."
                        )
                    else:
                        try:
                            with st.spinner("Executing Full ML Pipeline: Sentiment → Aspects → TF-IDF → SVD → GMM..."):
                                df_sent = enrich_with_sentiment(raw_df, text_column="original_review")
                                df_aspects = enrich_with_aspects(df_sent, text_column="original_review")
                                df_clustered, metadata, clusterer = enrich_with_clustering(
                                    df_aspects,
                                    text_column="cleaned_review",
                                    n_clusters=n_clusters,
                                    max_features=max_features,
                                    svd_components=svd_components,
                                )

                            st.session_state["batch_results"] = {
                                "df": df_clustered,
                                "metadata": metadata,
                            }
                            st.success("🎉 Pipeline executed successfully! Results are ready.")
                        except ValueError as ve:
                            st.error(f"❌ Clustering could not proceed: {str(ve)}")
                        except Exception as e:
                            st.error(f"❌ Unexpected processing error: {str(e)}")

                if "batch_results" in st.session_state:
                    st.markdown("---")
                    col_nav_btn, _ = st.columns([2, 3])
                    with col_nav_btn:
                        if st.button("👉 View Interactive Results & Dashboard", type="primary", use_container_width=True):
                            st.session_state["current_section_idx"] = 2
                            st.rerun()


# =============================================================================
# SECTION 3: RESULTS & INTERACTIVE DASHBOARD
# =============================================================================
elif st.session_state["current_section_idx"] == 2:
    st.markdown("## 📊 Results & Interactive Dashboard")

    has_batch = "batch_results" in st.session_state
    has_single = "single_review_result" in st.session_state

    if not has_batch and not has_single:
        st.markdown(
            """
            <div class="comparison-card" style="text-align: center; padding: 3rem 2rem;">
                <div style="font-size: 2.2rem; margin-bottom: 0.5rem;">🔍</div>
                <div style="font-weight: 700; font-size: 1.25rem; color: #0F172A; margin-bottom: 0.4rem;">
                    No Analysis Results Yet
                </div>
                <div style="color: #64748B; font-size: 0.95rem; max-width: 500px; margin: 0 auto 1.5rem auto;">
                    Please go to <strong>Analyse Reviews</strong> to test an individual review or load a batch dataset to train the GMM model.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c_go, _ = st.columns([1, 3])
        with c_go:
            if st.button("Go to Analyse Reviews →", type="primary", use_container_width=True):
                st.session_state["current_section_idx"] = 1
                st.rerun()

    else:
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
                    f"""<div class="kpi-container"><div class="kpi-label">Reviews (N)</div>
                    <div class="kpi-val">{len(df_results)}</div></div>""",
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    f"""<div class="kpi-container"><div class="kpi-label">Positive</div>
                    <div class="kpi-val" style="color: #059669;">{pos_pct:.1f}%</div></div>""",
                    unsafe_allow_html=True,
                )
            with k3:
                st.markdown(
                    f"""<div class="kpi-container"><div class="kpi-label">Negative</div>
                    <div class="kpi-val" style="color: #DC2626;">{neg_pct:.1f}%</div></div>""",
                    unsafe_allow_html=True,
                )
            with k4:
                st.markdown(
                    f"""<div class="kpi-container"><div class="kpi-label">Neutral</div>
                    <div class="kpi-val" style="color: #D97706;">{neu_pct:.1f}%</div></div>""",
                    unsafe_allow_html=True,
                )
            with k5:
                st.markdown(
                    f"""<div class="kpi-container"><div class="kpi-label">Aspect Hits</div>
                    <div class="kpi-val">{total_aspects}</div></div>""",
                    unsafe_allow_html=True,
                )
            with k6:
                st.markdown(
                    f"""<div class="kpi-container"><div class="kpi-label">GMM Clusters (K)</div>
                    <div class="kpi-val" style="color: #2563EB;">{metadata['n_clusters']}</div></div>""",
                    unsafe_allow_html=True,
                )

            st.markdown("---")

            # 4 Dashboard Tabs
            tab_charts, tab_clusters, tab_explorer, tab_diagnostics = st.tabs(
                [
                    "📈 Visual Analytics",
                    "🔬 GMM Cluster Exploration",
                    "📋 Enriched Results Explorer",
                    "⚙️ Model Diagnostics & Theory",
                ]
            )

            # TAB 1: Visual Charts
            with tab_charts:
                st.markdown("#### Macro Trends & Distributions")
                row1_c1, row1_c2 = st.columns(2)
                with row1_c1:
                    fig_sent = plot_sentiment_distribution(df_results)
                    st.plotly_chart(fig_sent, use_container_width=True)
                with row1_c2:
                    fig_asp = plot_aspect_frequencies(df_results)
                    st.plotly_chart(fig_asp, use_container_width=True)

                st.markdown("---")
                st.markdown("#### 2D Latent Representation & Unsupervised GMM Clusters")
                st.caption(
                    "Each point represents a review projected via TruncatedSVD from TF-IDF space. "
                    "Hover over any marker to inspect review text, cluster assignment, and posterior probability."
                )
                fig_scatter = plot_cluster_scatter_2d(df_results, metadata)
                st.plotly_chart(fig_scatter, use_container_width=True)

                st.markdown("---")
                st.markdown("#### Cluster Sizing & Posterior Membership Distribution")
                row2_c1, row2_c2 = st.columns(2)
                with row2_c1:
                    fig_sizes = plot_cluster_sizes(metadata)
                    st.plotly_chart(fig_sizes, use_container_width=True)
                with row2_c2:
                    fig_probs = plot_posterior_probabilities(df_results, metadata["n_clusters"])
                    st.plotly_chart(fig_probs, use_container_width=True)

            # TAB 2: GMM Cluster Exploration
            with tab_clusters:
                st.markdown("#### Unsupervised Cluster Interpretation & Exemplar Reviews")
                st.markdown(
                    "GMM assigns reviews based on soft posterior probabilities $\\gamma_{ik} = P(Z_i = k \\mid X_i)$. "
                    "Select a cluster below to inspect its characteristic vocabulary and high-confidence reviews:"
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
                        <div class="kpi-container" style="text-align: left; height: 100%;">
                            <div class="kpi-label">Cluster Profile</div>
                            <div style="font-size: 1.3rem; font-weight: 700; color: #0F172A; margin-bottom: 0.4rem;">
                                Cluster {cid}
                            </div>
                            <div style="font-size: 0.9rem; margin-bottom: 0.5rem;">
                                <strong>Assigned Reviews:</strong> {len(c_subset)} of {len(df_results)} ({len(c_subset)/len(df_results)*100:.1f}%)
                            </div>
                            <div style="font-size: 0.85rem; margin-top: 0.6rem;"><strong>Top Defining TF-IDF Terms:</strong></div>
                            <div style="margin-top: 0.4rem; display: flex; flex-wrap: wrap; gap: 4px;">
                                {" ".join([f"<code style='background: #F1F5F9; border: 1px solid #CBD5E1; padding: 2px 6px; border-radius: 4px;'>{w}</code>" for w in c_kws])}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with ci2:
                    st.markdown("##### Internal Sentiment Distribution")
                    c_sent = c_subset["sentiment_label"].value_counts()
                    st.bar_chart(c_sent, height=180)

                st.markdown("---")
                st.markdown(r"##### 🌟 High-Confidence Exemplars (Top Posterior Probability $\gamma_{ik}$)")
                st.caption("Reviews that most strongly represent the latent theme discovered by GMM:")
                top_ex = c_subset.sort_values(by="top_probability", ascending=False).head(5)
                for _, ex_row in top_ex.iterrows():
                    conf = ex_row["top_probability"] * 100
                    s_badge = render_sentiment_badge(ex_row["sentiment_label"])
                    st.markdown(
                        f"""
                        <div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; padding: 0.9rem 1.15rem; border-radius: 8px; margin-bottom: 0.65rem;">
                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.35rem;">
                                <span>{s_badge} &nbsp; <strong>Review #{ex_row['review_id']}</strong></span>
                                <span style="font-weight: 700; color: #2563EB; font-size: 0.9rem;">{conf:.1f}% Posterior Membership</span>
                            </div>
                            <div style="font-size: 0.93rem; color: #1E293B; line-height: 1.45;">"{ex_row['original_review']}"</div>
                            <div style="font-size: 0.82rem; color: #64748B; margin-top: 0.35rem;">
                                <strong>Extracted Aspects:</strong> {ex_row['aspects_summary']}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            # TAB 3: Enriched Results Table
            with tab_explorer:
                st.markdown("#### Searchable & Filterable Review Database")

                f1, f2, f3 = st.columns([1, 1, 2])
                with f1:
                    filter_c = st.selectbox(
                        "Filter by Cluster:",
                        ["All Clusters"] + [f"Cluster {i}" for i in range(metadata["n_clusters"])],
                    )
                with f2:
                    filter_s = st.selectbox(
                        "Filter by Sentiment:",
                        ["All Sentiments", "Positive", "Negative", "Neutral"],
                    )
                with f3:
                    search_kw = st.text_input("Search Review Text:", placeholder="e.g., bass, battery, comfortable...")

                view_df = df_results.copy()
                if filter_c != "All Clusters":
                    c_idx = int(filter_c.split()[1])
                    view_df = view_df[view_df["cluster_id"] == c_idx]
                if filter_s != "All Sentiments":
                    view_df = view_df[view_df["sentiment_label"] == filter_s]
                if search_kw.strip():
                    view_df = view_df[view_df["original_review"].str.lower().str.contains(search_kw.strip().lower())]

                st.markdown(f"Displaying **{len(view_df)}** of **{len(df_results)}** records:")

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
                            "original_review": "Review Text",
                            "sentiment_label": "Sentiment",
                            "sentiment_score": "Score",
                            "aspects_summary": "Extracted Aspects",
                            "cluster_id": "Cluster",
                            "top_probability": "Posterior Prob",
                        }
                    ),
                    use_container_width=True,
                    height=350,
                )

                # Export CSV button
                csv_bytes = df_results[out_cols].to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Full Enriched CSV",
                    data=csv_bytes,
                    file_name="ReviewSense_Analyzed_Dataset.csv",
                    mime="text/csv",
                )

            # TAB 4: Model Diagnostics
            with tab_diagnostics:
                st.markdown("#### Mathematical Formulation & Diagnostics")
                st.markdown(
                    r"""
                    **Gaussian Mixture Models (GMM)** are probabilistic generative models that assume data is sampled from 
                    a mixture of $K$ multivariate Gaussian components. For each review representation $X_i \in \mathbb{R}^d$, 
                    the **posterior membership probability** $\gamma_{ik}$ is evaluated via Bayes' rule:
                    $$\gamma_{ik} = P(Z_i = k \mid X_i) = \frac{\pi_k \mathcal{N}(X_i \mid \mu_k, \Sigma_k)}{\sum_{j=1}^K \pi_j \mathcal{N}(X_i \mid \mu_j, \Sigma_j)}$$
                    """
                )

                dc1, dc2 = st.columns(2)
                with dc1:
                    st.markdown("##### Fitted Model Hyperparameters & Information Criteria")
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

                with dc2:
                    st.markdown("##### Soft GMM vs. Hard K-Means Comparison")
                    comp_table = pd.DataFrame(
                        [
                            ("Cluster Boundary", "Soft / Probabilistic", "Hard / Binary Partition"),
                            ("Membership Metric", "Posterior Probability γ_ik", "Euclidean Distance to Centroid"),
                            ("Cluster Geometry", "Elliptical / Diagonal Covariance", "Spherical (Equal Variance)"),
                            ("Ambiguity Handling", "Preserved (e.g. 52% C1 vs 48% C2)", "Forced into single nearest cluster"),
                        ],
                        columns=["Dimension", "Gaussian Mixture Model (ReviewSense)", "K-Means"],
                    )
                    st.table(comp_table)

        elif has_single:
            st.subheader("Single Review Analysis Summary")
            st.info(
                "Currently displaying single review results. "
                "To explore batch charts, GMM cluster groupings, and posterior probabilities, run **Batch Review Dataset (CSV Upload)**."
            )
            s_res = st.session_state["single_review_result"]
            st.write("**Review:**", s_res["original"])
            st.write("**Sentiment:**", s_res["sentiment"]["label"], f"({s_res['sentiment']['compound']:+.3f})")
            st.write(
                "**Detected Aspects:**",
                ", ".join([f"{a['aspect']} ({a['polarity']})" for a in s_res["aspects"]]) if s_res["aspects"] else "None",
            )
