"""Visualization Module for ReviewSense.
Generates polished, responsive Plotly interactive charts for sentiment,
aspect breakdowns, and GMM cluster distributions.
"""

from __future__ import annotations

from typing import Dict, Any, List
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Consistent Academic & Professional Color Palette
PALETTE = {
    "Positive": "#059669",  # Emerald Green
    "Neutral": "#D97706",   # Amber
    "Negative": "#DC2626",  # Crimson Red
    "Primary": "#2563EB",   # Vibrant Indigo / Blue
    "Secondary": "#4F46E5", # Deep Indigo
    "Dark": "#0F172A",      # Slate Navy
    "Light": "#F8FAFC",     # Light Slate Background
    "Border": "#E2E8F0",    # Crisp Slate Border
    "TextMuted": "#64748B",  # Muted Label Text
}

CLUSTER_COLORS = [
    "#2563EB",  # Classic Cobalt
    "#059669",  # Emerald
    "#D97706",  # Warm Amber
    "#7C3AED",  # Deep Purple
    "#DB2777",  # Rose Pink
    "#0891B2",  # Cyan
]

CHART_THEME = dict(
    font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", size=12, color="#1E293B"),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    hoverlabel=dict(
        bgcolor="#0F172A",
        font_size=12,
        font_family="Inter, sans-serif",
        font_color="#FFFFFF",
    ),
)


def plot_sentiment_distribution(df: pd.DataFrame) -> go.Figure:
    """Generates a polished donut chart displaying overall sentiment proportions."""
    counts = df["sentiment_label"].value_counts().reset_index()
    counts.columns = ["Sentiment", "Count"]

    color_map = {
        "Positive": PALETTE["Positive"],
        "Neutral": PALETTE["Neutral"],
        "Negative": PALETTE["Negative"],
    }

    fig = px.pie(
        counts,
        names="Sentiment",
        values="Count",
        hole=0.52,
        color="Sentiment",
        color_discrete_map=color_map,
        title="<b>Sentiment Distribution</b>",
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        hoverinfo="label+value+percent",
        marker=dict(line=dict(color="#FFFFFF", width=2.5)),
        pull=[0.02, 0.02, 0.02],
    )
    fig.update_layout(
        **CHART_THEME,
        showlegend=True,
        margin=dict(t=50, b=20, l=20, r=20),
        height=340,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.15,
            xanchor="center",
            x=0.5,
        ),
    )
    return fig


def plot_aspect_frequencies(df: pd.DataFrame) -> go.Figure:
    """Creates a stacked breakdown of detected aspects and their associated sentiment polarities."""
    rows = []
    for _, row in df.iterrows():
        aspects = row.get("aspects_data", [])
        for asp in aspects:
            rows.append({
                "Aspect": asp["aspect"],
                "Polarity": asp["polarity"],
            })

    if not rows:
        fig = go.Figure()
        fig.add_annotation(
            text="No predefined aspects detected in dataset",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=13, color=PALETTE["TextMuted"])
        )
        fig.update_layout(height=340, margin=dict(t=40, b=20, l=20, r=20), **CHART_THEME)
        return fig

    aspect_df = pd.DataFrame(rows)
    grouped = aspect_df.groupby(["Aspect", "Polarity"]).size().reset_index(name="Mentions")

    color_map = {
        "Positive": PALETTE["Positive"],
        "Neutral": PALETTE["Neutral"],
        "Negative": PALETTE["Negative"],
    }

    fig = px.bar(
        grouped,
        x="Mentions",
        y="Aspect",
        color="Polarity",
        orientation="h",
        color_discrete_map=color_map,
        title="<b>Aspect Mentions by Polarity</b>",
        barmode="stack",
    )
    fig.update_layout(
        **CHART_THEME,
        margin=dict(t=50, b=20, l=20, r=20),
        height=340,
        yaxis=dict(autorange="reversed", title="", gridcolor="#F1F5F9"),
        xaxis=dict(title="Mentions Count", gridcolor="#E2E8F0", zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_cluster_sizes(metadata: Dict[str, Any]) -> go.Figure:
    """Bar chart illustrating GMM cluster sizes with top defining terms."""
    sizes = metadata.get("cluster_sizes", {})
    keywords = metadata.get("cluster_keywords", {})

    cluster_labels = []
    counts = []
    top_terms_list = []

    for cid, count in sizes.items():
        kw_list = keywords.get(cid, [])
        kw_str = ", ".join(kw_list[:3]) if kw_list else "general"
        cluster_labels.append(f"Cluster {cid}")
        counts.append(count)
        top_terms_list.append(f"<b>Cluster {cid}</b><br>Count: {count}<br>Top terms: {', '.join(kw_list[:5])}")

    fig = go.Figure(
        data=[
            go.Bar(
                x=cluster_labels,
                y=counts,
                text=counts,
                textposition="auto",
                hovertext=top_terms_list,
                hoverinfo="text",
                marker=dict(
                    color=CLUSTER_COLORS[:len(cluster_labels)],
                    line=dict(color="#FFFFFF", width=2),
                    cornerradius=4,
                ),
            )
        ]
    )
    fig.update_layout(
        **CHART_THEME,
        title="<b>Reviews per GMM Cluster</b>",
        xaxis=dict(title="", showgrid=False),
        yaxis=dict(title="Review Count", gridcolor="#E2E8F0"),
        height=340,
        margin=dict(t=50, b=20, l=20, r=20),
    )
    return fig


def plot_cluster_scatter_2d(df: pd.DataFrame, metadata: Dict[str, Any]) -> go.Figure:
    """Interactive 2D projection of reviews colored by GMM cluster assignment."""
    if "coord_x" not in df.columns or "coord_y" not in df.columns:
        fig = go.Figure()
        return fig

    # Truncate text for hover previews
    hover_reviews = df["original_review"].apply(
        lambda t: (t[:85] + "...") if len(t) > 85 else t
    )

    hover_data = []
    for idx, row in df.iterrows():
        text_preview = hover_reviews.loc[idx]
        cid = row.get("cluster_id", 0)
        prob = row.get("top_probability", 1.0)
        sent = row.get("sentiment_label", "Neutral")
        aspects = row.get("aspects_summary", "None")
        hover_data.append(
            f"<b>Review #{row.get('review_id', idx+1)}</b><br>"
            f"<i>\"{text_preview}\"</i><br><br>"
            f"<b>Cluster:</b> {cid} &nbsp;|&nbsp; <b>Confidence:</b> {prob * 100:.1f}%<br>"
            f"<b>Sentiment:</b> {sent}<br>"
            f"<b>Aspects:</b> {aspects}"
        )

    fig = go.Figure()

    unique_clusters = sorted(df["cluster_id"].unique())
    keywords = metadata.get("cluster_keywords", {})

    for i, cid in enumerate(unique_clusters):
        subset = df[df["cluster_id"] == cid]
        cluster_kw = keywords.get(cid, [])
        name = f"Cluster {cid} ({', '.join(cluster_kw[:2])})" if cluster_kw else f"Cluster {cid}"
        color = CLUSTER_COLORS[i % len(CLUSTER_COLORS)]

        fig.add_trace(
            go.Scatter(
                x=subset["coord_x"],
                y=subset["coord_y"],
                mode="markers",
                name=name,
                marker=dict(
                    size=12,
                    color=color,
                    opacity=0.88,
                    line=dict(width=1.5, color="#FFFFFF"),
                ),
                text=[hover_data[idx] for idx in subset.index],
                hoverinfo="text",
            )
        )

    fig.update_layout(
        **CHART_THEME,
        title="<b>2D Latent Representation & GMM Clusters</b> (TruncatedSVD Space)",
        xaxis=dict(title="Latent Dimension 1", zeroline=False, gridcolor="#E2E8F0"),
        yaxis=dict(title="Latent Dimension 2", zeroline=False, gridcolor="#E2E8F0"),
        height=450,
        margin=dict(t=50, b=20, l=20, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_posterior_probabilities(df: pd.DataFrame, n_clusters: int) -> go.Figure:
    """Visualizes the distribution of GMM soft membership confidence across reviews."""
    fig = px.histogram(
        df,
        x="top_probability",
        nbins=16,
        title="<b>GMM Posterior Probability (Certainty)</b>",
        labels={"top_probability": "Maximum Posterior Probability (Membership Confidence)"},
        color_discrete_sequence=[PALETTE["Primary"]],
    )
    fig.update_traces(
        marker=dict(line=dict(color="#FFFFFF", width=1.5)),
        opacity=0.9,
    )
    fig.update_layout(
        **CHART_THEME,
        xaxis=dict(tickformat=".0%", range=[0.3, 1.05], gridcolor="#E2E8F0"),
        yaxis=dict(title="Number of Reviews", gridcolor="#E2E8F0"),
        height=340,
        margin=dict(t=50, b=20, l=20, r=20),
    )
    return fig
