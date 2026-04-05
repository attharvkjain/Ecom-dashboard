"""
components/charts.py
--------------------
Factory functions for every chart type used in the dashboard.
All functions return a plotly Figure; they never call st.plotly_chart()
directly so callers decide how / where to render them.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import scipy.stats as stats

from config import (
    PLOTLY_LAYOUT, CATEGORY_COLORS, CLUSTER_COLORS, PALETTE
)


# ---------------------------------------------------------------------------
# Layout helper
# ---------------------------------------------------------------------------

def _apply_theme(fig: go.Figure) -> go.Figure:
    fig.update_layout(**PLOTLY_LAYOUT)
    return fig


# ---------------------------------------------------------------------------
# Distribution charts
# ---------------------------------------------------------------------------

def histogram_kde(
    series: pd.Series,
    title: str = "Distribution",
    color: str = PALETTE["primary"],
    nbins: int = 30,
) -> go.Figure:
    """Histogram overlaid with a KDE curve."""
    data = series.dropna()
    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=data,
        nbinsx=nbins,
        name="Frequency",
        marker_color=color,
        opacity=0.65,
        histnorm="probability density",
    ))

    kde_x = np.linspace(data.min(), data.max(), 300)
    kde = stats.gaussian_kde(data)
    fig.add_trace(go.Scatter(
        x=kde_x,
        y=kde(kde_x),
        mode="lines",
        name="KDE",
        line=dict(color=PALETTE["warning"], width=2.5),
    ))

    fig.update_layout(title=title, xaxis_title=series.name, yaxis_title="Density")
    return _apply_theme(fig)


def box_plot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str = "Box Plot",
    color_sequence: Optional[list[str]] = None,
) -> go.Figure:
    """Grouped box plot with jitter for small samples."""
    color_sequence = color_sequence or CATEGORY_COLORS
    fig = px.box(
        df,
        x=x_col,
        y=y_col,
        color=x_col,
        title=title,
        color_discrete_sequence=color_sequence,
        points="outliers",
        notched=True,
    )
    fig.update_traces(marker_size=3, line_width=1.5)
    fig.update_layout(showlegend=False)
    return _apply_theme(fig)


def violin_plot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str = "Violin Plot",
) -> go.Figure:
    fig = px.violin(
        df, x=x_col, y=y_col, color=x_col, box=True, points="outliers",
        title=title, color_discrete_sequence=CATEGORY_COLORS,
    )
    fig.update_layout(showlegend=False)
    return _apply_theme(fig)


# ---------------------------------------------------------------------------
# Correlation / heatmap
# ---------------------------------------------------------------------------

def correlation_heatmap(df: pd.DataFrame, title: str = "Correlation Matrix") -> go.Figure:
    numeric = df.select_dtypes(include=np.number)
    corr = numeric.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)  # upper triangle only
    corr_display = corr.copy()
    corr_display[mask] = np.nan

    fig = go.Figure(go.Heatmap(
        z=corr_display.values,
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        colorscale=[
            [0.0,  "#DC2626"],
            [0.5,  "#1E293B"],
            [1.0,  "#2563EB"],
        ],
        zmin=-1, zmax=1,
        text=corr_display.round(2).values,
        texttemplate="%{text}",
        showscale=True,
        colorbar=dict(
            tickfont=dict(color="#94A3B8"),
            title=dict(text="r", font=dict(color="#94A3B8")),
        ),
    ))
    fig.update_layout(title=title)
    return _apply_theme(fig)


# ---------------------------------------------------------------------------
# Regression charts
# ---------------------------------------------------------------------------

def scatter_with_regression(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: Optional[str] = None,
    title: str = "Scatter + Regression",
) -> go.Figure:
    """Scatter plot with OLS regression line."""
    clean = df[[x_col, y_col]].dropna()
    m, b, r, p, se = stats.linregress(clean[x_col], clean[y_col])

    fig = go.Figure()

    if color_col:
        for i, (label, group) in enumerate(df.groupby(color_col)):
            fig.add_trace(go.Scatter(
                x=group[x_col], y=group[y_col],
                mode="markers",
                name=str(label),
                marker=dict(color=CATEGORY_COLORS[i % len(CATEGORY_COLORS)],
                            size=5, opacity=0.7),
            ))
    else:
        fig.add_trace(go.Scatter(
            x=clean[x_col], y=clean[y_col],
            mode="markers",
            name="Observations",
            marker=dict(color=PALETTE["primary"], size=5, opacity=0.6),
        ))

    x_range = np.linspace(clean[x_col].min(), clean[x_col].max(), 200)
    fig.add_trace(go.Scatter(
        x=x_range, y=m * x_range + b,
        mode="lines",
        name=f"OLS  R²={r**2:.3f}",
        line=dict(color=PALETTE["warning"], width=2.5, dash="solid"),
    ))

    fig.update_layout(
        title=title,
        xaxis_title=x_col,
        yaxis_title=y_col,
    )
    return _apply_theme(fig)


def residual_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Residual Plot",
) -> go.Figure:
    residuals = y_true - y_pred
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["Residuals vs Fitted", "Residual Distribution"])

    # Residuals vs fitted
    fig.add_trace(go.Scatter(
        x=y_pred, y=residuals, mode="markers",
        marker=dict(color=PALETTE["primary"], size=4, opacity=0.6),
        name="Residuals",
    ), row=1, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color=PALETTE["warning"],
                  row=1, col=1)

    # Histogram of residuals
    fig.add_trace(go.Histogram(
        x=residuals, nbinsx=30, name="Distribution",
        marker_color=PALETTE["secondary"], opacity=0.75,
        histnorm="probability density",
    ), row=1, col=2)

    # Overlay normal
    r_std = np.std(residuals)
    r_mean = np.mean(residuals)
    xs = np.linspace(residuals.min(), residuals.max(), 200)
    fig.add_trace(go.Scatter(
        x=xs, y=stats.norm.pdf(xs, r_mean, r_std),
        mode="lines", name="Normal",
        line=dict(color=PALETTE["warning"], width=2),
    ), row=1, col=2)

    fig.update_layout(title=title, showlegend=False)
    fig.update_xaxes(**PLOTLY_LAYOUT["xaxis"])
    fig.update_yaxes(**PLOTLY_LAYOUT["yaxis"])
    return _apply_theme(fig)


# ---------------------------------------------------------------------------
# Cluster charts
# ---------------------------------------------------------------------------

def pca_cluster_scatter(
    X_pca: np.ndarray,
    labels: np.ndarray,
    title: str = "Customer Segments (PCA)",
) -> go.Figure:
    fig = go.Figure()
    for k in sorted(np.unique(labels)):
        mask = labels == k
        fig.add_trace(go.Scatter(
            x=X_pca[mask, 0],
            y=X_pca[mask, 1],
            mode="markers",
            name=f"Cluster {k}",
            marker=dict(
                color=CLUSTER_COLORS[k % len(CLUSTER_COLORS)],
                size=6,
                opacity=0.75,
            ),
        ))
    fig.update_layout(
        title=title,
        xaxis_title="PC 1",
        yaxis_title="PC 2",
    )
    return _apply_theme(fig)


def elbow_plot(ks: list[int], inertias: list[float]) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=ks, y=inertias,
        mode="lines+markers",
        line=dict(color=PALETTE["primary"], width=2),
        marker=dict(size=8, color=PALETTE["primary"]),
        name="Inertia",
    ))
    fig.update_layout(
        title="Elbow Method – Optimal K",
        xaxis_title="Number of Clusters (K)",
        yaxis_title="Inertia (within-cluster SSE)",
    )
    return _apply_theme(fig)


# ---------------------------------------------------------------------------
# Time series charts
# ---------------------------------------------------------------------------

def time_series_line(
    df: pd.DataFrame,
    x_col: str,
    y_cols: list[str],
    title: str = "Time Series",
    ma_cols: Optional[list[str]] = None,
) -> go.Figure:
    colors = [PALETTE["primary"], PALETTE["accent"], PALETTE["warning"],
              PALETTE["secondary"], PALETTE["danger"]]
    fig = go.Figure()
    for i, col in enumerate(y_cols):
        fig.add_trace(go.Scatter(
            x=df[x_col], y=df[col],
            mode="lines",
            name=col,
            line=dict(color=colors[i % len(colors)], width=1.5),
        ))
    if ma_cols:
        for j, col in enumerate(ma_cols):
            fig.add_trace(go.Scatter(
                x=df[x_col], y=df[col],
                mode="lines",
                name=col,
                line=dict(color=colors[(j + len(y_cols)) % len(colors)],
                           width=2, dash="dot"),
            ))
    fig.update_layout(title=title, xaxis_title="Date")
    return _apply_theme(fig)


# ---------------------------------------------------------------------------
# Bar / categorical charts
# ---------------------------------------------------------------------------

def grouped_bar(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: Optional[str] = None,
    title: str = "Bar Chart",
    barmode: str = "group",
) -> go.Figure:
    fig = px.bar(
        df, x=x_col, y=y_col, color=color_col,
        title=title, barmode=barmode,
        color_discrete_sequence=CATEGORY_COLORS,
    )
    return _apply_theme(fig)


def pie_donut(
    labels: list,
    values: list,
    title: str = "Composition",
    hole: float = 0.4,
) -> go.Figure:
    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=hole,
        marker=dict(colors=CATEGORY_COLORS[:len(labels)],
                    line=dict(color=PALETTE["bg_dark"], width=2)),
        textinfo="label+percent",
        textfont=dict(color=PALETTE["text_primary"]),
    ))
    fig.update_layout(title=title, showlegend=True)
    return _apply_theme(fig)


def funnel_bar(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str = "",
) -> go.Figure:
    df_sorted = df.sort_values(y_col, ascending=True)
    fig = go.Figure(go.Bar(
        y=df_sorted[x_col].astype(str),
        x=df_sorted[y_col],
        orientation="h",
        marker=dict(
            color=df_sorted[y_col],
            colorscale=[[0, PALETTE["bg_card"]], [1, PALETTE["primary"]]],
            showscale=False,
        ),
    ))
    fig.update_layout(title=title, xaxis_title=y_col, yaxis_title=x_col)
    return _apply_theme(fig)


# ---------------------------------------------------------------------------
# Sampling comparison
# ---------------------------------------------------------------------------

def sampling_comparison(
    pop: pd.Series,
    samples: dict[str, pd.Series],
    title: str = "Population vs Samples",
) -> go.Figure:
    colors = [PALETTE["neutral"], PALETTE["primary"],
              PALETTE["accent"], PALETTE["warning"]]
    fig = go.Figure()

    kde_pop_x = np.linspace(pop.min(), pop.max(), 300)
    kde_pop = stats.gaussian_kde(pop.dropna())
    fig.add_trace(go.Scatter(
        x=kde_pop_x, y=kde_pop(kde_pop_x),
        mode="lines", name="Population",
        line=dict(color=colors[0], width=3),
    ))

    for i, (name, samp) in enumerate(samples.items()):
        samp = samp.dropna()
        if len(samp) < 2:
            continue
        kde_s_x = np.linspace(samp.min(), samp.max(), 200)
        kde_s = stats.gaussian_kde(samp)
        fig.add_trace(go.Scatter(
            x=kde_s_x, y=kde_s(kde_s_x),
            mode="lines", name=name,
            line=dict(color=colors[(i + 1) % len(colors)], width=2, dash="dash"),
        ))

    fig.update_layout(title=title, xaxis_title=pop.name, yaxis_title="Density")
    return _apply_theme(fig)
