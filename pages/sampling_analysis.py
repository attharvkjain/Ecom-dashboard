"""
pages/sampling_analysis.py
---------------------------
Sampling techniques: random, stratified, systematic.
Visualises population vs sample distributions and quantifies bias.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import scipy.stats as stats
import streamlit as st

from analysis.sampling import compare_sampling_methods, sampling_statistics_table
from components.charts import sampling_comparison
from components.layout import page_header, section_header, plot_and_insight, divider
from config import PALETTE, PLOTLY_LAYOUT, CATEGORY_COLORS
from utils.styling import insight_card


def render(df: pd.DataFrame) -> None:
    page_header(
        "Sampling Techniques",
        subtitle="Compare random, stratified and systematic sampling against the full population.",
        icon="🎯",
    )

    tab_compare, tab_bias, tab_theory = st.tabs([
        "📊 Distribution Comparison",
        "📐 Bias & Variance",
        "📖 Theory",
    ])

    numeric_opts = [c for c in ["TotalSpend", "SessionDuration", "AverageRating",
                                 "ItemsPurchased", "DaysSinceLastPurchase"]
                    if c in df.columns]
    cat_opts = [c for c in ["Gender", "MembershipType", "DeviceType", "SatisfactionLevel"]
                if c in df.columns]

    with st.sidebar:
        st.markdown("---")
        st.markdown('<div class="section-label">Sampling Controls</div>',
                    unsafe_allow_html=True)
        feat     = st.selectbox("Feature to compare", numeric_opts, key="samp_feat")
        strat    = st.selectbox("Stratify by",        cat_opts,    key="samp_strat")
        n_samp   = st.slider("Sample size (n)", 30, min(500, len(df)), 100, key="samp_n")
        n_reps   = st.slider("Repeated draws (for variance)", 20, 200, 50, key="samp_reps")

    with st.spinner("Running sampling comparison …"):
        comp = compare_sampling_methods(df, feat, strat, n_samp, n_reps)

    # ─────────────────────────────────────────────────────────────────────
    # TAB 1 – Distribution Comparison
    # ─────────────────────────────────────────────────────────────────────
    with tab_compare:
        section_header("Population vs Sample KDE")
        samples_dict = {
            f"Random (n={n_samp})":     comp.random,
            f"Stratified (n={n_samp})": comp.stratified,
            f"Systematic (n={n_samp})": comp.systematic,
        }
        fig_kde = sampling_comparison(comp.population, samples_dict,
                                      title=f"Population vs Sampling Methods — {feat}")
        plot_and_insight(
            fig_kde,
            "The thick grey line is the population KDE. "
            "Good sampling methods should closely track it. "
            "Stratified sampling tends to produce the most faithful representation "
            "when the population is heterogeneous across strata.",
            key="samp_kde",
        )

        # Summary statistics table
        section_header("Sampling Statistics Comparison")
        tbl = sampling_statistics_table(comp)
        st.dataframe(
            tbl.style.background_gradient(subset=["Bias"], cmap="Reds").format(
                {c: "{:.4f}" for c in tbl.select_dtypes(float).columns}
            ),
            use_container_width=True,
        )

        insight_card(
            f"<b>Stratified sampling</b> achieves bias = {comp.bias_stratified:.4f} — "
            f"{'the lowest' if comp.bias_stratified <= comp.bias_random and comp.bias_stratified <= comp.bias_systematic else 'competitive'} "
            f"among all methods (population mean = {comp.population.mean():.4f}). "
            "By proportionally representing each stratum it avoids under- or over-sampling "
            "any segment."
        )

    # ─────────────────────────────────────────────────────────────────────
    # TAB 2 – Bias & Variance
    # ─────────────────────────────────────────────────────────────────────
    with tab_bias:
        section_header("Bias-Variance Trade-off",
                       f"Estimated from {n_reps} repeated draws of n = {n_samp}.")

        methods = ["Random", "Stratified", "Systematic"]
        biases  = [comp.bias_random, comp.bias_stratified, comp.bias_systematic]
        variances = [comp.var_random, comp.var_stratified, comp.var_systematic]

        col1, col2 = st.columns(2)
        with col1:
            fig_bias = go.Figure(go.Bar(
                x=methods, y=biases,
                marker_color=CATEGORY_COLORS[:3],
                text=[f"{b:.5f}" for b in biases],
                textposition="outside",
            ))
            fig_bias.update_layout(
                **PLOTLY_LAYOUT,
                title=f"Mean Absolute Bias ({n_reps} draws)",
                yaxis_title="|Bias|",
                showlegend=False,
            )
            st.plotly_chart(fig_bias, use_container_width=True)

        with col2:
            fig_var = go.Figure(go.Bar(
                x=methods, y=variances,
                marker_color=CATEGORY_COLORS[:3],
                text=[f"{v:.6f}" for v in variances],
                textposition="outside",
            ))
            fig_var.update_layout(
                **PLOTLY_LAYOUT,
                title=f"Variance of Sample Means ({n_reps} draws)",
                yaxis_title="Variance",
                showlegend=False,
            )
            st.plotly_chart(fig_var, use_container_width=True)

        best_bias = methods[int(np.argmin(biases))]
        best_var  = methods[int(np.argmin(variances))]
        insight_card(
            f"<b>Lowest bias:</b> {best_bias} sampling. "
            f"<b>Lowest variance:</b> {best_var} sampling. "
            "A good sampling strategy minimises both. "
            "Stratified sampling typically wins on bias because it ensures "
            "proportional group representation, reducing systematic error."
        )

        # Sampling error vs n (conceptual)
        section_header("Theoretical Standard Error vs Sample Size")
        pop_std = float(comp.population.std())
        ns = np.arange(10, min(len(df), 501), 10)
        se_theoretical = pop_std / np.sqrt(ns)

        fig_se = go.Figure(go.Scatter(
            x=ns, y=se_theoretical,
            mode="lines",
            line=dict(color=PALETTE["primary"], width=2.5),
            name="SE = σ / √n",
        ))
        fig_se.add_vline(x=n_samp, line_dash="dash", line_color=PALETTE["warning"],
                         annotation_text=f"Current n={n_samp}")
        fig_se.update_layout(
            **PLOTLY_LAYOUT,
            title=f"Standard Error of the Mean vs Sample Size (σ={pop_std:.2f})",
            xaxis_title="Sample Size (n)",
            yaxis_title="Standard Error",
        )
        st.plotly_chart(fig_se, use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────
    # TAB 3 – Theory
    # ─────────────────────────────────────────────────────────────────────
    with tab_theory:
        section_header("Sampling Method Theory")
        st.markdown("""
#### Random Sampling
Every element has an **equal probability** of selection. Simple to implement but can 
accidentally over- or under-represent sub-groups in small samples.

**Bias:** Low on average; higher variance across draws.  
**Best for:** Homogeneous populations; when a sampling frame is available.

---

#### Stratified Sampling
The population is divided into **non-overlapping strata** (e.g. Membership Tier). 
Elements are sampled proportionally from each stratum.

**Bias:** Lower than simple random sampling for heterogeneous populations.  
**Best for:** Populations with distinct sub-groups that differ meaningfully on the variable of interest.

*Formula:* $n_h = n \\times (N_h / N)$  where $n_h$ = stratum sample size, $N_h$ = stratum population.

---

#### Systematic Sampling
A **random start** is chosen within [0, k) and then every $k$-th element is selected,  
where $k = \\lfloor N/n \\rfloor$.

**Bias:** Similar to random sampling; can introduce periodicity bias if the list has a cycle  
that aligns with $k$.  
**Best for:** Ordered lists (production lines, sorted customer databases).

---

#### Standard Error of the Mean
$$SE = \\frac{\\sigma}{\\sqrt{n}}$$

Increasing $n$ reduces the standard error and thus the width of confidence intervals,  
improving estimate precision.
        """)

        st.markdown("---")
        st.markdown("**Key take-away for e-commerce analytics:**")
        insight_card(
            "When analysing customer cohorts (Gold vs Silver vs Bronze members), "
            "<b>stratified sampling</b> is the preferred method. It guarantees "
            "representation of all membership tiers even when one tier dominates "
            "the population — preventing the analysis from being dominated by the "
            "majority class and producing more reliable inter-group comparisons."
        )
