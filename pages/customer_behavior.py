"""
pages/customer_behavior.py
--------------------------
Customer Behaviour Analysis: spending patterns, session metrics,
category preferences, box plots comparing demographic groups.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components.cards import kpi_row, stats_cards
from components.charts import (
    box_plot,
    violin_plot,
    grouped_bar,
    pie_donut,
    funnel_bar,
    histogram_kde,
)
from components.layout import page_header, section_header, plot_and_insight, divider
from config import PALETTE, CATEGORY_COLORS, PLOTLY_LAYOUT
from utils.styling import insight_card, section_label


def render(df: pd.DataFrame) -> None:
    page_header(
        "Customer Behavior Analysis",
        subtitle="Spending patterns, session metrics, category preferences, and group comparisons.",
        icon="👤",
    )

    kpi_row(df)
    divider()

    tab_spend, tab_session, tab_category, tab_box, tab_satisfaction = st.tabs([
        "💰 Spending",
        "🖥️ Session Behavior",
        "🛍️ Category Preferences",
        "📦 Box Plot Analysis",
        "⭐ Satisfaction",
    ])

    # ─────────────────────────────────────────────────────────────────────
    # TAB 1 – Spending
    # ─────────────────────────────────────────────────────────────────────
    with tab_spend:
        section_header("Spending Distribution")
        c_left, c_right = st.columns(2)

        with c_left:
            fig_spend = histogram_kde(
                df["TotalSpend"],
                title="Total Spend Distribution",
                color=PALETTE["primary"],
            )
            plot_and_insight(
                fig_spend,
                f"Average spend: <b>${df['TotalSpend'].mean():,.2f}</b> with "
                f"median ${df['TotalSpend'].median():,.2f}. "
                f"Skewness = {df['TotalSpend'].skew():.2f} — "
                "the right tail reflects high-value outlier purchases.",
                key="cb_spend_hist",
            )

        with c_right:
            fig_items = histogram_kde(
                df["ItemsPurchased"],
                title="Items Purchased Distribution",
                color=PALETTE["secondary"],
            )
            plot_and_insight(
                fig_items,
                f"Customers purchase on average <b>{df['ItemsPurchased'].mean():.1f} items</b> "
                f"per transaction (median {df['ItemsPurchased'].median():.0f}). "
                "The distribution follows a Poisson-like shape.",
                key="cb_items_hist",
            )

        # Spend per membership
        section_header("Spend by Membership Tier")
        mem_agg = (
            df.groupby("MembershipType")["TotalSpend"]
            .agg(["mean", "median", "count", "sum"])
            .reset_index()
        )
        mem_agg.columns = ["MembershipType", "Mean", "Median", "Customers", "TotalRevenue"]

        col1, col2 = st.columns(2)
        with col1:
            fig_mem_spend = go.Figure()
            for i, row in mem_agg.iterrows():
                fig_mem_spend.add_trace(go.Bar(
                    x=[row["MembershipType"]],
                    y=[row["Mean"]],
                    name=row["MembershipType"],
                    marker_color=CATEGORY_COLORS[i],
                    text=[f"${row['Mean']:,.0f}"],
                    textposition="outside",
                ))
            fig_mem_spend.update_layout(
                **PLOTLY_LAYOUT,
                title="Mean Spend by Membership",
                showlegend=False,
            )
            st.plotly_chart(fig_mem_spend, use_container_width=True)

        with col2:
            fig_mem_rev = pie_donut(
                mem_agg["MembershipType"].tolist(),
                mem_agg["TotalRevenue"].tolist(),
                title="Revenue Share by Membership",
            )
            st.plotly_chart(fig_mem_rev, use_container_width=True)

        best_mem = mem_agg.sort_values("Mean", ascending=False).iloc[0]
        insight_card(
            f"<b>{best_mem['MembershipType']}</b> members have the highest average spend "
            f"at <b>${best_mem['Mean']:,.2f}</b>, "
            f"representing {best_mem['TotalRevenue'] / mem_agg['TotalRevenue'].sum() * 100:.1f}% "
            "of total revenue despite being a minority segment."
        )

        # Spend per gender
        section_header("Spend by Gender")
        gen_agg = df.groupby("Gender")["TotalSpend"].mean().reset_index()
        col3, col4 = st.columns(2)
        with col3:
            fig_gen = go.Figure(go.Bar(
                x=gen_agg["Gender"],
                y=gen_agg["TotalSpend"],
                marker_color=CATEGORY_COLORS[:2],
                text=gen_agg["TotalSpend"].round(2).apply(lambda v: f"${v:,.2f}"),
                textposition="outside",
            ))
            fig_gen.update_layout(**PLOTLY_LAYOUT, title="Avg Spend by Gender",
                                  showlegend=False)
            st.plotly_chart(fig_gen, use_container_width=True)
        with col4:
            stats_cards(df["TotalSpend"], "TotalSpend")

    # ─────────────────────────────────────────────────────────────────────
    # TAB 2 – Session Behavior
    # ─────────────────────────────────────────────────────────────────────
    with tab_session:
        section_header("Session Duration Analysis")
        col1, col2 = st.columns(2)

        with col1:
            fig_sess = histogram_kde(
                df["SessionDuration"],
                title="Session Duration (minutes)",
                color=PALETTE["accent"],
            )
            plot_and_insight(
                fig_sess,
                f"Median session: <b>{df['SessionDuration'].median():.1f} min</b>. "
                "The exponential-like shape suggests most visitors make quick purchases "
                "while a subset of engaged shoppers browse significantly longer.",
                key="cb_sess_hist",
            )

        with col2:
            # Session duration by device
            fig_dev = box_plot(
                df, "DeviceType", "SessionDuration",
                title="Session Duration by Device",
            )
            plot_and_insight(
                fig_dev,
                "Mobile users tend to have shorter, more transactional sessions. "
                "Desktop users browse longer, suggesting richer product exploration "
                "behaviour that may lead to higher basket sizes.",
                key="cb_dev_box",
            )

        # Engagement score
        section_header("Engagement Score Distribution",
                       "Composite score: 40% session time, 30% rating, 30% recency")
        fig_eng = histogram_kde(
            df["EngagementScore"],
            title="Engagement Score",
            color=PALETTE["warning"],
        )
        plot_and_insight(
            fig_eng,
            f"Mean engagement score: <b>{df['EngagementScore'].mean():.3f}</b>. "
            "High engagement (> 0.6) customers are candidates for loyalty programme upsell. "
            "Low engagement (< 0.2) customers are churn risks.",
            key="cb_eng_hist",
        )

        # Days since last purchase
        section_header("Customer Recency")
        fig_recency = histogram_kde(
            df["DaysSinceLastPurchase"],
            title="Days Since Last Purchase",
            color=PALETTE["danger"],
            nbins=40,
        )
        plot_and_insight(
            fig_recency,
            f"Average recency: <b>{df['DaysSinceLastPurchase'].mean():.0f} days</b>. "
            f"{(df['DaysSinceLastPurchase'] < 30).mean() * 100:.1f}% of customers "
            "purchased within the last 30 days — a healthy active-user base.",
            key="cb_recency_hist",
        )

    # ─────────────────────────────────────────────────────────────────────
    # TAB 3 – Category Preferences
    # ─────────────────────────────────────────────────────────────────────
    with tab_category:
        section_header("Category Preference Overview")

        cat_agg = (
            df.groupby("PreferredCategory")
            .agg(
                Customers=("CustomerID", "count") if "CustomerID" in df.columns else ("TotalSpend", "count"),
                AvgSpend=("TotalSpend", "mean"),
                TotalRevenue=("TotalSpend", "sum"),
            )
            .reset_index()
            .sort_values("TotalRevenue", ascending=False)
        )

        col1, col2 = st.columns(2)
        with col1:
            fig_cat_rev = funnel_bar(
                cat_agg, "PreferredCategory", "TotalRevenue",
                title="Revenue by Product Category",
            )
            st.plotly_chart(fig_cat_rev, use_container_width=True)
        with col2:
            fig_cat_spend = funnel_bar(
                cat_agg, "PreferredCategory", "AvgSpend",
                title="Avg Order Value by Category",
            )
            st.plotly_chart(fig_cat_spend, use_container_width=True)

        top_cat = cat_agg.iloc[0]
        insight_card(
            f"<b>{top_cat['PreferredCategory']}</b> drives the most revenue "
            f"(<b>${top_cat['TotalRevenue']:,.0f}</b>) with an average order value of "
            f"<b>${top_cat['AvgSpend']:,.2f}</b>. "
            "Category mix can inform personalised homepage recommendations."
        )

        # Category × membership heatmap
        section_header("Category Preference by Membership Tier")
        cat_mem = pd.crosstab(df["PreferredCategory"], df["MembershipType"], normalize="index") * 100
        fig_hm = go.Figure(go.Heatmap(
            z=cat_mem.values,
            x=cat_mem.columns.tolist(),
            y=cat_mem.index.tolist(),
            colorscale=[[0, PALETTE["bg_card"]], [1, PALETTE["primary"]]],
            text=cat_mem.round(1).values,
            texttemplate="%{text}%",
            showscale=True,
        ))
        fig_hm.update_layout(**PLOTLY_LAYOUT, title="Category Distribution Within Each Tier (%)")
        st.plotly_chart(fig_hm, use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────
    # TAB 4 – Box Plot Analysis
    # ─────────────────────────────────────────────────────────────────────
    with tab_box:
        section_header(
            "Box Plot Comparison",
            "Whiskers extend to 1.5 × IQR; notches show 95% CI on the median.",
        )

        box_cfg = st.selectbox(
            "Comparison",
            [
                "TotalSpend by Gender",
                "TotalSpend by MembershipType",
                "SessionDuration by DeviceType",
                "AverageRating by MembershipType",
                "ItemsPurchased by Gender",
                "SpendPerItem by DeviceType",
            ],
            key="cb_box_cfg",
        )

        mapping = {
            "TotalSpend by Gender":               ("Gender",         "TotalSpend"),
            "TotalSpend by MembershipType":       ("MembershipType", "TotalSpend"),
            "SessionDuration by DeviceType":      ("DeviceType",     "SessionDuration"),
            "AverageRating by MembershipType":    ("MembershipType", "AverageRating"),
            "ItemsPurchased by Gender":           ("Gender",         "ItemsPurchased"),
            "SpendPerItem by DeviceType":         ("DeviceType",     "SpendPerItem"),
        }
        x_col, y_col = mapping[box_cfg]

        col_box, col_violin = st.columns(2)
        with col_box:
            fig_box = box_plot(df, x_col, y_col, title=f"{y_col} by {x_col}")
            st.plotly_chart(fig_box, use_container_width=True)
        with col_violin:
            fig_vln = violin_plot(df, x_col, y_col, title=f"{y_col} by {x_col} (Violin)")
            st.plotly_chart(fig_vln, use_container_width=True)

        # Outlier stats
        group_stats = (
            df.groupby(x_col)[y_col]
            .describe(percentiles=[0.25, 0.5, 0.75])
            .round(2)
        )
        st.dataframe(group_stats, use_container_width=True)

        # IQR outlier detection
        from utils.preprocessing import flag_outliers
        n_outliers = flag_outliers(df, y_col).sum()
        pct_outliers = n_outliers / len(df) * 100
        insight_card(
            f"<b>Outlier analysis ({y_col}):</b> "
            f"{n_outliers:,} records ({pct_outliers:.1f}%) fall outside the 1.5 × IQR fence. "
            "Notched boxes indicate whether group medians differ significantly — "
            "non-overlapping notches suggest a statistically meaningful difference."
        )

    # ─────────────────────────────────────────────────────────────────────
    # TAB 5 – Satisfaction
    # ─────────────────────────────────────────────────────────────────────
    with tab_satisfaction:
        section_header("Satisfaction Level Analysis")

        sat_counts = df["SatisfactionLevel"].value_counts().reset_index()
        sat_counts.columns = ["SatisfactionLevel", "Count"]

        col1, col2 = st.columns(2)
        with col1:
            fig_sat = pie_donut(
                sat_counts["SatisfactionLevel"].tolist(),
                sat_counts["Count"].tolist(),
                title="Satisfaction Distribution",
            )
            st.plotly_chart(fig_sat, use_container_width=True)
        with col2:
            sat_spend = df.groupby("SatisfactionLevel")["TotalSpend"].mean().reset_index()
            fig_sat_spend = grouped_bar(
                sat_spend, "SatisfactionLevel", "TotalSpend",
                title="Avg Spend by Satisfaction",
            )
            st.plotly_chart(fig_sat_spend, use_container_width=True)

        sat_rating = df.groupby("SatisfactionLevel")["AverageRating"].mean().reset_index()
        top_sat = sat_counts.iloc[0]
        insight_card(
            f"<b>{top_sat['SatisfactionLevel']}</b> is the most common satisfaction level "
            f"({top_sat['Count'] / len(df) * 100:.1f}% of customers). "
            "Satisfied customers show higher average spend, confirming that positive "
            "experience directly drives revenue."
        )
