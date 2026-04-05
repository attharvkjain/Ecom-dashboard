"""
components/sidebar.py
---------------------
Renders the left navigation sidebar and global dataset filters.
Returns the active page name and the filtered DataFrame.
"""

from __future__ import annotations

import streamlit as st
import pandas as pd

from config import PAGES, APP_TITLE, APP_ICON, PALETTE


def render_sidebar(df: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """
    Render the sidebar navigation + global filters.

    Returns
    -------
    active_page : str
    filtered_df : pd.DataFrame
    """
    with st.sidebar:
        # ── Brand header ──────────────────────────────────────────────────
        st.markdown(
            f"""
            <div style="text-align:center; padding: 0.5rem 0 1.5rem 0;">
                <div style="font-size:2rem;">{APP_ICON}</div>
                <div style="font-size:0.95rem; font-weight:700; color:#F1F5F9;
                            letter-spacing:-0.01em; margin-top:0.25rem;">
                    {APP_TITLE}
                </div>
                <div style="font-size:0.7rem; color:#475569; margin-top:2px;">
                    Customer Intelligence Dashboard
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="section-label">Navigation</div>',
            unsafe_allow_html=True,
        )
        active_page = st.radio(
            "page",
            PAGES,
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown('<div class="section-label">Global Filters</div>',
                    unsafe_allow_html=True)

        # ── Gender filter ─────────────────────────────────────────────────
        genders = ["All"] + sorted(df["Gender"].unique().tolist())
        sel_gender = st.selectbox("Gender", genders)

        # ── Membership filter ─────────────────────────────────────────────
        memberships = ["All"] + sorted(df["MembershipType"].unique().tolist())
        sel_membership = st.selectbox("Membership Type", memberships)

        # ── Spend range slider ────────────────────────────────────────────
        spend_min = float(df["TotalSpend"].min())
        spend_max = float(df["TotalSpend"].max())
        spend_range = st.slider(
            "Total Spend Range ($)",
            min_value=spend_min,
            max_value=spend_max,
            value=(spend_min, spend_max),
            step=10.0,
            format="$%.0f",
        )

        st.markdown("---")

        # ── Dataset meta ──────────────────────────────────────────────────
        st.markdown(
            f"""
            <div style="font-size:0.72rem; color:#475569; line-height:1.7;">
                <b style="color:#64748B;">Rows:</b> {len(df):,}<br/>
                <b style="color:#64748B;">Columns:</b> {df.shape[1]}<br/>
                <b style="color:#64748B;">Source:</b> Kaggle
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── Apply filters ─────────────────────────────────────────────────────
    filtered = df.copy()
    if sel_gender != "All":
        filtered = filtered[filtered["Gender"] == sel_gender]
    if sel_membership != "All":
        filtered = filtered[filtered["MembershipType"] == sel_membership]
    filtered = filtered[
        (filtered["TotalSpend"] >= spend_range[0])
        & (filtered["TotalSpend"] <= spend_range[1])
    ]

    return active_page, filtered
