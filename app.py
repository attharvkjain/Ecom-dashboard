"""
app.py
------
Entry point for the E-Commerce Customer Behaviour Dashboard.

Run with:
    streamlit run app.py

Architecture
------------
- config.py          : all constants, colours, theme tokens
- data/loader.py     : dataset acquisition, cleaning, caching
- analysis/          : pure statistical computation modules
- components/        : reusable Streamlit UI components
- utils/             : helpers, preprocessing, styling
- pages/             : one module per dashboard page

Design decisions
----------------
1. The sidebar drives navigation via `st.radio`; no multi-file Streamlit pages
   are used so the project remains a single deployable app.
2. Global filters are applied in the sidebar and the filtered DataFrame is
   passed to each page — analyses always reflect the user's selection.
3. All data-heavy computations are wrapped in `st.cache_data` to avoid
   redundant work across re-renders.
4. The dark theme is injected once as custom CSS (utils/styling.py) so all
   Plotly charts and Streamlit components share a consistent look.
"""

import sys
import pathlib

# ── Ensure all local packages are importable ──────────────────────────────
sys.path.insert(0, str(pathlib.Path(__file__).parent))

import streamlit as st

# ── Page config must be the FIRST Streamlit call ─────────────────────────
st.set_page_config(
    page_title="E-Commerce Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

from config import PAGES
from data.loader import load_data
from utils.styling import inject_custom_css
from components.sidebar import render_sidebar

# ── Inject theme ──────────────────────────────────────────────────────────
inject_custom_css()

# ── Load data (cached) ────────────────────────────────────────────────────
df = load_data()

# ── Sidebar: navigation + filters ────────────────────────────────────────
active_page, filtered_df = render_sidebar(df)

# ── Route to the active page ──────────────────────────────────────────────
if active_page == PAGES[0]:                      # 📊 Dataset Overview
    from pages.overview import render
    render(filtered_df)

elif active_page == PAGES[1]:                    # 👤 Customer Behavior
    from pages.customer_behavior import render
    render(filtered_df)

elif active_page == PAGES[2]:                    # 📈 Regression Analysis
    from pages.regression_analysis import render
    render(filtered_df)

elif active_page == PAGES[3]:                    # 🔵 Clustering
    from pages.clustering_analysis import render
    render(filtered_df)

elif active_page == PAGES[4]:                    # 🎲 Probability Distributions
    from pages.probability_analysis import render
    render(filtered_df)

elif active_page == PAGES[5]:                    # 🔬 Statistical Inference
    from pages.statistical_inference import render
    render(filtered_df)

elif active_page == PAGES[6]:                    # 🕐 Time Series
    from pages.time_series_analysis import render
    render(filtered_df)

elif active_page == PAGES[7]:                    # 🎯 Sampling Techniques
    from pages.sampling_analysis import render
    render(filtered_df)

# ── Footer ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="text-align:center; padding: 2rem 0 0.5rem 0;
                font-size:0.72rem; color:#334155;">
        E-Commerce Customer Intelligence Dashboard &nbsp;·&nbsp;
        Built with Streamlit &amp; Plotly &nbsp;·&nbsp;
        Data: Kaggle / dhairyajeetsingh
    </div>
    """,
    unsafe_allow_html=True,
)
