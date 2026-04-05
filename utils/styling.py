"""
utils/styling.py
----------------
Injects custom CSS into the Streamlit app for a professional dark-themed UI.
Call inject_custom_css() once at the top of app.py.
"""

import streamlit as st


CUSTOM_CSS = """
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Root variables ── */
:root {
    --bg-dark:      #0F172A;
    --bg-card:      #1E293B;
    --bg-input:     #273548;
    --text-primary: #F1F5F9;
    --text-muted:   #94A3B8;
    --border:       #334155;
    --primary:      #2563EB;
    --secondary:    #7C3AED;
    --accent:       #059669;
    --warning:      #D97706;
    --danger:       #DC2626;
}

/* ── Global reset ── */
html, body, [class*="css"] {
    font-family: 'Inter', system-ui, sans-serif !important;
    background-color: var(--bg-dark) !important;
    color: var(--text-primary) !important;
}

/* ── Main container ── */
.main .block-container {
    padding: 1.5rem 2rem 3rem 2rem;
    max-width: 1400px;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background-color: #0B1120 !important;
    border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .block-container {
    padding: 1.5rem 1rem;
}

/* ── Headers ── */
h1 { font-size: 1.8rem !important; font-weight: 700 !important; color: var(--text-primary) !important; letter-spacing: -0.02em; }
h2 { font-size: 1.3rem !important; font-weight: 600 !important; color: var(--text-primary) !important; letter-spacing: -0.01em; }
h3 { font-size: 1.05rem !important; font-weight: 500 !important; color: var(--text-muted) !important; }

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1rem 1.25rem;
}
[data-testid="stMetricLabel"]  { color: var(--text-muted) !important; font-size: 0.78rem !important; font-weight: 500; text-transform: uppercase; letter-spacing: 0.05em; }
[data-testid="stMetricValue"]  { color: var(--text-primary) !important; font-size: 1.6rem !important; font-weight: 700; }
[data-testid="stMetricDelta"]  { font-size: 0.82rem !important; }

/* ── Tabs ── */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: var(--bg-card);
    border-radius: 8px;
    padding: 4px;
    gap: 4px;
    border: 1px solid var(--border);
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    border-radius: 6px;
    color: var(--text-muted) !important;
    font-weight: 500;
    padding: 6px 16px;
}
[data-testid="stTabs"] [aria-selected="true"] {
    background: var(--primary) !important;
    color: white !important;
}

/* ── Selectbox / Slider ── */
[data-testid="stSelectbox"] > div > div,
[data-testid="stMultiSelect"] > div > div {
    background: var(--bg-input) !important;
    border-color: var(--border) !important;
    color: var(--text-primary) !important;
    border-radius: 8px;
}
[data-testid="stSlider"] { accent-color: var(--primary); }

/* ── Expander ── */
[data-testid="stExpander"] {
    background: var(--bg-card);
    border: 1px solid var(--border) !important;
    border-radius: 10px;
    overflow: hidden;
}
[data-testid="stExpander"] summary {
    color: var(--text-primary) !important;
    font-weight: 500;
    padding: 0.75rem 1rem;
}

/* ── DataFrames ── */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
}

/* ── Dividers ── */
hr { border-color: var(--border) !important; margin: 1.5rem 0; }

/* ── Alerts / info boxes ── */
[data-testid="stAlert"] {
    border-radius: 8px;
    border-left-width: 4px;
}

/* ── Custom card class ── */
.insight-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-left: 4px solid var(--primary);
    border-radius: 8px;
    padding: 1rem 1.25rem;
    margin: 0.75rem 0;
    font-size: 0.9rem;
    color: var(--text-muted);
    line-height: 1.6;
}
.insight-card b { color: var(--text-primary); }

/* ── Section divider with label ── */
.section-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin: 1.5rem 0 0.5rem 0;
}

/* ── Stat badge ── */
.stat-badge {
    display: inline-block;
    background: rgba(37,99,235,0.15);
    color: #60A5FA;
    border: 1px solid rgba(37,99,235,0.3);
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 2px;
}

/* ── Plotly chart container ── */
[data-testid="stPlotlyChart"] {
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    background: var(--bg-card);
    padding: 4px;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg-dark); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
"""


def inject_custom_css() -> None:
    """Inject the custom dark-theme CSS into the Streamlit page."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def insight_card(text: str) -> None:
    """Render a styled insight / interpretation card."""
    st.markdown(f'<div class="insight-card">{text}</div>', unsafe_allow_html=True)


def section_label(text: str) -> None:
    """Render a small ALL-CAPS section label above a block."""
    st.markdown(f'<div class="section-label">{text}</div>', unsafe_allow_html=True)


def stat_badge(text: str) -> str:
    """Return HTML for an inline stat badge."""
    return f'<span class="stat-badge">{text}</span>'
