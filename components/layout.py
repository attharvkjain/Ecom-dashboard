"""
components/layout.py
--------------------
Page-level layout helpers: page headers, dividers, tab wrappers, etc.
"""

import streamlit as st


def page_header(title: str, subtitle: str = "", icon: str = "") -> None:
    """Render a consistent page title + subtitle block."""
    st.markdown(
        f"""
        <div style="margin-bottom: 1.5rem;">
            <h1 style="margin:0; padding:0;">
                {icon + " " if icon else ""}{title}
            </h1>
            {"" if not subtitle else
             f'<p style="color:#64748B; margin:0.3rem 0 0 0; font-size:0.9rem;">{subtitle}</p>'}
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str, help_text: str = "") -> None:
    """Render a section sub-header with optional tooltip."""
    col, _ = st.columns([8, 1])
    with col:
        st.markdown(f"#### {title}")
    if help_text:
        st.caption(help_text)


def divider() -> None:
    st.markdown("<hr>", unsafe_allow_html=True)


def plot_and_insight(fig, insight_text: str, key: str | None = None) -> None:
    """
    Display a Plotly chart followed by a styled insight card.
    Encapsulates the recurring pattern: chart → interpretation.
    """
    from utils.styling import insight_card
    st.plotly_chart(fig, use_container_width=True, key=key)
    insight_card(insight_text)
