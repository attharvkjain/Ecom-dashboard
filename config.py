"""
config.py
---------
Centralised configuration for the E-Commerce Customer Behavior Dashboard.
All constants, colour palettes, layout settings and theme tokens live here
so every module imports from one authoritative source.
"""

# ---------------------------------------------------------------------------
# Project metadata
# ---------------------------------------------------------------------------
APP_TITLE = "E-Commerce Customer Intelligence"
APP_ICON = "🛒"
APP_VERSION = "1.0.0"
DATASET_NAME = "dhairyajeetsingh/ecommerce-customer-behavior-dataset"
DATASET_FILE = "ecommerce_customer_data.csv"

# ---------------------------------------------------------------------------
# Colour palette  (muted, professional – no rainbow)
# ---------------------------------------------------------------------------
PALETTE = {
    "primary":      "#2563EB",   # blue
    "secondary":    "#7C3AED",   # violet
    "accent":       "#059669",   # emerald
    "warning":      "#D97706",   # amber
    "danger":       "#DC2626",   # red
    "neutral":      "#6B7280",   # slate-gray
    "bg_dark":      "#0F172A",   # page background
    "bg_card":      "#1E293B",   # card / panel background
    "bg_input":     "#273548",   # input / select background
    "text_primary": "#F1F5F9",   # primary text
    "text_muted":   "#94A3B8",   # muted / caption text
    "border":       "#334155",   # subtle borders
    "success":      "#10B981",
}

# Ordered sequential for categorical series (gender, device, membership …)
CATEGORY_COLORS = [
    "#2563EB", "#7C3AED", "#059669", "#D97706", "#DC2626",
    "#0EA5E9", "#8B5CF6", "#10B981",
]

# Cluster-specific palette
CLUSTER_COLORS = ["#2563EB", "#7C3AED", "#059669", "#D97706", "#DC2626"]

# ---------------------------------------------------------------------------
# Plotly layout defaults – applied via update_layout()
# ---------------------------------------------------------------------------
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, system-ui, sans-serif", color="#94A3B8", size=12),
    title_font=dict(family="Inter, system-ui, sans-serif", color="#F1F5F9", size=16),
    legend=dict(
        bgcolor="rgba(30,41,59,0.8)",
        bordercolor="#334155",
        borderwidth=1,
        font=dict(color="#94A3B8"),
    ),
    xaxis=dict(
        gridcolor="#1E293B",
        zerolinecolor="#334155",
        linecolor="#334155",
        tickfont=dict(color="#94A3B8"),
        title_font=dict(color="#94A3B8"),
    ),
    yaxis=dict(
        gridcolor="#1E293B",
        zerolinecolor="#334155",
        linecolor="#334155",
        tickfont=dict(color="#94A3B8"),
        title_font=dict(color="#94A3B8"),
    ),
    margin=dict(l=40, r=20, t=50, b=40),
    hoverlabel=dict(bgcolor="#1E293B", font_color="#F1F5F9", bordercolor="#334155"),
)

# ---------------------------------------------------------------------------
# Statistical / ML defaults
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
DEFAULT_N_CLUSTERS = 4
MAX_CLUSTERS = 10
CONFIDENCE_LEVEL = 0.95
SAMPLE_SIZES = [50, 100, 200, 500]

# ---------------------------------------------------------------------------
# Page routing
# ---------------------------------------------------------------------------
PAGES = [
    "📊 Dataset Overview",
    "👤 Customer Behavior",
    "📈 Regression Analysis",
    "🔵 Clustering",
    "🎲 Probability Distributions",
    "🔬 Statistical Inference",
    "🕐 Time Series",
    "🎯 Sampling Techniques",
]
