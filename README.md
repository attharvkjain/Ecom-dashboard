# 🛒 E-Commerce Customer Intelligence Dashboard

A **production-quality Streamlit dashboard** for e-commerce customer behaviour analysis,
built with a clean modular architecture, dark professional theme, and rigorous statistical methods.

---

## 📦 Project Structure

```
ecommerce_dashboard/
│
├── app.py                        # Entry point; page routing
├── config.py                     # All constants, colours, theme tokens
├── requirements.txt
│
├── data/
│   └── loader.py                 # Dataset download, cleaning, caching
│
├── analysis/
│   ├── clustering.py             # K-Means, elbow method, silhouette
│   ├── distributions.py          # Distribution fitting (AIC, K-S)
│   ├── inference.py              # t-test, ANOVA, chi-squared, CIs
│   ├── regression.py             # Simple & multiple OLS (statsmodels)
│   ├── sampling.py               # Random, stratified, systematic sampling
│   ├── statistics.py             # Descriptive stats, normality tests
│   └── timeseries.py             # Monthly aggregation, rolling stats, ADF
│
├── components/
│   ├── cards.py                  # KPI cards, stats cards, CI cards
│   ├── charts.py                 # All Plotly chart factory functions
│   ├── layout.py                 # Page headers, dividers, plot+insight
│   └── sidebar.py                # Navigation + global filters
│
├── utils/
│   ├── helpers.py                # Statistical utilities, formatters
│   ├── preprocessing.py          # Scaling, encoding, sampling helpers
│   └── styling.py                # Custom CSS injection
│
└── pages/
    ├── overview.py               # Dataset Overview
    ├── customer_behavior.py      # Customer Behaviour Analysis
    ├── regression_analysis.py    # Regression Analysis
    ├── clustering_analysis.py    # Clustering
    ├── probability_analysis.py   # Probability Distributions
    ├── statistical_inference.py  # Statistical Inference
    ├── time_series_analysis.py   # Time Series
    └── sampling_analysis.py      # Sampling Techniques
```

---

## 🚀 Quick Start

### 1. Clone / Extract

```bash
cd ecommerce_dashboard
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. (Optional) Kaggle credentials

To download the real dataset automatically, place your `kaggle.json` at
`~/.kaggle/kaggle.json` (or set `KAGGLE_USERNAME` + `KAGGLE_KEY` env vars).

The dataset:
`https://www.kaggle.com/datasets/dhairyajeetsingh/ecommerce-customer-behavior-dataset`

**Without credentials**, the app auto-generates a realistic 1 000-row synthetic dataset
that mirrors the real schema. The first run saves it to `data/ecommerce_customer_data.csv`
for subsequent launches.

### 5. Run the dashboard

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 📊 Dashboard Pages

| Page | Analyses |
|------|----------|
| **Dataset Overview** | KPIs, missing values, correlation heatmap, distributions, normality tests |
| **Customer Behavior** | Spending patterns, session analysis, category preferences, box plots |
| **Regression Analysis** | Simple OLS, multiple regression, residual diagnostics, Q-Q plot |
| **Clustering** | K-Means, elbow method, silhouette, PCA scatter, radar chart |
| **Probability Distributions** | Distribution fitting (AIC), KDE, probability calculator, ECDF |
| **Statistical Inference** | t-test, ANOVA, Mann-Whitney U, chi-squared, CI plots, CLT demo |
| **Time Series** | Monthly trends, rolling stats, seasonality, MoM change, ADF test |
| **Sampling Techniques** | Random, stratified, systematic; bias-variance comparison |

---

## 🎨 Design Decisions

- **Dark theme**: Professional `#0F172A` background with `#1E293B` card panels
- **No rainbow charts**: Muted blue/violet/emerald palette with consistent tokens
- **All charts via Plotly**: Interactive hover, zoom, export; `go.Figure` factory pattern
- **Modular analysis modules**: Pure functions — no Streamlit calls — maximise testability
- **Global filters in sidebar**: Gender, membership, spend range applied across all pages
- **Insight cards**: Every chart followed by a plain-English statistical interpretation

---

## 🔧 Dependencies

```
streamlit==1.32.0
pandas==2.2.1
numpy==1.26.4
plotly==5.20.0
scikit-learn==1.4.1
scipy==1.13.0
statsmodels==0.14.1
seaborn==0.13.2
matplotlib==3.8.3
kaggle==1.6.6
```

---

## 📝 Notes

- The `data/` directory is created automatically on first run.
- All `@st.cache_data` decorators use a 1-hour TTL; clear cache with
  `streamlit cache clear` or restart the app.
- For large real datasets, increase `RANDOM_SEED` and adjust `DEFAULT_N_CLUSTERS`
  in `config.py` without touching any analysis code.
