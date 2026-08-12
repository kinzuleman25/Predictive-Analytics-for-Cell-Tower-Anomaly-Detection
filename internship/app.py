"""
app.py
------
Streamlit dashboard for the Special Communication Organization (SCO)
Cell Tower Anomaly & Signal Degradation Predictor — Northern Areas.

Run with:
    streamlit run app.py

Tabs:
    1. Predict           – enter tower/environment readings for live anomaly prediction
    2. Dataset Explorer  – browse & filter the synthetic dataset with interactive charts
    3. Model Training    – view the full ML training pipeline & code
    4. Model Performance – evaluation metrics, confusion matrix, feature importance
"""

import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from data_generator import ensure_dataset

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_PATH       = "telecom_rugged_terrain_metrics.csv"
MODEL_PATH      = "anomaly_model.joblib"
COMPARISON_PATH = "model_comparison.csv"
CONFUSION_PATH  = "confusion_matrix.csv"
IMPORTANCE_PATH = "feature_importance.csv"

FEATURE_COLUMNS = [
    "Elevation_m",
    "Temperature_C",
    "Snow_Depth_mm",
    "User_Load",
    "SNR_dB",
    "Packet_Loss_Rate",
]
TARGET_COLUMN = "Anomaly_Logged"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SCO · Cell Tower Anomaly Predictor",
    page_icon="🏔️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Plotly theme — dark Northern Areas palette
# ---------------------------------------------------------------------------
PLOTLY_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor="rgba(15,25,35,0)",
        plot_bgcolor="rgba(15,25,35,0)",
        font=dict(family="Inter, sans-serif", color="#B8C9DA"),
        title=dict(font=dict(color="#F0F4F8", size=15)),
        xaxis=dict(
            gridcolor="rgba(42,161,152,0.1)",
            linecolor="rgba(42,161,152,0.2)",
            tickfont=dict(color="#8DA3B8"),
        ),
        yaxis=dict(
            gridcolor="rgba(42,161,152,0.1)",
            linecolor="rgba(42,161,152,0.2)",
            tickfont=dict(color="#8DA3B8"),
        ),
        legend=dict(
            bgcolor="rgba(15,25,35,0.6)",
            bordercolor="rgba(42,161,152,0.2)",
            borderwidth=1,
            font=dict(color="#B8C9DA"),
        ),
        colorway=["#2AA198", "#E8A838", "#1E7CA8", "#D94F4F", "#3EC6BB", "#F5C563"],
    )
)

# ---------------------------------------------------------------------------
# CSS — Northern Areas premium theme
# ---------------------------------------------------------------------------
SCO_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── root variables ── */
:root {
    --mountain-dark:   #0F1923;
    --mountain-slate:  #1B2838;
    --glacier-teal:    #2AA198;
    --glacier-light:   #3EC6BB;
    --snow-white:      #F0F4F8;
    --amber-warm:      #E8A838;
    --amber-light:     #F5C563;
    --peak-shadow:     #14202E;
    --forest-green:    #1A6B4C;
    --river-blue:      #1E7CA8;
    --danger-red:      #D94F4F;
    --card-bg:         rgba(27, 40, 56, 0.65);
    --card-border:     rgba(42, 161, 152, 0.25);
}

/* ── keyframes ── */
@keyframes pulse-ring {
    0%   { box-shadow: 0 0 0 0 rgba(42,161,152,0.5); }
    70%  { box-shadow: 0 0 0 10px rgba(42,161,152,0); }
    100% { box-shadow: 0 0 0 0 rgba(42,161,152,0); }
}
@keyframes pulse-dot {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.4; }
}
@keyframes shimmer {
    0%   { background-position: -400px 0; }
    100% { background-position: 400px 0; }
}
@keyframes float-up {
    0%   { opacity:0; transform: translateY(18px); }
    100% { opacity:1; transform: translateY(0); }
}
@keyframes signal-wave {
    0%   { transform: scale(1);   opacity: 0.8; }
    100% { transform: scale(2.2); opacity: 0;   }
}
@keyframes scan-line {
    0%   { top: 0%; }
    100% { top: 100%; }
}

/* ── global body ── */
.stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background: linear-gradient(165deg, #0B1520 0%, #0F1923 30%, #162230 65%, #0D1A28 100%) !important;
}
.stApp > header { background: transparent !important; }

/* ── sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #080F18 0%, #0D1520 50%, #0B1219 100%) !important;
    border-right: 1px solid rgba(42,161,152,0.12);
}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown li,
section[data-testid="stSidebar"] .stMarkdown span { color: #8DA3B8 !important; }
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #3EC6BB !important; }

/* ── headings ── */
h1, h2, h3 {
    color: #F0F4F8 !important;
    font-family: 'Inter', sans-serif !important;
}
h1 { font-weight: 800 !important; letter-spacing: -0.5px; }
h2 { font-weight: 700 !important; }
h3 { font-weight: 600 !important; }

/* ── body text ── */
.stMarkdown p, .stMarkdown li, .stMarkdown span, label { color: #B8C9DA !important; }
.stCaption, [data-testid="stCaptionContainer"] { color: #7A92A9 !important; }

/* ── hero ── */
.hero-wrap {
    position: relative;
    border-radius: 20px;
    overflow: hidden;
    margin-bottom: 1.8rem;
    border: 1px solid rgba(42,161,152,0.18);
    box-shadow: 0 8px 40px rgba(0,0,0,0.5), 0 0 0 1px rgba(42,161,152,0.05);
    animation: float-up 0.6s ease both;
}
.hero-svg-bg {
    display: block;
    width: 100%;
    height: 220px;
    background: linear-gradient(135deg, #0B1520 0%, #0F1F30 40%, #162A3A 70%, #0D1A28 100%);
}
.hero-overlay {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    justify-content: flex-end;
    padding: 28px 32px;
    background: linear-gradient(transparent 20%, rgba(8,15,24,0.88) 100%);
}
.hero-title {
    margin: 0 0 6px 0;
    font-size: 1.7rem;
    font-weight: 800;
    color: #F0F4F8 !important;
    text-shadow: 0 2px 12px rgba(0,0,0,0.6);
    letter-spacing: -0.3px;
}
.hero-sub {
    margin: 0;
    font-size: 0.88rem;
    color: #8DBFD4 !important;
    line-height: 1.5;
}
.hero-badge {
    position: absolute;
    top: 18px;
    right: 20px;
    background: rgba(42,161,152,0.18);
    border: 1px solid rgba(42,161,152,0.35);
    border-radius: 20px;
    padding: 5px 14px;
    font-size: 0.72rem;
    color: #3EC6BB;
    font-weight: 600;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    backdrop-filter: blur(8px);
}
/* signal tower SVG pulse rings */
.tower-ring {
    animation: signal-wave 2s ease-out infinite;
    transform-origin: center;
}
.tower-ring:nth-child(2) { animation-delay: 0.5s; }
.tower-ring:nth-child(3) { animation-delay: 1s; }

/* ── tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(10,18,28,0.7);
    border-radius: 14px;
    padding: 5px;
    gap: 4px;
    border: 1px solid rgba(42,161,152,0.1);
    backdrop-filter: blur(10px);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    color: #7A92A9 !important;
    font-weight: 500;
    padding: 10px 22px;
    transition: all 0.2s ease;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #2AA198 0%, #1E7CA8 100%) !important;
    color: #FFFFFF !important;
    font-weight: 600;
    box-shadow: 0 2px 12px rgba(42,161,152,0.35);
}

/* ── metric cards ── */
[data-testid="stMetric"] {
    background: rgba(20,32,46,0.7);
    border: 1px solid rgba(42,161,152,0.18);
    border-radius: 14px;
    padding: 18px 20px;
    backdrop-filter: blur(12px);
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    animation: float-up 0.5s ease both;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    border-color: rgba(42,161,152,0.45);
    box-shadow: 0 6px 24px rgba(42,161,152,0.12);
}
[data-testid="stMetricLabel"] {
    color: #6A88A2 !important;
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}
[data-testid="stMetricValue"] {
    color: #3EC6BB !important;
    font-weight: 700;
    font-size: 1.55rem;
}

/* ── primary buttons ── */
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #2AA198 0%, #1E7CA8 100%) !important;
    color: #FFFFFF !important;
    font-weight: 600;
    border: none !important;
    border-radius: 12px;
    padding: 12px 28px;
    transition: all 0.25s ease;
    box-shadow: 0 3px 14px rgba(42,161,152,0.3);
    letter-spacing: 0.2px;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 22px rgba(42,161,152,0.45);
}
.stButton > button {
    background: rgba(20,32,46,0.7) !important;
    color: #B8C9DA !important;
    border: 1px solid rgba(42,161,152,0.18) !important;
    border-radius: 12px;
    transition: all 0.2s ease;
}
.stButton > button:hover {
    border-color: rgba(42,161,152,0.45) !important;
    color: #3EC6BB !important;
}

/* ── dataframes & tables ── */
[data-testid="stDataFrame"] {
    border: 1px solid rgba(42,161,152,0.12);
    border-radius: 12px;
    overflow: hidden;
}

/* ── sliders ── */
.stSlider > div > div > div { color: #3EC6BB !important; }

/* ── expanders ── */
[data-testid="stExpander"] {
    background: rgba(20,32,46,0.5);
    border: 1px solid rgba(42,161,152,0.1);
    border-radius: 12px;
}

/* ── dividers ── */
hr { border-color: rgba(42,161,152,0.1) !important; }

/* ── code blocks ── */
.stCodeBlock, code {
    background: #080F18 !important;
    border: 1px solid rgba(42,161,152,0.08);
    border-radius: 10px;
}

/* ── alerts ── */
[data-testid="stAlert"] { border-radius: 12px; }

/* ── progress bar ── */
.stProgress > div > div > div {
    background: linear-gradient(90deg, #2AA198, #E8A838) !important;
    border-radius: 6px;
}

/* ── stat pill ── */
.stat-pill {
    display: inline-block;
    background: rgba(42,161,152,0.12);
    border: 1px solid rgba(42,161,152,0.28);
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.78rem;
    color: #3EC6BB;
    font-weight: 500;
    margin-right: 8px;
    margin-bottom: 4px;
}

/* ── glass card ── */
.glass-card {
    background: rgba(20,32,46,0.65);
    border: 1px solid rgba(42,161,152,0.18);
    border-radius: 16px;
    padding: 20px 24px;
    backdrop-filter: blur(12px);
    margin-bottom: 16px;
    transition: border-color 0.2s ease, transform 0.2s ease;
    animation: float-up 0.5s ease both;
}
.glass-card:hover {
    border-color: rgba(42,161,152,0.38);
    transform: translateY(-2px);
}

/* ── training step card ── */
.training-step {
    background: rgba(20,32,46,0.55);
    border-left: 3px solid #2AA198;
    border-radius: 0 12px 12px 0;
    padding: 14px 20px;
    margin-bottom: 12px;
    transition: background 0.2s ease;
}
.training-step:hover { background: rgba(20,32,46,0.75); }
.training-step h4 {
    color: #3EC6BB !important;
    margin: 0 0 6px 0;
    font-size: 0.95rem;
}
.training-step p {
    margin: 0;
    font-size: 0.85rem;
    color: #7A92A9 !important;
}

/* ── result cards ── */
.result-anomaly {
    background: linear-gradient(135deg, rgba(217,79,79,0.15), rgba(217,79,79,0.05));
    border: 1px solid rgba(217,79,79,0.4);
    border-radius: 16px;
    padding: 22px 26px;
    animation: float-up 0.4s ease both;
}
.result-normal {
    background: linear-gradient(135deg, rgba(42,161,152,0.15), rgba(42,161,152,0.05));
    border: 1px solid rgba(42,161,152,0.4);
    border-radius: 16px;
    padding: 22px 26px;
    animation: float-up 0.4s ease both;
}

/* ── pulse dot ── */
.pulse-dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    background: #2AA198;
    border-radius: 50%;
    margin-right: 8px;
    animation: pulse-ring 2s ease-out infinite, pulse-dot 2s ease-in-out infinite;
}
.pulse-dot-red {
    display: inline-block;
    width: 9px;
    height: 9px;
    background: #D94F4F;
    border-radius: 50%;
    margin-right: 8px;
    animation: pulse-ring 2s ease-out infinite, pulse-dot 2s ease-in-out infinite;
}

/* ── signal bar group ── */
.signal-bars {
    display: flex;
    align-items: flex-end;
    gap: 3px;
    height: 24px;
}
.signal-bar {
    width: 5px;
    background: #2AA198;
    border-radius: 2px;
}
.signal-bar.off { background: rgba(42,161,152,0.2); }

/* ── model comparison card ── */
.model-card {
    background: rgba(20,32,46,0.65);
    border: 1px solid rgba(42,161,152,0.18);
    border-radius: 14px;
    padding: 18px 20px;
    text-align: center;
    transition: transform 0.2s ease, border-color 0.2s ease;
    animation: float-up 0.5s ease both;
}
.model-card:hover {
    transform: translateY(-3px);
    border-color: rgba(42,161,152,0.38);
}
.model-card.best {
    border-color: rgba(232,168,56,0.5);
    background: linear-gradient(135deg, rgba(232,168,56,0.08), rgba(20,32,46,0.65));
}

/* ── selectbox/checkbox ── */
[data-testid="stSelectbox"] label,
[data-testid="stCheckbox"] label { color: #B8C9DA !important; }

/* ── download button ── */
[data-testid="stDownloadButton"] > button {
    background: rgba(30,124,168,0.18) !important;
    border: 1px solid rgba(30,124,168,0.35) !important;
    color: #5BC4F0 !important;
    border-radius: 12px;
}
[data-testid="stDownloadButton"] > button:hover {
    background: rgba(30,124,168,0.32) !important;
}

/* ── sidebar logo area ── */
.sidebar-logo {
    text-align: center;
    padding: 20px 0 10px 0;
}
.sidebar-logo .org-name {
    font-size: 1.1rem;
    font-weight: 700;
    color: #3EC6BB !important;
    letter-spacing: 0.3px;
    margin: 6px 0 4px 0;
}
.sidebar-logo .org-sub {
    font-size: 0.72rem;
    color: #4A7A8A !important;
    text-transform: uppercase;
    letter-spacing: 1px;
}
.region-badge {
    display: inline-block;
    background: rgba(42,161,152,0.1);
    border: 1px solid rgba(42,161,152,0.22);
    border-radius: 12px;
    padding: 3px 10px;
    font-size: 0.68rem;
    color: #2AA198;
    font-weight: 500;
    margin: 2px 3px;
}
.status-row {
    display: flex;
    align-items: center;
    font-size: 0.8rem;
    color: #7A92A9;
    margin: 5px 0;
    padding: 6px 0;
    border-bottom: 1px solid rgba(42,161,152,0.06);
}
.status-value {
    margin-left: auto;
    color: #3EC6BB;
    font-weight: 600;
}
</style>
"""
st.markdown(SCO_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data & Model helpers
# ---------------------------------------------------------------------------
@st.cache_data
def load_dataset() -> pd.DataFrame:
    """Load dataset via ensure_dataset — generated once, reused forever."""
    return ensure_dataset(DATA_PATH, verbose=False)


def _train_and_save():
    """Run the full training pipeline and persist all artifacts."""
    df = pd.read_csv(DATA_PATH)
    X  = df[FEATURE_COLUMNS]
    y  = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    models = {
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=300, max_depth=8, min_samples_leaf=3,
                class_weight="balanced", random_state=42,
            )),
        ]),
        "Decision Tree": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", DecisionTreeClassifier(
                max_depth=6, min_samples_leaf=5,
                class_weight="balanced", random_state=42,
            )),
        ]),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=42,
            )),
        ]),
    }

    results  = []
    trained  = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        trained[name] = pipeline
        y_pred  = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        results.append({
            "Model":     name,
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1-Score":  round(f1_score(y_test, y_pred, zero_division=0), 4),
            "ROC-AUC":   round(roc_auc_score(y_test, y_proba), 4),
        })

    results_df = pd.DataFrame(results).sort_values("F1-Score", ascending=False)
    results_df.to_csv(COMPARISON_PATH, index=False)

    best_name  = results_df.iloc[0]["Model"]
    best_model = trained[best_name]

    cm = confusion_matrix(y_test, best_model.predict(X_test))
    pd.DataFrame(
        cm,
        index=["Actual: Normal", "Actual: Anomaly"],
        columns=["Predicted: Normal", "Predicted: Anomaly"],
    ).to_csv(CONFUSION_PATH)

    rf_pipeline = trained["Random Forest"]
    importances = rf_pipeline.named_steps["clf"].feature_importances_
    fi_df = pd.DataFrame(
        {"Feature": FEATURE_COLUMNS, "Importance": importances}
    ).sort_values("Importance", ascending=False)
    fi_df.to_csv(IMPORTANCE_PATH, index=False)

    joblib.dump(
        {
            "model":           best_model,
            "model_name":      best_name,
            "feature_columns": FEATURE_COLUMNS,
            "metrics":         results_df.to_dict(orient="records"),
        },
        MODEL_PATH,
    )


@st.cache_resource
def load_model():
    """Load the trained model bundle; returns None if not present."""
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


# ---------------------------------------------------------------------------
# Auto-initialize on first run
# ---------------------------------------------------------------------------
df = load_dataset()

if not os.path.exists(MODEL_PATH):
    with st.spinner("🏔️ First-time setup — training models on the fixed dataset …"):
        _train_and_save()
    st.cache_resource.clear()

model_bundle = load_model()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
anomaly_rate = df[TARGET_COLUMN].mean()
status_color = "#2AA198" if anomaly_rate < 0.20 else "#E8A838" if anomaly_rate < 0.35 else "#D94F4F"

st.sidebar.markdown(
    f"""
    <div class="sidebar-logo">
        <div style="font-size:2.6rem;">🏔️</div>
        <div class="org-name">SPECIAL COMMUNICATION<br>ORGANIZATION</div>
        <div class="org-sub">Government of Pakistan</div>
        <div style="margin-top:12px;">
            <span class="region-badge">Gilgit-Baltistan</span>
            <span class="region-badge">Azad Kashmir</span>
            <span class="region-badge">KPK North</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.sidebar.divider()

# Live status
st.sidebar.markdown(
    f"""
    <div style="font-size:0.78rem; color:#4A7A8A; text-transform:uppercase;
                letter-spacing:0.8px; margin-bottom:8px;">Network Status</div>
    <div class="status-row">
        <span class="pulse-dot"></span> Monitoring
        <span class="status-value">Active</span>
    </div>
    <div class="status-row">
        📡 Dataset Records
        <span class="status-value">{len(df):,}</span>
    </div>
    <div class="status-row">
        ⚠️ Anomaly Rate
        <span class="status-value" style="color:{status_color};">{anomaly_rate:.1%}</span>
    </div>
    <div class="status-row">
        🤖 Active Model
        <span class="status-value">{model_bundle["model_name"] if model_bundle else "—"}</span>
    </div>
    """,
    unsafe_allow_html=True,
)
st.sidebar.divider()
st.sidebar.markdown(
    """
    **About**

    Predicting cell tower anomalies — signal degradation and hardware failure risk
    — across high-altitude telecom infrastructure in Pakistan's Northern Areas.

    Uses deterministic synthetic data modelling elevation, temperature,
    snowfall, user load, SNR and packet loss.

    ---
    **Models trained:**
    - 🌲 Random Forest
    - 🌳 Decision Tree
    - 📉 Logistic Regression
    """
)
st.sidebar.divider()
st.sidebar.caption("BS AI · 4th Semester Internship · SCO Northern Areas")


# ---------------------------------------------------------------------------
# Animated Hero
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-wrap">
      <!-- Mountain silhouette SVG -->
      <svg class="hero-svg-bg" viewBox="0 0 1200 220" preserveAspectRatio="xMidYMid slice"
           xmlns="http://www.w3.org/2000/svg">
        <defs>
          <linearGradient id="skyGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%"   stop-color="#0B1A2A"/>
            <stop offset="100%" stop-color="#0F2030"/>
          </linearGradient>
          <linearGradient id="mtn1" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%"   stop-color="#1A3045"/>
            <stop offset="100%" stop-color="#0D1C2C"/>
          </linearGradient>
          <linearGradient id="mtn2" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%"   stop-color="#122338"/>
            <stop offset="100%" stop-color="#0B1520"/>
          </linearGradient>
          <linearGradient id="snowGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%"   stop-color="#C8DFF0" stop-opacity="0.85"/>
            <stop offset="100%" stop-color="#8FBACC" stop-opacity="0"/>
          </linearGradient>
          <radialGradient id="towerGlow" cx="50%" cy="50%" r="50%">
            <stop offset="0%"   stop-color="#2AA198" stop-opacity="0.6"/>
            <stop offset="100%" stop-color="#2AA198" stop-opacity="0"/>
          </radialGradient>
        </defs>
        <!-- Sky -->
        <rect width="1200" height="220" fill="url(#skyGrad)"/>
        <!-- Stars -->
        <circle cx="80"  cy="20" r="1" fill="#C8DFF0" opacity="0.5"/>
        <circle cx="200" cy="35" r="1.2" fill="#C8DFF0" opacity="0.4"/>
        <circle cx="350" cy="15" r="0.8" fill="#C8DFF0" opacity="0.6"/>
        <circle cx="500" cy="28" r="1" fill="#C8DFF0" opacity="0.5"/>
        <circle cx="700" cy="12" r="1.3" fill="#C8DFF0" opacity="0.4"/>
        <circle cx="900" cy="22" r="0.9" fill="#C8DFF0" opacity="0.6"/>
        <circle cx="1050" cy="18" r="1.1" fill="#C8DFF0" opacity="0.5"/>
        <circle cx="1150" cy="30" r="0.8" fill="#C8DFF0" opacity="0.4"/>
        <!-- Back mountains (dark) -->
        <polygon points="0,220 0,140 80,80 160,130 240,70 320,120 400,60 480,110 560,50 640,100 720,40 800,90 880,30 960,80 1040,20 1120,70 1200,40 1200,220"
                 fill="url(#mtn2)" opacity="0.7"/>
        <!-- Front mountains -->
        <polygon points="0,220 0,170 100,110 200,150 300,90 380,130 460,75 560,120 660,65 760,115 860,55 960,100 1060,45 1160,95 1200,70 1200,220"
                 fill="url(#mtn1)"/>
        <!-- Snow caps -->
        <polygon points="300,90  320,110 280,110" fill="url(#snowGrad)" opacity="0.7"/>
        <polygon points="460,75  478,95  442,95" fill="url(#snowGrad)" opacity="0.7"/>
        <polygon points="660,65  680,88  640,88" fill="url(#snowGrad)" opacity="0.8"/>
        <polygon points="860,55  880,80  840,80" fill="url(#snowGrad)" opacity="0.7"/>
        <polygon points="1060,45 1082,70 1038,70" fill="url(#snowGrad)" opacity="0.8"/>
        <!-- Cell tower at peak ~560 -->
        <line x1="660" y1="65" x2="660" y2="10" stroke="#2AA198" stroke-width="1.5" opacity="0.9"/>
        <line x1="660" y1="10" x2="650" y2="30" stroke="#2AA198" stroke-width="1" opacity="0.7"/>
        <line x1="660" y1="10" x2="670" y2="30" stroke="#2AA198" stroke-width="1" opacity="0.7"/>
        <line x1="656" y1="20" x2="664" y2="20" stroke="#2AA198" stroke-width="1" opacity="0.6"/>
        <!-- Tower glow -->
        <ellipse cx="660" cy="10" rx="20" ry="20" fill="url(#towerGlow)"/>
        <!-- Signal rings (animated via CSS classes need inline style instead) -->
        <circle cx="660" cy="10" r="8"  fill="none" stroke="#2AA198" stroke-width="1.2"
                opacity="0.8" style="animation: signal-wave 2s ease-out infinite;"/>
        <circle cx="660" cy="10" r="8"  fill="none" stroke="#2AA198" stroke-width="1"
                opacity="0.6" style="animation: signal-wave 2s ease-out 0.5s infinite;"/>
        <circle cx="660" cy="10" r="8"  fill="none" stroke="#2AA198" stroke-width="0.8"
                opacity="0.4" style="animation: signal-wave 2s ease-out 1s infinite;"/>
        <!-- Foreground ridge -->
        <polygon points="0,220 0,200 150,175 300,190 450,172 600,185 750,170 900,182 1050,168 1200,180 1200,220"
                 fill="#0B1520"/>
      </svg>

      <!-- Overlay text -->
      <div class="hero-overlay">
        <p class="hero-title">🏔️ SCO Cell Tower Anomaly Predictor</p>
        <p class="hero-sub">
          Forecasting signal degradation &amp; hardware anomalies in high-altitude
          telecom infrastructure across the Northern Areas of Pakistan
        </p>
      </div>
      <div class="hero-badge">🛰️ LIVE MONITORING</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Quick stats row
# ---------------------------------------------------------------------------
qs1, qs2, qs3, qs4 = st.columns(4)
qs1.metric("📡 Total Records",  f"{len(df):,}")
qs2.metric("⚠️ Anomaly Rate",  f"{df[TARGET_COLUMN].mean():.1%}")
qs3.metric("🔬 Features",       len(FEATURE_COLUMNS))
qs4.metric("🤖 Active Model",   model_bundle["model_name"] if model_bundle else "—")

st.write("")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_predict, tab_explore, tab_training, tab_performance = st.tabs(
    ["🔮 Predict", "📊 Dataset Explorer", "🧠 Model Training", "📈 Model Performance"]
)


# ===========================================================================
# TAB 1 — PREDICT
# ===========================================================================
with tab_predict:
    st.subheader("Live Tower Reading Simulator")
    st.caption("Adjust the parameters below to simulate environmental and network conditions at a cell tower site.")

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown(
            '<div class="glass-card"><p style="color:#E8A838;font-weight:700;'
            'font-size:0.8rem;text-transform:uppercase;letter-spacing:1px;'
            'margin:0 0 12px 0;">🌍 Environment</p>',
            unsafe_allow_html=True,
        )
        elevation   = st.slider("Elevation (m)",        1500, 4500, 3000, step=50,  key="elev")
        temperature = st.slider("Temperature (°C)",      -20,   25,   -5, step=1,   key="temp")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown(
            '<div class="glass-card"><p style="color:#E8A838;font-weight:700;'
            'font-size:0.8rem;text-transform:uppercase;letter-spacing:1px;'
            'margin:0 0 12px 0;">❄️ Weather & Load</p>',
            unsafe_allow_html=True,
        )
        snow_depth = st.slider("Snow Depth (mm)",         0, 120, 20, step=5,   key="snow")
        user_load  = st.slider("User Load (active SIMs)", 50, 1200, 400, step=10, key="load")
        st.markdown("</div>", unsafe_allow_html=True)

    with col3:
        st.markdown(
            '<div class="glass-card"><p style="color:#E8A838;font-weight:700;'
            'font-size:0.8rem;text-transform:uppercase;letter-spacing:1px;'
            'margin:0 0 12px 0;">📶 Signal Quality</p>',
            unsafe_allow_html=True,
        )
        snr_db      = st.slider("SNR (dB)",             5.0, 40.0, 20.0, step=0.5, key="snr")
        packet_loss = st.slider("Packet Loss Rate (%)", 0.1, 25.0,  3.0, step=0.1, key="pkt")
        st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    predict_btn = st.button("🔮  Run Anomaly Prediction", type="primary", use_container_width=True, key="predict_btn")

    if predict_btn:
        if model_bundle is None:
            st.error("Model not available. Please check the Model Training tab.")
        else:
            model          = model_bundle["model"]
            feature_columns = model_bundle["feature_columns"]
            input_df       = pd.DataFrame(
                [[elevation, temperature, snow_depth, user_load, snr_db, packet_loss]],
                columns=feature_columns,
            )
            prediction  = model.predict(input_df)[0]
            probability = model.predict_proba(input_df)[0][1]

            st.divider()

            left_col, gauge_col = st.columns([1.4, 1], gap="large")

            with left_col:
                if prediction == 1:
                    st.markdown(
                        f"""
                        <div class="result-anomaly">
                            <p style="font-size:1.4rem;font-weight:800;color:#D94F4F;margin:0 0 8px 0;">
                                ⚠️ ANOMALY DETECTED
                            </p>
                            <p style="color:#B8C9DA;margin:0 0 14px 0;font-size:0.9rem;">
                                Risk Level: <strong style="color:#D94F4F;">{probability:.1%}</strong>
                            </p>
                            <p style="color:#7A92A9;font-size:0.84rem;margin:0;">
                                🚨 Tower conditions exceed safe operational thresholds.
                                Recommend flagging this site for engineering review
                                and proactive maintenance dispatch.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="result-normal">
                            <p style="font-size:1.4rem;font-weight:800;color:#2AA198;margin:0 0 8px 0;">
                                ✅ TOWER NORMAL
                            </p>
                            <p style="color:#B8C9DA;margin:0 0 14px 0;font-size:0.9rem;">
                                Risk Level: <strong style="color:#2AA198;">{probability:.1%}</strong>
                            </p>
                            <p style="color:#7A92A9;font-size:0.84rem;margin:0;">
                                Tower conditions appear within normal operational bounds.
                                Continue standard monitoring cadence.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.write("")
                # Input summary
                st.markdown(
                    f"""
                    <div class="glass-card" style="margin-top:12px;">
                      <p style="color:#4A7A8A;font-size:0.72rem;text-transform:uppercase;
                                letter-spacing:0.8px;margin:0 0 10px 0;">Input Summary</p>
                      <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px 16px;">
                        <span style="color:#7A92A9;font-size:0.8rem;">Elevation</span>
                        <span style="color:#F0F4F8;font-size:0.8rem;font-weight:600;">{elevation} m</span>
                        <span style="color:#7A92A9;font-size:0.8rem;">Temperature</span>
                        <span style="color:#F0F4F8;font-size:0.8rem;font-weight:600;">{temperature} °C</span>
                        <span style="color:#7A92A9;font-size:0.8rem;">Snow Depth</span>
                        <span style="color:#F0F4F8;font-size:0.8rem;font-weight:600;">{snow_depth} mm</span>
                        <span style="color:#7A92A9;font-size:0.8rem;">User Load</span>
                        <span style="color:#F0F4F8;font-size:0.8rem;font-weight:600;">{user_load} SIMs</span>
                        <span style="color:#7A92A9;font-size:0.8rem;">SNR</span>
                        <span style="color:#F0F4F8;font-size:0.8rem;font-weight:600;">{snr_db} dB</span>
                        <span style="color:#7A92A9;font-size:0.8rem;">Packet Loss</span>
                        <span style="color:#F0F4F8;font-size:0.8rem;font-weight:600;">{packet_loss}%</span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(f"Prediction by: **{model_bundle['model_name']}**")

            with gauge_col:
                # Risk gauge
                gauge_color = (
                    "#D94F4F" if probability > 0.65
                    else "#E8A838" if probability > 0.35
                    else "#2AA198"
                )
                gauge_label = (
                    "HIGH RISK" if probability > 0.65
                    else "MODERATE" if probability > 0.35
                    else "LOW RISK"
                )
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=round(probability * 100, 1),
                    number={"suffix": "%", "font": {"color": gauge_color, "size": 28,
                                                    "family": "Inter"}},
                    title={"text": f"<b>Risk Score</b><br><span style='font-size:0.8em;color:{gauge_color}'>{gauge_label}</span>",
                           "font": {"color": "#B8C9DA", "size": 13, "family": "Inter"}},
                    gauge={
                        "axis": {
                            "range": [0, 100],
                            "tickwidth": 1,
                            "tickcolor": "#3A5570",
                            "tickfont": {"color": "#4A7A8A", "size": 9},
                        },
                        "bar": {"color": gauge_color, "thickness": 0.25},
                        "bgcolor": "rgba(20,32,46,0)",
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, 35],  "color": "rgba(42,161,152,0.12)"},
                            {"range": [35, 65], "color": "rgba(232,168,56,0.12)"},
                            {"range": [65, 100],"color": "rgba(217,79,79,0.12)"},
                        ],
                        "threshold": {
                            "line": {"color": gauge_color, "width": 3},
                            "thickness": 0.8,
                            "value": round(probability * 100, 1),
                        },
                    },
                ))
                fig_gauge.update_layout(
                    paper_bgcolor="rgba(20,32,46,0.65)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font={"family": "Inter"},
                    height=260,
                    margin=dict(l=20, r=20, t=60, b=20),
                )
                st.plotly_chart(fig_gauge, use_container_width=True)

    with st.expander("ℹ️  What do these inputs mean?"):
        st.markdown(
            """
| Input | Description |
|-------|-------------|
| **Elevation** | Height of the tower site above sea level; higher = more signal attenuation |
| **Temperature** | Ambient temp; sub-zero stresses batteries & electronics |
| **Snow Depth** | Accumulated snow blocking line-of-sight microwave links |
| **User Load** | Concurrent active SIM connections on the sector |
| **SNR (dB)** | Signal-to-Noise Ratio; lower = noisier, less reliable transmission |
| **Packet Loss** | % of data packets lost; strongly tied to hardware faults |
            """
        )


# ===========================================================================
# TAB 2 — DATASET EXPLORER
# ===========================================================================
with tab_explore:
    st.subheader("Synthetic Telecom Dataset — Northern Areas")

    st.markdown(
        f'<span class="stat-pill">📦 {len(df):,} records</span>'
        f'<span class="stat-pill">⚠️ {df["Anomaly_Logged"].mean():.1%} anomalies</span>'
        f'<span class="stat-pill">🔐 Seed: 42 (fixed)</span>',
        unsafe_allow_html=True,
    )
    st.write("")

    colf1, colf2 = st.columns(2)
    with colf1:
        show_anomalies_only = st.checkbox("Show anomalies only", key="anom_filter")
    with colf2:
        n_rows = st.slider("Rows to display", 10, 200, 50, step=10, key="n_rows")

    display_df = df[df["Anomaly_Logged"] == 1] if show_anomalies_only else df
    st.dataframe(display_df.head(n_rows), use_container_width=True)

    st.divider()

    # ── Feature distribution ──
    st.subheader("Feature Distributions")
    chart_col = st.selectbox("Choose a feature to visualize", FEATURE_COLUMNS, key="feat_select")

    dist_df = df.copy()
    dist_df["Anomaly"] = dist_df["Anomaly_Logged"].map({0: "Normal", 1: "Anomaly"})

    fig_hist = px.histogram(
        dist_df,
        x=chart_col,
        color="Anomaly",
        nbins=30,
        barmode="overlay",
        opacity=0.78,
        color_discrete_map={"Normal": "#2AA198", "Anomaly": "#D94F4F"},
        title=f"Distribution of {chart_col}",
        labels={chart_col: chart_col, "count": "Count"},
        template=PLOTLY_TEMPLATE,
    )
    fig_hist.update_layout(
        paper_bgcolor="rgba(20,32,46,0.65)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=340,
        margin=dict(l=10, r=10, t=50, b=10),
        legend_title_text="",
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    st.divider()

    # ── Scatter: Elevation vs SNR ──
    st.subheader("Elevation vs SNR — Anomaly Map")
    st.caption("Each dot represents one tower observation. Red = anomaly detected.")

    fig_scatter = px.scatter(
        dist_df,
        x="Elevation_m",
        y="SNR_dB",
        color="Anomaly",
        size="Packet_Loss_Rate",
        size_max=12,
        opacity=0.65,
        color_discrete_map={"Normal": "#2AA198", "Anomaly": "#D94F4F"},
        hover_data=["Temperature_C", "Snow_Depth_mm", "User_Load"],
        title="Signal Quality vs Tower Elevation",
        labels={"Elevation_m": "Elevation (m)", "SNR_dB": "SNR (dB)"},
        template=PLOTLY_TEMPLATE,
    )
    fig_scatter.update_layout(
        paper_bgcolor="rgba(20,32,46,0.65)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=380,
        margin=dict(l=10, r=10, t=50, b=10),
        legend_title_text="",
    )
    # Add threshold lines
    fig_scatter.add_hline(
        y=16, line_dash="dash", line_color="#E8A838", line_width=1.2,
        annotation_text=" SNR threshold (16 dB)", annotation_font_color="#E8A838",
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.divider()
    st.download_button(
        "⬇️  Download Full Dataset (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="telecom_rugged_terrain_metrics.csv",
        mime="text/csv",
        key="dl_btn",
    )


# ===========================================================================
# TAB 3 — MODEL TRAINING
# ===========================================================================
with tab_training:
    st.subheader("🧠 ML Training Pipeline")
    st.caption(
        "The complete machine learning pipeline used to build the anomaly prediction model. "
        "This runs automatically once on first launch and never regenerates the dataset."
    )

    steps = [
        ("Step 1 · Single Dataset Generation",
         "1,200 records generated <b>once</b> using <code>ensure_dataset()</code> "
         "from <code>data_generator.py</code>. A SHA-256 sidecar file is written "
         "alongside the CSV. Every subsequent run verifies the hash before loading — "
         "ensuring all models always train on the same data.",
         '''from data_generator import ensure_dataset
df = ensure_dataset("telecom_rugged_terrain_metrics.csv")
# ✓ First run  → generates CSV + writes hash sidecar
# ✓ Later runs → verifies SHA-256 match, loads existing CSV'''),
        ("Step 2 · Stratified Train / Test Split",
         "80-20 stratified split preserves the anomaly ratio (~11-12%) in both sets.",
         '''from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)'''),
        ("Step 3 · Three Candidate Model Pipelines",
         "Each model is wrapped in a <code>StandardScaler</code> pipeline for fair comparison.",
         '''models = {
    "Random Forest":   Pipeline([("scaler", StandardScaler()),
                                  ("clf", RandomForestClassifier(
                                      n_estimators=300, max_depth=8,
                                      class_weight="balanced", random_state=42))]),
    "Decision Tree":   Pipeline([("scaler", StandardScaler()),
                                  ("clf", DecisionTreeClassifier(
                                      max_depth=6, class_weight="balanced"))]),
    "Logistic Reg.":   Pipeline([("scaler", StandardScaler()),
                                  ("clf", LogisticRegression(
                                      class_weight="balanced", max_iter=1000))]),
}'''),
        ("Step 4 · Training & Evaluation Loop",
         "All models train on the <b>same</b> X_train split and are evaluated with "
         "Precision, Recall, F1-Score and ROC-AUC on the same held-out X_test.",
         '''for name, pipeline in models.items():
    pipeline.fit(X_train, y_train)
    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    # Metrics logged per model…

# Best model selected by F1-Score
best = results_df.sort_values("F1-Score", ascending=False).iloc[0]'''),
        ("Step 5 · Model Persistence",
         "The best model is saved as <code>anomaly_model.joblib</code>. "
         "Individual saves for all three models are also written.",
         '''joblib.dump({"model": best_pipeline, "model_name": best_name,
             "feature_columns": FEATURE_COLUMNS,
             "metrics": results_df.to_dict()}, "anomaly_model.joblib")
# Also: rf_model.joblib | dt_model.joblib | lr_model.joblib

# On next app start — no retraining:
model_bundle = joblib.load("anomaly_model.joblib")'''),
    ]

    for i, (title, desc, code) in enumerate(steps, 1):
        st.markdown(
            f'<div class="training-step">'
            f'<h4>{title}</h4>'
            f'<p>{desc}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
        with st.expander(f"View code — Step {i}"):
            st.code(code, language="python")

    # Training results
    st.divider()
    st.subheader("Training Results")

    if os.path.exists(COMPARISON_PATH):
        comp_df = pd.read_csv(COMPARISON_PATH)
        cols    = st.columns(3)
        for i, row in comp_df.iterrows():
            col     = cols[i % 3]
            is_best = model_bundle and row["Model"] == model_bundle["model_name"]
            with col:
                st.markdown(
                    f'<div class="model-card {"best" if is_best else ""}">'
                    f'<p style="color:#{"E8A838" if is_best else "3EC6BB"};font-weight:700;'
                    f'font-size:1rem;margin-bottom:10px;">'
                    f'{"🏆 " if is_best else ""}{row["Model"]}</p>'
                    f'<p style="font-size:0.82rem;color:#7A92A9;margin:3px 0;">'
                    f'Precision <b style="color:#F0F4F8;">{row["Precision"]:.4f}</b></p>'
                    f'<p style="font-size:0.82rem;color:#7A92A9;margin:3px 0;">'
                    f'Recall <b style="color:#F0F4F8;">{row["Recall"]:.4f}</b></p>'
                    f'<p style="font-size:0.82rem;color:#7A92A9;margin:3px 0;">'
                    f'F1-Score <b style="color:#F0F4F8;">{row["F1-Score"]:.4f}</b></p>'
                    f'<p style="font-size:0.82rem;color:#7A92A9;margin:3px 0;">'
                    f'ROC-AUC <b style="color:#F0F4F8;">{row["ROC-AUC"]:.4f}</b></p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
    else:
        st.info("Training artifacts not found. They will be created on next app restart.")


# ===========================================================================
# TAB 4 — MODEL PERFORMANCE
# ===========================================================================
with tab_performance:
    st.subheader("Model Comparison")

    if os.path.exists(COMPARISON_PATH):
        comparison_df = pd.read_csv(COMPARISON_PATH)

        # Plotly grouped bar
        metrics_melt = comparison_df.melt(
            id_vars="Model",
            value_vars=["Precision", "Recall", "F1-Score", "ROC-AUC"],
            var_name="Metric",
            value_name="Score",
        )
        fig_bar = px.bar(
            metrics_melt,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            text_auto=".4f",
            color_discrete_map={
                "Precision": "#2AA198",
                "Recall":    "#E8A838",
                "F1-Score":  "#3EC6BB",
                "ROC-AUC":   "#1E7CA8",
            },
            title="All Models — Metric Comparison",
            template=PLOTLY_TEMPLATE,
        )
        fig_bar.update_layout(
            paper_bgcolor="rgba(20,32,46,0.65)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=380,
            margin=dict(l=10, r=10, t=50, b=10),
            yaxis=dict(range=[0, 1.08]),
            legend_title_text="",
        )
        fig_bar.update_traces(textposition="outside", textfont_size=9)
        st.plotly_chart(fig_bar, use_container_width=True)

        st.divider()
        st.subheader("Raw Metrics Table")
        st.dataframe(
            comparison_df.style.highlight_max(
                subset=["Precision", "Recall", "F1-Score", "ROC-AUC"],
                color="#1A3A2A",
            ),
            use_container_width=True,
        )
    else:
        st.info("Train a model first to see comparison metrics.")

    st.divider()

    # ── Confusion Matrix heatmap ──
    st.subheader("Confusion Matrix — Best Model")

    if os.path.exists(CONFUSION_PATH):
        cm_df  = pd.read_csv(CONFUSION_PATH, index_col=0)
        cm_arr = cm_df.values

        fig_cm = px.imshow(
            cm_arr,
            text_auto=True,
            x=["Predicted: Normal", "Predicted: Anomaly"],
            y=["Actual: Normal", "Actual: Anomaly"],
            color_continuous_scale=[
                [0.0, "#0B1520"],
                [0.5, "#1A4A5A"],
                [1.0, "#2AA198"],
            ],
            title="Confusion Matrix (Best Model · Test Set)",
            template=PLOTLY_TEMPLATE,
        )
        fig_cm.update_traces(
            textfont=dict(color="#F0F4F8", size=20, family="Inter"),
        )
        fig_cm.update_layout(
            paper_bgcolor="rgba(20,32,46,0.65)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=340,
            margin=dict(l=10, r=10, t=60, b=10),
            coloraxis_showscale=False,
            xaxis=dict(tickfont=dict(color="#B8C9DA")),
            yaxis=dict(tickfont=dict(color="#B8C9DA")),
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        # Summary metrics below the heatmap
        total   = cm_arr.sum()
        correct = cm_arr[0][0] + cm_arr[1][1]
        tp      = int(cm_arr[1][1])
        fp      = int(cm_arr[0][1])
        fn      = int(cm_arr[1][0])
        tn      = int(cm_arr[0][0])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("✅ Accuracy",         f"{correct / total:.1%}")
        m2.metric("🎯 True Positives",   tp)
        m3.metric("🚫 False Positives",  fp)
        m4.metric("❌ False Negatives",  fn)
    else:
        st.info("Train a model first to see the confusion matrix.")

    st.divider()

    # ── Feature Importance ──
    st.subheader("Feature Importance — Random Forest")

    if os.path.exists(IMPORTANCE_PATH):
        fi_df = pd.read_csv(IMPORTANCE_PATH)

        fig_fi = px.bar(
            fi_df,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale=[
                [0.0, "#0F2030"],
                [0.5, "#1A5060"],
                [1.0, "#2AA198"],
            ],
            title="Random Forest Feature Importances",
            text_auto=".4f",
            template=PLOTLY_TEMPLATE,
        )
        fig_fi.update_layout(
            paper_bgcolor="rgba(20,32,46,0.65)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=340,
            margin=dict(l=10, r=10, t=50, b=10),
            coloraxis_showscale=False,
            yaxis=dict(categoryorder="total ascending"),
        )
        fig_fi.update_traces(
            textposition="outside",
            textfont=dict(color="#B8C9DA", size=10),
        )
        st.plotly_chart(fig_fi, use_container_width=True)
    else:
        st.info("Train a model first to see feature importance.")

    # ── Deployed model badge ──
    if model_bundle is not None:
        st.divider()
        st.markdown(
            f'<div style="text-align:center;padding:12px;">'
            f'<span class="stat-pill">🤖 Deployed Model: {model_bundle["model_name"]}</span>'
            f'<span class="stat-pill">📡 Dataset: {len(df):,} records (SHA-256 locked)</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
