import json
from pathlib import Path
import nltk
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.cluster import KMeans
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
import tensorflow as tf

st.set_page_config(
    page_title="AgriSense Studio | School Garden AI",
    page_icon="🌱",
    layout="wide"
)

if "entered_garden" not in st.session_state:
    st.session_state.entered_garden = False

if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "light"

def toggle_theme():
    st.session_state.theme_mode = "dark" if st.session_state.theme_mode == "light" else "light"

def enter_studio():
    st.session_state.entered_garden = True

# ==============================================================================
# 1. ANIMATED BOTANICAL WELCOME GATE (LANDING PAGE)
# ==============================================================================
if not st.session_state.entered_garden:
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');

        @keyframes swayTree {
            0%, 100% { transform: rotate(-2deg) scale(1); }
            50% { transform: rotate(2.5deg) scale(1.03); }
        }
        @keyframes driftLeaf {
            0% { transform: translateY(-10vh) translateX(0px) rotate(0deg); opacity: 0; }
            20% { opacity: 0.85; }
            80% { opacity: 0.85; }
            100% { transform: translateY(105vh) translateX(60px) rotate(360deg); opacity: 0; }
        }
        @keyframes glowPulse {
            0%, 100% { box-shadow: 0 0 25px rgba(16, 185, 129, 0.35); }
            50% { box-shadow: 0 0 45px rgba(52, 211, 153, 0.65); }
        }
        @keyframes fadeScaleIn {
            from { opacity: 0; transform: scale(0.95) translateY(16px); }
            to { opacity: 1; transform: scale(1) translateY(0); }
        }

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
        }

        #MainMenu, header, footer, [data-testid="stToolbar"], [data-testid="stHeader"] {
            display: none !important;
            visibility: hidden !important;
        }

        .stApp, [data-testid="stAppViewContainer"] {
            background: radial-gradient(circle at 50% 25%, #065f46 0%, #064e3b 45%, #022c22 100%) !important;
            overflow-x: hidden;
        }

        /* Center Card on the Page with Top Spacing */
        [data-testid="stMainBlockContainer"],
        .block-container {
            min-height: 100vh !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: center !important;
            align-items: center !important;
            padding: 3.5rem 1rem 3rem 1rem !important;
        }

        .gate-leaves {
            position: fixed;
            top: 0; left: 0; width: 100vw; height: 100vh;
            pointer-events: none;
            z-index: 0;
            overflow: hidden;
        }
        .g-leaf {
            position: absolute;
            top: -10%;
            animation: driftLeaf linear infinite;
            user-select: none;
        }
        .gl-1 { left: 7%;  animation-duration: 11s; animation-delay: 0s; font-size: 1.6rem; }
        .gl-2 { left: 20%; animation-duration: 14s; animation-delay: 2s; font-size: 1.9rem; }
        .gl-3 { left: 36%; animation-duration: 12s; animation-delay: 4s; font-size: 1.4rem; }
        .gl-4 { left: 54%; animation-duration: 15s; animation-delay: 1s; font-size: 1.8rem; }
        .gl-5 { left: 72%; animation-duration: 13s; animation-delay: 3s; font-size: 1.5rem; }
        .gl-6 { left: 88%; animation-duration: 16s; animation-delay: 5s; font-size: 1.85rem; }

        .gate-card {
            position: relative;
            z-index: 2;
            max-width: 780px;
            margin: 1.5rem auto 0 auto;
            background: rgba(6, 78, 59, 0.55);
            backdrop-filter: blur(14px);
            border: 2px solid rgba(52, 211, 153, 0.45);
            border-radius: 28px;
            padding: 3rem 2.5rem 6.5rem 2.5rem;
            text-align: center;
            animation: fadeScaleIn 0.8s ease-out, glowPulse 5s infinite ease-in-out;
        }
        .garden-arch {
            font-size: 3.6rem;
            letter-spacing: 10px;
            margin-bottom: 0.6rem;
            display: inline-block;
            animation: swayTree 4s ease-in-out infinite;
        }
        .gate-pill {
            display: inline-block;
            background: rgba(16, 185, 129, 0.25);
            border: 1px solid #34d399;
            color: #a7f3d0 !important;
            padding: 6px 16px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 1px;
            text-transform: uppercase;
            margin-bottom: 1rem;
        }
        .gate-title {
            color: #ffffff !important;
            font-size: 2.6rem;
            font-weight: 800;
            line-height: 1.2;
            margin: 0.3rem 0 0.8rem 0;
        }
        .gate-desc {
            color: #d1fae5 !important;
            font-size: 1.08rem;
            line-height: 1.65;
            max-width: 610px;
            margin: 0 auto 1.6rem auto;
        }
        .gate-features {
            display: flex;
            justify-content: center;
            gap: 14px;
            flex-wrap: wrap;
            margin-bottom: 0.5rem;
        }
        .gf-tag {
            background: rgba(255, 255, 255, 0.12);
            color: #ecfdf5 !important;
            padding: 7px 14px;
            border-radius: 12px;
            font-size: 0.88rem;
            font-weight: 600;
        }

        /* Center Enter Button Inside Card */
        div[data-testid="stElementContainer"]:has(div[data-testid="stButton"]),
        div.element-container:has(div.stButton) {
            width: 100% !important;
            display: flex !important;
            justify-content: center !important;
            position: relative !important;
            z-index: 3 !important;
            margin-top: -5.4rem !important;
        }
        div[data-testid="stButton"],
        div.stButton {
            width: auto !important;
            display: flex !important;
            justify-content: center !important;
            margin: 0 auto !important;
        }
        div[data-testid="stButton"] > button {
            background: linear-gradient(135deg, #10b981 0%, #34d399 100%) !important;
            color: #022c22 !important;
            border: none !important;
            border-radius: 16px !important;
            padding: 0.95rem 2.6rem !important;
            font-size: 1.15rem !important;
            font-weight: 800 !important;
            box-shadow: 0 10px 28px rgba(16, 185, 129, 0.45) !important;
            transition: transform 0.25s ease, box-shadow 0.25s ease !important;
        }
        div[data-testid="stButton"] > button:hover {
            transform: translateY(-4px) scale(1.03) !important;
            box-shadow: 0 16px 36px rgba(52, 211, 153, 0.65) !important;
        }
        div[data-testid="stButton"] > button p {
            color: #022c22 !important;
            font-size: 1.15rem !important;
            font-weight: 800 !important;
        }
    </style>

    <div class="gate-leaves">
        <div class="g-leaf gl-1">🍃</div>
        <div class="g-leaf gl-2">🌿</div>
        <div class="g-leaf gl-3">🌱</div>
        <div class="g-leaf gl-4">🍃</div>
        <div class="g-leaf gl-5">🌿</div>
        <div class="g-leaf gl-6">🍀</div>
    </div>

    <div class="gate-card">
        <div class="garden-arch">🌳🌿🏡🌿🌲</div><br>
        <div class="gate-pill">✨ Smart Botanical & Eco-Irrigation Gate</div>
        <h1 class="gate-title">Welcome to AgriSense<br>School Garden Studio</h1>
        <p class="gate-desc">
            Step inside our AI-powered school garden assistant. Monitor soil moisture, explore micro-climate clusters, scan plant leaves for health, and review volunteer insights.
        </p>
        <div class="gate-features">
            <span class="gf-tag">💧 Smart Watering AI</span>
            <span class="gf-tag">🌡️ Micro-Climates</span>
            <span class="gf-tag">🍃 Universal Leaf Scanner</span>
            <span class="gf-tag">💬 Volunteer NLP</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.button("🚪 Open Garden Gate & Enter Studio →", on_click=enter_studio)
    st.stop()



# ==============================================================================
# 2. MAIN STUDIO DASHBOARD (UNCHANGED 5-TAB APP + CONTINUOUS MARQUEE + THEME)
# ==============================================================================
is_dark = st.session_state.theme_mode == "dark"

if is_dark:
    theme_vars = """
        --app-bg: #07140e;
        --card-bg: #0f241b;
        --card-border: #1e4233;
        --text-main: #ecfdf5;
        --text-muted: #a7f3d0;
        --accent-green: #10b981;
        --accent-soft: #064e3b;
        --table-head-bg: #064e3b;
        --table-head-text: #6ee7b7;
        --table-row-hover: #143024;
        --input-bg: #0c1d16;
        --input-border: #265441;
        --warn-bg: #291d0a;
        --warn-text: #fbbf24;
        --info-bg: #0d2137;
        --info-text: #60a5fa;
    """
else:
    theme_vars = """
        --app-bg: #f4f7f5;
        --card-bg: #ffffff;
        --card-border: #e2e8f0;
        --text-main: #0f172a;
        --text-muted: #475569;
        --accent-green: #059669;
        --accent-soft: #ecfdf5;
        --table-head-bg: #ecfdf5;
        --table-head-text: #065f46;
        --table-row-hover: #f8fafc;
        --input-bg: #ffffff;
        --input-border: #cbd5e1;
        --warn-bg: #fffbeb;
        --warn-text: #b45309;
        --info-bg: #eff6ff;
        --info-text: #1d4ed8;
    """

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {{
        {theme_vars}
    }}

    @keyframes pulseGlow {{
        0%, 100% {{ box-shadow: 0 12px 32px rgba(6, 95, 70, 0.16); }}
        50% {{ box-shadow: 0 16px 40px rgba(16, 185, 129, 0.28); }}
    }}
    @keyframes floatLeaf {{
        0%, 100% {{ transform: translateY(0px) rotate(0deg); }}
        50% {{ transform: translateY(-5px) rotate(6deg); }}
    }}
    @keyframes fadeSlide {{
        from {{ opacity: 0; transform: translateY(10px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes leafFall {{
        0% {{ transform: translateY(-10vh) translateX(0px) rotate(0deg); opacity: 0; }}
        15% {{ opacity: 0.35; }}
        85% {{ opacity: 0.35; }}
        100% {{ transform: translateY(105vh) translateX(45px) rotate(360deg); opacity: 0; }}
    }}
    @keyframes seamlessMarquee {{
        0% {{ transform: translateX(0%); }}
        100% {{ transform: translateX(-50%); }}
    }}

    html, body, [class*="css"] {{
        font-family: 'Plus Jakarta Sans', sans-serif !important;
    }}

    /* Hide Default Streamlit Toolbar, 3-Dots, Star, GitHub & Share Icons */
    #MainMenu, header, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"], [data-testid="stHeader"] {{
        display: none !important;
        visibility: hidden !important;
    }}

    .block-container {{
        padding-top: 1.2rem !important;
    }}

    /* Align Top Marquee & Theme Button Row */
    [data-testid="stHorizontalBlock"]:first-of-type {{
        align-items: center !important;
    }}

    /* Seamless Continuous Eco Marquee Navbar */
    .eco-marquee-bar {{
        background: linear-gradient(90deg, #064e3b, #047857, #065f46);
        color: #ecfdf5;
        height: 44px;
        border-radius: 12px;
        overflow: hidden;
        white-space: nowrap;
        box-shadow: 0 4px 12px rgba(6, 78, 59, 0.18);
        border: 1px solid rgba(16, 185, 129, 0.35);
        display: flex;
        align-items: center;
        width: 100%;
        position: relative;
        z-index: 2;
    }}
    .eco-marquee-track {{
        display: flex;
        align-items: center;
        width: max-content;
        animation: seamlessMarquee 28s linear infinite;
        will-change: transform;
    }}
    .eco-marquee-track span {{
        color: #ecfdf5 !important;
        font-weight: 700;
        font-size: 0.88rem;
        letter-spacing: 0.3px;
        padding-right: 45px;
        display: inline-block;
    }}

    /* Background Falling Leaves Layer (Behind All Cards & Content) */
    .falling-leaves-bg {{
        position: fixed;
        top: 0;
        left: 0;
        width: 100vw;
        height: 100vh;
        pointer-events: none;
        z-index: 0;
        overflow: hidden;
    }}
    .falling-leaf {{
        position: absolute;
        top: -10%;
        animation: leafFall linear infinite;
        user-select: none;
    }}
    .leaf-1 {{ left: 8%;  animation-duration: 13s; animation-delay: 0s; font-size: 1.3rem; }}
    .leaf-2 {{ left: 22%; animation-duration: 16s; animation-delay: 3s; font-size: 1.6rem; }}
    .leaf-3 {{ left: 39%; animation-duration: 14s; animation-delay: 6s; font-size: 1.2rem; }}
    .leaf-4 {{ left: 56%; animation-duration: 17s; animation-delay: 1s; font-size: 1.5rem; }}
    .leaf-5 {{ left: 74%; animation-duration: 15s; animation-delay: 4s; font-size: 1.35rem; }}
    .leaf-6 {{ left: 89%; animation-duration: 18s; animation-delay: 7s; font-size: 1.55rem; }}

    /* Keep Main Content Layer Above Background Leaves */
    [data-testid="stAppViewContainer"] > section > div {{
        position: relative;
        z-index: 2;
    }}

    /* Dynamic Theme Background & Text */
    .stApp, [data-testid="stAppViewContainer"] {{
        background-color: var(--app-bg) !important;
        color: var(--text-main) !important;
        transition: background-color 0.35s ease, color 0.35s ease;
    }}

    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label, .stApp span, .stApp small {{
        color: var(--text-main) !important;
    }}

    /* File Uploader Adaptive Styling */
    [data-testid="stFileUploader"] {{
        background-color: var(--card-bg) !important;
        border: 2px dashed var(--accent-green) !important;
        border-radius: 16px !important;
        padding: 1rem !important;
    }}
    [data-testid="stFileUploader"] section {{
        background-color: var(--accent-soft) !important;
        border-radius: 12px !important;
    }}
    [data-testid="stFileUploader"] section * {{
        color: var(--text-main) !important;
    }}
    [data-testid="stFileUploader"] button {{
        background-color: var(--accent-green) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
    }}
    [data-testid="stFileUploader"] button * {{
        color: #ffffff !important;
    }}

    /* Inputs & Text Areas Adaptive Styling */
    [data-testid="stTextArea"] textarea,
    [data-testid="stTextInput"] input,
    div[data-baseweb="textarea"],
    div[data-baseweb="input"],
    div[data-baseweb="base-input"],
    div[data-baseweb="select"] > div {{
        background-color: var(--input-bg) !important;
        color: var(--text-main) !important;
        border: 1.5px solid var(--input-border) !important;
        border-radius: 12px !important;
        -webkit-text-fill-color: var(--text-main) !important;
    }}

    /* Hero Banner */
    .agritech-hero {{
        background: linear-gradient(125deg, #064e3b 0%, #047857 55%, #10b981 100%);
        padding: 1.9rem 2.3rem;
        border-radius: 20px;
        margin-top: 0.6rem;
        margin-bottom: 1.4rem;
        animation: pulseGlow 6s infinite ease-in-out;
        position: relative;
        z-index: 2;
    }}
    .agritech-badge {{
        display: inline-block;
        background: rgba(255, 255, 255, 0.18);
        color: #ecfdf5 !important;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        margin-bottom: 0.6rem;
    }}
    .agritech-hero h1 {{
        color: #ffffff !important;
        font-size: 2.05rem;
        font-weight: 800;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 12px;
    }}
    .agritech-hero p {{
        color: #d1fae5 !important;
        font-size: 0.98rem;
        margin: 0.45rem 0 0 0;
    }}
    .leaf-anim {{
        display: inline-block;
        animation: floatLeaf 3s ease-in-out infinite;
    }}

    /* Segmented Pill Navigation Tabs */
    .stTabs [data-baseweb="tab-list"] {{
        background: var(--card-bg) !important;
        padding: 8px;
        border-radius: 16px;
        border: 1px solid var(--card-border);
        gap: 8px;
        margin-bottom: 1rem;
        position: relative;
        z-index: 2;
    }}
    .stTabs [data-baseweb="tab"] {{
        background: transparent !important;
        border-radius: 12px !important;
        padding: 10px 18px !important;
        font-weight: 700 !important;
    }}
    .stTabs [data-baseweb="tab"] p {{
        color: var(--text-muted) !important;
        font-size: 0.94rem !important;
    }}
    .stTabs [aria-selected="true"] {{
        background: linear-gradient(135deg, #059669, #10b981) !important;
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.3);
    }}
    .stTabs [aria-selected="true"] p {{
        color: #ffffff !important;
    }}

    /* Executive KPI Cards */
    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 16px;
        margin-bottom: 1.4rem;
        position: relative;
        z-index: 2;
    }}
    .kpi-card {{
        background: var(--card-bg);
        border: 1px solid var(--card-border);
        border-radius: 16px;
        padding: 1.2rem 1.4rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.05);
        transition: transform 0.25s ease, box-shadow 0.25s ease;
        animation: fadeSlide 0.5s ease-out;
    }}
    .kpi-card:hover {{
        transform: translateY(-4px);
        box-shadow: 0 12px 24px rgba(16, 185, 129, 0.16);
    }}
    .kpi-top {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.85rem;
        font-weight: 700;
        color: var(--text-muted);
        margin-bottom: 0.4rem;
    }}
    .kpi-val {{
        font-size: 1.85rem;
        font-weight: 800;
        color: var(--text-main);
    }}
    .kpi-sub {{
        font-size: 0.8rem;
        font-weight: 600;
        color: var(--accent-green);
        margin-top: 0.25rem;
    }}

    /* Elevated Studio Cards */
    .studio-card {{
        background: var(--card-bg);
        border: 1px solid var(--card-border);
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.05);
        animation: fadeSlide 0.45s ease-out;
        transition: transform 0.25s ease;
        position: relative;
        z-index: 2;
    }}
    .studio-card:hover {{
        transform: translateY(-2px);
    }}
    .studio-card h4 {{
        color: var(--accent-green) !important;
        margin: 0 0 0.5rem 0;
        font-size: 1.1rem;
        font-weight: 800;
    }}
    .studio-card p, .studio-card li {{
        color: var(--text-main) !important;
        font-size: 0.95rem;
        line-height: 1.6;
    }}

    .warn-card {{
        background: var(--warn-bg) !important;
        border-left: 6px solid #f59e0b !important;
    }}
    .warn-card h4 {{ color: var(--warn-text) !important; }}

    .ok-card {{
        background: var(--accent-soft) !important;
        border-left: 6px solid #10b981 !important;
    }}

    .info-card {{
        background: var(--info-bg) !important;
        border-left: 6px solid #3b82f6 !important;
    }}
    .info-card h4 {{ color: var(--info-text) !important; }}

    /* Adaptive HTML Tables */
    .clean-table {{
        width: 100%;
        border-collapse: collapse;
        background: var(--card-bg);
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.06);
        margin-top: 0.6rem;
        margin-bottom: 1rem;
        position: relative;
        z-index: 2;
    }}
    .clean-table th {{
        background: var(--table-head-bg);
        color: var(--table-head-text);
        font-weight: 800;
        text-align: left;
        padding: 12px 16px;
        font-size: 0.88rem;
        border-bottom: 2px solid var(--accent-green);
    }}
    .clean-table td {{
        padding: 11px 16px;
        color: var(--text-main);
        font-size: 0.9rem;
        border-bottom: 1px solid var(--card-border);
    }}
    .clean-table tr:hover td {{
        background-color: var(--table-row-hover);
    }}

    /* Primary Button */
    .stButton > button {{
        background: linear-gradient(135deg, #059669, #10b981) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 12px !important;
        height: 44px !important;
        padding: 0 1.1rem !important;
        font-weight: 700 !important;
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.25) !important;
        width: 100%;
    }}
    .stButton > button p {{
        color: #ffffff !important;
    }}
</style>

<div class="falling-leaves-bg">
    <div class="falling-leaf leaf-1">🍃</div>
    <div class="falling-leaf leaf-2">🌿</div>
    <div class="falling-leaf leaf-3">🌱</div>
    <div class="falling-leaf leaf-4">🍃</div>
    <div class="falling-leaf leaf-5">🌿</div>
    <div class="falling-leaf leaf-6">🍂</div>
</div>
""", unsafe_allow_html=True)

# Top Seamless Eco Marquee + Theme Toggle
nav_col1, nav_col2 = st.columns([6.7, 1.3])
with nav_col1:
    marquee_msg = "🌍 Save Water, Nurture Nature — Every Drop Counts in Our School Garden! &nbsp;•&nbsp; 🌱 Healthy Plants, Greener Tomorrow — Smart AI Care for Sustainable Gardening &nbsp;•&nbsp; 🍃 Protect Our Planet: Monitor Soil Moisture & Keep Leaves Thriving! &nbsp;•&nbsp;"
    st.markdown(f"""
    <div class="eco-marquee-bar">
        <div class="eco-marquee-track">
            <span>{marquee_msg}</span>
            <span>{marquee_msg}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

with nav_col2:
    btn_label = "☀️ Light Mode" if is_dark else "🌙 Dark Mode"
    st.button(btn_label, on_click=toggle_theme)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
NLTK_DIR = BASE_DIR / "nltk_data"

def load_vader_offline():
    sia = SentimentIntensityAnalyzer.__new__(SentimentIntensityAnalyzer)
    lex_files = list(NLTK_DIR.rglob("vader_lexicon.txt"))
    if lex_files:
        raw_text = lex_files[0].read_text(encoding="utf-8")
        sia.lexicon = {}
        for line in raw_text.splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                sia.lexicon[parts[0]] = float(parts[1])
        sia.constants = nltk.sentiment.vader.VaderConstants()
        return sia
    try:
        nltk.download("vader_lexicon", download_dir="/tmp/nltk_data", quiet=True)
        nltk.data.path.insert(0, "/tmp/nltk_data")
        return SentimentIntensityAnalyzer()
    except Exception:
        sia.lexicon = {"good": 1.9, "great": 3.1, "healthy": 2.0, "dry": -1.5, "leak": -2.0, "bad": -2.5}
        sia.constants = nltk.sentiment.vader.VaderConstants()
        return sia

@st.cache_resource
def load_assets():
    meta = json.loads((DATA_DIR / "meta.json").read_text(encoding="utf-8"))
    main_df = pd.read_csv(DATA_DIR / "main.csv")
    feedback_df = pd.read_csv(DATA_DIR / "feedback.csv")
    topics = json.loads((DATA_DIR / "topic_keywords.json").read_text(encoding="utf-8"))

    train_df = main_df[main_df["split"] == "train"]
    features = meta["numeric_features"] + meta["categorical_features"]
    target = meta["target"]

    encode = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), meta["categorical_features"]),
        remainder="passthrough"
    )
    sup_model = make_pipeline(encode, DecisionTreeClassifier(max_depth=4, random_state=42))
    sup_model.fit(train_df[features], train_df[target])

    clu_model = make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=42))
    clu_model.fit(train_df[meta["cluster_features"]])

    cnn_model = tf.keras.models.load_model(MODELS_DIR / "images.keras")
    sia = load_vader_offline()
    return meta, main_df, feedback_df, topics, sup_model, clu_model, cnn_model, sia

meta, main_df, feedback_df, topic_keywords, supervised_model, cluster_model, cnn_model, analyser = load_assets()

def render_clean_table(df):
    html = '<table class="clean-table"><thead><tr>'
    for col in df.columns:
        html += f"<th>{col}</th>"
    html += "</tr></thead><tbody>"
    for _, row in df.iterrows():
        html += "<tr>"
        for val in row:
            html += f"<td>{val}</td>"
        html += "</tr>"
    html += "</tbody></table>"
    st.markdown(html, unsafe_allow_html=True)

def analyze_general_leaf_health(pil_img):
    arr = np.array(pil_img.resize((128, 128)), dtype="float32") / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    healthy_green = np.mean((g > r * 1.08) & (g > b * 1.08) & (g > 0.22))
    yellow_stress = np.mean((r > 0.45) & (g > 0.40) & (b < 0.35) & (np.abs(r - g) < 0.18))
    brown_spot = np.mean((r > 0.28) & (r > g * 1.15) & (g > b * 1.10) & (r < 0.75))

    total_leaf_pixels = max(healthy_green + yellow_stress + brown_spot, 1e-5)
    green_ratio = float(healthy_green / total_leaf_pixels)
    stress_ratio = float((yellow_stress + brown_spot) / total_leaf_pixels)

    if green_ratio >= 0.72:
        status = "Healthy Vibrant Foliage"
        advice = "Strong chlorophyll green tones detected. Maintain your current watering and sunlight routine."
    elif yellow_stress > brown_spot:
        status = "Yellowing / Chlorosis Signs Detected"
        advice = "Yellowish stress tones noticed. Inspect soil drainage, watering balance, and nitrogen nutrients."
    else:
        status = "Brown Spots / Blight Signs Detected"
        advice = "Brownish lesions detected. Check leaf undersides for pests or fungi and trim damaged leaves."
    return status, green_ratio, stress_ratio, advice

# Hero Header
st.markdown("""
<div class="agritech-hero">
    <div class="agritech-badge">✨ Intelligent Botanical & Irrigation Platform</div>
    <h1><span class="leaf-anim">🌱</span> AgriSense School Garden Studio</h1>
    <p>Precision Soil Watering Intelligence • Micro-Climate Profiling • Universal Leaf Diagnostics • Volunteer Insights</p>
</div>
""", unsafe_allow_html=True)

# Executive KPI Cards
st.markdown(f"""
<div class="kpi-grid">
    <div class="kpi-card">
        <div class="kpi-top"><span>SENSOR DATASET</span><span>📊</span></div>
        <div class="kpi-val">{len(main_df):,}</div>
        <div class="kpi-sub">Validated Garden Readings</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-top"><span>IRRIGATION MODEL</span><span>💧</span></div>
        <div class="kpi-val">90.7%</div>
        <div class="kpi-sub">+30.0% Over Baseline</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-top"><span>LEAF DIAGNOSTICS</span><span>🍃</span></div>
        <div class="kpi-val">Dual AI</div>
        <div class="kpi-sub">CNN + Visual Health Scan</div>
    </div>
    <div class="kpi-card">
        <div class="kpi-top"><span>NLP SENTIMENT</span><span>💬</span></div>
        <div class="kpi-val">96.7%</div>
        <div class="kpi-sub">{len(feedback_df)} Volunteer Logs Analyzed</div>
    </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💧 Watering Predictor",
    "🌡️ Micro-Climate Clusters",
    "🍃 Universal Leaf Scanner",
    "💬 Volunteer Feedback",
    "📋 Daily Action Brief"
])

# --- TAB 1 ---
with tab1:
    st.markdown('<div class="studio-card"><h4>🎛️ Interactive Soil & Weather Simulator</h4><p>Adjust live plot parameters below to evaluate whether the garden bed requires a watering review.</p></div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        moisture = st.slider("Soil Moisture (%)", 0, 100, 35)
        temp = st.slider("Ambient Temperature (°C)", 5, 45, 28)
        days = st.slider("Days Since Last Watered", 0, 14, 3)
    with col2:
        humidity = st.slider("Air Humidity (%)", 10, 100, 60)
        light = st.selectbox("Sunlight Exposure", ["full_sun", "partial_shade", "shade"])

    input_df = pd.DataFrame([{
        "moisture_pct": moisture,
        "temp_c": temp,
        "days_since_water": days,
        "humidity_pct": humidity,
        "light": light
    }])
    pred = int(supervised_model.predict(input_df)[0])
    prob = float(supervised_model.predict_proba(input_df)[0][pred])

    st.progress(prob, text=f"Decision Tree Prediction Confidence: {prob:.1%}")
    if pred == 1:
        st.markdown(f"""
        <div class="studio-card warn-card">
            <h4>🚩 Watering Review Recommended (Flag = 1)</h4>
            <p>Current soil and temperature readings suggest this bed needs irrigation review (<b>{prob:.1%}</b> confidence). Please verify topsoil physically before watering.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="studio-card ok-card">
            <h4>✅ Soil Moisture Optimal (Flag = 0)</h4>
            <p>No immediate watering required (<b>{prob:.1%}</b> confidence). Maintain regular observation.</p>
        </div>
        """, unsafe_allow_html=True)

# --- TAB 2 ---
with tab2:
    st.markdown('<div class="studio-card"><h4>🌡️ Garden Micro-Climate Profiles (K-Means Clustering)</h4><p>Unsupervised grouping of garden beds into three distinct environmental regimes.</p></div>', unsafe_allow_html=True)
    cluster_desc_path = REPORTS_DIR / "cluster_descriptions.json"
    if cluster_desc_path.exists():
        cluster_avgs = pd.read_json(cluster_desc_path, orient="index").round(2).reset_index()
        cluster_avgs.rename(columns={"index": "Cluster ID"}, inplace=True)
        render_clean_table(cluster_avgs)

    sample_df = pd.DataFrame([{
        "moisture_pct": moisture,
        "temp_c": temp,
        "days_since_water": days,
        "humidity_pct": humidity
    }])
    assigned_cluster = int(cluster_model.predict(sample_df)[0])
    st.markdown(f"""
    <div class="studio-card" style="border-left: 6px solid #059669;">
        <h4>📍 Live Plot Assignment: Cluster {assigned_cluster}</h4>
        <p>Based on your active Tab 1 sensor sliders, this garden bed maps directly to environmental profile <b>Cluster {assigned_cluster}</b>.</p>
    </div>
    """, unsafe_allow_html=True)

# --- TAB 3 ---
with tab3:
    st.markdown('<div class="studio-card"><h4>🍃 Universal Plant & Leaf Health Scanner</h4><p>Upload <b>any plant or leaf image</b> (bean leaf, rose, tomato, indoor plant, or garden foliage) for dual Visual Chlorophyll + Deep Learning CNN screening.</p></div>', unsafe_allow_html=True)

    uploaded_img = st.file_uploader("Upload Leaf or Plant Photo (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])
    if uploaded_img is not None:
        img = Image.open(uploaded_img).convert("RGB")
        col_img, col_res = st.columns([1, 1.4])

        with col_img:
            st.image(img, caption="Uploaded Botanical Sample", use_container_width=True)

        with col_res:
            status, green_ratio, stress_ratio, advice = analyze_general_leaf_health(img)
            st.markdown(f"""
            <div class="studio-card" style="border-left: 6px solid #10b981;">
                <h4>🌱 Visual Foliage Health: {status}</h4>
                <p>{advice}</p>
                <p><b>Healthy Green Ratio:</b> {green_ratio:.1%} &nbsp;|&nbsp; <b>Yellow / Brown Stress Ratio:</b> {stress_ratio:.1%}</p>
            </div>
            """, unsafe_allow_html=True)

            img_resized = img.resize((96, 96))
            img_array = np.expand_dims(np.array(img_resized, dtype="float32"), axis=0)
            preds = cnn_model.predict(img_array, verbose=0)[0]
            top_idx = int(np.argmax(preds))
            top_class = meta["image_classes"][top_idx]
            confidence = float(preds[top_idx])

            if confidence < 0.65:
                st.markdown(f"""
                <div class="studio-card info-card">
                    <h4>ℹ️ General Garden Species Detected</h4>
                    <p>Closest bean-leaf class: <b>{top_class}</b> ({confidence:.1%}). Low confidence indicates a non-bean plant species—use the <b>Visual Foliage Health</b> result above.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="studio-card ok-card">
                    <h4>🔬 Bean Leaf CNN Classification: {top_class}</h4>
                    <p>Trained CNN Confidence: <b>{confidence:.1%}</b></p>
                </div>
                """, unsafe_allow_html=True)

            prob_df = pd.DataFrame({
                "Condition Class": meta["image_classes"],
                "Confidence Score": [f"{p:.1%}" for p in preds]
            })
            render_clean_table(prob_df)

# --- TAB 4 ---
with tab4:
    st.markdown('<div class="studio-card"><h4>💬 Volunteer Comment Sentiment & Topic Analyzer</h4><p>Test any garden volunteer observation for automated VADER sentiment scoring and maintenance routing.</p></div>', unsafe_allow_html=True)
    user_comment = st.text_area("Enter a garden volunteer note:", "The soil in bed 2 looks very dry and the watering hose is leaking.")
    if st.button("Analyze Comment ✨"):
        score = analyser.polarity_scores(user_comment)["compound"]
        sent = "Positive 😊" if score >= 0.05 else ("Negative ⚠️" if score <= -0.05 else "Neutral 😐")
        matched_topic = "other"
        for topic, kws in topic_keywords.items():
            if any(k.lower() in user_comment.lower() for k in kws):
                matched_topic = topic
                break
        st.markdown(f"""
        <div class="studio-card" style="border-left: 6px solid #10b981;">
            <h4>Analysis Result: {sent} (Score: {score:.2f})</h4>
            <p><b>Detected Maintenance Topic:</b> {matched_topic.replace("_", " ").title()}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("**Recent Volunteer Dataset Logs:**")
    render_clean_table(feedback_df.head(8))

# --- TAB 5 ---
with tab5:
    st.markdown('<div class="studio-card"><h4>📋 Daily Volunteer Action Briefing</h4><p>Generate structured, hallucination-safe summaries grounded strictly in verified garden metrics.</p></div>', unsafe_allow_html=True)
    mode = st.radio("Select Summary Engine:", ["Offline Rule-Based Summary (Free / Instant)", "Groq Cloud LLM (Optional API Key)"])

    summary_facts = {
        "data_origin": "classroom exercise",
        "total_records": len(main_df),
        "flagged_for_watering": int(main_df["needs_water"].sum()),
        "total_comments": len(feedback_df)
    }

    if mode == "Offline Rule-Based Summary (Free / Instant)":
        st.markdown(f"""
        <div class="studio-card" style="border-left: 6px solid #059669;">
            <h4>🌿 Verified School Garden Briefing</h4>
            <ul>
                <li><b>Classroom Exercise Notice:</b> Summary compiled from <b>{summary_facts['total_records']}</b> school garden sensor records.</li>
                <li><b>Watering Priority:</b> <b>{summary_facts['flagged_for_watering']}</b> garden beds are flagged for moisture inspection today.</li>
                <li><b>Volunteer Feedback:</b> <b>{summary_facts['total_comments']}</b> field comments scanned for sentiment and maintenance topics.</li>
                <li><b>Next Action:</b> Physically verify topsoil moisture in flagged beds before activating irrigation.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    else:
        api_key = st.text_input("Enter Groq API Key:", type="password")
        if st.button("Generate AI Summary 🚀"):
            if not api_key:
                st.error("Please enter a valid Groq API Key or switch to Offline Mode.")
            else:
                try:
                    from groq import Groq
                    client = Groq(api_key=api_key)
                    prompt = f"Write 3 short bullet points and one Next Action line for school volunteers using ONLY these facts: {json.dumps(summary_facts)}. Mention this is a classroom exercise."
                    chat = client.chat.completions.create(
                        messages=[{"role": "user", "content": prompt}],
                        model="llama-3.1-8b-instant"
                    )
                    st.markdown(f"<div class='studio-card'><p>{chat.choices[0].message.content}</p></div>", unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"API Error: {e}")
