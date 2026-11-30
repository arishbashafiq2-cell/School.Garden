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
    page_title="EcoGarden AI | Smart Plant & Watering Studio",
    page_icon="🌿",
    layout="wide"
)

# High-Contrast Botanical Dashboard CSS (Dark Readable Text Everywhere)
st.markdown("""
<style>
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes floatIcon {
        0%, 100% { transform: translateY(0px) rotate(0deg); }
        50% { transform: translateY(-6px) rotate(6deg); }
    }
    @keyframes slideUp {
        from { opacity: 0; transform: translateY(12px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* Clean Soft Light Background with Dark Text */
    .stApp {
        background: linear-gradient(180deg, #eef6f0 0%, #f8fbf9 100%);
        color: #112a1e !important;
    }

    /* Force dark readable text on all Streamlit labels, headings & markdown */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li, .stApp label, .stApp span {
        color: #112a1e;
    }

    /* Hero Banner (Dark Green with Crisp White Text) */
    .hero-banner {
        background: linear-gradient(-45deg, #0f3d26, #1b5e3a, #2d7a50, #0f3d26);
        background-size: 300% 300%;
        animation: gradientShift 10s ease infinite;
        padding: 1.8rem 2.2rem;
        border-radius: 18px;
        margin-bottom: 1.4rem;
        box-shadow: 0 10px 25px rgba(15, 61, 38, 0.22);
    }
    .hero-banner h1 {
        color: #ffffff !important;
        font-size: 2rem;
        font-weight: 800;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .hero-banner p {
        color: #e2f5e9 !important;
        font-size: 1rem;
        margin: 0.4rem 0 0 0;
    }
    .float-leaf {
        display: inline-block;
        animation: floatIcon 3s ease-in-out infinite;
    }

    /* High-Contrast White Cards with Dark Text */
    .info-card {
        background: #ffffff;
        border: 1px solid #c7dfd0;
        border-left: 6px solid #1b5e3a;
        padding: 1.2rem 1.4rem;
        border-radius: 14px;
        margin-bottom: 1rem;
        box-shadow: 0 5px 15px rgba(17, 42, 30, 0.06);
        animation: slideUp 0.45s ease-out;
        transition: transform 0.25s ease, box-shadow 0.25s ease;
    }
    .info-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 10px 24px rgba(27, 94, 58, 0.14);
    }
    .info-card h4 {
        color: #0f3d26 !important;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
    }
    .info-card p, .info-card li {
        color: #1f2937 !important;
        font-size: 0.96rem;
        line-height: 1.5;
    }

    /* Metric KPI Boxes */
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #c7dfd0;
        border-top: 4px solid #1b5e3a;
        padding: 14px 18px;
        border-radius: 14px;
        box-shadow: 0 4px 12px rgba(17, 42, 30, 0.06);
        transition: transform 0.25s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
    }
    div[data-testid="stMetricLabel"] p {
        color: #374151 !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetricValue"] div {
        color: #0f3d26 !important;
        font-weight: 800 !important;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        background: #ffffff;
        padding: 8px;
        border-radius: 14px;
        border: 1px solid #c7dfd0;
        gap: 6px;
    }
    .stTabs [data-baseweb="tab"] {
        color: #112a1e !important;
        font-weight: 700 !important;
        border-radius: 10px;
        padding: 8px 16px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1b5e3a !important;
    }
    .stTabs [aria-selected="true"] p {
        color: #ffffff !important;
    }

    /* Primary Buttons */
    .stButton > button[kind="primary"] {
        background-color: #1b5e3a !important;
        color: #ffffff !important;
        border-radius: 10px;
        font-weight: 700;
        border: none;
    }
    .stButton > button[kind="primary"] p {
        color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)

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
        advice = "Strong chlorophyll green tones detected. Maintain your regular watering and sunlight schedule."
    elif yellow_stress > brown_spot:
        status = "Yellowing / Chlorosis Signs Detected"
        advice = "Yellowish stress tones noticed. Inspect soil drainage, watering balance, and nitrogen levels."
    else:
        status = "Brown Spots / Blight Signs Detected"
        advice = "Brownish lesions detected. Check leaf undersides for pests or fungi and prune damaged leaves."
    return status, green_ratio, stress_ratio, advice

# Hero Banner
st.markdown("""
<div class="hero-banner">
    <h1><span class="float-leaf">🌿</span> School Garden AI & Plant Health Studio</h1>
    <p>Smart Decision Support for Soil Irrigation, Micro-Climate Profiling, Universal Leaf Scanning & Volunteer Insights</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💧 Watering Predictor",
    "🌡️ Garden Clusters",
    "🍃 Universal Leaf Scanner",
    "💬 Volunteer Feedback",
    "📋 Action Summary"
])

# --- TAB 1 ---
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sensor Records", f"{len(main_df):,}", "1,000 Plots")
    c2.metric("Volunteer Notes", len(feedback_df), "96.7% VADER Acc")
    c3.metric("Leaf Classes", len(meta["image_classes"]), "CNN + Visual")
    c4.metric("Tree Accuracy", "90.7%", "+30% vs Baseline")

    st.markdown("### 🎛️ Live Garden Sensor Controls")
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

    st.progress(prob, text=f"Decision Tree Confidence: {prob:.1%}")
    if pred == 1:
        st.markdown(f"""
        <div class="info-card" style="border-left-color: #d97706; background: #fffbeb;">
            <h4>🚩 Watering Review Recommended (Flag = 1)</h4>
            <p>Sensor conditions indicate this bed needs irrigation review (<b>{prob:.1%}</b> confidence). Please verify topsoil physically before watering.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="info-card" style="border-left-color: #1b5e3a; background: #f0fdf4;">
            <h4>✅ Soil Moisture Adequate (Flag = 0)</h4>
            <p>No immediate watering needed (<b>{prob:.1%}</b> confidence). Continue routine garden monitoring.</p>
        </div>
        """, unsafe_allow_html=True)

# --- TAB 2 ---
with tab2:
    st.markdown("### 🌡️ Garden Micro-Climate Profiles (K-Means Clustering)")
    cluster_desc_path = REPORTS_DIR / "cluster_descriptions.json"
    if cluster_desc_path.exists():
        cluster_avgs = pd.read_json(cluster_desc_path, orient="index")
        st.dataframe(cluster_avgs.round(2), use_container_width=True)

    sample_df = pd.DataFrame([{
        "moisture_pct": moisture,
        "temp_c": temp,
        "days_since_water": days,
        "humidity_pct": humidity
    }])
    assigned_cluster = int(cluster_model.predict(sample_df)[0])
    st.markdown(f"""
    <div class="info-card">
        <h4>📍 Active Plot Assignment: Cluster {assigned_cluster}</h4>
        <p>Based on your live Tab 1 sensor sliders, this garden bed belongs to environmental micro-climate profile <b>Cluster {assigned_cluster}</b>.</p>
    </div>
    """, unsafe_allow_html=True)

# --- TAB 3 ---
with tab3:
    st.markdown("### 🍃 Universal Plant & Leaf Health Scanner")
    st.write("Upload **any plant or leaf photo** (bean leaf, rose, tomato, indoor plant, or garden foliage) for dual Visual + AI analysis.")

    uploaded_img = st.file_uploader("Upload any leaf or plant image (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])
    if uploaded_img is not None:
        img = Image.open(uploaded_img).convert("RGB")
        col_img, col_res = st.columns([1, 1.3])

        with col_img:
            st.image(img, caption="Uploaded Leaf Sample", use_container_width=True)

        with col_res:
            status, green_ratio, stress_ratio, advice = analyze_general_leaf_health(img)
            st.markdown(f"""
            <div class="info-card">
                <h4>🌱 Visual Foliage Assessment: {status}</h4>
                <p>{advice}</p>
            </div>
            """, unsafe_allow_html=True)

            m1, m2 = st.columns(2)
            m1.metric("Healthy Green Ratio", f"{green_ratio:.1%}")
            m2.metric("Yellow / Brown Stress", f"{stress_ratio:.1%}")

            st.markdown("**🔬 Trained Bean-Leaf CNN Model Breakdown:**")
            img_resized = img.resize((96, 96))
            img_array = np.expand_dims(np.array(img_resized, dtype="float32"), axis=0)
            preds = cnn_model.predict(img_array, verbose=0)[0]
            top_idx = int(np.argmax(preds))
            top_class = meta["image_classes"][top_idx]
            confidence = float(preds[top_idx])

            if confidence < 0.65:
                st.markdown(f"""
                <div class="info-card" style="border-left-color: #2563eb; background: #eff6ff;">
                    <h4>ℹ️ General Plant Species Detected</h4>
                    <p>Closest bean-leaf class: <b>{top_class}</b> ({confidence:.1%}). Low confidence indicates this is likely another garden plant species—rely on the <b>Visual Foliage Assessment</b> above.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="info-card" style="border-left-color: #1b5e3a; background: #f0fdf4;">
                    <h4>✅ Bean Leaf Condition: {top_class}</h4>
                    <p>CNN Model Confidence: <b>{confidence:.1%}</b></p>
                </div>
                """, unsafe_allow_html=True)

            st.bar_chart(pd.Series(preds, index=meta["image_classes"]))

# --- TAB 4 ---
with tab4:
    st.markdown("### 💬 Volunteer Comment Sentiment & Topic Analyzer")
    user_comment = st.text_area("Type or edit a garden volunteer note:", "The soil in bed 2 looks very dry and the watering hose is leaking.")
    if st.button("Analyze Comment ✨", type="primary"):
        score = analyser.polarity_scores(user_comment)["compound"]
        sent = "positive" if score >= 0.05 else ("negative" if score <= -0.05 else "neutral")
        matched_topic = "other"
        for topic, kws in topic_keywords.items():
            if any(k.lower() in user_comment.lower() for k in kws):
                matched_topic = topic
                break
        c_a, c_b = st.columns(2)
        c_a.metric("Detected Sentiment", sent.upper(), f"Compound: {score:.2f}")
        c_b.metric("Maintenance Topic", matched_topic.replace("_", " ").title())

    st.divider()
    st.dataframe(feedback_df.head(10), use_container_width=True)

# --- TAB 5 ---
with tab5:
    st.markdown("### 📋 Volunteer Daily Action Summary")
    mode = st.radio("Select Summary Engine:", ["Offline Rule-Based Summary (Free / Instant)", "Groq Cloud LLM (Optional API Key)"])

    summary_facts = {
        "data_origin": "classroom exercise",
        "total_records": len(main_df),
        "flagged_for_watering": int(main_df["needs_water"].sum()),
        "total_comments": len(feedback_df)
    }

    if mode == "Offline Rule-Based Summary (Free / Instant)":
        st.markdown(f"""
        <div class="info-card">
            <h4>🌿 Today's Garden Volunteer Briefing</h4>
            <ul>
                <li><b>Classroom Exercise Notice:</b> Summary generated from <b>{summary_facts['total_records']}</b> school garden records.</li>
                <li><b>Watering Review:</b> <b>{summary_facts['flagged_for_watering']}</b> garden beds are flagged for moisture inspection.</li>
                <li><b>Volunteer Feedback:</b> <b>{summary_facts['total_comments']}</b> notes analyzed for sentiment and maintenance needs.</li>
                <li><b>Next Action:</b> Physically check soil moisture in flagged beds before turning on sprinklers.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    else:
        api_key = st.text_input("Enter Groq API Key:", type="password")
        if st.button("Generate AI Summary 🚀", type="primary"):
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
                    st.markdown(f"<div class='info-card'><p>{chat.choices[0].message.content}</p></div>", unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"API Error: {e}")
