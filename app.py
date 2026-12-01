import json
from pathlib import Path
import nltk
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from nltk.sentiment import SentimentIntensityAnalyzer
import tensorflow as tf

st.set_page_config(page_title="School Garden Assistant", layout="wide")

# Modern Card & UI Styling
st.markdown("""
<style>
/* Metric Cards */
.metric-card {
    background: linear-gradient(135deg, #ffffff 0%, #f4fbf6 100%);
    border: 1px solid #d5ebd9;
    border-left: 5px solid #2e7d32;
    border-radius: 14px;
    padding: 20px 22px;
    box-shadow: 0 4px 14px rgba(27, 94, 32, 0.07);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    margin-bottom: 10px;
}
.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 22px rgba(27, 94, 32, 0.14);
}
.metric-card.blue {
    background: linear-gradient(135deg, #ffffff 0%, #f2f8fd 100%);
    border-color: #d0e3f7;
    border-left-color: #1565c0;
}
.metric-card.amber {
    background: linear-gradient(135deg, #ffffff 0%, #fffaf0 100%);
    border-color: #f5e2ba;
    border-left-color: #ef6c00;
}
.metric-label {
    font-size: 0.85rem;
    font-weight: 600;
    color: #556b5d;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 6px;
}
.metric-value {
    font-size: 2.1rem;
    font-weight: 800;
    color: #1b3b24;
    line-height: 1.1;
}
.metric-card.blue .metric-value { color: #103c6e; }
.metric-card.amber .metric-value { color: #7a3b00; }

/* Status & Output Cards */
.info-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-left: 5px solid #2e7d32;
    border-radius: 12px;
    padding: 18px 20px;
    box-shadow: 0 3px 10px rgba(0, 0, 0, 0.04);
    margin: 12px 0;
}
.info-card.warn {
    background: #fffbeb;
    border-color: #fde68a;
    border-left-color: #d97706;
}
.info-card.success {
    background: #f0fdf4;
    border-color: #bbf7d0;
    border-left-color: #16a34a;
}
.info-card.blue {
    background: #eff6ff;
    border-color: #bfdbfe;
    border-left-color: #2563eb;
}
.info-card-title {
    font-size: 1.05rem;
    font-weight: 700;
    margin-bottom: 6px;
    color: #1e293b;
}
.info-card-body {
    font-size: 0.95rem;
    color: #475569;
    line-height: 1.5;
}
.summary-card {
    background: linear-gradient(145deg, #ffffff 0%, #f8fafc 100%);
    border: 1px solid #e2e8f0;
    border-top: 4px solid #2e7d32;
    border-radius: 14px;
    padding: 20px 24px;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.06);
    margin-top: 12px;
}
.summary-card ul {
    margin: 0;
    padding-left: 1.2rem;
    color: #334155;
    line-height: 1.7;
}
.summary-card li {
    margin-bottom: 6px;
}
</style>
""", unsafe_allow_html=True)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
NLTK_DIR = BASE_DIR / "nltk_data"

@st.cache_resource
def load_assets():
    meta = json.loads((DATA_DIR / "meta.json").read_text())
    main_df = pd.read_csv(DATA_DIR / "main.csv")
    feedback_df = pd.read_csv(DATA_DIR / "feedback.csv")
    topics = json.loads((DATA_DIR / "topic_keywords.json").read_text())

    # Train lightweight tabular models directly to avoid scikit-learn version mismatch
    num = meta["numeric_features"]
    cat = meta["categorical_features"]
    features = num + cat
    target = meta["target"]
    train_df = main_df[main_df["split"] == "train"]

    encode = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        remainder="passthrough"
    )
    sup_model = make_pipeline(encode, DecisionTreeClassifier(max_depth=4, random_state=42))
    sup_model.fit(train_df[features], train_df[target])

    cluster_features = meta["cluster_features"]
    clu_model = make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=42))
    clu_model.fit(train_df[cluster_features])

    cnn_model = tf.keras.models.load_model(MODELS_DIR / "images.keras")

    # Load VADER safely without triggering NLTK pathsec PermissionError on file:// URIs
    lexicon_candidates = list(NLTK_DIR.rglob("vader_lexicon.txt")) if NLTK_DIR.exists() else []
    if lexicon_candidates:
        lexicon_path = lexicon_candidates[0].resolve()
        sia = SentimentIntensityAnalyzer.__new__(SentimentIntensityAnalyzer)
        sia.lexicon_file = lexicon_path.read_text(encoding="utf-8")
        sia.lexicon = sia.make_lex_dict()
        sia.constants = nltk.sentiment.vader.VaderConstants()
    else:
        nltk.download("vader_lexicon", download_dir="/tmp/nltk_data", quiet=True)
        if "/tmp/nltk_data" not in nltk.data.path:
            nltk.data.path.insert(0, "/tmp/nltk_data")
        sia = SentimentIntensityAnalyzer()

    return meta, main_df, feedback_df, topics, sup_model, clu_model, cnn_model, sia

meta, main_df, feedback_df, topic_keywords, supervised_model, cluster_model, cnn_model, analyser = load_assets()

st.title("🌱 School Garden Watering and Leaf Image Assistant")
st.caption("Classroom Exercise Prototype — Decisions require human volunteer confirmation.")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Garden Overview & Watering",
    "2. Condition Profiles",
    "3. Bean Leaf Image",
    "4. Garden Comments",
    "5. Volunteer Summary"
])

# --- TAB 1: GARDEN OVERVIEW & WATERING ---
with tab1:
    st.subheader("Garden Dataset Overview")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">📊 Total Sensor Records</div>
            <div class="metric-value">{len(main_df)}</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card blue">
            <div class="metric-label">💬 Volunteer Comments</div>
            <div class="metric-value">{len(feedback_df)}</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card amber">
            <div class="metric-label">🍃 Leaf Image Classes</div>
            <div class="metric-value">{len(meta["image_classes"])}</div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    st.subheader("Check Watering Review Flag")
    col1, col2 = st.columns(2)
    with col1:
        moisture = st.slider("Soil Moisture (%)", 0, 100, 35)
        temp = st.slider("Temperature (°C)", 5, 45, 28)
        days = st.slider("Days Since Last Watered", 0, 14, 3)
    with col2:
        humidity = st.slider("Air Humidity (%)", 10, 100, 60)
        light = st.selectbox("Sunlight Exposure", ["full_sun", "partial_shade", "shade"])

    if st.button("Predict Watering Flag"):
        input_df = pd.DataFrame([{
            "moisture_pct": moisture,
            "temp_c": temp,
            "days_since_water": days,
            "humidity_pct": humidity,
            "light": light
        }])
        pred = supervised_model.predict(input_df)[0]
        prob = supervised_model.predict_proba(input_df)[0][pred]
        if pred == 1:
            st.markdown(f"""
            <div class="info-card warn">
                <div class="info-card-title">🚩 Needs Watering Review (Flag = 1) — Confidence: {prob:.1%}</div>
                <div class="info-card-body">Note: This is a classroom exercise estimate. Please check soil physically before watering.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="info-card success">
                <div class="info-card-title">✅ No Immediate Watering Needed (Flag = 0) — Confidence: {prob:.1%}</div>
                <div class="info-card-body">Note: This is a classroom exercise estimate. Please check soil physically before watering.</div>
            </div>
            """, unsafe_allow_html=True)

# --- TAB 2: CONDITION PROFILES ---
with tab2:
    st.subheader("Garden Condition Profiles (K-Means Clusters)")
    cluster_desc_path = REPORTS_DIR / "cluster_descriptions.json"
    if cluster_desc_path.exists():
        cluster_avgs = pd.read_json(cluster_desc_path, orient="index")
        st.write("**Average Sensor Values per Cluster:**")
        st.dataframe(cluster_avgs.round(2), use_container_width=True)

    st.write("**Find Your Garden Plot's Cluster Profile:**")
    sample_df = pd.DataFrame([{
        "moisture_pct": moisture,
        "temp_c": temp,
        "days_since_water": days,
        "humidity_pct": humidity
    }])
    assigned_cluster = cluster_model.predict(sample_df)[0]
    st.markdown(f"""
    <div class="info-card blue">
        <div class="info-card-title">🧭 Active Plot Cluster Match</div>
        <div class="info-card-body">Based on your Tab 1 sliders, current conditions belong to <strong>Cluster {assigned_cluster}</strong>.</div>
    </div>
    """, unsafe_allow_html=True)

# --- TAB 3: BEAN LEAF IMAGE ---
with tab3:
    st.subheader("Bean Leaf Condition Assistant")
    uploaded_img = st.file_uploader("Upload a bean leaf image (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if uploaded_img is not None:
        img = Image.open(uploaded_img).convert("RGB")
        st.image(img, caption="Uploaded Leaf Image", width=250)
        img_resized = img.resize((96, 96))
        img_array = np.expand_dims(np.array(img_resized, dtype="float32"), axis=0)
        preds = cnn_model.predict(img_array, verbose=0)[0]
        top_idx = int(np.argmax(preds))
        top_class = meta["image_classes"][top_idx]
        confidence = float(preds[top_idx])

        st.markdown(f"""
        <div class="info-card">
            <div class="info-card-title">🌿 Predicted Condition: <code>{top_class}</code> ({confidence:.1%} confidence)</div>
            <div class="info-card-body">Disclaimer: Educational prototype only — not a plant pathology diagnosis.</div>
        </div>
        """, unsafe_allow_html=True)
        st.bar_chart(pd.Series(preds, index=meta["image_classes"]))

# --- TAB 4: GARDEN COMMENTS ---
with tab4:
    st.subheader("Volunteer Feedback Analysis (Sentiment & Topic)")
    user_comment = st.text_area("Test a volunteer comment:", "The soil in bed 2 looks very dry and the hose is leaking.")
    if st.button("Analyze Comment"):
        score = analyser.polarity_scores(user_comment)["compound"]
        sent = "positive" if score >= 0.05 else ("negative" if score <= -0.05 else "neutral")
        matched_topic = "other"
        for topic, kws in topic_keywords.items():
            if any(k.lower() in user_comment.lower() for k in kws):
                matched_topic = topic
                break
        card_style = "success" if sent == "positive" else ("warn" if sent == "negative" else "blue")
        st.markdown(f"""
        <div class="info-card {card_style}">
            <div class="info-card-title">📝 Comment Analysis Result</div>
            <div class="info-card-body">
                <strong>Detected Sentiment:</strong> <code>{sent}</code> (score: {score:.2f}) &nbsp;|&nbsp;
                <strong>Topic:</strong> <code>{matched_topic}</code>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    st.write("**Dataset Feedback Overview (30 Comments):**")
    st.dataframe(feedback_df.head(10), use_container_width=True)

# --- TAB 5: VOLUNTEER SUMMARY ---
with tab5:
    st.subheader("Volunteer Action Summary")
    mode = st.radio("Select Summary Mode:", ["Offline Rule-Based Summary (Free / No API Key)", "Groq API Summary (Optional)"])

    summary_facts = {
        "data_origin": "classroom exercise",
        "total_records": len(main_df),
        "flagged_for_watering": int(main_df["needs_water"].sum()),
        "total_comments": len(feedback_df)
    }

    if mode == "Offline Rule-Based Summary (Free / No API Key)":
        st.markdown(f"""
        <div class="summary-card">
            <ul>
                <li><strong>Classroom Exercise Notice:</strong> This summary is generated from {summary_facts['total_records']} school garden records.</li>
                <li><strong>Watering Review:</strong> {summary_facts['flagged_for_watering']} plots are flagged for watering review.</li>
                <li><strong>Volunteer Notes:</strong> {summary_facts['total_comments']} garden comments were scanned for sentiment and maintenance topics.</li>
                <li><strong>Next Action:</strong> Volunteers should inspect flagged beds physically before turning on sprinklers.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    else:
        api_key = st.text_input("Enter your Groq API Key:", type="password")
        if st.button("Generate Groq Summary"):
            if not api_key:
                st.error("Please enter a Groq API key or use Offline Mode.")
            else:
                try:
                    from groq import Groq
                    client = Groq(api_key=api_key)
                    prompt = f"Write 3 short bullet points and one Next Action line for school volunteers using ONLY these facts: {json.dumps(summary_facts)}. Mention this is a classroom exercise."
                    chat = client.chat.completions.create(
                        messages=[{"role": "user", "content": prompt}],
                        model="llama-3.1-8b-instant"
                    )
                    st.markdown(f"""
                    <div class="summary-card">
                        <div class="info-card-body">{chat.choices[0].message.content}</div>
                    </div>
                    """, unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"API Error: {e}")
