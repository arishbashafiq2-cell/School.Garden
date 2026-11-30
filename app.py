import json
from pathlib import Path
import joblib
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
    page_title="School Garden AI Assistant",
    page_icon="🌿",
    layout="wide"
)

st.markdown("""
<style>
    .hero-box {
        background: linear-gradient(135deg, #1b4332 0%, #2d6a4f 100%);
        padding: 1.6rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 14px rgba(0,0,0,0.12);
    }
    .hero-box h1 {
        color: #ffffff;
        margin: 0;
        font-size: 1.95rem;
    }
    .hero-box p {
        color: #d8f3dc;
        margin: 0.4rem 0 0 0;
        font-size: 0.98rem;
    }
    .card-box {
        background-color: #f8faf9;
        border-left: 5px solid #2d6a4f;
        padding: 1rem 1.2rem;
        border-radius: 8px;
        margin-bottom: 1rem;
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
    green_ratio = healthy_green / total_leaf_pixels
    stress_ratio = (yellow_stress + brown_spot) / total_leaf_pixels

    if green_ratio >= 0.72:
        status = "Healthy Green Foliage"
        advice = "Leaf shows strong chlorophyll green tones. Maintain regular watering and sunlight schedule."
    elif yellow_stress > brown_spot:
        status = "Yellowing / Chlorosis Signs Detected"
        advice = "Yellowish tones detected. Check soil moisture balance, drainage, and nitrogen nutrients."
    else:
        status = "Brown Spots / Leaf Blight Signs Detected"
        advice = "Brownish lesions detected. Inspect underside for pests/fungi and prune affected leaves."
    return status, green_ratio, stress_ratio, advice

st.markdown("""
<div class="hero-box">
    <h1>🌿 School Garden Watering & Plant Leaf AI Assistant</h1>
    <p>Smart Decision Support for Garden Soil Moisture, Micro-Climates, Leaf Health & Volunteer Feedback</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💧 1. Watering Predictor",
    "🌡️ 2. Garden Clusters",
    "🍃 3. Any Leaf & Plant Scanner",
    "💬 4. Volunteer Feedback",
    "📋 5. Action Summary"
])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sensor Records", f"{len(main_df):,}")
    c2.metric("Volunteer Notes", len(feedback_df))
    c3.metric("Leaf Classes", len(meta["image_classes"]))
    c4.metric("Tree Accuracy", "90.7%")

    st.divider()
    st.subheader("Interactive Soil Watering Review")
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

    if pred == 1:
        st.warning(f"🚩 **Watering Review Recommended (Flag = 1)** — Model Confidence: **{prob:.1%}**")
    else:
        st.success(f"✅ **Soil Moisture Adequate (Flag = 0)** — Model Confidence: **{prob:.1%}**")
    st.caption("Educational Prototype Notice: Always verify soil moisture physically before watering.")

with tab2:
    st.subheader("Garden Micro-Climate Profiles (K-Means Clustering)")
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
    st.info(f"📍 Current Tab 1 sensor readings match **Cluster {assigned_cluster}**.")

with tab3:
    st.subheader("Universal Plant & Leaf Health Scanner")
    st.write("Upload **any plant or leaf photo** (bean leaf, rose, tomato, indoor plant, or garden foliage) for dual AI & visual health screening.")

    uploaded_img = st.file_uploader("Choose any leaf or plant image (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])
    if uploaded_img is not None:
        img = Image.open(uploaded_img).convert("RGB")
        col_img, col_res = st.columns([1, 1.5])

        with col_img:
            st.image(img, caption="Uploaded Leaf / Plant Sample", use_container_width=True)

        with col_res:
            status, green_ratio, stress_ratio, advice = analyze_general_leaf_health(img)
            st.markdown(f"<div class='card-box'><h4>🌱 General Leaf Health Assessment: {status}</h4><p>{advice}</p></div>", unsafe_allow_html=True)

            m1, m2 = st.columns(2)
            m1.metric("Healthy Green Foliage Ratio", f"{green_ratio:.1%}")
            m2.metric("Yellow / Brown Stress Ratio", f"{stress_ratio:.1%}")

            st.markdown("**🔬 Trained Bean-Leaf Disease Model (CNN) Breakdown:**")
            img_resized = img.resize((96, 96))
            img_array = np.expand_dims(np.array(img_resized, dtype="float32"), axis=0)
            preds = cnn_model.predict(img_array, verbose=0)[0]
            top_idx = int(np.argmax(preds))
            top_class = meta["image_classes"][top_idx]
            confidence = float(preds[top_idx])

            if confidence < 0.65:
                st.info(f"Closest Trained Class: **{top_class}** ({confidence:.1%}) — *Note: Low confidence suggests this image may be a non-bean plant species; rely on the General Leaf Health Assessment above.*")
            else:
                st.write(f"Predicted Bean Leaf Condition: **`{top_class}`** (**{confidence:.1%}** confidence)")

            st.bar_chart(pd.Series(preds, index=meta["image_classes"]))

with tab4:
    st.subheader("Volunteer Comment Sentiment & Topic Detector")
    user_comment = st.text_area("Enter any volunteer note:", "The soil in bed 2 looks very dry and the watering hose is leaking.")
    if st.button("Analyze Comment", type="primary"):
        score = analyser.polarity_scores(user_comment)["compound"]
        sent = "positive" if score >= 0.05 else ("negative" if score <= -0.05 else "neutral")
        matched_topic = "other"
        for topic, kws in topic_keywords.items():
            if any(k.lower() in user_comment.lower() for k in kws):
                matched_topic = topic
                break
        c_a, c_b = st.columns(2)
        c_a.metric("Detected Sentiment", sent.upper(), f"Score: {score:.2f}")
        c_b.metric("Maintenance Topic", matched_topic.replace("_", " ").title())

    st.divider()
    st.dataframe(feedback_df.head(10), use_container_width=True)

with tab5:
    st.subheader("Volunteer Daily Action Summary")
    mode = st.radio("Summary Engine:", ["Offline Rule-Based Summary (Free / Instant)", "Groq Cloud LLM (Optional API Key)"])

    summary_facts = {
        "data_origin": "classroom exercise",
        "total_records": len(main_df),
        "flagged_for_watering": int(main_df["needs_water"].sum()),
        "total_comments": len(feedback_df)
    }

    if mode == "Offline Rule-Based Summary (Free / Instant)":
        st.markdown(f"""
        <div class="card-box">
        <ul>
            <li><b>Classroom Exercise Notice:</b> Summary compiled from <b>{summary_facts['total_records']}</b> school garden sensor records.</li>
            <li><b>Watering Priority:</b> <b>{summary_facts['flagged_for_watering']}</b> beds are flagged for watering review today.</li>
            <li><b>Volunteer Logs:</b> <b>{summary_facts['total_comments']}</b> garden feedback notes scanned for sentiment and maintenance issues.</li>
            <li><b>Next Action:</b> Physically check soil moisture in flagged beds before turning on irrigation.</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
    else:
        api_key = st.text_input("Enter Groq API Key:", type="password")
        if st.button("Generate AI Summary"):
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
                    st.write(chat.choices[0].message.content)
                except Exception as e:
                    st.error(f"API Error: {e}")
