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

st.markdown("""
<style>
.garden-card {
    background: linear-gradient(135deg, #ffffff 0%, #f1f8f4 100%);
    border-radius: 16px;
    padding: 20px 24px;
    border: 1px solid #d4e8dc;
    border-left: 6px solid #2e7d32;
    box-shadow: 0 6px 18px rgba(46, 125, 50, 0.08);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    margin-bottom: 12px;
}
.garden-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 24px rgba(46, 125, 50, 0.15);
}
.garden-card-title {
    font-size: 0.92rem;
    font-weight: 600;
    color: #4a6b56;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    margin-bottom: 8px;
}
.garden-card-value {
    font-size: 2.3rem;
    font-weight: 800;
    color: #1b4332;
    line-height: 1.15;
}
.garden-card-sub {
    font-size: 0.82rem;
    color: #6c8a77;
    margin-top: 6px;
}
.result-card {
    background: #ffffff;
    border-radius: 14px;
    padding: 18px 22px;
    border: 1px solid #e0e7e3;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.05);
    margin: 10px 0;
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

    # Fix NLTK VADER path for new NLTK versions (requires file:// URI or vaderSentiment fallback)
    sia = None
    lexicon_candidates = list(NLTK_DIR.rglob("vader_lexicon.txt")) if NLTK_DIR.exists() else []
    if lexicon_candidates:
        sia = SentimentIntensityAnalyzer(lexicon_file=lexicon_candidates[0].resolve().as_uri())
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
        <div class="garden-card">
            <div class="garden-card-title">📊 Total Sensor Records</div>
            <div class="garden-card-value">{len(main_df)}</div>
            <div class="garden-card-sub">Garden plot monitoring logs</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="garden-card" style="border-left-color: #0288d1; background: linear-gradient(135deg, #ffffff 0%, #f0f7fc 100%);">
            <div class="garden-card-title">💬 Volunteer Comments</div>
            <div class="garden-card-value" style="color: #01579b;">{len(feedback_df)}</div>
            <div class="garden-card-sub">Field observations & notes</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="garden-card" style="border-left-color: #f57c00; background: linear-gradient(135deg, #ffffff 0%, #fff8f0 100%);">
            <div class="garden-card-title">🍃 Leaf Image Classes</div>
            <div class="garden-card-value" style="color: #e65100;">{len(meta["image_classes"])}</div>
            <div class="garden-card-sub">Plant health categories</div>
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
            <div class="result-card" style="border-left: 6px solid #ed6c02; background: #fff9f2;">
                <div style="font-size: 1.15rem; font-weight: 700; color: #b45309;">🚩 Needs Watering Review (Flag = 1)</div>
                <div style="font-size: 0.95rem; color: #78350f; margin-top: 4px;">Model Confidence: <strong>{prob:.1%}</strong></div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card" style="border-left: 6px solid #2e7d32; background: #f2fbf4;">
                <div style="font-size: 1.15rem; font-weight: 700; color: #1b5e20;">✅ No Immediate Watering Needed (Flag = 0)</div>
                <div style="font-size: 0.95rem; color: #14532d; margin-top: 4px;">Model Confidence: <strong>{prob:.1%}</strong></div>
            </div>
            """, unsafe_allow_html=True)
        st.info("Note: This is a classroom exercise estimate. Please check soil physically before watering.")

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
    <div class="result-card" style="border-left: 6px solid #0288d1; background: #f0f8ff;">
        <div style="font-size: 1.05rem; font-weight: 700; color: #01579b;">📍 Assigned Condition Profile: Cluster {assigned_cluster}</div>
        <div style="font-size: 0.9rem; color: #0277bd; margin-top: 4px;">Matched using your current Tab 1 environmental slider settings.</div>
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
        <div class="result-card" style="border-left: 6px solid #2e7d32; background: #f4fbf6;">
            <div style="font-size: 0.85rem; text-transform: uppercase; color: #4a6b56; font-weight: 600;">Predicted Condition</div>
            <div style="font-size: 1.4rem; font-weight: 800; color: #1b4332; margin: 4px 0;">{top_class}</div>
            <div style="font-size: 0.92rem; color: #2e7d32;">Confidence Score: <strong>{confidence:.1%}</strong></div>
        </div>
        """, unsafe_allow_html=True)
        st.bar_chart(pd.Series(preds, index=meta["image_classes"]))
        st.caption("Disclaimer: Educational prototype only — not a plant pathology diagnosis.")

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
        sent_color = "#2e7d32" if sent == "positive" else ("#c62828" if sent == "negative" else "#546e7a")
        st.markdown(f"""
        <div class="result-card" style="border-left: 6px solid {sent_color};">
            <div style="display: flex; gap: 24px; flex-wrap: wrap;">
                <div>
                    <span style="font-size: 0.82rem; color: #64748b; text-transform: uppercase; font-weight: 600;">Detected Sentiment</span><br>
                    <span style="font-size: 1.15rem; font-weight: 700; color: {sent_color};">{sent.capitalize()} ({score:.2f})</span>
                </div>
                <div>
                    <span style="font-size: 0.82rem; color: #64748b; text-transform: uppercase; font-weight: 600;">Matched Topic</span><br>
                    <span style="font-size: 1.15rem; font-weight: 700; color: #1e293b;">{matched_topic}</span>
                </div>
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
        <div class="result-card" style="border-left: 6px solid #2e7d32; background: linear-gradient(135deg, #ffffff 0%, #f5faf7 100%);">
            <div style="font-size: 1.1rem; font-weight: 700; color: #1b4332; margin-bottom: 10px;">📋 Quick Volunteer Briefing</div>
            <ul style="margin: 0; padding-left: 20px; color: #334155; line-height: 1.7;">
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
                    <div class="result-card" style="border-left: 6px solid #2e7d32; background: #f8fafc;">
                        {chat.choices[0].message.content}
                    </div>
                    """, unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"API Error: {e}")
