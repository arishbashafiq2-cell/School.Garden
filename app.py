import json
from pathlib import Path
import nltk
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
import tensorflow as tf

st.set_page_config(page_title="School Garden Assistant", layout="wide")

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
NLTK_DIR = BASE_DIR / "nltk_data"

if str(NLTK_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(NLTK_DIR))

@st.cache_resource
def load_assets():
    meta = json.loads((DATA_DIR / "meta.json").read_text())
    main_df = pd.read_csv(DATA_DIR / "main.csv")
    feedback_df = pd.read_csv(DATA_DIR / "feedback.csv")
    topics = json.loads((DATA_DIR / "topic_keywords.json").read_text())

    # Train lightweight tabular models directly from main.csv to prevent version mismatch
    train_df = main_df[main_df["split"] == "train"]
    num = meta["numeric_features"]
    cat = meta["categorical_features"]
    features = num + cat
    target = meta["target"]

    encode = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        remainder="passthrough"
    )
    sup_model = make_pipeline(encode, DecisionTreeClassifier(max_depth=4, random_state=42))
    sup_model.fit(train_df[features], train_df[target])

    clu_model = make_pipeline(StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=42))
    clu_model.fit(train_df[meta["cluster_features"]])

    cnn_model = tf.keras.models.load_model(MODELS_DIR / "images.keras")

    # Robust VADER loading (checks local nltk_data first, then downloads to /tmp if needed)
    lexicon_candidates = list(NLTK_DIR.rglob("vader_lexicon.txt"))
    if lexicon_candidates:
        sia = SentimentIntensityAnalyzer(lexicon_file=str(lexicon_candidates[0]))
    else:
        try:
            sia = SentimentIntensityAnalyzer()
        except LookupError:
            nltk.download("vader_lexicon", download_dir="/tmp/nltk_data", quiet=True)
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
    c1.metric("Total Sensor Records", len(main_df))
    c2.metric("Volunteer Comments", len(feedback_df))
    c3.metric("Leaf Image Classes", len(meta["image_classes"]))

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
        pred = int(supervised_model.predict(input_df)[0])
        prob = float(supervised_model.predict_proba(input_df)[0][pred])
        if pred == 1:
            st.warning(f"🚩 **Needs Watering Review (Flag = 1)** — Confidence: {prob:.1%}")
        else:
            st.success(f"✅ **No Immediate Watering Needed (Flag = 0)** — Confidence: {prob:.1%}")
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
    assigned_cluster = int(cluster_model.predict(sample_df)[0])
    st.info(f"Based on your Tab 1 sliders, current conditions belong to **Cluster {assigned_cluster}**.")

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

        st.write(f"**Predicted Condition:** `{top_class}` ({confidence:.1%} confidence)")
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
        st.write(f"**Detected Sentiment:** `{sent}` (score: {score:.2f}) | **Topic:** `{matched_topic}`")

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
        * **Classroom Exercise Notice:** This summary is generated from {summary_facts['total_records']} school garden records.
        * **Watering Review:** {summary_facts['flagged_for_watering']} plots are flagged for watering review.
        * **Volunteer Notes:** {summary_facts['total_comments']} garden comments were scanned for sentiment and maintenance topics.
        * **Next Action:** Volunteers should inspect flagged beds physically before turning on sprinklers.
        """)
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
                    st.write(chat.choices[0].message.content)
                except Exception as e:
                    st.error(f"API Error: {e}")
