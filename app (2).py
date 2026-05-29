import streamlit as st
import torch
from transformers import pipeline

# ─────────────────────────────────────────
# Load Model from HuggingFace directly
# ─────────────────────────────────────────
@st.cache_resource
def load_model():
    classifier = pipeline(
        "text-classification",
        model="mrm8488/bert-tiny-finetuned-fake-news-detection",
        tokenizer="mrm8488/bert-tiny-finetuned-fake-news-detection"
    )
    return classifier

classifier = load_model()

# ─────────────────────────────────────────
# Streamlit UI
# ─────────────────────────────────────────
st.set_page_config(page_title="AI Fake News Detector", page_icon="📰")

st.title("📰 AI-Based Fake News Detection")
st.markdown("**Powered by BERT — Google's Advanced AI Model**")
st.markdown("---")

news_text = st.text_area(
    "📝 Paste News Content Here",
    height=200,
    placeholder="Type or paste any English news here..."
)

if st.button("🔍 Detect News", use_container_width=True):
    if news_text.strip() == "":
        st.warning("⚠️ Please enter some news text!")
    else:
        with st.spinner("Analyzing with BERT..."):
            result = classifier(news_text[:512])[0]
            raw_label = result['label'].upper()
            confidence = result['score'] * 100

            # Map model labels to REAL/FAKE
            if raw_label in ["LABEL_1", "REAL", "TRUE"]:
                label = "REAL"
            else:
                label = "FAKE"

        st.markdown("---")
        if label == "FAKE":
            st.error("❌ This News is **FAKE**")
        else:
            st.success("✅ This News is **REAL**")

        st.info(f"🎯 Confidence Score: **{confidence:.2f}%**")
