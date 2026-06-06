import streamlit as st
import joblib
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.preprocessing.text_cleaner import TextCleaner

@st.cache_resource
def load_model():
    models_dir = project_root / "models"
    vectorizer = joblib.load(models_dir / "vectorizer.pkl")
    model = joblib.load(models_dir / "classifier.pkl")
    cleaner = TextCleaner()
    return vectorizer, model, cleaner

st.set_page_config(page_title="Steam reviews classificator")

st.title("Steam reviews classificator")

vectorizer, model, cleaner = load_model()

review = st.text_area("Enter your review:")

if st.button("Analyze"):
    if review:
        cleaned = cleaner.clean_text(review)
        features = vectorizer.transform([cleaned])
        prediction = model.predict(features)[0]
        prob = model.predict_proba(features)[0][1]
        
        if prediction == 1:
            st.success(f"Positive (confidence: {prob:.2%})")
        else:
            st.error(f"Negative (confidence: {1-prob:.2%})")
    else:
        st.warning("Please enter a review")