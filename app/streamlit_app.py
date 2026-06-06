import streamlit as st
import joblib
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.preprocessing.text_cleaner import TextCleaner
from src.features.feature_extractor import FeatureExtractor
from src.models.train_model import ModelTrainer
from src.data.collectors.steam_api import SteamReviewCollector


@st.cache_resource
def load_or_train_model():
    models_dir = project_root / "models"
    vectorizer_path = models_dir / "vectorizer.pkl"
    model_path = models_dir / "classifier.pkl"
    
    if vectorizer_path.exists() and model_path.exists():
        vectorizer = joblib.load(vectorizer_path)
        model = joblib.load(model_path)
        cleaner = TextCleaner()
        return vectorizer, model, cleaner
    
    
    with st.spinner("Collecting data and training model"):
        collector = SteamReviewCollector()
        collector.collect_all_games(reviews_per_game=500)
        
        data_dir = project_root / "data" / "raw" / "steam_api"
        cleaner = TextCleaner()
        all_dfs = []
        for csv_file in data_dir.glob("*.csv"):
            df = cleaner.load_and_clean(csv_file)
            all_dfs.append(df)
        
        import pandas as pd
        df = pd.concat(all_dfs, ignore_index=True)
        
        extractor = FeatureExtractor(max_features=5000)
        X_train, X_test, y_train, y_test = extractor.prepare_data(df)
        X_train_features, X_test_features = extractor.fit_transform(X_train, X_test)
        
        trainer = ModelTrainer(model_type='logistic')
        trainer.train(X_train_features, y_train)
        
        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(extractor.vectorizer, vectorizer_path)
        joblib.dump(trainer.model, model_path)
        
        return extractor.vectorizer, trainer.model, cleaner

st.set_page_config(page_title="Steam reviews classificator")
st.title("Steam reviews classificator")

vectorizer, model, cleaner = load_or_train_model()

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