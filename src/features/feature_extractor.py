import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.model_selection import train_test_split
import joblib
from pathlib import Path

from src.preprocessing.text_cleaner import NEGATION_WORDS

class FeatureExtractor:
    def __init__(self, max_features: int = 5000):
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            stop_words=sorted(ENGLISH_STOP_WORDS - NEGATION_WORDS)
        )
    
    def prepare_data(self, df: pd.DataFrame, test_size: float = 0.2):
        X = df['cleaned_text'].values
        y = df['is_positive'].astype(int).values
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        return X_train, X_test, y_train, y_test
    
    def fit_transform(self, X_train, X_test):
        X_train_features = self.vectorizer.fit_transform(X_train)
        X_test_features = self.vectorizer.transform(X_test)
        
        return X_train_features, X_test_features
    
    def save_vectorizer(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, path)
    
    def load_vectorizer(self, path: Path):
        self.vectorizer = joblib.load(path)