import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
import joblib
from pathlib import Path

class ModelTrainer:
    def __init__(self, model_type: str = 'logistic'):
        self.model_type = model_type
        self.model = self._create_model()
    
    def _create_model(self):
        if self.model_type == 'logistic':
            return LogisticRegression(max_iter=1000, random_state=42)
        elif self.model_type == 'random_forest':
            return RandomForestClassifier(n_estimators=100, random_state=42)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        return self
    
    def predict(self, X):
        return self.model.predict(X)
    
    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]
    
    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)
        
        y_test = np.asarray(y_test, dtype=int)
        # what you get by always predicting the most common class, to compare the model against
        y_baseline = np.full(len(y_test), np.bincount(y_test).argmax())

        return {
            'model': {
                'accuracy': accuracy_score(y_test, y_pred),
                'auc': roc_auc_score(y_test, y_proba),
                'classes': self.class_metrics(y_test, y_pred),
            },
            'baseline': {
                'accuracy': accuracy_score(y_test, y_baseline),
                'classes': self.class_metrics(y_test, y_baseline),
            },
        }
    
    @staticmethod
    def class_metrics(y_true, y_pred):
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=[0, 1], zero_division=0
        )

        return {
            'negative': {
                'precision': precision[0], 'recall': recall[0], 'f1': f1[0], 'support': int(support[0]),
            },
            'positive': {
                'precision': precision[1], 'recall': recall[1], 'f1': f1[1], 'support': int(support[1]),
            },
        }
    
    def save_model(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
    
    def load_model(self, path: Path):
        self.model = joblib.load(path)