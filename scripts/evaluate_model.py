import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from src.preprocessing.text_cleaner import TextCleaner
from src.features.feature_extractor import FeatureExtractor

def main():
    data_dir = project_root / "data" / "raw" / "steam_api"
    models_dir = project_root / "models"
    output_dir = project_root / "reports" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading model and vectorizer")
    vectorizer = joblib.load(models_dir / "vectorizer.pkl")
    model = joblib.load(models_dir / "classifier.pkl")
    
    print("Loading test data")
    cleaner = TextCleaner()
    extractor = FeatureExtractor()
    
    all_dfs = []
    for csv_file in list(data_dir.glob("*.csv")):
        df = cleaner.load_and_clean(csv_file)
        all_dfs.append(df)
    
    df = pd.concat(all_dfs, ignore_index=True)
    _, X_test, _, y_test = extractor.prepare_data(df)
    X_test_features = vectorizer.transform(X_test)
    
    print("Making predictions")
    y_pred = model.predict(X_test_features)
    y_proba = model.predict_proba(X_test_features)[:, 1]
    
    print("\n" + "=" * 50)
    print("Classification report")
    print("=" * 50)
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))
    
    print("\n" + "=" * 50)
    print("Confusion matrix")
    print("=" * 50)
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig(output_dir / 'confusion_matrix.png', dpi=150)
    print(f"\nSaved: {output_dir / 'confusion_matrix.png'}")
    
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.savefig(output_dir / 'roc_curve.png', dpi=150)
    print(f"Saved: {output_dir / 'roc_curve.png'}")

if __name__ == "__main__":
    main()