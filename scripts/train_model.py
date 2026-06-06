import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
from src.preprocessing.text_cleaner import TextCleaner
from src.features.feature_extractor import FeatureExtractor
from src.models.train_model import ModelTrainer

def main():
    print("=" * 50)
    print("Steam Review Sentiment Training Pipeline")
    print("=" * 50)
    
    data_dir = project_root / "data" / "raw" / "steam_api"
    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    
    csv_files = list(data_dir.glob("*.csv"))
    print(f"\nFound {len(csv_files)} review files")
    
    print("\n[1/4] Loading and cleaning data")
    cleaner = TextCleaner()
    all_dfs = []
    
    for csv_file in csv_files:
        print(f"  Processing: {csv_file.name}")
        df = cleaner.load_and_clean(csv_file)
        all_dfs.append(df)
    
    df_combined = pd.concat(all_dfs, ignore_index=True)
    print(f"  Total cleaned reviews: {len(df_combined)}")
    
    print("\n[2/4] Extracting features")
    extractor = FeatureExtractor(max_features=5000)
    X_train, X_test, y_train, y_test = extractor.prepare_data(df_combined)
    X_train_features, X_test_features = extractor.fit_transform(X_train, X_test)
    extractor.save_vectorizer(models_dir / "vectorizer.pkl")
    print(f"  Training samples: {X_train_features.shape[0]}")
    print(f"  Test samples: {X_test_features.shape[0]}")
    print(f"  Features: {X_train_features.shape[1]}")
    
    print("\n[3/4] Training model")
    trainer = ModelTrainer(model_type='logistic')
    trainer.train(X_train_features, y_train)
    trainer.save_model(models_dir / "classifier.pkl")
    
    print("\n[4/4] Evaluating model")
    metrics = trainer.evaluate(X_test_features, y_test)
    
    print("\n" + "=" * 50)
    print("Results")
    print("=" * 50)
    for metric, value in metrics.items():
        print(f"  {metric.upper()}: {value:.4f}")
    print("=" * 50)
    
    print(f"\nModel saved to: {models_dir / 'classifier.pkl'}")
    print(f"Vectorizer saved to: {models_dir / 'vectorizer.pkl'}")

if __name__ == "__main__":
    main()