import pandas as pd
from pathlib import Path

def load_all_reviews(data_dir: Path) -> pd.DataFrame:
    csv_files = list(data_dir.glob("*.csv"))
    dfs = [pd.read_csv(f) for f in csv_files]
    return pd.concat(dfs, ignore_index=True)

def get_class_distribution(df: pd.DataFrame) -> dict:
    positive = df['is_positive'].sum()
    negative = len(df) - positive
    return {'positive': positive, 'negative': negative, 'ratio': positive / negative}
