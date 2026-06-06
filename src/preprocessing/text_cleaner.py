import re
import pandas as pd
from typing import List, Tuple
from pathlib import Path

class TextCleaner:
    def __init__(self):
        self.stopwords = set([
            'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
            'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
            'to', 'was', 'were', 'will', 'with', 'the', 'this', 'that', 'these',
            'those', 'but', 'or', 'so', 'for', 'nor', 'so', 'yet'
        ])
    
    def clean_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        words = text.split()
        words = [w for w in words if w not in self.stopwords]
        words = [w for w in words if len(w) > 2]
        return ' '.join(words)
    
    def load_and_clean(self, input_path: Path, output_path: Path = None) -> pd.DataFrame:
        df = pd.read_csv(input_path)
        
        df['cleaned_text'] = df['review_text'].apply(self.clean_text)
        df = df[df['cleaned_text'].str.len() > 10]
        df = df.drop_duplicates(subset=['review_text'])
        
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(output_path, index=False)
        
        return df