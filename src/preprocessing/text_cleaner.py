import re
import pandas as pd
from typing import List, Tuple
from pathlib import Path

# never removed as stop words or short words: they reverse the meaning of the words after them
NEGATION_WORDS = frozenset([
    'no', 'nor', 'not', 'never', 'neither', 'none', 'cannot', 'cant',
    'couldnt', 'hasnt', 'without'
])

class TextCleaner:
    def __init__(self):
        self.stopwords = set([
            'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
            'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
            'to', 'was', 'were', 'will', 'with', 'the', 'this', 'that', 'these',
            'those', 'but', 'or', 'so', 'for', 'so', 'yet'
        ])
    
    def clean_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        words = text.split()
        words = [w for w in words if w in NEGATION_WORDS or (len(w) > 2 and w not in self.stopwords)]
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

    def load_and_clean_all(self, input_paths: List[Path]) -> pd.DataFrame:
        df = pd.concat([self.load_and_clean(input_path) for input_path in input_paths], ignore_index=True)
        # the same text can be in several files, and the train/test split must not put it on both sides
        df = df.drop_duplicates(subset=['cleaned_text'])

        return df