"""
Entry point for Steam review collection.
Run from project root: python scripts/collect_data.py
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.collectors.steam_api import SteamReviewCollector

def main():
    print("=" * 50)
    print("Steam Review Data Collector")
    print("=" * 50)
    
    collector = SteamReviewCollector()
    
    print("\nStarting collection")
    print(f"Output directory: {collector.output_dir}")
    
    collector.collect_all_games(reviews_per_game=2000)
    
    print("\n" + "=" * 50)
    print("Collection complete")
    print(f"Reviews saved to: {collector.output_dir}")
    print("=" * 50)

if __name__ == "__main__":
    main()