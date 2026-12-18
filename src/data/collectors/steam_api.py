import json
import requests
import time
import logging
from pathlib import Path
import yaml
from typing import List, Dict, Optional
from datetime import datetime

import pandas as pd
from tenacity import RetryError, retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from pydantic import BaseModel, validator
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SteamReview(BaseModel):
    review_text: str
    is_positive: bool
    votes_helpful: int
    votes_funny: int
    author_id: str
    timestamp_created: int
    game_id: int
    game_name: str

    @validator('review_text')
    def text_not_empty(cls, v):
        if len(v.strip()) < 10:
            raise ValueError('Review too short')
        return v.strip()



class SteamReviewCollector:
    def __init__(self, output_dir: str = "data/raw/steam_api"):
        self.base_url = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        config_path = Path(__file__).parent.parent.parent.parent / "config" / "games.yaml"
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        self.games = {}
        for game in config['games']:
            if game.get('active', True):
                self.games[game['app_id']] = game['name']
        
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (compatible; SteamReviewCollector/1.0)'
        })        
        
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(requests.RequestException)
    )
    def fetch_reviews_batch(self, app_id: int, cursor: str = "*") -> Dict:
        # the WebAPI takes all options inside one JSON object, with numbers for its enum values
        params = {
            "input_json": json.dumps({
                "appid": app_id,
                "filter": 1,
                "languages": ["english"],
                "num_per_page": 100,
                "cursor": cursor,
                "review_type": 0,
                "purchase_type": 0
            })
        }

        response = self.session.get(self.base_url, params=params, timeout=30)
        response.raise_for_status()
        return response.json()['response']

    def collect_game_reviews(self, app_id: int, game_name: str,
     max_reviews: int = 5000, api_call_limit=50, max_failures: int = 3) -> List[SteamReview]:
        collected_reviews = []
        cursor = "*"
        api_calls = 0
        failures = 0
        
        while len(collected_reviews) < max_reviews:
            try:
                data = self.fetch_reviews_batch(app_id, cursor)
                api_calls += 1
                failures = 0
                
                if 'reviews' not in data:
                    logger.error(f"Steam returned no reviews data for {game_name}")
                    break
                
                raw_reviews = data.get('reviews', [])
                
                if not raw_reviews:
                    logger.info(f"No more reviews for {game_name}")
                    break
                
                for raw_review in raw_reviews:
                    try:
                        review = SteamReview(
                            review_text=raw_review.get('review', ''),
                            is_positive=raw_review.get('voted_up', False),
                            # called votes_up by the WebAPI; the CSV column keeps its old name
                            votes_helpful=raw_review.get('votes_up', 0),
                            votes_funny=raw_review.get('votes_funny', 0),
                            author_id=raw_review.get('author', {}).get('steamid', ''),
                            timestamp_created=raw_review.get('timestamp_created', 0),
                            game_id=app_id,
                            game_name=game_name
                        )
                        collected_reviews.append(review)
                    except ValueError:
                        continue
                
                logger.info(f"Collected {len(collected_reviews)} reviews for {game_name}")
                
                cursor = data.get('cursor')
                
                if not cursor or cursor == '*':
                    break
                
                if api_calls >= api_call_limit:
                    logger.info(f"Reached API call limit for {game_name}")
                    break
                
                time.sleep(0.5)
                
            # after its own retries, tenacity raises RetryError, which is not a RequestException
            except (RetryError, requests.RequestException) as e:
                failures += 1
                cause = e.last_attempt.exception() if isinstance(e, RetryError) else e
                logger.error(f"Request failed for {game_name} ({failures}/{max_failures}): {cause}")

                if failures >= max_failures:
                    logger.error(f"Too many failed requests for {game_name}, stopping this game")
                    break

                time.sleep(5)
        
        return collected_reviews

    def save_reviews(self, reviews: List[SteamReview], game_name: str):
        reviews_data = [review.dict() for review in reviews]
        df = pd.DataFrame(reviews_data)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.output_dir / f"{game_name.replace(' ', '_')}_{timestamp}.csv"
        
        df.to_csv(filename, index=False)
        logger.info(f"Saved {len(reviews)} reviews to {filename}")
        
        return filename

    def collect_all_games(self, reviews_per_game: int = 3000):
        all_files = []
        
        for app_id, game_name in self.games.items():
            logger.info(f"Starting collection for {game_name}")
            
            reviews = self.collect_game_reviews(app_id, game_name, max_reviews=reviews_per_game)
            
            if not reviews and not all_files:
                logger.error(f"Nothing was collected for {game_name}, stopping collection")
                break

            if reviews:
                saved_file = self.save_reviews(reviews, game_name)
                all_files.append(saved_file)
            
            logger.info(f"Completed {game_name}. Waiting 10s")
            time.sleep(10)
        
        return all_files

