import re
import datetime
import requests
import pandas as pd
import numpy as np
import os
import pickle
import logging
import time
from abc import ABC, abstractmethod
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
from google_play_scraper import reviews as gp_reviews
from sentence_transformers import SentenceTransformer

from cluster import TrendClusteringProcessor


@dataclass
class ReviewData:
    """Data structure for individual reviews"""
    user: str
    rating: float
    date: datetime.date
    content: str
    source: str
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "user": self.user,
            "rating": self.rating,
            "date": self.date,
            "content": self.content,
            "source": self.source
        }


@dataclass
class PipelineConfig:
    """Configuration for the pipeline"""
    save_path: str
    log_level: str = "INFO"
    batch_size: int = 32
    model_name: str = "all-MiniLM-L6-v2"
    
    def __post_init__(self):
        os.makedirs(self.save_path, exist_ok=True)


class Logger:
    """Centralized logging utility"""
    
    def __init__(self, name: str, config: PipelineConfig):
        self.logger = logging.getLogger(name)
        self.config = config
        self._setup_logging()
    
    def _setup_logging(self):
        """Setup logging configuration"""
        self.logger.setLevel(getattr(logging, self.config.log_level.upper()))
        self.logger.handlers.clear()
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(getattr(logging, self.config.log_level.upper()))
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(message)s',
            datefmt='%H:%M:%S'
        )
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        # File handler
        log_file = os.path.join(self.config.save_path, 'pipeline.log')
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
        
        self.logger.info(f"📋 Logging initialized. Log file: {log_file}")
    
    def info(self, message: str):
        self.logger.info(message)
    
    def debug(self, message: str):
        self.logger.debug(message)
    
    def warning(self, message: str):
        self.logger.warning(message)
    
    def error(self, message: str):
        self.logger.error(message)


class BaseProcessor(ABC):
    """Base class for all pipeline processors"""
    
    def __init__(self, config: PipelineConfig, logger: Logger):
        self.config = config
        self.logger = logger
    
    @abstractmethod
    def process(self, data: Any) -> Any:
        """Process data - to be implemented by subclasses"""
        pass
    
    def validate_input(self, data: Any) -> bool:
        """Validate input data - can be overridden by subclasses"""
        return data is not None


class AppLinkParser(BaseProcessor):
    """Extracts app store information from URLs"""
    
    def process(self, app_link: str) -> Tuple[Optional[str], Optional[str]]:
        """Extract app store type and app ID from URL"""
        self.logger.debug(f"🔍 Extracting app ID from: {app_link}")
        
        if not self.validate_input(app_link):
            return None, None
        
        if "play.google.com" in app_link:
            match = re.search(r"id=([a-zA-Z0-9._]+)", app_link)
            app_id = match.group(1) if match else None
            self.logger.info(f"📱 Detected Google Play Store app: {app_id}")
            return "google", app_id
            
        elif "apps.apple.com" in app_link:
            match = re.search(r"id(\d+)", app_link)
            app_id = match.group(1) if match else None
            self.logger.info(f"🍎 Detected Apple App Store app: {app_id}")
            return "apple", app_id
        
        self.logger.error(f"❌ Unrecognized app store URL format")
        return None, None


class BaseReviewScraper(BaseProcessor):
    """Base class for review scrapers"""
    
    @abstractmethod
    def scrape_reviews(self, app_id: str, start_date: str, **kwargs) -> List[ReviewData]:
        """Scrape reviews - to be implemented by store-specific scrapers"""
        pass


class PlayStoreScraper(BaseReviewScraper):
    """Google Play Store review scraper"""
    
    def process(self, data: Dict[str, str]) -> List[ReviewData]:
        """Process wrapper for scrape_reviews"""
        return self.scrape_reviews(data["app_id"], data["start_date"])
    
    def scrape_reviews(self, app_id: str, start_date: str, **kwargs) -> List[ReviewData]:
        """Scrape reviews from Google Play Store"""
        self.logger.info(f"🔄 Starting Google Play Store scraping...")
        self.logger.info(f"   📱 App ID: {app_id}")
        self.logger.info(f"   📅 Start Date: {start_date}")
        
        target_date = datetime.datetime.strptime(start_date, "%Y-%m-%d")
        all_reviews = []
        token = None
        batch_count = 0
        
        try:
            while True:
                batch_count += 1
                self.logger.debug(f"   📦 Fetching batch #{batch_count}...")
                
                start_time = time.time()
                result, token = gp_reviews(
                    app_id,
                    lang="en",
                    country="us",
                    continuation_token=token
                )
                fetch_time = time.time() - start_time
                
                self.logger.debug(f"   ⏱️  Batch #{batch_count} fetched in {fetch_time:.2f}s ({len(result)} reviews)")
                
                reviews_added_this_batch = 0
                for r in result:
                    review_date = r["at"].replace(tzinfo=None)
                    if review_date >= target_date:
                        review = ReviewData(
                            user=r["userName"],
                            rating=r["score"],
                            date=review_date.date(),
                            content=r["content"],
                            source="playstore"
                        )
                        all_reviews.append(review)
                        reviews_added_this_batch += 1
                    else:
                        self.logger.info(f"   ⏹️  Reached reviews before {start_date}, stopping...")
                        break
                
                self.logger.debug(f"   ➕ Added {reviews_added_this_batch} reviews from batch #{batch_count}")
                
                if reviews_added_this_batch == 0 or not token:
                    break
                    
                time.sleep(0.1)  # Be respectful to the API
            
            self.logger.info(f"✅ Google Play Store scraping complete!")
            self.logger.info(f"   📊 Total reviews fetched: {len(all_reviews)}")
            
        except Exception as e:
            self.logger.error(f"❌ Error fetching Play Store reviews: {e}")
            raise
            
        return all_reviews


class AppStoreScraper(BaseReviewScraper):
    """Apple App Store review scraper"""
    
    def process(self, data: Dict[str, str]) -> List[ReviewData]:
        """Process wrapper for scrape_reviews"""
        return self.scrape_reviews(
            data["app_id"], 
            data["start_date"], 
            country=data.get("country", "us")
        )
    
    def scrape_reviews(self, app_id: str, start_date: str, country: str = "us", **kwargs) -> List[ReviewData]:
        """Scrape reviews from Apple App Store"""
        self.logger.info(f"🔄 Starting Apple App Store scraping...")
        self.logger.info(f"   🍎 App ID: {app_id}")
        self.logger.info(f"   🌍 Country: {country}")
        self.logger.info(f"   📅 Start Date: {start_date}")
        
        url = f"https://itunes.apple.com/{country}/rss/customerreviews/id={app_id}/sortBy=mostRecent/json"
        
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            data = response.json()
            
        except requests.exceptions.RequestException as e:
            self.logger.error(f"❌ Network error fetching App Store reviews: {e}")
            raise
        except ValueError as e:
            self.logger.error(f"❌ JSON parsing error: {e}")
            raise
        
        reviews = []
        target_date = datetime.datetime.strptime(start_date, "%Y-%m-%d").date()
        
        entries = data.get("feed", {}).get("entry", [])
        review_entries = entries[1:] if len(entries) > 1 else []
        
        for i, entry in enumerate(review_entries):
            try:
                review_date = datetime.datetime.strptime(
                    entry["updated"]["label"], "%Y-%m-%dT%H:%M:%S-07:00"
                ).date()
                
                if review_date >= target_date:
                    review = ReviewData(
                        user=entry["author"]["name"]["label"],
                        rating=entry["im:rating"]["label"],
                        date=review_date,
                        content=entry["content"]["label"],
                        source="appstore"
                    )
                    reviews.append(review)
                    
            except (KeyError, ValueError) as e:
                self.logger.debug(f"   ⚠️  Skipping entry #{i+1} due to parsing error: {e}")
                continue
        
        self.logger.info(f"✅ Apple App Store scraping complete!")
        self.logger.info(f"   📊 Total reviews fetched: {len(reviews)}")
        
        return reviews


class CSVSaver(BaseProcessor):
    """Saves reviews to CSV format"""
    
    def process(self, data: Tuple[List[ReviewData], str, bool]) -> str:
        """Save reviews to CSV"""
        reviews, filename, expanded = data
        return self.save_to_csv(reviews, filename, expanded)
    
    def save_to_csv(self, reviews: List[ReviewData], filename: str = None, expanded: bool = True) -> str:
        """Save reviews to CSV with enhanced logging"""
        if not reviews:
            self.logger.warning("⚠️  No reviews to save!")
            return None
            
        if filename is None:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(self.config.save_path, f"reviews_{timestamp}.csv")
        
        self.logger.info(f"💾 Saving reviews to CSV...")
        self.logger.info(f"   📁 File: {filename}")
        self.logger.info(f"   📊 Total reviews: {len(reviews)}")
        
        try:
            # Convert ReviewData objects to dictionaries
            review_dicts = [review.to_dict() for review in reviews]
            df = pd.DataFrame(review_dicts)
            df["month"] = pd.to_datetime(df["date"]).dt.strftime("%B")
            
            # Log statistics
            date_range = f"{df['date'].min()} to {df['date'].max()}"
            unique_dates = df['date'].nunique()
            avg_rating = df['rating'].astype(float).mean()
            
            self.logger.info(f"   📅 Date range: {date_range}")
            self.logger.info(f"   📆 Unique dates: {unique_dates}")
            self.logger.info(f"   ⭐ Average rating: {avg_rating:.2f}")
            
            if expanded:
                pivot = df.pivot_table(
                    index=["date", df.index],
                    columns="month",
                    values="content",
                    aggfunc="first"
                )
            else:
                pivot = df.pivot_table(
                    index="date",
                    columns="month",
                    values="content",
                    aggfunc=lambda x: " || ".join(x)
                )
            
            pivot.to_csv(filename)
            self.logger.info(f"✅ Reviews saved successfully to {filename}")
            
        except Exception as e:
            self.logger.error(f"❌ Failed to save reviews: {e}")
            raise
            
        return filename


class EmbeddingGenerator(BaseProcessor):
    """Generates vector embeddings for reviews"""
    
    def __init__(self, config: PipelineConfig, logger: Logger):
        super().__init__(config, logger)
        self.model = None
        self.embedding_dim = None
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the embedding model"""
        self.logger.info(f"🤖 Initializing embedding model: {self.config.model_name}")
        try:
            self.model = SentenceTransformer(self.config.model_name)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            self.logger.info(f"✅ Model loaded successfully! Embedding dimension: {self.embedding_dim}")
        except Exception as e:
            self.logger.error(f"❌ Failed to load embedding model: {e}")
            raise
    
    def process(self, reviews: List[ReviewData]) -> Tuple[pd.DataFrame, np.ndarray]:
        """Generate embeddings for reviews"""
        return self.create_embeddings(reviews)
    
    def create_embeddings(self, reviews: List[ReviewData]) -> Tuple[pd.DataFrame, np.ndarray]:
        """Create embeddings grouped by date"""
        if not reviews:
            self.logger.warning("⚠️  No reviews to process for embeddings!")
            return pd.DataFrame(), np.array([])
        
        self.logger.info(f"🔮 Starting embedding creation process...")
        self.logger.info(f"   📊 Total reviews: {len(reviews)}")
        self.logger.info(f"   📦 Batch size: {self.config.batch_size}")
        self.logger.info(f"   📏 Embedding dimensions: {self.embedding_dim}")
        
        # Convert to DataFrame
        review_dicts = [review.to_dict() for review in reviews]
        df = pd.DataFrame(review_dicts)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')
        
        # Group by date
        grouped_by_date = df.groupby(df['date'].dt.date)
        total_dates = len(grouped_by_date)
        
        self.logger.info(f"   📅 Processing {total_dates} unique dates...")
        
        all_embeddings = []
        embedding_indices = []
        current_idx = 0
        
        for date_idx, (date, group) in enumerate(grouped_by_date, 1):
            self.logger.info(f"   📅 [{date_idx}/{total_dates}] Processing {date}: {len(group)} reviews")
            
            review_texts = group['content'].fillna('').tolist()
            non_empty_texts = [text for text in review_texts if text.strip()]
            
            if not non_empty_texts:
                self.logger.warning(f"   ⚠️  No valid review content for {date}, skipping embeddings...")
                embedding_indices.extend([-1] * len(review_texts))
                continue
            
            try:
                batch_embeddings = self._create_embeddings_batch(non_empty_texts)
                
                if batch_embeddings.size > 0:
                    all_embeddings.append(batch_embeddings)
                    
                    # Create mapping for empty vs non-empty texts
                    batch_indices = []
                    non_empty_idx = 0
                    
                    for text in review_texts:
                        if text.strip():
                            batch_indices.append(current_idx + non_empty_idx)
                            non_empty_idx += 1
                        else:
                            batch_indices.append(-1)
                    
                    embedding_indices.extend(batch_indices)
                    current_idx += len(non_empty_texts)
                    
                    self.logger.debug(f"   ✅ Created {len(batch_embeddings)} embeddings for {date}")
                else:
                    embedding_indices.extend([-1] * len(review_texts))
                    
            except Exception as e:
                self.logger.error(f"   ❌ Failed to create embeddings for {date}: {e}")
                embedding_indices.extend([-1] * len(review_texts))
                continue
        
        # Combine all embeddings
        if all_embeddings:
            embeddings_array = np.vstack(all_embeddings)
            self.logger.info(f"✅ Embedding creation completed!")
            self.logger.info(f"   📊 Total embeddings created: {len(embeddings_array)}")
            self.logger.info(f"   📏 Final embedding shape: {embeddings_array.shape}")
        else:
            embeddings_array = np.array([])
            self.logger.warning("⚠️  No embeddings were created!")
        
        df['embedding_idx'] = embedding_indices
        return df, embeddings_array
    
    def _create_embeddings_batch(self, texts: List[str]) -> np.ndarray:
        """Create embeddings for a batch of texts"""
        if not texts:
            return np.array([])
        
        self.logger.debug(f"   🔮 Creating embeddings for {len(texts)} texts...")
        start_time = time.time()
        
        try:
            embeddings = self.model.encode(
                texts, 
                batch_size=self.config.batch_size, 
                show_progress_bar=False,
                convert_to_numpy=True
            )
            
            elapsed_time = time.time() - start_time
            self.logger.debug(f"   ⏱️  Embeddings created in {elapsed_time:.2f}s")
            
            return embeddings
            
        except Exception as e:
            self.logger.error(f"❌ Failed to create embeddings: {e}")
            raise


class DataSaver(BaseProcessor):
    """Saves processed data and embeddings"""
    
    def process(self, data: Tuple[pd.DataFrame, np.ndarray, str]) -> Tuple[str, str]:
        """Save processed data and embeddings"""
        df, embeddings, base_filename = data
        return self.save_data(df, embeddings, base_filename)
    
    def save_data(self, df: pd.DataFrame, embeddings: np.ndarray, base_filename: str = None) -> Tuple[str, str]:
        """Save processed reviews and embeddings to files"""
        
        if base_filename is None:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            base_filename = f"processed_{timestamp}"
        
        csv_filename = os.path.join(self.config.save_path, f"{base_filename}.csv")
        embeddings_filename = os.path.join(self.config.save_path, f"{base_filename}_embeddings.pkl")
        
        self.logger.info(f"💾 Saving processed data and embeddings...")
        
        try:
            # Save CSV with metadata
            df.to_csv(csv_filename, index=False)
            self.logger.info(f"   ✅ Metadata saved: {csv_filename}")
            
            # Save embeddings as pickle file
            embedding_data = {
                'embeddings': embeddings,
                'model_name': self.config.model_name,
                'embedding_dimension': embeddings.shape[1] if len(embeddings.shape) > 1 else 0,
                'shape': embeddings.shape,
                'created_at': datetime.datetime.now().isoformat(),
                'total_reviews': len(df),
                'reviews_with_embeddings': len(embeddings) if len(embeddings) > 0 else 0
            }
            
            with open(embeddings_filename, 'wb') as f:
                pickle.dump(embedding_data, f)
            
            self.logger.info(f"   ✅ Embeddings saved: {embeddings_filename}")
            if os.path.exists(embeddings_filename):
                self.logger.info(f"   📊 Embedding file size: {os.path.getsize(embeddings_filename) / 1024 / 1024:.2f} MB")
            
        except Exception as e:
            self.logger.error(f"❌ Failed to save processed data: {e}")
            raise
        
        return csv_filename, embeddings_filename


class ReviewPipeline:
    """Main pipeline orchestrator"""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.logger = Logger("ReviewPipeline", config)
        
        # Initialize processors
        self.app_parser = AppLinkParser(config, self.logger)
        self.playstore_scraper = PlayStoreScraper(config, self.logger)
        self.appstore_scraper = AppStoreScraper(config, self.logger)
        self.csv_saver = CSVSaver(config, self.logger)
        self.embedding_generator = EmbeddingGenerator(config, self.logger)
        self.data_saver = DataSaver(config, self.logger)
        
        # Register scrapers
        self.scrapers = {
            "google": self.playstore_scraper,
            "apple": self.appstore_scraper
        }
    
    def add_processor(self, name: str, processor: BaseProcessor):
        """Add a custom processor to the pipeline"""
        setattr(self, name, processor)
        self.logger.info(f"➕ Added custom processor: {name}")
    
    def add_scraper(self, store_type: str, scraper: BaseReviewScraper):
        """Add a custom scraper for a specific store type"""
        self.scrapers[store_type] = scraper
        self.logger.info(f"➕ Added custom scraper for: {store_type}")
    
    def get_reviews(self, app_link: str, start_date: str) -> List[ReviewData]:
        """Get reviews from app store"""
        self.logger.info(f"🚀 Starting review collection process...")
        self.logger.info(f"   🔗 App Link: {app_link}")
        self.logger.info(f"   📅 Start Date: {start_date}")
        
        # Parse app link
        store, app_id = self.app_parser.process(app_link)
        
        if not store or not app_id:
            error_msg = "Invalid app link format"
            self.logger.error(f"❌ {error_msg}")
            raise ValueError(error_msg)
        
        if store not in self.scrapers:
            error_msg = f"No scraper available for store type: {store}"
            self.logger.error(f"❌ {error_msg}")
            raise ValueError(error_msg)
        
        # Get scraper and fetch reviews
        scraper = self.scrapers[store]
        scraper_data = {"app_id": app_id, "start_date": start_date}
        
        reviews = scraper.process(scraper_data)
        self.logger.info(f"🎉 Review collection completed successfully!")
        
        return reviews
    
    def run_full_pipeline(self, app_link: str, start_date: str) -> Tuple[str, str, str]:
        """Run the complete pipeline"""
        
        pipeline_start_time = time.time()
        self.logger.info("="*80)
        self.logger.info("🚀 STARTING FULL REVIEW PIPELINE")
        self.logger.info("="*80)
        
        try:
            # Step 1: Fetch reviews
            self.logger.info("📋 STEP 1: Fetching reviews...")
            reviews = self.get_reviews(app_link, start_date)
            
            if not reviews:
                self.logger.error("❌ No reviews fetched, stopping pipeline")
                return None, None, None
            
            # Step 2: Save raw reviews
            self.logger.info("📋 STEP 2: Saving raw reviews...")
            raw_csv = self.csv_saver.process((reviews, None, True))
            
            # Step 3: Generate embeddings
            self.logger.info("📋 STEP 3: Creating embeddings...")
            df, embeddings = self.embedding_generator.process(reviews)
            
            # Step 4: Save processed data
            self.logger.info("📋 STEP 4: Saving processed data and embeddings...")
            processed_csv, embeddings_file = self.data_saver.process((df, embeddings, None))
            
            self.logger.info("📋 STEP 5: Analyzing trends and creating clusters...")
            trend_clusterer = TrendClusteringProcessor(self.config, self.logger)
            trends_file, cluster_names_file, detailed_file = trend_clusterer.process(
            processed_csv, embeddings_file)
            
            # Pipeline completion
            total_time = time.time() - pipeline_start_time
        
            self.logger.info("="*80)
            self.logger.info("🎉 COMPLETE PIPELINE FINISHED SUCCESSFULLY!")
            self.logger.info(f"   ⏱️  Total time: {total_time:.2f} seconds")
            self.logger.info(f"   📊 Reviews processed: {len(reviews)}")
            self.logger.info(f"   🔍 Trends identified: 30")
            self.logger.info("="*80)
            self.logger.info("📁 FILES CREATED:")
            self.logger.info(f"   📄 Raw CSV: {raw_csv}")
            self.logger.info(f"   📄 Processed CSV: {processed_csv}")
            self.logger.info(f"   📄 Embeddings: {embeddings_file}")
            self.logger.info(f"   📈 Monthly trends: {trends_file}")
            self.logger.info(f"   🏷️  Cluster names: {cluster_names_file}")
            self.logger.info(f"   📋 Detailed analysis: {detailed_file}")
            self.logger.info("="*80)
            
            return raw_csv, processed_csv, embeddings_file, trends_file, cluster_names_file, detailed_file
                
        except Exception as e:
            self.logger.error("="*80)
            self.logger.error(f"❌ PIPELINE FAILED: {e}")
            self.logger.error("="*80)
            raise


# Example custom processors for extensibility
class SentimentAnalyzer(BaseProcessor):
    """Example custom processor for sentiment analysis"""
    
    def process(self, reviews: List[ReviewData]) -> List[ReviewData]:
        """Add sentiment analysis to reviews (placeholder implementation)"""
        self.logger.info(f"🎭 Running sentiment analysis on {len(reviews)} reviews...")
        
        # Placeholder - you would implement actual sentiment analysis here
        for review in reviews:
            # Example: Add sentiment as a new attribute (you'd need to modify ReviewData)
            pass
        
        self.logger.info(f"✅ Sentiment analysis completed!")
        return reviews


class TextCleaner(BaseProcessor):
    """Example custom processor for text cleaning"""
    
    def process(self, reviews: List[ReviewData]) -> List[ReviewData]:
        """Clean review text content"""
        self.logger.info(f"🧹 Cleaning text for {len(reviews)} reviews...")
        
        cleaned_reviews = []
        for review in reviews:
            # Clean the content
            cleaned_content = self._clean_text(review.content)
            
            # Create new ReviewData with cleaned content
            cleaned_review = ReviewData(
                user=review.user,
                rating=review.rating,
                date=review.date,
                content=cleaned_content,
                source=review.source
            )
            cleaned_reviews.append(cleaned_review)
        
        self.logger.info(f"✅ Text cleaning completed!")
        return cleaned_reviews
    
    def _clean_text(self, text: str) -> str:
        """Clean individual text"""
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Remove special characters (example)
        text = re.sub(r'[^\w\s]', ' ', text)
        
        # Convert to lowercase
        text = text.lower()
        
        return text.strip()


# Usage example with extensibility
def main():
    # Configuration
    config = PipelineConfig(
        save_path=r"C:\Users\shiva\projects\Review_trends",
        log_level="INFO",
        batch_size=16,
        model_name="all-MiniLM-L6-v2"
    )
    
    # Initialize pipeline
    pipeline = ReviewPipeline(config)
    
    # Example: Add custom processors
    text_cleaner = TextCleaner(config, pipeline.logger)
    sentiment_analyzer = SentimentAnalyzer(config, pipeline.logger)
    trend_clusterer = TrendClusteringProcessor(config, pipeline.logger)
    pipeline.add_processor("text_cleaner", text_cleaner)
    pipeline.add_processor("sentiment_analyzer", sentiment_analyzer)
    pipeline.add_processor("trend_clusterer", trend_clusterer)

    # Example usage
    examples = [
        {
            "name": "zomato",
            "url": "https://play.google.com/store/apps/details?id=com.netmarble.sololv&pcampaignid=merch_published_cluster_promotion_battlestar_browse_all_games&hl=en_US",
            "start_date": "2024-06-01"
        }
    ]
    
    # Process each app
    for example in examples:
        print(f"\n🎯 Processing: {example['name']}")
        try:
            # Run main pipeline
            raw_csv, processed_csv, embeddings_file = pipeline.run_full_pipeline(
                example["url"], 
                example["start_date"]
            )
            
            print(f"✅ Successfully processed {example['name']}")
            
            # Run clustering analysis
            print(f"\n🔍 Running trend clustering for: {example['name']}")
            trends_file, cluster_names_file, detailed_file = trend_clusterer.process(
                processed_csv, embeddings_file
            )
            
            print(f"✅ Successfully clustered trends for {example['name']}")
            print(f"📊 Results saved:")
            print(f"   - Monthly trends: {trends_file}")
            print(f"   - Cluster names: {cluster_names_file}")
            print(f"   - Detailed data: {detailed_file}")
            
        except Exception as e:
            print(f"❌ Failed to process {example['name']}: {e}")
            continue


if __name__ == "__main__":
    main()