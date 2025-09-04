"""
30-Day Trend Report Generator
Generates a table with topics as rows and dates as columns showing frequency trends
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from collections import Counter
from datetime import datetime, timedelta
import os
import logging
import argparse
from typing import Tuple, List, Dict
import time

class TrendReportGenerator:
    """Generate 30-day trend reports with topics as rows and dates as columns"""
    
    def __init__(self, save_path: str, n_clusters: int = 20, target_date: str = None):
        self.save_path = save_path
        self.n_clusters = n_clusters
        self.scaler = StandardScaler()
        
        # Set target date (T) - default to today
        if target_date:
            self.target_date = pd.to_datetime(target_date)
        else:
            self.target_date = pd.Timestamp.now()
            
        # Calculate date range (T-30 to T)
        self.start_date = self.target_date - timedelta(days=30)
        
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
    
    def load_data(self, processed_csv: str, embeddings_file: str) -> Tuple[pd.DataFrame, np.ndarray]:
        """Load processed data and embeddings"""
        try:
            # Load processed CSV
            df = pd.read_csv(processed_csv)
            self.logger.info(f"📊 Loaded {len(df)} reviews from {processed_csv}")
            
            # Load embeddings
            with open(embeddings_file, 'rb') as f:
                embeddings_data = pickle.load(f)
            
            # Handle different embedding formats
            if isinstance(embeddings_data, dict):
                self.logger.info("📊 Embeddings loaded as dictionary, extracting array...")
                
                # Common dictionary keys that might contain embeddings
                possible_keys = ['embeddings', 'vectors', 'data', 'embedding_vectors']
                embeddings = None
                
                for key in possible_keys:
                    if key in embeddings_data:
                        embeddings = embeddings_data[key]
                        self.logger.info(f"📊 Found embeddings under key: '{key}'")
                        break
                
                # If no standard key found, try the first array-like value
                if embeddings is None:
                    for key, value in embeddings_data.items():
                        if isinstance(value, (list, np.ndarray)):
                            embeddings = value
                            self.logger.info(f"📊 Using embeddings from key: '{key}'")
                            break
                
                # If still no embeddings found, list available keys
                if embeddings is None:
                    available_keys = list(embeddings_data.keys())
                    self.logger.error(f"❌ Could not find embeddings in dictionary. Available keys: {available_keys}")
                    raise ValueError(f"Could not find embeddings array in dictionary. Available keys: {available_keys}")
                
            elif isinstance(embeddings_data, (list, np.ndarray)):
                embeddings = embeddings_data
                self.logger.info("📊 Embeddings loaded as array directly")
            else:
                raise ValueError(f"Unexpected embeddings format: {type(embeddings_data)}")
            
            # Convert to numpy array if needed
            if not isinstance(embeddings, np.ndarray):
                embeddings = np.array(embeddings)
            
            self.logger.info(f"📊 Loaded embeddings with shape: {embeddings.shape}")
            
            # Validate embeddings shape
            if len(embeddings.shape) != 2:
                raise ValueError(f"Embeddings should be 2D array, got shape: {embeddings.shape}")
            
            # Check if number of embeddings matches number of reviews
            if embeddings.shape[0] != len(df):
                self.logger.warning(f"⚠️  Mismatch: {len(df)} reviews but {embeddings.shape[0]} embeddings")
                # Take minimum to avoid index errors
                min_length = min(len(df), embeddings.shape[0])
                df = df.iloc[:min_length]
                embeddings = embeddings[:min_length]
                self.logger.info(f"📊 Truncated to {min_length} matching samples")
            
            return df, embeddings
            
        except Exception as e:
            self.logger.error(f"❌ Error loading data: {e}")
            raise
    
    def create_clusters(self, embeddings: np.ndarray) -> Tuple[np.ndarray, KMeans]:
        """Create clusters from embeddings using KMeans"""
        try:
            # Validate embeddings and adjust cluster count if needed
            if embeddings.shape[0] < self.n_clusters:
                self.logger.warning(f"⚠️  Only {embeddings.shape[0]} samples but {self.n_clusters} clusters requested")
                self.n_clusters = min(self.n_clusters, embeddings.shape[0])
                self.logger.info(f"🔍 Adjusted to {self.n_clusters} clusters")
            
            self.logger.info(f"🔍 Creating {self.n_clusters} topic clusters...")
            
            # Standardize embeddings
            embeddings_scaled = self.scaler.fit_transform(embeddings)
            
            # Apply KMeans clustering
            kmeans = KMeans(
                n_clusters=self.n_clusters,
                random_state=42,
                n_init=10,
                max_iter=300,
                verbose=0
            )
            
            cluster_labels = kmeans.fit_predict(embeddings_scaled)
            
            # Log cluster distribution
            unique, counts = np.unique(cluster_labels, return_counts=True)
            self.logger.info(f"✅ Created {len(unique)} topic clusters")
            self.logger.info(f"📊 Cluster sizes - Min: {counts.min()}, Max: {counts.max()}, Avg: {counts.mean():.1f}")
            
            return cluster_labels, kmeans
            
        except Exception as e:
            self.logger.error(f"❌ Error creating clusters: {e}")
            raise
    
    def generate_topic_names(self, df: pd.DataFrame, cluster_labels: np.ndarray) -> Dict[int, str]:
        """Generate meaningful topic names based on content analysis"""
        try:
            self.logger.info("📝 Generating topic names based on content analysis...")
            
            topic_names = {}
            
            # Enhanced stopwords including app-specific terms
            stopwords = {
                'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 
                'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 
                'did', 'will', 'would', 'could', 'should', 'may', 'might', 'a', 'an', 'this', 
                'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 
                'him', 'her', 'us', 'them', 'my', 'your', 'his', 'its', 'our', 'their', 'app', 
                'good', 'bad', 'very', 'really', 'great', 'nice', 'awesome', 'terrible', 'horrible',
                'love', 'like', 'hate', 'best', 'worst', 'amazing', 'perfect', 'excellent', 'poor',
                'get', 'got', 'getting', 'take', 'took', 'taking', 'make', 'made', 'making',
                'one', 'two', 'three', 'first', 'last', 'now', 'then', 'here', 'there', 'when',
                'where', 'why', 'how', 'what', 'who', 'which', 'can', 'cant', 'cannot', 'also',
                'much', 'many', 'more', 'most', 'some', 'any', 'all', 'every', 'each', 'other'
            }
            
            for cluster_id in range(self.n_clusters):
                # Get reviews for this cluster
                cluster_mask = cluster_labels == cluster_id
                cluster_reviews = df[cluster_mask]['content'].fillna('').astype(str)
                cluster_size = len(cluster_reviews)
                
                if cluster_size == 0:
                    topic_names[cluster_id] = f"Topic_{cluster_id + 1}_Empty"
                    continue
                
                # Extract and analyze words with better preprocessing
                all_words = []
                for review in cluster_reviews:
                    # More thorough text cleaning
                    text = review.lower()
                    # Remove punctuation and split
                    import re
                    text = re.sub(r'[^\w\s]', ' ', text)
                    words = text.split()
                    
                    # Filter words: length > 2, alphabetic, not stopwords
                    filtered_words = [
                        w for w in words 
                        if len(w) > 2 and w.isalpha() and w not in stopwords
                    ]
                    all_words.extend(filtered_words)
                
                # Generate topic name based on most relevant words
                if all_words:
                    word_counts = Counter(all_words)
                    # Get top 3 words but be more selective
                    top_words = []
                    for word, count in word_counts.most_common(10):  # Check top 10
                        if len(top_words) < 2 and count >= 2:  # At least 2 occurrences
                            top_words.append(word)
                    
                    # Create meaningful topic name
                    if len(top_words) >= 2:
                        topic_names[cluster_id] = f"{top_words[0].title()}_{top_words[1].title()}_Issues"
                    elif len(top_words) == 1:
                        topic_names[cluster_id] = f"{top_words[0].title()}_Related_Topic"
                    else:
                        # Use most common word even if count is low
                        most_common = word_counts.most_common(1)[0][0]
                        topic_names[cluster_id] = f"{most_common.title()}_Topic"
                else:
                    topic_names[cluster_id] = f"General_Topic_{cluster_id + 1}"
                
                self.logger.debug(f"Cluster {cluster_id}: {cluster_size} reviews -> {topic_names[cluster_id]}")
            
            self.logger.info("✅ Generated topic names")
            return topic_names
            
        except Exception as e:
            self.logger.error(f"❌ Error generating topic names: {e}")
            raise
    
    def create_30day_trend_table(self, df: pd.DataFrame, cluster_labels: np.ndarray, 
                                topic_names: Dict[int, str]) -> pd.DataFrame:
        """Create the 30-day trend table with topics as rows and dates as columns"""
        try:
            self.logger.info(f"📊 Creating 30-day trend table from {self.start_date.date()} to {self.target_date.date()}")
            
            # Add cluster information to dataframe
            df_analysis = df.copy()
            df_analysis['cluster_id'] = cluster_labels
            df_analysis['topic'] = df_analysis['cluster_id'].map(topic_names)
            
            # Parse dates and filter to date range
            df_analysis['date'] = pd.to_datetime(df_analysis['date'], errors='coerce')
            df_analysis = df_analysis.dropna(subset=['date'])
            
            # Filter to 30-day window
            mask = (df_analysis['date'] >= self.start_date) & (df_analysis['date'] <= self.target_date)
            df_filtered = df_analysis[mask].copy()
            
            self.logger.info(f"📊 Filtered to {len(df_filtered)} reviews in date range")
            
            if len(df_filtered) == 0:
                self.logger.warning("⚠️  No reviews found in the specified date range")
                # Create empty table structure
                date_range = pd.date_range(start=self.start_date, end=self.target_date, freq='D')
                date_cols = [d.strftime('%b %d') for d in date_range]
                empty_data = {col: [0] * len(topic_names) for col in date_cols}
                empty_data['Topic'] = list(topic_names.values())
                return pd.DataFrame(empty_data)
            
            # Create date column in the desired format
            df_filtered['date_str'] = df_filtered['date'].dt.strftime('%b %d')
            
            # Count topic occurrences by date
            daily_counts = df_filtered.groupby(['topic', 'date_str']).size().reset_index(name='count')
            
            # Create pivot table with topics as rows and dates as columns
            trend_table = daily_counts.pivot(index='topic', columns='date_str', values='count').fillna(0)
            
            # Ensure we have all dates in the range (fill missing dates with 0)
            date_range = pd.date_range(start=self.start_date, end=self.target_date, freq='D')
            all_dates = [d.strftime('%b %d') for d in date_range]
            
            # Add missing date columns with zeros
            for date_col in all_dates:
                if date_col not in trend_table.columns:
                    trend_table[date_col] = 0
            
            # Reorder columns chronologically
            trend_table = trend_table[all_dates]
            
            # Reset index to make topics a column
            trend_table = trend_table.reset_index()
            trend_table.rename(columns={'topic': 'Topic'}, inplace=True)
            
            # Convert all count columns to integers
            for col in all_dates:
                trend_table[col] = trend_table[col].astype(int)
            
            # Sort by total frequency (most active topics first)
            trend_table['Total'] = trend_table[all_dates].sum(axis=1)
            trend_table = trend_table.sort_values('Total', ascending=False).drop('Total', axis=1)
            
            self.logger.info(f"✅ Created trend table with {len(trend_table)} topics and {len(all_dates)} days")
            return trend_table
            
        except Exception as e:
            self.logger.error(f"❌ Error creating trend table: {e}")
            raise
    
    def save_report(self, trend_table: pd.DataFrame, processed_csv: str) -> str:
        """Save the trend report"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_name = os.path.splitext(os.path.basename(processed_csv))[0]
            
            # Create filename with date range
            start_str = self.start_date.strftime("%Y%m%d")
            end_str = self.target_date.strftime("%Y%m%d")
            report_file = os.path.join(
                self.save_path, 
                f"{base_name}_30day_trend_report_{start_str}_to_{end_str}_{timestamp}.csv"
            )
            
            # Save the report
            trend_table.to_csv(report_file, index=False)
            self.logger.info(f"💾 Trend report saved: {report_file}")
            
            return report_file
            
        except Exception as e:
            self.logger.error(f"❌ Error saving report: {e}")
            raise
    
    def generate_summary_stats(self, trend_table: pd.DataFrame) -> str:
        """Generate summary statistics for the report"""
        try:
            stats_lines = []
            stats_lines.append("="*80)
            stats_lines.append("📈 30-DAY TREND REPORT SUMMARY")
            stats_lines.append("="*80)
            
            # Date range info
            stats_lines.append(f"📅 Report Period: {self.start_date.strftime('%B %d, %Y')} to {self.target_date.strftime('%B %d, %Y')}")
            stats_lines.append(f"📊 Topics Analyzed: {len(trend_table)}")
            
            # Calculate totals
            date_columns = [col for col in trend_table.columns if col != 'Topic']
            total_reviews = trend_table[date_columns].sum().sum()
            stats_lines.append(f"📝 Total Reviews in Period: {total_reviews:,}")
            stats_lines.append(f"📊 Average Reviews per Day: {total_reviews/len(date_columns):.1f}")
            stats_lines.append("")
            
            # Top 5 most active topics
            topic_totals = trend_table.set_index('Topic')[date_columns].sum(axis=1).sort_values(ascending=False)
            stats_lines.append("🏆 TOP 5 MOST DISCUSSED TOPICS:")
            for i, (topic, count) in enumerate(topic_totals.head(5).items(), 1):
                percentage = (count / total_reviews) * 100 if total_reviews > 0 else 0
                stats_lines.append(f"   {i}. {topic}: {int(count):,} reviews ({percentage:.1f}%)")
            stats_lines.append("")
            
            # Daily activity summary
            daily_totals = trend_table[date_columns].sum()
            max_day = daily_totals.idxmax()
            min_day = daily_totals.idxmin()
            stats_lines.append("📅 DAILY ACTIVITY:")
            stats_lines.append(f"   📈 Most Active Day: {max_day} ({int(daily_totals[max_day])} reviews)")
            stats_lines.append(f"   📉 Least Active Day: {min_day} ({int(daily_totals[min_day])} reviews)")
            stats_lines.append("")
            
            stats_lines.append("="*80)
            
            return "\n".join(stats_lines)
            
        except Exception as e:
            self.logger.error(f"❌ Error generating summary: {e}")
            return "Error generating summary statistics"
    
    def generate_report(self, processed_csv: str, embeddings_file: str) -> str:
        """Main report generation method"""
        try:
            start_time = time.time()
            
            self.logger.info("="*80)
            self.logger.info("🚀 STARTING 30-DAY TREND REPORT GENERATION")
            self.logger.info("="*80)
            
            # Step 1: Load data
            self.logger.info("📋 STEP 1: Loading data...")
            df, embeddings = self.load_data(processed_csv, embeddings_file)
            
            # Step 2: Create topic clusters
            self.logger.info("📋 STEP 2: Creating topic clusters...")
            cluster_labels, kmeans_model = self.create_clusters(embeddings)
            
            # Step 3: Generate topic names
            self.logger.info("📋 STEP 3: Generating topic names...")
            topic_names = self.generate_topic_names(df, cluster_labels)
            
            # Step 4: Create 30-day trend table
            self.logger.info("📋 STEP 4: Creating 30-day trend table...")
            trend_table = self.create_30day_trend_table(df, cluster_labels, topic_names)
            
            # Step 5: Save report
            self.logger.info("📋 STEP 5: Saving report...")
            report_file = self.save_report(trend_table, processed_csv)
            
            # Step 6: Generate summary
            summary_stats = self.generate_summary_stats(trend_table)
            
            # Final summary
            process_time = time.time() - start_time
            
            self.logger.info("="*80)
            self.logger.info("🎉 30-DAY TREND REPORT COMPLETED!")
            self.logger.info(f"   ⏱️  Process time: {process_time:.2f} seconds")
            self.logger.info(f"   📊 Topics analyzed: {len(trend_table)}")
            self.logger.info(f"   📅 Days covered: {len([col for col in trend_table.columns if col != 'Topic'])}")
            self.logger.info(f"   📁 Report saved: {os.path.basename(report_file)}")
            self.logger.info("="*80)
            
            # Print summary and sample of the table
            print(summary_stats)
            print("\n📋 SAMPLE OF TREND TABLE:")
            print("="*80)
            
            # Show first few columns and rows
            sample_cols = ['Topic'] + [col for col in trend_table.columns if col != 'Topic'][:7]  # First 7 days
            print(trend_table[sample_cols].head(10).to_string(index=False))
            print("...")
            print(f"[Full table with {len(trend_table)} topics and {len([col for col in trend_table.columns if col != 'Topic'])} days saved to CSV]")
            
            return report_file
            
        except Exception as e:
            self.logger.error(f"❌ Report generation failed: {e}")
            raise

def main():
    """Main function for standalone report generation"""
    parser = argparse.ArgumentParser(description='Generate 30-day trend report from review data')
    parser.add_argument('processed_csv', help='Path to processed CSV file')
    parser.add_argument('embeddings_file', help='Path to embeddings pickle file')
    parser.add_argument('--save_path', default='.', help='Directory to save results')
    parser.add_argument('--n_clusters', type=int, default=20, help='Number of topic clusters')
    parser.add_argument('--target_date', help='Target date (T) in YYYY-MM-DD format (default: today)')
    
    args = parser.parse_args()
    
    # Verify input files exist
    if not os.path.exists(args.processed_csv):
        print(f"❌ Error: Processed CSV file not found: {args.processed_csv}")
        return
        
    if not os.path.exists(args.embeddings_file):
        print(f"❌ Error: Embeddings file not found: {args.embeddings_file}")
        return
    
    # Create save directory if it doesn't exist
    os.makedirs(args.save_path, exist_ok=True)
    
    # Run report generation
    try:
        generator = TrendReportGenerator(args.save_path, args.n_clusters, args.target_date)
        report_file = generator.generate_report(args.processed_csv, args.embeddings_file)
        
        print(f"\n✅ Report generated successfully!")
        print(f"📊 Report saved to: {report_file}")
        
    except Exception as e:
        print(f"❌ Report generation failed: {e}")
        import traceback
        traceback.print_exc()

def run_example_report():
    """Example function showing how to generate the 30-day trend report"""
    
    # Your actual file paths
    processed_csv = r"C:\Users\shiva\projects\Review_trends\processed_20250904_223249.csv"
    embeddings_file = r"C:\Users\shiva\projects\Review_trends\processed_20250904_223249_embeddings.pkl"
    save_path = r"C:\Users\shiva\projects\Review_trends"
    
    # Verify files exist before running
    if not os.path.exists(processed_csv):
        print(f"❌ Error: CSV file not found: {processed_csv}")
        return
        
    if not os.path.exists(embeddings_file):
        print(f"❌ Error: Embeddings file not found: {embeddings_file}")
        return
    
    print(f"✅ Files found - generating 30-day trend report...")
    print(f"   📄 CSV: {processed_csv}")
    print(f"   📄 PKL: {embeddings_file}")
    print(f"   📁 Save to: {save_path}")
    print()
    
    try:
        # Generate report (you can specify a target_date like "2024-09-04" or leave None for today)
        generator = TrendReportGenerator(save_path, n_clusters=20, target_date=None)
        report_file = generator.generate_report(processed_csv, embeddings_file)
        
        print(f"\n🎯 REPORT GENERATION COMPLETE!")
        print(f"📈 30-day trend report: {report_file}")
        
        # Load and display the report structure
        report_df = pd.read_csv(report_file)
        print(f"\n📋 Report Structure:")
        print(f"   Topics: {len(report_df)} rows")
        print(f"   Days: {len(report_df.columns) - 1} columns")
        print(f"   Format: Topics × Dates with frequency counts")
        
    except Exception as e:
        print(f"❌ Report generation failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # Run example report generation
    run_example_report()