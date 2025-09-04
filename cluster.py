import pandas as pd
import numpy as np
import pickle
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from collections import Counter
from datetime import datetime, timedelta
import os
import logging
from typing import Tuple, List, Dict
import time

class TrendClusteringProcessor:
    """Processor for creating trend clusters from review embeddings with daily report format"""
    
    def __init__(self, config, logger):
        self.config = config
        self.logger = logger
        self.n_clusters = 30  # Fixed to 30 trends as requested
        self.scaler = StandardScaler()
        self.days_range = 90  # T to T-30 days
        
    def load_data(self, processed_csv: str, embeddings_file: str) -> Tuple[pd.DataFrame, np.ndarray]:
        """Load processed data and embeddings"""
        try:
            # Load processed CSV
            df = pd.read_csv(processed_csv)
            self.logger.info(f"Loaded {len(df)} reviews from processed CSV")
            
            # Load embeddings
            with open(embeddings_file, 'rb') as f:
                embeddings_data = pickle.load(f)
            
            # Handle different embedding formats
            if isinstance(embeddings_data, dict):
                self.logger.info("Embeddings loaded as dictionary, extracting array...")
                
                # Common dictionary keys that might contain embeddings
                possible_keys = ['embeddings', 'vectors', 'data', 'embedding_vectors']
                embeddings = None
                
                for key in possible_keys:
                    if key in embeddings_data:
                        embeddings = embeddings_data[key]
                        self.logger.info(f"Found embeddings under key: '{key}'")
                        break
                
                # If no standard key found, try the first array-like value
                if embeddings is None:
                    for key, value in embeddings_data.items():
                        if isinstance(value, (list, np.ndarray)):
                            embeddings = value
                            self.logger.info(f"Using embeddings from key: '{key}'")
                            break
                
                # If still no embeddings found, list available keys
                if embeddings is None:
                    available_keys = list(embeddings_data.keys())
                    self.logger.error(f"Could not find embeddings in dictionary. Available keys: {available_keys}")
                    raise ValueError(f"Could not find embeddings array in dictionary. Available keys: {available_keys}")
                
            elif isinstance(embeddings_data, (list, np.ndarray)):
                embeddings = embeddings_data
                self.logger.info("Embeddings loaded as array directly")
            else:
                raise ValueError(f"Unexpected embeddings format: {type(embeddings_data)}")
            
            # Convert to numpy array if needed
            if not isinstance(embeddings, np.ndarray):
                embeddings = np.array(embeddings)
            
            self.logger.info(f"Loaded embeddings with shape: {embeddings.shape}")
            
            # Validate embeddings shape
            if len(embeddings.shape) != 2:
                raise ValueError(f"Embeddings should be 2D array, got shape: {embeddings.shape}")
            
            # Check if number of embeddings matches number of reviews
            if embeddings.shape[0] != len(df):
                self.logger.warning(f"Mismatch: {len(df)} reviews but {embeddings.shape[0]} embeddings")
                # Take minimum to avoid index errors
                min_length = min(len(df), embeddings.shape[0])
                df = df.iloc[:min_length]
                embeddings = embeddings[:min_length]
                self.logger.info(f"Truncated to {min_length} matching samples")
            
            return df, embeddings
            
        except Exception as e:
            self.logger.error(f"Error loading data: {e}")
            raise
    
    def create_clusters(self, embeddings: np.ndarray) -> Tuple[np.ndarray, KMeans]:
        """Create clusters from embeddings using KMeans"""
        try:
            self.logger.info(f"Creating {self.n_clusters} clusters...")
            
            # Validate embeddings
            if embeddings.shape[0] < self.n_clusters:
                self.logger.warning(f"Only {embeddings.shape[0]} samples but {self.n_clusters} clusters requested")
                self.n_clusters = min(self.n_clusters, embeddings.shape[0])
                self.logger.info(f"Adjusted to {self.n_clusters} clusters")
            
            # Standardize embeddings
            embeddings_scaled = self.scaler.fit_transform(embeddings)
            
            # Apply KMeans clustering
            kmeans = KMeans(
                n_clusters=self.n_clusters,
                random_state=42,
                n_init=10,
                max_iter=300
            )
            
            cluster_labels = kmeans.fit_predict(embeddings_scaled)
            
            self.logger.info(f"Successfully created {self.n_clusters} clusters")
            return cluster_labels, kmeans
            
        except Exception as e:
            self.logger.error(f"Error creating clusters: {e}")
            raise
    
    def clean_review_for_topic(self, review: str) -> str:
        """Clean and format a review to be used as a topic name"""
        try:
            # Remove extra whitespace and newlines
            cleaned = ' '.join(str(review).split())
            
            # Truncate to reasonable length (e.g., first 100 characters)
            if len(cleaned) > 100:
                # Try to break at sentence end
                sentences = cleaned.split('. ')
                if len(sentences) > 1 and len(sentences[0]) <= 100:
                    cleaned = sentences[0]
                else:
                    # Truncate at word boundary
                    words = cleaned[:100].split()
                    if len(' '.join(words[:-1])) > 50:  # Ensure we don't cut too short
                        cleaned = ' '.join(words[:-1]) + '...'
                    else:
                        cleaned = cleaned[:100] + '...'
            
            # Remove special characters that might cause issues in filenames/reports
            cleaned = cleaned.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
            cleaned = ''.join(c for c in cleaned if c.isprintable())
            
            return cleaned.strip()
            
        except Exception as e:
            # Fallback to simple truncation
            return str(review)[:50] + "..." if len(str(review)) > 50 else str(review)
    
    def generate_topic_names(self, df: pd.DataFrame, cluster_labels: np.ndarray, 
                           embeddings: np.ndarray, kmeans_model: KMeans) -> Dict[int, str]:
        """Generate topic names using representative reviews from each cluster"""
        try:
            self.logger.info("Generating topic names using representative reviews...")
            
            topic_names = {}
            
            for cluster_id in range(self.n_clusters):
                # Get reviews for this cluster
                cluster_mask = cluster_labels == cluster_id
                cluster_reviews = df[cluster_mask]['content'].fillna('').astype(str)
                
                if len(cluster_reviews) == 0:
                    topic_names[cluster_id] = f"Empty_Cluster_{cluster_id + 1}"
                    continue
                
                # Get embeddings for this cluster
                cluster_embeddings = embeddings[cluster_mask]
                cluster_center = kmeans_model.cluster_centers_[cluster_id]
                
                # Calculate distances from each review to cluster center
                distances = []
                for embedding in cluster_embeddings:
                    # Use the same scaling as used in clustering
                    scaled_embedding = self.scaler.transform(embedding.reshape(1, -1))[0]
                    distance = np.linalg.norm(scaled_embedding - cluster_center)
                    distances.append(distance)
                
                # Find the review closest to centroid
                closest_idx = np.argmin(distances)
                representative_review = cluster_reviews.iloc[closest_idx]
                
                # Clean and truncate the review for use as topic name
                topic_name = self.clean_review_for_topic(representative_review)
                topic_names[cluster_id] = topic_name
                
                self.logger.info(f"Cluster {cluster_id}: '{topic_name[:50]}...' (from {len(cluster_reviews)} reviews)")
            
            self.logger.info("Generated topic names from representative reviews")
            return topic_names
            
        except Exception as e:
            self.logger.error(f"Error generating topic names: {e}")
            # Fallback to numbered topics
            return {i: f"Topic_{i+1}" for i in range(self.n_clusters)}
    
    def calculate_daily_trends(self, df: pd.DataFrame, cluster_labels: np.ndarray, 
                              topic_names: Dict[int, str], target_date: str = None) -> pd.DataFrame:
        """Calculate daily frequency of each topic for T to T-30 days format"""
        try:
            self.logger.info("Calculating daily trend frequencies...")
            
            # Add cluster labels to dataframe
            df_with_clusters = df.copy()
            df_with_clusters['cluster'] = cluster_labels
            df_with_clusters['topic'] = df_with_clusters['cluster'].map(topic_names)
            
            # Convert date column to datetime
            df_with_clusters['date'] = pd.to_datetime(df_with_clusters['date'])
            
            # Determine target date (T)
            if target_date:
                end_date = pd.to_datetime(target_date)
            else:
                end_date = df_with_clusters['date'].max()
            
            # Calculate start date (T-30)
            start_date = end_date - timedelta(days=self.days_range)
            
            self.logger.info(f"Analyzing trends from {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
            
            # Filter data for the date range
            date_mask = (df_with_clusters['date'] >= start_date) & (df_with_clusters['date'] <= end_date)
            df_filtered = df_with_clusters[date_mask].copy()
            
            if len(df_filtered) == 0:
                self.logger.warning("No data found in the specified date range")
                # Create empty report structure
                date_range = pd.date_range(start=start_date, end=end_date, freq='D')
                empty_report = pd.DataFrame(index=list(topic_names.values()))
                for date in date_range:
                    empty_report[date.strftime('%b %d')] = 0
                return empty_report.reset_index().rename(columns={'index': 'Topic'})
            
            # Create date range for all days in the period
            date_range = pd.date_range(start=start_date, end=end_date, freq='D')
            
            # Count occurrences by topic and date
            daily_counts = df_filtered.groupby(['topic', df_filtered['date'].dt.date]).size().reset_index(name='frequency')
            
            # Create pivot table with topics as rows and dates as columns
            pivot_table = daily_counts.pivot(index='topic', columns='date', values='frequency').fillna(0)
            
            # Ensure all dates in range are present as columns
            for date in date_range:
                date_key = date.date()
                if date_key not in pivot_table.columns:
                    pivot_table[date_key] = 0
            
            # Sort columns by date
            pivot_table = pivot_table.reindex(sorted(pivot_table.columns), axis=1)
            
            # Format column headers as "Mon DD" format
            formatted_columns = []
            for col in pivot_table.columns:
                if isinstance(col, pd.Timestamp):
                    formatted_columns.append(col.strftime('%b %d'))
                else:
                    # Handle date objects
                    date_obj = pd.to_datetime(col)
                    formatted_columns.append(date_obj.strftime('%b %d'))
            
            pivot_table.columns = formatted_columns
            
            # Reset index to make topic a column
            final_report = pivot_table.reset_index()
            final_report = final_report.rename(columns={'topic': 'Topic'})
            
            # Convert all frequency columns to integers
            for col in final_report.columns[1:]:  # Skip 'Topic' column
                final_report[col] = final_report[col].astype(int)
            
            self.logger.info(f"Generated daily trends report with {len(final_report)} topics across {len(date_range)} days")
            return final_report
            
        except Exception as e:
            self.logger.error(f"Error calculating daily trends: {e}")
            raise
    
    def save_daily_report(self, daily_report: pd.DataFrame, topic_names: Dict[int, str], 
                         df_with_clusters: pd.DataFrame) -> Tuple[str, str, str]:
        """Save daily trend report and supporting files"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Save daily trends report (main output)
            daily_report_file = os.path.join(self.config.save_path, f"daily_trends_report_{timestamp}.csv")
            daily_report.to_csv(daily_report_file, index=False)
            self.logger.info(f"Saved daily trends report: {daily_report_file}")
            
            # Save topic names mapping
            topic_names_file = os.path.join(self.config.save_path, f"topic_names_{timestamp}.csv")
            topic_df = pd.DataFrame(list(topic_names.items()), columns=['cluster_id', 'topic_name'])
            topic_df.to_csv(topic_names_file, index=False)
            self.logger.info(f"Saved topic names: {topic_names_file}")
            
            # Save detailed data with clusters
            detailed_file = os.path.join(self.config.save_path, f"reviews_with_topics_{timestamp}.csv")
            # Remove embedding_idx column if it exists to reduce file size
            save_columns = [col for col in df_with_clusters.columns if col != 'embedding_idx']
            df_with_clusters[save_columns].to_csv(detailed_file, index=False)
            self.logger.info(f"Saved detailed data with topics: {detailed_file}")
            
            return daily_report_file, topic_names_file, detailed_file
            
        except Exception as e:
            self.logger.error(f"Error saving results: {e}")
            raise
    
    def print_report_summary(self, daily_report: pd.DataFrame):
        """Print a summary of the daily trends report"""
        try:
            self.logger.info("\n" + "="*100)
            self.logger.info("DAILY TRENDS REPORT SUMMARY")
            self.logger.info("="*100)
            
            # Show first few rows of the report
            self.logger.info(f"Report structure: {len(daily_report)} topics × {len(daily_report.columns)-1} days")
            self.logger.info(f"Date range: {daily_report.columns[1]} to {daily_report.columns[-1]}")
            
            # Show top 5 most active topics
            daily_report['Total'] = daily_report.iloc[:, 1:].sum(axis=1)
            top_topics = daily_report.nlargest(5, 'Total')[['Topic', 'Total']]
            
            self.logger.info("\nTop 5 Most Active Topics:")
            for _, row in top_topics.iterrows():
                self.logger.info(f"   • {row['Topic'][:80]}{'...' if len(row['Topic']) > 80 else ''}: {row['Total']} occurrences")
            
            # Show sample of the report format
            self.logger.info(f"\nSample Report Format:")
            sample_report = daily_report.head(3).drop('Total', axis=1)
            # Truncate topic names for display
            sample_display = sample_report.copy()
            sample_display['Topic'] = sample_display['Topic'].apply(lambda x: x[:50] + '...' if len(x) > 50 else x)
            self.logger.info(sample_display.to_string(index=False))
            
            self.logger.info("="*100)
            
        except Exception as e:
            self.logger.error(f"Error printing report summary: {e}")
    
    def process(self, processed_csv: str, embeddings_file: str, target_date: str = None) -> Tuple[str, str, str]:
        """Main processing method for daily trends report"""
        try:
            process_start_time = time.time()
            
            # Load data
            df, embeddings = self.load_data(processed_csv, embeddings_file)
            
            # Create clusters
            cluster_labels, kmeans_model = self.create_clusters(embeddings)
            
            # Generate topic names using representative reviews from clusters
            topic_names = self.generate_topic_names(df, cluster_labels, embeddings, kmeans_model)
            
            # Add clusters to dataframe
            df_with_clusters = df.copy()
            df_with_clusters['cluster'] = cluster_labels
            df_with_clusters['topic'] = df_with_clusters['cluster'].map(topic_names)
            
            # Calculate daily trends in the required format
            daily_report = self.calculate_daily_trends(df, cluster_labels, topic_names, target_date)
            
            # Print report summary
            self.print_report_summary(daily_report)
            
            # Save results
            daily_report_file, topic_names_file, detailed_file = self.save_daily_report(
                daily_report, topic_names, df_with_clusters
            )
            
            # Log final summary
            process_time = time.time() - process_start_time
            self.logger.info("\n" + "="*80)
            self.logger.info("DAILY TRENDS ANALYSIS COMPLETED SUCCESSFULLY!")
            self.logger.info(f"   Process time: {process_time:.2f} seconds")
            self.logger.info(f"   Reviews analyzed: {len(df)}")
            self.logger.info(f"   Topics identified: {self.n_clusters}")
            self.logger.info(f"   Days in report: {self.days_range + 1}")
            self.logger.info(f"   Daily report: {daily_report_file}")
            self.logger.info(f"   Topic mapping: {topic_names_file}")
            self.logger.info(f"   Detailed data: {detailed_file}")
            self.logger.info("="*80)
            
            return daily_report_file, topic_names_file, detailed_file
            
        except Exception as e:
            self.logger.error(f"Daily trends analysis failed: {e}")
            raise