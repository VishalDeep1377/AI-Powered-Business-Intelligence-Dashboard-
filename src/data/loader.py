"""
Data loading utilities with caching and optimization.
"""

import pandas as pd
import pickle
import os
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta
import hashlib

from ..config import config
from ..utils.logger import get_logger
from .ingestion import DataIngestion

logger = get_logger(__name__)


class DataLoader:
    """Optimized data loader with caching capabilities."""
    
    def __init__(self, cache_dir: str = "cache"):
        """Initialize the data loader."""
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.ingestion = DataIngestion()
        self.cache_ttl = config.data.cache_ttl_seconds
    
    def _get_cache_key(self, source: str, **kwargs) -> str:
        """Generate cache key for given parameters."""
        # Create a hash of the parameters
        params_str = f"{source}_{sorted(kwargs.items())}"
        return hashlib.md5(params_str.encode()).hexdigest()
    
    def _is_cache_valid(self, cache_file: Path) -> bool:
        """Check if cache file is still valid."""
        if not cache_file.exists():
            return False
        
        # Check if cache is within TTL
        cache_age = datetime.now().timestamp() - cache_file.stat().st_mtime
        return cache_age < self.cache_ttl
    
    def _load_from_cache(self, cache_file: Path) -> pd.DataFrame:
        """Load data from cache file."""
        try:
            with open(cache_file, 'rb') as f:
                data = pickle.load(f)
            logger.info(f"Loaded data from cache: {cache_file}")
            return data
        except Exception as e:
            logger.warning(f"Failed to load from cache: {e}")
            return None
    
    def _save_to_cache(self, df: pd.DataFrame, cache_file: Path) -> None:
        """Save data to cache file."""
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(df, f)
            logger.info(f"Saved data to cache: {cache_file}")
        except Exception as e:
            logger.warning(f"Failed to save to cache: {e}")
    
    def load_data(self, source: str = 'csv', use_cache: bool = True, **kwargs) -> pd.DataFrame:
        """Load data with optional caching."""
        # Generate cache key
        cache_key = self._get_cache_key(source, **kwargs)
        cache_file = self.cache_dir / f"{cache_key}.pkl"
        
        # Try to load from cache first
        if use_cache and self._is_cache_valid(cache_file):
            cached_data = self._load_from_cache(cache_file)
            if cached_data is not None:
                return cached_data
        
        # Load from source
        logger.info(f"Loading data from {source}")
        
        if source == 'csv':
            filepath = kwargs.get('filepath', config.data.sample_csv)
            df = self.ingestion.load_csv(filepath)
        elif source == 'api':
            endpoint = kwargs.get('endpoint', config.data.api_endpoint)
            params = kwargs.get('params', {})
            df = self.ingestion.load_from_api(endpoint, params)
        elif source == 'simulated':
            speed = kwargs.get('speed_multiplier', 1.0)
            df = self.ingestion.load_from_simulated_api(speed)
        else:
            raise ValueError(f"Unknown data source: {source}")
        
        # Apply filters if provided
        df = self._apply_filters(df, **kwargs)
        
        # Save to cache
        if use_cache:
            self._save_to_cache(df, cache_file)
        
        return df
    
    def _apply_filters(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Apply filters to the DataFrame."""
        # Date range filter
        if 'start_date' in kwargs:
            start_date = pd.to_datetime(kwargs['start_date'])
            df = df[df['timestamp'] >= start_date]
        
        if 'end_date' in kwargs:
            end_date = pd.to_datetime(kwargs['end_date'])
            df = df[df['timestamp'] <= end_date]
        
        # Product filter
        if 'product_ids' in kwargs and kwargs['product_ids']:
            df = df[df['product_id'].isin(kwargs['product_ids'])]
        
        # Region filter
        if 'regions' in kwargs and kwargs['regions']:
            df = df[df['region'].isin(kwargs['regions'])]
        
        # Category filter
        if 'categories' in kwargs and kwargs['categories']:
            df = df[df['category'].isin(kwargs['categories'])]
        
        # Channel filter
        if 'channels' in kwargs and kwargs['channels']:
            df = df[df['channel'].isin(kwargs['channels'])]
        
        return df
    
    def get_aggregated_data(self, df: pd.DataFrame, 
                           groupby: List[str] = None,
                           freq: str = 'D',
                           metrics: List[str] = None) -> pd.DataFrame:
        """Get aggregated data by specified dimensions."""
        if groupby is None:
            groupby = ['timestamp']
        
        if metrics is None:
            metrics = ['revenue', 'quantity', 'order_id']
        
        # Set timestamp as index for resampling
        df_indexed = df.set_index('timestamp')
        
        # Group by specified columns and resample
        if 'timestamp' in groupby:
            groupby_without_time = [col for col in groupby if col != 'timestamp']
            if groupby_without_time:
                agg_df = df_indexed.groupby(groupby_without_time).resample(freq).agg({
                    'revenue': 'sum',
                    'quantity': 'sum',
                    'order_id': 'count'
                }).reset_index()
            else:
                agg_df = df_indexed.resample(freq).agg({
                    'revenue': 'sum',
                    'quantity': 'sum',
                    'order_id': 'count'
                }).reset_index()
        else:
            agg_df = df.groupby(groupby).agg({
                'revenue': 'sum',
                'quantity': 'sum',
                'order_id': 'count'
            }).reset_index()
        
        # Rename columns
        agg_df = agg_df.rename(columns={'order_id': 'order_count'})
        
        return agg_df
    
    def get_time_series_data(self, df: pd.DataFrame, 
                            target_col: str = 'revenue',
                            freq: str = 'D') -> pd.DataFrame:
        """Get time series data for forecasting."""
        # Aggregate by timestamp
        ts_df = df.groupby('timestamp')[target_col].sum().reset_index()
        ts_df = ts_df.set_index('timestamp')
        
        # Resample to specified frequency
        ts_df = ts_df.resample(freq).sum()
        
        # Fill missing values
        ts_df = ts_df.fillna(0)
        
        return ts_df.reset_index()
    
    def get_product_performance(self, df: pd.DataFrame) -> pd.DataFrame:
        """Get product performance metrics."""
        product_metrics = df.groupby('product_id').agg({
            'revenue': ['sum', 'mean', 'count'],
            'quantity': 'sum',
            'price': 'mean',
            'promo': 'mean'
        }).round(2)
        
        # Flatten column names
        product_metrics.columns = ['total_revenue', 'avg_revenue', 'order_count', 
                                 'total_quantity', 'avg_price', 'promo_rate']
        
        # Add derived metrics
        product_metrics['avg_order_value'] = product_metrics['total_revenue'] / product_metrics['order_count']
        product_metrics['revenue_rank'] = product_metrics['total_revenue'].rank(ascending=False)
        
        return product_metrics.reset_index()
    
    def get_region_performance(self, df: pd.DataFrame) -> pd.DataFrame:
        """Get region performance metrics."""
        region_metrics = df.groupby('region').agg({
            'revenue': ['sum', 'mean', 'count'],
            'quantity': 'sum',
            'customer_id': 'nunique',
            'product_id': 'nunique'
        }).round(2)
        
        # Flatten column names
        region_metrics.columns = ['total_revenue', 'avg_revenue', 'order_count',
                                'total_quantity', 'unique_customers', 'unique_products']
        
        # Add derived metrics
        region_metrics['avg_order_value'] = region_metrics['total_revenue'] / region_metrics['order_count']
        region_metrics['revenue_rank'] = region_metrics['total_revenue'].rank(ascending=False)
        
        return region_metrics.reset_index()
    
    def clear_cache(self) -> None:
        """Clear all cached data."""
        for cache_file in self.cache_dir.glob("*.pkl"):
            cache_file.unlink()
        logger.info("Cache cleared")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Get information about cached data."""
        cache_files = list(self.cache_dir.glob("*.pkl"))
        
        info = {
            'cache_dir': str(self.cache_dir),
            'total_files': len(cache_files),
            'total_size_mb': sum(f.stat().st_size for f in cache_files) / (1024 * 1024),
            'files': []
        }
        
        for cache_file in cache_files:
            file_info = {
                'name': cache_file.name,
                'size_mb': cache_file.stat().st_size / (1024 * 1024),
                'modified': datetime.fromtimestamp(cache_file.stat().st_mtime).isoformat(),
                'age_hours': (datetime.now().timestamp() - cache_file.stat().st_mtime) / 3600
            }
            info['files'].append(file_info)
        
        return info


# Global data loader instance
data_loader = DataLoader()
