"""
Data ingestion module for loading sales data from various sources.
"""

import pandas as pd
import requests
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta
import json
from pathlib import Path

from ..config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class DataIngestion:
    """Handle data ingestion from various sources."""
    
    def __init__(self):
        """Initialize the data ingestion class."""
        self.required_columns = [
            'timestamp', 'order_id', 'customer_id', 'product_id', 'category',
            'price', 'quantity', 'revenue', 'region', 'channel', 'promo', 'currency'
        ]
    
    def load_csv(self, filepath: str, **kwargs) -> pd.DataFrame:
        """Load data from CSV file."""
        logger.info(f"Loading data from CSV: {filepath}")
        
        try:
            # Load CSV with proper datetime parsing
            df = pd.read_csv(
                filepath,
                parse_dates=['timestamp'],
                **kwargs
            )
            
            # Validate schema
            self._validate_schema(df)
            
            logger.info(f"Successfully loaded {len(df)} records from CSV")
            return df
            
        except FileNotFoundError:
            logger.error(f"CSV file not found: {filepath}")
            raise
        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            raise
    
    def load_from_api(self, endpoint: str, params: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        """Load data from API endpoint."""
        logger.info(f"Loading data from API: {endpoint}")
        
        try:
            response = requests.get(endpoint, params=params, timeout=30)
            response.raise_for_status()
            
            # Parse JSON response
            data = response.json()
            
            if isinstance(data, list):
                df = pd.DataFrame(data)
            elif isinstance(data, dict) and 'data' in data:
                df = pd.DataFrame(data['data'])
            else:
                raise ValueError("Unexpected API response format")
            
            # Convert timestamp if it's a string
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # Validate schema
            self._validate_schema(df)
            
            logger.info(f"Successfully loaded {len(df)} records from API")
            return df
            
        except requests.RequestException as e:
            logger.error(f"API request failed: {e}")
            raise
        except Exception as e:
            logger.error(f"Error loading from API: {e}")
            raise
    
    def load_from_simulated_api(self, speed_multiplier: float = 1.0) -> pd.DataFrame:
        """Load data from simulated API (for demo purposes)."""
        logger.info(f"Loading data from simulated API (speed: {speed_multiplier}x)")
        
        try:
            # This would connect to the simulated API
            # For now, we'll load from the sample CSV as a fallback
            sample_path = config.data.sample_csv
            
            if Path(sample_path).exists():
                df = self.load_csv(sample_path)
                logger.info("Using sample data as fallback for simulated API")
                return df
            else:
                raise FileNotFoundError("Sample data not found for simulated API")
                
        except Exception as e:
            logger.error(f"Error loading from simulated API: {e}")
            raise
    
    def _validate_schema(self, df: pd.DataFrame) -> None:
        """Validate that the DataFrame has the required schema."""
        missing_columns = set(self.required_columns) - set(df.columns)
        
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Check data types
        if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
            raise ValueError("Timestamp column must be datetime type")
        
        numeric_columns = ['price', 'quantity', 'revenue', 'promo']
        for col in numeric_columns:
            if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
                raise ValueError(f"Column '{col}' must be numeric type")
        
        logger.info("Schema validation passed")
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get summary statistics of the loaded data."""
        summary = {
            'total_records': len(df),
            'date_range': {
                'start': df['timestamp'].min().isoformat(),
                'end': df['timestamp'].max().isoformat()
            },
            'total_revenue': float(df['revenue'].sum()),
            'unique_products': df['product_id'].nunique(),
            'unique_customers': df['customer_id'].nunique(),
            'unique_regions': df['region'].nunique(),
            'channels': df['channel'].value_counts().to_dict(),
            'categories': df['category'].value_counts().to_dict(),
            'promo_percentage': float(df['promo'].mean() * 100),
            'average_order_value': float(df['revenue'].mean()),
        }
        
        return summary
    
    def filter_by_date_range(self, df: pd.DataFrame, 
                           start_date: Optional[datetime] = None,
                           end_date: Optional[datetime] = None) -> pd.DataFrame:
        """Filter DataFrame by date range."""
        if start_date is not None:
            df = df[df['timestamp'] >= start_date]
        
        if end_date is not None:
            df = df[df['timestamp'] <= end_date]
        
        logger.info(f"Filtered to {len(df)} records")
        return df
    
    def filter_by_products(self, df: pd.DataFrame, 
                          product_ids: Optional[List[str]] = None) -> pd.DataFrame:
        """Filter DataFrame by product IDs."""
        if product_ids is not None:
            df = df[df['product_id'].isin(product_ids)]
            logger.info(f"Filtered to {len(df)} records for {len(product_ids)} products")
        
        return df
    
    def filter_by_regions(self, df: pd.DataFrame, 
                         regions: Optional[List[str]] = None) -> pd.DataFrame:
        """Filter DataFrame by regions."""
        if regions is not None:
            df = df[df['region'].isin(regions)]
            logger.info(f"Filtered to {len(df)} records for {len(regions)} regions")
        
        return df
    
    def filter_by_categories(self, df: pd.DataFrame, 
                            categories: Optional[List[str]] = None) -> pd.DataFrame:
        """Filter DataFrame by categories."""
        if categories is not None:
            df = df[df['category'].isin(categories)]
            logger.info(f"Filtered to {len(df)} records for {len(categories)} categories")
        
        return df


def load_data(source: str = 'csv', **kwargs) -> pd.DataFrame:
    """Convenience function to load data from various sources."""
    ingestion = DataIngestion()
    
    if source == 'csv':
        filepath = kwargs.get('filepath', config.data.sample_csv)
        return ingestion.load_csv(filepath)
    
    elif source == 'api':
        endpoint = kwargs.get('endpoint', config.data.api_endpoint)
        params = kwargs.get('params', {})
        return ingestion.load_from_api(endpoint, params)
    
    elif source == 'simulated':
        speed = kwargs.get('speed_multiplier', 1.0)
        return ingestion.load_from_simulated_api(speed)
    
    else:
        raise ValueError(f"Unknown data source: {source}")


if __name__ == "__main__":
    # Example usage
    ingestion = DataIngestion()
    
    # Load sample data
    df = ingestion.load_csv('data/sample_sales.csv')
    
    # Get summary
    summary = ingestion.get_data_summary(df)
    print("Data Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
