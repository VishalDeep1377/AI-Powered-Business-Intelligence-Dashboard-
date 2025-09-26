"""
Data cleaning and preprocessing utilities.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
from datetime import datetime

from ..utils.logger import get_logger

logger = get_logger(__name__)


class DataCleaner:
    """Handle data cleaning and preprocessing tasks."""
    
    def __init__(self):
        """Initialize the data cleaner."""
        self.cleaning_stats = {}
    
    def clean_data(self, df: pd.DataFrame, 
                   handle_missing: str = 'interpolate',
                   clip_outliers: bool = True,
                   outlier_method: str = 'iqr',
                   outlier_threshold: float = 3.0) -> pd.DataFrame:
        """Clean the input DataFrame."""
        logger.info(f"Starting data cleaning for {len(df)} records")
        
        # Make a copy to avoid modifying original
        df_clean = df.copy()
        
        # Store original stats
        self.cleaning_stats = {
            'original_records': len(df_clean),
            'missing_values': df_clean.isnull().sum().to_dict(),
            'outliers_removed': 0
        }
        
        # Handle missing values
        df_clean = self._handle_missing_values(df_clean, method=handle_missing)
        
        # Clip outliers
        if clip_outliers:
            df_clean = self._clip_outliers(df_clean, method=outlier_method, threshold=outlier_threshold)
        
        # Validate data types
        df_clean = self._validate_data_types(df_clean)
        
        # Remove duplicates
        df_clean = self._remove_duplicates(df_clean)
        
        logger.info(f"Data cleaning completed. Final records: {len(df_clean)}")
        return df_clean
    
    def _handle_missing_values(self, df: pd.DataFrame, method: str = 'interpolate') -> pd.DataFrame:
        """Handle missing values in the DataFrame."""
        missing_counts = df.isnull().sum()
        
        if missing_counts.sum() == 0:
            logger.info("No missing values found")
            return df
        
        logger.info(f"Found missing values: {missing_counts[missing_counts > 0].to_dict()}")
        
        for column in df.columns:
            if df[column].isnull().sum() > 0:
                if method == 'drop':
                    df = df.dropna(subset=[column])
                elif method == 'fill':
                    if df[column].dtype in ['int64', 'float64']:
                        df[column] = df[column].fillna(df[column].mean())
                    else:
                        df[column] = df[column].fillna(df[column].mode()[0] if not df[column].mode().empty else 'Unknown')
                elif method == 'interpolate':
                    if df[column].dtype in ['int64', 'float64']:
                        df[column] = df[column].interpolate(method='linear')
                    else:
                        df[column] = df[column].fillna(method='ffill').fillna(method='bfill')
        
        return df
    
    def _clip_outliers(self, df: pd.DataFrame, method: str = 'iqr', threshold: float = 3.0) -> pd.DataFrame:
        """Clip outliers in numeric columns."""
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        outliers_removed = 0
        
        for column in numeric_columns:
            if method == 'iqr':
                Q1 = df[column].quantile(0.25)
                Q3 = df[column].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = (df[column] < lower_bound) | (df[column] > upper_bound)
                outliers_removed += outliers.sum()
                
                df[column] = df[column].clip(lower=lower_bound, upper=upper_bound)
                
            elif method == 'zscore':
                z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
                outliers = z_scores > threshold
                outliers_removed += outliers.sum()
                
                df[column] = df[column].clip(
                    lower=df[column].mean() - threshold * df[column].std(),
                    upper=df[column].mean() + threshold * df[column].std()
                )
        
        self.cleaning_stats['outliers_removed'] = outliers_removed
        logger.info(f"Clipped {outliers_removed} outliers using {method} method")
        
        return df
    
    def _validate_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and convert data types."""
        # Ensure timestamp is datetime
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Ensure numeric columns are numeric
        numeric_columns = ['price', 'quantity', 'revenue', 'promo']
        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Ensure categorical columns are strings
        categorical_columns = ['order_id', 'customer_id', 'product_id', 'category', 'region', 'channel', 'currency']
        for col in categorical_columns:
            if col in df.columns:
                df[col] = df[col].astype(str)
        
        return df
    
    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate records."""
        initial_count = len(df)
        df = df.drop_duplicates()
        duplicates_removed = initial_count - len(df)
        
        if duplicates_removed > 0:
            logger.info(f"Removed {duplicates_removed} duplicate records")
        
        return df
    
    def get_cleaning_report(self) -> Dict[str, Any]:
        """Get a report of cleaning operations performed."""
        return self.cleaning_stats.copy()
    
    def validate_data_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Validate data quality and return quality metrics."""
        quality_report = {
            'total_records': len(df),
            'missing_values': df.isnull().sum().to_dict(),
            'duplicate_records': df.duplicated().sum(),
            'data_types': df.dtypes.to_dict(),
            'numeric_summary': {},
            'categorical_summary': {}
        }
        
        # Numeric columns summary
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            quality_report['numeric_summary'][col] = {
                'min': float(df[col].min()),
                'max': float(df[col].max()),
                'mean': float(df[col].mean()),
                'std': float(df[col].std()),
                'zeros': int((df[col] == 0).sum()),
                'negatives': int((df[col] < 0).sum())
            }
        
        # Categorical columns summary
        categorical_columns = df.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            quality_report['categorical_summary'][col] = {
                'unique_values': int(df[col].nunique()),
                'most_common': df[col].mode().iloc[0] if not df[col].mode().empty else None,
                'most_common_count': int(df[col].value_counts().iloc[0]) if not df[col].empty else 0
            }
        
        return quality_report


def clean_sales_data(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """Convenience function to clean sales data."""
    cleaner = DataCleaner()
    return cleaner.clean_data(df, **kwargs)


if __name__ == "__main__":
    # Example usage
    import pandas as pd
    
    # Create sample data with some issues
    data = {
        'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
        'revenue': np.random.normal(1000, 200, 100),
        'quantity': np.random.poisson(5, 100),
        'price': np.random.normal(50, 10, 100)
    }
    
    # Add some missing values and outliers
    data['revenue'][10:15] = np.nan
    data['revenue'][20] = 10000  # outlier
    
    df = pd.DataFrame(data)
    
    # Clean the data
    cleaner = DataCleaner()
    df_clean = cleaner.clean_data(df)
    
    # Get quality report
    quality_report = cleaner.validate_data_quality(df_clean)
    print("Data Quality Report:")
    for key, value in quality_report.items():
        print(f"  {key}: {value}")
