"""
Feature engineering for time series and business metrics.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta

from ..utils.logger import get_logger

logger = get_logger(__name__)


class FeatureEngineer:
    """Handle feature engineering for time series and business data."""
    
    def __init__(self):
        """Initialize the feature engineer."""
        self.feature_stats = {}
    
    def create_time_features(self, df: pd.DataFrame, 
                           timestamp_col: str = 'timestamp') -> pd.DataFrame:
        """Create time-based features."""
        logger.info("Creating time-based features")
        
        df_features = df.copy()
        
        # Basic time features
        df_features['year'] = df_features[timestamp_col].dt.year
        df_features['month'] = df_features[timestamp_col].dt.month
        df_features['day'] = df_features[timestamp_col].dt.day
        df_features['day_of_week'] = df_features[timestamp_col].dt.dayofweek
        df_features['day_of_year'] = df_features[timestamp_col].dt.dayofyear
        df_features['week_of_year'] = df_features[timestamp_col].dt.isocalendar().week
        df_features['quarter'] = df_features[timestamp_col].dt.quarter
        
        # Weekend indicator
        df_features['is_weekend'] = (df_features['day_of_week'] >= 5).astype(int)
        
        # Holiday indicators (simplified)
        df_features['is_holiday'] = self._create_holiday_indicator(df_features[timestamp_col])
        
        # Season indicators
        df_features['season'] = df_features['month'].map({
            12: 'Winter', 1: 'Winter', 2: 'Winter',
            3: 'Spring', 4: 'Spring', 5: 'Spring',
            6: 'Summer', 7: 'Summer', 8: 'Summer',
            9: 'Fall', 10: 'Fall', 11: 'Fall'
        })
        
        # Cyclical encoding for time features
        df_features['month_sin'] = np.sin(2 * np.pi * df_features['month'] / 12)
        df_features['month_cos'] = np.cos(2 * np.pi * df_features['month'] / 12)
        df_features['day_sin'] = np.sin(2 * np.pi * df_features['day_of_week'] / 7)
        df_features['day_cos'] = np.cos(2 * np.pi * df_features['day_of_week'] / 7)
        
        logger.info("Time features created successfully")
        return df_features
    
    def create_lag_features(self, df: pd.DataFrame, 
                           target_col: str = 'revenue',
                           lags: List[int] = [1, 7, 14, 30]) -> pd.DataFrame:
        """Create lag features for time series."""
        logger.info(f"Creating lag features for {target_col}")
        
        df_features = df.copy()
        
        # Sort by timestamp to ensure proper lag calculation
        df_features = df_features.sort_values('timestamp')
        
        for lag in lags:
            df_features[f'{target_col}_lag_{lag}'] = df_features[target_col].shift(lag)
        
        # Lag differences
        for lag in lags:
            if lag > 1:
                df_features[f'{target_col}_lag_{lag}_diff'] = (
                    df_features[target_col] - df_features[f'{target_col}_lag_{lag}']
                )
        
        logger.info(f"Created {len(lags)} lag features")
        return df_features
    
    def create_rolling_features(self, df: pd.DataFrame,
                              target_col: str = 'revenue',
                              windows: List[int] = [7, 14, 30, 90]) -> pd.DataFrame:
        """Create rolling window features."""
        logger.info(f"Creating rolling features for {target_col}")
        
        df_features = df.copy()
        
        # Sort by timestamp
        df_features = df_features.sort_values('timestamp')
        
        for window in windows:
            # Rolling statistics
            df_features[f'{target_col}_rolling_mean_{window}'] = (
                df_features[target_col].rolling(window=window, min_periods=1).mean()
            )
            df_features[f'{target_col}_rolling_std_{window}'] = (
                df_features[target_col].rolling(window=window, min_periods=1).std()
            )
            df_features[f'{target_col}_rolling_min_{window}'] = (
                df_features[target_col].rolling(window=window, min_periods=1).min()
            )
            df_features[f'{target_col}_rolling_max_{window}'] = (
                df_features[target_col].rolling(window=window, min_periods=1).max()
            )
            
            # Rolling percentiles
            df_features[f'{target_col}_rolling_q25_{window}'] = (
                df_features[target_col].rolling(window=window, min_periods=1).quantile(0.25)
            )
            df_features[f'{target_col}_rolling_q75_{window}'] = (
                df_features[target_col].rolling(window=window, min_periods=1).quantile(0.75)
            )
            
            # Rolling trend (slope)
            df_features[f'{target_col}_rolling_trend_{window}'] = (
                df_features[target_col].rolling(window=window, min_periods=2)
                .apply(lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) > 1 else 0)
            )
        
        logger.info(f"Created rolling features for {len(windows)} windows")
        return df_features
    
    def create_business_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create business-specific features."""
        logger.info("Creating business features")
        
        df_features = df.copy()
        
        # Price change features
        if 'price' in df_features.columns:
            df_features['price_change_pct'] = df_features['price'].pct_change()
            df_features['price_change_abs'] = df_features['price'].diff()
        
        # Revenue per quantity
        if 'revenue' in df_features.columns and 'quantity' in df_features.columns:
            df_features['revenue_per_quantity'] = df_features['revenue'] / df_features['quantity']
            df_features['revenue_per_quantity'] = df_features['revenue_per_quantity'].replace([np.inf, -np.inf], np.nan)
        
        # Promo features
        if 'promo' in df_features.columns:
            df_features['promo_lag_7'] = df_features['promo'].shift(7)
            df_features['promo_rolling_7'] = df_features['promo'].rolling(window=7, min_periods=1).mean()
        
        # Customer features (if customer_id available)
        if 'customer_id' in df_features.columns:
            customer_stats = df_features.groupby('customer_id').agg({
                'revenue': ['sum', 'mean', 'count'],
                'quantity': 'sum'
            }).round(2)
            
            customer_stats.columns = ['customer_total_revenue', 'customer_avg_revenue', 
                                   'customer_order_count', 'customer_total_quantity']
            
            df_features = df_features.merge(customer_stats, left_on='customer_id', right_index=True, how='left')
        
        # Product features (if product_id available)
        if 'product_id' in df_features.columns:
            product_stats = df_features.groupby('product_id').agg({
                'revenue': ['sum', 'mean', 'count'],
                'price': 'mean',
                'quantity': 'sum'
            }).round(2)
            
            product_stats.columns = ['product_total_revenue', 'product_avg_revenue', 
                                  'product_order_count', 'product_avg_price', 'product_total_quantity']
            
            df_features = df_features.merge(product_stats, left_on='product_id', right_index=True, how='left')
            
            # Product ranking
            df_features['product_revenue_rank'] = df_features['product_total_revenue'].rank(ascending=False)
            df_features['product_price_rank'] = df_features['product_avg_price'].rank(ascending=False)
        
        # Region features (if region available)
        if 'region' in df_features.columns:
            region_stats = df_features.groupby('region').agg({
                'revenue': ['sum', 'mean', 'count'],
                'customer_id': 'nunique'
            }).round(2)
            
            region_stats.columns = ['region_total_revenue', 'region_avg_revenue', 
                                 'region_order_count', 'region_unique_customers']
            
            df_features = df_features.merge(region_stats, left_on='region', right_index=True, how='left')
        
        logger.info("Business features created successfully")
        return df_features
    
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between variables."""
        logger.info("Creating interaction features")
        
        df_features = df.copy()
        
        # Time-based interactions
        if 'is_weekend' in df_features.columns and 'revenue' in df_features.columns:
            df_features['weekend_revenue'] = df_features['is_weekend'] * df_features['revenue']
        
        if 'is_holiday' in df_features.columns and 'revenue' in df_features.columns:
            df_features['holiday_revenue'] = df_features['is_holiday'] * df_features['revenue']
        
        # Product-region interactions
        if 'product_id' in df_features.columns and 'region' in df_features.columns:
            df_features['product_region'] = df_features['product_id'] + '_' + df_features['region']
        
        # Category-region interactions
        if 'category' in df_features.columns and 'region' in df_features.columns:
            df_features['category_region'] = df_features['category'] + '_' + df_features['region']
        
        # Price-quantity interactions
        if 'price' in df_features.columns and 'quantity' in df_features.columns:
            df_features['price_quantity'] = df_features['price'] * df_features['quantity']
        
        logger.info("Interaction features created successfully")
        return df_features
    
    def create_forecasting_features(self, df: pd.DataFrame, 
                                  target_col: str = 'revenue',
                                  freq: str = 'D') -> pd.DataFrame:
        """Create features specifically for time series forecasting."""
        logger.info(f"Creating forecasting features for {target_col}")
        
        df_features = df.copy()
        
        # Ensure data is sorted by timestamp
        df_features = df_features.sort_values('timestamp')
        
        # Set timestamp as index for resampling
        df_features = df_features.set_index('timestamp')
        
        # Resample to specified frequency
        df_features = df_features.resample(freq).agg({
            'revenue': 'sum',
            'quantity': 'sum',
            'order_id': 'count',
            'price': 'mean',
            'promo': 'mean'
        }).reset_index()
        
        # Fill missing values
        df_features = df_features.fillna(0)
        
        # Create time features
        df_features = self.create_time_features(df_features)
        
        # Create lag features
        df_features = self.create_lag_features(df_features, target_col)
        
        # Create rolling features
        df_features = self.create_rolling_features(df_features, target_col)
        
        # Create business features
        df_features = self.create_business_features(df_features)
        
        # Create interaction features
        df_features = self.create_interaction_features(df_features)
        
        logger.info("Forecasting features created successfully")
        return df_features
    
    def _create_holiday_indicator(self, timestamps: pd.Series) -> pd.Series:
        """Create holiday indicator (simplified version)."""
        holidays = []
        
        for ts in timestamps:
            # Major holidays (simplified)
            is_holiday = (
                (ts.month == 12 and ts.day == 25) or  # Christmas
                (ts.month == 12 and ts.day == 24) or  # Christmas Eve
                (ts.month == 1 and ts.day == 1) or    # New Year
                (ts.month == 7 and ts.day == 4) or    # Independence Day
                (ts.month == 11 and ts.day == 24) or  # Black Friday (approximate)
                (ts.month == 12 and ts.day == 31)     # New Year's Eve
            )
            holidays.append(1 if is_holiday else 0)
        
        return pd.Series(holidays, index=timestamps.index)
    
    def get_feature_importance(self, df: pd.DataFrame, target_col: str = 'revenue') -> Dict[str, float]:
        """Calculate feature importance using correlation."""
        numeric_features = df.select_dtypes(include=[np.number]).columns
        feature_importance = {}
        
        for feature in numeric_features:
            if feature != target_col:
                corr = df[feature].corr(df[target_col])
                if not np.isnan(corr):
                    feature_importance[feature] = abs(corr)
        
        # Sort by importance
        feature_importance = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
        
        return feature_importance
    
    def get_feature_stats(self) -> Dict[str, Any]:
        """Get statistics about created features."""
        return self.feature_stats.copy()


def create_all_features(df: pd.DataFrame, target_col: str = 'revenue', **kwargs) -> pd.DataFrame:
    """Convenience function to create all features."""
    engineer = FeatureEngineer()
    
    # Create time features
    df_features = engineer.create_time_features(df)
    
    # Create lag features
    df_features = engineer.create_lag_features(df_features, target_col)
    
    # Create rolling features
    df_features = engineer.create_rolling_features(df_features, target_col)
    
    # Create business features
    df_features = engineer.create_business_features(df_features)
    
    # Create interaction features
    df_features = engineer.create_interaction_features(df_features)
    
    return df_features


if __name__ == "__main__":
    # Example usage
    import pandas as pd
    import numpy as np
    
    # Create sample data
    dates = pd.date_range('2022-01-01', periods=100, freq='D')
    data = {
        'timestamp': dates,
        'revenue': np.random.normal(1000, 200, 100),
        'quantity': np.random.poisson(5, 100),
        'price': np.random.normal(50, 10, 100),
        'product_id': np.random.choice(['PROD_001', 'PROD_002', 'PROD_003'], 100),
        'region': np.random.choice(['North America', 'Europe', 'Asia'], 100)
    }
    
    df = pd.DataFrame(data)
    
    # Create features
    engineer = FeatureEngineer()
    df_features = engineer.create_all_features(df)
    
    print(f"Original features: {len(df.columns)}")
    print(f"Features after engineering: {len(df_features.columns)}")
    print(f"New features: {set(df_features.columns) - set(df.columns)}")
