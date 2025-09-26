"""
Tests for preprocessing modules.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.preprocessing.clean import DataCleaner
from src.preprocessing.features import FeatureEngineer


class TestDataCleaner:
    """Test cases for DataCleaner."""
    
    def test_initialization(self):
        """Test cleaner initialization."""
        cleaner = DataCleaner()
        assert cleaner.cleaning_stats == {}
    
    def test_clean_data_basic(self):
        """Test basic data cleaning."""
        # Create test data with some issues
        data = {
            'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
            'revenue': np.random.normal(1000, 200, 100),
            'quantity': np.random.poisson(5, 100),
            'price': np.random.normal(50, 10, 100)
        }
        
        # Add some missing values
        data['revenue'][10:15] = np.nan
        data['price'][20] = np.nan
        
        df = pd.DataFrame(data)
        cleaner = DataCleaner()
        
        df_clean = cleaner.clean_data(df)
        
        # Check that missing values are handled
        assert not df_clean['revenue'].isnull().any()
        assert not df_clean['price'].isnull().any()
        
        # Check that data types are correct
        assert pd.api.types.is_datetime64_any_dtype(df_clean['timestamp'])
        assert pd.api.types.is_numeric_dtype(df_clean['revenue'])
        assert pd.api.types.is_numeric_dtype(df_clean['quantity'])
        assert pd.api.types.is_numeric_dtype(df_clean['price'])
    
    def test_clean_data_outlier_clipping(self):
        """Test outlier clipping."""
        # Create data with outliers
        data = {
            'revenue': [100, 200, 300, 1000, 400, 500, 600, 700, 800, 900]
        }
        
        df = pd.DataFrame(data)
        cleaner = DataCleaner()
        
        df_clean = cleaner.clean_data(df, clip_outliers=True, outlier_method='iqr')
        
        # Check that outliers are clipped
        assert df_clean['revenue'].max() < 1000  # Outlier should be clipped
    
    def test_clean_data_duplicate_removal(self):
        """Test duplicate removal."""
        # Create data with duplicates
        data = {
            'timestamp': pd.date_range('2022-01-01', periods=10, freq='D'),
            'revenue': [100, 200, 300, 400, 500, 100, 200, 300, 400, 500]
        }
        
        df = pd.DataFrame(data)
        cleaner = DataCleaner()
        
        df_clean = cleaner.clean_data(df)
        
        # Check that duplicates are removed
        assert len(df_clean) < len(df)
        assert not df_clean.duplicated().any()
    
    def test_validate_data_quality(self):
        """Test data quality validation."""
        data = {
            'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
            'revenue': np.random.normal(1000, 200, 100),
            'quantity': np.random.poisson(5, 100),
            'price': np.random.normal(50, 10, 100)
        }
        
        df = pd.DataFrame(data)
        cleaner = DataCleaner()
        
        quality_report = cleaner.validate_data_quality(df)
        
        # Check that quality report has expected keys
        expected_keys = ['total_records', 'missing_values', 'duplicate_records', 'data_types']
        assert all(key in quality_report for key in expected_keys)
        
        # Check that values are reasonable
        assert quality_report['total_records'] == 100
        assert quality_report['duplicate_records'] == 0
        assert len(quality_report['data_types']) == 4


class TestFeatureEngineer:
    """Test cases for FeatureEngineer."""
    
    def test_initialization(self):
        """Test feature engineer initialization."""
        engineer = FeatureEngineer()
        assert engineer.feature_stats == {}
    
    def test_create_time_features(self):
        """Test time feature creation."""
        data = {
            'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
            'revenue': np.random.normal(1000, 200, 100)
        }
        
        df = pd.DataFrame(data)
        engineer = FeatureEngineer()
        
        df_features = engineer.create_time_features(df)
        
        # Check that time features are created
        expected_features = ['year', 'month', 'day', 'day_of_week', 'is_weekend']
        for feature in expected_features:
            assert feature in df_features.columns
        
        # Check that is_weekend is binary
        assert df_features['is_weekend'].isin([0, 1]).all()
        
        # Check that day_of_week is in range 0-6
        assert (df_features['day_of_week'] >= 0).all()
        assert (df_features['day_of_week'] <= 6).all()
    
    def test_create_lag_features(self):
        """Test lag feature creation."""
        data = {
            'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
            'revenue': np.random.normal(1000, 200, 100)
        }
        
        df = pd.DataFrame(data)
        engineer = FeatureEngineer()
        
        df_features = engineer.create_lag_features(df, lags=[1, 7])
        
        # Check that lag features are created
        assert 'revenue_lag_1' in df_features.columns
        assert 'revenue_lag_7' in df_features.columns
        
        # Check that lag values are correct
        assert df_features['revenue_lag_1'].iloc[1] == df_features['revenue'].iloc[0]
        assert df_features['revenue_lag_7'].iloc[7] == df_features['revenue'].iloc[0]
    
    def test_create_rolling_features(self):
        """Test rolling feature creation."""
        data = {
            'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
            'revenue': np.random.normal(1000, 200, 100)
        }
        
        df = pd.DataFrame(data)
        engineer = FeatureEngineer()
        
        df_features = engineer.create_rolling_features(df, windows=[7, 14])
        
        # Check that rolling features are created
        assert 'revenue_rolling_mean_7' in df_features.columns
        assert 'revenue_rolling_mean_14' in df_features.columns
        assert 'revenue_rolling_std_7' in df_features.columns
        assert 'revenue_rolling_std_14' in df_features.columns
        
        # Check that rolling means are reasonable
        assert not df_features['revenue_rolling_mean_7'].isnull().all()
        assert not df_features['revenue_rolling_mean_14'].isnull().all()
    
    def test_create_business_features(self):
        """Test business feature creation."""
        data = {
            'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
            'revenue': np.random.normal(1000, 200, 100),
            'price': np.random.normal(50, 10, 100),
            'quantity': np.random.poisson(5, 100),
            'promo': np.random.choice([0, 1], 100, p=[0.8, 0.2]),
            'customer_id': [f'CUST_{i:05d}' for i in range(100)],
            'product_id': [f'PROD_{i:05d}' for i in range(100)]
        }
        
        df = pd.DataFrame(data)
        engineer = FeatureEngineer()
        
        df_features = engineer.create_business_features(df)
        
        # Check that business features are created
        assert 'price_change_pct' in df_features.columns
        assert 'revenue_per_quantity' in df_features.columns
        assert 'promo_lag_7' in df_features.columns
        
        # Check that price change percentage is calculated correctly
        price_change = df_features['price'].pct_change()
        np.testing.assert_array_almost_equal(
            df_features['price_change_pct'], price_change, decimal=5
        )
    
    def test_create_forecasting_features(self):
        """Test forecasting feature creation."""
        data = {
            'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
            'revenue': np.random.normal(1000, 200, 100),
            'quantity': np.random.poisson(5, 100),
            'order_id': [f'ORD_{i:05d}' for i in range(100)],
            'price': np.random.normal(50, 10, 100),
            'promo': np.random.choice([0, 1], 100, p=[0.8, 0.2])
        }
        
        df = pd.DataFrame(data)
        engineer = FeatureEngineer()
        
        df_features = engineer.create_forecasting_features(df, target_col='revenue')
        
        # Check that forecasting features are created
        assert 'revenue_lag_1' in df_features.columns
        assert 'revenue_rolling_mean_7' in df_features.columns
        assert 'year' in df_features.columns
        assert 'month' in df_features.columns
        
        # Check that data is resampled to daily frequency
        assert len(df_features) <= 100  # Should be daily aggregated
    
    def test_get_feature_importance(self):
        """Test feature importance calculation."""
        data = {
            'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
            'revenue': np.random.normal(1000, 200, 100),
            'price': np.random.normal(50, 10, 100),
            'quantity': np.random.poisson(5, 100)
        }
        
        df = pd.DataFrame(data)
        engineer = FeatureEngineer()
        
        # Create some features first
        df_features = engineer.create_time_features(df)
        df_features = engineer.create_lag_features(df_features)
        
        # Get feature importance
        importance = engineer.get_feature_importance(df_features, target_col='revenue')
        
        # Check that importance is calculated
        assert isinstance(importance, dict)
        assert len(importance) > 0
        
        # Check that importance values are between 0 and 1
        for feature, imp in importance.items():
            assert 0 <= imp <= 1
    
    def test_holiday_indicator(self):
        """Test holiday indicator creation."""
        engineer = FeatureEngineer()
        
        # Test Christmas
        christmas = pd.Series([datetime(2022, 12, 25)])
        holidays = engineer._create_holiday_indicator(christmas)
        assert holidays.iloc[0] == 1
        
        # Test regular day
        regular_day = pd.Series([datetime(2022, 6, 15)])
        holidays = engineer._create_holiday_indicator(regular_day)
        assert holidays.iloc[0] == 0


if __name__ == "__main__":
    pytest.main([__file__])
