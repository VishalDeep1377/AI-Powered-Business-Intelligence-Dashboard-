"""
Tests for data generation module.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import tempfile

from src.data.generator import SalesDataGenerator


class TestSalesDataGenerator:
    """Test cases for SalesDataGenerator."""
    
    def test_initialization(self):
        """Test generator initialization."""
        generator = SalesDataGenerator(seed=42)
        assert generator.seed == 42
        assert generator.products == []
        assert generator.regions == []
    
    def test_generate_products(self):
        """Test product generation."""
        generator = SalesDataGenerator(seed=42)
        products = generator._generate_products(10)
        
        assert len(products) == 10
        assert all('product_id' in p for p in products)
        assert all('category' in p for p in products)
        assert all('base_price' in p for p in products)
        assert all(p['base_price'] > 0 for p in products)
    
    def test_generate_regions(self):
        """Test region generation."""
        generator = SalesDataGenerator(seed=42)
        regions = generator._generate_regions(5)
        
        assert len(regions) == 5
        assert all('region' in r for r in regions)
        assert all('currency' in r for r in regions)
        assert all('base_demand' in r for r in regions)
    
    def test_generate_sales_data_basic(self):
        """Test basic sales data generation."""
        generator = SalesDataGenerator(seed=42)
        
        df = generator.generate_sales_data(
            start_date='2022-01-01',
            end_date='2022-01-31',
            n_products=5,
            n_regions=3
        )
        
        # Check basic structure
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        
        # Check required columns
        required_columns = [
            'timestamp', 'order_id', 'customer_id', 'product_id', 'category',
            'price', 'quantity', 'revenue', 'region', 'channel', 'promo', 'currency'
        ]
        assert all(col in df.columns for col in required_columns)
        
        # Check data types
        assert pd.api.types.is_datetime64_any_dtype(df['timestamp'])
        assert pd.api.types.is_numeric_dtype(df['price'])
        assert pd.api.types.is_numeric_dtype(df['quantity'])
        assert pd.api.types.is_numeric_dtype(df['revenue'])
        assert pd.api.types.is_numeric_dtype(df['promo'])
    
    def test_generate_sales_data_reproducibility(self):
        """Test that data generation is reproducible with same seed."""
        generator1 = SalesDataGenerator(seed=42)
        generator2 = SalesDataGenerator(seed=42)
        
        df1 = generator1.generate_sales_data(
            start_date='2022-01-01',
            end_date='2022-01-31',
            n_products=5,
            n_regions=3
        )
        
        df2 = generator2.generate_sales_data(
            start_date='2022-01-01',
            end_date='2022-01-31',
            n_products=5,
            n_regions=3
        )
        
        # Should be identical
        pd.testing.assert_frame_equal(df1, df2)
    
    def test_generate_sales_data_different_seeds(self):
        """Test that different seeds produce different data."""
        generator1 = SalesDataGenerator(seed=42)
        generator2 = SalesDataGenerator(seed=123)
        
        df1 = generator1.generate_sales_data(
            start_date='2022-01-01',
            end_date='2022-01-31',
            n_products=5,
            n_regions=3
        )
        
        df2 = generator2.generate_sales_data(
            start_date='2022-01-01',
            end_date='2022-01-31',
            n_products=5,
            n_regions=3
        )
        
        # Should be different
        assert not df1.equals(df2)
    
    def test_generate_sales_data_date_range(self):
        """Test that data is generated for the correct date range."""
        generator = SalesDataGenerator(seed=42)
        
        df = generator.generate_sales_data(
            start_date='2022-01-01',
            end_date='2022-01-31',
            n_products=5,
            n_regions=3
        )
        
        # Check date range
        assert df['timestamp'].min().date() == datetime(2022, 1, 1).date()
        assert df['timestamp'].max().date() == datetime(2022, 1, 31).date()
    
    def test_generate_sales_data_expected_rows(self):
        """Test that expected number of rows are generated."""
        generator = SalesDataGenerator(seed=42)
        
        # Small test case
        df = generator.generate_sales_data(
            start_date='2022-01-01',
            end_date='2022-01-02',
            n_products=2,
            n_regions=2
        )
        
        # Should have some data
        assert len(df) > 0
        
        # Check that we have data for both days
        unique_dates = df['timestamp'].dt.date.unique()
        assert len(unique_dates) >= 1  # At least one day
    
    def test_save_to_csv(self):
        """Test saving data to CSV."""
        generator = SalesDataGenerator(seed=42)
        
        df = generator.generate_sales_data(
            start_date='2022-01-01',
            end_date='2022-01-31',
            n_products=5,
            n_regions=3
        )
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            temp_path = f.name
        
        try:
            generator.save_to_csv(df, temp_path)
            
            # Check file exists
            assert os.path.exists(temp_path)
            
            # Check file can be read back
            df_loaded = pd.read_csv(temp_path)
            pd.testing.assert_frame_equal(df, df_loaded)
            
        finally:
            # Clean up
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def test_seasonality_application(self):
        """Test that seasonality is applied correctly."""
        generator = SalesDataGenerator(seed=42)
        
        # Test with a longer period to see seasonality
        df = generator.generate_sales_data(
            start_date='2022-01-01',
            end_date='2022-12-31',
            n_products=5,
            n_regions=3
        )
        
        # Check that we have variation in revenue
        assert df['revenue'].std() > 0
        
        # Check that revenue is positive
        assert (df['revenue'] > 0).all()
    
    def test_promotion_application(self):
        """Test that promotions are applied."""
        generator = SalesDataGenerator(seed=42)
        
        df = generator.generate_sales_data(
            start_date='2022-01-01',
            end_date='2022-01-31',
            n_products=5,
            n_regions=3
        )
        
        # Check that we have some promotions
        assert df['promo'].sum() > 0
        
        # Check that promo values are 0 or 1
        assert df['promo'].isin([0, 1]).all()
    
    def test_anomaly_application(self):
        """Test that anomalies are applied."""
        generator = SalesDataGenerator(seed=42)
        
        df = generator.generate_sales_data(
            start_date='2022-01-01',
            end_date='2022-01-31',
            n_products=5,
            n_regions=3
        )
        
        # Check that we have some variation (anomalies create spikes/dips)
        revenue_std = df['revenue'].std()
        assert revenue_std > 0
        
        # Check for potential outliers (anomalies)
        q1 = df['revenue'].quantile(0.25)
        q3 = df['revenue'].quantile(0.75)
        iqr = q3 - q1
        outliers = df[(df['revenue'] < q1 - 1.5 * iqr) | (df['revenue'] > q3 + 1.5 * iqr)]
        
        # Should have some outliers due to anomalies
        assert len(outliers) > 0
    
    def test_holiday_effects(self):
        """Test that holiday effects are applied."""
        generator = SalesDataGenerator(seed=42)
        
        # Test with Christmas period
        df = generator.generate_sales_data(
            start_date='2022-12-20',
            end_date='2022-12-31',
            n_products=5,
            n_regions=3
        )
        
        # Check that we have data for Christmas
        christmas_data = df[df['timestamp'].dt.date == datetime(2022, 12, 25).date()]
        assert len(christmas_data) > 0
        
        # Check that revenue is positive
        assert (df['revenue'] > 0).all()
    
    def test_data_quality(self):
        """Test data quality aspects."""
        generator = SalesDataGenerator(seed=42)
        
        df = generator.generate_sales_data(
            start_date='2022-01-01',
            end_date='2022-01-31',
            n_products=5,
            n_regions=3
        )
        
        # Check no missing values in key columns
        key_columns = ['timestamp', 'order_id', 'product_id', 'revenue']
        for col in key_columns:
            assert not df[col].isnull().any()
        
        # Check that revenue = price * quantity
        calculated_revenue = df['price'] * df['quantity']
        np.testing.assert_array_almost_equal(df['revenue'], calculated_revenue, decimal=2)
        
        # Check that all values are reasonable
        assert (df['price'] > 0).all()
        assert (df['quantity'] > 0).all()
        assert (df['revenue'] > 0).all()


if __name__ == "__main__":
    pytest.main([__file__])
