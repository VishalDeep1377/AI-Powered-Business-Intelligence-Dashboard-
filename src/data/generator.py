"""
Data generation module for creating synthetic sales data.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
import argparse
import os
from pathlib import Path

from ..config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class SalesDataGenerator:
    """Generate synthetic sales data with realistic patterns."""
    
    def __init__(self, seed: int = 42):
        """Initialize the data generator."""
        self.seed = seed
        np.random.seed(seed)
        self.products = []
        self.regions = []
        self.categories = []
        self.channels = ['web', 'mobile', 'store']
        self.currencies = ['USD', 'EUR', 'GBP']
        
    def _generate_products(self, n_products: int) -> List[Dict[str, Any]]:
        """Generate product catalog."""
        categories = ['Electronics', 'Clothing', 'Books', 'Home & Garden', 'Sports', 'Beauty', 'Toys', 'Automotive']
        self.categories = categories
        
        products = []
        for i in range(n_products):
            category = np.random.choice(categories)
            base_price = np.random.lognormal(3, 1)  # Log-normal distribution for prices
            
            # Add category-based price adjustments
            if category == 'Electronics':
                base_price *= 1.5
            elif category == 'Books':
                base_price *= 0.3
            elif category == 'Clothing':
                base_price *= 0.8
            
            products.append({
                'product_id': f'PROD_{i:06d}',
                'category': category,
                'base_price': round(base_price, 2),
                'seasonality_strength': np.random.uniform(0.1, 0.8),
                'trend_strength': np.random.uniform(-0.05, 0.05),
            })
        
        return products
    
    def _generate_regions(self, n_regions: int) -> List[Dict[str, Any]]:
        """Generate region data."""
        region_names = ['North America', 'Europe', 'Asia Pacific', 'Latin America', 
                       'Middle East', 'Africa', 'Oceania', 'Global']
        
        regions = []
        for i in range(min(n_regions, len(region_names))):
            regions.append({
                'region': region_names[i],
                'currency': np.random.choice(self.currencies),
                'base_demand': np.random.uniform(0.5, 2.0),
                'seasonality_offset': np.random.uniform(0, 2 * np.pi),
            })
        
        return regions
    
    def _apply_seasonality(self, base_value: float, date: datetime, 
                          strength: float, offset: float = 0) -> float:
        """Apply seasonal patterns to base values."""
        # Yearly seasonality
        year_cycle = np.sin(2 * np.pi * date.timetuple().tm_yday / 365.25 + offset)
        
        # Weekly seasonality (stronger on weekends for some products)
        week_cycle = np.sin(2 * np.pi * date.weekday() / 7)
        
        # Monthly seasonality (end of month effects)
        month_cycle = np.sin(2 * np.pi * date.day / 30)
        
        seasonal_factor = 1 + strength * (0.6 * year_cycle + 0.3 * week_cycle + 0.1 * month_cycle)
        return base_value * seasonal_factor
    
    def _apply_trend(self, base_value: float, days_from_start: int, 
                    trend_strength: float) -> float:
        """Apply trend to base values."""
        trend_factor = 1 + trend_strength * days_from_start / 365.25  # Annual trend
        return base_value * trend_factor
    
    def _apply_promotions(self, base_value: float, date: datetime, 
                         product: Dict[str, Any]) -> tuple[float, bool]:
        """Apply promotional effects."""
        # Random promotions (5-10% of days)
        if np.random.random() < 0.08:
            # Promotion strength varies by product category
            if product['category'] in ['Electronics', 'Clothing']:
                discount = np.random.uniform(0.1, 0.3)
            else:
                discount = np.random.uniform(0.05, 0.2)
            
            return base_value * (1 - discount), True
        
        return base_value, False
    
    def _apply_anomalies(self, base_value: float, date: datetime) -> float:
        """Apply deliberate anomalies (spikes and dips)."""
        # 1% chance of anomaly
        if np.random.random() < 0.01:
            anomaly_type = np.random.choice(['spike', 'dip'])
            if anomaly_type == 'spike':
                return base_value * np.random.uniform(2.0, 5.0)
            else:
                return base_value * np.random.uniform(0.1, 0.5)
        
        return base_value
    
    def _generate_holiday_effects(self, date: datetime) -> float:
        """Generate holiday effects on sales."""
        # Major holidays with sales spikes
        holidays = {
            (12, 25): 2.5,  # Christmas
            (12, 24): 2.0,  # Christmas Eve
            (11, 24): 1.8,  # Black Friday (approximate)
            (1, 1): 1.3,    # New Year
            (7, 4): 1.2,    # Independence Day (US)
            (12, 31): 1.5,  # New Year's Eve
        }
        
        month_day = (date.month, date.day)
        if month_day in holidays:
            return holidays[month_day]
        
        return 1.0
    
    def generate_sales_data(self, start_date: str, end_date: str, 
                           n_products: int, n_regions: int, 
                           daily_agg: bool = True, seed: int = 42) -> pd.DataFrame:
        """Generate synthetic sales data."""
        logger.info(f"Generating sales data from {start_date} to {end_date}")
        logger.info(f"Products: {n_products}, Regions: {n_regions}")
        
        # Set seed for reproducibility
        np.random.seed(seed)
        
        # Generate product and region catalogs
        self.products = self._generate_products(n_products)
        self.regions = self._generate_regions(n_regions)
        
        # Create date range
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        end_dt = datetime.strptime(end_date, '%Y-%m-%d')
        date_range = pd.date_range(start=start_dt, end=end_dt, freq='D')
        
        records = []
        
        for date in date_range:
            for product in self.products:
                for region in self.regions:
                    # Base demand
                    base_demand = region['base_demand'] * np.random.uniform(0.5, 1.5)
                    
                    # Apply seasonality
                    seasonal_demand = self._apply_seasonality(
                        base_demand, date, 
                        product['seasonality_strength'], 
                        region['seasonality_offset']
                    )
                    
                    # Apply trend
                    days_from_start = (date - start_dt).days
                    trended_demand = self._apply_trend(
                        seasonal_demand, days_from_start, 
                        product['trend_strength']
                    )
                    
                    # Apply holiday effects
                    holiday_factor = self._generate_holiday_effects(date)
                    holiday_demand = trended_demand * holiday_factor
                    
                    # Apply promotions
                    final_demand, is_promo = self._apply_promotions(
                        holiday_demand, date, product
                    )
                    
                    # Apply anomalies
                    final_demand = self._apply_anomalies(final_demand, date)
                    
                    # Add noise
                    final_demand *= np.random.uniform(0.8, 1.2)
                    
                    # Ensure non-negative
                    final_demand = max(0, final_demand)
                    
                    # Generate order details
                    n_orders = max(1, int(np.random.poisson(final_demand)))
                    
                    for _ in range(n_orders):
                        # Order quantity
                        quantity = max(1, int(np.random.poisson(2)))
                        
                        # Price with some variation
                        price = product['base_price'] * np.random.uniform(0.9, 1.1)
                        if is_promo:
                            price *= 0.8  # 20% discount during promotions
                        
                        # Revenue
                        revenue = price * quantity
                        
                        # Customer ID (anonymized)
                        customer_id = f"CUST_{np.random.randint(10000, 99999)}"
                        
                        # Order ID
                        order_id = f"ORD_{date.strftime('%Y%m%d')}_{np.random.randint(1000, 9999)}"
                        
                        # Channel selection
                        channel = np.random.choice(self.channels, p=[0.5, 0.3, 0.2])
                        
                        record = {
                            'timestamp': date,
                            'order_id': order_id,
                            'customer_id': customer_id,
                            'product_id': product['product_id'],
                            'category': product['category'],
                            'price': round(price, 2),
                            'quantity': quantity,
                            'revenue': round(revenue, 2),
                            'region': region['region'],
                            'channel': channel,
                            'promo': 1 if is_promo else 0,
                            'currency': region['currency']
                        }
                        
                        records.append(record)
        
        # Create DataFrame
        df = pd.DataFrame(records)
        
        # Sort by timestamp
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        logger.info(f"Generated {len(df)} records")
        logger.info(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        logger.info(f"Total revenue: ${df['revenue'].sum():,.2f}")
        
        return df
    
    def save_to_csv(self, df: pd.DataFrame, filepath: str) -> None:
        """Save DataFrame to CSV file."""
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save to CSV
        df.to_csv(filepath, index=False)
        logger.info(f"Data saved to {filepath}")


def main():
    """Command line interface for data generation."""
    parser = argparse.ArgumentParser(description='Generate synthetic sales data')
    parser.add_argument('--start', default='2022-01-01', help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', default='2024-12-31', help='End date (YYYY-MM-DD)')
    parser.add_argument('--n_products', type=int, default=200, help='Number of products')
    parser.add_argument('--n_regions', type=int, default=8, help='Number of regions')
    parser.add_argument('--output', default='data/sample_sales.csv', help='Output file path')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Generate data
    generator = SalesDataGenerator(seed=args.seed)
    df = generator.generate_sales_data(
        start_date=args.start,
        end_date=args.end,
        n_products=args.n_products,
        n_regions=args.n_regions
    )
    
    # Save to CSV
    generator.save_to_csv(df, args.output)
    
    print(f"✅ Generated {len(df)} records")
    print(f"📁 Saved to {args.output}")
    print(f"💰 Total revenue: ${df['revenue'].sum():,.2f}")


if __name__ == "__main__":
    main()
