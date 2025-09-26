"""
Automated insights generation for business intelligence.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
import re

from ..config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class InsightGenerator:
    """Generate automated business insights."""
    
    def __init__(self):
        """Initialize the insight generator."""
        self.insight_templates = {
            'revenue_growth': [
                "Revenue has {trend} by {percentage:.1f}% compared to the previous period",
                "The {period} shows a {trend} trend with {percentage:.1f}% change in revenue",
                "Revenue {trend} from ${previous:,.2f} to ${current:,.2f} ({percentage:+.1f}%)"
            ],
            'top_performers': [
                "{entity} is the top performer with ${value:,.2f} in revenue",
                "Leading {entity_type}: {entity} (${value:,.2f})",
                "{entity} dominates with {percentage:.1f}% of total revenue"
            ],
            'anomalies': [
                "Detected {count} anomalies in the data, representing {percentage:.1f}% of records",
                "Anomaly detection found {count} unusual patterns",
                "Data quality alert: {count} anomalies detected ({percentage:.1f}%)"
            ],
            'seasonality': [
                "Strong seasonal pattern detected with {peak_period} showing highest activity",
                "Seasonal analysis reveals {pattern} in {metric}",
                "Peak performance observed in {peak_period} with {percentage:.1f}% above average"
            ],
            'trends': [
                "Clear {trend} trend observed in {metric} over the analysis period",
                "{metric} shows a {trend} pattern with {slope:.2f} slope",
                "Trend analysis indicates {trend} in {metric} by {percentage:.1f}%"
            ],
            'comparisons': [
                "{entity1} outperforms {entity2} by {percentage:.1f}% in {metric}",
                "Performance gap: {entity1} (${value1:,.2f}) vs {entity2} (${value2:,.2f})",
                "{entity1} leads {entity2} with {difference:.1f}% higher {metric}"
            ]
        }
    
    def generate_revenue_insights(self, df: pd.DataFrame, 
                                target_col: str = 'revenue',
                                date_col: str = 'timestamp') -> List[str]:
        """Generate revenue-related insights."""
        insights = []
        
        try:
            # Overall revenue metrics
            total_revenue = df[target_col].sum()
            avg_revenue = df[target_col].mean()
            
            insights.append(f"Total revenue: ${total_revenue:,.2f}")
            insights.append(f"Average daily revenue: ${avg_revenue:,.2f}")
            
            # Revenue growth analysis
            if date_col in df.columns and len(df) > 1:
                df_sorted = df.sort_values(date_col)
                mid_point = len(df_sorted) // 2
                
                first_half_revenue = df_sorted.iloc[:mid_point][target_col].sum()
                second_half_revenue = df_sorted.iloc[mid_point:][target_col].sum()
                
                if first_half_revenue > 0:
                    growth_rate = ((second_half_revenue - first_half_revenue) / first_half_revenue) * 100
                    trend = "increased" if growth_rate > 0 else "decreased"
                    
                    template = np.random.choice(self.insight_templates['revenue_growth'])
                    insight = template.format(
                        trend=trend,
                        percentage=abs(growth_rate),
                        period="analysis period",
                        previous=first_half_revenue,
                        current=second_half_revenue
                    )
                    insights.append(insight)
            
            # Revenue distribution
            if 'category' in df.columns:
                category_revenue = df.groupby('category')[target_col].sum().sort_values(ascending=False)
                top_category = category_revenue.index[0]
                top_revenue = category_revenue.iloc[0]
                category_percentage = (top_revenue / total_revenue) * 100
                
                template = np.random.choice(self.insight_templates['top_performers'])
                insight = template.format(
                    entity=top_category,
                    entity_type="category",
                    value=top_revenue,
                    percentage=category_percentage
                )
                insights.append(insight)
            
            # Revenue by region
            if 'region' in df.columns:
                region_revenue = df.groupby('region')[target_col].sum().sort_values(ascending=False)
                top_region = region_revenue.index[0]
                top_region_revenue = region_revenue.iloc[0]
                region_percentage = (top_region_revenue / total_revenue) * 100
                
                template = np.random.choice(self.insight_templates['top_performers'])
                insight = template.format(
                    entity=top_region,
                    entity_type="region",
                    value=top_region_revenue,
                    percentage=region_percentage
                )
                insights.append(insight)
            
        except Exception as e:
            logger.error(f"Error generating revenue insights: {e}")
            insights.append("Unable to generate revenue insights due to data issues")
        
        return insights
    
    def generate_anomaly_insights(self, df: pd.DataFrame, 
                                anomaly_col: str = 'is_anomaly',
                                score_col: str = 'anomaly_score') -> List[str]:
        """Generate anomaly-related insights."""
        insights = []
        
        try:
            if anomaly_col not in df.columns:
                return ["No anomaly data available for analysis"]
            
            # Anomaly statistics
            total_records = len(df)
            anomaly_count = df[anomaly_col].sum()
            anomaly_rate = (anomaly_count / total_records) * 100
            
            template = np.random.choice(self.insight_templates['anomalies'])
            insight = template.format(
                count=int(anomaly_count),
                percentage=anomaly_rate
            )
            insights.append(insight)
            
            # Anomaly by category
            if 'category' in df.columns and anomaly_count > 0:
                category_anomalies = df[df[anomaly_col] == 1]['category'].value_counts()
                if len(category_anomalies) > 0:
                    top_anomaly_category = category_anomalies.index[0]
                    category_anomaly_count = category_anomalies.iloc[0]
                    
                    insights.append(f"Most anomalies found in {top_anomaly_category} category ({category_anomaly_count} anomalies)")
            
            # Anomaly by region
            if 'region' in df.columns and anomaly_count > 0:
                region_anomalies = df[df[anomaly_col] == 1]['region'].value_counts()
                if len(region_anomalies) > 0:
                    top_anomaly_region = region_anomalies.index[0]
                    region_anomaly_count = region_anomalies.iloc[0]
                    
                    insights.append(f"Most anomalies found in {top_anomaly_region} region ({region_anomaly_count} anomalies)")
            
            # Anomaly score analysis
            if score_col in df.columns and anomaly_count > 0:
                anomaly_scores = df[df[anomaly_col] == 1][score_col]
                avg_score = anomaly_scores.mean()
                max_score = anomaly_scores.max()
                
                insights.append(f"Average anomaly score: {avg_score:.3f}")
                insights.append(f"Highest anomaly score: {max_score:.3f}")
            
        except Exception as e:
            logger.error(f"Error generating anomaly insights: {e}")
            insights.append("Unable to generate anomaly insights due to data issues")
        
        return insights
    
    def generate_seasonality_insights(self, df: pd.DataFrame, 
                                    target_col: str = 'revenue',
                                    date_col: str = 'timestamp') -> List[str]:
        """Generate seasonality-related insights."""
        insights = []
        
        try:
            if date_col not in df.columns:
                return ["No date data available for seasonality analysis"]
            
            # Convert to datetime if needed
            df[date_col] = pd.to_datetime(df[date_col])
            
            # Monthly analysis
            df['month'] = df[date_col].dt.month
            monthly_revenue = df.groupby('month')[target_col].sum()
            
            if len(monthly_revenue) > 0:
                peak_month = monthly_revenue.idxmax()
                peak_revenue = monthly_revenue.max()
                avg_revenue = monthly_revenue.mean()
                
                month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                             'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
                peak_month_name = month_names[peak_month - 1]
                
                peak_percentage = ((peak_revenue - avg_revenue) / avg_revenue) * 100
                
                template = np.random.choice(self.insight_templates['seasonality'])
                insight = template.format(
                    peak_period=peak_month_name,
                    pattern=f"peak in {peak_month_name}",
                    metric="revenue",
                    percentage=peak_percentage
                )
                insights.append(insight)
            
            # Weekly analysis
            df['day_of_week'] = df[date_col].dt.dayofweek
            weekly_revenue = df.groupby('day_of_week')[target_col].sum()
            
            if len(weekly_revenue) > 0:
                peak_day = weekly_revenue.idxmax()
                day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
                peak_day_name = day_names[peak_day]
                
                insights.append(f"Peak revenue day: {peak_day_name}")
            
            # Weekend vs weekday analysis
            df['is_weekend'] = df['day_of_week'].isin([5, 6])
            weekend_revenue = df[df['is_weekend']][target_col].sum()
            weekday_revenue = df[~df['is_weekend']][target_col].sum()
            
            if weekday_revenue > 0:
                weekend_ratio = weekend_revenue / weekday_revenue
                if weekend_ratio > 1.1:
                    insights.append("Weekend revenue is significantly higher than weekday revenue")
                elif weekend_ratio < 0.9:
                    insights.append("Weekday revenue is significantly higher than weekend revenue")
                else:
                    insights.append("Weekend and weekday revenue are relatively balanced")
            
        except Exception as e:
            logger.error(f"Error generating seasonality insights: {e}")
            insights.append("Unable to generate seasonality insights due to data issues")
        
        return insights
    
    def generate_trend_insights(self, df: pd.DataFrame, 
                              target_col: str = 'revenue',
                              date_col: str = 'timestamp') -> List[str]:
        """Generate trend-related insights."""
        insights = []
        
        try:
            if date_col not in df.columns or len(df) < 2:
                return ["Insufficient data for trend analysis"]
            
            # Convert to datetime and sort
            df[date_col] = pd.to_datetime(df[date_col])
            df_sorted = df.sort_values(date_col)
            
            # Calculate trend slope
            x = np.arange(len(df_sorted))
            y = df_sorted[target_col].values
            
            if len(y) > 1:
                slope = np.polyfit(x, y, 1)[0]
                trend = "increasing" if slope > 0 else "decreasing"
                
                # Calculate percentage change
                first_value = y[0]
                last_value = y[-1]
                percentage_change = ((last_value - first_value) / first_value) * 100 if first_value != 0 else 0
                
                template = np.random.choice(self.insight_templates['trends'])
                insight = template.format(
                    trend=trend,
                    metric="revenue",
                    slope=slope,
                    percentage=abs(percentage_change)
                )
                insights.append(insight)
            
            # Volatility analysis
            if len(y) > 1:
                volatility = np.std(y) / np.mean(y) if np.mean(y) != 0 else 0
                if volatility > 0.5:
                    insights.append("High volatility detected in revenue data")
                elif volatility < 0.1:
                    insights.append("Low volatility - revenue is relatively stable")
                else:
                    insights.append("Moderate volatility in revenue data")
            
        except Exception as e:
            logger.error(f"Error generating trend insights: {e}")
            insights.append("Unable to generate trend insights due to data issues")
        
        return insights
    
    def generate_comparison_insights(self, df: pd.DataFrame, 
                                   target_col: str = 'revenue',
                                   group_col: str = 'category') -> List[str]:
        """Generate comparison insights between groups."""
        insights = []
        
        try:
            if group_col not in df.columns:
                return [f"No {group_col} data available for comparison"]
            
            # Group analysis
            group_revenue = df.groupby(group_col)[target_col].sum().sort_values(ascending=False)
            
            if len(group_revenue) >= 2:
                top_group = group_revenue.index[0]
                second_group = group_revenue.index[1]
                top_revenue = group_revenue.iloc[0]
                second_revenue = group_revenue.iloc[1]
                
                percentage_difference = ((top_revenue - second_revenue) / second_revenue) * 100
                
                template = np.random.choice(self.insight_templates['comparisons'])
                insight = template.format(
                    entity1=top_group,
                    entity2=second_group,
                    percentage=percentage_difference,
                    metric="revenue",
                    value1=top_revenue,
                    value2=second_revenue,
                    difference=percentage_difference
                )
                insights.append(insight)
            
            # Market share analysis
            total_revenue = group_revenue.sum()
            for i, (group, revenue) in enumerate(group_revenue.items()):
                market_share = (revenue / total_revenue) * 100
                if market_share > 30:
                    insights.append(f"{group} dominates with {market_share:.1f}% market share")
                elif market_share < 5:
                    insights.append(f"{group} has minimal market share at {market_share:.1f}%")
            
        except Exception as e:
            logger.error(f"Error generating comparison insights: {e}")
            insights.append("Unable to generate comparison insights due to data issues")
        
        return insights
    
    def generate_all_insights(self, df: pd.DataFrame, 
                            target_col: str = 'revenue',
                            date_col: str = 'timestamp',
                            anomaly_col: str = 'is_anomaly',
                            score_col: str = 'anomaly_score') -> List[str]:
        """Generate all types of insights."""
        all_insights = []
        
        # Revenue insights
        revenue_insights = self.generate_revenue_insights(df, target_col, date_col)
        all_insights.extend(revenue_insights)
        
        # Anomaly insights
        anomaly_insights = self.generate_anomaly_insights(df, anomaly_col, score_col)
        all_insights.extend(anomaly_insights)
        
        # Seasonality insights
        seasonality_insights = self.generate_seasonality_insights(df, target_col, date_col)
        all_insights.extend(seasonality_insights)
        
        # Trend insights
        trend_insights = self.generate_trend_insights(df, target_col, date_col)
        all_insights.extend(trend_insights)
        
        # Comparison insights
        if 'category' in df.columns:
            category_insights = self.generate_comparison_insights(df, target_col, 'category')
            all_insights.extend(category_insights)
        
        if 'region' in df.columns:
            region_insights = self.generate_comparison_insights(df, target_col, 'region')
            all_insights.extend(region_insights)
        
        return all_insights


def generate_insights(df: pd.DataFrame, **kwargs) -> List[str]:
    """Convenience function to generate insights."""
    generator = InsightGenerator()
    return generator.generate_all_insights(df, **kwargs)


if __name__ == "__main__":
    # Example usage
    import pandas as pd
    import numpy as np
    
    # Create sample data
    dates = pd.date_range('2022-01-01', periods=365, freq='D')
    revenue = 1000 + 50 * np.sin(2 * np.pi * np.arange(365) / 365) + np.random.normal(0, 100, 365)
    
    df = pd.DataFrame({
        'timestamp': dates,
        'revenue': revenue,
        'category': np.random.choice(['Electronics', 'Clothing', 'Books'], 365),
        'region': np.random.choice(['North', 'South', 'East', 'West'], 365),
        'is_anomaly': np.random.choice([0, 1], 365, p=[0.95, 0.05]),
        'anomaly_score': np.random.random(365)
    })
    
    # Generate insights
    generator = InsightGenerator()
    insights = generator.generate_all_insights(df)
    
    print("Generated Insights:")
    for i, insight in enumerate(insights, 1):
        print(f"{i}. {insight}")
