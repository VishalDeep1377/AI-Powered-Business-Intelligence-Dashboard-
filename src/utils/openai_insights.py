"""
OpenAI-powered insights generation for enhanced business intelligence.
"""

import os
import json
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

from ..config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)

# Try to import OpenAI
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("OpenAI not available. Install with: pip install openai")


class OpenAIInsightGenerator:
    """Generate insights using OpenAI API."""
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize the OpenAI insight generator."""
        if not OPENAI_AVAILABLE:
            raise ImportError("OpenAI is not available. Install with: pip install openai")
        
        # Set API key
        if api_key:
            openai.api_key = api_key
        elif os.getenv('OPENAI_API_KEY'):
            openai.api_key = os.getenv('OPENAI_API_KEY')
        else:
            raise ValueError("OpenAI API key not provided. Set OPENAI_API_KEY environment variable or pass api_key parameter")
        
        self.model = config.openai.model
        self.max_tokens = config.openai.max_tokens
        self.temperature = config.openai.temperature
    
    def prepare_data_summary(self, df: pd.DataFrame, 
                           target_col: str = 'revenue',
                           date_col: str = 'timestamp') -> Dict[str, Any]:
        """Prepare a summary of the data for OpenAI analysis."""
        summary = {
            'data_shape': df.shape,
            'date_range': None,
            'target_metrics': {},
            'categorical_breakdown': {},
            'temporal_patterns': {},
            'anomalies': {}
        }
        
        try:
            # Date range
            if date_col in df.columns:
                df[date_col] = pd.to_datetime(df[date_col])
                summary['date_range'] = {
                    'start': df[date_col].min().isoformat(),
                    'end': df[date_col].max().isoformat(),
                    'duration_days': (df[date_col].max() - df[date_col].min()).days
                }
            
            # Target metrics
            if target_col in df.columns:
                summary['target_metrics'] = {
                    'total': float(df[target_col].sum()),
                    'mean': float(df[target_col].mean()),
                    'median': float(df[target_col].median()),
                    'std': float(df[target_col].std()),
                    'min': float(df[target_col].min()),
                    'max': float(df[target_col].max())
                }
            
            # Categorical breakdown
            categorical_cols = df.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                if col != date_col:
                    value_counts = df[col].value_counts().head(10).to_dict()
                    summary['categorical_breakdown'][col] = value_counts
            
            # Temporal patterns
            if date_col in df.columns and target_col in df.columns:
                # Monthly patterns
                df['month'] = df[date_col].dt.month
                monthly_avg = df.groupby('month')[target_col].mean().to_dict()
                summary['temporal_patterns']['monthly'] = monthly_avg
                
                # Day of week patterns
                df['day_of_week'] = df[date_col].dt.dayofweek
                daily_avg = df.groupby('day_of_week')[target_col].mean().to_dict()
                summary['temporal_patterns']['daily'] = daily_avg
            
            # Anomaly information
            if 'is_anomaly' in df.columns:
                anomaly_count = df['is_anomaly'].sum()
                anomaly_rate = (anomaly_count / len(df)) * 100
                summary['anomalies'] = {
                    'count': int(anomaly_count),
                    'rate': float(anomaly_rate)
                }
            
        except Exception as e:
            logger.error(f"Error preparing data summary: {e}")
            summary['error'] = str(e)
        
        return summary
    
    def generate_insights(self, df: pd.DataFrame, 
                         target_col: str = 'revenue',
                         date_col: str = 'timestamp',
                         context: str = "") -> List[str]:
        """Generate insights using OpenAI."""
        if not OPENAI_AVAILABLE or not config.openai.enabled:
            logger.warning("OpenAI not available or disabled, falling back to template insights")
            from .insights import generate_insights
            return generate_insights(df, target_col=target_col, date_col=date_col)
        
        try:
            # Prepare data summary
            data_summary = self.prepare_data_summary(df, target_col, date_col)
            
            # Create prompt
            prompt = self._create_prompt(data_summary, context)
            
            # Call OpenAI API
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a business intelligence analyst. Provide concise, actionable insights based on the data provided."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            # Parse response
            insights_text = response.choices[0].message.content.strip()
            insights = self._parse_insights(insights_text)
            
            logger.info(f"Generated {len(insights)} insights using OpenAI")
            return insights
            
        except Exception as e:
            logger.error(f"Error generating OpenAI insights: {e}")
            # Fallback to template insights
            from .insights import generate_insights
            return generate_insights(df, target_col=target_col, date_col=date_col)
    
    def _create_prompt(self, data_summary: Dict[str, Any], context: str = "") -> str:
        """Create a prompt for OpenAI."""
        prompt = f"""
        Analyze the following business data and provide 5-7 key insights. Focus on actionable business recommendations.

        Data Summary:
        - Dataset shape: {data_summary['data_shape']}
        - Date range: {data_summary['date_range']}
        - Target metrics: {data_summary['target_metrics']}
        - Categorical breakdown: {data_summary['categorical_breakdown']}
        - Temporal patterns: {data_summary['temporal_patterns']}
        - Anomalies: {data_summary['anomalies']}

        Context: {context}

        Please provide insights in the following format:
        1. [Insight 1]
        2. [Insight 2]
        ...

        Focus on:
        - Revenue trends and patterns
        - Seasonal variations
        - Top performing categories/regions
        - Anomalies and outliers
        - Business recommendations
        - Data quality observations
        """
        
        return prompt
    
    def _parse_insights(self, insights_text: str) -> List[str]:
        """Parse insights from OpenAI response."""
        insights = []
        
        # Split by numbered list
        lines = insights_text.split('\n')
        
        for line in lines:
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith('-')):
                # Remove numbering and bullet points
                insight = re.sub(r'^\d+\.\s*', '', line)
                insight = re.sub(r'^-\s*', '', insight)
                if insight:
                    insights.append(insight)
        
        # If no numbered insights found, split by sentences
        if not insights:
            sentences = insights_text.split('.')
            for sentence in sentences:
                sentence = sentence.strip()
                if sentence and len(sentence) > 20:  # Filter out very short sentences
                    insights.append(sentence + '.')
        
        return insights[:7]  # Limit to 7 insights
    
    def generate_forecast_insights(self, historical_df: pd.DataFrame, 
                                 forecast_df: pd.DataFrame,
                                 target_col: str = 'revenue') -> List[str]:
        """Generate insights specifically for forecasting results."""
        if not OPENAI_AVAILABLE or not config.openai.enabled:
            return self._generate_template_forecast_insights(historical_df, forecast_df, target_col)
        
        try:
            # Prepare forecast summary
            historical_mean = historical_df[target_col].mean()
            forecast_mean = forecast_df['yhat'].mean()
            growth_rate = ((forecast_mean - historical_mean) / historical_mean * 100) if historical_mean > 0 else 0
            
            forecast_summary = {
                'historical_mean': historical_mean,
                'forecast_mean': forecast_mean,
                'growth_rate': growth_rate,
                'forecast_periods': len(forecast_df),
                'confidence_interval': 'yhat_lower' in forecast_df.columns and 'yhat_upper' in forecast_df.columns
            }
            
            prompt = f"""
            Analyze the following forecasting results and provide 3-5 key insights:

            Historical Performance:
            - Average daily revenue: ${historical_mean:,.2f}

            Forecast Results:
            - Forecasted average daily revenue: ${forecast_mean:,.2f}
            - Growth rate: {growth_rate:+.1f}%
            - Forecast period: {len(forecast_df)} days
            - Confidence interval available: {forecast_summary['confidence_interval']}

            Please provide insights focusing on:
            - Revenue growth expectations
            - Business implications
            - Risk factors
            - Recommendations for management
            """
            
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a business forecasting analyst. Provide concise, actionable insights based on forecast results."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            insights_text = response.choices[0].message.content.strip()
            insights = self._parse_insights(insights_text)
            
            return insights
            
        except Exception as e:
            logger.error(f"Error generating forecast insights: {e}")
            return self._generate_template_forecast_insights(historical_df, forecast_df, target_col)
    
    def _generate_template_forecast_insights(self, historical_df: pd.DataFrame, 
                                           forecast_df: pd.DataFrame,
                                           target_col: str) -> List[str]:
        """Generate template-based forecast insights as fallback."""
        insights = []
        
        historical_mean = historical_df[target_col].mean()
        forecast_mean = forecast_df['yhat'].mean()
        growth_rate = ((forecast_mean - historical_mean) / historical_mean * 100) if historical_mean > 0 else 0
        
        if growth_rate > 5:
            insights.append(f"Strong growth expected: Revenue forecasted to increase by {growth_rate:.1f}%")
        elif growth_rate < -5:
            insights.append(f"Decline expected: Revenue forecasted to decrease by {abs(growth_rate):.1f}%")
        else:
            insights.append(f"Stable growth: Revenue forecasted to change by {growth_rate:+.1f}%")
        
        insights.append(f"Forecasted daily average: ${forecast_mean:,.2f} (vs historical ${historical_mean:,.2f})")
        insights.append(f"Forecast covers {len(forecast_df)} days")
        
        if 'yhat_lower' in forecast_df.columns and 'yhat_upper' in forecast_df.columns:
            insights.append("Confidence intervals available for risk assessment")
        
        return insights


def generate_openai_insights(df: pd.DataFrame, **kwargs) -> List[str]:
    """Convenience function to generate OpenAI insights."""
    if not OPENAI_AVAILABLE or not config.openai.enabled:
        from .insights import generate_insights
        return generate_insights(df, **kwargs)
    
    generator = OpenAIInsightGenerator()
    return generator.generate_insights(df, **kwargs)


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
        'region': np.random.choice(['North', 'South', 'East', 'West'], 365)
    })
    
    # Generate insights
    if OPENAI_AVAILABLE:
        generator = OpenAIInsightGenerator()
        insights = generator.generate_insights(df)
        
        print("OpenAI Generated Insights:")
        for i, insight in enumerate(insights, 1):
            print(f"{i}. {insight}")
    else:
        print("OpenAI not available, using template insights")
        from .insights import generate_insights
        insights = generate_insights(df)
        
        print("Template Generated Insights:")
        for i, insight in enumerate(insights, 1):
            print(f"{i}. {insight}")
