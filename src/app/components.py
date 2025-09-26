"""
Reusable Streamlit components for the dashboard.
"""

import streamlit as st
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..utils.logger import get_logger
from ..viz.plots import PlotGenerator

logger = get_logger(__name__)


class DashboardComponents:
    """Reusable dashboard components."""
    
    def __init__(self):
        """Initialize dashboard components."""
        self.plotter = PlotGenerator()
    
    def create_sidebar_filters(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Create sidebar filters for data selection."""
        st.sidebar.header("🔧 Filters")
        
        # Date range filter
        if 'timestamp' in df.columns:
            min_date = df['timestamp'].min().date()
            max_date = df['timestamp'].max().date()
            
            date_range = st.sidebar.date_input(
                "Select Date Range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date
            )
        else:
            date_range = None
        
        # Product filter
        if 'product_id' in df.columns:
            products = df['product_id'].unique()
            selected_products = st.sidebar.multiselect(
                "Select Products",
                options=products,
                default=products[:5] if len(products) > 5 else products
            )
        else:
            selected_products = None
        
        # Category filter
        if 'category' in df.columns:
            categories = df['category'].unique()
            selected_categories = st.sidebar.multiselect(
                "Select Categories",
                options=categories,
                default=categories
            )
        else:
            selected_categories = None
        
        # Region filter
        if 'region' in df.columns:
            regions = df['region'].unique()
            selected_regions = st.sidebar.multiselect(
                "Select Regions",
                options=regions,
                default=regions
            )
        else:
            selected_regions = None
        
        # Channel filter
        if 'channel' in df.columns:
            channels = df['channel'].unique()
            selected_channels = st.sidebar.multiselect(
                "Select Channels",
                options=channels,
                default=channels
            )
        else:
            selected_channels = None
        
        return {
            'date_range': date_range,
            'products': selected_products,
            'categories': selected_categories,
            'regions': selected_regions,
            'channels': selected_channels
        }
    
    def create_metric_cards(self, df: pd.DataFrame, 
                           target_col: str = 'revenue') -> Dict[str, Any]:
        """Create metric cards for KPIs."""
        # Calculate metrics
        total_revenue = df[target_col].sum()
        total_orders = df['order_id'].nunique() if 'order_id' in df.columns else len(df)
        avg_order_value = total_revenue / total_orders if total_orders > 0 else 0
        unique_customers = df['customer_id'].nunique() if 'customer_id' in df.columns else 0
        
        # Calculate changes (if we have historical data)
        if 'timestamp' in df.columns and len(df) > 1:
            # Split data into two periods
            mid_point = len(df) // 2
            first_half = df.iloc[:mid_point]
            second_half = df.iloc[mid_point:]
            
            first_half_revenue = first_half[target_col].sum()
            second_half_revenue = second_half[target_col].sum()
            
            revenue_change = ((second_half_revenue - first_half_revenue) / first_half_revenue * 100) if first_half_revenue > 0 else 0
        else:
            revenue_change = 0
        
        # Create columns for metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="💰 Total Revenue",
                value=f"${total_revenue:,.2f}",
                delta=f"{revenue_change:+.1f}%" if revenue_change != 0 else None
            )
        
        with col2:
            st.metric(
                label="📦 Total Orders",
                value=f"{total_orders:,}",
                delta=None
            )
        
        with col3:
            st.metric(
                label="💵 Avg Order Value",
                value=f"${avg_order_value:.2f}",
                delta=None
            )
        
        with col4:
            st.metric(
                label="👥 Unique Customers",
                value=f"{unique_customers:,}",
                delta=None
            )
        
        return {
            'total_revenue': total_revenue,
            'total_orders': total_orders,
            'avg_order_value': avg_order_value,
            'unique_customers': unique_customers,
            'revenue_change': revenue_change
        }
    
    def create_time_series_chart(self, df: pd.DataFrame,
                                x_col: str = 'timestamp',
                                y_col: str = 'revenue',
                                title: str = "Revenue Over Time",
                                show_forecast: bool = False,
                                forecast_df: pd.DataFrame = None) -> None:
        """Create a time series chart."""
        fig = self.plotter.create_time_series_plot(
            df, x_col, y_col, title, show_forecast, forecast_df
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def create_forecast_chart(self, historical_df: pd.DataFrame,
                             forecast_df: pd.DataFrame,
                             x_col: str = 'timestamp',
                             y_col: str = 'revenue') -> None:
        """Create a forecast chart."""
        fig = self.plotter.create_forecast_plot(
            historical_df, forecast_df, x_col, y_col
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def create_anomaly_chart(self, df: pd.DataFrame,
                            x_col: str = 'timestamp',
                            y_col: str = 'revenue',
                            anomaly_col: str = 'is_anomaly',
                            score_col: str = 'anomaly_score') -> None:
        """Create an anomaly detection chart."""
        fig = self.plotter.create_anomaly_plot(
            df, x_col, y_col, anomaly_col, score_col
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def create_heatmap(self, df: pd.DataFrame,
                      x_col: str = 'region',
                      y_col: str = 'category',
                      value_col: str = 'revenue') -> None:
        """Create a heatmap visualization."""
        fig = self.plotter.create_heatmap(df, x_col, y_col, value_col)
        st.plotly_chart(fig, use_container_width=True)
    
    def create_product_performance_table(self, df: pd.DataFrame) -> None:
        """Create a product performance table."""
        if 'product_id' not in df.columns:
            st.warning("Product ID column not found in data")
            return
        
        # Calculate product metrics
        product_metrics = df.groupby('product_id').agg({
            'revenue': ['sum', 'mean', 'count'],
            'quantity': 'sum',
            'price': 'mean'
        }).round(2)
        
        # Flatten column names
        product_metrics.columns = ['Total Revenue', 'Avg Revenue', 'Order Count', 
                                 'Total Quantity', 'Avg Price']
        
        # Sort by total revenue
        product_metrics = product_metrics.sort_values('Total Revenue', ascending=False)
        
        # Display table
        st.subheader("📊 Top Products by Revenue")
        st.dataframe(product_metrics.head(10), use_container_width=True)
    
    def create_region_performance_table(self, df: pd.DataFrame) -> None:
        """Create a region performance table."""
        if 'region' not in df.columns:
            st.warning("Region column not found in data")
            return
        
        # Calculate region metrics
        region_metrics = df.groupby('region').agg({
            'revenue': ['sum', 'mean', 'count'],
            'customer_id': 'nunique',
            'product_id': 'nunique'
        }).round(2)
        
        # Flatten column names
        region_metrics.columns = ['Total Revenue', 'Avg Revenue', 'Order Count',
                                'Unique Customers', 'Unique Products']
        
        # Sort by total revenue
        region_metrics = region_metrics.sort_values('Total Revenue', ascending=False)
        
        # Display table
        st.subheader("🌍 Region Performance")
        st.dataframe(region_metrics, use_container_width=True)
    
    def create_category_breakdown(self, df: pd.DataFrame) -> None:
        """Create a category breakdown visualization."""
        if 'category' not in df.columns:
            st.warning("Category column not found in data")
            return
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Bar chart
            category_revenue = df.groupby('category')['revenue'].sum().reset_index()
            fig_bar = self.plotter.create_bar_chart(
                category_revenue, 'category', 'revenue', "Revenue by Category"
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        
        with col2:
            # Pie chart
            fig_pie = self.plotter.create_pie_chart(
                category_revenue, 'category', 'revenue', "Revenue Distribution"
            )
            st.plotly_chart(fig_pie, use_container_width=True)
    
    def create_insights_panel(self, insights: List[str]) -> None:
        """Create an insights panel."""
        st.subheader("🔍 Key Insights")
        
        for i, insight in enumerate(insights, 1):
            st.info(f"**{i}.** {insight}")
    
    def create_model_performance_metrics(self, metrics: Dict[str, Any]) -> None:
        """Create model performance metrics display."""
        st.subheader("📈 Model Performance")
        
        if 'forecast_metrics' in metrics:
            forecast_metrics = metrics['forecast_metrics']
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("RMSE", f"{forecast_metrics.get('rmse', 0):.2f}")
            
            with col2:
                st.metric("MAE", f"{forecast_metrics.get('mae', 0):.2f}")
            
            with col3:
                st.metric("MAPE", f"{forecast_metrics.get('mape', 0):.2f}%")
            
            with col4:
                st.metric("R²", f"{forecast_metrics.get('r2', 0):.3f}")
        
        if 'anomaly_metrics' in metrics:
            anomaly_metrics = metrics['anomaly_metrics']
            
            st.subheader("🚨 Anomaly Detection Performance")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Precision", f"{anomaly_metrics.get('precision', 0):.3f}")
            
            with col2:
                st.metric("Recall", f"{anomaly_metrics.get('recall', 0):.3f}")
            
            with col3:
                st.metric("F1 Score", f"{anomaly_metrics.get('f1_score', 0):.3f}")
            
            with col4:
                st.metric("Accuracy", f"{anomaly_metrics.get('accuracy', 0):.3f}")
    
    def create_data_quality_indicators(self, df: pd.DataFrame) -> None:
        """Create data quality indicators."""
        st.subheader("🔍 Data Quality")
        
        # Calculate quality metrics
        total_records = len(df)
        missing_values = df.isnull().sum().sum()
        duplicate_records = df.duplicated().sum()
        completeness = ((total_records - missing_values) / total_records * 100) if total_records > 0 else 0
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Records", f"{total_records:,}")
        
        with col2:
            st.metric("Missing Values", f"{missing_values:,}")
        
        with col3:
            st.metric("Duplicate Records", f"{duplicate_records:,}")
        
        with col4:
            st.metric("Completeness", f"{completeness:.1f}%")
    
    def create_export_buttons(self, df: pd.DataFrame) -> None:
        """Create export buttons for data."""
        st.subheader("📥 Export Data")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # CSV export
            csv = df.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name=f"data_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        
        with col2:
            # JSON export
            json_data = df.to_json(orient='records', date_format='iso')
            st.download_button(
                label="Download JSON",
                data=json_data,
                file_name=f"data_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )
        
        with col3:
            # Excel export
            # Note: This requires openpyxl to be installed
            try:
                import io
                output = io.BytesIO()
                with pd.ExcelWriter(output, engine='openpyxl') as writer:
                    df.to_excel(writer, sheet_name='Data', index=False)
                excel_data = output.getvalue()
                
                st.download_button(
                    label="Download Excel",
                    data=excel_data,
                    file_name=f"data_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
            except ImportError:
                st.warning("Excel export requires openpyxl. Install with: pip install openpyxl")


def create_loading_spinner(message: str = "Loading..."):
    """Create a loading spinner context manager."""
    return st.spinner(message)


def create_error_message(error: Exception, context: str = ""):
    """Create a styled error message."""
    st.error(f"❌ Error {context}: {str(error)}")
    logger.error(f"Error {context}: {str(error)}")


def create_success_message(message: str):
    """Create a styled success message."""
    st.success(f"✅ {message}")


def create_warning_message(message: str):
    """Create a styled warning message."""
    st.warning(f"⚠️ {message}")


def create_info_message(message: str):
    """Create a styled info message."""
    st.info(f"ℹ️ {message}")


if __name__ == "__main__":
    # Example usage
    import pandas as pd
    import numpy as np
    
    # Create sample data
    dates = pd.date_range('2022-01-01', periods=100, freq='D')
    revenue = 1000 + 50 * np.sin(2 * np.pi * np.arange(100) / 365) + np.random.normal(0, 100, 100)
    
    df = pd.DataFrame({
        'timestamp': dates,
        'revenue': revenue,
        'order_id': [f'ORD_{i:06d}' for i in range(100)],
        'customer_id': [f'CUST_{i:05d}' for i in range(100)],
        'product_id': np.random.choice(['PROD_001', 'PROD_002', 'PROD_003'], 100),
        'category': np.random.choice(['Electronics', 'Clothing', 'Books'], 100),
        'region': np.random.choice(['North', 'South', 'East', 'West'], 100),
        'channel': np.random.choice(['web', 'mobile', 'store'], 100)
    })
    
    # Test components
    components = DashboardComponents()
    
    # Test metric cards
    metrics = components.create_metric_cards(df)
    print("Metrics:", metrics)
    
    # Test product performance table
    components.create_product_performance_table(df)
    
    # Test region performance table
    components.create_region_performance_table(df)
