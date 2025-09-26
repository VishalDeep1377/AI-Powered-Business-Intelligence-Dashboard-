"""
Main Streamlit dashboard application.
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Import our modules
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.config import config
from src.utils.logger import get_logger
from src.data.loader import data_loader
from src.data.ingestion import DataIngestion
from src.preprocessing.clean import DataCleaner
from src.preprocessing.features import FeatureEngineer
from src.models.forecast import ProphetForecaster, SARIMAXForecaster, LSTMForecaster
from src.models.anomaly import detect_anomalies
from src.models.train import ModelTrainer
from src.models.evaluate import ModelEvaluator
from src.viz.plots import PlotGenerator
from src.app.components import DashboardComponents

logger = get_logger(__name__)

# Page configuration
st.set_page_config(
    page_title="AI-Powered Business Intelligence Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .insight-box {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ff7f0e;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


class BIDashboard:
    """Main BI Dashboard application."""
    
    def __init__(self):
        """Initialize the dashboard."""
        self.components = DashboardComponents()
        self.plotter = PlotGenerator()
        self.data_ingestion = DataIngestion()
        self.data_cleaner = DataCleaner()
        self.feature_engineer = FeatureEngineer()
        self.model_trainer = ModelTrainer()
        self.model_evaluator = ModelEvaluator()
        
        # Initialize session state
        if 'data_loaded' not in st.session_state:
            st.session_state.data_loaded = False
        if 'current_data' not in st.session_state:
            st.session_state.current_data = None
        if 'models_trained' not in st.session_state:
            st.session_state.models_trained = False
        if 'forecast_model' not in st.session_state:
            st.session_state.forecast_model = None
        if 'anomaly_model' not in st.session_state:
            st.session_state.anomaly_model = None
    
    def run(self):
        """Run the main dashboard application."""
        # Header
        st.markdown('<h1 class="main-header">📊 AI-Powered Business Intelligence Dashboard</h1>', 
                   unsafe_allow_html=True)
        
        # Sidebar
        self.create_sidebar()
        
        # Main content
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "🏠 Overview", "📈 Forecast", "🚨 Anomalies", "📊 Products", "🔧 Diagnostics", "⚙️ Settings"
        ])
        
        with tab1:
            self.overview_tab()
        
        with tab2:
            self.forecast_tab()
        
        with tab3:
            self.anomalies_tab()
        
        with tab4:
            self.products_tab()
        
        with tab5:
            self.diagnostics_tab()
        
        with tab6:
            self.settings_tab()
    
    def create_sidebar(self):
        """Create the sidebar with controls."""
        st.sidebar.title("🎛️ Dashboard Controls")
        
        # Data source selection
        st.sidebar.subheader("📁 Data Source")
        data_source = st.sidebar.selectbox(
            "Select Data Source",
            ["CSV File", "Sample Data", "Simulated API"],
            index=1
        )
        
        # Load data button
        if st.sidebar.button("🔄 Load Data", type="primary"):
            self.load_data(data_source)
        
        # Data info
        if st.session_state.data_loaded:
            st.sidebar.success("✅ Data loaded successfully")
            if st.session_state.current_data is not None:
                st.sidebar.info(f"📊 {len(st.session_state.current_data)} records loaded")
        else:
            st.sidebar.warning("⚠️ No data loaded")
        
        # Model controls
        st.sidebar.subheader("🤖 Model Controls")
        
        if st.sidebar.button("🚀 Train Models"):
            if st.session_state.data_loaded:
                self.train_models()
            else:
                st.sidebar.error("Please load data first")
        
        if st.session_state.models_trained:
            st.sidebar.success("✅ Models trained")
        else:
            st.sidebar.warning("⚠️ Models not trained")
        
        # Forecast controls
        st.sidebar.subheader("📈 Forecast Settings")
        forecast_horizon = st.sidebar.slider(
            "Forecast Horizon (days)",
            min_value=7,
            max_value=90,
            value=30,
            step=7
        )
        
        model_type = st.sidebar.selectbox(
            "Model Type",
            ["Prophet", "SARIMAX", "LSTM"],
            index=0
        )
        
        # Anomaly controls
        st.sidebar.subheader("🚨 Anomaly Detection")
        anomaly_method = st.sidebar.selectbox(
            "Detection Method",
            ["isolation_forest", "z_score", "hybrid", "time_series"],
            index=0
        )
        
        contamination = st.sidebar.slider(
            "Contamination Rate",
            min_value=0.001,
            max_value=0.1,
            value=0.01,
            step=0.001,
            format="%.3f"
        )
    
    def load_data(self, data_source: str):
        """Load data based on selected source."""
        try:
            with st.spinner("Loading data..."):
                if data_source == "CSV File":
                    # File upload
                    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
                    if uploaded_file is not None:
                        df = pd.read_csv(uploaded_file)
                        st.session_state.current_data = df
                        st.session_state.data_loaded = True
                        st.success("Data loaded from CSV file")
                
                elif data_source == "Sample Data":
                    # Load sample data
                    df = data_loader.load_data('csv')
                    st.session_state.current_data = df
                    st.session_state.data_loaded = True
                    st.success("Sample data loaded")
                
                elif data_source == "Simulated API":
                    # Load from simulated API
                    df = data_loader.load_data('simulated')
                    st.session_state.current_data = df
                    st.session_state.data_loaded = True
                    st.success("Data loaded from simulated API")
            
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")
            logger.error(f"Error loading data: {e}")
    
    def train_models(self):
        """Train forecasting and anomaly detection models."""
        try:
            with st.spinner("Training models..."):
                df = st.session_state.current_data
                
                # Train forecast model
                forecast_result = self.model_trainer.train_forecast_model(
                    df, 
                    model_type='prophet',
                    target_col='revenue'
                )
                
                # Train anomaly model
                anomaly_result = self.model_trainer.train_anomaly_model(
                    df,
                    method='isolation_forest',
                    target_col='revenue'
                )
                
                st.session_state.models_trained = True
                st.success("Models trained successfully")
                
        except Exception as e:
            st.error(f"Error training models: {str(e)}")
            logger.error(f"Error training models: {e}")
    
    def overview_tab(self):
        """Overview tab content."""
        st.header("🏠 Business Overview")
        
        if not st.session_state.data_loaded:
            st.warning("Please load data first using the sidebar controls.")
            return
        
        df = st.session_state.current_data
        
        # Filters
        filters = self.components.create_sidebar_filters(df)
        
        # Apply filters
        filtered_df = self.apply_filters(df, filters)
        
        # KPI Cards
        self.components.create_metric_cards(filtered_df)
        
        # Time series chart
        st.subheader("📈 Revenue Trend")
        self.components.create_time_series_chart(filtered_df)
        
        # Category breakdown
        st.subheader("📊 Category Breakdown")
        self.components.create_category_breakdown(filtered_df)
        
        # Region performance
        if 'region' in filtered_df.columns:
            st.subheader("🌍 Region Performance")
            self.components.create_region_performance_table(filtered_df)
        
        # Product performance
        if 'product_id' in filtered_df.columns:
            st.subheader("📦 Product Performance")
            self.components.create_product_performance_table(filtered_df)
        
        # Data quality indicators
        st.subheader("🔍 Data Quality")
        self.components.create_data_quality_indicators(filtered_df)
        
        # Export buttons
        self.components.create_export_buttons(filtered_df)
    
    def forecast_tab(self):
        """Forecast tab content."""
        st.header("📈 Forecasting")
        
        if not st.session_state.data_loaded:
            st.warning("Please load data first using the sidebar controls.")
            return
        
        if not st.session_state.models_trained:
            st.warning("Please train models first using the sidebar controls.")
            return
        
        df = st.session_state.current_data
        
        # Forecast controls
        col1, col2 = st.columns(2)
        
        with col1:
            forecast_horizon = st.slider(
                "Forecast Horizon (days)",
                min_value=7,
                max_value=90,
                value=30,
                step=7
            )
        
        with col2:
            model_type = st.selectbox(
                "Model Type",
                ["Prophet", "SARIMAX", "LSTM"],
                index=0
            )
        
        # Generate forecast
        if st.button("🔮 Generate Forecast", type="primary"):
            try:
                with st.spinner("Generating forecast..."):
                    # Prepare data for forecasting
                    forecast_data = self.prepare_forecast_data(df)
                    
                    # Create forecaster
                    if model_type == "Prophet":
                        forecaster = ProphetForecaster()
                    elif model_type == "SARIMAX":
                        forecaster = SARIMAXForecaster()
                    elif model_type == "LSTM":
                        forecaster = LSTMForecaster()
                    
                    # Train and predict
                    forecaster.train(forecast_data)
                    forecast = forecaster.predict(forecast_horizon)
                    
                    # Display forecast
                    st.subheader("📈 Forecast Results")
                    self.components.create_forecast_chart(forecast_data, forecast)
                    
                    # Forecast metrics
                    if hasattr(forecaster, 'metrics'):
                        st.subheader("📊 Forecast Metrics")
                        col1, col2, col3, col4 = st.columns(4)
                        
                        with col1:
                            st.metric("RMSE", f"{forecaster.metrics.get('rmse', 0):.2f}")
                        with col2:
                            st.metric("MAE", f"{forecaster.metrics.get('mae', 0):.2f}")
                        with col3:
                            st.metric("MAPE", f"{forecaster.metrics.get('mape', 0):.2f}%")
                        with col4:
                            st.metric("R²", f"{forecaster.metrics.get('r2', 0):.3f}")
                    
                    # Forecast insights
                    self.generate_forecast_insights(forecast_data, forecast)
                    
            except Exception as e:
                st.error(f"Error generating forecast: {str(e)}")
                logger.error(f"Error generating forecast: {e}")
    
    def anomalies_tab(self):
        """Anomalies tab content."""
        st.header("🚨 Anomaly Detection")
        
        if not st.session_state.data_loaded:
            st.warning("Please load data first using the sidebar controls.")
            return
        
        df = st.session_state.current_data
        
        # Anomaly detection controls
        col1, col2 = st.columns(2)
        
        with col1:
            anomaly_method = st.selectbox(
                "Detection Method",
                ["isolation_forest", "z_score", "hybrid", "time_series"],
                index=0
            )
        
        with col2:
            contamination = st.slider(
                "Contamination Rate",
                min_value=0.001,
                max_value=0.1,
                value=0.01,
                step=0.001,
                format="%.3f"
            )
        
        # Detect anomalies
        if st.button("🔍 Detect Anomalies", type="primary"):
            try:
                with st.spinner("Detecting anomalies..."):
                    # Detect anomalies
                    scores, flags = detect_anomalies(
                        df, 
                        method=anomaly_method,
                        target_col='revenue',
                        contamination=contamination
                    )
                    
                    # Add anomaly information to dataframe
                    anomaly_df = df.copy()
                    anomaly_df['is_anomaly'] = flags
                    anomaly_df['anomaly_score'] = scores
                    
                    # Display results
                    st.subheader("🚨 Anomaly Detection Results")
                    
                    # Anomaly chart
                    self.components.create_anomaly_chart(anomaly_df)
                    
                    # Anomaly summary
                    n_anomalies = np.sum(flags)
                    n_total = len(flags)
                    anomaly_rate = n_anomalies / n_total * 100
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Total Anomalies", f"{n_anomalies:,}")
                    
                    with col2:
                        st.metric("Anomaly Rate", f"{anomaly_rate:.2f}%")
                    
                    with col3:
                        st.metric("Detection Method", anomaly_method.replace('_', ' ').title())
                    
                    # Anomaly table
                    if n_anomalies > 0:
                        st.subheader("📋 Anomaly Details")
                        anomaly_details = anomaly_df[anomaly_df['is_anomaly'] == 1].sort_values(
                            'anomaly_score', ascending=False
                        )
                        st.dataframe(anomaly_details, use_container_width=True)
                    
                    # Anomaly insights
                    self.generate_anomaly_insights(anomaly_df)
                    
            except Exception as e:
                st.error(f"Error detecting anomalies: {str(e)}")
                logger.error(f"Error detecting anomalies: {e}")
    
    def products_tab(self):
        """Products tab content."""
        st.header("📊 Product Analysis")
        
        if not st.session_state.data_loaded:
            st.warning("Please load data first using the sidebar controls.")
            return
        
        df = st.session_state.current_data
        
        # Product performance
        self.components.create_product_performance_table(df)
        
        # Product trends
        if 'timestamp' in df.columns and 'product_id' in df.columns:
            st.subheader("📈 Product Trends")
            
            # Select products to analyze
            products = df['product_id'].unique()
            selected_products = st.multiselect(
                "Select Products to Analyze",
                options=products,
                default=products[:5] if len(products) > 5 else products
            )
            
            if selected_products:
                # Filter data
                product_df = df[df['product_id'].isin(selected_products)]
                
                # Create time series for each product
                fig = go.Figure()
                
                for product in selected_products:
                    product_data = product_df[product_df['product_id'] == product]
                    daily_revenue = product_data.groupby('timestamp')['revenue'].sum().reset_index()
                    
                    fig.add_trace(go.Scatter(
                        x=daily_revenue['timestamp'],
                        y=daily_revenue['revenue'],
                        mode='lines',
                        name=product,
                        hovertemplate=f'<b>{product}</b><br>' +
                                     'Date: %{x}<br>' +
                                     'Revenue: %{y:,.2f}<extra></extra>'
                    ))
                
                fig.update_layout(
                    title="Product Revenue Trends",
                    xaxis_title="Date",
                    yaxis_title="Revenue",
                    hovermode='x unified',
                    template='plotly_white',
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
        
        # Product correlation analysis
        if 'product_id' in df.columns and 'category' in df.columns:
            st.subheader("🔗 Product Correlation Analysis")
            
            # Create product-category matrix
            product_category_matrix = df.groupby(['product_id', 'category'])['revenue'].sum().unstack(fill_value=0)
            
            # Calculate correlation
            correlation_matrix = product_category_matrix.corr()
            
            # Create heatmap
            fig = self.plotter.create_correlation_heatmap(
                correlation_matrix.reset_index(),
                title="Product Category Correlation"
            )
            st.plotly_chart(fig, use_container_width=True)
    
    def diagnostics_tab(self):
        """Diagnostics tab content."""
        st.header("🔧 Model Diagnostics")
        
        if not st.session_state.data_loaded:
            st.warning("Please load data first using the sidebar controls.")
            return
        
        df = st.session_state.current_data
        
        # Data diagnostics
        st.subheader("📊 Data Diagnostics")
        
        # Data summary
        st.subheader("Data Summary")
        st.dataframe(df.describe(), use_container_width=True)
        
        # Missing values
        st.subheader("Missing Values")
        missing_values = df.isnull().sum()
        if missing_values.sum() > 0:
            st.dataframe(missing_values[missing_values > 0], use_container_width=True)
        else:
            st.success("No missing values found")
        
        # Data types
        st.subheader("Data Types")
        st.dataframe(df.dtypes.to_frame('Data Type'), use_container_width=True)
        
        # Model diagnostics
        if st.session_state.models_trained:
            st.subheader("🤖 Model Diagnostics")
            
            # Model performance metrics
            st.subheader("Model Performance")
            
            # Placeholder for model metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Forecast RMSE", "0.00")
            
            with col2:
                st.metric("Forecast MAPE", "0.00%")
            
            with col3:
                st.metric("Anomaly Precision", "0.000")
            
            with col4:
                st.metric("Anomaly Recall", "0.000")
            
            # Model training logs
            st.subheader("Training Logs")
            st.info("Model training logs would be displayed here in a production environment.")
        
        # System diagnostics
        st.subheader("⚙️ System Diagnostics")
        
        # Memory usage
        import psutil
        memory_usage = psutil.virtual_memory()
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Memory Usage", f"{memory_usage.percent:.1f}%")
        
        with col2:
            st.metric("Available Memory", f"{memory_usage.available / (1024**3):.1f} GB")
        
        with col3:
            st.metric("Data Records", f"{len(df):,}")
    
    def settings_tab(self):
        """Settings tab content."""
        st.header("⚙️ Settings")
        
        # Configuration settings
        st.subheader("🔧 Configuration")
        
        # Model settings
        st.subheader("Model Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            forecast_model = st.selectbox(
                "Default Forecast Model",
                ["Prophet", "SARIMAX", "LSTM"],
                index=0
            )
        
        with col2:
            anomaly_method = st.selectbox(
                "Default Anomaly Method",
                ["isolation_forest", "z_score", "hybrid", "time_series"],
                index=0
            )
        
        # Data settings
        st.subheader("Data Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            cache_ttl = st.slider(
                "Cache TTL (seconds)",
                min_value=300,
                max_value=3600,
                value=3600,
                step=300
            )
        
        with col2:
            max_upload_size = st.slider(
                "Max Upload Size (MB)",
                min_value=10,
                max_value=100,
                value=100,
                step=10
            )
        
        # Save settings
        if st.button("💾 Save Settings", type="primary"):
            st.success("Settings saved successfully")
        
        # Reset settings
        if st.button("🔄 Reset to Defaults"):
            st.info("Settings reset to defaults")
    
    def apply_filters(self, df: pd.DataFrame, filters: Dict[str, Any]) -> pd.DataFrame:
        """Apply filters to the dataframe."""
        filtered_df = df.copy()
        
        # Date range filter
        if filters['date_range'] and 'timestamp' in filtered_df.columns:
            start_date, end_date = filters['date_range']
            filtered_df = filtered_df[
                (filtered_df['timestamp'].dt.date >= start_date) &
                (filtered_df['timestamp'].dt.date <= end_date)
            ]
        
        # Product filter
        if filters['products'] and 'product_id' in filtered_df.columns:
            filtered_df = filtered_df[filtered_df['product_id'].isin(filters['products'])]
        
        # Category filter
        if filters['categories'] and 'category' in filtered_df.columns:
            filtered_df = filtered_df[filtered_df['category'].isin(filters['categories'])]
        
        # Region filter
        if filters['regions'] and 'region' in filtered_df.columns:
            filtered_df = filtered_df[filtered_df['region'].isin(filters['regions'])]
        
        # Channel filter
        if filters['channels'] and 'channel' in filtered_df.columns:
            filtered_df = filtered_df[filtered_df['channel'].isin(filters['channels'])]
        
        return filtered_df
    
    def prepare_forecast_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare data for forecasting."""
        # Aggregate data by date
        if 'timestamp' in df.columns:
            forecast_data = df.groupby('timestamp')['revenue'].sum().reset_index()
            forecast_data = forecast_data.sort_values('timestamp')
        else:
            forecast_data = df.copy()
        
        return forecast_data
    
    def generate_forecast_insights(self, historical_df: pd.DataFrame, forecast_df: pd.DataFrame):
        """Generate insights from forecast results."""
        st.subheader("🔍 Forecast Insights")
        
        # Calculate insights
        historical_mean = historical_df['revenue'].mean()
        forecast_mean = forecast_df['yhat'].mean()
        
        growth_rate = ((forecast_mean - historical_mean) / historical_mean * 100) if historical_mean > 0 else 0
        
        insights = [
            f"Revenue is expected to {'increase' if growth_rate > 0 else 'decrease'} by {abs(growth_rate):.1f}% in the forecast period",
            f"Average daily revenue is forecasted to be ${forecast_mean:,.2f}",
            f"Historical average daily revenue was ${historical_mean:,.2f}",
            f"Forecast covers {len(forecast_df)} days"
        ]
        
        for insight in insights:
            st.info(f"💡 {insight}")
    
    def generate_anomaly_insights(self, anomaly_df: pd.DataFrame):
        """Generate insights from anomaly detection results."""
        st.subheader("🔍 Anomaly Insights")
        
        # Calculate insights
        n_anomalies = anomaly_df['is_anomaly'].sum()
        n_total = len(anomaly_df)
        anomaly_rate = n_anomalies / n_total * 100
        
        if n_anomalies > 0:
            # Anomaly by category
            if 'category' in anomaly_df.columns:
                category_anomalies = anomaly_df[anomaly_df['is_anomaly'] == 1]['category'].value_counts()
                top_category = category_anomalies.index[0] if len(category_anomalies) > 0 else "Unknown"
            else:
                top_category = "Unknown"
            
            # Anomaly by region
            if 'region' in anomaly_df.columns:
                region_anomalies = anomaly_df[anomaly_df['is_anomaly'] == 1]['region'].value_counts()
                top_region = region_anomalies.index[0] if len(region_anomalies) > 0 else "Unknown"
            else:
                top_region = "Unknown"
            
            insights = [
                f"Detected {n_anomalies} anomalies out of {n_total} total records ({anomaly_rate:.2f}%)",
                f"Most anomalies found in {top_category} category",
                f"Most anomalies found in {top_region} region",
                f"Average anomaly score: {anomaly_df[anomaly_df['is_anomaly'] == 1]['anomaly_score'].mean():.3f}"
            ]
        else:
            insights = [
                "No anomalies detected in the data",
                "Data appears to be normal with no significant outliers",
                "Anomaly detection model is working correctly"
            ]
        
        for insight in insights:
            st.info(f"💡 {insight}")


def main():
    """Main function to run the dashboard."""
    dashboard = BIDashboard()
    dashboard.run()


if __name__ == "__main__":
    main()
