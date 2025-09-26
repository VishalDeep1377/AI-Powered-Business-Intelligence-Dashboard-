"""
Visualization utilities for the BI dashboard.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, Any, List, Optional, Tuple
import streamlit as st

from ..utils.logger import get_logger

logger = get_logger(__name__)


class PlotGenerator:
    """Generate interactive plots for the dashboard."""
    
    def __init__(self):
        """Initialize the plot generator."""
        self.color_palette = px.colors.qualitative.Set3
    
    def create_time_series_plot(self, df: pd.DataFrame, 
                               x_col: str = 'timestamp',
                               y_col: str = 'revenue',
                               title: str = "Time Series",
                               show_forecast: bool = False,
                               forecast_df: pd.DataFrame = None,
                               show_anomalies: bool = False,
                               anomaly_df: pd.DataFrame = None) -> go.Figure:
        """Create an interactive time series plot."""
        fig = go.Figure()
        
        # Main time series
        fig.add_trace(go.Scatter(
            x=df[x_col],
            y=df[y_col],
            mode='lines',
            name='Actual',
            line=dict(color='#1f77b4', width=2),
            hovertemplate=f'<b>{y_col}</b><br>' +
                         'Date: %{x}<br>' +
                         'Value: %{y:,.2f}<extra></extra>'
        ))
        
        # Add forecast if provided
        if show_forecast and forecast_df is not None:
            fig.add_trace(go.Scatter(
                x=forecast_df['ds'],
                y=forecast_df['yhat'],
                mode='lines',
                name='Forecast',
                line=dict(color='#ff7f0e', width=2, dash='dash'),
                hovertemplate=f'<b>Forecast</b><br>' +
                             'Date: %{x}<br>' +
                             'Value: %{y:,.2f}<extra></extra>'
            ))
            
            # Add confidence interval if available
            if 'yhat_lower' in forecast_df.columns and 'yhat_upper' in forecast_df.columns:
                fig.add_trace(go.Scatter(
                    x=forecast_df['ds'],
                    y=forecast_df['yhat_upper'],
                    mode='lines',
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo='skip'
                ))
                
                fig.add_trace(go.Scatter(
                    x=forecast_df['ds'],
                    y=forecast_df['yhat_lower'],
                    mode='lines',
                    line=dict(width=0),
                    fill='tonexty',
                    fillcolor='rgba(255, 127, 14, 0.2)',
                    name='Confidence Interval',
                    hoverinfo='skip'
                ))
        
        # Add anomalies if provided
        if show_anomalies and anomaly_df is not None:
            anomaly_points = anomaly_df[anomaly_df['is_anomaly'] == 1]
            if len(anomaly_points) > 0:
                fig.add_trace(go.Scatter(
                    x=anomaly_points[x_col],
                    y=anomaly_points[y_col],
                    mode='markers',
                    name='Anomalies',
                    marker=dict(
                        color='red',
                        size=8,
                        symbol='x'
                    ),
                    hovertemplate=f'<b>Anomaly</b><br>' +
                                 'Date: %{x}<br>' +
                                 'Value: %{y:,.2f}<br>' +
                                 'Score: %{customdata}<extra></extra>',
                    customdata=anomaly_points.get('anomaly_score', [])
                ))
        
        # Update layout
        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title=y_col.replace('_', ' ').title(),
            hovermode='x unified',
            template='plotly_white',
            height=500,
            showlegend=True
        )
        
        return fig
    
    def create_forecast_plot(self, historical_df: pd.DataFrame,
                           forecast_df: pd.DataFrame,
                           x_col: str = 'timestamp',
                           y_col: str = 'revenue',
                           title: str = "Forecast Analysis") -> go.Figure:
        """Create a comprehensive forecast plot."""
        fig = go.Figure()
        
        # Historical data
        fig.add_trace(go.Scatter(
            x=historical_df[x_col],
            y=historical_df[y_col],
            mode='lines',
            name='Historical',
            line=dict(color='#1f77b4', width=2),
            hovertemplate=f'<b>Historical</b><br>' +
                         'Date: %{x}<br>' +
                         'Value: %{y:,.2f}<extra></extra>'
        ))
        
        # Forecast
        fig.add_trace(go.Scatter(
            x=forecast_df['ds'],
            y=forecast_df['yhat'],
            mode='lines',
            name='Forecast',
            line=dict(color='#ff7f0e', width=2, dash='dash'),
            hovertemplate=f'<b>Forecast</b><br>' +
                         'Date: %{x}<br>' +
                         'Value: %{y:,.2f}<extra></extra>'
        ))
        
        # Confidence interval
        if 'yhat_lower' in forecast_df.columns and 'yhat_upper' in forecast_df.columns:
            fig.add_trace(go.Scatter(
                x=forecast_df['ds'],
                y=forecast_df['yhat_upper'],
                mode='lines',
                line=dict(width=0),
                showlegend=False,
                hoverinfo='skip'
            ))
            
            fig.add_trace(go.Scatter(
                x=forecast_df['ds'],
                y=forecast_df['yhat_lower'],
                mode='lines',
                line=dict(width=0),
                fill='tonexty',
                fillcolor='rgba(255, 127, 14, 0.2)',
                name='Confidence Interval',
                hoverinfo='skip'
            ))
        
        # Update layout
        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title=y_col.replace('_', ' ').title(),
            hovermode='x unified',
            template='plotly_white',
            height=500
        )
        
        return fig
    
    def create_anomaly_plot(self, df: pd.DataFrame,
                          x_col: str = 'timestamp',
                          y_col: str = 'revenue',
                          anomaly_col: str = 'is_anomaly',
                          score_col: str = 'anomaly_score',
                          title: str = "Anomaly Detection") -> go.Figure:
        """Create an anomaly detection plot."""
        fig = go.Figure()
        
        # Normal points
        normal_df = df[df[anomaly_col] == 0]
        fig.add_trace(go.Scatter(
            x=normal_df[x_col],
            y=normal_df[y_col],
            mode='markers',
            name='Normal',
            marker=dict(color='#1f77b4', size=4),
            hovertemplate=f'<b>Normal</b><br>' +
                         'Date: %{x}<br>' +
                         'Value: %{y:,.2f}<extra></extra>'
        ))
        
        # Anomaly points
        anomaly_df = df[df[anomaly_col] == 1]
        if len(anomaly_df) > 0:
            fig.add_trace(go.Scatter(
                x=anomaly_df[x_col],
                y=anomaly_df[y_col],
                mode='markers',
                name='Anomaly',
                marker=dict(
                    color='red',
                    size=8,
                    symbol='x'
                ),
                hovertemplate=f'<b>Anomaly</b><br>' +
                             'Date: %{x}<br>' +
                             'Value: %{y:,.2f}<br>' +
                             'Score: %{customdata:.3f}<extra></extra>',
                customdata=anomaly_df[score_col] if score_col in anomaly_df.columns else []
            ))
        
        # Update layout
        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title=y_col.replace('_', ' ').title(),
            hovermode='closest',
            template='plotly_white',
            height=500
        )
        
        return fig
    
    def create_heatmap(self, df: pd.DataFrame,
                      x_col: str = 'region',
                      y_col: str = 'category',
                      value_col: str = 'revenue',
                      title: str = "Revenue Heatmap") -> go.Figure:
        """Create a heatmap visualization."""
        # Pivot data for heatmap
        pivot_df = df.groupby([x_col, y_col])[value_col].sum().reset_index()
        pivot_table = pivot_df.pivot(index=y_col, columns=x_col, values=value_col)
        
        fig = go.Figure(data=go.Heatmap(
            z=pivot_table.values,
            x=pivot_table.columns,
            y=pivot_table.index,
            colorscale='Blues',
            hovertemplate=f'<b>{x_col}</b>: %{{x}}<br>' +
                         f'<b>{y_col}</b>: %{{y}}<br>' +
                         f'<b>{value_col}</b>: %{{z:,.2f}}<extra></extra>'
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title=x_col.replace('_', ' ').title(),
            yaxis_title=y_col.replace('_', ' ').title(),
            template='plotly_white',
            height=400
        )
        
        return fig
    
    def create_bar_chart(self, df: pd.DataFrame,
                        x_col: str = 'category',
                        y_col: str = 'revenue',
                        title: str = "Revenue by Category",
                        color_col: str = None) -> go.Figure:
        """Create a bar chart."""
        if color_col:
            fig = px.bar(df, x=x_col, y=y_col, color=color_col,
                        title=title, template='plotly_white')
        else:
            fig = px.bar(df, x=x_col, y=y_col, title=title, template='plotly_white')
        
        fig.update_layout(
            height=400,
            xaxis_title=x_col.replace('_', ' ').title(),
            yaxis_title=y_col.replace('_', ' ').title()
        )
        
        return fig
    
    def create_pie_chart(self, df: pd.DataFrame,
                        names_col: str = 'category',
                        values_col: str = 'revenue',
                        title: str = "Revenue Distribution") -> go.Figure:
        """Create a pie chart."""
        fig = px.pie(df, names=names_col, values=values_col, title=title, template='plotly_white')
        fig.update_layout(height=400)
        return fig
    
    def create_scatter_plot(self, df: pd.DataFrame,
                           x_col: str = 'price',
                           y_col: str = 'revenue',
                           color_col: str = 'category',
                           size_col: str = 'quantity',
                           title: str = "Price vs Revenue") -> go.Figure:
        """Create a scatter plot."""
        fig = px.scatter(df, x=x_col, y=y_col, color=color_col, size=size_col,
                        title=title, template='plotly_white')
        
        fig.update_layout(
            height=500,
            xaxis_title=x_col.replace('_', ' ').title(),
            yaxis_title=y_col.replace('_', ' ').title()
        )
        
        return fig
    
    def create_metrics_dashboard(self, metrics: Dict[str, Any]) -> go.Figure:
        """Create a metrics dashboard with KPIs."""
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=list(metrics.keys())[:4],
            specs=[[{"type": "indicator"}, {"type": "indicator"}],
                   [{"type": "indicator"}, {"type": "indicator"}]]
        )
        
        # Add indicators
        positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
        for i, (metric_name, metric_value) in enumerate(list(metrics.items())[:4]):
            row, col = positions[i]
            
            fig.add_trace(go.Indicator(
                mode="number",
                value=metric_value,
                title={"text": metric_name.replace('_', ' ').title()},
                number={'font': {'size': 30}}
            ), row=row, col=col)
        
        fig.update_layout(
            title="Key Performance Indicators",
            template='plotly_white',
            height=400
        )
        
        return fig
    
    def create_correlation_heatmap(self, df: pd.DataFrame,
                                  numeric_cols: List[str] = None,
                                  title: str = "Correlation Matrix") -> go.Figure:
        """Create a correlation heatmap."""
        if numeric_cols is None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        corr_matrix = df[numeric_cols].corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale='RdBu',
            zmid=0,
            hovertemplate='<b>%{x}</b> vs <b>%{y}</b><br>' +
                         'Correlation: %{z:.3f}<extra></extra>'
        ))
        
        fig.update_layout(
            title=title,
            template='plotly_white',
            height=500
        )
        
        return fig
    
    def create_distribution_plot(self, df: pd.DataFrame,
                                col: str = 'revenue',
                                title: str = "Distribution") -> go.Figure:
        """Create a distribution plot."""
        fig = go.Figure()
        
        # Histogram
        fig.add_trace(go.Histogram(
            x=df[col],
            nbinsx=30,
            name='Histogram',
            opacity=0.7
        ))
        
        # Add mean line
        mean_val = df[col].mean()
        fig.add_vline(x=mean_val, line_dash="dash", line_color="red",
                     annotation_text=f"Mean: {mean_val:.2f}")
        
        fig.update_layout(
            title=title,
            xaxis_title=col.replace('_', ' ').title(),
            yaxis_title="Frequency",
            template='plotly_white',
            height=400
        )
        
        return fig


def create_kpi_cards(metrics: Dict[str, Any]) -> None:
    """Create KPI cards for Streamlit dashboard."""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Total Revenue",
            value=f"${metrics.get('total_revenue', 0):,.2f}",
            delta=f"{metrics.get('revenue_change', 0):.1f}%"
        )
    
    with col2:
        st.metric(
            label="Orders",
            value=f"{metrics.get('total_orders', 0):,}",
            delta=f"{metrics.get('orders_change', 0):.1f}%"
        )
    
    with col3:
        st.metric(
            label="Avg Order Value",
            value=f"${metrics.get('avg_order_value', 0):.2f}",
            delta=f"{metrics.get('aov_change', 0):.1f}%"
        )
    
    with col4:
        st.metric(
            label="Customers",
            value=f"{metrics.get('unique_customers', 0):,}",
            delta=f"{metrics.get('customers_change', 0):.1f}%"
        )


def create_insights_panel(insights: List[str]) -> None:
    """Create an insights panel for the dashboard."""
    st.subheader("🔍 Key Insights")
    
    for i, insight in enumerate(insights, 1):
        st.info(f"**{i}.** {insight}")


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
        'category': np.random.choice(['Electronics', 'Clothing', 'Books'], 100),
        'region': np.random.choice(['North', 'South', 'East', 'West'], 100)
    })
    
    # Create plots
    plotter = PlotGenerator()
    
    # Time series plot
    fig1 = plotter.create_time_series_plot(df, title="Revenue Over Time")
    fig1.show()
    
    # Bar chart
    category_revenue = df.groupby('category')['revenue'].sum().reset_index()
    fig2 = plotter.create_bar_chart(category_revenue, title="Revenue by Category")
    fig2.show()
    
    # Heatmap
    fig3 = plotter.create_heatmap(df, title="Revenue by Region and Category")
    fig3.show()
