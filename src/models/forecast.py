"""
Time series forecasting models (Prophet, SARIMAX, LSTM).
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from ..utils.logger import get_logger

logger = get_logger(__name__)

# Try to import optional dependencies
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    logger.warning("Prophet not available. Install with: pip install prophet")

try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    logger.warning("Statsmodels not available. Install with: pip install statsmodels")

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    from sklearn.preprocessing import MinMaxScaler
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    logger.warning("TensorFlow not available. Install with: pip install tensorflow")


class ProphetForecaster:
    """Prophet-based time series forecasting."""
    
    def __init__(self, **kwargs):
        """Initialize Prophet forecaster."""
        if not PROPHET_AVAILABLE:
            raise ImportError("Prophet is not available. Install with: pip install prophet")
        
        self.model = None
        self.forecast_df = None
        self.metrics = {}
        
        # Default Prophet parameters
        self.params = {
            'yearly_seasonality': True,
            'weekly_seasonality': True,
            'daily_seasonality': False,
            'seasonality_mode': 'additive',
            'changepoint_prior_scale': 0.05,
            'seasonality_prior_scale': 10.0,
            **kwargs
        }
    
    def prepare_data(self, df: pd.DataFrame, date_col: str, target_col: str) -> pd.DataFrame:
        """Prepare data for Prophet (requires 'ds' and 'y' columns)."""
        prophet_df = df[[date_col, target_col]].copy()
        prophet_df.columns = ['ds', 'y']
        
        # Remove any missing values
        prophet_df = prophet_df.dropna()
        
        # Ensure ds is datetime
        prophet_df['ds'] = pd.to_datetime(prophet_df['ds'])
        
        return prophet_df
    
    def train(self, df: pd.DataFrame, date_col: str = 'timestamp', target_col: str = 'revenue') -> 'ProphetForecaster':
        """Train the Prophet model."""
        logger.info("Training Prophet model")
        
        # Prepare data
        prophet_df = self.prepare_data(df, date_col, target_col)
        
        # Initialize and fit model
        self.model = Prophet(**self.params)
        
        # Add custom seasonalities if needed
        if len(prophet_df) > 365:
            self.model.add_seasonality(name='monthly', period=30.5, fourier_order=5)
        
        # Fit the model
        self.model.fit(prophet_df)
        
        logger.info("Prophet model trained successfully")
        return self
    
    def predict(self, periods: int, freq: str = 'D') -> pd.DataFrame:
        """Make predictions."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        logger.info(f"Making predictions for {periods} periods")
        
        # Create future dataframe
        future = self.model.make_future_dataframe(periods=periods, freq=freq)
        
        # Make predictions
        forecast = self.model.predict(future)
        
        # Store forecast
        self.forecast_df = forecast
        
        return forecast
    
    def get_forecast_components(self) -> pd.DataFrame:
        """Get forecast components (trend, seasonality, etc.)."""
        if self.forecast_df is None:
            raise ValueError("No forecast available. Call predict() first.")
        
        components = self.forecast_df[['ds', 'trend', 'yearly', 'weekly', 'monthly']].copy()
        return components
    
    def plot_forecast(self, figsize: Tuple[int, int] = (12, 8)) -> None:
        """Plot the forecast (requires matplotlib)."""
        if self.model is None or self.forecast_df is None:
            raise ValueError("Model or forecast not available.")
        
        try:
            import matplotlib.pyplot as plt
            
            fig = self.model.plot(self.forecast_df, figsize=figsize)
            plt.title('Prophet Forecast')
            plt.show()
        except ImportError:
            logger.warning("Matplotlib not available for plotting")


class SARIMAXForecaster:
    """SARIMAX-based time series forecasting."""
    
    def __init__(self, order: Tuple[int, int, int] = (1, 1, 1), 
                 seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 12)):
        """Initialize SARIMAX forecaster."""
        if not STATSMODELS_AVAILABLE:
            raise ImportError("Statsmodels is not available. Install with: pip install statsmodels")
        
        self.order = order
        self.seasonal_order = seasonal_order
        self.model = None
        self.forecast_df = None
        self.metrics = {}
    
    def prepare_data(self, df: pd.DataFrame, date_col: str, target_col: str) -> pd.Series:
        """Prepare data for SARIMAX."""
        ts_data = df.set_index(date_col)[target_col]
        
        # Remove missing values
        ts_data = ts_data.dropna()
        
        # Ensure proper frequency
        if not hasattr(ts_data.index, 'freq') or ts_data.index.freq is None:
            ts_data = ts_data.asfreq('D')
        
        return ts_data
    
    def find_best_params(self, ts_data: pd.Series, max_p: int = 3, max_q: int = 3, 
                        max_P: int = 2, max_Q: int = 2) -> Tuple[Tuple[int, int, int], Tuple[int, int, int, int]]:
        """Find best ARIMA parameters using grid search."""
        from itertools import product
        
        best_aic = float('inf')
        best_params = None
        
        p_values = range(0, max_p + 1)
        d_values = range(0, 2)
        q_values = range(0, max_q + 1)
        P_values = range(0, max_P + 1)
        D_values = range(0, 2)
        Q_values = range(0, max_Q + 1)
        s_values = [12]  # Monthly seasonality
        
        logger.info("Searching for best ARIMA parameters...")
        
        for p, d, q, P, D, Q, s in product(p_values, d_values, q_values, P_values, D_values, Q_values, s_values):
            try:
                model = ARIMA(ts_data, order=(p, d, q), seasonal_order=(P, D, Q, s))
                fitted_model = model.fit()
                
                if fitted_model.aic < best_aic:
                    best_aic = fitted_model.aic
                    best_params = ((p, d, q), (P, D, Q, s))
                    
            except:
                continue
        
        logger.info(f"Best parameters found: {best_params}")
        return best_params
    
    def train(self, df: pd.DataFrame, date_col: str = 'timestamp', target_col: str = 'revenue',
              auto_params: bool = True) -> 'SARIMAXForecaster':
        """Train the SARIMAX model."""
        logger.info("Training SARIMAX model")
        
        # Prepare data
        ts_data = self.prepare_data(df, date_col, target_col)
        
        # Find best parameters if auto_params is True
        if auto_params:
            self.order, self.seasonal_order = self.find_best_params(ts_data)
        
        # Fit the model
        self.model = ARIMA(ts_data, order=self.order, seasonal_order=self.seasonal_order)
        fitted_model = self.model.fit()
        
        logger.info(f"SARIMAX model trained with order={self.order}, seasonal_order={self.seasonal_order}")
        return self
    
    def predict(self, periods: int) -> pd.DataFrame:
        """Make predictions."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        logger.info(f"Making predictions for {periods} periods")
        
        # Get fitted model
        fitted_model = self.model.fit()
        
        # Make predictions
        forecast = fitted_model.forecast(steps=periods)
        conf_int = fitted_model.get_forecast(steps=periods).conf_int()
        
        # Create forecast dataframe
        last_date = fitted_model.data.dates[-1]
        future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=periods, freq='D')
        
        self.forecast_df = pd.DataFrame({
            'ds': future_dates,
            'yhat': forecast,
            'yhat_lower': conf_int.iloc[:, 0],
            'yhat_upper': conf_int.iloc[:, 1]
        })
        
        return self.forecast_df


class LSTMForecaster:
    """LSTM-based time series forecasting."""
    
    def __init__(self, sequence_length: int = 30, n_features: int = 1, 
                 n_units: int = 50, dropout: float = 0.2):
        """Initialize LSTM forecaster."""
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is not available. Install with: pip install tensorflow")
        
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.n_units = n_units
        self.dropout = dropout
        self.model = None
        self.scaler = MinMaxScaler()
        self.forecast_df = None
        self.metrics = {}
    
    def prepare_data(self, df: pd.DataFrame, date_col: str, target_col: str) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare data for LSTM."""
        # Extract time series
        ts_data = df.set_index(date_col)[target_col].values.reshape(-1, 1)
        
        # Scale the data
        ts_scaled = self.scaler.fit_transform(ts_data)
        
        # Create sequences
        X, y = [], []
        for i in range(self.sequence_length, len(ts_scaled)):
            X.append(ts_scaled[i-self.sequence_length:i])
            y.append(ts_scaled[i])
        
        return np.array(X), np.array(y)
    
    def build_model(self) -> None:
        """Build the LSTM model."""
        self.model = Sequential([
            LSTM(self.n_units, return_sequences=True, input_shape=(self.sequence_length, self.n_features)),
            Dropout(self.dropout),
            LSTM(self.n_units, return_sequences=False),
            Dropout(self.dropout),
            Dense(25),
            Dense(1)
        ])
        
        self.model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    
    def train(self, df: pd.DataFrame, date_col: str = 'timestamp', target_col: str = 'revenue',
              epochs: int = 100, batch_size: int = 32, validation_split: float = 0.2) -> 'LSTMForecaster':
        """Train the LSTM model."""
        logger.info("Training LSTM model")
        
        # Prepare data
        X, y = self.prepare_data(df, date_col, target_col)
        
        # Build model
        self.build_model()
        
        # Train the model
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=0
        )
        
        logger.info("LSTM model trained successfully")
        return self
    
    def predict(self, df: pd.DataFrame, periods: int, date_col: str = 'timestamp', 
                target_col: str = 'revenue') -> pd.DataFrame:
        """Make predictions."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        logger.info(f"Making predictions for {periods} periods")
        
        # Get last sequence for prediction
        ts_data = df.set_index(date_col)[target_col].values.reshape(-1, 1)
        ts_scaled = self.scaler.transform(ts_data)
        
        # Generate predictions
        predictions = []
        current_sequence = ts_scaled[-self.sequence_length:].reshape(1, self.sequence_length, 1)
        
        for _ in range(periods):
            pred = self.model.predict(current_sequence, verbose=0)
            predictions.append(pred[0, 0])
            
            # Update sequence
            current_sequence = np.append(current_sequence[:, 1:, :], pred.reshape(1, 1, 1), axis=1)
        
        # Inverse transform predictions
        predictions = self.scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()
        
        # Create forecast dataframe
        last_date = df[date_col].max()
        future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=periods, freq='D')
        
        self.forecast_df = pd.DataFrame({
            'ds': future_dates,
            'yhat': predictions
        })
        
        return self.forecast_df


class ForecastEvaluator:
    """Evaluate forecasting models."""
    
    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate forecasting metrics."""
        # Remove any NaN values
        mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        
        if len(y_true) == 0:
            return {'rmse': np.nan, 'mae': np.nan, 'mape': np.nan, 'smape': np.nan}
        
        # Calculate metrics
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        mae = np.mean(np.abs(y_true - y_pred))
        
        # MAPE (avoid division by zero)
        mape = np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100
        
        # SMAPE
        smape = np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred))) * 100
        
        return {
            'rmse': float(rmse),
            'mae': float(mae),
            'mape': float(mape),
            'smape': float(smape)
        }
    
    @staticmethod
    def walk_forward_validation(df: pd.DataFrame, model_class, train_size: int = 365, 
                               test_size: int = 30, **model_kwargs) -> Dict[str, Any]:
        """Perform walk-forward validation."""
        logger.info(f"Performing walk-forward validation (train_size={train_size}, test_size={test_size})")
        
        results = []
        total_periods = len(df) - train_size
        
        for i in range(0, total_periods, test_size):
            # Split data
            train_end = i + train_size
            test_start = train_end
            test_end = min(test_start + test_size, len(df))
            
            if test_end - test_start < test_size:
                break
            
            train_data = df.iloc[i:train_end]
            test_data = df.iloc[test_start:test_end]
            
            try:
                # Train model
                model = model_class(**model_kwargs)
                model.train(train_data)
                
                # Make predictions
                forecast = model.predict(len(test_data))
                
                # Calculate metrics
                y_true = test_data['revenue'].values
                y_pred = forecast['yhat'].values
                
                metrics = ForecastEvaluator.calculate_metrics(y_true, y_pred)
                results.append(metrics)
                
            except Exception as e:
                logger.warning(f"Error in fold {i//test_size + 1}: {e}")
                continue
        
        # Aggregate results
        if results:
            avg_metrics = {}
            for metric in results[0].keys():
                avg_metrics[metric] = np.mean([r[metric] for r in results if not np.isnan(r[metric])])
            
            return {
                'avg_metrics': avg_metrics,
                'fold_results': results,
                'n_folds': len(results)
            }
        else:
            return {'avg_metrics': {}, 'fold_results': [], 'n_folds': 0}


def create_forecaster(model_type: str, **kwargs):
    """Factory function to create forecasters."""
    if model_type.lower() == 'prophet':
        return ProphetForecaster(**kwargs)
    elif model_type.lower() == 'sarimax':
        return SARIMAXForecaster(**kwargs)
    elif model_type.lower() == 'lstm':
        return LSTMForecaster(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # Example usage
    import pandas as pd
    import numpy as np
    
    # Create sample data
    dates = pd.date_range('2022-01-01', periods=365, freq='D')
    revenue = 1000 + 50 * np.sin(2 * np.pi * np.arange(365) / 365) + np.random.normal(0, 100, 365)
    
    df = pd.DataFrame({
        'timestamp': dates,
        'revenue': revenue
    })
    
    # Test Prophet
    if PROPHET_AVAILABLE:
        prophet = ProphetForecaster()
        prophet.train(df)
        forecast = prophet.predict(30)
        print("Prophet forecast shape:", forecast.shape)
    
    # Test SARIMAX
    if STATSMODELS_AVAILABLE:
        sarimax = SARIMAXForecaster()
        sarimax.train(df)
        forecast = sarimax.predict(30)
        print("SARIMAX forecast shape:", forecast.shape)
