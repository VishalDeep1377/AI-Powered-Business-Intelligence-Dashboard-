"""
Model training pipeline and utilities.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime, timedelta
import joblib
import json
from pathlib import Path

from ..config import config
from ..utils.logger import get_logger
from .forecast import ProphetForecaster, SARIMAXForecaster, LSTMForecaster, ForecastEvaluator
from .anomaly import IsolationForestDetector, ZScoreDetector, HybridAnomalyDetector, TimeSeriesAnomalyDetector

logger = get_logger(__name__)


class ModelTrainer:
    """Handle model training and evaluation."""
    
    def __init__(self, model_dir: str = "models"):
        """Initialize the model trainer."""
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        self.training_history = []
    
    def train_forecast_model(self, df: pd.DataFrame, model_type: str = 'prophet',
                           target_col: str = 'revenue', date_col: str = 'timestamp',
                           forecast_horizon: int = 30, **kwargs) -> Dict[str, Any]:
        """Train a forecasting model."""
        logger.info(f"Training {model_type} forecasting model")
        
        # Prepare data
        df_clean = self._prepare_forecast_data(df, target_col, date_col)
        
        # Initialize model
        if model_type.lower() == 'prophet':
            model = ProphetForecaster(**kwargs)
        elif model_type.lower() == 'sarimax':
            model = SARIMAXForecaster(**kwargs)
        elif model_type.lower() == 'lstm':
            model = LSTMForecaster(**kwargs)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Train model
        start_time = datetime.now()
        model.train(df_clean, date_col, target_col)
        training_time = (datetime.now() - start_time).total_seconds()
        
        # Make predictions
        forecast = model.predict(forecast_horizon)
        
        # Evaluate model
        evaluation = self._evaluate_forecast_model(df_clean, model, target_col, date_col)
        
        # Save model
        model_path = self._save_forecast_model(model, model_type, target_col)
        
        # Store training info
        training_info = {
            'model_type': model_type,
            'target_col': target_col,
            'training_time': training_time,
            'model_path': str(model_path),
            'evaluation': evaluation,
            'forecast_horizon': forecast_horizon,
            'training_date': datetime.now().isoformat(),
            'data_shape': df_clean.shape
        }
        
        self.training_history.append(training_info)
        
        logger.info(f"Forecast model training completed in {training_time:.2f} seconds")
        return training_info
    
    def train_anomaly_model(self, df: pd.DataFrame, method: str = 'isolation_forest',
                          target_col: str = 'revenue', **kwargs) -> Dict[str, Any]:
        """Train an anomaly detection model."""
        logger.info(f"Training {method} anomaly detection model")
        
        # Initialize model
        if method == 'isolation_forest':
            model = IsolationForestDetector(**kwargs)
        elif method == 'z_score':
            model = ZScoreDetector(**kwargs)
        elif method == 'hybrid':
            model = HybridAnomalyDetector(**kwargs)
        elif method == 'time_series':
            model = TimeSeriesAnomalyDetector(**kwargs)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Train model
        start_time = datetime.now()
        if method == 'time_series':
            model.fit(df, target_col)
        else:
            model.fit(df)
        training_time = (datetime.now() - start_time).total_seconds()
        
        # Detect anomalies
        scores, flags = model.predict(df, target_col if method == 'time_series' else None)
        
        # Evaluate model
        evaluation = self._evaluate_anomaly_model(df, scores, flags, target_col)
        
        # Save model
        model_path = self._save_anomaly_model(model, method, target_col)
        
        # Store training info
        training_info = {
            'model_type': 'anomaly_detection',
            'method': method,
            'target_col': target_col,
            'training_time': training_time,
            'model_path': str(model_path),
            'evaluation': evaluation,
            'training_date': datetime.now().isoformat(),
            'data_shape': df.shape
        }
        
        self.training_history.append(training_info)
        
        logger.info(f"Anomaly model training completed in {training_time:.2f} seconds")
        return training_info
    
    def _prepare_forecast_data(self, df: pd.DataFrame, target_col: str, date_col: str) -> pd.DataFrame:
        """Prepare data for forecasting."""
        # Ensure proper data types
        df_clean = df.copy()
        df_clean[date_col] = pd.to_datetime(df_clean[date_col])
        
        # Sort by date
        df_clean = df_clean.sort_values(date_col)
        
        # Remove missing values in target column
        df_clean = df_clean.dropna(subset=[target_col])
        
        # Ensure target column is numeric
        df_clean[target_col] = pd.to_numeric(df_clean[target_col], errors='coerce')
        df_clean = df_clean.dropna(subset=[target_col])
        
        return df_clean
    
    def _evaluate_forecast_model(self, df: pd.DataFrame, model, target_col: str, 
                               date_col: str) -> Dict[str, Any]:
        """Evaluate forecasting model using walk-forward validation."""
        try:
            # Perform walk-forward validation
            validation_results = ForecastEvaluator.walk_forward_validation(
                df, type(model), train_size=365, test_size=30
            )
            
            return validation_results
        except Exception as e:
            logger.warning(f"Error in forecast evaluation: {e}")
            return {'error': str(e)}
    
    def _evaluate_anomaly_model(self, df: pd.DataFrame, scores: np.ndarray, 
                              flags: np.ndarray, target_col: str) -> Dict[str, Any]:
        """Evaluate anomaly detection model."""
        try:
            # Basic statistics
            n_anomalies = np.sum(flags)
            n_total = len(flags)
            anomaly_rate = n_anomalies / n_total if n_total > 0 else 0
            
            # Score statistics
            score_stats = {
                'mean': float(np.nanmean(scores)),
                'std': float(np.nanstd(scores)),
                'min': float(np.nanmin(scores)),
                'max': float(np.nanmax(scores))
            }
            
            # Anomaly distribution by time (if timestamp available)
            if 'timestamp' in df.columns:
                anomaly_df = df[flags == 1].copy()
                if len(anomaly_df) > 0:
                    anomaly_df['timestamp'] = pd.to_datetime(anomaly_df['timestamp'])
                    time_distribution = anomaly_df.groupby(anomaly_df['timestamp'].dt.date).size().to_dict()
                else:
                    time_distribution = {}
            else:
                time_distribution = {}
            
            return {
                'anomaly_count': int(n_anomalies),
                'anomaly_rate': float(anomaly_rate),
                'score_statistics': score_stats,
                'time_distribution': time_distribution
            }
        except Exception as e:
            logger.warning(f"Error in anomaly evaluation: {e}")
            return {'error': str(e)}
    
    def _save_forecast_model(self, model, model_type: str, target_col: str) -> Path:
        """Save forecasting model to disk."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_filename = f"forecast_{model_type}_{target_col}_{timestamp}.joblib"
        model_path = self.model_dir / model_filename
        
        # Save model
        joblib.dump(model, model_path)
        
        # Save metadata
        metadata = {
            'model_type': model_type,
            'target_col': target_col,
            'training_date': datetime.now().isoformat(),
            'model_file': model_filename
        }
        
        metadata_path = model_path.with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Forecast model saved to {model_path}")
        return model_path
    
    def _save_anomaly_model(self, model, method: str, target_col: str) -> Path:
        """Save anomaly detection model to disk."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_filename = f"anomaly_{method}_{target_col}_{timestamp}.joblib"
        model_path = self.model_dir / model_filename
        
        # Save model
        joblib.dump(model, model_path)
        
        # Save metadata
        metadata = {
            'model_type': 'anomaly_detection',
            'method': method,
            'target_col': target_col,
            'training_date': datetime.now().isoformat(),
            'model_file': model_filename
        }
        
        metadata_path = model_path.with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Anomaly model saved to {model_path}")
        return model_path
    
    def load_model(self, model_path: str) -> Any:
        """Load a trained model from disk."""
        model_path = Path(model_path)
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        model = joblib.load(model_path)
        logger.info(f"Model loaded from {model_path}")
        return model
    
    def get_training_history(self) -> List[Dict[str, Any]]:
        """Get training history."""
        return self.training_history.copy()
    
    def retrain_model(self, df: pd.DataFrame, model_type: str, 
                     target_col: str = 'revenue', **kwargs) -> Dict[str, Any]:
        """Retrain a model with new data."""
        logger.info(f"Retraining {model_type} model")
        
        if model_type in ['prophet', 'sarimax', 'lstm']:
            return self.train_forecast_model(df, model_type, target_col, **kwargs)
        else:
            return self.train_anomaly_model(df, model_type, target_col, **kwargs)
    
    def batch_train_models(self, df: pd.DataFrame, 
                          forecast_models: List[str] = None,
                          anomaly_models: List[str] = None,
                          target_col: str = 'revenue') -> Dict[str, List[Dict[str, Any]]]:
        """Train multiple models in batch."""
        if forecast_models is None:
            forecast_models = ['prophet']
        
        if anomaly_models is None:
            anomaly_models = ['isolation_forest']
        
        results = {
            'forecast_models': [],
            'anomaly_models': []
        }
        
        # Train forecast models
        for model_type in forecast_models:
            try:
                result = self.train_forecast_model(df, model_type, target_col)
                results['forecast_models'].append(result)
            except Exception as e:
                logger.error(f"Error training {model_type}: {e}")
                results['forecast_models'].append({'error': str(e), 'model_type': model_type})
        
        # Train anomaly models
        for method in anomaly_models:
            try:
                result = self.train_anomaly_model(df, method, target_col)
                results['anomaly_models'].append(result)
            except Exception as e:
                logger.error(f"Error training {method}: {e}")
                results['anomaly_models'].append({'error': str(e), 'method': method})
        
        return results


def train_all_models(df: pd.DataFrame, target_col: str = 'revenue') -> Dict[str, Any]:
    """Convenience function to train all models."""
    trainer = ModelTrainer()
    
    # Train forecast models
    forecast_models = ['prophet']
    if config.model.forecast_model == 'sarimax':
        forecast_models.append('sarimax')
    elif config.model.forecast_model == 'lstm':
        forecast_models.append('lstm')
    
    # Train anomaly models
    anomaly_models = [config.anomaly.method]
    
    # Batch train
    results = trainer.batch_train_models(
        df, 
        forecast_models=forecast_models,
        anomaly_models=anomaly_models,
        target_col=target_col
    )
    
    return results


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
    
    # Train models
    trainer = ModelTrainer()
    
    # Train forecast model
    forecast_result = trainer.train_forecast_model(df, 'prophet', 'revenue')
    print("Forecast model training result:", forecast_result)
    
    # Train anomaly model
    anomaly_result = trainer.train_anomaly_model(df, 'isolation_forest', 'revenue')
    print("Anomaly model training result:", anomaly_result)
