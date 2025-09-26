"""
Tests for forecasting and training modules.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import tempfile
import os

from src.models.forecast import ProphetForecaster, SARIMAXForecaster, LSTMForecaster, ForecastEvaluator
from src.models.train import ModelTrainer
from src.models.evaluate import ModelEvaluator


class TestProphetForecaster:
    """Test cases for ProphetForecaster."""
    
    def test_initialization(self):
        """Test Prophet forecaster initialization."""
        try:
            forecaster = ProphetForecaster()
            assert forecaster.model is None
            assert forecaster.forecast_df is None
            assert forecaster.metrics == {}
        except ImportError:
            pytest.skip("Prophet not available")
    
    def test_prepare_data(self):
        """Test data preparation for Prophet."""
        try:
            forecaster = ProphetForecaster()
            
            # Create test data
            data = {
                'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
                'revenue': np.random.normal(1000, 200, 100)
            }
            df = pd.DataFrame(data)
            
            prophet_df = forecaster.prepare_data(df, 'timestamp', 'revenue')
            
            # Check that data is prepared correctly
            assert 'ds' in prophet_df.columns
            assert 'y' in prophet_df.columns
            assert len(prophet_df) == 100
            assert pd.api.types.is_datetime64_any_dtype(prophet_df['ds'])
            assert pd.api.types.is_numeric_dtype(prophet_df['y'])
            
        except ImportError:
            pytest.skip("Prophet not available")
    
    def test_train_and_predict(self):
        """Test training and prediction."""
        try:
            forecaster = ProphetForecaster()
            
            # Create test data
            data = {
                'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
                'revenue': 1000 + 50 * np.sin(2 * np.pi * np.arange(100) / 365) + np.random.normal(0, 100, 100)
            }
            df = pd.DataFrame(data)
            
            # Train model
            forecaster.train(df, 'timestamp', 'revenue')
            assert forecaster.model is not None
            
            # Make predictions
            forecast = forecaster.predict(30)
            assert forecaster.forecast_df is not None
            assert len(forecast) == 30
            assert 'yhat' in forecast.columns
            
        except ImportError:
            pytest.skip("Prophet not available")


class TestSARIMAXForecaster:
    """Test cases for SARIMAXForecaster."""
    
    def test_initialization(self):
        """Test SARIMAX forecaster initialization."""
        try:
            forecaster = SARIMAXForecaster()
            assert forecaster.model is None
            assert forecaster.forecast_df is None
            assert forecaster.metrics == {}
        except ImportError:
            pytest.skip("Statsmodels not available")
    
    def test_prepare_data(self):
        """Test data preparation for SARIMAX."""
        try:
            forecaster = SARIMAXForecaster()
            
            # Create test data
            data = {
                'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
                'revenue': np.random.normal(1000, 200, 100)
            }
            df = pd.DataFrame(data)
            
            ts_data = forecaster.prepare_data(df, 'timestamp', 'revenue')
            
            # Check that data is prepared correctly
            assert isinstance(ts_data, pd.Series)
            assert len(ts_data) == 100
            assert pd.api.types.is_numeric_dtype(ts_data)
            
        except ImportError:
            pytest.skip("Statsmodels not available")
    
    def test_train_and_predict(self):
        """Test training and prediction."""
        try:
            forecaster = SARIMAXForecaster()
            
            # Create test data
            data = {
                'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
                'revenue': 1000 + 50 * np.sin(2 * np.pi * np.arange(100) / 365) + np.random.normal(0, 100, 100)
            }
            df = pd.DataFrame(data)
            
            # Train model
            forecaster.train(df, 'timestamp', 'revenue')
            assert forecaster.model is not None
            
            # Make predictions
            forecast = forecaster.predict(30)
            assert forecaster.forecast_df is not None
            assert len(forecast) == 30
            assert 'yhat' in forecast.columns
            
        except ImportError:
            pytest.skip("Statsmodels not available")


class TestLSTMForecaster:
    """Test cases for LSTMForecaster."""
    
    def test_initialization(self):
        """Test LSTM forecaster initialization."""
        try:
            forecaster = LSTMForecaster()
            assert forecaster.model is None
            assert forecaster.forecast_df is None
            assert forecaster.metrics == {}
        except ImportError:
            pytest.skip("TensorFlow not available")
    
    def test_prepare_data(self):
        """Test data preparation for LSTM."""
        try:
            forecaster = LSTMForecaster()
            
            # Create test data
            data = {
                'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
                'revenue': np.random.normal(1000, 200, 100)
            }
            df = pd.DataFrame(data)
            
            X, y = forecaster.prepare_data(df, 'timestamp', 'revenue')
            
            # Check that data is prepared correctly
            assert isinstance(X, np.ndarray)
            assert isinstance(y, np.ndarray)
            assert X.shape[1] == forecaster.sequence_length
            assert X.shape[2] == forecaster.n_features
            
        except ImportError:
            pytest.skip("TensorFlow not available")
    
    def test_build_model(self):
        """Test model building."""
        try:
            forecaster = LSTMForecaster()
            forecaster.build_model()
            assert forecaster.model is not None
            
        except ImportError:
            pytest.skip("TensorFlow not available")


class TestForecastEvaluator:
    """Test cases for ForecastEvaluator."""
    
    def test_calculate_metrics(self):
        """Test metrics calculation."""
        evaluator = ForecastEvaluator()
        
        # Create test data
        y_true = np.array([100, 200, 300, 400, 500])
        y_pred = np.array([110, 190, 310, 390, 510])
        
        metrics = evaluator.calculate_metrics(y_true, y_pred)
        
        # Check that metrics are calculated
        expected_metrics = ['rmse', 'mae', 'mape', 'smape', 'r2', 'directional_accuracy', 'theil_u']
        for metric in expected_metrics:
            assert metric in metrics
            assert isinstance(metrics[metric], (int, float))
    
    def test_calculate_metrics_with_nan(self):
        """Test metrics calculation with NaN values."""
        evaluator = ForecastEvaluator()
        
        # Create test data with NaN
        y_true = np.array([100, 200, np.nan, 400, 500])
        y_pred = np.array([110, 190, 310, np.nan, 510])
        
        metrics = evaluator.calculate_metrics(y_true, y_pred)
        
        # Check that metrics are calculated (NaN values should be filtered out)
        assert 'rmse' in metrics
        assert not np.isnan(metrics['rmse'])
    
    def test_walk_forward_validation(self):
        """Test walk-forward validation."""
        evaluator = ForecastEvaluator()
        
        # Create test data
        data = {
            'timestamp': pd.date_range('2022-01-01', periods=200, freq='D'),
            'revenue': 1000 + 50 * np.sin(2 * np.pi * np.arange(200) / 365) + np.random.normal(0, 100, 200)
        }
        df = pd.DataFrame(data)
        
        # Test with Prophet (if available)
        try:
            results = evaluator.walk_forward_validation(df, ProphetForecaster, train_size=100, test_size=30)
            
            assert 'avg_metrics' in results
            assert 'fold_results' in results
            assert 'n_folds' in results
            
        except ImportError:
            pytest.skip("Prophet not available")


class TestModelTrainer:
    """Test cases for ModelTrainer."""
    
    def test_initialization(self):
        """Test model trainer initialization."""
        with tempfile.TemporaryDirectory() as temp_dir:
            trainer = ModelTrainer(model_dir=temp_dir)
            assert trainer.model_dir == temp_dir
            assert trainer.training_history == []
    
    def test_prepare_forecast_data(self):
        """Test forecast data preparation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            trainer = ModelTrainer(model_dir=temp_dir)
            
            # Create test data
            data = {
                'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
                'revenue': np.random.normal(1000, 200, 100)
            }
            df = pd.DataFrame(data)
            
            prepared_df = trainer._prepare_forecast_data(df, 'revenue', 'timestamp')
            
            # Check that data is prepared correctly
            assert pd.api.types.is_datetime64_any_dtype(prepared_df['timestamp'])
            assert pd.api.types.is_numeric_dtype(prepared_df['revenue'])
            assert len(prepared_df) == 100
    
    def test_evaluate_forecast_model(self):
        """Test forecast model evaluation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            trainer = ModelTrainer(model_dir=temp_dir)
            
            # Create test data
            data = {
                'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
                'revenue': np.random.normal(1000, 200, 100)
            }
            df = pd.DataFrame(data)
            
            # Mock forecaster
            class MockForecaster:
                def __init__(self):
                    self.metrics = {'rmse': 100, 'mae': 80, 'mape': 5.0}
            
            evaluation = trainer._evaluate_forecast_model(df, MockForecaster(), 'revenue', 'timestamp')
            
            # Check that evaluation is performed
            assert isinstance(evaluation, dict)
    
    def test_evaluate_anomaly_model(self):
        """Test anomaly model evaluation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            trainer = ModelTrainer(model_dir=temp_dir)
            
            # Create test data
            data = {
                'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
                'revenue': np.random.normal(1000, 200, 100),
                'is_anomaly': np.random.choice([0, 1], 100, p=[0.9, 0.1]),
                'anomaly_score': np.random.random(100)
            }
            df = pd.DataFrame(data)
            
            scores = df['anomaly_score'].values
            flags = df['is_anomaly'].values
            
            evaluation = trainer._evaluate_anomaly_model(df, scores, flags, 'revenue')
            
            # Check that evaluation is performed
            assert 'anomaly_count' in evaluation
            assert 'anomaly_rate' in evaluation
            assert 'score_statistics' in evaluation


class TestModelEvaluator:
    """Test cases for ModelEvaluator."""
    
    def test_initialization(self):
        """Test model evaluator initialization."""
        with tempfile.TemporaryDirectory() as temp_dir:
            evaluator = ModelEvaluator(results_dir=temp_dir)
            assert evaluator.results_dir == temp_dir
    
    def test_evaluate_forecast(self):
        """Test forecast evaluation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            evaluator = ModelEvaluator(results_dir=temp_dir)
            
            # Create test data
            y_true = np.array([100, 200, 300, 400, 500])
            y_pred = np.array([110, 190, 310, 390, 510])
            
            metrics = evaluator.evaluate_forecast(y_true, y_pred, "test_model")
            
            # Check that metrics are calculated
            expected_metrics = ['rmse', 'mae', 'mape', 'smape', 'r2']
            for metric in expected_metrics:
                assert metric in metrics
                assert isinstance(metrics[metric], (int, float))
    
    def test_evaluate_anomaly(self):
        """Test anomaly evaluation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            evaluator = ModelEvaluator(results_dir=temp_dir)
            
            # Create test data
            y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
            y_pred = np.array([0, 1, 0, 0, 1, 1, 0, 1, 0, 0])
            scores = np.random.random(10)
            
            metrics = evaluator.evaluate_anomaly(y_true, y_pred, scores, "test_model")
            
            # Check that metrics are calculated
            expected_metrics = ['precision', 'recall', 'f1_score', 'accuracy']
            for metric in expected_metrics:
                assert metric in metrics
                assert isinstance(metrics[metric], (int, float))
    
    def test_generate_evaluation_report(self):
        """Test evaluation report generation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            evaluator = ModelEvaluator(results_dir=temp_dir)
            
            # Create test results
            results = {
                'model_type': 'forecast',
                'target_col': 'revenue',
                'training_date': '2022-01-01',
                'evaluation': {'rmse': 100, 'mae': 80},
                'training_time': 10.5,
                'data_shape': (100, 5),
                'model_path': '/path/to/model'
            }
            
            report = evaluator.generate_evaluation_report(results, "test_model")
            
            # Check that report is generated
            assert isinstance(report, str)
            assert "Model Evaluation Report" in report
            assert "test_model" in report
            assert "rmse" in report
            assert "mae" in report
    
    def test_save_evaluation_report(self):
        """Test evaluation report saving."""
        with tempfile.TemporaryDirectory() as temp_dir:
            evaluator = ModelEvaluator(results_dir=temp_dir)
            
            # Create test results
            results = {
                'model_type': 'forecast',
                'target_col': 'revenue',
                'evaluation': {'rmse': 100, 'mae': 80}
            }
            
            report_path = evaluator.save_evaluation_report(results, "test_model")
            
            # Check that report is saved
            assert os.path.exists(report_path)
            assert "test_model" in report_path
            
            # Check that file contains expected content
            with open(report_path, 'r') as f:
                content = f.read()
                assert "Model Evaluation Report" in content
                assert "rmse" in content


if __name__ == "__main__":
    pytest.main([__file__])
