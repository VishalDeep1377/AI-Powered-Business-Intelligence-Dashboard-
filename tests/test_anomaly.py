"""
Tests for anomaly detection modules.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.models.anomaly import (
    IsolationForestDetector, ZScoreDetector, HybridAnomalyDetector,
    TimeSeriesAnomalyDetector, detect_anomalies
)


class TestIsolationForestDetector:
    """Test cases for IsolationForestDetector."""
    
    def test_initialization(self):
        """Test detector initialization."""
        detector = IsolationForestDetector(contamination=0.01)
        assert detector.contamination == 0.01
        assert detector.model is None
        assert not detector.is_fitted
    
    def test_fit(self):
        """Test model fitting."""
        detector = IsolationForestDetector(contamination=0.01)
        
        # Create test data
        data = {
            'feature1': np.random.normal(0, 1, 100),
            'feature2': np.random.normal(0, 1, 100),
            'feature3': np.random.normal(0, 1, 100)
        }
        df = pd.DataFrame(data)
        
        detector.fit(df, ['feature1', 'feature2', 'feature3'])
        
        assert detector.is_fitted
        assert detector.model is not None
    
    def test_predict(self):
        """Test anomaly prediction."""
        detector = IsolationForestDetector(contamination=0.01)
        
        # Create test data
        data = {
            'feature1': np.random.normal(0, 1, 100),
            'feature2': np.random.normal(0, 1, 100),
            'feature3': np.random.normal(0, 1, 100)
        }
        df = pd.DataFrame(data)
        
        # Fit model
        detector.fit(df, ['feature1', 'feature2', 'feature3'])
        
        # Predict anomalies
        scores, flags = detector.predict(df, ['feature1', 'feature2', 'feature3'])
        
        assert len(scores) == len(df)
        assert len(flags) == len(df)
        assert flags.dtype == int
        assert flags.isin([0, 1]).all()
    
    def test_predict_without_fit(self):
        """Test prediction without fitting."""
        detector = IsolationForestDetector(contamination=0.01)
        
        data = {
            'feature1': np.random.normal(0, 1, 100),
            'feature2': np.random.normal(0, 1, 100)
        }
        df = pd.DataFrame(data)
        
        with pytest.raises(ValueError, match="Model not fitted"):
            detector.predict(df, ['feature1', 'feature2'])
    
    def test_get_anomaly_summary(self):
        """Test anomaly summary generation."""
        detector = IsolationForestDetector(contamination=0.01)
        
        # Create test data
        data = {
            'feature1': np.random.normal(0, 1, 100),
            'feature2': np.random.normal(0, 1, 100)
        }
        df = pd.DataFrame(data)
        
        # Fit and predict
        detector.fit(df, ['feature1', 'feature2'])
        detector.predict(df, ['feature1', 'feature2'])
        
        summary = detector.get_anomaly_summary()
        
        assert 'total_points' in summary
        assert 'anomalies_detected' in summary
        assert 'anomaly_rate' in summary
        assert 'contamination_threshold' in summary


class TestZScoreDetector:
    """Test cases for ZScoreDetector."""
    
    def test_initialization(self):
        """Test detector initialization."""
        detector = ZScoreDetector(contamination=0.01, threshold=3.0)
        assert detector.contamination == 0.01
        assert detector.threshold == 3.0
        assert detector.feature_stats == {}
        assert not detector.is_fitted
    
    def test_fit(self):
        """Test model fitting."""
        detector = ZScoreDetector(contamination=0.01, threshold=3.0)
        
        # Create test data
        data = {
            'feature1': np.random.normal(0, 1, 100),
            'feature2': np.random.normal(0, 1, 100)
        }
        df = pd.DataFrame(data)
        
        detector.fit(df, ['feature1', 'feature2'])
        
        assert detector.is_fitted
        assert 'feature1' in detector.feature_stats
        assert 'feature2' in detector.feature_stats
        
        # Check that stats are calculated
        for feature in ['feature1', 'feature2']:
            stats = detector.feature_stats[feature]
            assert 'mean' in stats
            assert 'std' in stats
            assert stats['std'] > 0
    
    def test_predict(self):
        """Test anomaly prediction."""
        detector = ZScoreDetector(contamination=0.01, threshold=3.0)
        
        # Create test data
        data = {
            'feature1': np.random.normal(0, 1, 100),
            'feature2': np.random.normal(0, 1, 100)
        }
        df = pd.DataFrame(data)
        
        # Fit model
        detector.fit(df, ['feature1', 'feature2'])
        
        # Predict anomalies
        scores, flags = detector.predict(df, ['feature1', 'feature2'])
        
        assert len(scores) == len(df)
        assert len(flags) == len(df)
        assert flags.dtype == int
        assert flags.isin([0, 1]).all()
    
    def test_predict_with_zero_std(self):
        """Test prediction with zero standard deviation."""
        detector = ZScoreDetector(contamination=0.01, threshold=3.0)
        
        # Create test data with zero variance
        data = {
            'feature1': np.ones(100),  # All same values
            'feature2': np.random.normal(0, 1, 100)
        }
        df = pd.DataFrame(data)
        
        # Fit model
        detector.fit(df, ['feature1', 'feature2'])
        
        # Predict anomalies
        scores, flags = detector.predict(df, ['feature1', 'feature2'])
        
        assert len(scores) == len(df)
        assert len(flags) == len(df)
        # Should handle zero std gracefully
        assert not np.isnan(scores).any()


class TestHybridAnomalyDetector:
    """Test cases for HybridAnomalyDetector."""
    
    def test_initialization(self):
        """Test detector initialization."""
        detector = HybridAnomalyDetector(contamination=0.01)
        assert detector.contamination == 0.01
        assert len(detector.detectors) > 0
        assert not detector.is_fitted
    
    def test_fit(self):
        """Test model fitting."""
        detector = HybridAnomalyDetector(contamination=0.01)
        
        # Create test data
        data = {
            'feature1': np.random.normal(0, 1, 100),
            'feature2': np.random.normal(0, 1, 100)
        }
        df = pd.DataFrame(data)
        
        detector.fit(df, ['feature1', 'feature2'])
        
        assert detector.is_fitted
        # Check that all sub-detectors are fitted
        for sub_detector in detector.detectors.values():
            assert sub_detector.is_fitted
    
    def test_predict(self):
        """Test anomaly prediction."""
        detector = HybridAnomalyDetector(contamination=0.01)
        
        # Create test data
        data = {
            'feature1': np.random.normal(0, 1, 100),
            'feature2': np.random.normal(0, 1, 100)
        }
        df = pd.DataFrame(data)
        
        # Fit model
        detector.fit(df, ['feature1', 'feature2'])
        
        # Predict anomalies
        scores, flags = detector.predict(df, ['feature1', 'feature2'])
        
        assert len(scores) == len(df)
        assert len(flags) == len(df)
        assert flags.dtype == int
        assert flags.isin([0, 1]).all()


class TestTimeSeriesAnomalyDetector:
    """Test cases for TimeSeriesAnomalyDetector."""
    
    def test_initialization(self):
        """Test detector initialization."""
        detector = TimeSeriesAnomalyDetector(contamination=0.01, window_size=30)
        assert detector.contamination == 0.01
        assert detector.window_size == 30
        assert detector.detector is not None
        assert not detector.is_fitted
    
    def test_create_time_series_features(self):
        """Test time series feature creation."""
        detector = TimeSeriesAnomalyDetector(contamination=0.01, window_size=30)
        
        # Create test data
        data = {
            'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
            'revenue': np.random.normal(1000, 200, 100)
        }
        df = pd.DataFrame(data)
        
        features_df = detector.create_time_series_features(df, 'revenue')
        
        # Check that features are created
        expected_features = [
            'rolling_mean', 'rolling_std', 'rolling_min', 'rolling_max',
            'lag_1', 'lag_7', 'lag_30', 'diff_1', 'diff_7', 'pct_change', 'rolling_zscore'
        ]
        
        for feature in expected_features:
            assert feature in features_df.columns
    
    def test_fit(self):
        """Test model fitting."""
        detector = TimeSeriesAnomalyDetector(contamination=0.01, window_size=30)
        
        # Create test data
        data = {
            'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
            'revenue': np.random.normal(1000, 200, 100)
        }
        df = pd.DataFrame(data)
        
        detector.fit(df, 'revenue')
        
        assert detector.is_fitted
        assert detector.detector.is_fitted
    
    def test_predict(self):
        """Test anomaly prediction."""
        detector = TimeSeriesAnomalyDetector(contamination=0.01, window_size=30)
        
        # Create test data
        data = {
            'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
            'revenue': np.random.normal(1000, 200, 100)
        }
        df = pd.DataFrame(data)
        
        # Fit model
        detector.fit(df, 'revenue')
        
        # Predict anomalies
        scores, flags = detector.predict(df, 'revenue')
        
        assert len(scores) == len(df)
        assert len(flags) == len(df)
        assert flags.dtype == int
        assert flags.isin([0, 1]).all()


class TestDetectAnomalies:
    """Test cases for detect_anomalies convenience function."""
    
    def test_detect_anomalies_isolation_forest(self):
        """Test anomaly detection with isolation forest."""
        # Create test data
        data = {
            'feature1': np.random.normal(0, 1, 100),
            'feature2': np.random.normal(0, 1, 100)
        }
        df = pd.DataFrame(data)
        
        scores, flags = detect_anomalies(df, method='isolation_forest')
        
        assert len(scores) == len(df)
        assert len(flags) == len(df)
        assert flags.dtype == int
        assert flags.isin([0, 1]).all()
    
    def test_detect_anomalies_z_score(self):
        """Test anomaly detection with z-score."""
        # Create test data
        data = {
            'feature1': np.random.normal(0, 1, 100),
            'feature2': np.random.normal(0, 1, 100)
        }
        df = pd.DataFrame(data)
        
        scores, flags = detect_anomalies(df, method='z_score')
        
        assert len(scores) == len(df)
        assert len(flags) == len(df)
        assert flags.dtype == int
        assert flags.isin([0, 1]).all()
    
    def test_detect_anomalies_hybrid(self):
        """Test anomaly detection with hybrid method."""
        # Create test data
        data = {
            'feature1': np.random.normal(0, 1, 100),
            'feature2': np.random.normal(0, 1, 100)
        }
        df = pd.DataFrame(data)
        
        scores, flags = detect_anomalies(df, method='hybrid')
        
        assert len(scores) == len(df)
        assert len(flags) == len(df)
        assert flags.dtype == int
        assert flags.isin([0, 1]).all()
    
    def test_detect_anomalies_time_series(self):
        """Test anomaly detection with time series method."""
        # Create test data
        data = {
            'timestamp': pd.date_range('2022-01-01', periods=100, freq='D'),
            'revenue': np.random.normal(1000, 200, 100)
        }
        df = pd.DataFrame(data)
        
        scores, flags = detect_anomalies(df, method='time_series', target_col='revenue')
        
        assert len(scores) == len(df)
        assert len(flags) == len(df)
        assert flags.dtype == int
        assert flags.isin([0, 1]).all()
    
    def test_detect_anomalies_invalid_method(self):
        """Test anomaly detection with invalid method."""
        # Create test data
        data = {
            'feature1': np.random.normal(0, 1, 100),
            'feature2': np.random.normal(0, 1, 100)
        }
        df = pd.DataFrame(data)
        
        with pytest.raises(ValueError, match="Unknown method"):
            detect_anomalies(df, method='invalid_method')


if __name__ == "__main__":
    pytest.main([__file__])
