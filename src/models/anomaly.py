"""
Anomaly detection models (Isolation Forest, Z-Score, Hybrid).
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy import stats

from ..utils.logger import get_logger

logger = get_logger(__name__)


class AnomalyDetector:
    """Base class for anomaly detection."""
    
    def __init__(self, contamination: float = 0.01):
        """Initialize the anomaly detector."""
        self.contamination = contamination
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.anomaly_scores = None
        self.anomaly_flags = None
    
    def fit(self, data: pd.DataFrame, features: List[str] = None) -> 'AnomalyDetector':
        """Fit the anomaly detection model."""
        raise NotImplementedError("Subclasses must implement fit method")
    
    def predict(self, data: pd.DataFrame, features: List[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Predict anomalies in the data."""
        raise NotImplementedError("Subclasses must implement predict method")
    
    def get_anomaly_summary(self) -> Dict[str, Any]:
        """Get summary of detected anomalies."""
        if self.anomaly_flags is None:
            return {}
        
        n_anomalies = np.sum(self.anomaly_flags)
        n_total = len(self.anomaly_flags)
        anomaly_rate = n_anomalies / n_total if n_total > 0 else 0
        
        return {
            'total_points': n_total,
            'anomalies_detected': int(n_anomalies),
            'anomaly_rate': float(anomaly_rate),
            'contamination_threshold': self.contamination
        }


class IsolationForestDetector(AnomalyDetector):
    """Isolation Forest-based anomaly detection."""
    
    def __init__(self, contamination: float = 0.01, n_estimators: int = 100, 
                 max_samples: str = 'auto', random_state: int = 42):
        """Initialize Isolation Forest detector."""
        super().__init__(contamination)
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            max_samples=max_samples,
            random_state=random_state
        )
    
    def fit(self, data: pd.DataFrame, features: List[str] = None) -> 'IsolationForestDetector':
        """Fit the Isolation Forest model."""
        logger.info("Training Isolation Forest anomaly detector")
        
        if features is None:
            # Use all numeric columns
            features = data.select_dtypes(include=[np.number]).columns.tolist()
        
        # Prepare features
        X = data[features].fillna(data[features].mean())
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Fit the model
        self.model.fit(X_scaled)
        self.is_fitted = True
        
        logger.info(f"Isolation Forest trained on {len(features)} features")
        return self
    
    def predict(self, data: pd.DataFrame, features: List[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Predict anomalies using Isolation Forest."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if features is None:
            features = data.select_dtypes(include=[np.number]).columns.tolist()
        
        # Prepare features
        X = data[features].fillna(data[features].mean())
        X_scaled = self.scaler.transform(X)
        
        # Predict anomalies
        anomaly_flags = self.model.predict(X_scaled)
        anomaly_scores = self.model.score_samples(X_scaled)
        
        # Convert to binary (1 for normal, -1 for anomaly)
        anomaly_flags = (anomaly_flags == 1).astype(int)
        
        # Store results
        self.anomaly_scores = anomaly_scores
        self.anomaly_flags = anomaly_flags
        
        return anomaly_scores, anomaly_flags


class ZScoreDetector(AnomalyDetector):
    """Z-Score based anomaly detection."""
    
    def __init__(self, contamination: float = 0.01, threshold: float = 3.0):
        """Initialize Z-Score detector."""
        super().__init__(contamination)
        self.threshold = threshold
        self.feature_stats = {}
    
    def fit(self, data: pd.DataFrame, features: List[str] = None) -> 'ZScoreDetector':
        """Fit the Z-Score detector."""
        logger.info("Training Z-Score anomaly detector")
        
        if features is None:
            features = data.select_dtypes(include=[np.number]).columns.tolist()
        
        # Calculate statistics for each feature
        for feature in features:
            values = data[feature].dropna()
            self.feature_stats[feature] = {
                'mean': values.mean(),
                'std': values.std()
            }
        
        self.is_fitted = True
        logger.info(f"Z-Score detector trained on {len(features)} features")
        return self
    
    def predict(self, data: pd.DataFrame, features: List[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Predict anomalies using Z-Score."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        if features is None:
            features = list(self.feature_stats.keys())
        
        # Calculate Z-scores for each feature
        z_scores = []
        for feature in features:
            if feature in self.feature_stats:
                mean = self.feature_stats[feature]['mean']
                std = self.feature_stats[feature]['std']
                
                if std > 0:
                    z_score = np.abs((data[feature] - mean) / std)
                else:
                    z_score = np.zeros(len(data))
                
                z_scores.append(z_score)
        
        # Combine Z-scores (use maximum Z-score across features)
        if z_scores:
            combined_z_scores = np.max(z_scores, axis=0)
        else:
            combined_z_scores = np.zeros(len(data))
        
        # Detect anomalies
        anomaly_flags = (combined_z_scores > self.threshold).astype(int)
        
        # Store results
        self.anomaly_scores = combined_z_scores
        self.anomaly_flags = anomaly_flags
        
        return combined_z_scores, anomaly_flags


class HybridAnomalyDetector(AnomalyDetector):
    """Hybrid anomaly detector combining multiple methods."""
    
    def __init__(self, contamination: float = 0.01, methods: List[str] = None, 
                 weights: List[float] = None):
        """Initialize hybrid detector."""
        super().__init__(contamination)
        
        if methods is None:
            methods = ['isolation_forest', 'z_score']
        
        if weights is None:
            weights = [0.6, 0.4]  # Default weights
        
        self.methods = methods
        self.weights = weights
        self.detectors = {}
        
        # Initialize detectors
        for method in methods:
            if method == 'isolation_forest':
                self.detectors[method] = IsolationForestDetector(contamination=contamination)
            elif method == 'z_score':
                self.detectors[method] = ZScoreDetector(contamination=contamination)
            else:
                logger.warning(f"Unknown method: {method}")
    
    def fit(self, data: pd.DataFrame, features: List[str] = None) -> 'HybridAnomalyDetector':
        """Fit all detectors."""
        logger.info("Training hybrid anomaly detector")
        
        for method, detector in self.detectors.items():
            logger.info(f"Training {method} detector")
            detector.fit(data, features)
        
        self.is_fitted = True
        logger.info("Hybrid detector trained successfully")
        return self
    
    def predict(self, data: pd.DataFrame, features: List[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Predict anomalies using hybrid approach."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Get predictions from all detectors
        all_scores = []
        all_flags = []
        
        for method, detector in self.detectors.items():
            scores, flags = detector.predict(data, features)
            all_scores.append(scores)
            all_flags.append(flags)
        
        # Combine results using weighted average
        combined_scores = np.average(all_scores, axis=0, weights=self.weights)
        combined_flags = np.average(all_flags, axis=0, weights=self.weights)
        
        # Convert to binary flags (threshold at 0.5)
        combined_flags = (combined_flags > 0.5).astype(int)
        
        # Store results
        self.anomaly_scores = combined_scores
        self.anomaly_flags = combined_flags
        
        return combined_scores, combined_flags


class TimeSeriesAnomalyDetector(AnomalyDetector):
    """Time series specific anomaly detection."""
    
    def __init__(self, contamination: float = 0.01, window_size: int = 30, 
                 method: str = 'isolation_forest'):
        """Initialize time series anomaly detector."""
        super().__init__(contamination)
        self.window_size = window_size
        self.method = method
        self.detector = None
        
        # Initialize base detector
        if method == 'isolation_forest':
            self.detector = IsolationForestDetector(contamination=contamination)
        elif method == 'z_score':
            self.detector = ZScoreDetector(contamination=contamination)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def create_time_series_features(self, data: pd.DataFrame, 
                                  target_col: str = 'revenue') -> pd.DataFrame:
        """Create time series features for anomaly detection."""
        df_features = data.copy()
        
        # Rolling statistics
        df_features['rolling_mean'] = df_features[target_col].rolling(window=self.window_size).mean()
        df_features['rolling_std'] = df_features[target_col].rolling(window=self.window_size).std()
        df_features['rolling_min'] = df_features[target_col].rolling(window=self.window_size).min()
        df_features['rolling_max'] = df_features[target_col].rolling(window=self.window_size).max()
        
        # Lag features
        df_features['lag_1'] = df_features[target_col].shift(1)
        df_features['lag_7'] = df_features[target_col].shift(7)
        df_features['lag_30'] = df_features[target_col].shift(30)
        
        # Difference features
        df_features['diff_1'] = df_features[target_col].diff(1)
        df_features['diff_7'] = df_features[target_col].diff(7)
        
        # Percentage change
        df_features['pct_change'] = df_features[target_col].pct_change()
        
        # Z-score within rolling window
        df_features['rolling_zscore'] = (
            (df_features[target_col] - df_features['rolling_mean']) / df_features['rolling_std']
        )
        
        return df_features
    
    def fit(self, data: pd.DataFrame, target_col: str = 'revenue') -> 'TimeSeriesAnomalyDetector':
        """Fit the time series anomaly detector."""
        logger.info("Training time series anomaly detector")
        
        # Create time series features
        df_features = self.create_time_series_features(data, target_col)
        
        # Select features for anomaly detection
        feature_cols = [
            'rolling_mean', 'rolling_std', 'rolling_min', 'rolling_max',
            'lag_1', 'lag_7', 'lag_30', 'diff_1', 'diff_7', 'pct_change', 'rolling_zscore'
        ]
        
        # Remove rows with NaN values
        df_features = df_features.dropna()
        
        # Fit the detector
        self.detector.fit(df_features, feature_cols)
        self.is_fitted = True
        
        logger.info("Time series anomaly detector trained successfully")
        return self
    
    def predict(self, data: pd.DataFrame, target_col: str = 'revenue') -> Tuple[np.ndarray, np.ndarray]:
        """Predict anomalies in time series data."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Create time series features
        df_features = self.create_time_series_features(data, target_col)
        
        # Select features
        feature_cols = [
            'rolling_mean', 'rolling_std', 'rolling_min', 'rolling_max',
            'lag_1', 'lag_7', 'lag_30', 'diff_1', 'diff_7', 'pct_change', 'rolling_zscore'
        ]
        
        # Remove rows with NaN values
        df_features = df_features.dropna()
        
        # Predict anomalies
        scores, flags = self.detector.predict(df_features, feature_cols)
        
        # Align with original data (add NaN for rows that were removed)
        full_scores = np.full(len(data), np.nan)
        full_flags = np.full(len(data), 0)
        
        valid_indices = df_features.index
        full_scores[valid_indices] = scores
        full_flags[valid_indices] = flags
        
        # Store results
        self.anomaly_scores = full_scores
        self.anomaly_flags = full_flags
        
        return full_scores, full_flags


def detect_anomalies(df: pd.DataFrame, method: str = 'isolation_forest', 
                    target_col: str = 'revenue', **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    """Convenience function to detect anomalies."""
    if method == 'isolation_forest':
        detector = IsolationForestDetector(**kwargs)
        detector.fit(df)
        return detector.predict(df)
    
    elif method == 'z_score':
        detector = ZScoreDetector(**kwargs)
        detector.fit(df)
        return detector.predict(df)
    
    elif method == 'hybrid':
        detector = HybridAnomalyDetector(**kwargs)
        detector.fit(df)
        return detector.predict(df)
    
    elif method == 'time_series':
        detector = TimeSeriesAnomalyDetector(**kwargs)
        detector.fit(df, target_col)
        return detector.predict(df, target_col)
    
    else:
        raise ValueError(f"Unknown method: {method}")


if __name__ == "__main__":
    # Example usage
    import pandas as pd
    import numpy as np
    
    # Create sample data with anomalies
    np.random.seed(42)
    n_points = 1000
    
    # Normal data
    normal_data = np.random.normal(100, 10, n_points)
    
    # Add some anomalies
    anomaly_indices = np.random.choice(n_points, size=20, replace=False)
    normal_data[anomaly_indices] += np.random.normal(0, 50, 20)
    
    # Create DataFrame
    df = pd.DataFrame({
        'timestamp': pd.date_range('2022-01-01', periods=n_points, freq='D'),
        'revenue': normal_data
    })
    
    # Test different detectors
    methods = ['isolation_forest', 'z_score', 'hybrid', 'time_series']
    
    for method in methods:
        print(f"\nTesting {method}:")
        try:
            scores, flags = detect_anomalies(df, method=method)
            n_anomalies = np.sum(flags)
            print(f"  Anomalies detected: {n_anomalies}")
            print(f"  Anomaly rate: {n_anomalies/len(df)*100:.2f}%")
        except Exception as e:
            print(f"  Error: {e}")
