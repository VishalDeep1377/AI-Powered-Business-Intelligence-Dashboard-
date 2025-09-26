#!/usr/bin/env python3
"""
Script to train and save pre-trained models for the BI Dashboard.
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

import pandas as pd
import numpy as np
from datetime import datetime
import joblib
import logging

# Import our modules
from src.config import config
from src.utils.logger import get_logger
from src.data.loader import data_loader
from src.preprocessing.clean import DataCleaner
from src.preprocessing.features import FeatureEngineer
from src.models.forecast import ProphetForecaster, SARIMAXForecaster
from src.models.anomaly import detect_anomalies
from src.models.persistence import ModelPersistence

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = get_logger(__name__)

def train_models():
    """Train and save pre-trained models."""
    try:
        logger.info("Starting model training...")
        
        # Load data
        logger.info("Loading sample data...")
        df = data_loader.load_data('csv')
        logger.info(f"Loaded {len(df)} records")
        
        # Clean and preprocess data
        logger.info("Cleaning and preprocessing data...")
        cleaner = DataCleaner()
        df_clean = cleaner.clean_data(df)
        
        from src.preprocessing.features import create_all_features
        df_features = create_all_features(df_clean, target_col='revenue')
        
        # Prepare data for forecasting (aggregate by date)
        if 'timestamp' in df_features.columns:
            forecast_data = df_features.groupby('timestamp')['revenue'].sum().reset_index()
            forecast_data = forecast_data.sort_values('timestamp')
            forecast_data.columns = ['ds', 'y']  # Prophet expects 'ds' and 'y'
        else:
            logger.error("No timestamp column found")
            return False
        
        # Train Prophet model
        logger.info("Training Prophet model...")
        prophet_model = ProphetForecaster()
        prophet_model.train(forecast_data)
        
        # Train SARIMAX model
        logger.info("Training SARIMAX model...")
        sarimax_model = SARIMAXForecaster()
        sarimax_model.train(forecast_data)
        
        # Train anomaly detection model
        logger.info("Training anomaly detection model...")
        anomaly_scores, anomaly_flags = detect_anomalies(
            df_features, 
            method='isolation_forest',
            target_col='revenue',
            contamination=0.01
        )
        
        # Create model persistence object
        model_persistence = ModelPersistence()
        
        # Save models
        logger.info("Saving models...")
        
        # Save Prophet model
        model_persistence.save_model(
            prophet_model, 
            'prophet_forecast', 
            metadata={
                'model_type': 'prophet',
                'training_date': datetime.now().isoformat(),
                'data_shape': forecast_data.shape,
                'features': list(forecast_data.columns)
            }
        )
        
        # Save SARIMAX model
        model_persistence.save_model(
            sarimax_model, 
            'sarimax_forecast', 
            metadata={
                'model_type': 'sarimax',
                'training_date': datetime.now().isoformat(),
                'data_shape': forecast_data.shape,
                'features': list(forecast_data.columns)
            }
        )
        
        # Save anomaly detection results
        anomaly_data = {
            'scores': anomaly_scores,
            'flags': anomaly_flags,
            'contamination': 0.01,
            'method': 'isolation_forest'
        }
        
        model_persistence.save_model(
            anomaly_data, 
            'anomaly_detector', 
            metadata={
                'model_type': 'anomaly_detection',
                'training_date': datetime.now().isoformat(),
                'data_shape': df_features.shape,
                'n_anomalies': int(np.sum(anomaly_flags)),
                'anomaly_rate': float(np.mean(anomaly_flags))
            }
        )
        
        # Save preprocessed data for quick loading
        logger.info("Saving preprocessed data...")
        df_features.to_csv('data/preprocessed_data.csv', index=False)
        
        logger.info("✅ Model training completed successfully!")
        logger.info(f"📊 Trained on {len(df_features)} records")
        logger.info(f"🚨 Detected {int(np.sum(anomaly_flags))} anomalies")
        logger.info(f"📈 Forecast data: {len(forecast_data)} daily records")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Error training models: {e}")
        return False

if __name__ == "__main__":
    success = train_models()
    if success:
        print("🎉 Models trained and saved successfully!")
        print("📁 Models saved in: models/")
        print("📊 Preprocessed data saved in: data/preprocessed_data.csv")
    else:
        print("❌ Model training failed!")
        sys.exit(1)
