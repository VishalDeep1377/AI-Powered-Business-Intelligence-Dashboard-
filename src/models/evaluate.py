"""
Model evaluation utilities and metrics.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from ..utils.logger import get_logger

logger = get_logger(__name__)


class ModelEvaluator:
    """Handle model evaluation and metrics calculation."""
    
    def __init__(self, results_dir: str = "reports"):
        """Initialize the model evaluator."""
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(exist_ok=True)
    
    def evaluate_forecast(self, y_true: np.ndarray, y_pred: np.ndarray, 
                         model_name: str = "model") -> Dict[str, float]:
        """Evaluate forecasting model performance."""
        # Remove NaN values
        mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true_clean = y_true[mask]
        y_pred_clean = y_pred[mask]
        
        if len(y_true_clean) == 0:
            return {'error': 'No valid predictions to evaluate'}
        
        # Calculate metrics
        metrics = {}
        
        # RMSE
        metrics['rmse'] = float(np.sqrt(np.mean((y_true_clean - y_pred_clean) ** 2)))
        
        # MAE
        metrics['mae'] = float(np.mean(np.abs(y_true_clean - y_pred_clean)))
        
        # MAPE (avoid division by zero)
        mape = np.mean(np.abs((y_true_clean - y_pred_clean) / np.maximum(np.abs(y_true_clean), 1e-8))) * 100
        metrics['mape'] = float(mape)
        
        # SMAPE
        smape = np.mean(2 * np.abs(y_true_clean - y_pred_clean) / (np.abs(y_true_clean) + np.abs(y_pred_clean))) * 100
        metrics['smape'] = float(smape)
        
        # R-squared
        ss_res = np.sum((y_true_clean - y_pred_clean) ** 2)
        ss_tot = np.sum((y_true_clean - np.mean(y_true_clean)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        metrics['r2'] = float(r2)
        
        # Directional accuracy
        if len(y_true_clean) > 1:
            true_direction = np.diff(y_true_clean) > 0
            pred_direction = np.diff(y_pred_clean) > 0
            directional_accuracy = np.mean(true_direction == pred_direction) * 100
            metrics['directional_accuracy'] = float(directional_accuracy)
        
        # Theil's U statistic
        theil_u = np.sqrt(np.mean((y_pred_clean - y_true_clean) ** 2)) / (
            np.sqrt(np.mean(y_pred_clean ** 2)) + np.sqrt(np.mean(y_true_clean ** 2))
        )
        metrics['theil_u'] = float(theil_u)
        
        logger.info(f"Forecast evaluation for {model_name}: RMSE={metrics['rmse']:.2f}, MAPE={metrics['mape']:.2f}%")
        
        return metrics
    
    def evaluate_anomaly(self, y_true: np.ndarray, y_pred: np.ndarray, 
                        scores: np.ndarray = None, model_name: str = "model") -> Dict[str, float]:
        """Evaluate anomaly detection model performance."""
        # Remove NaN values
        mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true_clean = y_true[mask]
        y_pred_clean = y_pred[mask]
        
        if len(y_true_clean) == 0:
            return {'error': 'No valid predictions to evaluate'}
        
        # Calculate confusion matrix metrics
        tp = np.sum((y_true_clean == 1) & (y_pred_clean == 1))
        tn = np.sum((y_true_clean == 0) & (y_pred_clean == 0))
        fp = np.sum((y_true_clean == 0) & (y_pred_clean == 1))
        fn = np.sum((y_true_clean == 1) & (y_pred_clean == 0))
        
        # Calculate metrics
        metrics = {}
        
        # Basic metrics
        metrics['true_positives'] = int(tp)
        metrics['true_negatives'] = int(tn)
        metrics['false_positives'] = int(fp)
        metrics['false_negatives'] = int(fn)
        
        # Precision, Recall, F1
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics['precision'] = float(precision)
        metrics['recall'] = float(recall)
        metrics['f1_score'] = float(f1)
        
        # Accuracy
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        metrics['accuracy'] = float(accuracy)
        
        # Specificity
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['specificity'] = float(specificity)
        
        # Score statistics (if available)
        if scores is not None:
            scores_clean = scores[mask]
            metrics['score_mean'] = float(np.nanmean(scores_clean))
            metrics['score_std'] = float(np.nanstd(scores_clean))
            metrics['score_min'] = float(np.nanmin(scores_clean))
            metrics['score_max'] = float(np.nanmax(scores_clean))
        
        logger.info(f"Anomaly evaluation for {model_name}: F1={metrics['f1_score']:.3f}, Precision={metrics['precision']:.3f}")
        
        return metrics
    
    def plot_forecast_evaluation(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                dates: np.ndarray = None, model_name: str = "model",
                                save_path: Optional[str] = None) -> None:
        """Plot forecast evaluation results."""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle(f'Forecast Evaluation - {model_name}', fontsize=16)
            
            # Remove NaN values
            mask = ~(np.isnan(y_true) | np.isnan(y_pred))
            y_true_clean = y_true[mask]
            y_pred_clean = y_pred[mask]
            
            if len(y_true_clean) == 0:
                logger.warning("No valid data for plotting")
                return
            
            # 1. Time series plot
            ax1 = axes[0, 0]
            if dates is not None:
                dates_clean = dates[mask]
                ax1.plot(dates_clean, y_true_clean, label='Actual', alpha=0.7)
                ax1.plot(dates_clean, y_pred_clean, label='Predicted', alpha=0.7)
            else:
                ax1.plot(y_true_clean, label='Actual', alpha=0.7)
                ax1.plot(y_pred_clean, label='Predicted', alpha=0.7)
            ax1.set_title('Actual vs Predicted')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 2. Scatter plot
            ax2 = axes[0, 1]
            ax2.scatter(y_true_clean, y_pred_clean, alpha=0.6)
            ax2.plot([y_true_clean.min(), y_true_clean.max()], 
                    [y_true_clean.min(), y_true_clean.max()], 'r--', alpha=0.8)
            ax2.set_xlabel('Actual')
            ax2.set_ylabel('Predicted')
            ax2.set_title('Actual vs Predicted Scatter')
            ax2.grid(True, alpha=0.3)
            
            # 3. Residuals plot
            ax3 = axes[1, 0]
            residuals = y_true_clean - y_pred_clean
            ax3.scatter(y_pred_clean, residuals, alpha=0.6)
            ax3.axhline(y=0, color='r', linestyle='--', alpha=0.8)
            ax3.set_xlabel('Predicted')
            ax3.set_ylabel('Residuals')
            ax3.set_title('Residuals Plot')
            ax3.grid(True, alpha=0.3)
            
            # 4. Residuals distribution
            ax4 = axes[1, 1]
            ax4.hist(residuals, bins=30, alpha=0.7, edgecolor='black')
            ax4.set_xlabel('Residuals')
            ax4.set_ylabel('Frequency')
            ax4.set_title('Residuals Distribution')
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Forecast evaluation plot saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error creating forecast evaluation plot: {e}")
    
    def plot_anomaly_evaluation(self, y_true: np.ndarray, y_pred: np.ndarray, 
                               scores: np.ndarray = None, dates: np.ndarray = None,
                               model_name: str = "model", save_path: Optional[str] = None) -> None:
        """Plot anomaly detection evaluation results."""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle(f'Anomaly Detection Evaluation - {model_name}', fontsize=16)
            
            # Remove NaN values
            mask = ~(np.isnan(y_true) | np.isnan(y_pred))
            y_true_clean = y_true[mask]
            y_pred_clean = y_pred[mask]
            
            if len(y_true_clean) == 0:
                logger.warning("No valid data for plotting")
                return
            
            # 1. Time series with anomalies
            ax1 = axes[0, 0]
            if dates is not None:
                dates_clean = dates[mask]
                ax1.plot(dates_clean, y_true_clean, label='Data', alpha=0.7)
                anomaly_mask = y_pred_clean == 1
                if np.any(anomaly_mask):
                    ax1.scatter(dates_clean[anomaly_mask], y_true_clean[anomaly_mask], 
                              color='red', label='Anomalies', s=50, alpha=0.8)
            else:
                ax1.plot(y_true_clean, label='Data', alpha=0.7)
                anomaly_mask = y_pred_clean == 1
                if np.any(anomaly_mask):
                    ax1.scatter(np.where(anomaly_mask)[0], y_true_clean[anomaly_mask], 
                              color='red', label='Anomalies', s=50, alpha=0.8)
            ax1.set_title('Data with Detected Anomalies')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 2. Confusion matrix
            ax2 = axes[0, 1]
            tp = np.sum((y_true_clean == 1) & (y_pred_clean == 1))
            tn = np.sum((y_true_clean == 0) & (y_pred_clean == 0))
            fp = np.sum((y_true_clean == 0) & (y_pred_clean == 1))
            fn = np.sum((y_true_clean == 1) & (y_pred_clean == 0))
            
            cm = np.array([[tn, fp], [fn, tp]])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2,
                       xticklabels=['Predicted Normal', 'Predicted Anomaly'],
                       yticklabels=['Actual Normal', 'Actual Anomaly'])
            ax2.set_title('Confusion Matrix')
            
            # 3. Score distribution
            ax3 = axes[1, 0]
            if scores is not None:
                scores_clean = scores[mask]
                ax3.hist(scores_clean, bins=30, alpha=0.7, edgecolor='black')
                ax3.set_xlabel('Anomaly Score')
                ax3.set_ylabel('Frequency')
                ax3.set_title('Anomaly Score Distribution')
            else:
                ax3.text(0.5, 0.5, 'No scores available', ha='center', va='center', transform=ax3.transAxes)
                ax3.set_title('Anomaly Score Distribution')
            ax3.grid(True, alpha=0.3)
            
            # 4. Precision-Recall curve (if we have scores)
            ax4 = axes[1, 1]
            if scores is not None:
                from sklearn.metrics import precision_recall_curve
                precision, recall, thresholds = precision_recall_curve(y_true_clean, scores_clean)
                ax4.plot(recall, precision, marker='o', markersize=3)
                ax4.set_xlabel('Recall')
                ax4.set_ylabel('Precision')
                ax4.set_title('Precision-Recall Curve')
                ax4.grid(True, alpha=0.3)
            else:
                ax4.text(0.5, 0.5, 'No scores available for PR curve', ha='center', va='center', transform=ax4.transAxes)
                ax4.set_title('Precision-Recall Curve')
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"Anomaly evaluation plot saved to {save_path}")
            
            plt.show()
            
        except Exception as e:
            logger.error(f"Error creating anomaly evaluation plot: {e}")
    
    def generate_evaluation_report(self, results: Dict[str, Any], 
                                 model_name: str = "model") -> str:
        """Generate a comprehensive evaluation report."""
        report = f"# Model Evaluation Report - {model_name}\n\n"
        report += f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        # Model information
        if 'model_type' in results:
            report += f"## Model Information\n"
            report += f"- Model Type: {results['model_type']}\n"
            if 'method' in results:
                report += f"- Method: {results['method']}\n"
            if 'target_col' in results:
                report += f"- Target Column: {results['target_col']}\n"
            if 'training_date' in results:
                report += f"- Training Date: {results['training_date']}\n"
            report += "\n"
        
        # Evaluation metrics
        if 'evaluation' in results and isinstance(results['evaluation'], dict):
            report += f"## Evaluation Metrics\n"
            for metric, value in results['evaluation'].items():
                if isinstance(value, (int, float)):
                    report += f"- {metric}: {value:.4f}\n"
                else:
                    report += f"- {metric}: {value}\n"
            report += "\n"
        
        # Training information
        if 'training_time' in results:
            report += f"## Training Information\n"
            report += f"- Training Time: {results['training_time']:.2f} seconds\n"
            if 'data_shape' in results:
                report += f"- Data Shape: {results['data_shape']}\n"
            report += "\n"
        
        # Model path
        if 'model_path' in results:
            report += f"## Model Storage\n"
            report += f"- Model Path: {results['model_path']}\n"
            report += "\n"
        
        return report
    
    def save_evaluation_report(self, results: Dict[str, Any], 
                             model_name: str = "model") -> str:
        """Save evaluation report to file."""
        report = self.generate_evaluation_report(results, model_name)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = f"evaluation_report_{model_name}_{timestamp}.md"
        report_path = self.results_dir / report_filename
        
        with open(report_path, 'w') as f:
            f.write(report)
        
        logger.info(f"Evaluation report saved to {report_path}")
        return str(report_path)


def evaluate_model_performance(y_true: np.ndarray, y_pred: np.ndarray, 
                             model_type: str = "forecast", **kwargs) -> Dict[str, Any]:
    """Convenience function to evaluate model performance."""
    evaluator = ModelEvaluator()
    
    if model_type == "forecast":
        return evaluator.evaluate_forecast(y_true, y_pred, **kwargs)
    elif model_type == "anomaly":
        return evaluator.evaluate_anomaly(y_true, y_pred, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # Example usage
    import numpy as np
    
    # Create sample data
    np.random.seed(42)
    n_points = 100
    
    # Forecast evaluation
    y_true_forecast = np.random.normal(100, 10, n_points)
    y_pred_forecast = y_true_forecast + np.random.normal(0, 5, n_points)
    
    evaluator = ModelEvaluator()
    forecast_metrics = evaluator.evaluate_forecast(y_true_forecast, y_pred_forecast, "test_model")
    print("Forecast metrics:", forecast_metrics)
    
    # Anomaly evaluation
    y_true_anomaly = np.random.choice([0, 1], n_points, p=[0.9, 0.1])
    y_pred_anomaly = np.random.choice([0, 1], n_points, p=[0.85, 0.15])
    scores = np.random.random(n_points)
    
    anomaly_metrics = evaluator.evaluate_anomaly(y_true_anomaly, y_pred_anomaly, scores, "test_model")
    print("Anomaly metrics:", anomaly_metrics)
