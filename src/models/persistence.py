"""
Model persistence and loading utilities.
"""

import joblib
import json
import pickle
from pathlib import Path
from typing import Any, Dict, Optional, List
from datetime import datetime
import pandas as pd
import numpy as np

from ..config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class ModelPersistence:
    """Handle model persistence and loading."""
    
    def __init__(self, model_dir: str = "models"):
        """Initialize model persistence."""
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        self.metadata_file = self.model_dir / "model_metadata.json"
        self._load_metadata()
    
    def _load_metadata(self) -> None:
        """Load model metadata from file."""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r') as f:
                    self.metadata = json.load(f)
            except Exception as e:
                logger.warning(f"Error loading metadata: {e}")
                self.metadata = {}
        else:
            self.metadata = {}
    
    def _save_metadata(self) -> None:
        """Save model metadata to file."""
        try:
            with open(self.metadata_file, 'w') as f:
                json.dump(self.metadata, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving metadata: {e}")
    
    def save_model(self, model: Any, model_name: str, model_type: str,
                   target_col: str, version: str = None, **kwargs) -> str:
        """Save a model to disk."""
        if version is None:
            version = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create model filename
        model_filename = f"{model_name}_{model_type}_{target_col}_{version}.joblib"
        model_path = self.model_dir / model_filename
        
        # Save model
        try:
            joblib.dump(model, model_path)
            logger.info(f"Model saved to {model_path}")
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            raise
        
        # Create metadata
        model_metadata = {
            'model_name': model_name,
            'model_type': model_type,
            'target_col': target_col,
            'version': version,
            'file_path': str(model_path),
            'created_at': datetime.now().isoformat(),
            'model_size_mb': model_path.stat().st_size / (1024 * 1024),
            **kwargs
        }
        
        # Update metadata
        if model_name not in self.metadata:
            self.metadata[model_name] = []
        
        self.metadata[model_name].append(model_metadata)
        self._save_metadata()
        
        return str(model_path)
    
    def load_model(self, model_name: str, version: str = None) -> Any:
        """Load a model from disk."""
        if model_name not in self.metadata:
            raise ValueError(f"Model {model_name} not found in metadata")
        
        # Get model versions
        versions = self.metadata[model_name]
        
        if version is None:
            # Get latest version
            latest_version = max(versions, key=lambda x: x['created_at'])
            model_path = latest_version['file_path']
        else:
            # Find specific version
            version_info = next((v for v in versions if v['version'] == version), None)
            if version_info is None:
                raise ValueError(f"Version {version} not found for model {model_name}")
            model_path = version_info['file_path']
        
        # Load model
        try:
            model = joblib.load(model_path)
            logger.info(f"Model loaded from {model_path}")
            return model
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def list_models(self) -> Dict[str, List[Dict[str, Any]]]:
        """List all available models."""
        return self.metadata.copy()
    
    def get_model_info(self, model_name: str, version: str = None) -> Dict[str, Any]:
        """Get information about a specific model."""
        if model_name not in self.metadata:
            raise ValueError(f"Model {model_name} not found in metadata")
        
        versions = self.metadata[model_name]
        
        if version is None:
            # Get latest version
            return max(versions, key=lambda x: x['created_at'])
        else:
            # Find specific version
            version_info = next((v for v in versions if v['version'] == version), None)
            if version_info is None:
                raise ValueError(f"Version {version} not found for model {model_name}")
            return version_info
    
    def delete_model(self, model_name: str, version: str = None) -> bool:
        """Delete a model and its metadata."""
        if model_name not in self.metadata:
            raise ValueError(f"Model {model_name} not found in metadata")
        
        versions = self.metadata[model_name]
        
        if version is None:
            # Delete all versions
            for version_info in versions:
                model_path = Path(version_info['file_path'])
                if model_path.exists():
                    model_path.unlink()
                    logger.info(f"Deleted model file: {model_path}")
            
            del self.metadata[model_name]
        else:
            # Delete specific version
            version_info = next((v for v in versions if v['version'] == version), None)
            if version_info is None:
                raise ValueError(f"Version {version} not found for model {model_name}")
            
            model_path = Path(version_info['file_path'])
            if model_path.exists():
                model_path.unlink()
                logger.info(f"Deleted model file: {model_path}")
            
            # Remove from metadata
            versions.remove(version_info)
            if not versions:
                del self.metadata[model_name]
        
        self._save_metadata()
        return True
    
    def get_latest_models(self) -> Dict[str, Dict[str, Any]]:
        """Get the latest version of each model."""
        latest_models = {}
        
        for model_name, versions in self.metadata.items():
            if versions:
                latest_version = max(versions, key=lambda x: x['created_at'])
                latest_models[model_name] = latest_version
        
        return latest_models
    
    def cleanup_old_models(self, keep_versions: int = 5) -> int:
        """Clean up old model versions, keeping only the specified number."""
        deleted_count = 0
        
        for model_name, versions in self.metadata.items():
            if len(versions) > keep_versions:
                # Sort by creation date (oldest first)
                sorted_versions = sorted(versions, key=lambda x: x['created_at'])
                
                # Delete old versions
                versions_to_delete = sorted_versions[:-keep_versions]
                
                for version_info in versions_to_delete:
                    model_path = Path(version_info['file_path'])
                    if model_path.exists():
                        model_path.unlink()
                        deleted_count += 1
                        logger.info(f"Deleted old model: {model_path}")
                
                # Update metadata
                self.metadata[model_name] = sorted_versions[-keep_versions:]
        
        if deleted_count > 0:
            self._save_metadata()
        
        return deleted_count
    
    def export_model(self, model_name: str, version: str = None, 
                    export_path: str = None) -> str:
        """Export a model to a specific location."""
        model = self.load_model(model_name, version)
        model_info = self.get_model_info(model_name, version)
        
        if export_path is None:
            export_path = f"{model_name}_{model_info['version']}.joblib"
        
        export_path = Path(export_path)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save model
        joblib.dump(model, export_path)
        
        # Save metadata
        metadata_path = export_path.with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump(model_info, f, indent=2)
        
        logger.info(f"Model exported to {export_path}")
        return str(export_path)
    
    def import_model(self, model_path: str, metadata_path: str = None) -> str:
        """Import a model from a file."""
        model_path = Path(model_path)
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Load metadata
        if metadata_path is None:
            metadata_path = model_path.with_suffix('.json')
        
        if Path(metadata_path).exists():
            with open(metadata_path, 'r') as f:
                model_info = json.load(f)
        else:
            # Create basic metadata
            model_info = {
                'model_name': model_path.stem,
                'model_type': 'unknown',
                'target_col': 'unknown',
                'version': datetime.now().strftime("%Y%m%d_%H%M%S"),
                'created_at': datetime.now().isoformat()
            }
        
        # Copy model to model directory
        new_model_path = self.model_dir / model_path.name
        import shutil
        shutil.copy2(model_path, new_model_path)
        
        # Update metadata
        model_info['file_path'] = str(new_model_path)
        model_info['model_size_mb'] = new_model_path.stat().st_size / (1024 * 1024)
        
        model_name = model_info['model_name']
        if model_name not in self.metadata:
            self.metadata[model_name] = []
        
        self.metadata[model_name].append(model_info)
        self._save_metadata()
        
        logger.info(f"Model imported from {model_path}")
        return str(new_model_path)
    
    def get_model_stats(self) -> Dict[str, Any]:
        """Get statistics about stored models."""
        total_models = sum(len(versions) for versions in self.metadata.values())
        total_size = 0
        
        for model_name, versions in self.metadata.items():
            for version_info in versions:
                model_path = Path(version_info['file_path'])
                if model_path.exists():
                    total_size += model_path.stat().st_size
        
        return {
            'total_models': total_models,
            'unique_model_names': len(self.metadata),
            'total_size_mb': total_size / (1024 * 1024),
            'model_directory': str(self.model_dir),
            'models': list(self.metadata.keys())
        }


# Global model persistence instance
model_persistence = ModelPersistence()


def save_model(model: Any, model_name: str, model_type: str, 
               target_col: str, **kwargs) -> str:
    """Convenience function to save a model."""
    return model_persistence.save_model(model, model_name, model_type, target_col, **kwargs)


def load_model(model_name: str, version: str = None) -> Any:
    """Convenience function to load a model."""
    return model_persistence.load_model(model_name, version)


def list_models() -> Dict[str, List[Dict[str, Any]]]:
    """Convenience function to list all models."""
    return model_persistence.list_models()


if __name__ == "__main__":
    # Example usage
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    
    # Create a simple model
    X = np.random.random((100, 5))
    y = np.random.random(100)
    
    model = RandomForestRegressor(n_estimators=10)
    model.fit(X, y)
    
    # Save model
    model_path = save_model(model, "test_model", "regression", "target")
    print(f"Model saved to: {model_path}")
    
    # List models
    models = list_models()
    print("Available models:", models)
    
    # Load model
    loaded_model = load_model("test_model")
    print("Model loaded successfully")
    
    # Get model stats
    stats = model_persistence.get_model_stats()
    print("Model stats:", stats)
