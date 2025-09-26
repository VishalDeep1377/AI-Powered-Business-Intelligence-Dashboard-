"""
Configuration management for the AI-Powered BI Dashboard.
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class DataConfig:
    """Data configuration settings."""
    sample_csv: str
    start_date: str
    end_date: str
    n_products: int
    n_regions: int
    api_endpoint: str
    cache_ttl_seconds: int


@dataclass
class ModelConfig:
    """Model configuration settings."""
    forecast_model: str
    forecast_horizon_days: int
    retrain_freq_days: int
    validation_split: float
    min_training_days: int


@dataclass
class AnomalyConfig:
    """Anomaly detection configuration settings."""
    method: str
    contamination: float
    z_score_threshold: float


@dataclass
class AppConfig:
    """Application configuration settings."""
    title: str
    cache_ttl_seconds: int
    max_upload_size_mb: int
    default_date_range_days: int


@dataclass
class LoggingConfig:
    """Logging configuration settings."""
    level: str
    format: str
    file: str
    max_bytes: int
    backup_count: int


@dataclass
class APIConfig:
    """API configuration settings."""
    host: str
    port: int
    speed_multiplier: float
    max_events_per_second: int


@dataclass
class OpenAIConfig:
    """OpenAI configuration settings."""
    enabled: bool
    model: str
    max_tokens: int
    temperature: float


class Config:
    """Main configuration class."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize configuration from YAML file."""
        if config_path is None:
            config_path = Path(__file__).parent.parent / "config" / "config.yaml"
        
        self.config_path = Path(config_path)
        self._load_config()
    
    def _load_config(self) -> None:
        """Load configuration from YAML file."""
        try:
            with open(self.config_path, 'r') as file:
                config_data = yaml.safe_load(file)
            
            # Load environment variables
            self._load_env_vars()
            
            # Create configuration objects
            self.data = DataConfig(**config_data['data'])
            self.model = ModelConfig(**config_data['model'])
            self.anomaly = AnomalyConfig(**config_data['anomaly'])
            self.app = AppConfig(**config_data['app'])
            self.logging = LoggingConfig(**config_data['logging'])
            self.api = APIConfig(**config_data['api'])
            self.openai = OpenAIConfig(**config_data['openai'])
            
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML configuration: {e}")
        except KeyError as e:
            raise ValueError(f"Missing required configuration key: {e}")
    
    def _load_env_vars(self) -> None:
        """Load environment variables and override config values."""
        # OpenAI API key
        if os.getenv('OPENAI_API_KEY'):
            os.environ['OPENAI_API_KEY'] = os.getenv('OPENAI_API_KEY')
        
        # Database URL (if using external database)
        if os.getenv('DATABASE_URL'):
            os.environ['DATABASE_URL'] = os.getenv('DATABASE_URL')
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by dot notation key."""
        keys = key.split('.')
        value = self.__dict__
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k, default)
            else:
                value = getattr(value, k, default)
            
            if value is None:
                return default
        
        return value
    
    def update(self, key: str, value: Any) -> None:
        """Update configuration value by dot notation key."""
        keys = key.split('.')
        config = self
        
        for k in keys[:-1]:
            if hasattr(config, k):
                config = getattr(config, k)
            else:
                return
        
        if hasattr(config, keys[-1]):
            setattr(config, keys[-1], value)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'anomaly': self.anomaly.__dict__,
            'app': self.app.__dict__,
            'logging': self.logging.__dict__,
            'api': self.api.__dict__,
            'openai': self.openai.__dict__,
        }


# Global configuration instance
config = Config()
