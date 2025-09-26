"""
Logging configuration and utilities.
"""

import logging
import logging.config
import os
from pathlib import Path
from typing import Optional

from ..config import config


def setup_logging(logging_config_path: Optional[str] = None) -> None:
    """Set up logging configuration."""
    if logging_config_path is None:
        logging_config_path = Path(__file__).parent.parent.parent / "config" / "logging.yaml"
    
    # Create logs directory if it doesn't exist
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    # Load logging configuration
    if os.path.exists(logging_config_path):
        import yaml
        with open(logging_config_path, 'r') as f:
            logging_config = yaml.safe_load(f)
        logging.config.dictConfig(logging_config)
    else:
        # Fallback to basic configuration
        logging.basicConfig(
            level=getattr(logging, config.logging.level),
            format=config.logging.format,
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(config.logging.file)
            ]
        )


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance."""
    return logging.getLogger(name)


# Set up logging when module is imported
setup_logging()
