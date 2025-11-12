"""
SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Configuration Manager Module
Handles loading and validation of configuration files
"""

import logging
import yaml
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class ConfigManager:
    """Manages configuration for model deployment."""
    
    DEFAULT_CONFIG = {
        'model': {
            'name': None,
            'revision': None,
            'custom_name': None,
        },
        'onnx': {
            'opset_version': 17,
            'dynamic_axes': {},
        },
        'tensorrt': {
            'workspace_size_mb': 4096,
            'fp16': False,
            'int8': False,
            'min_batch': 1,
            'opt_batch': 1,
            'max_batch': 8,
        },
        'triton': {
            'http_port': 8000,
            'grpc_port': 8001,
            'metrics_port': 8002,
            'max_batch_size': 8,
        },
    }
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to YAML configuration file
        """
        self.config = self.DEFAULT_CONFIG.copy()
        
        if config_path:
            self.load_config(config_path)
    
    def load_config(self, config_path: str):
        """Load configuration from YAML file."""
        config_file = Path(config_path)
        
        if not config_file.exists():
            logger.warning(f"Config file not found: {config_path}")
            logger.info("Using default configuration")
            return
        
        logger.info(f"Loading configuration from: {config_path}")
        
        try:
            with open(config_file, 'r') as f:
                user_config = yaml.safe_load(f)
            
            if user_config:
                self._merge_config(user_config)
                logger.info("✓ Configuration loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            logger.info("Using default configuration")
    
    def _merge_config(self, user_config: Dict[str, Any]):
        """Merge user configuration with defaults."""
        for key, value in user_config.items():
            if key in self.config:
                if isinstance(value, dict) and isinstance(self.config[key], dict):
                    self.config[key].update(value)
                else:
                    self.config[key] = value
            else:
                self.config[key] = value
    
    def get_config(self) -> Dict[str, Any]:
        """Get current configuration."""
        return self.config
    
    def save_config(self, output_path: str):
        """Save current configuration to file."""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False, sort_keys=False)
        
        logger.info(f"Configuration saved to: {output_path}")
