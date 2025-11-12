#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""
Configuration management for multi-modal model deployment
"""

import os
import yaml
import logging
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class ConfigManager:
    """Manages configuration for model deployment."""

    def __init__(self):
        """Initialize the configuration manager."""
        self.templates_dir = Path(__file__).parent.parent / "configs"

    def load_config(self, config_path: str) -> Dict[str, Any]:
        """
        Load configuration from YAML file.

        Args:
            config_path: Path to configuration file

        Returns:
            Configuration dictionary
        """
        logger.info(f"Loading configuration from: {config_path}")
        
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            logger.info("Configuration loaded successfully")
            return config
        
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
            raise

    def get_template(self, model_type: str) -> Dict[str, Any]:
        """
        Get pre-configured template for a model type.

        Args:
            model_type: Type of model (flux, qwen-vl, llava, whisper, etc.)

        Returns:
            Configuration dictionary
        """
        template_path = self.templates_dir / f"{model_type}.yaml"
        
        if not template_path.exists():
            logger.warning(f"Template not found: {template_path}")
            return self.create_default_config()
        
        return self.load_config(str(template_path))

    def create_default_config(self) -> Dict[str, Any]:
        """
        Create default configuration.

        Returns:
            Default configuration dictionary
        """
        return {
            'model': {
                'framework': 'pytorch',
                'precision': 'fp32'
            },
            'conversion': {
                'onnx': {
                    'opset_version': 17,
                    'dynamic_axes': {}
                },
                'tensorrt': {
                    'workspace_size': 4096,
                    'fp16': False,
                    'int8': False
                }
            },
            'triton': {
                'platform': 'tensorrt_plan',
                'max_batch_size': 8,
                'instance_count': 1,
                'dynamic_batching': True
            },
            'inputs': [
                {
                    'name': 'input_0',
                    'dtype': 'TYPE_FP32',
                    'dims': [-1]
                }
            ],
            'outputs': [
                {
                    'name': 'output_0',
                    'dtype': 'TYPE_FP32',
                    'dims': [-1]
                }
            ]
        }

    def merge_cli_args(self, config: Dict[str, Any], args) -> Dict[str, Any]:
        """
        Merge CLI arguments into configuration.

        Args:
            config: Base configuration
            args: Parsed CLI arguments

        Returns:
            Merged configuration
        """
        # Update conversion settings
        if hasattr(args, 'fp16') and args.fp16:
            config['conversion']['tensorrt']['fp16'] = True
        
        if hasattr(args, 'int8') and args.int8:
            config['conversion']['tensorrt']['int8'] = True
        
        if hasattr(args, 'workspace_size'):
            config['conversion']['tensorrt']['workspace_size'] = args.workspace_size

        # Update Triton settings
        if hasattr(args, 'max_batch_size'):
            config['triton']['max_batch_size'] = args.max_batch_size
        
        if hasattr(args, 'instance_count'):
            config['triton']['instance_count'] = args.instance_count

        return config

    def save_config(self, config: Dict[str, Any], output_path: str):
        """
        Save configuration to YAML file.

        Args:
            config: Configuration dictionary
            output_path: Path to save configuration
        """
        logger.info(f"Saving configuration to: {output_path}")
        
        try:
            with open(output_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False, sort_keys=False)
            
            logger.info("Configuration saved successfully")
        
        except Exception as e:
            logger.error(f"Failed to save configuration: {e}")
            raise

    def validate_config(self, config: Dict[str, Any]) -> bool:
        """
        Validate configuration.

        Args:
            config: Configuration dictionary

        Returns:
            True if valid, False otherwise
        """
        required_keys = ['model', 'conversion', 'inputs', 'outputs']
        
        for key in required_keys:
            if key not in config:
                logger.error(f"Missing required configuration key: {key}")
                return False
        
        logger.info("✓ Configuration validation passed")
        return True
