#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""
Model Profile Manager

Manages model profiles and configurations for different multi-modal architectures.
"""

import re
import yaml
import logging
from pathlib import Path
from typing import Dict, Optional, Any

logger = logging.getLogger(__name__)


class ModelProfileManager:
    """Manages model profiles for different architectures."""
    
    def __init__(self, profiles_file: Optional[str] = None):
        """
        Initialize the model profile manager.
        
        Args:
            profiles_file: Path to the profiles YAML file
        """
        if profiles_file is None:
            # Use default profiles file
            profiles_file = Path(__file__).parent.parent / "model_profiles.yaml"
        
        self.profiles_file = Path(profiles_file)
        self.profiles = self._load_profiles()
    
    def _load_profiles(self) -> Dict[str, Any]:
        """Load model profiles from YAML file."""
        try:
            with open(self.profiles_file, 'r') as f:
                data = yaml.safe_load(f)
                return data.get('profiles', {})
        except Exception as e:
            logger.warning(f"Failed to load profiles from {self.profiles_file}: {e}")
            return {}
    
    def detect_profile(self, model_id: str) -> Optional[str]:
        """
        Detect the appropriate profile for a model based on its ID.
        
        Args:
            model_id: Model identifier (e.g., HuggingFace repo name)
        
        Returns:
            Profile name or None if no match found
        """
        for profile_name, profile_config in self.profiles.items():
            pattern = profile_config.get('pattern', '')
            if pattern and re.search(pattern, model_id, re.IGNORECASE):
                logger.info(f"Detected profile '{profile_name}' for model '{model_id}'")
                return profile_name
        
        logger.warning(f"No profile detected for model '{model_id}', using default")
        return None
    
    def get_profile(self, profile_name: str) -> Optional[Dict[str, Any]]:
        """
        Get a specific profile configuration.
        
        Args:
            profile_name: Name of the profile
        
        Returns:
            Profile configuration dictionary or None
        """
        return self.profiles.get(profile_name)
    
    def get_model_config(self, model_id: str, profile_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Get the configuration for a model.
        
        Args:
            model_id: Model identifier
            profile_name: Optional profile name (auto-detected if not provided)
        
        Returns:
            Model configuration dictionary
        """
        if profile_name is None:
            profile_name = self.detect_profile(model_id)
        
        if profile_name and profile_name in self.profiles:
            config = self.profiles[profile_name].copy()
            logger.info(f"Using profile '{profile_name}' for model '{model_id}'")
            return config
        
        # Return default configuration
        logger.info(f"Using default configuration for model '{model_id}'")
        return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration for unknown models."""
        return {
            'model_type': 'auto',
            'framework': 'transformers',
            'optimization': {
                'precision': 'fp16',
                'workspace_size': 4096,
                'max_batch_size': 8
            },
            'dynamic_axes': {}
        }
    
    def list_profiles(self) -> list:
        """List all available profiles."""
        return list(self.profiles.keys())
    
    def get_input_spec(self, profile_name: str) -> Optional[list]:
        """Get input specification for a profile."""
        profile = self.get_profile(profile_name)
        if profile:
            return profile.get('inputs', [])
        return None
    
    def get_output_spec(self, profile_name: str) -> Optional[list]:
        """Get output specification for a profile."""
        profile = self.get_profile(profile_name)
        if profile:
            return profile.get('outputs', [])
        return None
    
    def get_dynamic_axes(self, profile_name: str) -> Dict[str, Any]:
        """Get dynamic axes configuration for a profile."""
        profile = self.get_profile(profile_name)
        if profile:
            return profile.get('dynamic_axes', {})
        return {}
    
    def get_optimization_config(self, profile_name: str) -> Dict[str, Any]:
        """Get optimization configuration for a profile."""
        profile = self.get_profile(profile_name)
        if profile:
            return profile.get('optimization', {})
        return {}
