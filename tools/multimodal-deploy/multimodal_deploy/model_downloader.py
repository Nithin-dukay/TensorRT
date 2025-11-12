#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Model downloader for HuggingFace and other sources."""

import os
import logging
from typing import Optional, Dict, Any
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download
from tqdm import tqdm


class ModelDownloader:
    """Download and manage models from various sources."""
    
    def __init__(self, cache_dir: Optional[str] = None, logger: Optional[logging.Logger] = None):
        """
        Initialize model downloader.
        
        Args:
            cache_dir: Directory to cache downloaded models
            logger: Logger instance
        """
        self.cache_dir = cache_dir or os.path.expanduser("~/.cache/trt-multimodal")
        self.logger = logger or logging.getLogger(__name__)
        os.makedirs(self.cache_dir, exist_ok=True)
    
    def download_from_huggingface(
        self,
        model_id: str,
        revision: Optional[str] = None,
        allow_patterns: Optional[list] = None,
        ignore_patterns: Optional[list] = None,
    ) -> str:
        """
        Download model from HuggingFace Hub.
        
        Args:
            model_id: HuggingFace model ID (e.g., "black-forest-labs/FLUX.1-dev")
            revision: Specific model revision/commit
            allow_patterns: List of file patterns to download
            ignore_patterns: List of file patterns to ignore
            
        Returns:
            Path to downloaded model directory
            
        Raises:
            Exception: If download fails
        """
        self.logger.info(f"Downloading model from HuggingFace: {model_id}")
        
        try:
            # Default patterns to avoid downloading unnecessary files
            if ignore_patterns is None:
                ignore_patterns = [
                    "*.msgpack",
                    "*.h5",
                    "*.ot",
                    "*.md",
                    "*.txt",
                    "*.json",  # May want to keep some JSON files
                ]
            
            model_path = snapshot_download(
                repo_id=model_id,
                revision=revision,
                cache_dir=self.cache_dir,
                allow_patterns=allow_patterns,
                ignore_patterns=ignore_patterns,
                resume_download=True,
            )
            
            self.logger.info(f"Model downloaded to: {model_path}")
            return model_path
            
        except Exception as e:
            self.logger.error(f"Failed to download model: {e}")
            raise
    
    def download_file(
        self,
        model_id: str,
        filename: str,
        revision: Optional[str] = None,
    ) -> str:
        """
        Download a specific file from HuggingFace Hub.
        
        Args:
            model_id: HuggingFace model ID
            filename: Name of file to download
            revision: Specific model revision/commit
            
        Returns:
            Path to downloaded file
        """
        self.logger.info(f"Downloading file {filename} from {model_id}")
        
        try:
            file_path = hf_hub_download(
                repo_id=model_id,
                filename=filename,
                revision=revision,
                cache_dir=self.cache_dir,
                resume_download=True,
            )
            
            self.logger.info(f"File downloaded to: {file_path}")
            return file_path
            
        except Exception as e:
            self.logger.error(f"Failed to download file: {e}")
            raise
    
    def get_model_info(self, model_id: str) -> Dict[str, Any]:
        """
        Get information about a model from HuggingFace.
        
        Args:
            model_id: HuggingFace model ID
            
        Returns:
            Dictionary with model information
        """
        try:
            from huggingface_hub import model_info
            
            info = model_info(model_id)
            
            return {
                'id': info.id,
                'author': info.author,
                'sha': info.sha,
                'last_modified': str(info.lastModified),
                'tags': info.tags,
                'pipeline_tag': info.pipeline_tag,
                'library_name': info.library_name,
            }
            
        except Exception as e:
            self.logger.warning(f"Failed to get model info: {e}")
            return {}
    
    def validate_model_path(self, model_path: str) -> bool:
        """
        Validate that model path exists and contains expected files.
        
        Args:
            model_path: Path to model directory
            
        Returns:
            True if valid, False otherwise
        """
        if not os.path.exists(model_path):
            self.logger.error(f"Model path does not exist: {model_path}")
            return False
        
        if not os.path.isdir(model_path):
            self.logger.error(f"Model path is not a directory: {model_path}")
            return False
        
        # Check for common model files
        common_files = [
            'config.json',
            'pytorch_model.bin',
            'model.safetensors',
            'tf_model.h5',
        ]
        
        has_model_file = any(
            os.path.exists(os.path.join(model_path, f))
            for f in common_files
        )
        
        if not has_model_file:
            self.logger.warning(
                f"No common model files found in {model_path}. "
                "This may not be a valid model directory."
            )
        
        return True
    
    def get_local_model_path(self, model_id: str) -> Optional[str]:
        """
        Get path to locally cached model if it exists.
        
        Args:
            model_id: HuggingFace model ID
            
        Returns:
            Path to cached model, or None if not cached
        """
        # HuggingFace cache structure
        cache_path = os.path.join(
            self.cache_dir,
            "models--" + model_id.replace("/", "--")
        )
        
        if os.path.exists(cache_path):
            # Find the snapshots directory
            snapshots_dir = os.path.join(cache_path, "snapshots")
            if os.path.exists(snapshots_dir):
                # Get the most recent snapshot
                snapshots = os.listdir(snapshots_dir)
                if snapshots:
                    latest_snapshot = sorted(snapshots)[-1]
                    return os.path.join(snapshots_dir, latest_snapshot)
        
        return None
    
    def clear_cache(self, model_id: Optional[str] = None) -> None:
        """
        Clear cached models.
        
        Args:
            model_id: Specific model to clear, or None to clear all
        """
        if model_id:
            cache_path = os.path.join(
                self.cache_dir,
                "models--" + model_id.replace("/", "--")
            )
            if os.path.exists(cache_path):
                import shutil
                shutil.rmtree(cache_path)
                self.logger.info(f"Cleared cache for {model_id}")
        else:
            import shutil
            if os.path.exists(self.cache_dir):
                shutil.rmtree(self.cache_dir)
                os.makedirs(self.cache_dir, exist_ok=True)
                self.logger.info("Cleared all model cache")
