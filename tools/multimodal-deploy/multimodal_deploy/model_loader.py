#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import os
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import torch
from transformers import AutoModel, AutoTokenizer, AutoProcessor, AutoConfig
from huggingface_hub import snapshot_download, hf_hub_download
from .utils import Logger, format_bytes, get_model_size


class ModelLoader:
    """
    Load models from HuggingFace Hub or local paths.
    Supports various model types including vision, language, and multi-modal models.
    """
    
    def __init__(self, cache_dir: Optional[str] = None, logger: Optional[Logger] = None):
        """
        Initialize ModelLoader.
        
        Args:
            cache_dir: Directory to cache downloaded models
            logger: Logger instance
        """
        self.cache_dir = cache_dir or os.path.expanduser("~/.cache/trt-multimodal")
        self.logger = logger or Logger()
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
    
    def load_from_huggingface(
        self,
        model_name: str,
        revision: Optional[str] = None,
        token: Optional[str] = None,
        trust_remote_code: bool = False,
        device: str = "cuda"
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        """
        Load model from HuggingFace Hub.
        
        Args:
            model_name: HuggingFace model identifier (e.g., "black-forest-labs/FLUX.1-dev")
            revision: Specific model revision/commit hash
            token: HuggingFace API token for private models
            trust_remote_code: Whether to trust remote code execution
            device: Device to load model on
            
        Returns:
            Tuple of (model, processor/tokenizer, config_dict)
        """
        self.logger.info(f"Loading model from HuggingFace: {model_name}")
        
        try:
            # Load config first to determine model type
            config = AutoConfig.from_pretrained(
                model_name,
                revision=revision,
                token=token,
                trust_remote_code=trust_remote_code,
                cache_dir=self.cache_dir
            )
            
            model_type = config.model_type if hasattr(config, 'model_type') else "unknown"
            self.logger.info(f"Detected model type: {model_type}")
            
            # Load model
            self.logger.info("Loading model weights...")
            model = AutoModel.from_pretrained(
                model_name,
                revision=revision,
                token=token,
                trust_remote_code=trust_remote_code,
                cache_dir=self.cache_dir,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32
            )
            
            if device == "cuda" and torch.cuda.is_available():
                model = model.to(device)
            
            # Load processor/tokenizer
            processor = None
            try:
                self.logger.info("Loading processor...")
                processor = AutoProcessor.from_pretrained(
                    model_name,
                    revision=revision,
                    token=token,
                    trust_remote_code=trust_remote_code,
                    cache_dir=self.cache_dir
                )
            except Exception:
                try:
                    self.logger.info("Processor not found, trying tokenizer...")
                    processor = AutoTokenizer.from_pretrained(
                        model_name,
                        revision=revision,
                        token=token,
                        trust_remote_code=trust_remote_code,
                        cache_dir=self.cache_dir
                    )
                except Exception as e:
                    self.logger.warning(f"Could not load processor/tokenizer: {e}")
            
            # Extract model configuration
            config_dict = {
                "model_name": model_name,
                "model_type": model_type,
                "revision": revision,
                "architecture": config.architectures if hasattr(config, 'architectures') else [],
                "hidden_size": getattr(config, 'hidden_size', None),
                "num_layers": getattr(config, 'num_hidden_layers', None),
                "vocab_size": getattr(config, 'vocab_size', None),
            }
            
            self.logger.success(f"Model loaded successfully: {model_name}")
            
            return model, processor, config_dict
            
        except Exception as e:
            self.logger.error(f"Failed to load model from HuggingFace: {e}")
            raise
    
    def load_from_local(
        self,
        model_path: str,
        device: str = "cuda"
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        """
        Load model from local path.
        
        Args:
            model_path: Path to local model directory
            device: Device to load model on
            
        Returns:
            Tuple of (model, processor/tokenizer, config_dict)
        """
        self.logger.info(f"Loading model from local path: {model_path}")
        
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model path does not exist: {model_path}")
        
        try:
            # Load config
            config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
            model_type = config.model_type if hasattr(config, 'model_type') else "unknown"
            
            # Load model
            model = AutoModel.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32
            )
            
            if device == "cuda" and torch.cuda.is_available():
                model = model.to(device)
            
            # Load processor/tokenizer
            processor = None
            try:
                processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
            except Exception:
                try:
                    processor = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
                except Exception as e:
                    self.logger.warning(f"Could not load processor/tokenizer: {e}")
            
            # Extract configuration
            config_dict = {
                "model_path": model_path,
                "model_type": model_type,
                "architecture": config.architectures if hasattr(config, 'architectures') else [],
            }
            
            model_size = get_model_size(model_path)
            self.logger.success(f"Model loaded successfully from {model_path} ({format_bytes(model_size)})")
            
            return model, processor, config_dict
            
        except Exception as e:
            self.logger.error(f"Failed to load model from local path: {e}")
            raise
    
    def download_model(
        self,
        model_name: str,
        revision: Optional[str] = None,
        token: Optional[str] = None,
        allow_patterns: Optional[list] = None,
        ignore_patterns: Optional[list] = None
    ) -> str:
        """
        Download model from HuggingFace Hub without loading.
        
        Args:
            model_name: HuggingFace model identifier
            revision: Specific model revision
            token: HuggingFace API token
            allow_patterns: List of file patterns to download
            ignore_patterns: List of file patterns to ignore
            
        Returns:
            Path to downloaded model directory
        """
        self.logger.info(f"Downloading model: {model_name}")
        
        try:
            model_path = snapshot_download(
                repo_id=model_name,
                revision=revision,
                token=token,
                cache_dir=self.cache_dir,
                allow_patterns=allow_patterns,
                ignore_patterns=ignore_patterns
            )
            
            model_size = get_model_size(model_path)
            self.logger.success(f"Model downloaded to {model_path} ({format_bytes(model_size)})")
            
            return model_path
            
        except Exception as e:
            self.logger.error(f"Failed to download model: {e}")
            raise
    
    def get_model_info(self, model_name: str, token: Optional[str] = None) -> Dict[str, Any]:
        """
        Get model information without downloading.
        
        Args:
            model_name: HuggingFace model identifier
            token: HuggingFace API token
            
        Returns:
            Dictionary containing model information
        """
        try:
            from huggingface_hub import model_info
            
            info = model_info(model_name, token=token)
            
            return {
                "model_id": info.modelId,
                "author": info.author,
                "sha": info.sha,
                "last_modified": str(info.lastModified),
                "tags": info.tags,
                "pipeline_tag": info.pipeline_tag,
                "library_name": info.library_name,
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get model info: {e}")
            raise
