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

"""Model loading utilities for HuggingFace and local models"""

import os
import logging
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import torch
from huggingface_hub import snapshot_download, hf_hub_download
from transformers import AutoModel, AutoConfig

logger = logging.getLogger(__name__)


class ModelLoader:
    """Handles loading models from various sources"""
    
    def __init__(self, cache_dir: Optional[str] = None):
        """
        Initialize ModelLoader
        
        Args:
            cache_dir: Directory to cache downloaded models
        """
        self.cache_dir = cache_dir or os.path.expanduser("~/.cache/trt-multimodal")
        os.makedirs(self.cache_dir, exist_ok=True)
        
    def load_from_huggingface(
        self, 
        model_name: str, 
        revision: Optional[str] = None,
        token: Optional[str] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Load model from HuggingFace Hub
        
        Args:
            model_name: HuggingFace model identifier (e.g., 'black-forest-labs/FLUX.1-dev')
            revision: Specific model revision/commit hash
            token: HuggingFace API token for private models
            
        Returns:
            Tuple of (model, config_dict)
        """
        logger.info(f"Loading model from HuggingFace: {model_name}")
        
        try:
            # Download model files
            model_path = snapshot_download(
                repo_id=model_name,
                revision=revision,
                cache_dir=self.cache_dir,
                token=token,
                allow_patterns=["*.json", "*.safetensors", "*.bin", "*.txt", "*.py"]
            )
            
            logger.info(f"Model downloaded to: {model_path}")
            
            # Load config
            config = AutoConfig.from_pretrained(
                model_name,
                revision=revision,
                cache_dir=self.cache_dir,
                token=token,
                trust_remote_code=True
            )
            
            # Load model
            model = AutoModel.from_pretrained(
                model_name,
                revision=revision,
                cache_dir=self.cache_dir,
                token=token,
                trust_remote_code=True,
                torch_dtype=torch.float32
            )
            
            model.eval()
            
            config_dict = {
                "model_type": config.model_type if hasattr(config, "model_type") else "unknown",
                "architectures": config.architectures if hasattr(config, "architectures") else [],
                "hidden_size": getattr(config, "hidden_size", None),
                "num_attention_heads": getattr(config, "num_attention_heads", None),
                "num_hidden_layers": getattr(config, "num_hidden_layers", None),
            }
            
            return model, config_dict
            
        except Exception as e:
            logger.error(f"Failed to load model from HuggingFace: {e}")
            raise
    
    def load_from_local(self, model_path: str) -> Tuple[Any, Dict[str, Any]]:
        """
        Load model from local path
        
        Args:
            model_path: Path to local model directory or file
            
        Returns:
            Tuple of (model, config_dict)
        """
        logger.info(f"Loading model from local path: {model_path}")
        
        try:
            if os.path.isdir(model_path):
                # Load from directory
                config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
                model = AutoModel.from_pretrained(
                    model_path,
                    trust_remote_code=True,
                    torch_dtype=torch.float32
                )
            else:
                # Load from checkpoint file
                model = torch.load(model_path, map_location="cpu")
                config = None
            
            if hasattr(model, "eval"):
                model.eval()
            
            config_dict = {}
            if config:
                config_dict = {
                    "model_type": config.model_type if hasattr(config, "model_type") else "unknown",
                    "architectures": config.architectures if hasattr(config, "architectures") else [],
                }
            
            return model, config_dict
            
        except Exception as e:
            logger.error(f"Failed to load model from local path: {e}")
            raise
    
    def detect_model_info(self, model: Any) -> Dict[str, Any]:
        """
        Detect model information for conversion
        
        Args:
            model: PyTorch model
            
        Returns:
            Dictionary with model information
        """
        info = {
            "is_vision": False,
            "is_language": False,
            "is_audio": False,
            "is_multimodal": False,
            "input_names": [],
            "output_names": [],
        }
        
        # Detect model type based on architecture
        model_class = model.__class__.__name__.lower()
        
        if any(x in model_class for x in ["vision", "vit", "clip", "dino", "resnet", "efficientnet"]):
            info["is_vision"] = True
            info["input_names"] = ["pixel_values"]
            info["output_names"] = ["logits"]
        
        if any(x in model_class for x in ["bert", "gpt", "llama", "qwen", "t5"]):
            info["is_language"] = True
            info["input_names"] = ["input_ids", "attention_mask"]
            info["output_names"] = ["logits"]
        
        if any(x in model_class for x in ["whisper", "wav2vec", "audio"]):
            info["is_audio"] = True
            info["input_names"] = ["input_features"]
            info["output_names"] = ["logits"]
        
        if any(x in model_class for x in ["llava", "qwen-vl", "multimodal", "flux"]):
            info["is_multimodal"] = True
            info["input_names"] = ["input_ids", "pixel_values", "attention_mask"]
            info["output_names"] = ["logits"]
        
        logger.info(f"Detected model info: {info}")
        return info
