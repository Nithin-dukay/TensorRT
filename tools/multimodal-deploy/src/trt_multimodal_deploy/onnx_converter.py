"""
SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

ONNX Converter Module
Handles model export to ONNX format with operator compatibility checks
"""

import logging
import os
from pathlib import Path
from typing import Optional, Dict, Any, List
import json

logger = logging.getLogger(__name__)


class ONNXConverter:
    """Converts models to ONNX format with compatibility validation."""
    
    # Supported model types and their export strategies
    SUPPORTED_MODELS = {
        'flux': {'framework': 'diffusers', 'type': 'diffusion'},
        'qwen': {'framework': 'transformers', 'type': 'vision-language'},
        'llava': {'framework': 'transformers', 'type': 'vision-language'},
        'whisper': {'framework': 'transformers', 'type': 'audio'},
        'stable-diffusion': {'framework': 'diffusers', 'type': 'diffusion'},
        'clip': {'framework': 'transformers', 'type': 'vision-language'},
    }
    
    # Known problematic operators and their workarounds
    OPERATOR_WORKAROUNDS = {
        'OneHot': 'Use torch.nn.functional.one_hot with explicit dtype',
        'IsNan': 'Replace with torch.isnan before export',
        'NonZero': 'May require opset version >= 13',
        'ScatterND': 'Ensure opset version >= 11',
        'Resize': 'Use opset version >= 11 for better support',
    }
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize ONNX converter.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.opset_version = config.get('onnx', {}).get('opset_version', 17)
        self.dynamic_axes = config.get('onnx', {}).get('dynamic_axes', {})
        
    def convert(
        self,
        model_name: str,
        output_dir: Path,
        revision: Optional[str] = None,
        auto_profiles: bool = False
    ) -> Path:
        """
        Convert model to ONNX format.
        
        Args:
            model_name: HuggingFace model ID or local path
            output_dir: Directory to save ONNX model
            revision: Specific model revision
            auto_profiles: Automatically detect dynamic shape profiles
            
        Returns:
            Path to exported ONNX model
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Converting model: {model_name}")
        logger.info(f"ONNX opset version: {self.opset_version}")
        
        # Detect model type
        model_type = self._detect_model_type(model_name)
        logger.info(f"Detected model type: {model_type}")
        
        # Select appropriate export strategy
        if model_type in ['vision-language', 'audio']:
            onnx_path = self._export_transformers_model(
                model_name, output_dir, revision, auto_profiles
            )
        elif model_type == 'diffusion':
            onnx_path = self._export_diffusion_model(
                model_name, output_dir, revision, auto_profiles
            )
        else:
            onnx_path = self._export_generic_model(
                model_name, output_dir, revision, auto_profiles
            )
        
        # Validate ONNX model
        self._validate_onnx(onnx_path)
        
        # Check for problematic operators
        self._check_operators(onnx_path)
        
        # Save metadata
        self._save_metadata(onnx_path, model_name, model_type)
        
        return onnx_path
    
    def _detect_model_type(self, model_name: str) -> str:
        """Detect model type from name."""
        model_lower = model_name.lower()
        
        for key, info in self.SUPPORTED_MODELS.items():
            if key in model_lower:
                return info['type']
        
        # Default to generic
        return 'generic'
    
    def _export_transformers_model(
        self,
        model_name: str,
        output_dir: Path,
        revision: Optional[str],
        auto_profiles: bool
    ) -> Path:
        """Export HuggingFace Transformers model to ONNX."""
        try:
            from transformers import AutoModel, AutoTokenizer
            from transformers.onnx import export as onnx_export
            import torch
        except ImportError:
            logger.error("transformers and torch are required for model export")
            raise
        
        logger.info("Loading model from HuggingFace...")
        
        # Load model and tokenizer
        try:
            model = AutoModel.from_pretrained(
                model_name,
                revision=revision,
                trust_remote_code=True
            )
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                revision=revision,
                trust_remote_code=True
            )
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
        
        model.eval()
        
        # Prepare output path
        onnx_path = output_dir / "model.onnx"
        
        logger.info("Exporting to ONNX format...")
        
        # Create dummy inputs
        dummy_input = tokenizer("This is a test", return_tensors="pt")
        
        # Configure dynamic axes
        dynamic_axes = self.dynamic_axes or {
            'input_ids': {0: 'batch', 1: 'sequence'},
            'attention_mask': {0: 'batch', 1: 'sequence'},
        }
        
        if auto_profiles:
            logger.info("Auto-detecting dynamic shape profiles...")
            dynamic_axes = self._auto_detect_profiles(model, dummy_input)
        
        # Export to ONNX
        try:
            torch.onnx.export(
                model,
                tuple(dummy_input.values()),
                str(onnx_path),
                input_names=list(dummy_input.keys()),
                output_names=['output'],
                dynamic_axes=dynamic_axes,
                opset_version=self.opset_version,
                do_constant_folding=True,
                export_params=True,
            )
        except Exception as e:
            logger.error(f"ONNX export failed: {e}")
            logger.info("Attempting export with operator compatibility mode...")
            
            # Retry with more compatible settings
            torch.onnx.export(
                model,
                tuple(dummy_input.values()),
                str(onnx_path),
                input_names=list(dummy_input.keys()),
                output_names=['output'],
                opset_version=13,  # More compatible opset
                do_constant_folding=False,
                export_params=True,
            )
        
        logger.info(f"Model exported to: {onnx_path}")
        return onnx_path
    
    def _export_diffusion_model(
        self,
        model_name: str,
        output_dir: Path,
        revision: Optional[str],
        auto_profiles: bool
    ) -> Path:
        """Export diffusion model (e.g., Stable Diffusion, FLUX) to ONNX."""
        try:
            from diffusers import DiffusionPipeline
            import torch
        except ImportError:
            logger.error("diffusers and torch are required for diffusion model export")
            raise
        
        logger.info("Loading diffusion model...")
        
        try:
            pipeline = DiffusionPipeline.from_pretrained(
                model_name,
                revision=revision,
                torch_dtype=torch.float32,
                trust_remote_code=True
            )
        except Exception as e:
            logger.error(f"Failed to load diffusion model: {e}")
            raise
        
        # Export individual components
        onnx_path = output_dir / "unet.onnx"
        
        logger.info("Exporting UNet to ONNX...")
        
        # Create dummy inputs for UNet
        batch_size = 1
        num_channels = 4
        height = 64
        width = 64
        
        dummy_latents = torch.randn(batch_size, num_channels, height, width)
        dummy_timestep = torch.tensor([1])
        dummy_encoder_hidden_states = torch.randn(batch_size, 77, 768)
        
        # Export UNet
        try:
            torch.onnx.export(
                pipeline.unet,
                (dummy_latents, dummy_timestep, dummy_encoder_hidden_states),
                str(onnx_path),
                input_names=['latents', 'timestep', 'encoder_hidden_states'],
                output_names=['out_sample'],
                dynamic_axes={
                    'latents': {0: 'batch'},
                    'encoder_hidden_states': {0: 'batch'},
                },
                opset_version=self.opset_version,
                do_constant_folding=True,
            )
        except Exception as e:
            logger.error(f"UNet export failed: {e}")
            raise
        
        logger.info(f"UNet exported to: {onnx_path}")
        return onnx_path
    
    def _export_generic_model(
        self,
        model_name: str,
        output_dir: Path,
        revision: Optional[str],
        auto_profiles: bool
    ) -> Path:
        """Export generic PyTorch model to ONNX."""
        logger.warning("Using generic export strategy")
        logger.warning("For best results, use a supported model type or provide custom export logic")
        
        onnx_path = output_dir / "model.onnx"
        
        # Create placeholder ONNX file with instructions
        instructions = {
            "status": "manual_export_required",
            "message": "This model type requires manual ONNX export",
            "steps": [
                "1. Load your model in PyTorch",
                "2. Create appropriate dummy inputs",
                "3. Use torch.onnx.export() with correct parameters",
                "4. Save the ONNX model to this location"
            ],
            "output_path": str(onnx_path),
            "recommended_opset": self.opset_version
        }
        
        instructions_path = output_dir / "export_instructions.json"
        with open(instructions_path, 'w') as f:
            json.dump(instructions, f, indent=2)
        
        logger.info(f"Export instructions saved to: {instructions_path}")
        logger.info("Please complete manual export and re-run with --onnx-path")
        
        raise NotImplementedError(
            f"Automatic export not supported for model type. "
            f"See {instructions_path} for manual export instructions."
        )
    
    def _auto_detect_profiles(self, model, dummy_input) -> Dict[str, Dict[int, str]]:
        """Auto-detect dynamic shape profiles from model."""
        logger.info("Analyzing model inputs for dynamic shapes...")
        
        dynamic_axes = {}
        
        for name, tensor in dummy_input.items():
            if hasattr(tensor, 'shape'):
                axes = {}
                for i, dim in enumerate(tensor.shape):
                    if i == 0:
                        axes[i] = 'batch'
                    elif dim > 1:
                        axes[i] = f'{name}_dim_{i}'
                
                if axes:
                    dynamic_axes[name] = axes
        
        logger.info(f"Detected dynamic axes: {dynamic_axes}")
        return dynamic_axes
    
    def _validate_onnx(self, onnx_path: Path):
        """Validate exported ONNX model."""
        try:
            import onnx
        except ImportError:
            logger.warning("onnx package not available, skipping validation")
            return
        
        logger.info("Validating ONNX model...")
        
        try:
            model = onnx.load(str(onnx_path))
            onnx.checker.check_model(model)
            logger.info("✓ ONNX model validation passed")
        except Exception as e:
            logger.warning(f"ONNX validation warning: {e}")
    
    def _check_operators(self, onnx_path: Path):
        """Check for problematic operators in ONNX model."""
        try:
            import onnx
        except ImportError:
            return
        
        logger.info("Checking for problematic operators...")
        
        try:
            model = onnx.load(str(onnx_path))
            
            # Get all operators
            operators = set()
            for node in model.graph.node:
                operators.add(node.op_type)
            
            # Check for known problematic operators
            problematic = []
            for op in operators:
                if op in self.OPERATOR_WORKAROUNDS:
                    problematic.append(op)
            
            if problematic:
                logger.warning("Found potentially problematic operators:")
                for op in problematic:
                    logger.warning(f"  - {op}: {self.OPERATOR_WORKAROUNDS[op]}")
            else:
                logger.info("✓ No known problematic operators found")
                
        except Exception as e:
            logger.warning(f"Operator check failed: {e}")
    
    def _save_metadata(self, onnx_path: Path, model_name: str, model_type: str):
        """Save model metadata."""
        metadata = {
            'model_name': model_name,
            'model_type': model_type,
            'onnx_path': str(onnx_path),
            'opset_version': self.opset_version,
            'dynamic_axes': self.dynamic_axes,
        }
        
        metadata_path = onnx_path.parent / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Metadata saved to: {metadata_path}")
