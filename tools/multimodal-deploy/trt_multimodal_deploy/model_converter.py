#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Model Converter Module

Handles conversion of models from various frameworks (PyTorch, HuggingFace) to ONNX format
with operator compatibility checking and error handling.
"""

import os
import logging
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

logger = logging.getLogger(__name__)


class ModelConverter:
    """Converts models from various frameworks to ONNX format."""
    
    SUPPORTED_FRAMEWORKS = ['pytorch', 'huggingface', 'onnx']
    UNSUPPORTED_OPS = ['OneHot', 'IsNan', 'NonZero', 'TopK']  # Common problematic ops
    
    def __init__(self, output_dir: str = './models'):
        """
        Initialize ModelConverter.
        
        Args:
            output_dir: Directory to save converted models
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def convert_to_onnx(
        self,
        model_name: str,
        framework: str = 'huggingface',
        model_path: Optional[str] = None,
        input_shapes: Optional[Dict[str, List[int]]] = None,
        opset_version: int = 17,
        dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None,
        **kwargs
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Convert model to ONNX format.
        
        Args:
            model_name: Name or path of the model
            framework: Source framework ('pytorch', 'huggingface', 'onnx')
            model_path: Local path to model (if not using HuggingFace)
            input_shapes: Dictionary of input names to shapes
            opset_version: ONNX opset version
            dynamic_axes: Dynamic axes configuration for inputs/outputs
            **kwargs: Additional framework-specific arguments
            
        Returns:
            Tuple of (onnx_path, metadata)
        """
        logger.info(f"Converting {model_name} from {framework} to ONNX...")
        
        if framework == 'onnx':
            return self._handle_onnx_model(model_name, model_path)
        elif framework == 'huggingface':
            return self._convert_huggingface_to_onnx(
                model_name, input_shapes, opset_version, dynamic_axes, **kwargs
            )
        elif framework == 'pytorch':
            return self._convert_pytorch_to_onnx(
                model_name, model_path, input_shapes, opset_version, dynamic_axes, **kwargs
            )
        else:
            raise ValueError(f"Unsupported framework: {framework}")
    
    def _handle_onnx_model(self, model_name: str, model_path: Optional[str]) -> Tuple[str, Dict]:
        """Handle already-ONNX models."""
        import shutil
        
        if model_path and os.path.exists(model_path):
            output_path = self.output_dir / f"{Path(model_name).stem}.onnx"
            shutil.copy(model_path, output_path)
            logger.info(f"Copied ONNX model to {output_path}")
            
            metadata = self._extract_onnx_metadata(str(output_path))
            return str(output_path), metadata
        else:
            raise FileNotFoundError(f"ONNX model not found at {model_path}")
    
    def _convert_huggingface_to_onnx(
        self,
        model_name: str,
        input_shapes: Optional[Dict],
        opset_version: int,
        dynamic_axes: Optional[Dict],
        **kwargs
    ) -> Tuple[str, Dict]:
        """Convert HuggingFace model to ONNX."""
        try:
            from transformers import AutoModel, AutoTokenizer, AutoConfig
            import torch
            
            logger.info(f"Loading HuggingFace model: {model_name}")
            
            # Load model and tokenizer
            revision = kwargs.get('revision', None)
            config = AutoConfig.from_pretrained(model_name, revision=revision)
            model = AutoModel.from_pretrained(model_name, revision=revision)
            tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
            
            model.eval()
            
            # Prepare dummy inputs
            if input_shapes is None:
                input_shapes = self._get_default_input_shapes(config)
            
            dummy_inputs = self._create_dummy_inputs(tokenizer, input_shapes)
            
            # Set up dynamic axes if not provided
            if dynamic_axes is None:
                dynamic_axes = self._get_default_dynamic_axes(dummy_inputs)
            
            # Export to ONNX
            output_path = self.output_dir / f"{model_name.replace('/', '_')}.onnx"
            
            with torch.no_grad():
                torch.onnx.export(
                    model,
                    tuple(dummy_inputs.values()) if isinstance(dummy_inputs, dict) else dummy_inputs,
                    str(output_path),
                    input_names=list(dummy_inputs.keys()) if isinstance(dummy_inputs, dict) else ['input'],
                    output_names=['output'],
                    dynamic_axes=dynamic_axes,
                    opset_version=opset_version,
                    do_constant_folding=True,
                    export_params=True,
                )
            
            logger.info(f"Successfully exported to {output_path}")
            
            # Validate and check for unsupported ops
            metadata = self._validate_onnx_model(str(output_path))
            metadata['model_type'] = config.model_type
            metadata['framework'] = 'huggingface'
            
            return str(output_path), metadata
            
        except Exception as e:
            logger.error(f"Failed to convert HuggingFace model: {e}")
            raise
    
    def _convert_pytorch_to_onnx(
        self,
        model_name: str,
        model_path: str,
        input_shapes: Dict,
        opset_version: int,
        dynamic_axes: Optional[Dict],
        **kwargs
    ) -> Tuple[str, Dict]:
        """Convert PyTorch model to ONNX."""
        try:
            import torch
            
            logger.info(f"Loading PyTorch model from: {model_path}")
            
            # Load model
            model = torch.load(model_path, map_location='cpu')
            if isinstance(model, dict) and 'model' in model:
                model = model['model']
            
            model.eval()
            
            # Create dummy inputs
            dummy_inputs = {}
            for name, shape in input_shapes.items():
                dummy_inputs[name] = torch.randn(*shape)
            
            # Export to ONNX
            output_path = self.output_dir / f"{model_name}.onnx"
            
            with torch.no_grad():
                torch.onnx.export(
                    model,
                    tuple(dummy_inputs.values()),
                    str(output_path),
                    input_names=list(dummy_inputs.keys()),
                    output_names=['output'],
                    dynamic_axes=dynamic_axes,
                    opset_version=opset_version,
                    do_constant_folding=True,
                )
            
            logger.info(f"Successfully exported to {output_path}")
            
            metadata = self._validate_onnx_model(str(output_path))
            metadata['framework'] = 'pytorch'
            
            return str(output_path), metadata
            
        except Exception as e:
            logger.error(f"Failed to convert PyTorch model: {e}")
            raise
    
    def _validate_onnx_model(self, onnx_path: str) -> Dict[str, Any]:
        """Validate ONNX model and check for unsupported operators."""
        try:
            import onnx
            from onnx import checker, shape_inference
            
            logger.info("Validating ONNX model...")
            
            # Load and check model
            model = onnx.load(onnx_path)
            checker.check_model(model)
            
            # Infer shapes
            try:
                model = shape_inference.infer_shapes(model)
                onnx.save(model, onnx_path)
            except Exception as e:
                logger.warning(f"Shape inference failed: {e}")
            
            # Extract metadata
            metadata = self._extract_onnx_metadata(onnx_path)
            
            # Check for unsupported operators
            unsupported = self._check_unsupported_ops(model)
            if unsupported:
                logger.warning(f"Found potentially unsupported operators: {unsupported}")
                metadata['unsupported_ops'] = unsupported
                metadata['warnings'] = [
                    f"Operator {op} may not be supported in TensorRT. "
                    "Consider using a different opset version or model architecture."
                    for op in unsupported
                ]
            
            logger.info("ONNX model validation successful")
            return metadata
            
        except Exception as e:
            logger.error(f"ONNX validation failed: {e}")
            raise
    
    def _extract_onnx_metadata(self, onnx_path: str) -> Dict[str, Any]:
        """Extract metadata from ONNX model."""
        import onnx
        
        model = onnx.load(onnx_path)
        
        metadata = {
            'inputs': {},
            'outputs': {},
            'opset_version': model.opset_import[0].version if model.opset_import else None,
        }
        
        # Extract input information
        for input_tensor in model.graph.input:
            shape = [dim.dim_value if dim.dim_value > 0 else -1 
                    for dim in input_tensor.type.tensor_type.shape.dim]
            metadata['inputs'][input_tensor.name] = {
                'shape': shape,
                'dtype': input_tensor.type.tensor_type.elem_type
            }
        
        # Extract output information
        for output_tensor in model.graph.output:
            shape = [dim.dim_value if dim.dim_value > 0 else -1 
                    for dim in output_tensor.type.tensor_type.shape.dim]
            metadata['outputs'][output_tensor.name] = {
                'shape': shape,
                'dtype': output_tensor.type.tensor_type.elem_type
            }
        
        return metadata
    
    def _check_unsupported_ops(self, model) -> List[str]:
        """Check for operators that may not be supported in TensorRT."""
        unsupported = []
        
        for node in model.graph.node:
            if node.op_type in self.UNSUPPORTED_OPS:
                if node.op_type not in unsupported:
                    unsupported.append(node.op_type)
        
        return unsupported
    
    def _get_default_input_shapes(self, config) -> Dict[str, List[int]]:
        """Get default input shapes based on model config."""
        return {
            'input_ids': [1, 128],
            'attention_mask': [1, 128],
        }
    
    def _create_dummy_inputs(self, tokenizer, input_shapes: Dict):
        """Create dummy inputs for model export."""
        import torch
        
        dummy_inputs = {}
        for name, shape in input_shapes.items():
            if 'input_ids' in name or 'token' in name:
                dummy_inputs[name] = torch.randint(0, 1000, shape)
            else:
                dummy_inputs[name] = torch.ones(shape, dtype=torch.long)
        
        return dummy_inputs
    
    def _get_default_dynamic_axes(self, dummy_inputs: Dict) -> Dict[str, Dict[int, str]]:
        """Get default dynamic axes configuration."""
        dynamic_axes = {}
        for name in dummy_inputs.keys():
            dynamic_axes[name] = {0: 'batch_size', 1: 'sequence_length'}
        dynamic_axes['output'] = {0: 'batch_size'}
        return dynamic_axes
