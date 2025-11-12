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
from typing import Optional, Dict, Any, List, Tuple
import torch
import onnx
from onnx import checker, shape_inference
from .utils import Logger, format_bytes


class ONNXExporter:
    """
    Export PyTorch models to ONNX format with dynamic shape support.
    """
    
    def __init__(self, logger: Optional[Logger] = None):
        """
        Initialize ONNXExporter.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or Logger()
    
    def export(
        self,
        model: torch.nn.Module,
        dummy_inputs: Dict[str, torch.Tensor],
        output_path: str,
        input_names: Optional[List[str]] = None,
        output_names: Optional[List[str]] = None,
        dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None,
        opset_version: int = 17,
        do_constant_folding: bool = True,
        verify: bool = True
    ) -> str:
        """
        Export PyTorch model to ONNX format.
        
        Args:
            model: PyTorch model to export
            dummy_inputs: Dictionary of dummy input tensors
            output_path: Path to save ONNX model
            input_names: List of input names
            output_names: List of output names
            dynamic_axes: Dictionary defining dynamic axes for inputs/outputs
            opset_version: ONNX opset version
            do_constant_folding: Whether to perform constant folding optimization
            verify: Whether to verify the exported model
            
        Returns:
            Path to exported ONNX model
        """
        self.logger.info(f"Exporting model to ONNX format (opset {opset_version})...")
        
        # Ensure output directory exists
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Set model to eval mode
        model.eval()
        
        # Prepare input names if not provided
        if input_names is None:
            input_names = list(dummy_inputs.keys())
        
        # Prepare dummy input tuple
        if isinstance(dummy_inputs, dict):
            dummy_input_tuple = tuple(dummy_inputs.values())
        else:
            dummy_input_tuple = dummy_inputs
        
        try:
            # Export to ONNX
            with torch.no_grad():
                torch.onnx.export(
                    model,
                    dummy_input_tuple,
                    str(output_file),
                    input_names=input_names,
                    output_names=output_names,
                    dynamic_axes=dynamic_axes,
                    opset_version=opset_version,
                    do_constant_folding=do_constant_folding,
                    export_params=True,
                    verbose=False
                )
            
            # Get file size
            file_size = output_file.stat().st_size
            self.logger.success(f"Model exported to {output_path} ({format_bytes(file_size)})")
            
            # Verify the exported model
            if verify:
                self.verify_onnx_model(str(output_file))
            
            return str(output_file)
            
        except Exception as e:
            self.logger.error(f"Failed to export model to ONNX: {e}")
            raise
    
    def verify_onnx_model(self, onnx_path: str) -> bool:
        """
        Verify ONNX model validity.
        
        Args:
            onnx_path: Path to ONNX model
            
        Returns:
            True if model is valid
        """
        self.logger.info("Verifying ONNX model...")
        
        try:
            # Load the model
            model = onnx.load(onnx_path)
            
            # Check model validity
            checker.check_model(model)
            self.logger.success("ONNX model is valid")
            
            # Perform shape inference
            try:
                inferred_model = shape_inference.infer_shapes(model)
                self.logger.info("Shape inference completed successfully")
            except Exception as e:
                self.logger.warning(f"Shape inference failed: {e}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"ONNX model verification failed: {e}")
            return False
    
    def get_model_info(self, onnx_path: str) -> Dict[str, Any]:
        """
        Get information about ONNX model.
        
        Args:
            onnx_path: Path to ONNX model
            
        Returns:
            Dictionary containing model information
        """
        try:
            model = onnx.load(onnx_path)
            
            # Get input information
            inputs = []
            for input_tensor in model.graph.input:
                input_info = {
                    "name": input_tensor.name,
                    "type": input_tensor.type.tensor_type.elem_type,
                    "shape": [dim.dim_value if dim.dim_value > 0 else dim.dim_param 
                             for dim in input_tensor.type.tensor_type.shape.dim]
                }
                inputs.append(input_info)
            
            # Get output information
            outputs = []
            for output_tensor in model.graph.output:
                output_info = {
                    "name": output_tensor.name,
                    "type": output_tensor.type.tensor_type.elem_type,
                    "shape": [dim.dim_value if dim.dim_value > 0 else dim.dim_param 
                             for dim in output_tensor.type.tensor_type.shape.dim]
                }
                outputs.append(output_info)
            
            # Get operator information
            ops = {}
            for node in model.graph.node:
                op_type = node.op_type
                ops[op_type] = ops.get(op_type, 0) + 1
            
            info = {
                "ir_version": model.ir_version,
                "opset_version": model.opset_import[0].version if model.opset_import else None,
                "producer_name": model.producer_name,
                "producer_version": model.producer_version,
                "inputs": inputs,
                "outputs": outputs,
                "operators": ops,
                "num_nodes": len(model.graph.node),
            }
            
            return info
            
        except Exception as e:
            self.logger.error(f"Failed to get model info: {e}")
            raise
    
    def optimize_onnx_model(self, onnx_path: str, output_path: Optional[str] = None) -> str:
        """
        Optimize ONNX model using onnxruntime.
        
        Args:
            onnx_path: Path to input ONNX model
            output_path: Path to save optimized model (if None, overwrites input)
            
        Returns:
            Path to optimized model
        """
        self.logger.info("Optimizing ONNX model...")
        
        try:
            from onnxruntime.transformers import optimizer
            
            if output_path is None:
                output_path = onnx_path.replace('.onnx', '_optimized.onnx')
            
            # Optimize model
            optimized_model = optimizer.optimize_model(
                onnx_path,
                model_type='bert',  # Generic optimization
                num_heads=0,
                hidden_size=0,
                optimization_options=None
            )
            
            optimized_model.save_model_to_file(output_path)
            
            # Compare sizes
            original_size = Path(onnx_path).stat().st_size
            optimized_size = Path(output_path).stat().st_size
            reduction = (1 - optimized_size / original_size) * 100
            
            self.logger.success(
                f"Model optimized: {format_bytes(original_size)} → "
                f"{format_bytes(optimized_size)} ({reduction:.1f}% reduction)"
            )
            
            return output_path
            
        except ImportError:
            self.logger.warning("onnxruntime optimizer not available, skipping optimization")
            return onnx_path
        except Exception as e:
            self.logger.warning(f"Optimization failed: {e}")
            return onnx_path
    
    def create_dynamic_axes(
        self,
        input_names: List[str],
        output_names: List[str],
        batch_axis: int = 0,
        sequence_axis: Optional[int] = 1
    ) -> Dict[str, Dict[int, str]]:
        """
        Create dynamic axes configuration for ONNX export.
        
        Args:
            input_names: List of input tensor names
            output_names: List of output tensor names
            batch_axis: Axis index for batch dimension
            sequence_axis: Axis index for sequence dimension (None to disable)
            
        Returns:
            Dictionary defining dynamic axes
        """
        dynamic_axes = {}
        
        # Add dynamic axes for inputs
        for name in input_names:
            axes = {batch_axis: "batch"}
            if sequence_axis is not None:
                axes[sequence_axis] = "sequence"
            dynamic_axes[name] = axes
        
        # Add dynamic axes for outputs
        for name in output_names:
            axes = {batch_axis: "batch"}
            if sequence_axis is not None:
                axes[sequence_axis] = "sequence"
            dynamic_axes[name] = axes
        
        return dynamic_axes
    
    def check_operator_support(self, onnx_path: str) -> Tuple[List[str], List[str]]:
        """
        Check which operators are supported by TensorRT.
        
        Args:
            onnx_path: Path to ONNX model
            
        Returns:
            Tuple of (supported_ops, unsupported_ops)
        """
        # Common TensorRT supported operators
        SUPPORTED_OPS = {
            'Add', 'Sub', 'Mul', 'Div', 'Pow', 'Sqrt', 'Exp', 'Log',
            'MatMul', 'Gemm', 'Conv', 'ConvTranspose', 'BatchNormalization',
            'Relu', 'Sigmoid', 'Tanh', 'Softmax', 'LeakyRelu', 'Elu', 'Selu',
            'MaxPool', 'AveragePool', 'GlobalAveragePool', 'GlobalMaxPool',
            'Reshape', 'Transpose', 'Concat', 'Split', 'Slice', 'Gather',
            'Squeeze', 'Unsqueeze', 'Flatten', 'Identity', 'Dropout',
            'ReduceMean', 'ReduceSum', 'ReduceMax', 'ReduceMin',
            'Cast', 'Clip', 'Pad', 'Constant', 'Shape', 'Resize',
            'LayerNormalization', 'InstanceNormalization', 'GroupNormalization'
        }
        
        try:
            model = onnx.load(onnx_path)
            
            model_ops = set()
            for node in model.graph.node:
                model_ops.add(node.op_type)
            
            supported = sorted(list(model_ops & SUPPORTED_OPS))
            unsupported = sorted(list(model_ops - SUPPORTED_OPS))
            
            if unsupported:
                self.logger.warning(f"Found {len(unsupported)} potentially unsupported operators: {unsupported}")
            else:
                self.logger.success("All operators are supported by TensorRT")
            
            return supported, unsupported
            
        except Exception as e:
            self.logger.error(f"Failed to check operator support: {e}")
            return [], []
