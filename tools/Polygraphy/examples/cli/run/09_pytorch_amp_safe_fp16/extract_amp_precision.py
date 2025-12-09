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
Utility script to extract precision information from PyTorch models trained with AMP.

This script traces a PyTorch model's execution with autocast enabled and records
which operations run in FP32 vs FP16. This information can then be used to apply
appropriate precision constraints when converting to TensorRT.
"""

import argparse
import json
import torch
import torch.nn as nn
from collections import defaultdict
from typing import Dict, List, Set
import onnx


class AMPPrecisionTracer:
    """
    Traces PyTorch model execution with AMP to determine which operations
    should run in FP32 vs FP16.
    """
    
    def __init__(self):
        self.fp32_ops = set()
        self.fp16_ops = set()
        self.op_dtypes = defaultdict(list)
        
    def _get_op_name(self, module, input_tensor):
        """Get a unique identifier for an operation."""
        return f"{module.__class__.__name__}_{id(module)}"
    
    def register_hooks(self, model):
        """Register forward hooks to track operation precisions."""
        
        def forward_hook(module, input, output):
            op_name = self._get_op_name(module, input)
            
            # Check input dtype
            if isinstance(input, tuple) and len(input) > 0:
                input_tensor = input[0]
                if isinstance(input_tensor, torch.Tensor):
                    dtype = input_tensor.dtype
                    self.op_dtypes[op_name].append(dtype)
                    
                    if dtype == torch.float32:
                        self.fp32_ops.add(module.__class__.__name__)
                    elif dtype == torch.float16:
                        self.fp16_ops.add(module.__class__.__name__)
            
            # Check output dtype
            if isinstance(output, torch.Tensor):
                dtype = output.dtype
                self.op_dtypes[op_name].append(dtype)
                
                if dtype == torch.float32:
                    self.fp32_ops.add(module.__class__.__name__)
                elif dtype == torch.float16:
                    self.fp16_ops.add(module.__class__.__name__)
        
        # Register hooks for all modules
        for module in model.modules():
            if not isinstance(module, nn.Sequential) and not isinstance(module, nn.ModuleList):
                module.register_forward_hook(forward_hook)
    
    def trace_model(self, model, sample_input, use_amp=True):
        """
        Trace model execution to determine operation precisions.
        
        Args:
            model: PyTorch model to trace
            sample_input: Sample input tensor
            use_amp: Whether to use automatic mixed precision
        """
        model.eval()
        self.register_hooks(model)
        
        with torch.no_grad():
            if use_amp:
                with torch.cuda.amp.autocast():
                    _ = model(sample_input)
            else:
                _ = model(sample_input)
    
    def get_precision_map(self) -> Dict[str, str]:
        """
        Get a mapping of operation types to their required precision.
        
        Returns:
            Dictionary mapping operation names to 'fp32' or 'fp16'
        """
        precision_map = {}
        
        # Operations that appeared in FP32 should stay in FP32
        for op in self.fp32_ops:
            precision_map[op] = "fp32"
        
        # Operations that only appeared in FP16 can use FP16
        for op in self.fp16_ops:
            if op not in self.fp32_ops:
                precision_map[op] = "fp16"
        
        return precision_map


def extract_onnx_node_types(onnx_path: str) -> Dict[str, List[str]]:
    """
    Extract node types from ONNX model.
    
    Args:
        onnx_path: Path to ONNX model
        
    Returns:
        Dictionary mapping node names to their operation types
    """
    model = onnx.load(onnx_path)
    node_map = {}
    
    for node in model.graph.node:
        node_map[node.name] = node.op_type
    
    return node_map


def map_pytorch_to_onnx_ops() -> Dict[str, List[str]]:
    """
    Create a mapping from PyTorch operation names to ONNX operation types.
    
    Returns:
        Dictionary mapping PyTorch op names to possible ONNX op types
    """
    return {
        # Linear layers
        "Linear": ["Gemm", "MatMul"],
        "Conv1d": ["Conv"],
        "Conv2d": ["Conv"],
        "Conv3d": ["Conv"],
        "ConvTranspose1d": ["ConvTranspose"],
        "ConvTranspose2d": ["ConvTranspose"],
        "ConvTranspose3d": ["ConvTranspose"],
        
        # Normalization layers
        "BatchNorm1d": ["BatchNormalization"],
        "BatchNorm2d": ["BatchNormalization"],
        "BatchNorm3d": ["BatchNormalization"],
        "LayerNorm": ["ReduceMean", "Sub", "Pow", "Sqrt", "Div", "Mul", "Add"],
        "GroupNorm": ["ReduceMean", "Sub", "Pow", "Sqrt", "Div", "Mul", "Add"],
        "InstanceNorm1d": ["InstanceNormalization"],
        "InstanceNorm2d": ["InstanceNormalization"],
        "InstanceNorm3d": ["InstanceNormalization"],
        
        # Activation functions
        "ReLU": ["Relu"],
        "LeakyReLU": ["LeakyRelu"],
        "PReLU": ["PRelu"],
        "ELU": ["Elu"],
        "GELU": ["Gelu"],
        "Sigmoid": ["Sigmoid"],
        "Tanh": ["Tanh"],
        "Softmax": ["Softmax"],
        "LogSoftmax": ["LogSoftmax"],
        "Softplus": ["Softplus"],
        "Softsign": ["Softsign"],
        
        # Pooling layers
        "MaxPool1d": ["MaxPool"],
        "MaxPool2d": ["MaxPool"],
        "MaxPool3d": ["MaxPool"],
        "AvgPool1d": ["AveragePool"],
        "AvgPool2d": ["AveragePool"],
        "AvgPool3d": ["AveragePool"],
        "AdaptiveAvgPool1d": ["GlobalAveragePool", "AveragePool"],
        "AdaptiveAvgPool2d": ["GlobalAveragePool", "AveragePool"],
        "AdaptiveAvgPool3d": ["GlobalAveragePool", "AveragePool"],
        
        # Dropout
        "Dropout": ["Dropout"],
        
        # Embedding
        "Embedding": ["Gather"],
    }


def create_tensorrt_precision_constraints(
    pytorch_precision_map: Dict[str, str],
    onnx_path: str,
    output_path: str
):
    """
    Create a JSON file with TensorRT precision constraints based on PyTorch AMP info.
    
    Args:
        pytorch_precision_map: Mapping of PyTorch ops to required precision
        onnx_path: Path to ONNX model
        output_path: Path to save the precision constraints JSON
    """
    # Get ONNX node information
    onnx_nodes = extract_onnx_node_types(onnx_path)
    
    # Get PyTorch to ONNX mapping
    pytorch_to_onnx = map_pytorch_to_onnx_ops()
    
    # Create constraints for ONNX nodes
    constraints = {
        "node_constraints": {},
        "op_type_constraints": {},
        "pytorch_op_map": pytorch_precision_map
    }
    
    # Map PyTorch operations to ONNX operation types
    for pytorch_op, precision in pytorch_precision_map.items():
        if pytorch_op in pytorch_to_onnx:
            onnx_ops = pytorch_to_onnx[pytorch_op]
            for onnx_op in onnx_ops:
                # Only set to FP32 if required, otherwise allow TensorRT to optimize
                if precision == "fp32":
                    constraints["op_type_constraints"][onnx_op] = "fp32"
    
    # Save to JSON
    with open(output_path, 'w') as f:
        json.dump(constraints, f, indent=2)
    
    print(f"Precision constraints saved to: {output_path}")
    print(f"\nOperations that should run in FP32:")
    for op_type, precision in constraints["op_type_constraints"].items():
        if precision == "fp32":
            print(f"  - {op_type}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract AMP precision information from PyTorch model"
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to PyTorch model script (should define a 'create_model' function)"
    )
    parser.add_argument(
        "--onnx",
        required=True,
        help="Path to ONNX model exported from the PyTorch model"
    )
    parser.add_argument(
        "--output",
        default="amp_precision_constraints.json",
        help="Output path for precision constraints JSON"
    )
    parser.add_argument(
        "--input-shape",
        nargs="+",
        type=int,
        default=[1, 3, 224, 224],
        help="Input shape for the model (default: 1 3 224 224)"
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run the model on"
    )
    
    args = parser.parse_args()
    
    # Import the model
    import importlib.util
    spec = importlib.util.spec_from_file_location("model_module", args.model)
    model_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model_module)
    
    # Create model
    model = model_module.create_model()
    model = model.to(args.device)
    
    # Create sample input
    sample_input = torch.randn(*args.input_shape).to(args.device)
    
    # Trace model with AMP
    tracer = AMPPrecisionTracer()
    tracer.trace_model(model, sample_input, use_amp=True)
    
    # Get precision map
    precision_map = tracer.get_precision_map()
    
    print("PyTorch AMP Precision Analysis:")
    print(f"  FP32 operations: {sorted(tracer.fp32_ops)}")
    print(f"  FP16 operations: {sorted(tracer.fp16_ops)}")
    
    # Create TensorRT constraints
    create_tensorrt_precision_constraints(
        precision_map,
        args.onnx,
        args.output
    )


if __name__ == "__main__":
    main()
