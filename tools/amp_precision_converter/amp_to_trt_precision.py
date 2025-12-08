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
AMP-Aware TensorRT Precision Converter

This tool helps safely convert ONNX FP32 models to TensorRT FP16 engines by analyzing
PyTorch AMP (Automatic Mixed Precision) training patterns and applying appropriate
precision constraints to prevent numerical overflow.

Issue: https://github.com/NVIDIA/TensorRT/issues/4662
"""

import json
import argparse
from typing import Dict, List, Set, Optional, Tuple
from collections import defaultdict
import sys


class AMPPrecisionAnalyzer:
    """
    Analyzes PyTorch AMP training patterns to determine which operations
    should remain in FP32 during TensorRT FP16 inference.
    """
    
    # Operations that are typically sensitive to precision and should remain in FP32
    # Based on PyTorch AMP's default behavior and common numerical stability issues
    DEFAULT_FP32_OPS = {
        # Normalization operations
        'LayerNorm', 'BatchNorm', 'InstanceNorm', 'GroupNorm',
        'LayerNormalization', 'BatchNormalization',
        
        # Activation functions with exponentials
        'Softmax', 'LogSoftmax', 'Sigmoid', 'Tanh',
        
        # Mathematical operations prone to overflow/underflow
        'Exp', 'Log', 'Sqrt', 'Pow', 'Reciprocal',
        
        # Loss-related operations
        'CrossEntropyLoss', 'NLLLoss', 'BCELoss', 'BCEWithLogitsLoss',
        
        # Reduction operations that accumulate
        'ReduceSum', 'ReduceMean', 'ReduceL2',
        
        # Attention-related operations
        'Attention', 'MultiHeadAttention',
    }
    
    # Mapping from ONNX operation types to TensorRT layer types
    ONNX_TO_TRT_LAYER_TYPE = {
        'Softmax': 'SOFTMAX',
        'LayerNormalization': 'NORMALIZATION',
        'BatchNormalization': 'NORMALIZATION',
        'InstanceNormalization': 'NORMALIZATION',
        'Sigmoid': 'ACTIVATION',
        'Tanh': 'ACTIVATION',
        'Exp': 'UNARY',
        'Log': 'UNARY',
        'Sqrt': 'UNARY',
        'Pow': 'ELEMENTWISE',
        'Reciprocal': 'UNARY',
        'Add': 'ELEMENTWISE',
        'Sub': 'ELEMENTWISE',
        'Mul': 'ELEMENTWISE',
        'Div': 'ELEMENTWISE',
        'ReduceSum': 'REDUCE',
        'ReduceMean': 'REDUCE',
        'MatMul': 'MATRIX_MULTIPLY',
        'Gemm': 'FULLY_CONNECTED',
    }
    
    def __init__(self, custom_fp32_ops: Optional[Set[str]] = None):
        """
        Initialize the analyzer.
        
        Args:
            custom_fp32_ops: Additional operation types to keep in FP32
        """
        self.fp32_ops = self.DEFAULT_FP32_OPS.copy()
        if custom_fp32_ops:
            self.fp32_ops.update(custom_fp32_ops)
        
        self.precision_map: Dict[str, str] = {}  # layer_name -> precision
        self.layer_types: Dict[str, str] = {}    # layer_name -> layer_type
    
    def analyze_onnx_model(self, onnx_model_path: str) -> Dict[str, str]:
        """
        Analyze an ONNX model to determine which layers should remain in FP32.
        
        Args:
            onnx_model_path: Path to the ONNX model file
            
        Returns:
            Dictionary mapping layer names to required precision ('FP32' or 'FP16')
        """
        try:
            import onnx
        except ImportError:
            print("Error: onnx package is required. Install with: pip install onnx")
            sys.exit(1)
        
        model = onnx.load(onnx_model_path)
        graph = model.graph
        
        precision_map = {}
        
        for node in graph.node:
            layer_name = node.name if node.name else f"{node.op_type}_{id(node)}"
            op_type = node.op_type
            
            # Store layer type for reference
            self.layer_types[layer_name] = op_type
            
            # Determine if this operation should be FP32
            if op_type in self.fp32_ops:
                precision_map[layer_name] = 'FP32'
            else:
                precision_map[layer_name] = 'FP16'
        
        self.precision_map = precision_map
        return precision_map
    
    def analyze_from_pytorch_trace(self, trace_file: str) -> Dict[str, str]:
        """
        Analyze PyTorch AMP trace to determine precision requirements.
        
        Args:
            trace_file: Path to JSON file containing AMP trace information
            
        Returns:
            Dictionary mapping layer names to required precision
        """
        with open(trace_file, 'r') as f:
            trace_data = json.load(f)
        
        precision_map = {}
        
        for layer_name, info in trace_data.items():
            if info.get('dtype') == 'float32' or info.get('force_fp32', False):
                precision_map[layer_name] = 'FP32'
            else:
                precision_map[layer_name] = 'FP16'
        
        self.precision_map = precision_map
        return precision_map
    
    def generate_trt_network_script(self, output_path: str, 
                                   precision_constraints: str = 'obey') -> None:
        """
        Generate a TensorRT network postprocessing script for Polygraphy.
        
        Args:
            output_path: Path to save the generated script
            precision_constraints: 'obey', 'prefer', or 'none'
        """
        script_content = f'''#!/usr/bin/env python3
#
# Auto-generated TensorRT Network Postprocessing Script
# Generated by AMP-Aware TensorRT Precision Converter
#
# This script applies precision constraints based on PyTorch AMP training patterns
# to prevent numerical overflow during FP16 inference.
#

import tensorrt as trt

def postprocess(network):
    """
    Apply precision constraints to TensorRT network layers.
    
    This function is called by Polygraphy to modify the network after parsing.
    Use with: polygraphy run model.onnx --trt --fp16 --precision-constraints {precision_constraints} \\
                  --trt-network-postprocess-script {output_path}
    
    Args:
        network (trt.INetworkDefinition): The TensorRT network to modify
    """
    
    # Mapping of layer names to required precision
    fp32_layers = {{
'''
        
        # Add FP32 layer names
        fp32_layers = [name for name, prec in self.precision_map.items() if prec == 'FP32']
        for layer_name in fp32_layers:
            script_content += f'        "{layer_name}",\n'
        
        script_content += '''    }
    
    # Apply precision constraints
    layers_constrained = 0
    layers_with_output_type_set = 0
    
    for layer in network:
        if layer.name in fp32_layers:
            # Set computation precision to FP32
            layer.precision = trt.float32
            layers_constrained += 1
            
            # Also set output type to FP32 to prevent intermediate results
            # from being stored in FP16 even if computation is FP32
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.float32)
                layers_with_output_type_set += 1
    
    print(f"[AMP Precision Converter] Constrained {layers_constrained} layers to FP32")
    print(f"[AMP Precision Converter] Set output types for {layers_with_output_type_set} outputs")
    
    # Print layer types that were constrained for debugging
    constrained_types = set()
    for layer in network:
        if layer.name in fp32_layers:
            constrained_types.add(str(layer.type))
    
    if constrained_types:
        print(f"[AMP Precision Converter] Constrained layer types: {', '.join(sorted(constrained_types))}")
'''
        
        with open(output_path, 'w') as f:
            f.write(script_content)
        
        print(f"Generated TensorRT network postprocessing script: {output_path}")
        print(f"Total layers to constrain to FP32: {len(fp32_layers)}")
    
    def generate_precision_report(self, output_path: str) -> None:
        """
        Generate a detailed report of precision assignments.
        
        Args:
            output_path: Path to save the report
        """
        report = {
            'summary': {
                'total_layers': len(self.precision_map),
                'fp32_layers': sum(1 for p in self.precision_map.values() if p == 'FP32'),
                'fp16_layers': sum(1 for p in self.precision_map.values() if p == 'FP16'),
            },
            'fp32_layer_types': {},
            'layers': self.precision_map,
        }
        
        # Count FP32 layers by type
        fp32_type_counts = defaultdict(int)
        for layer_name, precision in self.precision_map.items():
            if precision == 'FP32':
                layer_type = self.layer_types.get(layer_name, 'Unknown')
                fp32_type_counts[layer_type] += 1
        
        report['fp32_layer_types'] = dict(fp32_type_counts)
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\nPrecision Report:")
        print(f"  Total layers: {report['summary']['total_layers']}")
        print(f"  FP32 layers: {report['summary']['fp32_layers']}")
        print(f"  FP16 layers: {report['summary']['fp16_layers']}")
        print(f"\nFP32 layer types:")
        for layer_type, count in sorted(fp32_type_counts.items()):
            print(f"  {layer_type}: {count}")
        print(f"\nDetailed report saved to: {output_path}")
    
    def add_custom_fp32_ops(self, ops: List[str]) -> None:
        """
        Add custom operation types that should remain in FP32.
        
        Args:
            ops: List of operation type names
        """
        self.fp32_ops.update(ops)
    
    def remove_fp32_ops(self, ops: List[str]) -> None:
        """
        Remove operation types from the FP32 list (allow them to use FP16).
        
        Args:
            ops: List of operation type names
        """
        self.fp32_ops.difference_update(ops)


class PyTorchAMPTracer:
    """
    Utility to trace PyTorch model execution with AMP and record precision information.
    """
    
    def __init__(self):
        self.traced_ops = {}
    
    def trace_model(self, model, sample_input, output_path: str) -> None:
        """
        Trace a PyTorch model with AMP to record which operations use FP32.
        
        Args:
            model: PyTorch model
            sample_input: Sample input tensor
            output_path: Path to save trace information
        """
        try:
            import torch
        except ImportError:
            print("Error: torch package is required. Install with: pip install torch")
            sys.exit(1)
        
        # Hook to capture operation precision
        traced_ops = {}
        
        def forward_hook(module, input, output):
            module_name = module.__class__.__name__
            if hasattr(output, 'dtype'):
                dtype = str(output.dtype)
                traced_ops[str(id(module))] = {
                    'module_type': module_name,
                    'dtype': dtype,
                    'force_fp32': dtype == 'torch.float32'
                }
        
        # Register hooks
        hooks = []
        for name, module in model.named_modules():
            if len(list(module.children())) == 0:  # Leaf modules only
                hook = module.register_forward_hook(forward_hook)
                hooks.append(hook)
        
        # Run inference with AMP
        model.eval()
        with torch.cuda.amp.autocast():
            with torch.no_grad():
                _ = model(sample_input)
        
        # Remove hooks
        for hook in hooks:
            hook.remove()
        
        # Save trace
        with open(output_path, 'w') as f:
            json.dump(traced_ops, f, indent=2)
        
        print(f"Traced {len(traced_ops)} operations")
        print(f"Trace saved to: {output_path}")
        
        self.traced_ops = traced_ops


def main():
    parser = argparse.ArgumentParser(
        description='AMP-Aware TensorRT Precision Converter - Safely convert ONNX FP32 models to TensorRT FP16',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Analyze ONNX model and generate TensorRT network script
  python amp_to_trt_precision.py --onnx-model model.onnx --output-script trt_precision.py
  
  # Use with Polygraphy to build TensorRT engine
  polygraphy run model.onnx --trt --fp16 --precision-constraints obey \\
      --trt-network-postprocess-script trt_precision.py --save-engine model_fp16.engine
  
  # Add custom operations to keep in FP32
  python amp_to_trt_precision.py --onnx-model model.onnx --output-script trt_precision.py \\
      --add-fp32-ops Gelu Swish
  
  # Generate precision report
  python amp_to_trt_precision.py --onnx-model model.onnx --output-script trt_precision.py \\
      --report precision_report.json
        '''
    )
    
    parser.add_argument('--onnx-model', type=str, required=True,
                       help='Path to ONNX model file')
    parser.add_argument('--output-script', type=str, required=True,
                       help='Path to save generated TensorRT network postprocessing script')
    parser.add_argument('--precision-constraints', type=str, default='obey',
                       choices=['obey', 'prefer', 'none'],
                       help='Precision constraint mode for TensorRT (default: obey)')
    parser.add_argument('--report', type=str,
                       help='Path to save precision analysis report (JSON)')
    parser.add_argument('--add-fp32-ops', nargs='+',
                       help='Additional operation types to keep in FP32')
    parser.add_argument('--remove-fp32-ops', nargs='+',
                       help='Operation types to allow in FP16 (remove from default FP32 list)')
    parser.add_argument('--pytorch-trace', type=str,
                       help='Path to PyTorch AMP trace file (alternative to ONNX analysis)')
    
    args = parser.parse_args()
    
    # Create analyzer
    analyzer = AMPPrecisionAnalyzer()
    
    # Add/remove custom operations
    if args.add_fp32_ops:
        analyzer.add_custom_fp32_ops(args.add_fp32_ops)
        print(f"Added custom FP32 operations: {', '.join(args.add_fp32_ops)}")
    
    if args.remove_fp32_ops:
        analyzer.remove_fp32_ops(args.remove_fp32_ops)
        print(f"Removed from FP32 list: {', '.join(args.remove_fp32_ops)}")
    
    # Analyze model
    if args.pytorch_trace:
        print(f"Analyzing PyTorch AMP trace: {args.pytorch_trace}")
        analyzer.analyze_from_pytorch_trace(args.pytorch_trace)
    else:
        print(f"Analyzing ONNX model: {args.onnx_model}")
        analyzer.analyze_onnx_model(args.onnx_model)
    
    # Generate TensorRT network script
    analyzer.generate_trt_network_script(args.output_script, args.precision_constraints)
    
    # Generate report if requested
    if args.report:
        analyzer.generate_precision_report(args.report)
    
    print("\n" + "="*70)
    print("Next steps:")
    print("="*70)
    print(f"1. Build TensorRT FP16 engine with precision constraints:")
    print(f"   polygraphy run {args.onnx_model} --trt --fp16 \\")
    print(f"       --precision-constraints {args.precision_constraints} \\")
    print(f"       --trt-network-postprocess-script {args.output_script} \\")
    print(f"       --save-engine model_fp16.engine")
    print()
    print(f"2. Compare with ONNX Runtime to verify accuracy:")
    print(f"   polygraphy run {args.onnx_model} --trt --fp16 \\")
    print(f"       --precision-constraints {args.precision_constraints} \\")
    print(f"       --trt-network-postprocess-script {args.output_script} \\")
    print(f"       --onnxrt --atol 1e-3 --rtol 1e-3")
    print("="*70)


if __name__ == '__main__':
    main()
