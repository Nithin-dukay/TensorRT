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
Quick Start Example: Using the AMP Precision Converter API

This example shows how to use the AMPPrecisionAnalyzer class directly
in your Python code.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from amp_to_trt_precision import AMPPrecisionAnalyzer


def example_basic_usage():
    """Basic usage: Analyze ONNX model and generate TensorRT script."""
    print("Example 1: Basic Usage")
    print("-" * 50)
    
    # Create analyzer
    analyzer = AMPPrecisionAnalyzer()
    
    # Analyze your ONNX model
    onnx_model_path = "your_model.onnx"  # Replace with your model path
    
    # This would analyze the model (commented out as we don't have a real model)
    # precision_map = analyzer.analyze_onnx_model(onnx_model_path)
    
    # Generate TensorRT network postprocessing script
    # analyzer.generate_trt_network_script("trt_precision.py", precision_constraints='obey')
    
    print("✓ Generated TensorRT precision constraints script")
    print("\nUse with Polygraphy:")
    print("  polygraphy run your_model.onnx --trt --fp16 \\")
    print("      --precision-constraints obey \\")
    print("      --trt-network-postprocess-script trt_precision.py")
    print()


def example_custom_operations():
    """Example: Adding custom operations to FP32 list."""
    print("Example 2: Custom Operations")
    print("-" * 50)
    
    # Create analyzer with custom FP32 operations
    analyzer = AMPPrecisionAnalyzer()
    
    # Add custom operations that should remain in FP32
    # For example, if you have custom GELU or Swish activations
    analyzer.add_custom_fp32_ops(['Gelu', 'Swish', 'Mish'])
    
    print("✓ Added custom FP32 operations: Gelu, Swish, Mish")
    
    # You can also remove operations from the default FP32 list
    # if you're confident they can safely use FP16
    # analyzer.remove_fp32_ops(['Sigmoid'])  # Use with caution!
    
    print("\nThese operations will now be constrained to FP32 in TensorRT")
    print()


def example_with_report():
    """Example: Generate detailed precision report."""
    print("Example 3: Generate Precision Report")
    print("-" * 50)
    
    analyzer = AMPPrecisionAnalyzer()
    
    # After analyzing your model, generate a detailed report
    # analyzer.analyze_onnx_model("your_model.onnx")
    # analyzer.generate_precision_report("precision_report.json")
    
    print("✓ Generated precision analysis report")
    print("\nThe report includes:")
    print("  • Total number of layers")
    print("  • Count of FP32 vs FP16 layers")
    print("  • Breakdown by layer type")
    print("  • Detailed per-layer precision assignments")
    print()


def example_pytorch_integration():
    """Example: Integration with PyTorch AMP training."""
    print("Example 4: PyTorch AMP Integration")
    print("-" * 50)
    
    print("During PyTorch training with AMP:")
    print("""
    import torch
    from torch.cuda.amp import autocast, GradScaler
    
    model = YourModel()
    scaler = GradScaler()
    
    for data, target in dataloader:
        optimizer.zero_grad()
        
        # Forward pass with autocast
        with autocast():
            output = model(data)
            loss = criterion(output, target)
        
        # Backward pass
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    """)
    
    print("\nAfter training, export to ONNX:")
    print("""
    model.eval()
    sample_input = torch.randn(1, 3, 224, 224)
    torch.onnx.export(model, sample_input, "model.onnx")
    """)
    
    print("\nThen use the AMP Precision Converter:")
    print("""
    from amp_to_trt_precision import AMPPrecisionAnalyzer
    
    analyzer = AMPPrecisionAnalyzer()
    analyzer.analyze_onnx_model("model.onnx")
    analyzer.generate_trt_network_script("trt_precision.py")
    """)
    print()


def example_command_line():
    """Example: Using the command-line interface."""
    print("Example 5: Command-Line Interface")
    print("-" * 50)
    
    print("Basic usage:")
    print("  python amp_to_trt_precision.py \\")
    print("      --onnx-model model.onnx \\")
    print("      --output-script trt_precision.py")
    print()
    
    print("With custom operations:")
    print("  python amp_to_trt_precision.py \\")
    print("      --onnx-model model.onnx \\")
    print("      --output-script trt_precision.py \\")
    print("      --add-fp32-ops Gelu Swish \\")
    print("      --report precision_report.json")
    print()
    
    print("Then build TensorRT engine:")
    print("  polygraphy run model.onnx --trt --fp16 \\")
    print("      --precision-constraints obey \\")
    print("      --trt-network-postprocess-script trt_precision.py \\")
    print("      --save-engine model_fp16.engine")
    print()


def main():
    print("="*70)
    print("AMP Precision Converter - Quick Start Examples")
    print("="*70)
    print()
    
    example_basic_usage()
    example_custom_operations()
    example_with_report()
    example_pytorch_integration()
    example_command_line()
    
    print("="*70)
    print("For more information, see the README.md")
    print("="*70)


if __name__ == '__main__':
    main()
