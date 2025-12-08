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
Complete Example: PyTorch AMP Model to TensorRT FP16 with Safe Precision Constraints

This example demonstrates the complete workflow:
1. Define a PyTorch model with precision-sensitive operations
2. Train with AMP (simulated)
3. Export to ONNX
4. Analyze precision requirements
5. Build TensorRT FP16 engine with constraints
6. Validate numerical accuracy
"""

import torch
import torch.nn as nn
import numpy as np
import sys
import os

# Add parent directory to path to import the converter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from amp_to_trt_precision import AMPPrecisionAnalyzer


class PrecisionSensitiveModel(nn.Module):
    """
    Example model with operations that are sensitive to FP16 precision.
    
    This model includes:
    - LayerNorm (sensitive to precision)
    - Softmax (can overflow in FP16)
    - Matrix multiplications (can use FP16)
    """
    
    def __init__(self, hidden_size=768):
        super().__init__()
        self.hidden_size = hidden_size
        
        # Linear layers (can safely use FP16)
        self.fc1 = nn.Linear(hidden_size, hidden_size * 4)
        self.fc2 = nn.Linear(hidden_size * 4, hidden_size)
        
        # Precision-sensitive operations
        self.layer_norm1 = nn.LayerNorm(hidden_size)
        self.layer_norm2 = nn.LayerNorm(hidden_size)
        
        # Activation that can overflow in FP16
        self.softmax = nn.Softmax(dim=-1)
        
    def forward(self, x):
        # Input normalization (should be FP32)
        x = self.layer_norm1(x)
        
        # Feed-forward network
        residual = x
        x = self.fc1(x)
        x = torch.nn.functional.gelu(x)  # GELU can be sensitive
        x = self.fc2(x)
        
        # Residual connection and normalization (should be FP32)
        x = x + residual
        x = self.layer_norm2(x)
        
        # Attention-like operation with softmax (should be FP32)
        # Simulate attention scores
        attention_scores = torch.matmul(x, x.transpose(-2, -1))
        attention_scores = attention_scores / np.sqrt(self.hidden_size)
        attention_probs = self.softmax(attention_scores)  # Softmax should be FP32
        
        # Apply attention
        output = torch.matmul(attention_probs, x)
        
        return output


def export_to_onnx(model, sample_input, onnx_path):
    """Export PyTorch model to ONNX format."""
    print(f"\n{'='*70}")
    print("Step 1: Exporting PyTorch model to ONNX")
    print(f"{'='*70}")
    
    model.eval()
    
    # Export with dynamic axes for flexibility
    torch.onnx.export(
        model,
        sample_input,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size', 1: 'sequence_length'},
            'output': {0: 'batch_size', 1: 'sequence_length'}
        }
    )
    
    print(f"✓ Model exported to: {onnx_path}")
    
    # Verify ONNX model
    try:
        import onnx
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print(f"✓ ONNX model validation passed")
    except Exception as e:
        print(f"⚠ ONNX model validation warning: {e}")


def analyze_and_generate_constraints(onnx_path, script_path, report_path):
    """Analyze ONNX model and generate TensorRT precision constraints."""
    print(f"\n{'='*70}")
    print("Step 2: Analyzing precision requirements")
    print(f"{'='*70}")
    
    analyzer = AMPPrecisionAnalyzer()
    
    # Analyze the ONNX model
    precision_map = analyzer.analyze_onnx_model(onnx_path)
    
    print(f"\nAnalysis complete:")
    print(f"  Total layers: {len(precision_map)}")
    print(f"  FP32 layers: {sum(1 for p in precision_map.values() if p == 'FP32')}")
    print(f"  FP16 layers: {sum(1 for p in precision_map.values() if p == 'FP16')}")
    
    # Generate TensorRT network script
    analyzer.generate_trt_network_script(script_path, precision_constraints='obey')
    
    # Generate detailed report
    analyzer.generate_precision_report(report_path)
    
    return analyzer


def build_tensorrt_engine(onnx_path, script_path, engine_path):
    """Build TensorRT FP16 engine with precision constraints."""
    print(f"\n{'='*70}")
    print("Step 3: Building TensorRT FP16 engine with precision constraints")
    print(f"{'='*70}")
    
    import subprocess
    
    # Build engine using Polygraphy
    cmd = [
        'polygraphy', 'convert', onnx_path,
        '--output', engine_path,
        '--fp16',
        '--precision-constraints', 'obey',
        '--trt-network-postprocess-script', script_path,
        '--verbose'
    ]
    
    print(f"Running command:")
    print(f"  {' '.join(cmd)}")
    print()
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(result.stdout)
        print(f"✓ TensorRT engine built successfully: {engine_path}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error building TensorRT engine:")
        print(e.stderr)
        return False
    except FileNotFoundError:
        print(f"⚠ Polygraphy not found. Install with: pip install polygraphy")
        print(f"  You can manually build the engine using:")
        print(f"  polygraphy convert {onnx_path} --output {engine_path} --fp16 \\")
        print(f"      --precision-constraints obey --trt-network-postprocess-script {script_path}")
        return False


def validate_accuracy(onnx_path, script_path):
    """Validate numerical accuracy between ONNX Runtime and TensorRT."""
    print(f"\n{'='*70}")
    print("Step 4: Validating numerical accuracy")
    print(f"{'='*70}")
    
    import subprocess
    
    # Compare ONNX Runtime (FP32) vs TensorRT (FP16 with constraints)
    cmd = [
        'polygraphy', 'run', onnx_path,
        '--onnxrt',
        '--trt', '--fp16',
        '--precision-constraints', 'obey',
        '--trt-network-postprocess-script', script_path,
        '--atol', '1e-2',  # Absolute tolerance
        '--rtol', '1e-2',  # Relative tolerance
    ]
    
    print(f"Running accuracy validation:")
    print(f"  {' '.join(cmd)}")
    print()
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(result.stdout)
        print(f"✓ Accuracy validation passed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Accuracy validation failed:")
        print(e.stderr)
        print(f"\nThis may indicate that additional layers need FP32 precision.")
        print(f"Try adding more operations to the FP32 list using --add-fp32-ops")
        return False
    except FileNotFoundError:
        print(f"⚠ Polygraphy not found. Skipping validation.")
        return False


def main():
    print("="*70)
    print("AMP-Aware TensorRT FP16 Conversion - Complete Example")
    print("="*70)
    print("\nThis example demonstrates safe conversion of a PyTorch AMP model")
    print("to TensorRT FP16 with appropriate precision constraints.")
    
    # Configuration
    batch_size = 2
    sequence_length = 128
    hidden_size = 768
    
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    
    onnx_path = os.path.join(output_dir, "model.onnx")
    script_path = os.path.join(output_dir, "trt_precision_constraints.py")
    report_path = os.path.join(output_dir, "precision_report.json")
    engine_path = os.path.join(output_dir, "model_fp16.engine")
    
    # Create model
    print(f"\nCreating model with hidden_size={hidden_size}")
    model = PrecisionSensitiveModel(hidden_size=hidden_size)
    model.eval()
    
    # Create sample input
    sample_input = torch.randn(batch_size, sequence_length, hidden_size)
    
    # Simulate AMP training (just for demonstration)
    print(f"Model would typically be trained with PyTorch AMP:")
    print(f"  with torch.cuda.amp.autocast():")
    print(f"      output = model(input)")
    
    # Step 1: Export to ONNX
    export_to_onnx(model, sample_input, onnx_path)
    
    # Step 2: Analyze and generate constraints
    analyzer = analyze_and_generate_constraints(onnx_path, script_path, report_path)
    
    # Step 3: Build TensorRT engine (optional, requires TensorRT)
    print(f"\n{'='*70}")
    print("Optional: Build TensorRT engine")
    print(f"{'='*70}")
    print(f"\nTo build the TensorRT FP16 engine, run:")
    print(f"  polygraphy convert {onnx_path} --output {engine_path} --fp16 \\")
    print(f"      --precision-constraints obey --trt-network-postprocess-script {script_path}")
    
    # Step 4: Validate accuracy (optional, requires TensorRT and ONNX Runtime)
    print(f"\n{'='*70}")
    print("Optional: Validate accuracy")
    print(f"{'='*70}")
    print(f"\nTo validate numerical accuracy, run:")
    print(f"  polygraphy run {onnx_path} --onnxrt --trt --fp16 \\")
    print(f"      --precision-constraints obey --trt-network-postprocess-script {script_path} \\")
    print(f"      --atol 1e-2 --rtol 1e-2")
    
    # Summary
    print(f"\n{'='*70}")
    print("Summary")
    print(f"{'='*70}")
    print(f"\nGenerated files:")
    print(f"  1. ONNX model: {onnx_path}")
    print(f"  2. TensorRT precision script: {script_path}")
    print(f"  3. Precision analysis report: {report_path}")
    print(f"\nThe precision constraints script ensures that:")
    print(f"  • LayerNorm operations remain in FP32")
    print(f"  • Softmax operations remain in FP32")
    print(f"  • Other precision-sensitive ops remain in FP32")
    print(f"  • Matrix multiplications can use FP16 for performance")
    print(f"\nThis prevents numerical overflow while maintaining performance!")
    print("="*70)


if __name__ == '__main__':
    main()
