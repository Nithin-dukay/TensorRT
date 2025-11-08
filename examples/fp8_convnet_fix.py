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

"""
FP8 ConvNet Quantization Fix for Issue #4461

This script demonstrates the correct way to configure FP8 quantization for ConvNets
to avoid FP32 outputs and enable proper Conv+BN+ReLU fusion.

Problem: Conv+BN layers output FP32 instead of FP8, causing slow performance
Solution: Add trt_high_precision_dtype parameter to quantization config
"""

import torch
import torchvision

try:
    import modelopt.torch.quantization as mtq
except ImportError:
    print("ERROR: modelopt not installed. Install with: pip install nvidia-modelopt")
    exit(1)

# ============================================================================
# INCORRECT Configuration (Original Issue)
# ============================================================================
INCORRECT_FP8_CFG = {
    "quant_cfg": {
        "*weight_quantizer": {"num_bits": (4, 3), "axis": None},  # Missing trt_high_precision_dtype!
        "*input_quantizer": {"num_bits": (4, 3), "axis": None},   # Missing trt_high_precision_dtype!
        "*output_quantizer": {"enable": False},
        "nn.BatchNorm1d": {"*": {"enable": False}},
        "nn.BatchNorm2d": {"*": {"enable": False}},
        "nn.BatchNorm3d": {"*": {"enable": False}},
        "default": {"enable": False},
    },
    "algorithm": "max",
}

# ============================================================================
# CORRECT Configuration (Fixed)
# ============================================================================
CORRECT_FP8_FP16_CFG = {
    "quant_cfg": {
        "*weight_quantizer": {
            "num_bits": (4, 3), 
            "axis": None,
            "trt_high_precision_dtype": "Half"  # FIX: Add this parameter
        },
        "*input_quantizer": {
            "num_bits": (4, 3), 
            "axis": None,
            "trt_high_precision_dtype": "Half"  # FIX: Add this parameter
        },
        "*output_quantizer": {"enable": False},
        "nn.BatchNorm1d": {"*": {"enable": False}},
        "nn.BatchNorm2d": {"*": {"enable": False}},
        "nn.BatchNorm3d": {"*": {"enable": False}},
        "default": {"enable": False},
    },
    "algorithm": "max",
}

# Alternative: BFloat16 for better numerical stability
CORRECT_FP8_BF16_CFG = {
    "quant_cfg": {
        "*weight_quantizer": {
            "num_bits": (4, 3), 
            "axis": None,
            "trt_high_precision_dtype": "BFloat16"  # Use BF16 instead of FP16
        },
        "*input_quantizer": {
            "num_bits": (4, 3), 
            "axis": None,
            "trt_high_precision_dtype": "BFloat16"
        },
        "*output_quantizer": {"enable": False},
        "nn.BatchNorm1d": {"*": {"enable": False}},
        "nn.BatchNorm2d": {"*": {"enable": False}},
        "nn.BatchNorm3d": {"*": {"enable": False}},
        "default": {"enable": False},
    },
    "algorithm": "max",
}

# ============================================================================
# Helper Functions
# ============================================================================

def check_gpu_compatibility():
    """Check if GPU supports FP8 (compute capability >= 8.9)"""
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available")
        return False
    
    device_props = torch.cuda.get_device_properties(0)
    compute_capability = device_props.major * 10 + device_props.minor
    
    print(f"GPU: {device_props.name}")
    print(f"Compute Capability: {device_props.major}.{device_props.minor}")
    
    if compute_capability < 89:
        print(f"WARNING: FP8 requires compute capability >= 8.9 (Ada/Hopper)")
        print(f"Your GPU has compute capability {device_props.major}.{device_props.minor}")
        return False
    
    return True

def calibration_loop(model, num_steps=32):
    """Run calibration for quantization"""
    print(f"Running calibration for {num_steps} steps...")
    model.eval()
    with torch.no_grad():
        for i in range(num_steps):
            data = torch.randn(16, 3, 224, 224, device='cuda')
            model(data)
            if (i + 1) % 10 == 0:
                print(f"  Calibration step {i + 1}/{num_steps}")

def generate_fp8_scales(model):
    """
    Adjust FP8 scales for ONNX export compatibility.
    This is a workaround for a known PyTorch ONNX export bug.
    """
    print("Generating FP8 scales...")
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)):
            if hasattr(module, 'input_quantizer') and hasattr(module.input_quantizer, '_amax'):
                module.input_quantizer._num_bits = 8
                module.weight_quantizer._num_bits = 8
                module.input_quantizer._amax = (module.input_quantizer._amax * 127) / 448.0
                module.weight_quantizer._amax = (module.weight_quantizer._amax * 127) / 448.0

def inspect_onnx_model(onnx_path):
    """Inspect ONNX model to verify output types"""
    try:
        import onnx
        import onnx_graphsurgeon as gs
    except ImportError:
        print("WARNING: onnx or onnx-graphsurgeon not installed. Skipping inspection.")
        return
    
    print(f"\nInspecting ONNX model: {onnx_path}")
    onnx_model = onnx.load(onnx_path)
    graph = gs.import_onnx(onnx_model)
    
    conv_count = 0
    fp32_output_count = 0
    fp16_output_count = 0
    
    for node in graph.nodes:
        if node.op == 'Conv':
            conv_count += 1
            for output in node.outputs:
                if output.dtype == onnx.TensorProto.FLOAT:
                    fp32_output_count += 1
                    print(f"  WARNING: Conv node '{node.name}' has FP32 output")
                elif output.dtype == onnx.TensorProto.FLOAT16:
                    fp16_output_count += 1
    
    print(f"\nConv layers: {conv_count}")
    print(f"  FP32 outputs: {fp32_output_count}")
    print(f"  FP16 outputs: {fp16_output_count}")
    
    if fp32_output_count > 0:
        print("\n❌ ISSUE: Some Conv layers have FP32 outputs (slow!)")
        print("   Solution: Use CORRECT_FP8_FP16_CFG or CORRECT_FP8_BF16_CFG")
    else:
        print("\n✅ SUCCESS: All Conv layers have FP16 outputs (fast!)")

# ============================================================================
# Main Demonstration
# ============================================================================

def main():
    print("=" * 80)
    print("FP8 ConvNet Quantization Fix - Issue #4461")
    print("=" * 80)
    
    # Check GPU compatibility
    if not check_gpu_compatibility():
        print("\nSkipping FP8 quantization (GPU not compatible)")
        return
    
    # Load model
    print("\nLoading ResNet18 model...")
    model = torchvision.models.resnet18(pretrained=True).cuda()
    model.eval()
    
    # Choose configuration
    print("\nChoose FP8 configuration:")
    print("1. CORRECT_FP8_FP16_CFG (Recommended)")
    print("2. CORRECT_FP8_BF16_CFG (Better numerical stability)")
    print("3. INCORRECT_FP8_CFG (Demonstrates the issue)")
    
    choice = input("Enter choice (1-3) [default: 1]: ").strip() or "1"
    
    if choice == "1":
        config = CORRECT_FP8_FP16_CFG
        output_name = "resnet18_fp8_fp16.onnx"
        print("\nUsing CORRECT_FP8_FP16_CFG")
    elif choice == "2":
        config = CORRECT_FP8_BF16_CFG
        output_name = "resnet18_fp8_bf16.onnx"
        print("\nUsing CORRECT_FP8_BF16_CFG")
    else:
        config = INCORRECT_FP8_CFG
        output_name = "resnet18_fp8_incorrect.onnx"
        print("\nUsing INCORRECT_FP8_CFG (will demonstrate the issue)")
    
    # Quantize model
    print("\nQuantizing model with FP8...")
    mtq.quantize(model, config, forward_loop=lambda: calibration_loop(model, num_steps=32))
    
    # Test inference
    print("\nTesting inference...")
    data = torch.randn(16, 3, 224, 224, device='cuda')
    with torch.no_grad():
        output = model(data)
    print(f"Output shape: {output.shape}")
    
    # Generate FP8 scales for ONNX export
    generate_fp8_scales(model)
    
    # Export to ONNX
    print(f"\nExporting to ONNX: {output_name}")
    torch.onnx.export(
        model,
        data,
        output_name,
        opset_version=17,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}}
    )
    print(f"ONNX model saved: {output_name}")
    
    # Inspect ONNX model
    inspect_onnx_model(output_name)
    
    print("\n" + "=" * 80)
    print("Summary:")
    print("=" * 80)
    print("The key fix is adding 'trt_high_precision_dtype' to the quantization config.")
    print("This ensures Conv+BN layers output FP16/BF16 instead of FP32.")
    print("\nBenefits:")
    print("  ✓ Faster inference (FP16/BF16 vs FP32)")
    print("  ✓ Better fusion opportunities (Conv+BN+ReLU)")
    print("  ✓ Performance comparable to or better than INT8")
    print("=" * 80)

if __name__ == "__main__":
    main()
