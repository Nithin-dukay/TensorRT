#!/usr/bin/env python3
"""
Reproduction script for GitHub Issue #4647: ONNX and TensorRT output different

This script generates an ONNX model with scaled_dot_product_attention and validates
the outputs between ONNX Runtime and TensorRT.

Usage:
    python issue_4647_sdpa_reproduction.py --export  # Export ONNX model
    python issue_4647_sdpa_reproduction.py --validate  # Validate outputs
"""

import argparse
import json
import math
import os
import sys
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    print("Error: PyTorch is required. Install with: pip install torch")
    sys.exit(1)


class SDPAModel(torch.nn.Module):
    """
    Model implementing Scaled Dot Product Attention (SDPA) for visual transformers.
    
    This model demonstrates the issue where TensorRT and ONNX Runtime produce
    different outputs, particularly when layer fusion is applied.
    """
    
    def __init__(self, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        super(SDPAModel, self).__init__()
        self.dropout_p = dropout_p
        self.is_causal = is_causal
        self.scale = scale
        self.enable_gqa = enable_gqa
        self.proj = torch.nn.Linear(1152, 1152)

    def forward(self, query, key, value):
        """
        Forward pass implementing SDPA with projection.
        
        Args:
            query: Query tensor of shape (grid_t, batch_size, num_heads, grid_hw, head_dim)
            key: Key tensor of shape (grid_t, batch_size, num_heads, grid_hw, head_dim)
            value: Value tensor of shape (grid_t, batch_size, num_heads, grid_hw, head_dim)
            
        Returns:
            Projected attention output
        """
        grid_t, batch_size, _, grid_hw, _ = query.shape
        seq_len = grid_t * batch_size * grid_hw

        # Apply GQA if enabled (repeat key/value for grouped query attention)
        if self.enable_gqa:
            key = key.repeat_interleave(query.size(-3) // key.size(-3), -3)
            value = value.repeat_interleave(query.size(-3) // value.size(-3), -3)

        # Apply scaled dot product attention
        # NOTE: This is where the numerical difference occurs between ONNX and TensorRT
        attn_output = F.scaled_dot_product_attention(
            query, key, value, None,
            dropout_p=self.dropout_p,
            is_causal=self.is_causal,
            scale=self.scale,
            enable_gqa=False  # Already handled above
        )

        # Reshape and project
        attn_output = attn_output.transpose(2, 3).contiguous()
        attn_output = attn_output.reshape(seq_len, -1).contiguous()
        attn_output = self.proj(attn_output)
        
        return attn_output


def export_pt2onnx(output_path='sdpa_visual.onnx', opset_version=20):
    """
    Export PyTorch SDPA model to ONNX format.
    
    Args:
        output_path: Path to save the ONNX model
        opset_version: ONNX opset version (20 recommended for SDPA support)
    """
    print(f"Exporting SDPA model to ONNX (opset {opset_version})...")
    
    device = torch.device('cpu:0')

    # Create model
    sdpa_model = SDPAModel(dropout_p=0.0, is_causal=False, scale=1.0, enable_gqa=False)
    sdpa_model = sdpa_model.to(device)
    sdpa_model.eval()

    # Create random input tensors
    # Shape: (grid_t, batch_size, num_heads, grid_hw, head_dim)
    input_shape = (8, 1, 16, 124, 72)
    query = torch.rand(input_shape, dtype=torch.float32, device=device)
    key = torch.rand(input_shape, dtype=torch.float32, device=device)
    value = torch.rand(input_shape, dtype=torch.float32, device=device)

    # Run inference to verify model works
    with torch.no_grad():
        out = sdpa_model(query, key, value)

    print(f"Input shapes - Query: {query.shape}, Key: {key.shape}, Value: {value.shape}")
    print(f"Output shape: {out.shape}")

    # Export to ONNX
    torch.onnx.export(
        sdpa_model,
        (query, key, value),
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['query', 'key', 'value'],
        output_names=['output'],
        dynamic_axes={
            'query': {0: 'grid_t', 1: 'batch_size', 3: 'grid_hw'},
            'key': {0: 'grid_t', 1: 'batch_size', 3: 'grid_hw'},
            'value': {0: 'grid_t', 1: 'batch_size', 3: 'grid_hw'},
        },
        external_data=False,
    )
    
    print(f"✓ Model exported successfully to: {output_path}")
    
    # Save test inputs for validation
    test_data = {
        'query': query.numpy(),
        'key': key.numpy(),
        'value': value.numpy(),
        'expected_output': out.numpy()
    }
    test_data_path = output_path.replace('.onnx', '_test_data.npz')
    np.savez(test_data_path, **test_data)
    print(f"✓ Test data saved to: {test_data_path}")


def validate_onnx_model(model_path='sdpa_visual.onnx'):
    """
    Validate ONNX model using ONNX Runtime.
    
    Args:
        model_path: Path to the ONNX model
    """
    try:
        import onnxruntime as ort
    except ImportError:
        print("Error: ONNX Runtime is required. Install with: pip install onnxruntime")
        return False
    
    print(f"\nValidating ONNX model: {model_path}")
    
    # Load test data
    test_data_path = model_path.replace('.onnx', '_test_data.npz')
    if not os.path.exists(test_data_path):
        print(f"Error: Test data not found at {test_data_path}")
        print("Please run with --export first to generate test data")
        return False
    
    test_data = np.load(test_data_path)
    query = test_data['query']
    key = test_data['key']
    value = test_data['value']
    expected_output = test_data['expected_output']
    
    # Create ONNX Runtime session
    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    
    # Run inference
    outputs = session.run(
        None,
        {
            'query': query,
            'key': key,
            'value': value
        }
    )
    
    onnx_output = outputs[0]
    
    # Compare outputs
    abs_diff = np.abs(onnx_output - expected_output)
    rel_diff = abs_diff / (np.abs(expected_output) + 1e-8)
    
    print(f"\nONNX Runtime Validation Results:")
    print(f"  Output shape: {onnx_output.shape}")
    print(f"  Max absolute difference: {np.max(abs_diff):.6e}")
    print(f"  Mean absolute difference: {np.mean(abs_diff):.6e}")
    print(f"  Max relative difference: {np.max(rel_diff):.6e}")
    print(f"  Mean relative difference: {np.mean(rel_diff):.6e}")
    
    # Check if differences are within acceptable tolerance
    atol = 1e-5
    rtol = 1e-5
    if np.allclose(onnx_output, expected_output, atol=atol, rtol=rtol):
        print(f"✓ ONNX Runtime output matches PyTorch (atol={atol}, rtol={rtol})")
        return True
    else:
        print(f"✗ ONNX Runtime output differs from PyTorch")
        return False


def generate_polygraphy_commands(model_path='sdpa_visual.onnx'):
    """
    Generate polygraphy commands for testing TensorRT vs ONNX Runtime.
    
    Args:
        model_path: Path to the ONNX model
    """
    print("\n" + "="*80)
    print("POLYGRAPHY VALIDATION COMMANDS")
    print("="*80)
    
    # FP32 validation command
    fp32_cmd = f"""
# Test 1: FP32 Precision (Default)
polygraphy run {model_path} \\
  --model-type onnx \\
  --onnxrt \\
  --trt \\
  --validate \\
  --val-range [-100,100] \\
  --trt-min-shapes query:[1,1,16,4,72] key:[1,1,16,4,72] value:[1,1,16,4,72] \\
  --trt-opt-shapes query:[8,1,16,124,72] key:[8,1,16,124,72] value:[8,1,16,124,72] \\
  --trt-max-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \\
  --input-shapes query:[8,1,16,124,72] key:[8,1,16,124,72] value:[8,1,16,124,72] \\
  --save-engine ./sdpa_visual_fp32.engine \\
  --atol 1e-3 \\
  --rtol 1e-3 \\
  --verbose
"""
    
    # BF16 validation command
    bf16_cmd = f"""
# Test 2: BF16 Precision
polygraphy run {model_path} \\
  --model-type onnx \\
  --onnxrt \\
  --trt \\
  --validate \\
  --val-range [-100,100] \\
  --bf16 \\
  --trt-min-shapes query:[1,1,16,4,72] key:[1,1,16,4,72] value:[1,1,16,4,72] \\
  --trt-opt-shapes query:[8,1,16,124,72] key:[8,1,16,124,72] value:[8,1,16,124,72] \\
  --trt-max-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \\
  --input-shapes query:[8,1,16,124,72] key:[8,1,16,124,72] value:[8,1,16,124,72] \\
  --save-engine ./sdpa_visual_bf16.engine \\
  --atol 1e-2 \\
  --rtol 1e-2 \\
  --verbose
"""
    
    # Workaround with debug tensor
    workaround_cmd = f"""
# Test 3: Workaround - Mark intermediate tensor as debug output
# This prevents aggressive layer fusion that causes numerical issues
polygraphy run {model_path} \\
  --model-type onnx \\
  --onnxrt \\
  --trt \\
  --validate \\
  --val-range [-100,100] \\
  --bf16 \\
  --mark-debug /Reshape_6_output_0 \\
  --trt-min-shapes query:[1,1,16,4,72] key:[1,1,16,4,72] value:[1,1,16,4,72] \\
  --trt-opt-shapes query:[8,1,16,124,72] key:[8,1,16,124,72] value:[8,1,16,124,72] \\
  --trt-max-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \\
  --input-shapes query:[8,1,16,124,72] key:[8,1,16,124,72] value:[8,1,16,124,72] \\
  --save-engine ./sdpa_visual_bf16_debug.engine \\
  --atol 1e-2 \\
  --rtol 1e-2 \\
  --verbose
"""
    
    print(fp32_cmd)
    print(bf16_cmd)
    print(workaround_cmd)
    
    # Save commands to file
    commands_file = model_path.replace('.onnx', '_polygraphy_commands.sh')
    with open(commands_file, 'w') as f:
        f.write("#!/bin/bash\n")
        f.write("# Polygraphy validation commands for Issue #4647\n\n")
        f.write(fp32_cmd + "\n")
        f.write(bf16_cmd + "\n")
        f.write(workaround_cmd + "\n")
    
    os.chmod(commands_file, 0o755)
    print(f"\n✓ Commands saved to: {commands_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Reproduction script for GitHub Issue #4647: ONNX and TensorRT output different'
    )
    parser.add_argument('--export', action='store_true',
                        help='Export ONNX model')
    parser.add_argument('--validate', action='store_true',
                        help='Validate ONNX model with ONNX Runtime')
    parser.add_argument('--model-path', type=str, default='sdpa_visual.onnx',
                        help='Path to ONNX model (default: sdpa_visual.onnx)')
    parser.add_argument('--opset', type=int, default=20,
                        help='ONNX opset version (default: 20)')
    
    args = parser.parse_args()
    
    if not (args.export or args.validate):
        parser.print_help()
        print("\nPlease specify --export and/or --validate")
        return
    
    if args.export:
        export_pt2onnx(args.model_path, args.opset)
        generate_polygraphy_commands(args.model_path)
    
    if args.validate:
        validate_onnx_model(args.model_path)


if __name__ == '__main__':
    main()
