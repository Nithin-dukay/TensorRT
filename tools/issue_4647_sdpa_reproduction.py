#!/usr/bin/env python3
"""
Reproduction script for GitHub Issue #4647: ONNX and TensorRT output different

This script generates an ONNX model with Scaled Dot Product Attention (SDPA)
and validates the outputs between ONNX Runtime and TensorRT.

Issue: https://github.com/NVIDIA/TensorRT/issues/4647
"""

import json
import math
import onnx
import time
import torch
import numpy as np
import torch.nn as nn
import onnxruntime as ort
import torch.nn.functional as F


def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0,
        is_causal=False, scale=None, enable_gqa=False) -> torch.Tensor:
    """
    Efficient implementation of scaled dot product attention.
    This is a reference implementation for debugging purposes.
    """
    L, S = query.size(-2), key.size(-2)
    scale_factor = 1 / math.sqrt(query.size(-1)) if scale is None else scale
    attn_bias = torch.zeros(L, S, dtype=query.dtype, device=query.device)
    
    if is_causal:
        assert attn_mask is None
        temp_mask = torch.ones(L, S, dtype=torch.bool).tril(diagonal=0)
        attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))

    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            attn_bias.masked_fill_(attn_mask.logical_not(), float("-inf"))
        else:
            attn_bias = attn_mask + attn_bias

    if enable_gqa:
        key = key.repeat_interleave(query.size(-3)//key.size(-3), -3)
        value = value.repeat_interleave(query.size(-3)//value.size(-3), -3)

    attn_weight = query @ key.transpose(-2, -1) * scale_factor
    attn_weight += attn_bias
    attn_weight = torch.softmax(attn_weight, dim=-1)
    attn_weight = torch.dropout(attn_weight, dropout_p, train=False)
    return attn_weight @ value


class SDPAModel(torch.nn.Module):
    """
    Model implementing Scaled Dot Product Attention with a projection layer.
    This model reproduces the issue where TensorRT and ONNX outputs differ.
    """
    def __init__(self, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        super(SDPAModel, self).__init__()
        self.dropout_p = dropout_p
        self.is_causal = is_causal
        self.scale = scale
        self.enable_gqa = enable_gqa
        self.proj = torch.nn.Linear(1152, 1152)

    def forward(self, query, key, value):
        grid_t, batch_size, _, grid_hw, _ = query.shape
        seq_len = grid_t * batch_size * grid_hw

        # enable_gqa=True case: repeat key and value
        key = key.repeat_interleave(query.size(-3)//key.size(-3), -3)
        value = value.repeat_interleave(query.size(-3)//value.size(-3), -3)

        # Use PyTorch's native scaled_dot_product_attention
        attn_output = F.scaled_dot_product_attention(
            query, key, value, None,
            dropout_p=self.dropout_p, 
            is_causal=self.is_causal, 
            scale=self.scale, 
            enable_gqa=self.enable_gqa
        )

        # Alternative reference implementation (commented out)
        # attn_output = scaled_dot_product_attention(
        #     query, key, value, None,
        #     self.dropout_p, self.is_causal, self.scale, self.enable_gqa
        # )

        attn_output = attn_output.transpose(2, 3).contiguous()
        attn_output = attn_output.reshape(seq_len, -1).contiguous()
        attn_output = self.proj(attn_output)
        return attn_output


def export_pt2onnx(output_path='sdpa_visal.onnx'):
    """
    Export the SDPA model to ONNX format.
    
    Args:
        output_path: Path to save the ONNX model
    """
    device = torch.device('cpu:0')

    # Create model
    sdpa_model = SDPAModel(0.0, False, 1.0, False)
    sdpa_model = sdpa_model.to(device)
    sdpa_model.eval()

    # Random input with shape (grid_t, batch_size, num_heads, grid_hw, head_dim)
    input_shape = (8, 1, 16, 124, 72)  # (grid_t, 1, 16, grid_hw, 72) for visual model
    query = torch.rand(input_shape, dtype=torch.float32, device=device)
    key = torch.rand(input_shape, dtype=torch.float32, device=device)
    value = torch.rand(input_shape, dtype=torch.float32, device=device)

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
        opset_version=20,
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
    
    print(f"ONNX model exported to: {output_path}")
    return output_path


def validate_onnx_model(onnx_path):
    """
    Validate the exported ONNX model.
    
    Args:
        onnx_path: Path to the ONNX model
    """
    try:
        model = onnx.load(onnx_path)
        onnx.checker.check_model(model)
        print(f"ONNX model validation: PASSED")
        return True
    except Exception as e:
        print(f"ONNX model validation: FAILED - {e}")
        return False


def run_onnx_inference(onnx_path, input_shape=(8, 1, 16, 1008, 72)):
    """
    Run inference using ONNX Runtime.
    
    Args:
        onnx_path: Path to the ONNX model
        input_shape: Shape of input tensors
        
    Returns:
        Dictionary with outputs
    """
    # Create ONNX Runtime session
    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    
    # Generate random inputs
    np.random.seed(1)
    query = np.random.uniform(-100, 100, input_shape).astype(np.float32)
    key = np.random.uniform(-100, 100, input_shape).astype(np.float32)
    value = np.random.uniform(-100, 100, input_shape).astype(np.float32)
    
    # Run inference
    outputs = session.run(None, {
        'query': query,
        'key': key,
        'value': value
    })
    
    print(f"ONNX Runtime inference completed")
    print(f"Output shape: {outputs[0].shape}")
    print(f"Output stats - mean: {outputs[0].mean():.6f}, std: {outputs[0].std():.6f}, "
          f"min: {outputs[0].min():.6f}, max: {outputs[0].max():.6f}")
    
    return {
        'output': outputs[0],
        'inputs': {'query': query, 'key': key, 'value': value}
    }


def generate_polygraphy_commands(onnx_path):
    """
    Generate polygraphy commands for testing with different configurations.
    
    Args:
        onnx_path: Path to the ONNX model
    """
    commands = []
    
    # FP32 command
    fp32_cmd = f"""polygraphy run \\
  ./{onnx_path} \\
  --model-type onnx \\
  --onnxrt \\
  --trt \\
  --validate \\
  --val-range [-100,100] \\
  --trt-min-shapes query:[1,1,16,4,72] key:[1,1,16,4,72] value:[1,1,16,4,72] \\
  --trt-opt-shapes query:[1,1,16,4,72] key:[1,1,16,4,72] value:[1,1,16,4,72] \\
  --trt-max-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \\
  --input-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \\
  --log-file pg_fp32.log \\
  --save-engine ./sdpa_visal_fp32.engine \\
  --infinities-compare-equal \\
  --verbose"""
    
    # BF16 command
    bf16_cmd = f"""polygraphy run \\
  ./{onnx_path} \\
  --model-type onnx \\
  --onnxrt \\
  --trt \\
  --validate \\
  --val-range [-100,100] \\
  --trt-min-shapes query:[1,1,16,4,72] key:[1,1,16,4,72] value:[1,1,16,4,72] \\
  --trt-opt-shapes query:[1,1,16,4,72] key:[1,1,16,4,72] value:[1,1,16,4,72] \\
  --trt-max-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \\
  --input-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \\
  --bf16 \\
  --log-file pg_bf16.log \\
  --save-engine ./sdpa_visal_bf16.engine \\
  --infinities-compare-equal \\
  --verbose"""
    
    # BF16 with debug marker (workaround)
    bf16_debug_cmd = f"""polygraphy run \\
  ./{onnx_path} \\
  --model-type onnx \\
  --onnxrt \\
  --trt \\
  --validate \\
  --val-range [-100,100] \\
  --trt-min-shapes query:[1,1,16,4,72] key:[1,1,16,4,72] value:[1,1,16,4,72] \\
  --trt-opt-shapes query:[1,1,16,4,72] key:[1,1,16,4,72] value:[1,1,16,4,72] \\
  --trt-max-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \\
  --input-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \\
  --bf16 \\
  --mark-debug /Reshape_6_output_0 \\
  --log-file pg_bf16_debug.log \\
  --save-engine ./sdpa_visal_bf16_debug.engine \\
  --infinities-compare-equal \\
  --verbose"""
    
    commands = [
        ("FP32 Precision", fp32_cmd),
        ("BF16 Precision", bf16_cmd),
        ("BF16 with Debug Marker (Workaround)", bf16_debug_cmd)
    ]
    
    print("\n" + "="*80)
    print("POLYGRAPHY TEST COMMANDS")
    print("="*80)
    
    for name, cmd in commands:
        print(f"\n### {name} ###")
        print(cmd)
        print()
    
    return commands


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Reproduce Issue #4647: ONNX and TensorRT output different')
    parser.add_argument('--output', type=str, default='sdpa_visal.onnx',
                        help='Output path for ONNX model')
    parser.add_argument('--validate', action='store_true',
                        help='Validate the exported ONNX model')
    parser.add_argument('--run-onnx', action='store_true',
                        help='Run ONNX Runtime inference')
    parser.add_argument('--generate-commands', action='store_true',
                        help='Generate polygraphy test commands')
    
    args = parser.parse_args()
    
    print("="*80)
    print("GitHub Issue #4647: ONNX and TensorRT Output Difference")
    print("Scaled Dot Product Attention (SDPA) Model")
    print("="*80)
    print()
    
    # Export model
    onnx_path = export_pt2onnx(args.output)
    print()
    
    # Validate if requested
    if args.validate:
        validate_onnx_model(onnx_path)
        print()
    
    # Run ONNX inference if requested
    if args.run_onnx:
        run_onnx_inference(onnx_path)
        print()
    
    # Generate polygraphy commands
    if args.generate_commands or not (args.validate or args.run_onnx):
        generate_polygraphy_commands(onnx_path)
    
    print("\n" + "="*80)
    print("Next Steps:")
    print("="*80)
    print("1. Run the polygraphy commands above to reproduce the issue")
    print("2. Compare outputs between ONNX Runtime and TensorRT")
    print("3. Try the workaround with --mark-debug flag")
    print("4. See issue_4647_workarounds.md for detailed analysis and solutions")
    print("="*80)
