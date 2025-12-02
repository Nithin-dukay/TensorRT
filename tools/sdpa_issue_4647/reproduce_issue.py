#!/usr/bin/env python3
"""
Reproduce GitHub Issue #4647: ONNX and TensorRT output differences.

This script reproduces the exact issue reported in GitHub issue #4647
with the SDPA model.

Usage:
    python reproduce_issue.py
"""

import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SDPAModel(torch.nn.Module):
    """
    SDPA model that reproduces the issue from GitHub #4647.
    
    This is the exact model from the issue report.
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

        # enable_gqa=True
        key = key.repeat_interleave(query.size(-3)//key.size(-3), -3)
        value = value.repeat_interleave(query.size(-3)//value.size(-3), -3)

        attn_output = F.scaled_dot_product_attention(
            query, key, value, None,
            dropout_p=self.dropout_p, 
            is_causal=self.is_causal, 
            scale=self.scale, 
            enable_gqa=self.enable_gqa
        )

        attn_output = attn_output.transpose(2, 3).contiguous()
        attn_output = attn_output.reshape(seq_len, -1).contiguous()
        attn_output = self.proj(attn_output)
        return attn_output


def export_pt2onnx(output_path='sdpa_visal.onnx'):
    """
    Export PyTorch model to ONNX.
    
    This is the exact export code from the issue report.
    """
    device = torch.device('cpu:0')

    # Create model
    sdpa_model = SDPAModel(0.0, False, 1.0, False)
    sdpa_model = sdpa_model.to(device)
    sdpa_model.eval()

    # Random input
    input_shape = (8, 1, 16, 124, 72)  # (grid_t, 1, 16, grid_hw, 72) for visual model
    query = torch.rand(input_shape, dtype=torch.float32, device=device)
    key = torch.rand(input_shape, dtype=torch.float32, device=device)
    value = torch.rand(input_shape, dtype=torch.float32, device=device)

    with torch.no_grad():
        out = sdpa_model(query, key, value)

    print(f"Input shapes: query={query.shape}, key={key.shape}, value={value.shape}")
    print(f"Output shape: {out.shape}")

    # Export
    print(f"\nExporting to {output_path}...")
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
    
    print(f"Successfully exported to {output_path}")
    print("\nTo reproduce the issue, run:")
    print(f"  polygraphy run {output_path} \\")
    print(f"    --model-type onnx \\")
    print(f"    --onnxrt \\")
    print(f"    --trt \\")
    print(f"    --validate \\")
    print(f"    --val-range [-100,100] \\")
    print(f"    --trt-min-shapes query:[1,1,16,4,72] key:[1,1,16,4,72] value:[1,1,16,4,72] \\")
    print(f"    --trt-opt-shapes query:[1,1,16,4,72] key:[1,1,16,4,72] value:[1,1,16,4,72] \\")
    print(f"    --trt-max-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \\")
    print(f"    --input-shapes query:[8,1,16,1008,72] key:[8,1,16,1008,72] value:[8,1,16,1008,72] \\")
    print(f"    --verbose")
    print("\nTo apply the workaround, add:")
    print(f"    --mark-debug /Reshape_6_output_0")


def main():
    print("="*80)
    print("Reproducing GitHub Issue #4647")
    print("ONNX and TensorRT Output Differences for SDPA")
    print("="*80)
    print()
    
    export_pt2onnx()
    
    print("\n" + "="*80)
    print("Issue Details:")
    print("="*80)
    print("Problem: ONNX and TensorRT model outputs differ significantly")
    print("  - FP32 mode: abs=257.55, rel=1.7841e+07")
    print("  - BF16 mode: abs=73.42, rel=1.8111e+05 (variable)")
    print()
    print("Root Cause: Aggressive layer fusion in TensorRT attention path")
    print()
    print("Workaround: Use --mark-debug flag to prevent fusion")
    print("  Example: --mark-debug /Reshape_6_output_0")
    print()
    print("Better Solution: Export with explicit operations")
    print("  Use: python export_sdpa_model.py --explicit-ops")
    print("="*80)


if __name__ == '__main__':
    main()
