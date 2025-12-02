#!/usr/bin/env python3
"""
Export SDPA model to ONNX with improved numerical stability.

This script demonstrates how to export a PyTorch model with Scaled Dot Product
Attention (SDPA) to ONNX format with better TensorRT compatibility.

Usage:
    python export_sdpa_model.py --output sdpa_model.onnx --explicit-ops
"""

import argparse
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SDPAModelExplicit(nn.Module):
    """SDPA model with explicit operations for better TensorRT compatibility."""
    
    def __init__(self, hidden_dim=1152, dropout_p=0.0, scale=None):
        super(SDPAModelExplicit, self).__init__()
        self.dropout_p = dropout_p
        self.scale = scale
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        
    def forward(self, query, key, value):
        """
        Explicit SDPA implementation that avoids TensorRT fusion issues.
        
        Args:
            query: [grid_t, batch_size, num_heads, grid_hw, head_dim]
            key: [grid_t, batch_size, num_heads, grid_hw, head_dim]
            value: [grid_t, batch_size, num_heads, grid_hw, head_dim]
        """
        grid_t, batch_size, num_heads, grid_hw, head_dim = query.shape
        seq_len = grid_t * batch_size * grid_hw
        
        # Compute attention scores
        # [grid_t, batch_size, num_heads, grid_hw, head_dim] @ 
        # [grid_t, batch_size, num_heads, head_dim, grid_hw]
        # -> [grid_t, batch_size, num_heads, grid_hw, grid_hw]
        scale_factor = self.scale if self.scale is not None else (1.0 / math.sqrt(head_dim))
        
        attn_scores = torch.matmul(query, key.transpose(-2, -1))
        attn_scores = attn_scores * scale_factor
        
        # Apply softmax
        attn_probs = F.softmax(attn_scores, dim=-1)
        
        # Apply dropout (only during training)
        if self.dropout_p > 0.0 and self.training:
            attn_probs = F.dropout(attn_probs, p=self.dropout_p)
        
        # Compute attention output
        # [grid_t, batch_size, num_heads, grid_hw, grid_hw] @ 
        # [grid_t, batch_size, num_heads, grid_hw, head_dim]
        # -> [grid_t, batch_size, num_heads, grid_hw, head_dim]
        attn_output = torch.matmul(attn_probs, value)
        
        # Reshape and project
        # [grid_t, batch_size, num_heads, grid_hw, head_dim] 
        # -> [grid_t, batch_size, grid_hw, num_heads, head_dim]
        attn_output = attn_output.transpose(2, 3).contiguous()
        
        # [grid_t, batch_size, grid_hw, num_heads, head_dim] -> [seq_len, hidden_dim]
        attn_output = attn_output.reshape(seq_len, -1).contiguous()
        
        # Final projection
        attn_output = self.proj(attn_output)
        
        return attn_output


class SDPAModelFused(nn.Module):
    """SDPA model using PyTorch's fused implementation."""
    
    def __init__(self, hidden_dim=1152, dropout_p=0.0, scale=None):
        super(SDPAModelFused, self).__init__()
        self.dropout_p = dropout_p
        self.scale = scale
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        
    def forward(self, query, key, value):
        """
        Fused SDPA implementation using F.scaled_dot_product_attention.
        
        Args:
            query: [grid_t, batch_size, num_heads, grid_hw, head_dim]
            key: [grid_t, batch_size, num_heads, grid_hw, head_dim]
            value: [grid_t, batch_size, num_heads, grid_hw, head_dim]
        """
        grid_t, batch_size, num_heads, grid_hw, head_dim = query.shape
        seq_len = grid_t * batch_size * grid_hw
        
        # Use PyTorch's fused SDPA
        attn_output = F.scaled_dot_product_attention(
            query, key, value, 
            attn_mask=None,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,
            scale=self.scale
        )
        
        # Reshape and project
        attn_output = attn_output.transpose(2, 3).contiguous()
        attn_output = attn_output.reshape(seq_len, -1).contiguous()
        attn_output = self.proj(attn_output)
        
        return attn_output


def export_model(output_path, use_explicit_ops=True, opset_version=20):
    """
    Export SDPA model to ONNX format.
    
    Args:
        output_path: Path to save the ONNX model
        use_explicit_ops: If True, use explicit operations instead of fused SDPA
        opset_version: ONNX opset version
    """
    device = torch.device('cpu')
    
    # Create model
    if use_explicit_ops:
        print("Using explicit SDPA implementation for better TensorRT compatibility")
        model = SDPAModelExplicit(hidden_dim=1152, dropout_p=0.0, scale=1.0)
    else:
        print("Using fused SDPA implementation (may have TensorRT accuracy issues)")
        model = SDPAModelFused(hidden_dim=1152, dropout_p=0.0, scale=1.0)
    
    model = model.to(device)
    model.eval()
    
    # Create dummy inputs
    # Shape: (grid_t, batch_size, num_heads, grid_hw, head_dim)
    input_shape = (8, 1, 16, 124, 72)
    query = torch.rand(input_shape, dtype=torch.float32, device=device)
    key = torch.rand(input_shape, dtype=torch.float32, device=device)
    value = torch.rand(input_shape, dtype=torch.float32, device=device)
    
    # Test forward pass
    with torch.no_grad():
        output = model(query, key, value)
    
    print(f"Input shapes: query={query.shape}, key={key.shape}, value={value.shape}")
    print(f"Output shape: {output.shape}")
    
    # Export to ONNX
    print(f"Exporting to {output_path}...")
    torch.onnx.export(
        model,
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
            'output': {0: 'seq_len'},
        },
        verbose=False,
    )
    
    print(f"Successfully exported model to {output_path}")
    print(f"Opset version: {opset_version}")
    print(f"Implementation: {'Explicit' if use_explicit_ops else 'Fused'}")


def main():
    parser = argparse.ArgumentParser(
        description='Export SDPA model to ONNX with improved TensorRT compatibility'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='sdpa_model.onnx',
        help='Output ONNX model path'
    )
    parser.add_argument(
        '--explicit-ops',
        action='store_true',
        default=True,
        help='Use explicit operations instead of fused SDPA (recommended for TensorRT)'
    )
    parser.add_argument(
        '--fused',
        action='store_true',
        help='Use fused SDPA implementation (may have accuracy issues with TensorRT)'
    )
    parser.add_argument(
        '--opset-version',
        type=int,
        default=20,
        help='ONNX opset version'
    )
    
    args = parser.parse_args()
    
    # If --fused is specified, override --explicit-ops
    use_explicit = not args.fused
    
    export_model(
        output_path=args.output,
        use_explicit_ops=use_explicit,
        opset_version=args.opset_version
    )


if __name__ == '__main__':
    main()
