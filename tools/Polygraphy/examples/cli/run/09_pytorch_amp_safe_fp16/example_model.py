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
Example PyTorch model that demonstrates the need for careful FP16 conversion.

This model includes operations that are sensitive to reduced precision and
would typically be trained with PyTorch AMP.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ExampleModel(nn.Module):
    """
    A simple model that includes operations sensitive to FP16 precision.
    
    This model demonstrates:
    - LayerNorm (sensitive to precision)
    - Softmax (can overflow in FP16)
    - Large value computations (can exceed FP16 range)
    """
    
    def __init__(self, input_dim=128, hidden_dim=256, num_classes=10):
        super(ExampleModel, self).__init__()
        
        # Linear layers
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, num_classes)
        
        # Normalization layers (sensitive to precision)
        self.layer_norm1 = nn.LayerNorm(hidden_dim)
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        
        # Dropout
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        # First block
        x = self.fc1(x)
        x = self.layer_norm1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # Second block with residual connection
        residual = x
        x = self.fc2(x)
        x = self.layer_norm2(x)
        x = F.relu(x)
        x = x + residual  # Residual connection
        x = self.dropout(x)
        
        # Output with softmax
        x = self.fc3(x)
        # Note: Softmax is sensitive to precision
        x = F.softmax(x, dim=-1)
        
        return x


class TransformerLikeModel(nn.Module):
    """
    A transformer-like model that is particularly sensitive to FP16 precision.
    
    This model includes:
    - Multi-head attention patterns
    - LayerNorm
    - Softmax in attention
    - Large intermediate values
    """
    
    def __init__(self, d_model=512, nhead=8, dim_feedforward=2048):
        super(TransformerLikeModel, self).__init__()
        
        self.d_model = d_model
        self.nhead = nhead
        
        # Attention components
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_linear = nn.Linear(d_model, d_model)
        
        # Feed-forward network
        self.ff_linear1 = nn.Linear(d_model, dim_feedforward)
        self.ff_linear2 = nn.Linear(dim_feedforward, d_model)
        
        # Normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.dropout = nn.Dropout(0.1)
        
    def attention(self, q, k, v):
        """
        Scaled dot-product attention.
        This is particularly sensitive to FP16 due to:
        - Large values from matmul
        - Softmax over potentially large values
        - Division by sqrt(d_k)
        """
        d_k = q.size(-1)
        
        # Compute attention scores
        # This can produce large values that overflow in FP16
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=q.dtype))
        
        # Softmax is sensitive to large input values
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        output = torch.matmul(attn_weights, v)
        
        return output
    
    def forward(self, x):
        # x shape: (batch, seq_len, d_model)
        
        # Multi-head attention block
        residual = x
        
        # Compute Q, K, V
        q = self.q_linear(x)
        k = self.k_linear(x)
        v = self.v_linear(x)
        
        # Apply attention
        attn_output = self.attention(q, k, v)
        attn_output = self.out_linear(attn_output)
        attn_output = self.dropout(attn_output)
        
        # Add & Norm
        x = self.norm1(residual + attn_output)
        
        # Feed-forward block
        residual = x
        x = self.ff_linear1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.ff_linear2(x)
        x = self.dropout(x)
        
        # Add & Norm
        x = self.norm2(residual + x)
        
        return x


def create_model(model_type="simple"):
    """
    Factory function to create a model.
    
    Args:
        model_type: Type of model to create ("simple" or "transformer")
        
    Returns:
        PyTorch model
    """
    if model_type == "simple":
        return ExampleModel()
    elif model_type == "transformer":
        return TransformerLikeModel()
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def export_to_onnx(model, output_path, input_shape=(1, 128), opset_version=13):
    """
    Export PyTorch model to ONNX format.
    
    Args:
        model: PyTorch model
        output_path: Path to save ONNX model
        input_shape: Shape of input tensor
        opset_version: ONNX opset version
    """
    model.eval()
    dummy_input = torch.randn(*input_shape)
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"Model exported to: {output_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Create and export example model")
    parser.add_argument(
        "--model-type",
        choices=["simple", "transformer"],
        default="simple",
        help="Type of model to create"
    )
    parser.add_argument(
        "--output",
        default="example_model.onnx",
        help="Output path for ONNX model"
    )
    
    args = parser.parse_args()
    
    # Create model
    model = create_model(args.model_type)
    print(f"Created {args.model_type} model")
    print(f"Model architecture:\n{model}")
    
    # Export to ONNX
    if args.model_type == "simple":
        input_shape = (1, 128)
    else:  # transformer
        input_shape = (1, 32, 512)  # (batch, seq_len, d_model)
    
    export_to_onnx(model, args.output, input_shape)
