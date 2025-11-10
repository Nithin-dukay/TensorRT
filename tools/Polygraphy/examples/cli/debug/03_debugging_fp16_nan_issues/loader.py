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
Example data loader script for debugging FP16 NaN issues.

This script demonstrates how to create a custom data loader that provides
consistent input data for reproducible debugging.

Usage:
    polygraphy run model.onnx --trt --fp16 --data-loader-script loader.py
"""

import numpy as np


def load_data():
    """
    Load input data for the model.
    
    This function should return a dictionary mapping input tensor names to numpy arrays.
    
    For debugging NaN issues, it's important to use:
    1. Real data from your application (preferred)
    2. Representative synthetic data
    3. Data that consistently triggers the NaN issue
    
    Returns:
        dict: Dictionary mapping input names to numpy arrays
    """
    
    # Example 1: Load from file (recommended for reproducibility)
    # Uncomment and modify for your use case:
    # data = np.load("input_data.npy")
    # return {"input": data}
    
    # Example 2: Generate synthetic data with specific characteristics
    # This example creates data with a range that might trigger FP16 issues
    batch_size = 1
    channels = 3
    height = 224
    width = 224
    
    # Create data with values that might cause FP16 overflow/underflow
    # FP16 range is approximately [-65504, 65504] with limited precision
    input_data = np.random.randn(batch_size, channels, height, width).astype(np.float32)
    
    # Normalize to a reasonable range (e.g., [0, 1] or [-1, 1])
    # Uncomment one of these normalization strategies:
    
    # Strategy 1: Normalize to [0, 1]
    # input_data = (input_data - input_data.min()) / (input_data.max() - input_data.min())
    
    # Strategy 2: Normalize to [-1, 1]
    # input_data = 2 * (input_data - input_data.min()) / (input_data.max() - input_data.min()) - 1
    
    # Strategy 3: Standardize (mean=0, std=1)
    input_data = (input_data - input_data.mean()) / input_data.std()
    
    return {"input": input_data}


def load_data_with_seed():
    """
    Alternative: Load data with a fixed random seed for reproducibility.
    
    This ensures that the same data is generated every time, which is
    crucial for debugging intermittent NaN issues.
    """
    np.random.seed(42)  # Fixed seed for reproducibility
    
    # Generate your data here
    input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
    
    return {"input": input_data}


def load_data_from_file(file_path):
    """
    Load data from a specific file.
    
    Args:
        file_path: Path to the input data file
        
    Returns:
        dict: Dictionary mapping input names to numpy arrays
    """
    # Support different file formats
    if file_path.endswith('.npy'):
        data = np.load(file_path)
    elif file_path.endswith('.npz'):
        data_dict = np.load(file_path)
        # Assuming the npz file has the correct tensor names as keys
        return dict(data_dict)
    else:
        raise ValueError(f"Unsupported file format: {file_path}")
    
    return {"input": data}


# The default function that Polygraphy will call
# Modify this to use your preferred loading strategy
def load_data_default():
    """
    Default data loading function.
    
    Modify this function to match your model's input requirements.
    """
    # For debugging, use a fixed seed to ensure reproducibility
    return load_data_with_seed()


# Polygraphy will call this function by default
# You can rename it or create multiple versions for different test cases
if __name__ == "__main__":
    # Test the data loader
    data = load_data()
    print("Loaded data:")
    for name, array in data.items():
        print(f"  {name}: shape={array.shape}, dtype={array.dtype}, "
              f"min={array.min():.4f}, max={array.max():.4f}, "
              f"mean={array.mean():.4f}, std={array.std():.4f}")
