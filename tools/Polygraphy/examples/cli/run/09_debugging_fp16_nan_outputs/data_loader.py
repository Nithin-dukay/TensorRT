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
Example data loader script for Polygraphy.

This script provides custom input data for model inference.
It can be used with the --data-loader-script option in Polygraphy.

Usage:
    polygraphy run model.onnx --trt --fp16 \
        --data-loader-script data_loader.py \
        --validate
"""

import numpy as np


def load_data():
    """
    Generate input data for the model.
    
    This function should return a dictionary mapping input names to numpy arrays.
    
    Returns:
        dict: Dictionary of input_name -> numpy array
    """
    
    # Example 1: For the NaN-prone model (1x10 input)
    # Generate input data that will trigger FP16 issues when scaled
    input_data = {
        'input': np.random.randn(1, 10).astype(np.float32)
    }
    
    # Example 2: For image-based models (uncomment if needed)
    # input_data = {
    #     'input': np.random.randn(1, 3, 224, 224).astype(np.float32)
    # }
    
    # Example 3: Using specific values that are known to cause issues
    # input_data = {
    #     'input': np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]], dtype=np.float32)
    # }
    
    return input_data


# Alternative: Define as a generator for multiple iterations
def load_data_generator():
    """
    Generate multiple batches of input data.
    
    This is useful for testing with multiple different inputs.
    
    Yields:
        dict: Dictionary of input_name -> numpy array
    """
    for i in range(5):  # Generate 5 different inputs
        yield {
            'input': np.random.randn(1, 10).astype(np.float32)
        }


# Polygraphy will look for these specific names:
# - load_data: Function that returns a single input dictionary
# - load_data_generator: Generator that yields input dictionaries

if __name__ == '__main__':
    # Test the data loader
    print("Testing data loader...")
    
    data = load_data()
    print(f"\nGenerated data:")
    for name, array in data.items():
        print(f"  {name}: shape={array.shape}, dtype={array.dtype}")
        print(f"    min={array.min():.4f}, max={array.max():.4f}, mean={array.mean():.4f}")
    
    print("\nTesting generator...")
    for i, data in enumerate(load_data_generator()):
        print(f"\nBatch {i}:")
        for name, array in data.items():
            print(f"  {name}: shape={array.shape}, dtype={array.dtype}")
