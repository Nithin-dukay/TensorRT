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
Sample data loader script for the FP16 NaN debugging example.

This script provides input data that will trigger NaN in FP16.
Polygraphy will call the `load_data` function to get input data.
"""

import numpy as np


def load_data():
    """
    Generates input data for the model.
    
    Returns:
        dict: A dictionary mapping input names to numpy arrays.
    """
    # Generate input data with positive values
    # These will cause overflow when scaled and exponentiated in FP16
    input_data = np.random.uniform(0.5, 1.5, size=(1, 3, 4, 4)).astype(np.float32)
    
    return {
        'input': input_data
    }


# Alternative: Load data from a file
def load_data_from_file(file_path='input_data.npy'):
    """
    Loads input data from a numpy file.
    
    Args:
        file_path: Path to the .npy file containing input data
        
    Returns:
        dict: A dictionary mapping input names to numpy arrays.
    """
    try:
        input_data = np.load(file_path)
        return {'input': input_data}
    except FileNotFoundError:
        print(f"Warning: {file_path} not found, using random data instead")
        return load_data()


# Alternative: Generate data with specific characteristics
def load_data_with_range(min_val=0.0, max_val=2.0):
    """
    Generates input data within a specific range.
    
    This is useful for testing how different input ranges affect FP16 behavior.
    
    Args:
        min_val: Minimum value for input data
        max_val: Maximum value for input data
        
    Returns:
        dict: A dictionary mapping input names to numpy arrays.
    """
    input_data = np.random.uniform(min_val, max_val, size=(1, 3, 4, 4)).astype(np.float32)
    
    return {
        'input': input_data
    }


# Alternative: Generate edge case data
def load_edge_case_data():
    """
    Generates input data with edge cases that are likely to cause issues in FP16.
    
    Returns:
        dict: A dictionary mapping input names to numpy arrays.
    """
    # Create data with some large values that will definitely overflow in FP16
    input_data = np.ones((1, 3, 4, 4), dtype=np.float32)
    
    # Add some variation
    input_data[0, 0, :, :] = 1.0  # Will cause overflow
    input_data[0, 1, :, :] = 0.5  # Moderate values
    input_data[0, 2, :, :] = 0.1  # Small values
    
    return {
        'input': input_data
    }


if __name__ == '__main__':
    # Test the data loader
    data = load_data()
    print("Generated input data:")
    print(f"  Shape: {data['input'].shape}")
    print(f"  Dtype: {data['input'].dtype}")
    print(f"  Range: [{data['input'].min():.4f}, {data['input'].max():.4f}]")
    print(f"  Mean: {data['input'].mean():.4f}")
    
    # Save sample data for testing
    np.save('input_data.npy', data['input'])
    print("\nSaved sample data to input_data.npy")
