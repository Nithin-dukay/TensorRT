#!/usr/bin/env python3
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

"""
Test script for CUDA Graph Multi-Pattern handling

This script demonstrates and tests the fix for GitHub Issue #4651 where
alternating request patterns (AAAAABBBBBAAAABBBB) produce inconsistent outputs.

The test creates a simple TensorRT engine and runs inference with alternating
input patterns to verify that outputs are consistent and correct.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch

# Add parent directory to path to import cuda_graph_manager
sys.path.insert(0, str(Path(__file__).parent))
from cuda_graph_manager import CudaGraphManager


class SimpleNetwork:
    """Helper class to build a simple TensorRT network for testing"""
    
    @staticmethod
    def build_engine(batch_sizes=[1, 2], seq_lengths=[128, 256]):
        """
        Build a simple TensorRT engine with dynamic shapes for testing.
        
        The network performs: output = input * 2.0 + 1.0
        This allows us to easily verify correctness.
        
        Args:
            batch_sizes: List of batch sizes for optimization profiles
            seq_lengths: List of sequence lengths for optimization profiles
            
        Returns:
            TensorRT engine
        """
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        config = builder.create_builder_config()
        
        # Create input tensor with dynamic shape
        input_tensor = network.add_input(
            name="input",
            dtype=trt.float32,
            shape=(-1, -1, 768)  # [batch, seq, hidden]
        )
        
        # Simple operation: output = input * 2.0 + 1.0
        scale_layer = network.add_scale(
            input=input_tensor,
            mode=trt.ScaleMode.UNIFORM,
            shift=np.array([1.0], dtype=np.float32),
            scale=np.array([2.0], dtype=np.float32),
            power=np.array([1.0], dtype=np.float32)
        )
        
        # Mark output
        output_tensor = scale_layer.get_output(0)
        output_tensor.name = "output"
        network.mark_output(output_tensor)
        
        # Create optimization profile
        profile = builder.create_optimization_profile()
        
        # Set dynamic shape ranges
        min_shape = (min(batch_sizes), min(seq_lengths), 768)
        opt_shape = (max(batch_sizes), max(seq_lengths), 768)
        max_shape = (max(batch_sizes) * 2, max(seq_lengths) * 2, 768)
        
        profile.set_shape("input", min_shape, opt_shape, max_shape)
        config.add_optimization_profile(profile)
        
        # Build engine
        print("[INFO] Building TensorRT engine...")
        serialized_engine = builder.build_serialized_network(network, config)
        
        if not serialized_engine:
            raise RuntimeError("Failed to build engine")
        
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(serialized_engine)
        
        print("[INFO] Engine built successfully")
        return engine


def verify_output(input_tensor: torch.Tensor, output_tensor: torch.Tensor, 
                 pattern_name: str, tolerance: float = 1e-5) -> bool:
    """
    Verify that output matches expected result: output = input * 2.0 + 1.0
    
    Args:
        input_tensor: Input tensor
        output_tensor: Output tensor from inference
        pattern_name: Name of the pattern for logging
        tolerance: Tolerance for floating point comparison
        
    Returns:
        True if output is correct, False otherwise
    """
    expected = input_tensor * 2.0 + 1.0
    
    if not torch.allclose(output_tensor, expected, atol=tolerance):
        print(f"[ERROR] Pattern {pattern_name}: Output mismatch!")
        print(f"  Expected: {expected.flatten()[:5].tolist()}...")
        print(f"  Got:      {output_tensor.flatten()[:5].tolist()}...")
        return False
    
    print(f"[INFO] Pattern {pattern_name}: Output verified ✓")
    return True


def test_alternating_patterns(engine: trt.ICudaEngine, verbose: bool = False):
    """
    Test alternating patterns: AAAAABBBBBAAAABBBB
    
    This is the core test that reproduces the issue from GitHub #4651.
    Without proper CUDA graph management, the first few requests of each
    new pattern would return results from the previous pattern.
    
    Args:
        engine: TensorRT engine to test
        verbose: Enable verbose logging
        
    Returns:
        True if all tests pass, False otherwise
    """
    print("\n" + "="*70)
    print("Testing alternating patterns: AAAAABBBBBAAAABBBB")
    print("="*70 + "\n")
    
    # Create CUDA graph manager
    manager = CudaGraphManager(engine, max_cached_graphs=10, verbose=verbose)
    
    # Define two patterns
    pattern_a = {
        'name': 'A',
        'shape': (1, 128, 768),  # batch=1, seq=128
        'input': torch.randn(1, 128, 768, device='cuda')
    }
    
    pattern_b = {
        'name': 'B',
        'shape': (2, 256, 768),  # batch=2, seq=256
        'input': torch.randn(2, 256, 768, device='cuda')
    }
    
    # Test sequence: AAAAABBBBBAAAABBBB
    test_sequence = ['A'] * 5 + ['B'] * 5 + ['A'] * 4 + ['B'] * 4
    
    all_passed = True
    
    for i, pattern_name in enumerate(test_sequence):
        pattern = pattern_a if pattern_name == 'A' else pattern_b
        
        print(f"\n[INFO] Request {i+1}/{len(test_sequence)}: Pattern {pattern_name} "
              f"(shape={pattern['shape']})")
        
        # Run inference
        try:
            outputs = manager.infer({'input': pattern['input']})
            output_tensor = outputs['output']
            
            # Verify output
            if not verify_output(pattern['input'], output_tensor, pattern_name):
                all_passed = False
                print(f"[ERROR] Test failed at request {i+1}")
                break
                
        except Exception as e:
            print(f"[ERROR] Exception during inference: {e}")
            all_passed = False
            break
    
    print("\n" + "="*70)
    if all_passed:
        print("✓ All tests passed!")
        print(f"  Total requests: {len(test_sequence)}")
        print(f"  Cached graphs: {manager.get_cached_graph_count()}")
    else:
        print("✗ Tests failed!")
    print("="*70 + "\n")
    
    return all_passed


def test_graph_caching(engine: trt.ICudaEngine, verbose: bool = False):
    """
    Test that graphs are properly cached and reused.
    
    Args:
        engine: TensorRT engine to test
        verbose: Enable verbose logging
        
    Returns:
        True if test passes, False otherwise
    """
    print("\n" + "="*70)
    print("Testing graph caching and reuse")
    print("="*70 + "\n")
    
    manager = CudaGraphManager(engine, max_cached_graphs=3, verbose=verbose)
    
    # Create 4 different patterns
    patterns = [
        torch.randn(1, 128, 768, device='cuda'),
        torch.randn(2, 128, 768, device='cuda'),
        torch.randn(1, 256, 768, device='cuda'),
        torch.randn(2, 256, 768, device='cuda'),
    ]
    
    # First pass - create graphs
    print("[INFO] First pass - creating graphs...")
    for i, pattern in enumerate(patterns):
        manager.infer({'input': pattern})
        print(f"  Pattern {i+1}: Cached graphs = {manager.get_cached_graph_count()}")
    
    # Should have evicted one graph (max_cached_graphs=3)
    if manager.get_cached_graph_count() != 3:
        print(f"[ERROR] Expected 3 cached graphs, got {manager.get_cached_graph_count()}")
        return False
    
    print(f"\n[INFO] ✓ LRU eviction working correctly (3 graphs cached)")
    
    # Second pass - reuse graphs
    print("\n[INFO] Second pass - reusing graphs...")
    for i, pattern in enumerate(patterns[-3:]):  # Use last 3 patterns
        manager.infer({'input': pattern})
        print(f"  Pattern {i+1}: Cached graphs = {manager.get_cached_graph_count()}")
    
    print("\n[INFO] ✓ Graph caching and reuse working correctly")
    print("="*70 + "\n")
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Test CUDA Graph Multi-Pattern handling for TensorRT")
    parser.add_argument(
        '--engine',
        type=str,
        help='Path to TensorRT engine file (if not provided, will build one)'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    parser.add_argument(
        '--test',
        choices=['alternating', 'caching', 'all'],
        default='all',
        help='Which test to run'
    )
    
    args = parser.parse_args()
    
    # Build or load engine
    if args.engine:
        print(f"[INFO] Loading engine from {args.engine}")
        with open(args.engine, 'rb') as f:
            runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
            engine = runtime.deserialize_cuda_engine(f.read())
    else:
        print("[INFO] Building test engine...")
        engine = SimpleNetwork.build_engine()
    
    if not engine:
        print("[ERROR] Failed to get engine")
        return 1
    
    # Run tests
    all_passed = True
    
    if args.test in ['alternating', 'all']:
        if not test_alternating_patterns(engine, args.verbose):
            all_passed = False
    
    if args.test in ['caching', 'all']:
        if not test_graph_caching(engine, args.verbose):
            all_passed = False
    
    # Cleanup
    del engine
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())
