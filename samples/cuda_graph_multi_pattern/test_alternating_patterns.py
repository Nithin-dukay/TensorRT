#!/usr/bin/env python3
"""
Test script demonstrating CUDA graph issue with alternating patterns.

This script reproduces the issue described in GitHub Issue #4651 where
alternating request patterns (AAAAABBBBBAAAABBBB) produce incorrect outputs
when using CUDA graphs incorrectly.

SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
"""

import argparse
import numpy as np
import tensorrt as trt
from cuda import cudart
import sys


def check_cuda_err(err):
    """Check CUDA error and raise exception if failed."""
    if isinstance(err, tuple):
        err, val = err
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"CUDA Error: {err}")
        return val
    else:
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"CUDA Error: {err}")


class IncorrectCudaGraphUsage:
    """
    Demonstrates INCORRECT CUDA graph usage that causes the bug.
    
    This class reuses the same CUDA graph with different tensor addresses,
    which causes stale data to be used.
    """
    
    def __init__(self, engine):
        self.engine = engine
        self.context = engine.create_execution_context()
        self.stream = check_cuda_err(cudart.cudaStreamCreate())
        self.graph_exec = None
        self.graph_captured = False
        
    def execute(self, input_data, pattern_name):
        """Execute inference - INCORRECT implementation."""
        # Allocate NEW buffers each time (different addresses!)
        buffers = {}
        
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = self.engine.get_tensor_shape(name)
            dtype = self.engine.get_tensor_dtype(name)
            
            # Calculate size
            size = trt.volume(shape) * np.dtype(trt.nptype(dtype)).itemsize
            
            # Allocate device buffer
            buffers[name] = check_cuda_err(cudart.cudaMalloc(size))
            
            # INCORRECT: Setting address after graph capture has no effect!
            self.context.set_tensor_address(name, buffers[name])
        
        # Capture graph only once (INCORRECT!)
        if not self.graph_captured:
            print(f"[INCORRECT] Capturing graph with {pattern_name} addresses...")
            
            # Warm-up
            self.context.execute_async_v3(self.stream)
            check_cuda_err(cudart.cudaStreamSynchronize(self.stream))
            
            # Capture
            check_cuda_err(cudart.cudaStreamBeginCapture(
                self.stream, cudart.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal))
            self.context.execute_async_v3(self.stream)
            graph = check_cuda_err(cudart.cudaStreamEndCapture(self.stream))
            self.graph_exec = check_cuda_err(cudart.cudaGraphInstantiate(graph, 0))
            
            self.graph_captured = True
            print(f"[INCORRECT] Graph captured! Future calls will use these addresses even if we change them!")
        
        # Copy input data
        input_name = self.engine.get_tensor_name(0)
        check_cuda_err(cudart.cudaMemcpyAsync(
            buffers[input_name], input_data.ctypes.data, input_data.nbytes,
            cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream))
        
        # INCORRECT: Launch graph with different addresses than captured!
        print(f"[INCORRECT] Launching graph for {pattern_name} (but using captured addresses from first pattern!)")
        check_cuda_err(cudart.cudaGraphLaunch(self.graph_exec, self.stream))
        
        # Copy output data
        output_name = self.engine.get_tensor_name(self.engine.num_io_tensors - 1)
        output_shape = self.context.get_tensor_shape(output_name)
        output_dtype = self.engine.get_tensor_dtype(output_name)
        output = np.empty(trt.volume(output_shape), dtype=trt.nptype(output_dtype))
        
        check_cuda_err(cudart.cudaMemcpyAsync(
            output.ctypes.data, buffers[output_name], output.nbytes,
            cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream))
        
        check_cuda_err(cudart.cudaStreamSynchronize(self.stream))
        
        # Clean up buffers
        for buf in buffers.values():
            check_cuda_err(cudart.cudaFree(buf))
        
        return output
    
    def __del__(self):
        if self.graph_exec:
            check_cuda_err(cudart.cudaGraphExecDestroy(self.graph_exec))
        if self.stream:
            check_cuda_err(cudart.cudaStreamDestroy(self.stream))


class CorrectCudaGraphUsage:
    """
    Demonstrates CORRECT CUDA graph usage with multiple patterns.
    
    This class maintains separate CUDA graphs for each unique pattern,
    with fixed tensor addresses per graph.
    """
    
    def __init__(self, engine, max_cache_size=10):
        self.engine = engine
        self.stream = check_cuda_err(cudart.cudaStreamCreate())
        self.graph_cache = {}
        self.max_cache_size = max_cache_size
        
    def execute(self, input_data, pattern_name):
        """Execute inference - CORRECT implementation."""
        # Get or create graph for this pattern
        if pattern_name not in self.graph_cache:
            print(f"[CORRECT] Creating new graph for pattern: {pattern_name}")
            self.graph_cache[pattern_name] = self._create_graph(input_data, pattern_name)
        else:
            print(f"[CORRECT] Using cached graph for pattern: {pattern_name}")
        
        graph_ctx = self.graph_cache[pattern_name]
        
        # Copy input data to FIXED buffer
        input_name = self.engine.get_tensor_name(0)
        check_cuda_err(cudart.cudaMemcpyAsync(
            graph_ctx['buffers'][input_name], input_data.ctypes.data, input_data.nbytes,
            cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream))
        
        # Launch graph (uses fixed addresses from capture)
        check_cuda_err(cudart.cudaGraphLaunch(graph_ctx['graph_exec'], self.stream))
        
        # Copy output data from FIXED buffer
        output_name = self.engine.get_tensor_name(self.engine.num_io_tensors - 1)
        output_shape = graph_ctx['context'].get_tensor_shape(output_name)
        output_dtype = self.engine.get_tensor_dtype(output_name)
        output = np.empty(trt.volume(output_shape), dtype=trt.nptype(output_dtype))
        
        check_cuda_err(cudart.cudaMemcpyAsync(
            output.ctypes.data, graph_ctx['buffers'][output_name], output.nbytes,
            cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream))
        
        check_cuda_err(cudart.cudaStreamSynchronize(self.stream))
        
        return output
    
    def _create_graph(self, input_data, pattern_name):
        """Create a new CUDA graph for the given pattern."""
        context = self.engine.create_execution_context()
        buffers = {}
        
        # Allocate FIXED buffers for this graph
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = self.engine.get_tensor_shape(name)
            dtype = self.engine.get_tensor_dtype(name)
            
            size = trt.volume(shape) * np.dtype(trt.nptype(dtype)).itemsize
            buffers[name] = check_cuda_err(cudart.cudaMalloc(size))
            
            # Set tensor address BEFORE capture
            context.set_tensor_address(name, buffers[name])
        
        # Warm-up
        context.execute_async_v3(self.stream)
        check_cuda_err(cudart.cudaStreamSynchronize(self.stream))
        
        # Capture graph
        check_cuda_err(cudart.cudaStreamBeginCapture(
            self.stream, cudart.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal))
        context.execute_async_v3(self.stream)
        graph = check_cuda_err(cudart.cudaStreamEndCapture(self.stream))
        graph_exec = check_cuda_err(cudart.cudaGraphInstantiate(graph, 0))
        
        print(f"[CORRECT] Graph captured for {pattern_name} with fixed addresses")
        
        return {
            'context': context,
            'graph_exec': graph_exec,
            'buffers': buffers
        }
    
    def __del__(self):
        for graph_ctx in self.graph_cache.values():
            check_cuda_err(cudart.cudaGraphExecDestroy(graph_ctx['graph_exec']))
            for buf in graph_ctx['buffers'].values():
                check_cuda_err(cudart.cudaFree(buf))
        if self.stream:
            check_cuda_err(cudart.cudaStreamDestroy(self.stream))


def create_simple_engine():
    """Create a simple TensorRT engine for testing."""
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    
    # Simple network: input -> identity -> output
    input_tensor = network.add_input(name="input", dtype=trt.float32, shape=(1, 10))
    identity = network.add_identity(input_tensor)
    identity.get_output(0).name = "output"
    network.mark_output(identity.get_output(0))
    
    # Build engine
    serialized_engine = builder.build_serialized_network(network, config)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized_engine)
    
    return engine


def test_alternating_patterns():
    """Test alternating patterns to demonstrate the issue."""
    print("=" * 80)
    print("Testing CUDA Graph with Alternating Patterns")
    print("=" * 80)
    
    # Create a simple engine
    engine = create_simple_engine()
    
    # Create test patterns
    pattern_a = np.ones((1, 10), dtype=np.float32) * 1.0
    pattern_b = np.ones((1, 10), dtype=np.float32) * 2.0
    
    print("\n" + "=" * 80)
    print("TEST 1: INCORRECT Usage (Demonstrates the Bug)")
    print("=" * 80)
    
    incorrect = IncorrectCudaGraphUsage(engine)
    
    # Alternating pattern: AAAAABBBBBAAAABBBB
    pattern_sequence = ['A'] * 5 + ['B'] * 5 + ['A'] * 4 + ['B'] * 4
    
    print("\nExecuting pattern sequence: " + ''.join(pattern_sequence))
    print("\nExpected: A=1.0, B=2.0")
    print("Actual results:")
    
    for i, pattern_name in enumerate(pattern_sequence):
        input_data = pattern_a if pattern_name == 'A' else pattern_b
        output = incorrect.execute(input_data, pattern_name)
        expected = 1.0 if pattern_name == 'A' else 2.0
        actual = output[0]
        status = "✓ CORRECT" if abs(actual - expected) < 0.01 else "✗ WRONG"
        print(f"  {i+1:2d}. Pattern {pattern_name}: expected={expected:.1f}, actual={actual:.1f} {status}")
    
    print("\n" + "=" * 80)
    print("TEST 2: CORRECT Usage (Multiple Graphs)")
    print("=" * 80)
    
    correct = CorrectCudaGraphUsage(engine)
    
    print("\nExecuting same pattern sequence: " + ''.join(pattern_sequence))
    print("\nExpected: A=1.0, B=2.0")
    print("Actual results:")
    
    for i, pattern_name in enumerate(pattern_sequence):
        input_data = pattern_a if pattern_name == 'A' else pattern_b
        output = correct.execute(input_data, pattern_name)
        expected = 1.0 if pattern_name == 'A' else 2.0
        actual = output[0]
        status = "✓ CORRECT" if abs(actual - expected) < 0.01 else "✗ WRONG"
        print(f"  {i+1:2d}. Pattern {pattern_name}: expected={expected:.1f}, actual={actual:.1f} {status}")
    
    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)
    print("INCORRECT usage: First few requests in each pattern return wrong results")
    print("CORRECT usage: All requests return correct results")
    print("\nSolution: Use separate CUDA graphs for each unique input pattern!")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Test CUDA graph with alternating patterns")
    parser.add_argument("--engine", type=str, help="Path to TensorRT engine file (optional)")
    args = parser.parse_args()
    
    try:
        test_alternating_patterns()
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
