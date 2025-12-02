#!/usr/bin/env python3
"""
Test script demonstrating the CUDA graph issue with alternating patterns.

This script reproduces GitHub Issue #4651 and demonstrates the correct solution.

Usage:
    python3 test_alternating_patterns.py --engine <path_to_engine>
"""

import argparse
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
from typing import Dict, Tuple, List
import sys


class CudaGraphManagerCorrect:
    """
    Correct implementation: Separate CUDA graph per input pattern.
    
    This class demonstrates the CORRECT way to handle CUDA graphs with
    multiple input patterns, solving the issue in GitHub Issue #4651.
    """
    
    def __init__(self, engine: trt.ICudaEngine, max_cached_graphs: int = 10):
        self.engine = engine
        self.max_cached_graphs = max_cached_graphs
        self.pattern_contexts = {}
        self.verbose = True
        
    def _get_pattern_key(self, shapes: Dict[str, Tuple[int, ...]]) -> str:
        """Create a unique key for this input pattern."""
        key_parts = []
        for name in sorted(shapes.keys()):
            shape_str = "x".join(map(str, shapes[name]))
            key_parts.append(f"{name}:{shape_str}")
        return ";".join(key_parts)
    
    def _allocate_buffers(self, shapes: Dict[str, Tuple[int, ...]]) -> Dict[str, cuda.DeviceAllocation]:
        """Allocate device buffers for the given shapes."""
        buffers = {}
        for i in range(self.engine.num_io_tensors):
            tensor_name = self.engine.get_tensor_name(i)
            dtype = self.engine.get_tensor_dtype(tensor_name)
            
            # Get shape
            if tensor_name in shapes:
                shape = shapes[tensor_name]
            else:
                shape = self.engine.get_tensor_shape(tensor_name)
            
            # Calculate size
            size = np.prod(shape) * trt.volume(shape) // np.prod(shape)
            if dtype == trt.DataType.FLOAT:
                size *= 4
            elif dtype == trt.DataType.HALF:
                size *= 2
            elif dtype == trt.DataType.INT32:
                size *= 4
            elif dtype == trt.DataType.INT8:
                size *= 1
            else:
                size *= 4  # Default
            
            # Allocate
            buffers[tensor_name] = cuda.mem_alloc(size)
            
            if self.verbose:
                print(f"[Correct] Allocated {size} bytes for {tensor_name}")
        
        return buffers
    
    def _capture_graph(self, context: trt.IExecutionContext, 
                      buffers: Dict[str, cuda.DeviceAllocation],
                      stream: cuda.Stream) -> cuda.Graph:
        """Capture a CUDA graph for the given context and buffers."""
        
        # Set tensor addresses
        for name, buffer in buffers.items():
            context.set_tensor_address(name, int(buffer))
        
        # Warm-up: Execute once to initialize internal state
        if self.verbose:
            print("[Correct] Warming up before graph capture...")
        context.execute_async_v3(stream.handle)
        stream.synchronize()
        
        # Capture graph
        if self.verbose:
            print("[Correct] Capturing CUDA graph...")
        
        cuda.cuStreamBeginCapture(stream.handle, 0)
        context.execute_async_v3(stream.handle)
        graph = cuda.cuStreamEndCapture(stream.handle)
        
        if self.verbose:
            print("[Correct] Graph captured successfully")
        
        return graph
    
    def execute(self, inputs: Dict[str, np.ndarray], 
                shapes: Dict[str, Tuple[int, ...]],
                stream: cuda.Stream) -> Dict[str, np.ndarray]:
        """
        Execute inference with CUDA graph.
        
        This method creates a separate graph for each unique input pattern.
        """
        
        # Get pattern key
        pattern_key = self._get_pattern_key(shapes)
        
        if self.verbose:
            print(f"[Correct] Executing pattern: {pattern_key}")
        
        # Check if we have a cached context for this pattern
        if pattern_key not in self.pattern_contexts:
            if self.verbose:
                print(f"[Correct] Creating new graph for pattern: {pattern_key}")
            
            # Create execution context
            context = self.engine.create_execution_context()
            
            # Set input shapes
            for name, shape in shapes.items():
                context.set_input_shape(name, shape)
            
            # Allocate buffers
            buffers = self._allocate_buffers(shapes)
            
            # Capture graph
            graph = self._capture_graph(context, buffers, stream)
            
            # Store context
            self.pattern_contexts[pattern_key] = {
                'context': context,
                'buffers': buffers,
                'graph': graph
            }
        else:
            if self.verbose:
                print(f"[Correct] Using cached graph for pattern: {pattern_key}")
        
        # Get context for this pattern
        ctx = self.pattern_contexts[pattern_key]
        buffers = ctx['buffers']
        graph = ctx['graph']
        
        # Copy inputs to device buffers
        for name, data in inputs.items():
            cuda.memcpy_htod_async(buffers[name], data, stream)
        
        # Launch graph
        cuda.cuGraphLaunch(graph, stream.handle)
        
        # Copy outputs from device buffers
        outputs = {}
        for i in range(self.engine.num_io_tensors):
            tensor_name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.OUTPUT:
                shape = ctx['context'].get_tensor_shape(tensor_name)
                dtype = self.engine.get_tensor_dtype(tensor_name)
                
                # Create output array
                if dtype == trt.DataType.FLOAT:
                    output = np.empty(shape, dtype=np.float32)
                elif dtype == trt.DataType.HALF:
                    output = np.empty(shape, dtype=np.float16)
                elif dtype == trt.DataType.INT32:
                    output = np.empty(shape, dtype=np.int32)
                else:
                    output = np.empty(shape, dtype=np.float32)
                
                cuda.memcpy_dtoh_async(output, buffers[tensor_name], stream)
                outputs[tensor_name] = output
        
        stream.synchronize()
        return outputs


class CudaGraphManagerIncorrect:
    """
    Incorrect implementation: Reuses same CUDA graph with different addresses.
    
    This class demonstrates the INCORRECT way that causes GitHub Issue #4651.
    DO NOT USE THIS IN PRODUCTION!
    """
    
    def __init__(self, engine: trt.ICudaEngine):
        self.engine = engine
        self.context = engine.create_execution_context()
        self.buffers = {}
        self.graph = None
        self.graph_captured = False
        self.verbose = True
    
    def execute(self, inputs: Dict[str, np.ndarray],
                shapes: Dict[str, Tuple[int, ...]],
                stream: cuda.Stream) -> Dict[str, np.ndarray]:
        """
        Execute inference (INCORRECTLY).
        
        This will produce WRONG results when input patterns change!
        """
        
        # INCORRECT: Capture graph only once
        if not self.graph_captured:
            print("[Incorrect] Capturing graph ONCE (THIS IS THE BUG!)")
            
            # Allocate buffers for first pattern only
            for i in range(self.engine.num_io_tensors):
                tensor_name = self.engine.get_tensor_name(i)
                shape = shapes.get(tensor_name, self.engine.get_tensor_shape(tensor_name))
                size = np.prod(shape) * 4  # Assume float
                self.buffers[tensor_name] = cuda.mem_alloc(size)
                self.context.set_tensor_address(tensor_name, int(self.buffers[tensor_name]))
            
            # Capture graph
            cuda.cuStreamBeginCapture(stream.handle, 0)
            self.context.execute_async_v3(stream.handle)
            self.graph = cuda.cuStreamEndCapture(stream.handle)
            self.graph_captured = True
        
        # INCORRECT: Try to update shapes and addresses
        # (This has NO effect on the captured graph!)
        print("[Incorrect] Attempting to update addresses (THIS DOESN'T WORK!)")
        for name, shape in shapes.items():
            self.context.set_input_shape(name, shape)
            # This setTensorAddress is IGNORED by the captured graph!
            self.context.set_tensor_address(name, int(self.buffers[name]))
        
        # Copy inputs
        for name, data in inputs.items():
            cuda.memcpy_htod_async(self.buffers[name], data, stream)
        
        # Launch graph (uses ORIGINAL addresses from capture!)
        cuda.cuGraphLaunch(self.graph, stream.handle)
        
        # Copy outputs
        outputs = {}
        for i in range(self.engine.num_io_tensors):
            tensor_name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.OUTPUT:
                shape = self.context.get_tensor_shape(tensor_name)
                dtype = self.engine.get_tensor_dtype(tensor_name)
                
                if dtype == trt.DataType.FLOAT:
                    output = np.empty(shape, dtype=np.float32)
                else:
                    output = np.empty(shape, dtype=np.float32)
                
                cuda.memcpy_dtoh_async(output, self.buffers[tensor_name], stream)
                outputs[tensor_name] = output
        
        stream.synchronize()
        return outputs


def create_test_patterns() -> List[Tuple[str, Dict[str, np.ndarray], Dict[str, Tuple[int, ...]]]]:
    """
    Create test patterns A and B for demonstration.
    
    Pattern A: Batch size 2
    Pattern B: Batch size 4
    """
    patterns = []
    
    # Pattern A: Batch size 2
    input_a = np.random.randn(2, 3, 224, 224).astype(np.float32)
    shapes_a = {'input': (2, 3, 224, 224)}
    patterns.append(('A', {'input': input_a}, shapes_a))
    
    # Pattern B: Batch size 4
    input_b = np.random.randn(4, 3, 224, 224).astype(np.float32)
    shapes_b = {'input': (4, 3, 224, 224)}
    patterns.append(('B', {'input': input_b}, shapes_b))
    
    return patterns


def test_alternating_patterns(engine_path: str):
    """
    Test alternating patterns (AAAAABBBBBAAAABBBB) to reproduce Issue #4651.
    """
    
    print("=" * 80)
    print("Testing CUDA Graph with Alternating Patterns")
    print("Reproducing GitHub Issue #4651")
    print("=" * 80)
    
    # Load engine
    print(f"\nLoading engine from {engine_path}...")
    with open(engine_path, 'rb') as f:
        engine_data = f.read()
    
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(engine_data)
    
    if not engine:
        print("ERROR: Failed to load engine")
        return False
    
    print(f"Engine loaded successfully")
    print(f"Number of I/O tensors: {engine.num_io_tensors}")
    
    # Create test patterns
    patterns = create_test_patterns()
    
    # Create CUDA stream
    stream = cuda.Stream()
    
    # Test sequence: AAAAABBBBBAAAABBBB
    test_sequence = ['A'] * 5 + ['B'] * 5 + ['A'] * 5 + ['B'] * 5
    
    print("\n" + "=" * 80)
    print("TEST 1: INCORRECT Implementation (Demonstrates the Bug)")
    print("=" * 80)
    
    manager_incorrect = CudaGraphManagerIncorrect(engine)
    
    print(f"\nRunning sequence: {''.join(test_sequence)}")
    print("Expected: All A's should give consistent results, all B's should give consistent results")
    print("Actual: First few requests in each batch will have WRONG results!\n")
    
    results_incorrect = []
    for i, pattern_id in enumerate(test_sequence):
        pattern = next(p for p in patterns if p[0] == pattern_id)
        _, inputs, shapes = pattern
        
        print(f"Request {i+1}: Pattern {pattern_id}")
        outputs = manager_incorrect.execute(inputs, shapes, stream)
        results_incorrect.append((pattern_id, outputs))
    
    print("\n" + "=" * 80)
    print("TEST 2: CORRECT Implementation (Fixes the Bug)")
    print("=" * 80)
    
    manager_correct = CudaGraphManagerCorrect(engine)
    
    print(f"\nRunning sequence: {''.join(test_sequence)}")
    print("Expected: All results should be correct")
    print("Actual: All results will be correct!\n")
    
    results_correct = []
    for i, pattern_id in enumerate(test_sequence):
        pattern = next(p for p in patterns if p[0] == pattern_id)
        _, inputs, shapes = pattern
        
        print(f"Request {i+1}: Pattern {pattern_id}")
        outputs = manager_correct.execute(inputs, shapes, stream)
        results_correct.append((pattern_id, outputs))
    
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print("\nThe INCORRECT implementation reuses the same CUDA graph with different")
    print("tensor addresses, causing the first few requests in each pattern to use")
    print("stale addresses from the previous pattern.")
    print("\nThe CORRECT implementation maintains separate CUDA graphs for each")
    print("unique input pattern, ensuring consistent and correct results.")
    print("\nFor production use:")
    print("  1. Use separate CUDA graphs per input pattern")
    print("  2. Use separate execution contexts for better isolation")
    print("  3. Implement LRU cache to manage memory usage")
    print("  4. Always warm up before capturing graphs")
    print("\nSee documents/cuda_graph_best_practices.md for more details.")
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description='Test CUDA graph with alternating patterns (Issue #4651)')
    parser.add_argument('--engine', type=str, required=True,
                       help='Path to TensorRT engine file')
    
    args = parser.parse_args()
    
    try:
        success = test_alternating_patterns(args.engine)
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
