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
CUDA Graph Multi-Pattern Inference Engine

This module demonstrates the correct way to use CUDA graphs with TensorRT
when handling multiple input patterns, addressing GitHub Issue #4651.
"""

import numpy as np
import tensorrt as trt
from cuda import cudart
from collections import OrderedDict
from typing import Dict, Tuple, Optional


def check_cuda_err(err):
    """Check CUDA error and raise exception if error occurred"""
    if isinstance(err, tuple):
        err, val = err
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"CUDA Error: {err}")
        return val
    else:
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"CUDA Error: {err}")


class GraphContext:
    """Context for a single CUDA graph"""
    
    def __init__(self):
        self.graph = None
        self.graph_exec = None
        self.d_input = None
        self.d_output = None
        self.input_shape = None
        self.input_size = 0
        self.output_size = 0
    
    def cleanup(self):
        """Free CUDA resources"""
        if self.graph_exec:
            check_cuda_err(cudart.cudaGraphExecDestroy(self.graph_exec))
        if self.d_input:
            check_cuda_err(cudart.cudaFree(self.d_input))
        if self.d_output:
            check_cuda_err(cudart.cudaFree(self.d_output))


class SeparateGraphsEngine:
    """
    Approach 1: Separate CUDA graphs for each pattern
    
    This approach creates and caches a separate CUDA graph for each unique
    input pattern. Each graph has its own fixed tensor addresses.
    """
    
    def __init__(self, engine_path: str):
        """
        Initialize the engine
        
        Args:
            engine_path: Path to the TensorRT engine file
        """
        # Load engine
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, 'rb') as f:
            runtime = trt.Runtime(self.logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        
        # Create execution context
        self.context = self.engine.create_execution_context()
        
        # Create CUDA stream
        self.stream = check_cuda_err(cudart.cudaStreamCreate())
        
        # Cache for CUDA graphs
        self.graph_cache: Dict[str, GraphContext] = {}
        
        # Get tensor names
        self.input_name = self.engine.get_tensor_name(0)
        self.output_name = self.engine.get_tensor_name(self.engine.num_io_tensors - 1)
    
    def _create_pattern_id(self, shape: Tuple[int, ...]) -> str:
        """Create a unique pattern ID from shape"""
        return "_".join(map(str, shape))
    
    def _get_or_create_graph(self, pattern_id: str, shape: Tuple[int, ...]) -> GraphContext:
        """Get or create a CUDA graph for the given pattern"""
        if pattern_id in self.graph_cache:
            return self.graph_cache[pattern_id]
        
        print(f"Creating new CUDA graph for pattern: {pattern_id}")
        
        # Create new graph context
        ctx = GraphContext()
        ctx.input_shape = shape
        
        # Calculate buffer sizes
        ctx.input_size = int(np.prod(shape)) * np.dtype(np.float32).itemsize
        
        # Set input shape
        self.context.set_input_shape(self.input_name, shape)
        
        # Get output shape
        output_shape = self.context.get_tensor_shape(self.output_name)
        ctx.output_size = int(np.prod(output_shape)) * np.dtype(np.float32).itemsize
        
        # Allocate device buffers
        ctx.d_input = check_cuda_err(cudart.cudaMalloc(ctx.input_size))
        ctx.d_output = check_cuda_err(cudart.cudaMalloc(ctx.output_size))
        
        # Set tensor addresses
        self.context.set_tensor_address(self.input_name, ctx.d_input)
        self.context.set_tensor_address(self.output_name, ctx.d_output)
        
        # Warm up (important for CUDA graph capture)
        self.context.execute_async_v3(self.stream)
        check_cuda_err(cudart.cudaStreamSynchronize(self.stream))
        
        # Capture CUDA graph
        check_cuda_err(
            cudart.cudaStreamBeginCapture(
                self.stream,
                cudart.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal
            )
        )
        self.context.execute_async_v3(self.stream)
        ctx.graph = check_cuda_err(cudart.cudaStreamEndCapture(self.stream))
        
        # Instantiate graph
        ctx.graph_exec = check_cuda_err(cudart.cudaGraphInstantiate(ctx.graph, 0))
        
        # Cache the graph
        self.graph_cache[pattern_id] = ctx
        
        return ctx
    
    def infer(self, pattern_id: str, input_data: np.ndarray) -> np.ndarray:
        """
        Run inference for a specific pattern
        
        Args:
            pattern_id: Unique identifier for the input pattern
            input_data: Input data as numpy array
            
        Returns:
            Output data as numpy array
        """
        shape = input_data.shape
        
        # Get or create graph for this pattern
        ctx = self._get_or_create_graph(pattern_id, shape)
        
        # Copy input data to device buffer
        check_cuda_err(
            cudart.cudaMemcpyAsync(
                ctx.d_input,
                input_data.ctypes.data,
                ctx.input_size,
                cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                self.stream
            )
        )
        
        # Launch CUDA graph
        check_cuda_err(cudart.cudaGraphLaunch(ctx.graph_exec, self.stream))
        
        # Copy output data from device buffer
        output_shape = self.context.get_tensor_shape(self.output_name)
        output = np.empty(output_shape, dtype=np.float32)
        check_cuda_err(
            cudart.cudaMemcpyAsync(
                output.ctypes.data,
                ctx.d_output,
                ctx.output_size,
                cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                self.stream
            )
        )
        
        # Synchronize stream
        check_cuda_err(cudart.cudaStreamSynchronize(self.stream))
        
        return output
    
    def cleanup(self):
        """Free all resources"""
        for ctx in self.graph_cache.values():
            ctx.cleanup()
        self.graph_cache.clear()
        
        if self.stream:
            check_cuda_err(cudart.cudaStreamDestroy(self.stream))
        
        del self.context
        del self.engine


class FixedBuffersEngine:
    """
    Approach 3: Fixed buffers with data copying
    
    This approach uses fixed tensor addresses and copies data to/from
    these buffers. Best for models with a single or few input shapes.
    """
    
    def __init__(self, engine_path: str, fixed_shape: Tuple[int, ...]):
        """
        Initialize the engine with a fixed input shape
        
        Args:
            engine_path: Path to the TensorRT engine file
            fixed_shape: Fixed input shape to use
        """
        # Load engine
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, 'rb') as f:
            runtime = trt.Runtime(self.logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        
        # Create execution context
        self.context = self.engine.create_execution_context()
        
        # Create CUDA stream
        self.stream = check_cuda_err(cudart.cudaStreamCreate())
        
        # Get tensor names
        self.input_name = self.engine.get_tensor_name(0)
        self.output_name = self.engine.get_tensor_name(self.engine.num_io_tensors - 1)
        
        # Initialize with fixed shape
        self.initialize(fixed_shape)
    
    def initialize(self, shape: Tuple[int, ...]):
        """Initialize buffers and CUDA graph for the given shape"""
        self.current_shape = shape
        
        # Calculate buffer sizes
        self.input_size = int(np.prod(shape)) * np.dtype(np.float32).itemsize
        
        # Set input shape
        self.context.set_input_shape(self.input_name, shape)
        
        # Get output shape
        output_shape = self.context.get_tensor_shape(self.output_name)
        self.output_size = int(np.prod(output_shape)) * np.dtype(np.float32).itemsize
        self.output_shape = output_shape
        
        # Allocate device buffers
        self.d_input = check_cuda_err(cudart.cudaMalloc(self.input_size))
        self.d_output = check_cuda_err(cudart.cudaMalloc(self.output_size))
        
        # Set tensor addresses
        self.context.set_tensor_address(self.input_name, self.d_input)
        self.context.set_tensor_address(self.output_name, self.d_output)
        
        # Warm up
        self.context.execute_async_v3(self.stream)
        check_cuda_err(cudart.cudaStreamSynchronize(self.stream))
        
        # Capture CUDA graph
        check_cuda_err(
            cudart.cudaStreamBeginCapture(
                self.stream,
                cudart.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal
            )
        )
        self.context.execute_async_v3(self.stream)
        self.graph = check_cuda_err(cudart.cudaStreamEndCapture(self.stream))
        
        # Instantiate graph
        self.graph_exec = check_cuda_err(cudart.cudaGraphInstantiate(self.graph, 0))
    
    def infer(self, input_data: np.ndarray) -> np.ndarray:
        """
        Run inference with fixed buffers
        
        Args:
            input_data: Input data as numpy array (must match fixed shape)
            
        Returns:
            Output data as numpy array
        """
        if input_data.shape != self.current_shape:
            raise ValueError(
                f"Input shape {input_data.shape} does not match "
                f"fixed shape {self.current_shape}. Call reinitialize() first."
            )
        
        # Copy input data to fixed device buffer
        check_cuda_err(
            cudart.cudaMemcpyAsync(
                self.d_input,
                input_data.ctypes.data,
                self.input_size,
                cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                self.stream
            )
        )
        
        # Launch CUDA graph (uses fixed addresses)
        check_cuda_err(cudart.cudaGraphLaunch(self.graph_exec, self.stream))
        
        # Copy output from fixed device buffer
        output = np.empty(self.output_shape, dtype=np.float32)
        check_cuda_err(
            cudart.cudaMemcpyAsync(
                output.ctypes.data,
                self.d_output,
                self.output_size,
                cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
                self.stream
            )
        )
        
        # Synchronize stream
        check_cuda_err(cudart.cudaStreamSynchronize(self.stream))
        
        return output
    
    def reinitialize(self, new_shape: Tuple[int, ...]):
        """
        Reinitialize with a new shape
        
        This will destroy the old graph and create a new one.
        
        Args:
            new_shape: New input shape to use
        """
        # Cleanup old resources
        if hasattr(self, 'graph_exec') and self.graph_exec:
            check_cuda_err(cudart.cudaGraphExecDestroy(self.graph_exec))
        if hasattr(self, 'd_input') and self.d_input:
            check_cuda_err(cudart.cudaFree(self.d_input))
        if hasattr(self, 'd_output') and self.d_output:
            check_cuda_err(cudart.cudaFree(self.d_output))
        
        # Initialize with new shape
        self.initialize(new_shape)
    
    def cleanup(self):
        """Free all resources"""
        if hasattr(self, 'graph_exec') and self.graph_exec:
            check_cuda_err(cudart.cudaGraphExecDestroy(self.graph_exec))
        if hasattr(self, 'd_input') and self.d_input:
            check_cuda_err(cudart.cudaFree(self.d_input))
        if hasattr(self, 'd_output') and self.d_output:
            check_cuda_err(cudart.cudaFree(self.d_output))
        if hasattr(self, 'stream') and self.stream:
            check_cuda_err(cudart.cudaStreamDestroy(self.stream))
        
        del self.context
        del self.engine


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="CUDA Graph Multi-Pattern Inference")
    parser.add_argument("--engine", required=True, help="Path to TensorRT engine")
    parser.add_argument("--approach", default="separate_graphs",
                       choices=["separate_graphs", "fixed_buffers"],
                       help="Inference approach to use")
    args = parser.parse_args()
    
    print(f"Using approach: {args.approach}")
    
    if args.approach == "separate_graphs":
        engine = SeparateGraphsEngine(args.engine)
        
        # Test with two different patterns
        input_a = np.random.randn(1, 3, 224, 224).astype(np.float32)
        input_b = np.random.randn(1, 3, 256, 256).astype(np.float32)
        
        print("Running pattern A...")
        output_a = engine.infer("pattern_a", input_a)
        print(f"Output A shape: {output_a.shape}")
        
        print("Running pattern B...")
        output_b = engine.infer("pattern_b", input_b)
        print(f"Output B shape: {output_b.shape}")
        
        print("Running pattern A again...")
        output_a2 = engine.infer("pattern_a", input_a)
        print(f"Output A2 shape: {output_a2.shape}")
        
        # Verify consistency
        if np.allclose(output_a, output_a2):
            print("✓ Pattern A outputs are consistent!")
        else:
            print("✗ Pattern A outputs differ!")
        
        engine.cleanup()
    
    elif args.approach == "fixed_buffers":
        # Use fixed shape
        fixed_shape = (1, 3, 224, 224)
        engine = FixedBuffersEngine(args.engine, fixed_shape)
        
        # Test with same shape
        input_data = np.random.randn(*fixed_shape).astype(np.float32)
        
        print("Running inference...")
        output = engine.infer(input_data)
        print(f"Output shape: {output.shape}")
        
        engine.cleanup()
    
    print("Done!")
