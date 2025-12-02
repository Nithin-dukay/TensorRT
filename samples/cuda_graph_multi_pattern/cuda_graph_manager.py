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
CUDA Graph Manager for TensorRT

This module provides a CudaGraphManager class that demonstrates the correct way
to use CUDA graphs with TensorRT when handling multiple input patterns.

It addresses the issue described in GitHub Issue #4651 where alternating request
patterns can produce inconsistent outputs due to improper CUDA graph state management.
"""

import time
from collections import OrderedDict
from typing import Dict, Optional, Tuple

import numpy as np
import tensorrt as trt
import torch
from cuda import cudart


def _cuda_check(cuda_ret):
    """Check CUDA return value and raise exception on error"""
    err = cuda_ret[0]
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(
            f"CUDA ERROR: {err}, error code reference: "
            f"https://nvidia.github.io/cuda-python/module/cudart.html#cuda.cudart.cudaError_t"
        )
    if len(cuda_ret) > 1:
        return cuda_ret[1]
    return None


class CudaGraphManager:
    """
    Manages CUDA graphs for TensorRT inference with multiple input patterns.
    
    This class demonstrates the correct way to use CUDA graphs with TensorRT when
    handling multiple input patterns. It addresses the issue where alternating
    request patterns can produce inconsistent outputs due to improper state management.
    
    Key features:
    - Maintains separate CUDA graphs for each unique input pattern
    - Properly manages tensor addresses during graph capture
    - Implements efficient graph caching and reuse
    - Handles dynamic input shapes correctly
    
    Example:
        >>> engine = ... # Load TensorRT engine
        >>> manager = CudaGraphManager(engine, max_cached_graphs=10)
        >>> 
        >>> # Run inference with pattern A
        >>> outputs_a = manager.infer({"input": input_tensor_a})
        >>> 
        >>> # Run inference with pattern B (different shape)
        >>> outputs_b = manager.infer({"input": input_tensor_b})
        >>> 
        >>> # Pattern A again - reuses cached graph
        >>> outputs_a2 = manager.infer({"input": input_tensor_a})
    """
    
    def __init__(self, engine: trt.ICudaEngine, max_cached_graphs: int = 10, verbose: bool = False):
        """
        Initialize the CUDA Graph Manager.
        
        Args:
            engine: TensorRT engine to use for inference
            max_cached_graphs: Maximum number of graphs to cache (0 = unlimited)
            verbose: Enable verbose logging
        """
        self.engine = engine
        self.max_cached_graphs = max_cached_graphs
        self.verbose = verbose
        self.graph_cache: Dict[str, dict] = OrderedDict()
        
        # Create CUDA stream
        self.stream = _cuda_check(cudart.cudaStreamCreate())
        
        # Map TensorRT dtype to torch dtype
        self.trt_to_torch_dtype = {
            trt.DataType.BOOL: torch.bool,
            trt.DataType.UINT8: torch.uint8,
            trt.DataType.INT8: torch.int8,
            trt.DataType.INT32: torch.int32,
            trt.DataType.INT64: torch.int64,
            trt.DataType.HALF: torch.float16,
            trt.DataType.FLOAT: torch.float32,
            trt.DataType.BF16: torch.bfloat16,
        }
    
    def __del__(self):
        """Cleanup CUDA graphs and contexts"""
        self.clear_all_graphs()
        if hasattr(self, 'stream') and self.stream:
            cudart.cudaStreamDestroy(self.stream)
    
    def _generate_pattern_key(self, input_shapes: Dict[str, Tuple[int, ...]]) -> str:
        """
        Generate a unique key for an input pattern.
        
        Args:
            input_shapes: Dictionary mapping tensor names to their shapes
            
        Returns:
            Unique string key for this pattern
        """
        key_parts = []
        for name, shape in sorted(input_shapes.items()):
            shape_str = "x".join(str(d) for d in shape)
            key_parts.append(f"{name}_{shape_str}")
        return "_".join(key_parts)
    
    def _allocate_buffers(self, context: trt.IExecutionContext, 
                         input_shapes: Dict[str, Tuple[int, ...]]) -> Dict[str, torch.Tensor]:
        """
        Allocate device buffers for all I/O tensors.
        
        Args:
            context: TensorRT execution context
            input_shapes: Dictionary mapping input tensor names to their shapes
            
        Returns:
            Dictionary mapping tensor names to their device tensors
        """
        buffers = {}
        
        for i in range(self.engine.num_io_tensors):
            tensor_name = self.engine.get_tensor_name(i)
            
            # Get shape
            if tensor_name in input_shapes:
                shape = input_shapes[tensor_name]
            else:
                shape = context.get_tensor_shape(tensor_name)
            
            # Get data type
            trt_dtype = self.engine.get_tensor_dtype(tensor_name)
            torch_dtype = self.trt_to_torch_dtype.get(trt_dtype, torch.float32)
            
            # Allocate tensor
            tensor = torch.empty(shape, dtype=torch_dtype, device='cuda')
            buffers[tensor_name] = tensor
            
            if self.verbose:
                print(f"[CudaGraphManager] Allocated buffer for '{tensor_name}': "
                      f"shape={shape}, dtype={torch_dtype}")
        
        return buffers
    
    def _create_graph(self, pattern_key: str, 
                     input_shapes: Dict[str, Tuple[int, ...]]) -> Optional[dict]:
        """
        Create and cache a new CUDA graph for the given pattern.
        
        Args:
            pattern_key: Unique key for this pattern
            input_shapes: Dictionary mapping input tensor names to their shapes
            
        Returns:
            Dictionary containing graph data, or None on failure
        """
        if self.verbose:
            print(f"[CudaGraphManager] Creating new CUDA graph for pattern: {pattern_key}")
        
        # Check if we need to evict an old graph
        if self.max_cached_graphs > 0 and len(self.graph_cache) >= self.max_cached_graphs:
            self._evict_lru_graph()
        
        # Create execution context
        context = self.engine.create_execution_context()
        if not context:
            print("[CudaGraphManager] Failed to create execution context")
            return None
        
        # Set input shapes
        for tensor_name, shape in input_shapes.items():
            if not context.set_input_shape(tensor_name, shape):
                print(f"[CudaGraphManager] Failed to set input shape for '{tensor_name}'")
                return None
        
        # Verify all input dimensions are specified
        if not context.all_input_dimensions_specified():
            print("[CudaGraphManager] Not all input dimensions are specified")
            return None
        
        # Allocate buffers
        buffers = self._allocate_buffers(context, input_shapes)
        
        # Set tensor addresses BEFORE capturing the graph
        for tensor_name, tensor in buffers.items():
            if not context.set_tensor_address(tensor_name, tensor.data_ptr()):
                print(f"[CudaGraphManager] Failed to set tensor address for '{tensor_name}'")
                return None
        
        # Warm up - important for cuBLAS/cuDNN initialization
        if self.verbose:
            print("[CudaGraphManager] Warming up context...")
        
        if not context.execute_async_v3(self.stream):
            print("[CudaGraphManager] Warm-up enqueue failed")
            return None
        _cuda_check(cudart.cudaStreamSynchronize(self.stream))
        
        # Capture the CUDA graph
        if self.verbose:
            print("[CudaGraphManager] Capturing CUDA graph...")
        
        _cuda_check(cudart.cudaStreamBeginCapture(
            self.stream, cudart.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal))
        
        if not context.execute_async_v3(self.stream):
            print("[CudaGraphManager] Enqueue during capture failed")
            cudart.cudaStreamEndCapture(self.stream)  # End capture even on failure
            return None
        
        graph = _cuda_check(cudart.cudaStreamEndCapture(self.stream))
        _cuda_check(cudart.cudaStreamSynchronize(self.stream))
        
        # Instantiate the graph
        graph_exec = _cuda_check(cudart.cudaGraphInstantiate(graph, 0))
        
        if self.verbose:
            print("[CudaGraphManager] CUDA graph created successfully")
        
        # Store in cache
        graph_data = {
            'graph': graph,
            'graph_exec': graph_exec,
            'context': context,
            'buffers': buffers,
            'shapes': input_shapes.copy(),
            'last_used': time.time()
        }
        
        self.graph_cache[pattern_key] = graph_data
        
        return graph_data
    
    def infer(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Run inference with CUDA graph for the given inputs.
        
        This method will:
        1. Generate a pattern key based on input shapes
        2. Look up or create a CUDA graph for this pattern
        3. Copy input data to device buffers
        4. Launch the CUDA graph
        5. Return output tensors
        
        Args:
            inputs: Dictionary mapping input tensor names to their data (torch.Tensor)
            
        Returns:
            Dictionary mapping output tensor names to their data (torch.Tensor)
        """
        # Generate pattern key from input shapes
        input_shapes = {name: tuple(tensor.shape) for name, tensor in inputs.items()}
        pattern_key = self._generate_pattern_key(input_shapes)
        
        # Get or create graph for this pattern
        if pattern_key in self.graph_cache:
            if self.verbose:
                print(f"[CudaGraphManager] Reusing cached CUDA graph for pattern: {pattern_key}")
            graph_data = self.graph_cache[pattern_key]
            graph_data['last_used'] = time.time()
        else:
            graph_data = self._create_graph(pattern_key, input_shapes)
            if not graph_data:
                raise RuntimeError(f"Failed to create graph for pattern: {pattern_key}")
        
        # Copy input data to device buffers
        for tensor_name, input_tensor in inputs.items():
            if tensor_name not in graph_data['buffers']:
                raise ValueError(f"Tensor '{tensor_name}' not found in buffers")
            
            # Ensure input is on GPU
            if not input_tensor.is_cuda:
                input_tensor = input_tensor.cuda()
            
            graph_data['buffers'][tensor_name].copy_(input_tensor)
        
        # Launch the CUDA graph
        _cuda_check(cudart.cudaGraphLaunch(graph_data['graph_exec'], self.stream))
        _cuda_check(cudart.cudaStreamSynchronize(self.stream))
        
        # Collect output tensors
        outputs = {}
        for i in range(self.engine.num_io_tensors):
            tensor_name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.OUTPUT:
                outputs[tensor_name] = graph_data['buffers'][tensor_name].clone()
        
        return outputs
    
    def invalidate_graph(self, pattern_key: str):
        """
        Invalidate and remove a cached graph for a specific pattern.
        
        Args:
            pattern_key: The pattern key to invalidate
        """
        if pattern_key in self.graph_cache:
            if self.verbose:
                print(f"[CudaGraphManager] Invalidating graph for pattern: {pattern_key}")
            
            graph_data = self.graph_cache[pattern_key]
            
            if graph_data['graph_exec']:
                cudart.cudaGraphExecDestroy(graph_data['graph_exec'])
            if graph_data['graph']:
                cudart.cudaGraphDestroy(graph_data['graph'])
            if graph_data['context']:
                del graph_data['context']
            
            del self.graph_cache[pattern_key]
    
    def clear_all_graphs(self):
        """Clear all cached graphs"""
        if self.verbose:
            print("[CudaGraphManager] Clearing all cached graphs")
        
        for pattern_key in list(self.graph_cache.keys()):
            self.invalidate_graph(pattern_key)
    
    def _evict_lru_graph(self):
        """Evict least recently used graph if cache is full"""
        if not self.graph_cache:
            return
        
        # Find least recently used graph
        lru_key = min(self.graph_cache.keys(), 
                     key=lambda k: self.graph_cache[k]['last_used'])
        
        if self.verbose:
            print(f"[CudaGraphManager] Evicting LRU graph: {lru_key}")
        
        self.invalidate_graph(lru_key)
    
    def get_cached_graph_count(self) -> int:
        """Get the number of cached graphs"""
        return len(self.graph_cache)
