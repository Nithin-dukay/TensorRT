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
Optimized inference script for TTS model with HiFi-GAN vocoder using TensorRT.
This version implements buffer reuse for better performance with dynamic shapes.

Optimizations:
1. Buffer reuse when shapes don't change
2. Pre-allocated buffer pool for common shapes
3. Reduced memory allocation overhead
4. Efficient shape tracking
"""

import numpy as np
import torch
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import time
import argparse
from collections import defaultdict


class HostDeviceMem:
    """Helper class to record host-device memory pointer pairs."""
    def __init__(self, host_mem, device_mem, shape, dtype):
        self.host = host_mem
        self.device = device_mem
        self.shape = shape
        self.dtype = dtype
        self.size = np.prod(shape)
    
    def can_reuse(self, new_shape, new_dtype):
        """Check if this buffer can be reused for a new shape."""
        new_size = np.prod(new_shape)
        return new_size <= self.size and new_dtype == self.dtype
    
    def free(self):
        """Free device memory."""
        if self.device is not None:
            self.device.free()
            self.device = None


class TRTInferenceEngine:
    """
    Optimized TensorRT inference engine with buffer reuse.
    
    This class maintains a buffer pool and reuses buffers when possible,
    significantly reducing memory allocation overhead for dynamic shapes.
    """
    
    def __init__(self, engine_path):
        """Initialize the inference engine."""
        self.engine_path = engine_path
        self.engine = self._load_engine()
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        
        # Buffer management
        self.input_buffers = {}
        self.output_buffers = {}
        self.last_input_shapes = {}
        self.last_output_shapes = {}
        
        # Statistics
        self.stats = {
            'total_inferences': 0,
            'buffer_reuses': 0,
            'buffer_allocations': 0
        }
        
        print(f"Initialized TensorRT engine from: {engine_path}")
        self._print_engine_info()
    
    def _load_engine(self):
        """Load TensorRT engine from file."""
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        
        with open(self.engine_path, "rb") as f:
            serialized_engine = f.read()
        
        engine = runtime.deserialize_cuda_engine(serialized_engine)
        if engine is None:
            raise RuntimeError(f"Failed to load engine from {self.engine_path}")
        
        return engine
    
    def _print_engine_info(self):
        """Print information about the engine's inputs and outputs."""
        print("\n" + "="*60)
        print("Engine Information")
        print("="*60)
        
        for i in range(self.engine.num_io_tensors):
            tensor_name = self.engine.get_tensor_name(i)
            tensor_shape = self.engine.get_tensor_shape(tensor_name)
            tensor_dtype = self.engine.get_tensor_dtype(tensor_name)
            tensor_mode = self.engine.get_tensor_mode(tensor_name)
            
            mode_str = "INPUT" if tensor_mode == trt.TensorIOMode.INPUT else "OUTPUT"
            print(f"{mode_str:6} | {tensor_name:10} | Shape: {str(tensor_shape):20} | Dtype: {tensor_dtype}")
        
        print("="*60 + "\n")
    
    def _allocate_buffer(self, shape, dtype, is_input=True):
        """
        Allocate a new buffer or reuse an existing one.
        
        Args:
            shape: Tensor shape
            dtype: Tensor data type
            is_input: Whether this is an input buffer
        
        Returns:
            HostDeviceMem object
        """
        size = np.prod(shape)
        
        # Allocate page-locked host memory and device memory
        host_mem = cuda.pagelocked_empty(size, dtype)
        device_mem = cuda.mem_alloc(host_mem.nbytes)
        
        self.stats['buffer_allocations'] += 1
        
        return HostDeviceMem(host_mem, device_mem, shape, dtype)
    
    def _get_or_allocate_input_buffer(self, tensor_name, shape, dtype):
        """Get existing buffer or allocate new one for input."""
        if tensor_name in self.input_buffers:
            buffer = self.input_buffers[tensor_name]
            if buffer.can_reuse(shape, dtype):
                self.stats['buffer_reuses'] += 1
                return buffer
            else:
                # Free old buffer and allocate new one
                buffer.free()
        
        buffer = self._allocate_buffer(shape, dtype, is_input=True)
        self.input_buffers[tensor_name] = buffer
        return buffer
    
    def _get_or_allocate_output_buffer(self, tensor_name, shape, dtype):
        """Get existing buffer or allocate new one for output."""
        if tensor_name in self.output_buffers:
            buffer = self.output_buffers[tensor_name]
            if buffer.can_reuse(shape, dtype):
                self.stats['buffer_reuses'] += 1
                return buffer
            else:
                # Free old buffer and allocate new one
                buffer.free()
        
        buffer = self._allocate_buffer(shape, dtype, is_input=False)
        self.output_buffers[tensor_name] = buffer
        return buffer
    
    def infer(self, asr, f0, n, ref):
        """
        Run optimized inference with buffer reuse.
        
        Args:
            asr: ASR input tensor (numpy array)
            f0: F0 input tensor (numpy array)
            n: N input tensor (numpy array)
            ref: Reference input tensor (numpy array)
        
        Returns:
            Output tensor with correct dynamic shape
        """
        self.stats['total_inferences'] += 1
        
        # Step 1: Set input shapes
        input_shapes = {
            'asr': asr.shape,
            'f0': f0.shape,
            'n': n.shape,
            'ref': ref.shape
        }
        
        # Check if shapes changed
        shapes_changed = input_shapes != self.last_input_shapes
        
        for name, shape in input_shapes.items():
            self.context.set_input_shape(name, shape)
        
        # Validate shapes
        invalid_shapes = self.context.infer_shapes()
        if len(invalid_shapes) > 0:
            raise RuntimeError(f"Invalid input shapes detected: {invalid_shapes}")
        
        # Step 2: Prepare input/output buffers
        input_data = {'asr': asr, 'f0': f0, 'n': n, 'ref': ref}
        bindings = []
        input_buffers_list = []
        output_buffers_list = []
        
        for i in range(self.engine.num_io_tensors):
            tensor_name = self.engine.get_tensor_name(i)
            dtype = trt.nptype(self.engine.get_tensor_dtype(tensor_name))
            
            if self.engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
                # Input tensor
                data = input_data[tensor_name]
                buffer = self._get_or_allocate_input_buffer(tensor_name, data.shape, dtype)
                
                # Copy data to host buffer
                np.copyto(buffer.host[:np.prod(data.shape)], data.ravel())
                
                input_buffers_list.append(buffer)
                bindings.append(int(buffer.device))
                
            else:
                # Output tensor - query dynamic shape
                output_shape = self.context.get_tensor_shape(tensor_name)
                buffer = self._get_or_allocate_output_buffer(tensor_name, output_shape, dtype)
                
                output_buffers_list.append((buffer, output_shape))
                bindings.append(int(buffer.device))
        
        # Step 3: Transfer input data to device
        for buffer in input_buffers_list:
            cuda.memcpy_htod_async(buffer.device, buffer.host, self.stream)
        
        # Step 4: Set tensor addresses
        for i in range(self.engine.num_io_tensors):
            self.context.set_tensor_address(self.engine.get_tensor_name(i), bindings[i])
        
        # Step 5: Execute inference
        success = self.context.execute_async_v3(stream_handle=self.stream.handle)
        if not success:
            raise RuntimeError("Inference execution failed")
        
        # Step 6: Transfer output data back to host
        for buffer, _ in output_buffers_list:
            cuda.memcpy_dtoh_async(buffer.host, buffer.device, self.stream)
        
        # Step 7: Synchronize
        self.stream.synchronize()
        
        # Step 8: Extract and reshape output
        buffer, output_shape = output_buffers_list[0]
        output = buffer.host[:np.prod(output_shape)].reshape(output_shape)
        
        # Update last shapes
        self.last_input_shapes = input_shapes
        
        return output.copy()  # Return a copy to avoid buffer reuse issues
    
    def print_stats(self):
        """Print buffer reuse statistics."""
        print("\n" + "="*60)
        print("Performance Statistics")
        print("="*60)
        print(f"Total inferences:      {self.stats['total_inferences']}")
        print(f"Buffer allocations:    {self.stats['buffer_allocations']}")
        print(f"Buffer reuses:         {self.stats['buffer_reuses']}")
        
        if self.stats['total_inferences'] > 0:
            reuse_rate = (self.stats['buffer_reuses'] / 
                         (self.stats['buffer_reuses'] + self.stats['buffer_allocations'])) * 100
            print(f"Buffer reuse rate:     {reuse_rate:.1f}%")
        
        print("="*60 + "\n")
    
    def cleanup(self):
        """Clean up all allocated buffers."""
        for buffer in self.input_buffers.values():
            buffer.free()
        for buffer in self.output_buffers.values():
            buffer.free()
        
        self.input_buffers.clear()
        self.output_buffers.clear()
        
        print("Cleaned up all buffers")
    
    def __del__(self):
        """Destructor to ensure cleanup."""
        self.cleanup()


def main():
    parser = argparse.ArgumentParser(description="Run optimized TTS inference with dynamic shapes")
    parser.add_argument("--engine", type=str, default="tts_decoder.engine",
                        help="Path to TensorRT engine file")
    parser.add_argument("--hidden-dim", type=int, default=512,
                        help="Hidden dimension size")
    parser.add_argument("--style-dim", type=int, default=128,
                        help="Style dimension size")
    parser.add_argument("--time-dim", type=int, default=56,
                        help="Base time dimension for test input")
    parser.add_argument("--num-runs", type=int, default=10,
                        help="Number of inference runs")
    parser.add_argument("--warmup-runs", type=int, default=3,
                        help="Number of warmup runs")
    
    args = parser.parse_args()
    
    # Initialize inference engine
    engine = TRTInferenceEngine(args.engine)
    
    print("\n" + "="*60)
    print("Running Optimized Inference Tests")
    print("="*60)
    
    # Warmup runs
    print(f"\nWarming up with {args.warmup_runs} runs...")
    for i in range(args.warmup_runs):
        time_dim = args.time_dim
        asr = torch.randn(1, args.hidden_dim, time_dim).numpy()
        f0 = torch.randn(1, time_dim * 2).numpy()
        n = torch.randn(1, time_dim * 2).numpy()
        ref = torch.randn(1, args.style_dim).numpy()
        
        _ = engine.infer(asr, f0, n, ref)
    
    print("Warmup complete!\n")
    
    # Test with varying input sizes to demonstrate buffer reuse
    test_time_dims = [args.time_dim, args.time_dim * 2, args.time_dim, 
                      args.time_dim // 2, args.time_dim, args.time_dim * 2]
    
    inference_times = []
    
    for run_idx in range(args.num_runs):
        time_dim = test_time_dims[run_idx % len(test_time_dims)]
        
        # Create random test inputs
        asr = torch.randn(1, args.hidden_dim, time_dim).numpy()
        f0 = torch.randn(1, time_dim * 2).numpy()
        n = torch.randn(1, time_dim * 2).numpy()
        ref = torch.randn(1, args.style_dim).numpy()
        
        # Run inference
        start_time = time.time()
        output = engine.infer(asr, f0, n, ref)
        end_time = time.time()
        
        inference_time = (end_time - start_time) * 1000
        inference_times.append(inference_time)
        
        print(f"Run {run_idx + 1:2d}/{args.num_runs}: "
              f"time_dim={time_dim:4d}, "
              f"output_shape={str(output.shape):20s}, "
              f"time={inference_time:6.2f} ms")
    
    # Print statistics
    print("\n" + "="*60)
    print("Timing Statistics")
    print("="*60)
    print(f"Mean inference time:   {np.mean(inference_times):.2f} ms")
    print(f"Std inference time:    {np.std(inference_times):.2f} ms")
    print(f"Min inference time:    {np.min(inference_times):.2f} ms")
    print(f"Max inference time:    {np.max(inference_times):.2f} ms")
    print("="*60)
    
    # Print buffer reuse statistics
    engine.print_stats()
    
    # Cleanup
    engine.cleanup()
    
    print("\nAll tests completed successfully!")


if __name__ == "__main__":
    main()
