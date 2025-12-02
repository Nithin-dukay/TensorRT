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
Fixed inference script for TTS model with HiFi-GAN vocoder using TensorRT.
This version correctly handles dynamic output shapes.

Key fixes:
1. Query output shape AFTER setting input shapes
2. Allocate output buffer with correct dynamic size
3. Proper memory management for dynamic shapes
"""

import numpy as np
import torch
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import time
import argparse


class HostDeviceMem:
    """Helper class to record host-device memory pointer pairs."""
    def __init__(self, host_mem, device_mem):
        self.host = host_mem
        self.device = device_mem
    
    def __str__(self):
        return f"Host: {self.host.shape if hasattr(self.host, 'shape') else 'N/A'}, Device: {self.device}"


def load_engine(engine_path):
    """Load TensorRT engine from file."""
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    
    with open(engine_path, "rb") as f:
        serialized_engine = f.read()
    
    engine = runtime.deserialize_cuda_engine(serialized_engine)
    if engine is None:
        raise RuntimeError(f"Failed to load engine from {engine_path}")
    
    return engine


def print_engine_info(engine):
    """Print information about the engine's inputs and outputs."""
    print("\n" + "="*60)
    print("Engine Information")
    print("="*60)
    
    for i in range(engine.num_io_tensors):
        tensor_name = engine.get_tensor_name(i)
        tensor_shape = engine.get_tensor_shape(tensor_name)
        tensor_dtype = engine.get_tensor_dtype(tensor_name)
        tensor_mode = engine.get_tensor_mode(tensor_name)
        
        mode_str = "INPUT" if tensor_mode == trt.TensorIOMode.INPUT else "OUTPUT"
        print(f"{mode_str:6} | {tensor_name:10} | Shape: {str(tensor_shape):20} | Dtype: {tensor_dtype}")
    
    print("="*60 + "\n")


def infer(engine, context, asr, f0, n, ref, stream):
    """
    Run inference with dynamic shapes.
    
    CRITICAL FIX: Output shape is queried AFTER setting input shapes,
    not before. This ensures the correct dynamic output size is used.
    
    Args:
        engine: TensorRT engine
        context: TensorRT execution context
        asr: ASR input tensor (numpy array)
        f0: F0 input tensor (numpy array)
        n: N input tensor (numpy array)
        ref: Reference input tensor (numpy array)
        stream: CUDA stream
    
    Returns:
        Output tensor with correct dynamic shape
    """
    inputs = []
    outputs = []
    bindings = []
    
    # Step 1: Set input shapes for the current inference
    # This is CRITICAL - must be done before querying output shapes
    print(f"\nSetting input shapes:")
    print(f"  asr: {asr.shape}")
    print(f"  f0:  {f0.shape}")
    print(f"  n:   {n.shape}")
    print(f"  ref: {ref.shape}")
    
    context.set_input_shape("asr", asr.shape)
    context.set_input_shape("f0", f0.shape)
    context.set_input_shape("n", n.shape)
    context.set_input_shape("ref", ref.shape)
    
    # Step 2: Validate that all input shapes are valid
    # This returns a list of tensors with invalid shapes (empty if all valid)
    invalid_shapes = context.infer_shapes()
    if len(invalid_shapes) > 0:
        raise RuntimeError(f"Invalid input shapes detected: {invalid_shapes}")
    
    # Step 3: Allocate memory for inputs and outputs
    input_data = {'asr': asr, 'f0': f0, 'n': n, 'ref': ref}
    
    for i in range(engine.num_io_tensors):
        tensor_name = engine.get_tensor_name(i)
        dtype = trt.nptype(engine.get_tensor_dtype(tensor_name))
        
        if engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
            # Input tensor - use provided data shape
            data = input_data[tensor_name]
            size = trt.volume(data.shape)
            
            # Allocate page-locked host memory and device memory
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            # Copy input data to host memory
            np.copyto(host_mem, data.ravel())
            
            inputs.append(HostDeviceMem(host_mem, device_mem))
            bindings.append(int(device_mem))
            
        else:
            # Output tensor - CRITICAL FIX: Query shape AFTER setting input shapes
            # This is where the original code failed - it used a placeholder shape (1,)
            output_shape = context.get_tensor_shape(tensor_name)
            print(f"\nOutput tensor '{tensor_name}' dynamic shape: {output_shape}")
            
            # Calculate actual size based on dynamic shape
            size = trt.volume(output_shape)
            
            # Allocate memory with correct size
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            outputs.append(HostDeviceMem(host_mem, device_mem))
            bindings.append(int(device_mem))
    
    # Step 4: Transfer input data to device
    for i, inp in enumerate(inputs):
        cuda.memcpy_htod_async(inp.device, inp.host, stream)
    
    # Step 5: Set tensor addresses for execution
    for i in range(engine.num_io_tensors):
        context.set_tensor_address(engine.get_tensor_name(i), bindings[i])
    
    # Step 6: Execute inference
    success = context.execute_async_v3(stream_handle=stream.handle)
    if not success:
        raise RuntimeError("Inference execution failed")
    
    # Step 7: Transfer output data back to host
    for out in outputs:
        cuda.memcpy_dtoh_async(out.host, out.device, stream)
    
    # Step 8: Synchronize stream to ensure all operations complete
    stream.synchronize()
    
    # Step 9: Reshape output to correct shape and return
    output_shape = context.get_tensor_shape(engine.get_tensor_name(engine.num_io_tensors - 1))
    output = outputs[0].host.reshape(output_shape)
    
    # Step 10: Clean up device memory
    for inp in inputs:
        inp.device.free()
    for out in outputs:
        out.device.free()
    
    return output


def main():
    parser = argparse.ArgumentParser(description="Run TTS inference with dynamic shapes")
    parser.add_argument("--engine", type=str, default="tts_decoder.engine",
                        help="Path to TensorRT engine file")
    parser.add_argument("--hidden-dim", type=int, default=512,
                        help="Hidden dimension size")
    parser.add_argument("--style-dim", type=int, default=128,
                        help="Style dimension size")
    parser.add_argument("--time-dim", type=int, default=56,
                        help="Time dimension for test input")
    parser.add_argument("--num-runs", type=int, default=3,
                        help="Number of inference runs")
    
    args = parser.parse_args()
    
    # Load engine
    print(f"Loading engine from: {args.engine}")
    engine = load_engine(args.engine)
    
    # Print engine information
    print_engine_info(engine)
    
    # Create execution context
    context = engine.create_execution_context()
    
    # Create CUDA stream
    stream = cuda.Stream()
    
    # Test with different input sizes to demonstrate dynamic shape handling
    test_time_dims = [args.time_dim, args.time_dim * 2, args.time_dim // 2]
    
    print("\n" + "="*60)
    print("Running Inference Tests")
    print("="*60)
    
    for run_idx, time_dim in enumerate(test_time_dims):
        print(f"\n--- Run {run_idx + 1}/{len(test_time_dims)} (time_dim={time_dim}) ---")
        
        # Create random test inputs with varying time dimensions
        asr = torch.randn(1, args.hidden_dim, time_dim).numpy()
        f0 = torch.randn(1, time_dim * 2).numpy()
        n = torch.randn(1, time_dim * 2).numpy()
        ref = torch.randn(1, args.style_dim).numpy()
        
        # Run inference
        start_time = time.time()
        output = infer(engine, context, asr, f0, n, ref, stream)
        end_time = time.time()
        
        # Print results
        inference_time = (end_time - start_time) * 1000
        print(f"Inference time: {inference_time:.2f} ms")
        print(f"Output shape: {output.shape}")
        print(f"Output stats: min={output.min():.4f}, max={output.max():.4f}, mean={output.mean():.4f}")
    
    print("\n" + "="*60)
    print("All tests completed successfully!")
    print("="*60)


if __name__ == "__main__":
    main()
