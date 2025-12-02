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
Fixed inference script for TTS model with HiFi-GAN vocoder using dynamic shapes.

This script demonstrates the CORRECT way to handle dynamic input/output shapes in TensorRT.

Key fixes:
1. Query output shape AFTER setting all input shapes
2. Allocate output buffer with correct dynamic size
3. Validate shape inference before execution
"""

import numpy as np
import torch
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # initializes CUDA driver and context
import time


class HostDeviceMem(object):
    """
    Helper class to record host-device memory pointer pairs
    """
    def __init__(self, host_mem, device_mem):
        self.host = host_mem
        self.device = device_mem


# Define constants for input dimensions
hidden_dim, style_dim = 512, 128
min_time_dim, max_time_dim, opt_time_dim = 28, 1106, 56

# Define dynamic shapes for the inputs
min_shape = {
    'asr': (1, hidden_dim, min_time_dim),
    'f0': (1, min_time_dim * 2),
    'n': (1, min_time_dim * 2),
    'ref': (1, style_dim)
}
opt_shape = {
    'asr': (1, hidden_dim, opt_time_dim),
    'f0': (1, opt_time_dim * 2),
    'n': (1, opt_time_dim * 2),
    'ref': (1, style_dim)
}
max_shape = {
    'asr': (1, hidden_dim, max_time_dim),
    'f0': (1, max_time_dim * 2),
    'n': (1, max_time_dim * 2),
    'ref': (1, style_dim)
}

# Create random example inputs matching optimal shape
asr = torch.randn(opt_shape['asr']).numpy()
f0 = torch.randn(opt_shape['f0']).numpy()
n = torch.randn(opt_shape['n']).numpy()
ref = torch.randn(opt_shape['ref']).numpy()

# Load engine
logger = trt.Logger(trt.Logger.WARNING)
runtime = trt.Runtime(logger)

with open("sample.engine", "rb") as f:
    serialized_engine = f.read()

engine = runtime.deserialize_cuda_engine(serialized_engine)
context = engine.create_execution_context()
stream = cuda.Stream()

# Print engine tensor information
print("=" * 80)
print("Engine Tensor Information:")
print("=" * 80)
for i in range(engine.num_io_tensors):
    tensor_name = engine.get_tensor_name(i)
    tensor_shape = engine.get_tensor_shape(tensor_name)
    tensor_mode = engine.get_tensor_mode(tensor_name)
    print(f"Tensor: {tensor_name:10s} | Shape: {str(tensor_shape):20s} | Mode: {tensor_mode}")
print("=" * 80)


def infer(asr, f0, n, ref):
    """
    Perform inference with dynamic shapes.
    
    CRITICAL: The output shape must be queried AFTER setting all input shapes
    and BEFORE executing inference.
    """
    # Step 1: Set input shapes for all input tensors
    # This is required for dynamic shape inference
    context.set_input_shape("asr", asr.shape)
    context.set_input_shape("f0", f0.shape)
    context.set_input_shape("n", n.shape)
    context.set_input_shape("ref", ref.shape)
    
    # Step 2: Validate that all input shapes are valid
    # This returns a list of tensors with invalid shapes (empty list means all valid)
    invalid_shapes = context.infer_shapes()
    if len(invalid_shapes) > 0:
        raise RuntimeError(f"Invalid input shapes detected: {invalid_shapes}")
    
    # Step 3: Prepare input/output buffers
    inputs = []
    outputs = []
    bindings = []
    
    # Map input names to their numpy arrays for easy access
    input_data = {
        "asr": asr,
        "f0": f0,
        "n": n,
        "ref": ref
    }
    
    # Step 4: Allocate memory for all tensors
    for i in range(engine.num_io_tensors):
        tensor_name = engine.get_tensor_name(i)
        dtype = trt.nptype(engine.get_tensor_dtype(tensor_name))
        
        # Check if it's an input or output tensor
        if engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
            # For input tensors, use the actual input shape
            shape = input_data[tensor_name].shape
            size = trt.volume(shape)
            
            # Allocate page-locked host memory and device memory
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            # Copy input data to host memory
            np.copyto(host_mem, input_data[tensor_name].ravel())
            
            inputs.append(HostDeviceMem(host_mem, device_mem))
            bindings.append(int(device_mem))
        else:
            # CRITICAL FIX: For output tensors, query the shape AFTER setting input shapes
            # This is where the original code failed - it used a placeholder shape (1,)
            shape = context.get_tensor_shape(tensor_name)
            size = trt.volume(shape)
            
            print(f"Output tensor '{tensor_name}' dynamic shape: {shape}")
            
            # Allocate page-locked host memory and device memory with correct size
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            outputs.append(HostDeviceMem(host_mem, device_mem))
            bindings.append(int(device_mem))
    
    # Step 5: Transfer input data from host to device
    for i in range(len(inputs)):
        cuda.memcpy_htod_async(inputs[i].device, inputs[i].host, stream)
    
    # Step 6: Set tensor addresses for execution context
    for i in range(engine.num_io_tensors):
        context.set_tensor_address(engine.get_tensor_name(i), bindings[i])
    
    # Step 7: Execute inference
    success = context.execute_async_v3(stream_handle=stream.handle)
    if not success:
        raise RuntimeError("Inference execution failed")
    
    # Step 8: Transfer output data from device to host
    for i in range(len(outputs)):
        cuda.memcpy_dtoh_async(outputs[i].host, outputs[i].device, stream)
    
    # Step 9: Synchronize the stream to ensure all operations are complete
    stream.synchronize()
    
    # Step 10: Reshape output to correct shape and clean up
    output_shape = context.get_tensor_shape(engine.get_tensor_name(engine.num_io_tensors - 1))
    output_data = outputs[0].host.reshape(output_shape)
    
    # Clean up device memory
    for input_mem in inputs:
        input_mem.device.free()
    for output_mem in outputs:
        output_mem.device.free()
    
    return output_data


def main():
    """
    Main function to demonstrate inference with different input shapes
    """
    print("\n" + "=" * 80)
    print("Running inference with optimal shape")
    print("=" * 80)
    
    # Test with optimal shape
    start_time = time.time()
    output = infer(asr, f0, n, ref)
    end_time = time.time()
    
    print(f"Time taken: {(end_time - start_time) * 1000:.2f} ms")
    print(f"Output shape: {output.shape}")
    print(f"Output dtype: {output.dtype}")
    print(f"Output min/max: {output.min():.4f} / {output.max():.4f}")
    
    # Test with different shape (smaller)
    print("\n" + "=" * 80)
    print("Running inference with smaller shape")
    print("=" * 80)
    
    small_time_dim = 35
    asr_small = torch.randn(1, hidden_dim, small_time_dim).numpy()
    f0_small = torch.randn(1, small_time_dim * 2).numpy()
    n_small = torch.randn(1, small_time_dim * 2).numpy()
    ref_small = torch.randn(1, style_dim).numpy()
    
    start_time = time.time()
    output_small = infer(asr_small, f0_small, n_small, ref_small)
    end_time = time.time()
    
    print(f"Time taken: {(end_time - start_time) * 1000:.2f} ms")
    print(f"Output shape: {output_small.shape}")
    print(f"Output dtype: {output_small.dtype}")
    
    # Test with different shape (larger)
    print("\n" + "=" * 80)
    print("Running inference with larger shape")
    print("=" * 80)
    
    large_time_dim = 100
    asr_large = torch.randn(1, hidden_dim, large_time_dim).numpy()
    f0_large = torch.randn(1, large_time_dim * 2).numpy()
    n_large = torch.randn(1, large_time_dim * 2).numpy()
    ref_large = torch.randn(1, style_dim).numpy()
    
    start_time = time.time()
    output_large = infer(asr_large, f0_large, n_large, ref_large)
    end_time = time.time()
    
    print(f"Time taken: {(end_time - start_time) * 1000:.2f} ms")
    print(f"Output shape: {output_large.shape}")
    print(f"Output dtype: {output_large.dtype}")
    
    print("\n" + "=" * 80)
    print("All inference tests completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()
