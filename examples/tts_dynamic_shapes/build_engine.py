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
Build TensorRT engine from ONNX model with dynamic shape support.

This script demonstrates best practices for building TensorRT engines
with dynamic input/output shapes for TTS models with HiFi-GAN vocoder.
"""

import tensorrt as trt
import numpy as np
import argparse
import sys


def build_engine(onnx_file_path, engine_file_path, min_shape, opt_shape, max_shape,
                fp16_mode=False, int8_mode=False, max_workspace_size=1<<30):
    """
    Build TensorRT engine from ONNX model with dynamic shapes.
    
    Args:
        onnx_file_path: Path to ONNX model file
        engine_file_path: Path to save the TensorRT engine
        min_shape: Dictionary of minimum shapes for each input
        opt_shape: Dictionary of optimal shapes for each input
        max_shape: Dictionary of maximum shapes for each input
        fp16_mode: Enable FP16 precision mode
        int8_mode: Enable INT8 precision mode
        max_workspace_size: Maximum workspace size in bytes
        
    Returns:
        Serialized engine bytes
    """
    # Create logger
    logger = trt.Logger(trt.Logger.INFO)
    
    # Create builder
    builder = trt.Builder(logger)
    
    # Create network with explicit batch flag
    EXPLICIT_BATCH = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(EXPLICIT_BATCH)
    
    # Create ONNX parser
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    print(f"Parsing ONNX model: {onnx_file_path}")
    success = parser.parse_from_file(onnx_file_path)
    
    if not success:
        print("ERROR: Failed to parse ONNX model")
        for idx in range(parser.num_errors):
            print(f"  Error {idx}: {parser.get_error(idx)}")
        return None
    
    print(f"Successfully parsed ONNX model with {network.num_layers} layers")
    
    # Print network inputs and outputs
    print("\nNetwork Inputs:")
    for i in range(network.num_inputs):
        input_tensor = network.get_input(i)
        print(f"  {input_tensor.name}: {input_tensor.shape}")
    
    print("\nNetwork Outputs:")
    for i in range(network.num_outputs):
        output_tensor = network.get_output(i)
        print(f"  {output_tensor.name}: {output_tensor.shape}")
    
    # Create builder configuration
    config = builder.create_builder_config()
    
    # Set memory pool limit (workspace size)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, max_workspace_size)
    print(f"\nWorkspace size: {max_workspace_size / (1<<20):.2f} MB")
    
    # Enable FP16 mode if requested
    if fp16_mode and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("FP16 mode enabled")
    elif fp16_mode:
        print("WARNING: FP16 mode requested but not supported on this platform")
    
    # Enable INT8 mode if requested
    if int8_mode and builder.platform_has_fast_int8:
        config.set_flag(trt.BuilderFlag.INT8)
        print("INT8 mode enabled")
        # Note: INT8 calibration would be needed for production use
    elif int8_mode:
        print("WARNING: INT8 mode requested but not supported on this platform")
    
    # Create optimization profile for dynamic shapes
    profile = builder.create_optimization_profile()
    
    print("\nSetting dynamic shape profiles:")
    for input_name in min_shape.keys():
        min_s = min_shape[input_name]
        opt_s = opt_shape[input_name]
        max_s = max_shape[input_name]
        
        print(f"  {input_name}:")
        print(f"    Min: {min_s}")
        print(f"    Opt: {opt_s}")
        print(f"    Max: {max_s}")
        
        # Validate shapes
        if not (len(min_s) == len(opt_s) == len(max_s)):
            raise ValueError(f"Shape dimensions must match for {input_name}")
        
        for i in range(len(min_s)):
            if not (min_s[i] <= opt_s[i] <= max_s[i]):
                raise ValueError(f"Invalid shape range for {input_name} at dimension {i}: "
                               f"min={min_s[i]}, opt={opt_s[i]}, max={max_s[i]}")
        
        profile.set_shape(input_name, min_s, opt_s, max_s)
    
    # Add optimization profile to config
    config.add_optimization_profile(profile)
    
    # Set device type
    config.default_device_type = trt.DeviceType.GPU
    
    # Build serialized network
    print("\nBuilding TensorRT engine... This may take a few minutes.")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("ERROR: Failed to build TensorRT engine")
        return None
    
    print(f"Successfully built TensorRT engine")
    
    # Save engine to file
    print(f"Saving engine to: {engine_file_path}")
    with open(engine_file_path, "wb") as f:
        f.write(serialized_engine)
    
    print(f"Engine saved successfully ({len(serialized_engine) / (1<<20):.2f} MB)")
    
    return serialized_engine


def inspect_engine(engine_file_path):
    """
    Inspect a TensorRT engine and print its properties.
    
    Args:
        engine_file_path: Path to the TensorRT engine file
    """
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    
    with open(engine_file_path, "rb") as f:
        serialized_engine = f.read()
    
    engine = runtime.deserialize_cuda_engine(serialized_engine)
    
    print("\n" + "=" * 80)
    print("ENGINE INSPECTION")
    print("=" * 80)
    
    print(f"\nNumber of optimization profiles: {engine.num_optimization_profiles}")
    print(f"Number of I/O tensors: {engine.num_io_tensors}")
    
    print("\nTensor Information:")
    print("-" * 80)
    for i in range(engine.num_io_tensors):
        tensor_name = engine.get_tensor_name(i)
        tensor_shape = engine.get_tensor_shape(tensor_name)
        tensor_dtype = engine.get_tensor_dtype(tensor_name)
        tensor_mode = engine.get_tensor_mode(tensor_name)
        
        print(f"\nTensor {i}: {tensor_name}")
        print(f"  Shape: {tensor_shape}")
        print(f"  Dtype: {tensor_dtype}")
        print(f"  Mode: {tensor_mode}")
        
        # Print profile shapes for dynamic dimensions
        if engine.num_optimization_profiles > 0:
            for profile_idx in range(engine.num_optimization_profiles):
                try:
                    profile_shape = engine.get_tensor_profile_shape(tensor_name, profile_idx)
                    print(f"  Profile {profile_idx}:")
                    print(f"    Min: {profile_shape[0]}")
                    print(f"    Opt: {profile_shape[1]}")
                    print(f"    Max: {profile_shape[2]}")
                except:
                    pass
    
    print("\n" + "=" * 80)


def main():
    """
    Main function to build TensorRT engine from ONNX model
    """
    parser = argparse.ArgumentParser(description="Build TensorRT engine with dynamic shapes")
    parser.add_argument("--onnx", type=str, default="new_decoder.onnx",
                       help="Path to ONNX model file")
    parser.add_argument("--engine", type=str, default="sample.engine",
                       help="Path to save TensorRT engine")
    parser.add_argument("--fp16", action="store_true",
                       help="Enable FP16 precision mode")
    parser.add_argument("--int8", action="store_true",
                       help="Enable INT8 precision mode")
    parser.add_argument("--workspace", type=int, default=1024,
                       help="Maximum workspace size in MB (default: 1024)")
    parser.add_argument("--inspect", action="store_true",
                       help="Inspect the built engine")
    
    args = parser.parse_args()
    
    # Define shapes for TTS model with HiFi-GAN vocoder
    hidden_dim, style_dim = 512, 128
    min_time_dim, max_time_dim, opt_time_dim = 28, 1106, 56
    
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
    
    # Build TensorRT engine
    engine = build_engine(
        onnx_file_path=args.onnx,
        engine_file_path=args.engine,
        min_shape=min_shape,
        opt_shape=opt_shape,
        max_shape=max_shape,
        fp16_mode=args.fp16,
        int8_mode=args.int8,
        max_workspace_size=args.workspace * (1 << 20)
    )
    
    if engine is None:
        print("\nFailed to build engine")
        sys.exit(1)
    
    print("\nEngine built successfully!")
    
    # Inspect engine if requested
    if args.inspect:
        inspect_engine(args.engine)


if __name__ == "__main__":
    main()
