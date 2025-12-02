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
Build TensorRT engine for TTS model with HiFi-GAN vocoder with dynamic shapes.
This script demonstrates proper configuration for dynamic input/output shapes.
"""

import tensorrt as trt
import numpy as np
import argparse
import sys


def build_engine(onnx_file_path, engine_file_path, min_shape, opt_shape, max_shape):
    """
    Build TensorRT engine from ONNX model with dynamic shape support.
    
    Args:
        onnx_file_path: Path to ONNX model file
        engine_file_path: Path to save the TensorRT engine
        min_shape: Dictionary of minimum shapes for each input
        opt_shape: Dictionary of optimal shapes for each input
        max_shape: Dictionary of maximum shapes for each input
    
    Returns:
        Serialized engine bytes if successful, None otherwise
    """
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    
    # Enable explicit batch mode (required for dynamic shapes)
    EXPLICIT_BATCH = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(EXPLICIT_BATCH)
    parser = trt.OnnxParser(network, logger)

    # Parse ONNX model
    print(f"Parsing ONNX file: {onnx_file_path}")
    success = parser.parse_from_file(onnx_file_path)
    
    if not success:
        print("ERROR: Failed to parse ONNX file")
        for idx in range(parser.num_errors):
            print(f"  Error {idx}: {parser.get_error(idx)}")
        return None
    
    print(f"Successfully parsed ONNX file with {network.num_inputs} inputs and {network.num_outputs} outputs")
    
    # Print input/output information
    print("\nNetwork Inputs:")
    for i in range(network.num_inputs):
        input_tensor = network.get_input(i)
        print(f"  {i}: {input_tensor.name} - shape: {input_tensor.shape}, dtype: {input_tensor.dtype}")
    
    print("\nNetwork Outputs:")
    for i in range(network.num_outputs):
        output_tensor = network.get_output(i)
        print(f"  {i}: {output_tensor.name} - shape: {output_tensor.shape}, dtype: {output_tensor.dtype}")
    
    # Create builder configuration
    config = builder.create_builder_config()
    
    # Set memory pool limit (increase if needed for larger models)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)  # 2 GiB
    
    # Create optimization profile for dynamic shapes
    profile = builder.create_optimization_profile()
    
    # Set shape ranges for each input
    print("\nConfiguring dynamic shapes:")
    for input_name in min_shape.keys():
        print(f"  {input_name}:")
        print(f"    min: {min_shape[input_name]}")
        print(f"    opt: {opt_shape[input_name]}")
        print(f"    max: {max_shape[input_name]}")
        profile.set_shape(input_name, min_shape[input_name], opt_shape[input_name], max_shape[input_name])
    
    # Add the optimization profile to the config
    config.add_optimization_profile(profile)
    
    # Set default device type to GPU
    config.default_device_type = trt.DeviceType.GPU
    
    # Enable FP16 mode if supported (optional, for better performance)
    # Uncomment the following line if your GPU supports FP16
    # if builder.platform_has_fast_fp16:
    #     config.set_flag(trt.BuilderFlag.FP16)
    #     print("FP16 mode enabled")
    
    # Build serialized network
    print("\nBuilding TensorRT engine... This may take a few minutes.")
    serialized_engine = builder.build_serialized_network(network, config)

    if serialized_engine is None:
        print("ERROR: Failed to build engine")
        return None

    # Save engine to file
    print(f"Saving engine to: {engine_file_path}")
    with open(engine_file_path, "wb") as f:
        f.write(serialized_engine)
    
    print(f"Successfully built and saved engine ({len(serialized_engine)} bytes)")
    return serialized_engine


def main():
    parser = argparse.ArgumentParser(description="Build TensorRT engine for TTS model with dynamic shapes")
    parser.add_argument("--onnx", type=str, default="new_decoder.onnx",
                        help="Path to ONNX model file")
    parser.add_argument("--engine", type=str, default="tts_decoder.engine",
                        help="Path to save TensorRT engine file")
    parser.add_argument("--hidden-dim", type=int, default=512,
                        help="Hidden dimension size")
    parser.add_argument("--style-dim", type=int, default=128,
                        help="Style dimension size")
    parser.add_argument("--min-time", type=int, default=28,
                        help="Minimum time dimension")
    parser.add_argument("--opt-time", type=int, default=56,
                        help="Optimal time dimension")
    parser.add_argument("--max-time", type=int, default=1106,
                        help="Maximum time dimension")
    
    args = parser.parse_args()
    
    # Define shapes based on arguments
    hidden_dim = args.hidden_dim
    style_dim = args.style_dim
    min_time_dim = args.min_time
    opt_time_dim = args.opt_time
    max_time_dim = args.max_time
    
    # Define dynamic shape ranges
    # Note: For TTS models, the time dimension varies with input length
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
    engine = build_engine(args.onnx, args.engine, min_shape, opt_shape, max_shape)
    
    if engine is None:
        print("\nFailed to build engine. Please check the error messages above.")
        sys.exit(1)
    else:
        print("\nEngine built successfully!")
        print(f"You can now use '{args.engine}' for inference.")


if __name__ == "__main__":
    main()
