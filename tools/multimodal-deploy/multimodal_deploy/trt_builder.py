#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import os
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
import tensorrt as trt
from .utils import Logger, format_bytes


class TRTBuilder:
    """
    Build TensorRT engines from ONNX models with optimization profiles.
    """
    
    def __init__(self, logger: Optional[Logger] = None):
        """
        Initialize TRTBuilder.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or Logger()
        self.trt_logger = trt.Logger(trt.Logger.INFO)
    
    def build_engine(
        self,
        onnx_path: str,
        engine_path: str,
        precision: str = "fp16",
        max_workspace_size: int = 4 * (1 << 30),  # 4GB
        optimization_profiles: Optional[List[Dict[str, Tuple]]] = None,
        enable_tactics: bool = True,
        enable_preview_features: bool = False
    ) -> str:
        """
        Build TensorRT engine from ONNX model.
        
        Args:
            onnx_path: Path to ONNX model
            engine_path: Path to save TensorRT engine
            precision: Precision mode ('fp32', 'fp16', 'int8')
            max_workspace_size: Maximum workspace size in bytes
            optimization_profiles: List of optimization profile dictionaries
            enable_tactics: Whether to enable tactic selection
            enable_preview_features: Whether to enable preview features
            
        Returns:
            Path to built engine
        """
        self.logger.info(f"Building TensorRT engine from {onnx_path}")
        self.logger.info(f"Precision: {precision}, Workspace: {format_bytes(max_workspace_size)}")
        
        # Ensure output directory exists
        output_file = Path(engine_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            # Create builder and network
            builder = trt.Builder(self.trt_logger)
            network = builder.create_network(
                1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
            )
            parser = trt.OnnxParser(network, self.trt_logger)
            
            # Parse ONNX model
            self.logger.info("Parsing ONNX model...")
            with open(onnx_path, 'rb') as f:
                if not parser.parse(f.read()):
                    for error_idx in range(parser.num_errors):
                        error = parser.get_error(error_idx)
                        self.logger.error(f"ONNX parsing error: {error}")
                    raise RuntimeError("Failed to parse ONNX model")
            
            self.logger.success("ONNX model parsed successfully")
            
            # Create builder config
            config = builder.create_builder_config()
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, max_workspace_size)
            
            # Set precision
            if precision == "fp16":
                if builder.platform_has_fast_fp16:
                    config.set_flag(trt.BuilderFlag.FP16)
                    self.logger.info("FP16 mode enabled")
                else:
                    self.logger.warning("FP16 not supported on this platform, using FP32")
            elif precision == "int8":
                if builder.platform_has_fast_int8:
                    config.set_flag(trt.BuilderFlag.INT8)
                    self.logger.info("INT8 mode enabled")
                    # Note: INT8 calibration would be needed for full INT8 support
                    self.logger.warning("INT8 calibration not implemented, using default quantization")
                else:
                    self.logger.warning("INT8 not supported on this platform, using FP32")
            
            # Enable tactics
            if not enable_tactics:
                config.set_flag(trt.BuilderFlag.DISABLE_TIMING_CACHE)
            
            # Add optimization profiles for dynamic shapes
            if optimization_profiles:
                self.logger.info(f"Adding {len(optimization_profiles)} optimization profile(s)")
                for profile_idx, profile_dict in enumerate(optimization_profiles):
                    profile = builder.create_optimization_profile()
                    
                    for input_name, shapes in profile_dict.items():
                        min_shape, opt_shape, max_shape = shapes
                        profile.set_shape(input_name, min_shape, opt_shape, max_shape)
                        self.logger.info(
                            f"Profile {profile_idx} - {input_name}: "
                            f"min={min_shape}, opt={opt_shape}, max={max_shape}"
                        )
                    
                    config.add_optimization_profile(profile)
            
            # Build engine
            self.logger.info("Building TensorRT engine (this may take several minutes)...")
            serialized_engine = builder.build_serialized_network(network, config)
            
            if serialized_engine is None:
                raise RuntimeError("Failed to build TensorRT engine")
            
            # Save engine
            with open(engine_path, 'wb') as f:
                f.write(serialized_engine)
            
            engine_size = Path(engine_path).stat().st_size
            self.logger.success(f"Engine built successfully: {engine_path} ({format_bytes(engine_size)})")
            
            return engine_path
            
        except Exception as e:
            self.logger.error(f"Failed to build TensorRT engine: {e}")
            raise
    
    def load_engine(self, engine_path: str) -> trt.ICudaEngine:
        """
        Load TensorRT engine from file.
        
        Args:
            engine_path: Path to engine file
            
        Returns:
            TensorRT engine
        """
        self.logger.info(f"Loading TensorRT engine from {engine_path}")
        
        try:
            runtime = trt.Runtime(self.trt_logger)
            
            with open(engine_path, 'rb') as f:
                engine = runtime.deserialize_cuda_engine(f.read())
            
            if engine is None:
                raise RuntimeError("Failed to load engine")
            
            self.logger.success("Engine loaded successfully")
            return engine
            
        except Exception as e:
            self.logger.error(f"Failed to load engine: {e}")
            raise
    
    def get_engine_info(self, engine_path: str) -> Dict[str, Any]:
        """
        Get information about TensorRT engine.
        
        Args:
            engine_path: Path to engine file
            
        Returns:
            Dictionary containing engine information
        """
        try:
            engine = self.load_engine(engine_path)
            
            # Get binding information
            bindings = []
            for i in range(engine.num_io_tensors):
                name = engine.get_tensor_name(i)
                shape = engine.get_tensor_shape(name)
                dtype = engine.get_tensor_dtype(name)
                mode = engine.get_tensor_mode(name)
                
                bindings.append({
                    "name": name,
                    "shape": list(shape),
                    "dtype": str(dtype),
                    "mode": str(mode)
                })
            
            info = {
                "num_bindings": engine.num_io_tensors,
                "max_batch_size": engine.max_batch_size,
                "device_memory_size": engine.device_memory_size,
                "bindings": bindings,
                "num_optimization_profiles": engine.num_optimization_profiles,
            }
            
            return info
            
        except Exception as e:
            self.logger.error(f"Failed to get engine info: {e}")
            raise
    
    def create_optimization_profile(
        self,
        input_shapes: Dict[str, Dict[str, Tuple]],
        batch_sizes: Optional[Tuple[int, int, int]] = None
    ) -> List[Dict[str, Tuple]]:
        """
        Create optimization profiles for dynamic shapes.
        
        Args:
            input_shapes: Dictionary mapping input names to shape dictionaries
                         e.g., {"input_ids": {"shape": (1, 512), "dynamic_axes": [0, 1]}}
            batch_sizes: Tuple of (min_batch, opt_batch, max_batch)
            
        Returns:
            List of optimization profile dictionaries
        """
        if batch_sizes is None:
            batch_sizes = (1, 4, 16)
        
        min_batch, opt_batch, max_batch = batch_sizes
        
        profiles = []
        profile = {}
        
        for input_name, shape_info in input_shapes.items():
            base_shape = shape_info["shape"]
            dynamic_axes = shape_info.get("dynamic_axes", [0])
            
            # Create min, opt, max shapes
            min_shape = list(base_shape)
            opt_shape = list(base_shape)
            max_shape = list(base_shape)
            
            for axis in dynamic_axes:
                if axis == 0:  # Batch axis
                    min_shape[axis] = min_batch
                    opt_shape[axis] = opt_batch
                    max_shape[axis] = max_batch
                else:  # Other dynamic axes (e.g., sequence length)
                    min_shape[axis] = min(base_shape[axis], 128)
                    opt_shape[axis] = base_shape[axis]
                    max_shape[axis] = max(base_shape[axis], 2048)
            
            profile[input_name] = (tuple(min_shape), tuple(opt_shape), tuple(max_shape))
        
        profiles.append(profile)
        return profiles
    
    def validate_engine(self, engine_path: str, onnx_path: Optional[str] = None) -> bool:
        """
        Validate TensorRT engine.
        
        Args:
            engine_path: Path to engine file
            onnx_path: Optional path to original ONNX model for comparison
            
        Returns:
            True if engine is valid
        """
        self.logger.info("Validating TensorRT engine...")
        
        try:
            engine = self.load_engine(engine_path)
            
            # Basic validation
            if engine.num_io_tensors == 0:
                self.logger.error("Engine has no bindings")
                return False
            
            # Check if engine can create execution context
            context = engine.create_execution_context()
            if context is None:
                self.logger.error("Failed to create execution context")
                return False
            
            self.logger.success("Engine validation passed")
            return True
            
        except Exception as e:
            self.logger.error(f"Engine validation failed: {e}")
            return False
    
    def benchmark_engine(
        self,
        engine_path: str,
        num_iterations: int = 100,
        warmup_iterations: int = 10
    ) -> Dict[str, float]:
        """
        Benchmark TensorRT engine performance.
        
        Args:
            engine_path: Path to engine file
            num_iterations: Number of inference iterations
            warmup_iterations: Number of warmup iterations
            
        Returns:
            Dictionary containing benchmark results
        """
        import time
        import numpy as np
        
        self.logger.info(f"Benchmarking engine with {num_iterations} iterations...")
        
        try:
            import pycuda.driver as cuda
            import pycuda.autoinit
            
            engine = self.load_engine(engine_path)
            context = engine.create_execution_context()
            
            # Allocate buffers
            bindings = []
            for i in range(engine.num_io_tensors):
                name = engine.get_tensor_name(i)
                shape = context.get_tensor_shape(name)
                dtype = trt.nptype(engine.get_tensor_dtype(name))
                
                # Allocate memory
                size = trt.volume(shape)
                host_mem = cuda.pagelocked_empty(size, dtype)
                device_mem = cuda.mem_alloc(host_mem.nbytes)
                bindings.append(int(device_mem))
            
            # Warmup
            for _ in range(warmup_iterations):
                context.execute_v2(bindings)
            
            # Benchmark
            times = []
            for _ in range(num_iterations):
                start = time.perf_counter()
                context.execute_v2(bindings)
                cuda.Context.synchronize()
                end = time.perf_counter()
                times.append((end - start) * 1000)  # Convert to ms
            
            results = {
                "mean_latency_ms": np.mean(times),
                "std_latency_ms": np.std(times),
                "min_latency_ms": np.min(times),
                "max_latency_ms": np.max(times),
                "throughput_fps": 1000.0 / np.mean(times),
            }
            
            self.logger.success(
                f"Benchmark complete: {results['mean_latency_ms']:.2f}ms "
                f"({results['throughput_fps']:.2f} FPS)"
            )
            
            return results
            
        except ImportError:
            self.logger.warning("pycuda not available, skipping benchmark")
            return {}
        except Exception as e:
            self.logger.error(f"Benchmark failed: {e}")
            return {}
