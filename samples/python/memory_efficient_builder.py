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

"""
Memory-Efficient TensorRT Engine Builder

This module provides utilities for building TensorRT engines in memory-constrained
environments, with automatic cleanup and retry mechanisms to prevent OOM errors.

Addresses GitHub Issue #4582: OOM errors on NVIDIA T4 GPUs during engine build.
"""

import gc
import logging
import os
import sys
import time
from contextlib import contextmanager
from typing import Optional, Callable, Dict, Any

import tensorrt as trt

# Try to import CUDA-related modules for memory management
try:
    import pycuda.driver as cuda
    import pycuda.autoinit
    PYCUDA_AVAILABLE = True
except ImportError:
    PYCUDA_AVAILABLE = False
    logging.warning("PyCUDA not available. Some memory management features will be limited.")

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("MemoryEfficientBuilder")


class GPUMemoryMonitor:
    """Monitor and log GPU memory usage."""
    
    def __init__(self, device_id: int = 0):
        self.device_id = device_id
        
    def get_memory_info(self) -> Dict[str, float]:
        """Get current GPU memory usage in MB."""
        if PYCUDA_AVAILABLE:
            try:
                free, total = cuda.mem_get_info()
                return {
                    "free_mb": free / (1024 ** 2),
                    "total_mb": total / (1024 ** 2),
                    "used_mb": (total - free) / (1024 ** 2),
                    "used_percent": ((total - free) / total) * 100
                }
            except Exception as e:
                logger.warning(f"Failed to get GPU memory info: {e}")
        return {"free_mb": 0, "total_mb": 0, "used_mb": 0, "used_percent": 0}
    
    def log_memory_usage(self, prefix: str = ""):
        """Log current GPU memory usage."""
        mem_info = self.get_memory_info()
        logger.info(
            f"{prefix}GPU Memory: {mem_info['used_mb']:.1f}MB / {mem_info['total_mb']:.1f}MB "
            f"({mem_info['used_percent']:.1f}% used, {mem_info['free_mb']:.1f}MB free)"
        )


def cleanup_gpu_memory(aggressive: bool = False):
    """
    Clean up GPU memory to prevent fragmentation and OOM errors.
    
    Args:
        aggressive: If True, perform more aggressive cleanup including CUDA context reset.
    """
    logger.debug("Cleaning up GPU memory...")
    
    # Python garbage collection
    gc.collect()
    
    # PyTorch cache cleanup
    if TORCH_AVAILABLE:
        try:
            torch.cuda.empty_cache()
            if aggressive:
                torch.cuda.synchronize()
            logger.debug("PyTorch CUDA cache cleared")
        except Exception as e:
            logger.debug(f"PyTorch cleanup failed: {e}")
    
    # PyCUDA cleanup
    if PYCUDA_AVAILABLE and aggressive:
        try:
            cuda.Context.synchronize()
            logger.debug("CUDA context synchronized")
        except Exception as e:
            logger.debug(f"CUDA synchronization failed: {e}")
    
    # Give the system a moment to release memory
    time.sleep(0.1)


@contextmanager
def memory_efficient_context(cleanup_on_exit: bool = True, aggressive_cleanup: bool = False):
    """
    Context manager for memory-efficient operations.
    
    Args:
        cleanup_on_exit: Whether to cleanup memory on exit
        aggressive_cleanup: Whether to perform aggressive cleanup
        
    Usage:
        with memory_efficient_context():
            # Your TensorRT operations here
            pass
    """
    monitor = GPUMemoryMonitor()
    monitor.log_memory_usage("Before operation - ")
    
    try:
        yield
    finally:
        if cleanup_on_exit:
            cleanup_gpu_memory(aggressive=aggressive_cleanup)
            monitor.log_memory_usage("After cleanup - ")


class MemoryEfficientEngineBuilder:
    """
    Memory-efficient TensorRT engine builder with automatic retry and cleanup.
    
    This class addresses OOM issues on memory-constrained GPUs like NVIDIA T4
    by implementing proper memory management and retry mechanisms.
    """
    
    # Memory limits for different GPU types (in GB)
    GPU_MEMORY_LIMITS = {
        "T4": 2.0,      # NVIDIA T4 (15GB total, use 2GB workspace)
        "V100": 4.0,    # NVIDIA V100 (16/32GB)
        "A100": 8.0,    # NVIDIA A100 (40/80GB)
        "default": 2.0  # Conservative default
    }
    
    def __init__(
        self,
        logger_severity: trt.Logger.Severity = trt.Logger.INFO,
        workspace_gb: Optional[float] = None,
        max_retries: int = 3,
        enable_timing_cache: bool = True,
        timing_cache_path: str = "./timing.cache"
    ):
        """
        Initialize the memory-efficient engine builder.
        
        Args:
            logger_severity: TensorRT logger severity level
            workspace_gb: Workspace size in GB (None for auto-detection)
            max_retries: Maximum number of retry attempts on OOM
            enable_timing_cache: Whether to use timing cache
            timing_cache_path: Path to timing cache file
        """
        self.trt_logger = trt.Logger(logger_severity)
        self.workspace_gb = workspace_gb
        self.max_retries = max_retries
        self.enable_timing_cache = enable_timing_cache
        self.timing_cache_path = timing_cache_path
        self.memory_monitor = GPUMemoryMonitor()
        
        # Initialize TensorRT plugins
        trt.init_libnvinfer_plugins(self.trt_logger, namespace="")
        
        logger.info(f"MemoryEfficientEngineBuilder initialized with workspace={workspace_gb}GB, "
                   f"max_retries={max_retries}")
    
    def _get_workspace_size(self, attempt: int = 0) -> int:
        """
        Get workspace size in bytes, reducing on retry attempts.
        
        Args:
            attempt: Current retry attempt number
            
        Returns:
            Workspace size in bytes
        """
        if self.workspace_gb is not None:
            base_size_gb = self.workspace_gb
        else:
            # Auto-detect based on available memory
            mem_info = self.memory_monitor.get_memory_info()
            if mem_info["total_mb"] > 0:
                total_gb = mem_info["total_mb"] / 1024
                if total_gb <= 16:
                    base_size_gb = self.GPU_MEMORY_LIMITS["T4"]
                elif total_gb <= 32:
                    base_size_gb = self.GPU_MEMORY_LIMITS["V100"]
                else:
                    base_size_gb = self.GPU_MEMORY_LIMITS["A100"]
            else:
                base_size_gb = self.GPU_MEMORY_LIMITS["default"]
        
        # Reduce workspace size on retry attempts
        reduction_factor = 0.7 ** attempt  # 70% of previous size on each retry
        adjusted_size_gb = base_size_gb * reduction_factor
        
        # Minimum 512MB workspace
        adjusted_size_gb = max(adjusted_size_gb, 0.5)
        
        size_bytes = int(adjusted_size_gb * (1 << 30))
        logger.info(f"Using workspace size: {adjusted_size_gb:.2f}GB ({size_bytes} bytes)")
        
        return size_bytes
    
    def _configure_builder_config(
        self,
        config: trt.IBuilderConfig,
        attempt: int = 0,
        **kwargs
    ) -> None:
        """
        Configure builder config with memory-efficient settings.
        
        Args:
            config: TensorRT builder config
            attempt: Current retry attempt number
            **kwargs: Additional configuration options
        """
        # Set workspace memory limit
        workspace_size = self._get_workspace_size(attempt)
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_size)
        
        # Configure timing cache
        if self.enable_timing_cache and os.path.exists(self.timing_cache_path):
            try:
                with open(self.timing_cache_path, "rb") as f:
                    cache_data = f.read()
                timing_cache = config.create_timing_cache(cache_data)
                config.set_timing_cache(timing_cache, ignore_mismatch=True)
                logger.info(f"Loaded timing cache from {self.timing_cache_path}")
            except Exception as e:
                logger.warning(f"Failed to load timing cache: {e}")
        
        # Apply additional flags for memory efficiency
        if kwargs.get("fp16", False):
            config.set_flag(trt.BuilderFlag.FP16)
            logger.info("FP16 mode enabled")
        
        if kwargs.get("int8", False):
            config.set_flag(trt.BuilderFlag.INT8)
            logger.info("INT8 mode enabled")
        
        # Disable cuDNN tactics for faster builds (optional)
        if kwargs.get("disable_cudnn", False):
            tactic_sources = config.get_tactic_sources()
            tactic_sources &= ~(1 << int(trt.TacticSource.CUDNN))
            config.set_tactic_sources(tactic_sources)
            logger.info("cuDNN tactics disabled")
        
        # Set profiling verbosity
        if kwargs.get("verbose", False):
            config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    
    def _save_timing_cache(self, config: trt.IBuilderConfig) -> None:
        """Save timing cache to file."""
        if self.enable_timing_cache:
            try:
                timing_cache = config.get_timing_cache()
                with open(self.timing_cache_path, "wb") as f:
                    f.write(memoryview(timing_cache.serialize()))
                logger.info(f"Saved timing cache to {self.timing_cache_path}")
            except Exception as e:
                logger.warning(f"Failed to save timing cache: {e}")
    
    def build_engine_from_onnx(
        self,
        onnx_path: str,
        engine_path: Optional[str] = None,
        **kwargs
    ) -> Optional[trt.ICudaEngine]:
        """
        Build TensorRT engine from ONNX model with memory-efficient settings.
        
        Args:
            onnx_path: Path to ONNX model file
            engine_path: Path to save serialized engine (optional)
            **kwargs: Additional configuration options (fp16, int8, verbose, etc.)
            
        Returns:
            Built TensorRT engine or None on failure
        """
        logger.info(f"Building engine from ONNX: {onnx_path}")
        self.memory_monitor.log_memory_usage("Initial - ")
        
        for attempt in range(self.max_retries):
            try:
                with memory_efficient_context(cleanup_on_exit=True, aggressive_cleanup=(attempt > 0)):
                    engine = self._build_engine_attempt(onnx_path, attempt, **kwargs)
                    
                    if engine is not None:
                        logger.info(f"Engine built successfully on attempt {attempt + 1}")
                        
                        # Save engine if path provided
                        if engine_path:
                            self._save_engine(engine, engine_path)
                        
                        return engine
                    
            except RuntimeError as e:
                error_msg = str(e).lower()
                if "out of memory" in error_msg or "oom" in error_msg or "memory" in error_msg:
                    logger.warning(f"OOM error on attempt {attempt + 1}/{self.max_retries}: {e}")
                    
                    if attempt < self.max_retries - 1:
                        logger.info("Performing aggressive memory cleanup and retrying...")
                        cleanup_gpu_memory(aggressive=True)
                        time.sleep(1)  # Give system time to release memory
                        continue
                    else:
                        logger.error("Max retries reached. Engine build failed.")
                        raise
                else:
                    # Non-OOM error, don't retry
                    logger.error(f"Engine build failed with non-OOM error: {e}")
                    raise
            
            except Exception as e:
                logger.error(f"Unexpected error during engine build: {e}")
                raise
        
        return None
    
    def _build_engine_attempt(
        self,
        onnx_path: str,
        attempt: int,
        **kwargs
    ) -> Optional[trt.ICudaEngine]:
        """
        Single attempt to build engine.
        
        Args:
            onnx_path: Path to ONNX model
            attempt: Current attempt number
            **kwargs: Configuration options
            
        Returns:
            Built engine or None
        """
        builder = trt.Builder(self.trt_logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, self.trt_logger)
        config = builder.create_builder_config()
        
        try:
            # Configure builder
            self._configure_builder_config(config, attempt, **kwargs)
            
            # Parse ONNX model
            logger.info(f"Parsing ONNX model: {onnx_path}")
            with open(onnx_path, "rb") as f:
                if not parser.parse(f.read()):
                    logger.error("Failed to parse ONNX model")
                    for error_idx in range(parser.num_errors):
                        logger.error(f"  Error {error_idx}: {parser.get_error(error_idx)}")
                    return None
            
            logger.info(f"Network has {network.num_inputs} inputs and {network.num_outputs} outputs")
            
            # Build engine
            logger.info("Building TensorRT engine...")
            self.memory_monitor.log_memory_usage("Before build - ")
            
            serialized_engine = builder.build_serialized_network(network, config)
            
            if serialized_engine is None:
                logger.error("Failed to build engine")
                return None
            
            self.memory_monitor.log_memory_usage("After build - ")
            
            # Save timing cache
            self._save_timing_cache(config)
            
            # Deserialize engine
            runtime = trt.Runtime(self.trt_logger)
            engine = runtime.deserialize_cuda_engine(serialized_engine)
            
            return engine
            
        finally:
            # Explicit cleanup
            del parser
            del network
            del config
            del builder
            gc.collect()
    
    def _save_engine(self, engine: trt.ICudaEngine, engine_path: str) -> None:
        """
        Save serialized engine to file.
        
        Args:
            engine: TensorRT engine
            engine_path: Path to save engine
        """
        try:
            os.makedirs(os.path.dirname(engine_path) or ".", exist_ok=True)
            with open(engine_path, "wb") as f:
                f.write(engine.serialize())
            logger.info(f"Engine saved to {engine_path}")
        except Exception as e:
            logger.error(f"Failed to save engine: {e}")
            raise


def build_engine_safe(
    onnx_path: str,
    engine_path: Optional[str] = None,
    workspace_gb: float = 2.0,
    fp16: bool = False,
    int8: bool = False,
    verbose: bool = False
) -> Optional[trt.ICudaEngine]:
    """
    Convenience function to build TensorRT engine with safe memory settings.
    
    Args:
        onnx_path: Path to ONNX model
        engine_path: Path to save engine (optional)
        workspace_gb: Workspace size in GB
        fp16: Enable FP16 precision
        int8: Enable INT8 precision
        verbose: Enable verbose logging
        
    Returns:
        Built TensorRT engine or None on failure
        
    Example:
        >>> engine = build_engine_safe("model.onnx", "model.engine", workspace_gb=2.0, fp16=True)
    """
    builder = MemoryEfficientEngineBuilder(
        workspace_gb=workspace_gb,
        max_retries=3
    )
    
    return builder.build_engine_from_onnx(
        onnx_path=onnx_path,
        engine_path=engine_path,
        fp16=fp16,
        int8=int8,
        verbose=verbose
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Memory-efficient TensorRT engine builder")
    parser.add_argument("--onnx", required=True, help="Path to ONNX model")
    parser.add_argument("--engine", help="Path to save TensorRT engine")
    parser.add_argument("--workspace", type=float, default=2.0, help="Workspace size in GB")
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 precision")
    parser.add_argument("--int8", action="store_true", help="Enable INT8 precision")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    parser.add_argument("--max-retries", type=int, default=3, help="Maximum retry attempts")
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    builder = MemoryEfficientEngineBuilder(
        workspace_gb=args.workspace,
        max_retries=args.max_retries
    )
    
    engine = builder.build_engine_from_onnx(
        onnx_path=args.onnx,
        engine_path=args.engine,
        fp16=args.fp16,
        int8=args.int8,
        verbose=args.verbose
    )
    
    if engine:
        logger.info("Engine build completed successfully!")
        sys.exit(0)
    else:
        logger.error("Engine build failed!")
        sys.exit(1)
