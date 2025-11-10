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
OOM-Safe Pipeline Example for TensorRT Engine Building

This example demonstrates how to build multiple TensorRT engines sequentially
in a memory-safe manner, addressing GitHub Issue #4582.

Use Case: Building multiple engines in a pipeline (e.g., AWS g4dn.xlarge with T4 GPU)
where random OOM errors occur approximately 1 in 30 builds.
"""

import argparse
import gc
import logging
import os
import sys
import time
from typing import List, Dict, Optional

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from memory_efficient_builder import (
        MemoryEfficientEngineBuilder,
        GPUMemoryMonitor,
        cleanup_gpu_memory,
        memory_efficient_context
    )
except ImportError:
    print("Error: memory_efficient_builder.py not found in the same directory")
    print("Please ensure memory_efficient_builder.py is in the same directory as this script")
    sys.exit(1)

import tensorrt as trt

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("OOMSafePipeline")


class PipelineStats:
    """Track statistics for pipeline execution."""
    
    def __init__(self):
        self.total_builds = 0
        self.successful_builds = 0
        self.failed_builds = 0
        self.retry_count = 0
        self.total_time = 0.0
        self.build_times = []
    
    def record_build(self, success: bool, build_time: float, retries: int = 0):
        """Record a build attempt."""
        self.total_builds += 1
        if success:
            self.successful_builds += 1
        else:
            self.failed_builds += 1
        self.retry_count += retries
        self.total_time += build_time
        self.build_times.append(build_time)
    
    def print_summary(self):
        """Print pipeline statistics."""
        logger.info("=" * 60)
        logger.info("Pipeline Execution Summary")
        logger.info("=" * 60)
        logger.info(f"Total builds attempted: {self.total_builds}")
        logger.info(f"Successful builds: {self.successful_builds}")
        logger.info(f"Failed builds: {self.failed_builds}")
        logger.info(f"Success rate: {100 * self.successful_builds / max(self.total_builds, 1):.1f}%")
        logger.info(f"Total retries: {self.retry_count}")
        logger.info(f"Total time: {self.total_time:.2f}s")
        if self.build_times:
            logger.info(f"Average build time: {sum(self.build_times) / len(self.build_times):.2f}s")
            logger.info(f"Min build time: {min(self.build_times):.2f}s")
            logger.info(f"Max build time: {max(self.build_times):.2f}s")
        logger.info("=" * 60)


class OOMSafePipeline:
    """
    OOM-safe pipeline for building multiple TensorRT engines.
    
    This class implements best practices for building multiple engines
    sequentially without running into OOM errors.
    """
    
    def __init__(
        self,
        workspace_gb: float = 2.0,
        max_retries: int = 3,
        cleanup_interval: int = 1,
        enable_fp16: bool = True,
        verbose: bool = False
    ):
        """
        Initialize OOM-safe pipeline.
        
        Args:
            workspace_gb: Workspace size in GB (default: 2.0 for T4)
            max_retries: Maximum retry attempts per engine
            cleanup_interval: Number of builds between aggressive cleanup
            enable_fp16: Enable FP16 precision
            verbose: Enable verbose logging
        """
        self.workspace_gb = workspace_gb
        self.max_retries = max_retries
        self.cleanup_interval = cleanup_interval
        self.enable_fp16 = enable_fp16
        self.verbose = verbose
        
        self.memory_monitor = GPUMemoryMonitor()
        self.stats = PipelineStats()
        
        logger.info(f"Initialized OOM-safe pipeline with workspace={workspace_gb}GB")
    
    def build_single_engine(
        self,
        onnx_path: str,
        engine_path: str,
        model_name: str = "model"
    ) -> bool:
        """
        Build a single engine with retry logic.
        
        Args:
            onnx_path: Path to ONNX model
            engine_path: Path to save engine
            model_name: Name for logging
            
        Returns:
            True if successful, False otherwise
        """
        logger.info(f"Building engine for {model_name}: {onnx_path}")
        self.memory_monitor.log_memory_usage(f"[{model_name}] Before build - ")
        
        start_time = time.time()
        retries = 0
        
        try:
            builder = MemoryEfficientEngineBuilder(
                workspace_gb=self.workspace_gb,
                max_retries=self.max_retries
            )
            
            engine = builder.build_engine_from_onnx(
                onnx_path=onnx_path,
                engine_path=engine_path,
                fp16=self.enable_fp16,
                verbose=self.verbose
            )
            
            if engine is not None:
                build_time = time.time() - start_time
                logger.info(f"[{model_name}] Engine built successfully in {build_time:.2f}s")
                self.memory_monitor.log_memory_usage(f"[{model_name}] After build - ")
                self.stats.record_build(True, build_time, retries)
                return True
            else:
                build_time = time.time() - start_time
                logger.error(f"[{model_name}] Engine build failed after {build_time:.2f}s")
                self.stats.record_build(False, build_time, retries)
                return False
                
        except Exception as e:
            build_time = time.time() - start_time
            logger.error(f"[{model_name}] Engine build failed with exception: {e}")
            self.stats.record_build(False, build_time, retries)
            return False
    
    def build_pipeline(
        self,
        model_configs: List[Dict[str, str]],
        output_dir: str = "./engines"
    ) -> bool:
        """
        Build multiple engines in a pipeline.
        
        Args:
            model_configs: List of dicts with 'onnx_path' and 'name' keys
            output_dir: Directory to save engines
            
        Returns:
            True if all engines built successfully
        """
        os.makedirs(output_dir, exist_ok=True)
        
        logger.info(f"Starting pipeline with {len(model_configs)} models")
        self.memory_monitor.log_memory_usage("Pipeline start - ")
        
        all_success = True
        
        for idx, config in enumerate(model_configs):
            onnx_path = config["onnx_path"]
            model_name = config.get("name", f"model_{idx}")
            engine_path = os.path.join(output_dir, f"{model_name}.engine")
            
            logger.info(f"\n{'='*60}")
            logger.info(f"Building engine {idx + 1}/{len(model_configs)}: {model_name}")
            logger.info(f"{'='*60}")
            
            # Build engine
            success = self.build_single_engine(onnx_path, engine_path, model_name)
            
            if not success:
                all_success = False
                logger.error(f"Failed to build engine for {model_name}")
                # Continue with remaining models
            
            # Cleanup between builds
            if (idx + 1) % self.cleanup_interval == 0:
                logger.info("Performing periodic cleanup...")
                cleanup_gpu_memory(aggressive=True)
                time.sleep(0.5)  # Give system time to release memory
            else:
                cleanup_gpu_memory(aggressive=False)
            
            # Small delay between builds
            if idx < len(model_configs) - 1:
                time.sleep(0.2)
        
        logger.info(f"\n{'='*60}")
        logger.info("Pipeline completed")
        self.memory_monitor.log_memory_usage("Pipeline end - ")
        self.stats.print_summary()
        
        return all_success
    
    def stress_test(
        self,
        onnx_path: str,
        num_iterations: int = 30,
        output_dir: str = "./stress_test"
    ) -> Dict[str, any]:
        """
        Stress test by building the same engine multiple times.
        
        This simulates the scenario from GitHub Issue #4582 where
        OOM errors occur randomly (approximately 1 in 30 builds).
        
        Args:
            onnx_path: Path to ONNX model
            num_iterations: Number of times to build the engine
            output_dir: Directory to save engines
            
        Returns:
            Dictionary with test results
        """
        os.makedirs(output_dir, exist_ok=True)
        
        logger.info(f"Starting stress test: {num_iterations} iterations")
        logger.info(f"Model: {onnx_path}")
        self.memory_monitor.log_memory_usage("Stress test start - ")
        
        results = {
            "total": num_iterations,
            "successful": 0,
            "failed": 0,
            "oom_errors": 0,
            "other_errors": 0
        }
        
        for i in range(num_iterations):
            engine_path = os.path.join(output_dir, f"engine_iteration_{i:03d}.engine")
            
            logger.info(f"\n--- Iteration {i + 1}/{num_iterations} ---")
            
            try:
                success = self.build_single_engine(
                    onnx_path,
                    engine_path,
                    f"iteration_{i + 1}"
                )
                
                if success:
                    results["successful"] += 1
                else:
                    results["failed"] += 1
                    
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    results["oom_errors"] += 1
                    logger.error(f"OOM error on iteration {i + 1}")
                else:
                    results["other_errors"] += 1
                    logger.error(f"Other error on iteration {i + 1}: {e}")
                results["failed"] += 1
            
            # Cleanup between iterations
            cleanup_gpu_memory(aggressive=(i % 5 == 4))
            time.sleep(0.3)
        
        # Print stress test results
        logger.info(f"\n{'='*60}")
        logger.info("Stress Test Results")
        logger.info(f"{'='*60}")
        logger.info(f"Total iterations: {results['total']}")
        logger.info(f"Successful: {results['successful']}")
        logger.info(f"Failed: {results['failed']}")
        logger.info(f"OOM errors: {results['oom_errors']}")
        logger.info(f"Other errors: {results['other_errors']}")
        logger.info(f"Success rate: {100 * results['successful'] / results['total']:.1f}%")
        logger.info(f"{'='*60}")
        
        self.memory_monitor.log_memory_usage("Stress test end - ")
        
        return results


def main():
    parser = argparse.ArgumentParser(
        description="OOM-safe pipeline for building TensorRT engines",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--mode",
        choices=["single", "pipeline", "stress"],
        default="single",
        help="Execution mode"
    )
    
    parser.add_argument(
        "--onnx",
        help="Path to ONNX model (for single mode)"
    )
    
    parser.add_argument(
        "--onnx-list",
        nargs="+",
        help="List of ONNX model paths (for pipeline mode)"
    )
    
    parser.add_argument(
        "--output-dir",
        default="./engines",
        help="Output directory for engines"
    )
    
    parser.add_argument(
        "--workspace",
        type=float,
        default=2.0,
        help="Workspace size in GB"
    )
    
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum retry attempts per engine"
    )
    
    parser.add_argument(
        "--fp16",
        action="store_true",
        default=True,
        help="Enable FP16 precision"
    )
    
    parser.add_argument(
        "--no-fp16",
        action="store_true",
        help="Disable FP16 precision"
    )
    
    parser.add_argument(
        "--stress-iterations",
        type=int,
        default=30,
        help="Number of iterations for stress test"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Determine FP16 setting
    enable_fp16 = args.fp16 and not args.no_fp16
    
    # Create pipeline
    pipeline = OOMSafePipeline(
        workspace_gb=args.workspace,
        max_retries=args.max_retries,
        enable_fp16=enable_fp16,
        verbose=args.verbose
    )
    
    # Execute based on mode
    if args.mode == "single":
        if not args.onnx:
            logger.error("--onnx required for single mode")
            sys.exit(1)
        
        engine_path = os.path.join(args.output_dir, "model.engine")
        success = pipeline.build_single_engine(args.onnx, engine_path)
        sys.exit(0 if success else 1)
    
    elif args.mode == "pipeline":
        if not args.onnx_list:
            logger.error("--onnx-list required for pipeline mode")
            sys.exit(1)
        
        model_configs = [
            {"onnx_path": path, "name": os.path.splitext(os.path.basename(path))[0]}
            for path in args.onnx_list
        ]
        
        success = pipeline.build_pipeline(model_configs, args.output_dir)
        sys.exit(0 if success else 1)
    
    elif args.mode == "stress":
        if not args.onnx:
            logger.error("--onnx required for stress mode")
            sys.exit(1)
        
        results = pipeline.stress_test(
            args.onnx,
            args.stress_iterations,
            args.output_dir
        )
        
        # Exit with error if any OOM errors occurred
        sys.exit(0 if results["oom_errors"] == 0 else 1)


if __name__ == "__main__":
    main()
