#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""
TensorRT Converter

Converts ONNX models to TensorRT engines with optimization.
"""

import logging
import subprocess
from pathlib import Path
from typing import Dict, Optional, Any, List
import json

logger = logging.getLogger(__name__)


class TensorRTConverter:
    """Converts ONNX models to TensorRT engines."""
    
    def __init__(self, output_dir: str, verbose: bool = False):
        """
        Initialize the TensorRT converter.
        
        Args:
            output_dir: Directory to save TensorRT engines
            verbose: Enable verbose logging
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose
    
    def convert_onnx_to_trt(
        self,
        onnx_path: str,
        engine_path: Optional[str] = None,
        precision: str = 'fp16',
        workspace_size: int = 4096,
        batch_size: int = 1,
        max_batch_size: Optional[int] = None,
        input_shapes: Optional[Dict[str, List[int]]] = None,
        dynamic_shapes: Optional[Dict[str, Dict[str, List[int]]]] = None,
        use_cuda_graph: bool = True
    ) -> str:
        """
        Convert ONNX model to TensorRT engine.
        
        Args:
            onnx_path: Path to ONNX model
            engine_path: Path to save TensorRT engine (optional)
            precision: Precision mode (fp32, fp16, int8)
            workspace_size: Workspace size in MB
            batch_size: Batch size for optimization
            max_batch_size: Maximum batch size for dynamic batching
            input_shapes: Static input shapes
            dynamic_shapes: Dynamic shape profiles (min, opt, max)
            use_cuda_graph: Enable CUDA graph optimization
        
        Returns:
            Path to the generated TensorRT engine
        """
        if engine_path is None:
            engine_path = self.output_dir / "model.plan"
        else:
            engine_path = Path(engine_path)
        
        logger.info(f"Converting ONNX model to TensorRT engine...")
        logger.info(f"  ONNX: {onnx_path}")
        logger.info(f"  Engine: {engine_path}")
        logger.info(f"  Precision: {precision}")
        logger.info(f"  Workspace: {workspace_size} MB")
        
        # Build trtexec command
        cmd = [
            "trtexec",
            f"--onnx={onnx_path}",
            f"--saveEngine={engine_path}",
            f"--workspace={workspace_size}",
        ]
        
        # Add precision flags
        if precision == 'fp16':
            cmd.append("--fp16")
        elif precision == 'int8':
            cmd.append("--int8")
            logger.warning("INT8 precision requires calibration data")
        
        # Add batch size configuration
        if max_batch_size:
            cmd.append(f"--maxBatch={max_batch_size}")
        
        # Add input shapes
        if input_shapes:
            for name, shape in input_shapes.items():
                shape_str = ','.join(map(str, shape))
                cmd.append(f"--inputIOFormats={name}:fp32:chw")
        
        # Add dynamic shape profiles
        if dynamic_shapes:
            for name, profiles in dynamic_shapes.items():
                if 'min' in profiles:
                    min_shape = ','.join(map(str, profiles['min']))
                    cmd.append(f"--minShapes={name}:{min_shape}")
                if 'opt' in profiles:
                    opt_shape = ','.join(map(str, profiles['opt']))
                    cmd.append(f"--optShapes={name}:{opt_shape}")
                if 'max' in profiles:
                    max_shape = ','.join(map(str, profiles['max']))
                    cmd.append(f"--maxShapes={name}:{max_shape}")
        
        # Add CUDA graph optimization
        if use_cuda_graph:
            cmd.append("--useCudaGraph")
        
        # Add verbose flag
        if self.verbose:
            cmd.append("--verbose")
        
        # Add additional optimization flags
        cmd.extend([
            "--builderOptimizationLevel=5",
            "--avgRuns=10",
            "--duration=0",
            "--iterations=50"
        ])
        
        logger.info(f"Running trtexec command...")
        logger.debug(f"Command: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False
            )
            
            if result.returncode == 0:
                logger.info("✓ TensorRT engine created successfully")
                
                # Parse and log performance metrics
                self._parse_trtexec_output(result.stdout)
                
                return str(engine_path)
            else:
                logger.error("✗ TensorRT conversion failed")
                logger.error(f"Error output:\n{result.stderr}")
                
                # Try to provide helpful error messages
                self._analyze_conversion_error(result.stderr)
                
                raise RuntimeError(f"TensorRT conversion failed: {result.stderr}")
        
        except FileNotFoundError:
            logger.error("trtexec not found. Please ensure TensorRT is installed.")
            raise
        except Exception as e:
            logger.error(f"Conversion error: {e}")
            raise
    
    def _parse_trtexec_output(self, output: str):
        """Parse trtexec output for performance metrics."""
        lines = output.split('\n')
        
        for line in lines:
            if 'mean' in line.lower() and 'ms' in line.lower():
                logger.info(f"Performance: {line.strip()}")
            elif 'throughput' in line.lower():
                logger.info(f"Throughput: {line.strip()}")
    
    def _analyze_conversion_error(self, error_output: str):
        """Analyze conversion errors and provide helpful suggestions."""
        error_lower = error_output.lower()
        
        if 'unsupported' in error_lower or 'not supported' in error_lower:
            logger.error("⚠ Unsupported operator detected")
            logger.info("Suggestions:")
            logger.info("  1. Try using a different ONNX opset version")
            logger.info("  2. Simplify the model architecture")
            logger.info("  3. Use Polygraphy to identify problematic operators")
            logger.info("  4. Consider using TensorRT plugins for custom ops")
        
        elif 'out of memory' in error_lower or 'oom' in error_lower:
            logger.error("⚠ Out of memory error")
            logger.info("Suggestions:")
            logger.info("  1. Reduce workspace size")
            logger.info("  2. Reduce batch size")
            logger.info("  3. Use a GPU with more memory")
        
        elif 'shape' in error_lower:
            logger.error("⚠ Shape-related error")
            logger.info("Suggestions:")
            logger.info("  1. Verify input shapes are correct")
            logger.info("  2. Check dynamic shape profiles (min, opt, max)")
            logger.info("  3. Ensure shapes are compatible with the model")
    
    def inspect_engine(self, engine_path: str) -> Dict[str, Any]:
        """
        Inspect a TensorRT engine using Polygraphy.
        
        Args:
            engine_path: Path to the TensorRT engine
        
        Returns:
            Dictionary with engine information
        """
        logger.info(f"Inspecting TensorRT engine: {engine_path}")
        
        try:
            cmd = ["polygraphy", "inspect", "model", engine_path]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False
            )
            
            if result.returncode == 0:
                logger.info("Engine inspection:")
                logger.info(result.stdout)
                
                # Parse the output
                info = self._parse_polygraphy_output(result.stdout)
                return info
            else:
                logger.warning(f"Failed to inspect engine: {result.stderr}")
                return {}
        
        except FileNotFoundError:
            logger.warning("Polygraphy not found. Skipping engine inspection.")
            return {}
        except Exception as e:
            logger.warning(f"Engine inspection failed: {e}")
            return {}
    
    def _parse_polygraphy_output(self, output: str) -> Dict[str, Any]:
        """Parse Polygraphy inspection output."""
        info = {
            'inputs': [],
            'outputs': [],
            'layers': 0
        }
        
        lines = output.split('\n')
        current_section = None
        
        for line in lines:
            line = line.strip()
            
            if 'Engine Input' in line or 'input' in line.lower():
                current_section = 'inputs'
            elif 'Engine Output' in line or 'output' in line.lower():
                current_section = 'outputs'
            elif 'Layer' in line:
                info['layers'] += 1
            
            # Extract tensor information
            if current_section and '[' in line and ']' in line:
                # Parse tensor info (name, shape, dtype)
                if current_section == 'inputs':
                    info['inputs'].append(line)
                elif current_section == 'outputs':
                    info['outputs'].append(line)
        
        return info
    
    def benchmark_engine(
        self,
        engine_path: str,
        iterations: int = 100,
        warmup: int = 10
    ) -> Dict[str, float]:
        """
        Benchmark a TensorRT engine.
        
        Args:
            engine_path: Path to the TensorRT engine
            iterations: Number of iterations for benchmarking
            warmup: Number of warmup iterations
        
        Returns:
            Dictionary with benchmark results
        """
        logger.info(f"Benchmarking TensorRT engine...")
        
        cmd = [
            "trtexec",
            f"--loadEngine={engine_path}",
            f"--iterations={iterations}",
            f"--warmUp={warmup}",
            "--dumpProfile",
            "--separateProfileRun"
        ]
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False
            )
            
            if result.returncode == 0:
                metrics = self._parse_benchmark_output(result.stdout)
                
                logger.info("Benchmark results:")
                for key, value in metrics.items():
                    logger.info(f"  {key}: {value}")
                
                return metrics
            else:
                logger.warning(f"Benchmark failed: {result.stderr}")
                return {}
        
        except Exception as e:
            logger.warning(f"Benchmark error: {e}")
            return {}
    
    def _parse_benchmark_output(self, output: str) -> Dict[str, float]:
        """Parse benchmark output from trtexec."""
        metrics = {}
        
        lines = output.split('\n')
        for line in lines:
            if 'mean' in line.lower() and 'ms' in line.lower():
                # Extract latency
                parts = line.split()
                for i, part in enumerate(parts):
                    if 'mean' in part.lower() and i + 1 < len(parts):
                        try:
                            metrics['latency_mean_ms'] = float(parts[i + 2])
                        except (ValueError, IndexError):
                            pass
            
            elif 'throughput' in line.lower():
                # Extract throughput
                parts = line.split()
                for i, part in enumerate(parts):
                    if i + 1 < len(parts):
                        try:
                            metrics['throughput_qps'] = float(parts[i + 1])
                        except (ValueError, IndexError):
                            pass
        
        return metrics
