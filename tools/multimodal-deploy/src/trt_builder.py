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

"""TensorRT engine building utilities"""

import os
import logging
import subprocess
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger(__name__)


class TRTBuilder:
    """Handles TensorRT engine building"""
    
    def __init__(self, output_dir: str):
        """
        Initialize TRTBuilder
        
        Args:
            output_dir: Directory to save TensorRT engines
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def build_engine_with_trtexec(
        self,
        onnx_path: str,
        engine_name: str,
        min_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
        opt_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
        max_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
        fp16: bool = False,
        int8: bool = False,
        workspace_size: int = 4096,
        use_cuda_graph: bool = True,
        verbose: bool = False
    ) -> str:
        """
        Build TensorRT engine using trtexec
        
        Args:
            onnx_path: Path to ONNX model
            engine_name: Name for the output engine file
            min_shapes: Minimum input shapes for optimization profiles
            opt_shapes: Optimal input shapes for optimization profiles
            max_shapes: Maximum input shapes for optimization profiles
            fp16: Enable FP16 precision
            int8: Enable INT8 precision
            workspace_size: Maximum workspace size in MB
            use_cuda_graph: Enable CUDA graph optimization
            verbose: Enable verbose logging
            
        Returns:
            Path to the generated TensorRT engine
        """
        logger.info(f"Building TensorRT engine: {engine_name}")
        
        engine_path = self.output_dir / f"{engine_name}.plan"
        
        # Build trtexec command
        cmd = [
            "trtexec",
            f"--onnx={onnx_path}",
            f"--saveEngine={engine_path}",
            f"--workspace={workspace_size}",
        ]
        
        # Add precision flags
        if fp16:
            cmd.append("--fp16")
            logger.info("FP16 precision enabled")
        
        if int8:
            cmd.append("--int8")
            logger.info("INT8 precision enabled")
        
        # Add optimization profiles for dynamic shapes
        if min_shapes and opt_shapes and max_shapes:
            for input_name in min_shapes.keys():
                min_shape_str = "x".join(map(str, min_shapes[input_name]))
                opt_shape_str = "x".join(map(str, opt_shapes[input_name]))
                max_shape_str = "x".join(map(str, max_shapes[input_name]))
                
                cmd.append(f"--minShapes={input_name}:{min_shape_str}")
                cmd.append(f"--optShapes={input_name}:{opt_shape_str}")
                cmd.append(f"--maxShapes={input_name}:{max_shape_str}")
                
                logger.info(f"Dynamic shapes for {input_name}:")
                logger.info(f"  Min: {min_shapes[input_name]}")
                logger.info(f"  Opt: {opt_shapes[input_name]}")
                logger.info(f"  Max: {max_shapes[input_name]}")
        
        # Add CUDA graph flag
        if use_cuda_graph:
            cmd.append("--useCudaGraph")
        
        # Add verbose flag
        if verbose:
            cmd.append("--verbose")
        
        logger.info(f"Running command: {' '.join(cmd)}")
        
        try:
            # Run trtexec
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            
            if verbose:
                logger.info(f"trtexec output:\n{result.stdout}")
            
            logger.info(f"TensorRT engine built successfully: {engine_path}")
            
            # Parse and log performance info
            self._parse_trtexec_output(result.stdout)
            
            return str(engine_path)
            
        except subprocess.CalledProcessError as e:
            logger.error(f"trtexec failed with error:\n{e.stderr}")
            raise RuntimeError(f"Failed to build TensorRT engine: {e.stderr}")
        except FileNotFoundError:
            logger.error("trtexec not found. Please ensure TensorRT is installed and in PATH")
            raise
    
    def build_engine_with_api(
        self,
        onnx_path: str,
        engine_name: str,
        fp16: bool = False,
        int8: bool = False,
        workspace_size: int = 4096
    ) -> str:
        """
        Build TensorRT engine using Python API
        
        Args:
            onnx_path: Path to ONNX model
            engine_name: Name for the output engine file
            fp16: Enable FP16 precision
            int8: Enable INT8 precision
            workspace_size: Maximum workspace size in MB
            
        Returns:
            Path to the generated TensorRT engine
        """
        logger.info(f"Building TensorRT engine with Python API: {engine_name}")
        
        try:
            import tensorrt as trt
            
            TRT_LOGGER = trt.Logger(trt.Logger.INFO)
            
            # Create builder
            builder = trt.Builder(TRT_LOGGER)
            network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
            parser = trt.OnnxParser(network, TRT_LOGGER)
            
            # Parse ONNX
            logger.info(f"Parsing ONNX file: {onnx_path}")
            with open(onnx_path, 'rb') as model:
                if not parser.parse(model.read()):
                    for error in range(parser.num_errors):
                        logger.error(parser.get_error(error))
                    raise RuntimeError("Failed to parse ONNX file")
            
            # Create builder config
            config = builder.create_builder_config()
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_size * (1 << 20))
            
            # Set precision
            if fp16 and builder.platform_has_fast_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
                logger.info("FP16 precision enabled")
            
            if int8 and builder.platform_has_fast_int8:
                config.set_flag(trt.BuilderFlag.INT8)
                logger.info("INT8 precision enabled")
            
            # Build engine
            logger.info("Building TensorRT engine...")
            serialized_engine = builder.build_serialized_network(network, config)
            
            if serialized_engine is None:
                raise RuntimeError("Failed to build TensorRT engine")
            
            # Save engine
            engine_path = self.output_dir / f"{engine_name}.plan"
            with open(engine_path, 'wb') as f:
                f.write(serialized_engine)
            
            logger.info(f"TensorRT engine saved to: {engine_path}")
            return str(engine_path)
            
        except ImportError:
            logger.error("TensorRT Python API not available. Falling back to trtexec.")
            return self.build_engine_with_trtexec(
                onnx_path, engine_name, fp16=fp16, int8=int8, workspace_size=workspace_size
            )
        except Exception as e:
            logger.error(f"Failed to build engine with Python API: {e}")
            raise
    
    def _parse_trtexec_output(self, output: str):
        """Parse trtexec output for performance metrics"""
        lines = output.split('\n')
        for line in lines:
            if 'mean' in line.lower() and 'ms' in line.lower():
                logger.info(f"Performance: {line.strip()}")
            elif 'throughput' in line.lower():
                logger.info(f"Throughput: {line.strip()}")
    
    def inspect_engine(self, engine_path: str) -> Dict[str, Any]:
        """
        Inspect TensorRT engine using polygraphy
        
        Args:
            engine_path: Path to TensorRT engine
            
        Returns:
            Dictionary with engine information
        """
        logger.info(f"Inspecting TensorRT engine: {engine_path}")
        
        try:
            cmd = ["polygraphy", "inspect", "model", engine_path]
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            
            logger.info(f"Engine inspection:\n{result.stdout}")
            
            # Parse output for structured info
            info = {
                "path": engine_path,
                "inputs": [],
                "outputs": [],
            }
            
            return info
            
        except subprocess.CalledProcessError as e:
            logger.warning(f"Failed to inspect engine: {e}")
            return {"path": engine_path}
        except FileNotFoundError:
            logger.warning("polygraphy not found, skipping engine inspection")
            return {"path": engine_path}
