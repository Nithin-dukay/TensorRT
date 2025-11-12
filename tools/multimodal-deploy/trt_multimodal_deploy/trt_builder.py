#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
TensorRT Builder Module

Handles building TensorRT engines from ONNX models with support for:
- Dynamic shape profiles
- FP16/INT8 quantization
- Optimization profiles
- CUDA graph support
"""

import os
import logging
from typing import Dict, List, Optional, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)


class TensorRTBuilder:
    """Builds TensorRT engines from ONNX models."""
    
    def __init__(self, output_dir: str = './engines'):
        """
        Initialize TensorRT Builder.
        
        Args:
            output_dir: Directory to save TensorRT engines
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def build_engine(
        self,
        onnx_path: str,
        engine_name: str,
        precision: str = 'fp16',
        dynamic_shapes: Optional[Dict[str, List[Tuple[int, ...]]]] = None,
        workspace_size: int = 4096,
        use_cuda_graph: bool = True,
        calibration_cache: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Build TensorRT engine from ONNX model.
        
        Args:
            onnx_path: Path to ONNX model
            engine_name: Name for the output engine
            precision: Precision mode ('fp32', 'fp16', 'int8')
            dynamic_shapes: Dictionary of input names to (min, opt, max) shapes
            workspace_size: Workspace size in MB
            use_cuda_graph: Enable CUDA graph optimization
            calibration_cache: Path to INT8 calibration cache
            **kwargs: Additional TensorRT build options
            
        Returns:
            Path to built engine
        """
        logger.info(f"Building TensorRT engine from {onnx_path}...")
        logger.info(f"Precision: {precision}, Dynamic shapes: {dynamic_shapes is not None}")
        
        try:
            import tensorrt as trt
            
            # Create builder, network, and parser
            TRT_LOGGER = trt.Logger(trt.Logger.INFO)
            builder = trt.Builder(TRT_LOGGER)
            network = builder.create_network(
                1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
            )
            parser = trt.OnnxParser(network, TRT_LOGGER)
            
            # Parse ONNX model
            logger.info("Parsing ONNX model...")
            with open(onnx_path, 'rb') as f:
                if not parser.parse(f.read()):
                    for error in range(parser.num_errors):
                        logger.error(f"ONNX Parser Error: {parser.get_error(error)}")
                    raise RuntimeError("Failed to parse ONNX model")
            
            # Configure builder
            config = builder.create_builder_config()
            config.set_memory_pool_limit(
                trt.MemoryPoolType.WORKSPACE, 
                workspace_size * (1 << 20)  # Convert MB to bytes
            )
            
            # Set precision
            if precision == 'fp16':
                if builder.platform_has_fast_fp16:
                    config.set_flag(trt.BuilderFlag.FP16)
                    logger.info("FP16 mode enabled")
                else:
                    logger.warning("FP16 not supported on this platform, using FP32")
            elif precision == 'int8':
                if builder.platform_has_fast_int8:
                    config.set_flag(trt.BuilderFlag.INT8)
                    logger.info("INT8 mode enabled")
                    
                    if calibration_cache and os.path.exists(calibration_cache):
                        # Load calibration cache
                        logger.info(f"Loading calibration cache from {calibration_cache}")
                        # Note: Actual calibration implementation would go here
                    else:
                        logger.warning("INT8 mode requires calibration cache")
                else:
                    logger.warning("INT8 not supported on this platform, using FP32")
            
            # Configure dynamic shapes
            if dynamic_shapes:
                logger.info("Configuring dynamic shape profiles...")
                profile = builder.create_optimization_profile()
                
                for i in range(network.num_inputs):
                    input_tensor = network.get_input(i)
                    input_name = input_tensor.name
                    
                    if input_name in dynamic_shapes:
                        min_shape, opt_shape, max_shape = dynamic_shapes[input_name]
                        profile.set_shape(input_name, min_shape, opt_shape, max_shape)
                        logger.info(f"  {input_name}: min={min_shape}, opt={opt_shape}, max={max_shape}")
                    else:
                        # Use static shape from model
                        shape = tuple(input_tensor.shape)
                        profile.set_shape(input_name, shape, shape, shape)
                        logger.info(f"  {input_name}: static shape={shape}")
                
                config.add_optimization_profile(profile)
            
            # Enable CUDA graph
            if use_cuda_graph:
                config.set_flag(trt.BuilderFlag.CUDA_GRAPH)
                logger.info("CUDA graph optimization enabled")
            
            # Additional optimizations
            if kwargs.get('enable_tactics', True):
                config.set_flag(trt.BuilderFlag.DISABLE_TIMING_CACHE)
            
            # Build engine
            logger.info("Building TensorRT engine (this may take a while)...")
            serialized_engine = builder.build_serialized_network(network, config)
            
            if serialized_engine is None:
                raise RuntimeError("Failed to build TensorRT engine")
            
            # Save engine
            engine_path = self.output_dir / f"{engine_name}.plan"
            with open(engine_path, 'wb') as f:
                f.write(serialized_engine)
            
            logger.info(f"Successfully built engine: {engine_path}")
            
            # Get engine info
            engine_info = self._get_engine_info(str(engine_path))
            logger.info(f"Engine info: {engine_info}")
            
            return str(engine_path)
            
        except ImportError:
            logger.error("TensorRT Python package not found. Please install tensorrt.")
            logger.info("Falling back to trtexec command-line tool...")
            return self._build_with_trtexec(
                onnx_path, engine_name, precision, dynamic_shapes, 
                workspace_size, use_cuda_graph
            )
        except Exception as e:
            logger.error(f"Failed to build TensorRT engine: {e}")
            raise
    
    def _build_with_trtexec(
        self,
        onnx_path: str,
        engine_name: str,
        precision: str,
        dynamic_shapes: Optional[Dict],
        workspace_size: int,
        use_cuda_graph: bool
    ) -> str:
        """Build engine using trtexec command-line tool."""
        import subprocess
        
        engine_path = self.output_dir / f"{engine_name}.plan"
        
        cmd = [
            'trtexec',
            f'--onnx={onnx_path}',
            f'--saveEngine={engine_path}',
            f'--workspace={workspace_size}',
        ]
        
        # Add precision flags
        if precision == 'fp16':
            cmd.append('--fp16')
        elif precision == 'int8':
            cmd.append('--int8')
        
        # Add CUDA graph flag
        if use_cuda_graph:
            cmd.append('--useCudaGraph')
        
        # Add dynamic shapes
        if dynamic_shapes:
            for input_name, (min_shape, opt_shape, max_shape) in dynamic_shapes.items():
                min_str = 'x'.join(map(str, min_shape))
                opt_str = 'x'.join(map(str, opt_shape))
                max_str = 'x'.join(map(str, max_shape))
                cmd.append(f'--minShapes={input_name}:{min_str}')
                cmd.append(f'--optShapes={input_name}:{opt_str}')
                cmd.append(f'--maxShapes={input_name}:{max_str}')
        
        logger.info(f"Running trtexec: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            logger.info("trtexec output:")
            logger.info(result.stdout)
            
            if result.stderr:
                logger.warning("trtexec warnings/errors:")
                logger.warning(result.stderr)
            
            return str(engine_path)
            
        except subprocess.CalledProcessError as e:
            logger.error(f"trtexec failed: {e}")
            logger.error(f"stdout: {e.stdout}")
            logger.error(f"stderr: {e.stderr}")
            raise
        except FileNotFoundError:
            logger.error("trtexec not found. Please ensure TensorRT is installed and in PATH.")
            raise
    
    def _get_engine_info(self, engine_path: str) -> Dict:
        """Extract information from built engine."""
        try:
            import tensorrt as trt
            
            TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
            runtime = trt.Runtime(TRT_LOGGER)
            
            with open(engine_path, 'rb') as f:
                engine = runtime.deserialize_cuda_engine(f.read())
            
            info = {
                'num_bindings': engine.num_bindings,
                'inputs': [],
                'outputs': [],
            }
            
            for i in range(engine.num_bindings):
                name = engine.get_binding_name(i)
                shape = engine.get_binding_shape(i)
                dtype = engine.get_binding_dtype(i)
                
                binding_info = {
                    'name': name,
                    'shape': str(shape),
                    'dtype': str(dtype),
                }
                
                if engine.binding_is_input(i):
                    info['inputs'].append(binding_info)
                else:
                    info['outputs'].append(binding_info)
            
            return info
            
        except Exception as e:
            logger.warning(f"Failed to extract engine info: {e}")
            return {}
    
    def optimize_for_batch_size(
        self,
        onnx_path: str,
        engine_name: str,
        batch_sizes: List[int],
        **kwargs
    ) -> str:
        """
        Build engine optimized for specific batch sizes.
        
        Args:
            onnx_path: Path to ONNX model
            engine_name: Name for output engine
            batch_sizes: List of batch sizes to optimize for [min, opt, max]
            **kwargs: Additional build options
            
        Returns:
            Path to built engine
        """
        # Extract input shapes from ONNX
        import onnx
        model = onnx.load(onnx_path)
        
        dynamic_shapes = {}
        for input_tensor in model.graph.input:
            input_name = input_tensor.name
            base_shape = [dim.dim_value if dim.dim_value > 0 else 1 
                         for dim in input_tensor.type.tensor_type.shape.dim]
            
            # Create dynamic shapes for different batch sizes
            min_shape = tuple([batch_sizes[0]] + base_shape[1:])
            opt_shape = tuple([batch_sizes[1]] + base_shape[1:])
            max_shape = tuple([batch_sizes[2]] + base_shape[1:])
            
            dynamic_shapes[input_name] = (min_shape, opt_shape, max_shape)
        
        return self.build_engine(
            onnx_path,
            engine_name,
            dynamic_shapes=dynamic_shapes,
            **kwargs
        )
