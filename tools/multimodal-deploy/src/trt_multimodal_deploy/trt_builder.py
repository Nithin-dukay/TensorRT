"""
SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

TensorRT Engine Builder Module
Handles conversion from ONNX to optimized TensorRT engines
"""

import logging
import os
from pathlib import Path
from typing import Optional, Dict, Any, List
import json

logger = logging.getLogger(__name__)


class TensorRTBuilder:
    """Builds optimized TensorRT engines from ONNX models."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize TensorRT builder.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.trt_config = config.get('tensorrt', {})
        
    def build(
        self,
        onnx_path: Path,
        output_dir: Path,
        fp16: bool = False,
        int8: bool = False,
        calibration_data: Optional[str] = None,
        workspace_size: int = 4 * 1024 * 1024 * 1024,  # 4GB default
        min_batch: int = 1,
        opt_batch: int = 1,
        max_batch: int = 8,
    ) -> Path:
        """
        Build TensorRT engine from ONNX model.
        
        Args:
            onnx_path: Path to ONNX model
            output_dir: Directory to save engine
            fp16: Enable FP16 precision
            int8: Enable INT8 precision
            calibration_data: Path to calibration data for INT8
            workspace_size: Maximum workspace size in bytes
            min_batch: Minimum batch size
            opt_batch: Optimal batch size
            max_batch: Maximum batch size
            
        Returns:
            Path to built TensorRT engine
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Building TensorRT engine from: {onnx_path}")
        logger.info(f"Precision: FP32{' + FP16' if fp16 else ''}{' + INT8' if int8 else ''}")
        logger.info(f"Batch size range: [{min_batch}, {opt_batch}, {max_batch}]")
        logger.info(f"Workspace size: {workspace_size / (1024**3):.2f} GB")
        
        try:
            import tensorrt as trt
        except ImportError:
            logger.error("TensorRT Python package is required")
            logger.error("Install with: pip install tensorrt")
            raise
        
        # Initialize TensorRT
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
                logger.error("Failed to parse ONNX model")
                for error in range(parser.num_errors):
                    logger.error(f"  Error {error}: {parser.get_error(error)}")
                raise RuntimeError("ONNX parsing failed")
        
        logger.info(f"✓ ONNX model parsed successfully")
        logger.info(f"  Network inputs: {network.num_inputs}")
        logger.info(f"  Network outputs: {network.num_outputs}")
        
        # Log input/output information
        for i in range(network.num_inputs):
            input_tensor = network.get_input(i)
            logger.info(f"  Input {i}: {input_tensor.name} {input_tensor.shape} {input_tensor.dtype}")
        
        for i in range(network.num_outputs):
            output_tensor = network.get_output(i)
            logger.info(f"  Output {i}: {output_tensor.name} {output_tensor.shape} {output_tensor.dtype}")
        
        # Create builder configuration
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_size)
        
        # Set precision flags
        if fp16:
            if builder.platform_has_fast_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
                logger.info("✓ FP16 mode enabled")
            else:
                logger.warning("FP16 not supported on this platform")
        
        if int8:
            if builder.platform_has_fast_int8:
                config.set_flag(trt.BuilderFlag.INT8)
                logger.info("✓ INT8 mode enabled")
                
                if calibration_data:
                    logger.info(f"Using calibration data: {calibration_data}")
                    # TODO: Implement INT8 calibration
                    logger.warning("INT8 calibration not yet implemented")
                else:
                    logger.warning("INT8 enabled without calibration data")
            else:
                logger.warning("INT8 not supported on this platform")
        
        # Configure dynamic shapes
        profile = builder.create_optimization_profile()
        
        for i in range(network.num_inputs):
            input_tensor = network.get_input(i)
            input_shape = input_tensor.shape
            
            # Check if shape has dynamic dimensions
            has_dynamic = any(dim == -1 for dim in input_shape)
            
            if has_dynamic:
                logger.info(f"Configuring dynamic shapes for: {input_tensor.name}")
                
                # Create min, opt, max shapes
                min_shape = []
                opt_shape = []
                max_shape = []
                
                for dim in input_shape:
                    if dim == -1:
                        # Assume first dimension is batch
                        min_shape.append(min_batch)
                        opt_shape.append(opt_batch)
                        max_shape.append(max_batch)
                    else:
                        min_shape.append(dim)
                        opt_shape.append(dim)
                        max_shape.append(dim)
                
                profile.set_shape(
                    input_tensor.name,
                    tuple(min_shape),
                    tuple(opt_shape),
                    tuple(max_shape)
                )
                
                logger.info(f"  Min shape: {min_shape}")
                logger.info(f"  Opt shape: {opt_shape}")
                logger.info(f"  Max shape: {max_shape}")
        
        config.add_optimization_profile(profile)
        
        # Build engine
        logger.info("Building TensorRT engine (this may take several minutes)...")
        logger.info("Progress indicators:")
        
        try:
            serialized_engine = builder.build_serialized_network(network, config)
            
            if serialized_engine is None:
                raise RuntimeError("Failed to build TensorRT engine")
            
            logger.info("✓ Engine built successfully")
            
        except Exception as e:
            logger.error(f"Engine build failed: {e}")
            logger.error("Common issues:")
            logger.error("  - Unsupported ONNX operators")
            logger.error("  - Insufficient GPU memory")
            logger.error("  - Invalid dynamic shape configuration")
            raise
        
        # Save engine
        engine_path = output_dir / "model.engine"
        with open(engine_path, 'wb') as f:
            f.write(serialized_engine)
        
        logger.info(f"✓ Engine saved to: {engine_path}")
        logger.info(f"  Engine size: {len(serialized_engine) / (1024**2):.2f} MB")
        
        # Save build metadata
        self._save_build_info(
            engine_path,
            onnx_path,
            fp16,
            int8,
            min_batch,
            opt_batch,
            max_batch,
            workspace_size
        )
        
        return engine_path
    
    def _save_build_info(
        self,
        engine_path: Path,
        onnx_path: Path,
        fp16: bool,
        int8: bool,
        min_batch: int,
        opt_batch: int,
        max_batch: int,
        workspace_size: int
    ):
        """Save engine build information."""
        build_info = {
            'engine_path': str(engine_path),
            'onnx_path': str(onnx_path),
            'precision': {
                'fp32': True,
                'fp16': fp16,
                'int8': int8,
            },
            'batch_size': {
                'min': min_batch,
                'opt': opt_batch,
                'max': max_batch,
            },
            'workspace_size_bytes': workspace_size,
            'workspace_size_gb': workspace_size / (1024**3),
        }
        
        info_path = engine_path.parent / "build_info.json"
        with open(info_path, 'w') as f:
            json.dump(build_info, f, indent=2)
        
        logger.info(f"Build info saved to: {info_path}")
    
    def validate_engine(self, engine_path: Path) -> bool:
        """
        Validate TensorRT engine.
        
        Args:
            engine_path: Path to engine file
            
        Returns:
            True if validation passes
        """
        try:
            import tensorrt as trt
        except ImportError:
            logger.warning("TensorRT not available for validation")
            return False
        
        logger.info(f"Validating engine: {engine_path}")
        
        try:
            TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
            runtime = trt.Runtime(TRT_LOGGER)
            
            with open(engine_path, 'rb') as f:
                engine = runtime.deserialize_cuda_engine(f.read())
            
            if engine is None:
                logger.error("Failed to deserialize engine")
                return False
            
            logger.info("✓ Engine validation passed")
            logger.info(f"  Number of bindings: {engine.num_bindings}")
            
            for i in range(engine.num_bindings):
                binding_name = engine.get_binding_name(i)
                binding_shape = engine.get_binding_shape(i)
                binding_dtype = engine.get_binding_dtype(i)
                is_input = engine.binding_is_input(i)
                
                logger.info(
                    f"  Binding {i}: {binding_name} "
                    f"{'[INPUT]' if is_input else '[OUTPUT]'} "
                    f"{binding_shape} {binding_dtype}"
                )
            
            return True
            
        except Exception as e:
            logger.error(f"Engine validation failed: {e}")
            return False
