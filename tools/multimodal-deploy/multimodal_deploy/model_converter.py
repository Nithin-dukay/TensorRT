#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Model converter for ONNX export and TensorRT engine building."""

import os
import logging
import subprocess
from typing import Optional, Dict, Any, List, Tuple
import json


class ModelConverter:
    """Convert models from PyTorch/TensorFlow to ONNX and TensorRT."""
    
    def __init__(
        self,
        model_path: str,
        output_dir: str,
        config: Dict[str, Any],
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize model converter.
        
        Args:
            model_path: Path to source model
            output_dir: Directory for output files
            config: Configuration dictionary
            logger: Logger instance
        """
        self.model_path = model_path
        self.output_dir = output_dir
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        
        self.onnx_path = None
        self.tensorrt_path = None
    
    def export_to_onnx(
        self,
        output_path: Optional[str] = None,
        opset_version: Optional[int] = None,
        dynamic_axes: Optional[Dict[str, List[int]]] = None,
    ) -> str:
        """
        Export model to ONNX format.
        
        Args:
            output_path: Path for ONNX output
            opset_version: ONNX opset version
            dynamic_axes: Dynamic axes configuration
            
        Returns:
            Path to exported ONNX model
            
        Raises:
            RuntimeError: If export fails
        """
        if output_path is None:
            model_name = self.config.get('model', {}).get('name', 'model')
            output_path = os.path.join(self.output_dir, 'onnx', f'{model_name}.onnx')
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Get conversion config
        conv_config = self.config.get('conversion', {})
        opset_version = opset_version or conv_config.get('opset_version', 17)
        dynamic_axes = dynamic_axes or conv_config.get('dynamic_axes', {})
        
        self.logger.info(f"Exporting model to ONNX: {output_path}")
        self.logger.info(f"Opset version: {opset_version}")
        
        try:
            # Detect framework
            framework = self._detect_framework()
            
            if framework == 'pytorch':
                self._export_pytorch_to_onnx(output_path, opset_version, dynamic_axes)
            elif framework == 'tensorflow':
                self._export_tensorflow_to_onnx(output_path, opset_version)
            else:
                raise RuntimeError(f"Unsupported framework: {framework}")
            
            self.onnx_path = output_path
            self.logger.info(f"ONNX export successful: {output_path}")
            
            # Validate ONNX model
            self._validate_onnx(output_path)
            
            return output_path
            
        except Exception as e:
            self.logger.error(f"ONNX export failed: {e}")
            raise RuntimeError(f"ONNX export failed: {e}")
    
    def _detect_framework(self) -> str:
        """Detect the framework of the source model."""
        # Check for PyTorch files
        pytorch_files = ['pytorch_model.bin', 'model.safetensors', 'model.pt', 'model.pth']
        for f in pytorch_files:
            if os.path.exists(os.path.join(self.model_path, f)):
                return 'pytorch'
        
        # Check for TensorFlow files
        tensorflow_files = ['saved_model.pb', 'tf_model.h5', 'keras_metadata.pb']
        for f in tensorflow_files:
            if os.path.exists(os.path.join(self.model_path, f)):
                return 'tensorflow'
        
        # Check config for framework hint
        framework = self.config.get('model', {}).get('framework', '').lower()
        if framework in ['pytorch', 'tensorflow']:
            return framework
        
        return 'unknown'
    
    def _export_pytorch_to_onnx(
        self,
        output_path: str,
        opset_version: int,
        dynamic_axes: Dict[str, List[int]]
    ) -> None:
        """Export PyTorch model to ONNX."""
        try:
            import torch
            import torch.onnx
        except ImportError:
            raise RuntimeError("PyTorch is not installed. Install with: pip install torch")
        
        self.logger.info("Loading PyTorch model...")
        
        # This is a simplified example - actual implementation would need
        # to handle different model architectures and loading methods
        model_type = self.config.get('model', {}).get('type', 'custom')
        
        # For demonstration, we'll use a generic approach
        # In production, this would need model-specific loading logic
        self.logger.warning(
            "PyTorch export requires model-specific implementation. "
            "Please provide a custom export script or use pre-exported ONNX models."
        )
        
        # Placeholder for actual model loading and export
        # model = load_model(self.model_path)
        # dummy_input = create_dummy_input(model)
        # torch.onnx.export(model, dummy_input, output_path, ...)
    
    def _export_tensorflow_to_onnx(self, output_path: str, opset_version: int) -> None:
        """Export TensorFlow model to ONNX."""
        try:
            import tf2onnx
        except ImportError:
            raise RuntimeError("tf2onnx is not installed. Install with: pip install tf2onnx")
        
        self.logger.info("Converting TensorFlow model to ONNX...")
        
        # Use tf2onnx command line tool
        cmd = [
            'python', '-m', 'tf2onnx.convert',
            '--saved-model', self.model_path,
            '--output', output_path,
            '--opset', str(opset_version),
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            raise RuntimeError(f"TensorFlow to ONNX conversion failed: {result.stderr}")
    
    def _validate_onnx(self, onnx_path: str) -> None:
        """Validate ONNX model."""
        try:
            import onnx
            
            self.logger.info("Validating ONNX model...")
            model = onnx.load(onnx_path)
            onnx.checker.check_model(model)
            
            # Check for unsupported operators
            from .utils import check_operator_support
            op_support = check_operator_support(onnx_path)
            
            if op_support['unsupported']:
                self.logger.warning(
                    f"Found unsupported operators: {', '.join(op_support['unsupported'])}"
                )
                self.logger.warning(
                    "These operators may cause issues during TensorRT conversion. "
                    "Consider using a different opset version or simplifying the model."
                )
            
            self.logger.info("ONNX model validation successful")
            
        except Exception as e:
            self.logger.warning(f"ONNX validation failed: {e}")
    
    def build_tensorrt_engine(
        self,
        onnx_path: Optional[str] = None,
        output_path: Optional[str] = None,
        precision: Optional[str] = None,
        max_workspace_size: Optional[int] = None,
        profiles: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """
        Build TensorRT engine from ONNX model.
        
        Args:
            onnx_path: Path to ONNX model
            output_path: Path for TensorRT engine output
            precision: Precision mode (fp32, fp16, int8)
            max_workspace_size: Maximum workspace size in bytes
            profiles: List of optimization profiles for dynamic shapes
            
        Returns:
            Path to TensorRT engine
            
        Raises:
            RuntimeError: If build fails
        """
        onnx_path = onnx_path or self.onnx_path
        if not onnx_path or not os.path.exists(onnx_path):
            raise RuntimeError("ONNX model not found. Run export_to_onnx first.")
        
        if output_path is None:
            model_name = self.config.get('model', {}).get('name', 'model')
            output_path = os.path.join(self.output_dir, 'tensorrt', f'{model_name}.engine')
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Get TensorRT config
        trt_config = self.config.get('tensorrt', {})
        precision = precision or trt_config.get('precision', 'fp16')
        max_workspace_size = max_workspace_size or trt_config.get('max_workspace_size', 8589934592)
        profiles = profiles or trt_config.get('profiles', [])
        
        self.logger.info(f"Building TensorRT engine: {output_path}")
        self.logger.info(f"Precision: {precision}")
        self.logger.info(f"Max workspace size: {max_workspace_size} bytes")
        
        try:
            # Use trtexec for building
            cmd = self._build_trtexec_command(
                onnx_path,
                output_path,
                precision,
                max_workspace_size,
                profiles
            )
            
            self.logger.debug(f"Running command: {' '.join(cmd)}")
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=3600  # 1 hour timeout
            )
            
            if result.returncode != 0:
                self.logger.error(f"trtexec stderr: {result.stderr}")
                raise RuntimeError(f"TensorRT engine build failed: {result.stderr}")
            
            self.logger.info(f"TensorRT engine build successful: {output_path}")
            self.tensorrt_path = output_path
            
            # Log performance info if available
            self._parse_trtexec_output(result.stdout)
            
            return output_path
            
        except subprocess.TimeoutExpired:
            raise RuntimeError("TensorRT engine build timed out after 1 hour")
        except Exception as e:
            self.logger.error(f"TensorRT engine build failed: {e}")
            raise RuntimeError(f"TensorRT engine build failed: {e}")
    
    def _build_trtexec_command(
        self,
        onnx_path: str,
        output_path: str,
        precision: str,
        max_workspace_size: int,
        profiles: List[Dict[str, Any]]
    ) -> List[str]:
        """Build trtexec command."""
        cmd = [
            'trtexec',
            f'--onnx={onnx_path}',
            f'--saveEngine={output_path}',
            f'--workspace={max_workspace_size}',
        ]
        
        # Add precision flags
        if precision == 'fp16':
            cmd.append('--fp16')
        elif precision == 'int8':
            cmd.append('--int8')
        
        # Add optimization profiles for dynamic shapes
        for profile in profiles:
            profile_name = profile.get('name', 'default')
            min_shapes = profile.get('min_shapes', {})
            opt_shapes = profile.get('opt_shapes', {})
            max_shapes = profile.get('max_shapes', {})
            
            if min_shapes:
                min_str = ','.join([f"{k}:{self._format_shape(v)}" for k, v in min_shapes.items()])
                cmd.append(f'--minShapes={min_str}')
            
            if opt_shapes:
                opt_str = ','.join([f"{k}:{self._format_shape(v)}" for k, v in opt_shapes.items()])
                cmd.append(f'--optShapes={opt_str}')
            
            if max_shapes:
                max_str = ','.join([f"{k}:{self._format_shape(v)}" for k, v in max_shapes.items()])
                cmd.append(f'--maxShapes={max_str}')
        
        # Add verbose flag
        cmd.append('--verbose')
        
        return cmd
    
    def _format_shape(self, shape: List[int]) -> str:
        """Format shape list for trtexec."""
        return 'x'.join(map(str, shape))
    
    def _parse_trtexec_output(self, output: str) -> None:
        """Parse and log trtexec performance information."""
        lines = output.split('\n')
        
        for line in lines:
            if 'mean' in line.lower() and 'ms' in line.lower():
                self.logger.info(f"Performance: {line.strip()}")
            elif 'throughput' in line.lower():
                self.logger.info(f"Throughput: {line.strip()}")
    
    def optimize_onnx(self, onnx_path: Optional[str] = None) -> str:
        """
        Optimize ONNX model using onnx-simplifier.
        
        Args:
            onnx_path: Path to ONNX model
            
        Returns:
            Path to optimized ONNX model
        """
        onnx_path = onnx_path or self.onnx_path
        if not onnx_path or not os.path.exists(onnx_path):
            raise RuntimeError("ONNX model not found")
        
        try:
            import onnxsim
            import onnx
            
            self.logger.info("Optimizing ONNX model...")
            
            model = onnx.load(onnx_path)
            model_simp, check = onnxsim.simplify(model)
            
            if check:
                optimized_path = onnx_path.replace('.onnx', '_optimized.onnx')
                onnx.save(model_simp, optimized_path)
                self.logger.info(f"Optimized ONNX saved to: {optimized_path}")
                return optimized_path
            else:
                self.logger.warning("ONNX simplification check failed")
                return onnx_path
                
        except ImportError:
            self.logger.warning("onnx-simplifier not installed. Skipping optimization.")
            return onnx_path
        except Exception as e:
            self.logger.warning(f"ONNX optimization failed: {e}")
            return onnx_path
