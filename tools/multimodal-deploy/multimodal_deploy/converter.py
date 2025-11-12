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
Model conversion pipeline: Model → ONNX → TensorRT
"""

import os
import logging
import subprocess
from pathlib import Path
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)


class ModelConverter:
    """Handles model conversion from various formats to TensorRT."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the model converter.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.supported_ops = self._load_supported_ops()

    def _load_supported_ops(self):
        """Load list of supported ONNX operators for TensorRT."""
        # This would be loaded from a configuration file in production
        return {
            'supported': [
                'Conv', 'Gemm', 'MatMul', 'Add', 'Mul', 'Relu', 'Sigmoid',
                'Tanh', 'Softmax', 'BatchNormalization', 'LayerNormalization',
                'Reshape', 'Transpose', 'Concat', 'Split', 'Slice', 'Gather',
                'Unsqueeze', 'Squeeze', 'Cast', 'Constant', 'Identity'
            ],
            'problematic': ['OneHot', 'IsNan', 'NonZero', 'TopK', 'Resize']
        }

    def load_model(self, model_id: str, revision: Optional[str] = None) -> str:
        """
        Load model from HuggingFace or local path.

        Args:
            model_id: Model identifier (HF model ID or local path)
            revision: Model revision/commit hash

        Returns:
            Path to the loaded model
        """
        logger.info(f"Loading model: {model_id}")

        # Check if it's a local path
        if os.path.exists(model_id):
            logger.info(f"Using local model: {model_id}")
            return model_id

        # Download from HuggingFace
        try:
            from huggingface_hub import snapshot_download
            
            logger.info(f"Downloading from HuggingFace: {model_id}")
            cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "trt-multimodal")
            
            model_path = snapshot_download(
                repo_id=model_id,
                revision=revision,
                cache_dir=cache_dir,
                allow_patterns=["*.json", "*.safetensors", "*.bin", "*.pt", "*.pth"]
            )
            
            logger.info(f"Model downloaded to: {model_path}")
            return model_path

        except ImportError:
            logger.error("huggingface_hub not installed. Install with: pip install huggingface_hub")
            raise
        except Exception as e:
            logger.error(f"Failed to download model: {e}")
            raise

    def convert_to_onnx(
        self,
        model_path: str,
        output_path: str,
        auto_profiles: bool = False
    ) -> str:
        """
        Convert model to ONNX format.

        Args:
            model_path: Path to the source model
            output_path: Path to save ONNX model
            auto_profiles: Automatically detect dynamic shape profiles

        Returns:
            Path to the ONNX model
        """
        logger.info(f"Converting to ONNX: {model_path} -> {output_path}")

        try:
            # Check if ONNX already exists
            if os.path.exists(output_path):
                logger.warning(f"ONNX file already exists: {output_path}")
                if not self._confirm_overwrite():
                    logger.info("Using existing ONNX file")
                    return output_path

            # Detect model framework
            framework = self._detect_framework(model_path)
            logger.info(f"Detected framework: {framework}")

            # Convert based on framework
            if framework == 'pytorch':
                self._convert_pytorch_to_onnx(model_path, output_path, auto_profiles)
            elif framework == 'tensorflow':
                self._convert_tensorflow_to_onnx(model_path, output_path)
            elif framework == 'onnx':
                # Already ONNX, just copy
                import shutil
                shutil.copy(model_path, output_path)
            else:
                raise ValueError(f"Unsupported framework: {framework}")

            # Validate ONNX model
            self._validate_onnx(output_path)

            logger.info(f"✓ ONNX conversion completed: {output_path}")
            return output_path

        except Exception as e:
            logger.error(f"ONNX conversion failed: {e}")
            raise

    def _detect_framework(self, model_path: str) -> str:
        """Detect the model framework."""
        path = Path(model_path)
        
        if path.is_file():
            if path.suffix in ['.onnx']:
                return 'onnx'
            elif path.suffix in ['.pt', '.pth']:
                return 'pytorch'
            elif path.suffix in ['.pb', '.h5']:
                return 'tensorflow'
        else:
            # Check directory contents
            if any(Path(model_path).glob('*.safetensors')) or any(Path(model_path).glob('*.bin')):
                return 'pytorch'
            elif any(Path(model_path).glob('*.pb')):
                return 'tensorflow'
        
        return 'unknown'

    def _convert_pytorch_to_onnx(
        self,
        model_path: str,
        output_path: str,
        auto_profiles: bool
    ):
        """Convert PyTorch model to ONNX."""
        logger.info("Converting PyTorch model to ONNX...")
        
        # This is a placeholder - actual implementation would use torch.onnx.export
        # with proper input shapes and dynamic axes configuration
        logger.warning("PyTorch to ONNX conversion requires model-specific implementation")
        logger.info("Please use the model-specific export script or provide ONNX model directly")
        
        # Example command that would be executed:
        # python export_to_onnx.py --model {model_path} --output {output_path}

    def _convert_tensorflow_to_onnx(self, model_path: str, output_path: str):
        """Convert TensorFlow model to ONNX."""
        logger.info("Converting TensorFlow model to ONNX...")
        
        try:
            import tf2onnx
            # Actual conversion would happen here
            logger.warning("TensorFlow to ONNX conversion requires model-specific implementation")
        except ImportError:
            logger.error("tf2onnx not installed. Install with: pip install tf2onnx")
            raise

    def _validate_onnx(self, onnx_path: str):
        """Validate ONNX model and check for unsupported operators."""
        try:
            import onnx
            from onnx import checker
            
            logger.info("Validating ONNX model...")
            model = onnx.load(onnx_path)
            checker.check_model(model)
            
            # Check for problematic operators
            ops = set()
            for node in model.graph.node:
                ops.add(node.op_type)
            
            problematic = ops.intersection(set(self.supported_ops['problematic']))
            if problematic:
                logger.warning(f"Found potentially problematic operators: {problematic}")
                logger.warning("These operators may require special handling in TensorRT")
            
            logger.info("✓ ONNX model validation passed")
            
        except ImportError:
            logger.warning("onnx package not available, skipping validation")
        except Exception as e:
            logger.error(f"ONNX validation failed: {e}")
            raise

    def convert_to_tensorrt(
        self,
        onnx_path: str,
        engine_path: str,
        fp16: bool = False,
        int8: bool = False,
        calibration_data: Optional[str] = None,
        workspace_size: int = 4096
    ) -> str:
        """
        Convert ONNX model to TensorRT engine.

        Args:
            onnx_path: Path to ONNX model
            engine_path: Path to save TensorRT engine
            fp16: Enable FP16 precision
            int8: Enable INT8 quantization
            calibration_data: Path to calibration data for INT8
            workspace_size: Maximum workspace size in MB

        Returns:
            Path to the TensorRT engine
        """
        logger.info(f"Building TensorRT engine: {onnx_path} -> {engine_path}")

        try:
            # Build trtexec command
            cmd = [
                'trtexec',
                f'--onnx={onnx_path}',
                f'--saveEngine={engine_path}',
                f'--workspace={workspace_size}',
                '--verbose'
            ]

            if fp16:
                cmd.append('--fp16')
                logger.info("FP16 precision enabled")

            if int8:
                cmd.append('--int8')
                logger.info("INT8 quantization enabled")
                if calibration_data:
                    cmd.append(f'--calib={calibration_data}')

            # Add dynamic shape profiles if configured
            if 'dynamic_shapes' in self.config:
                for profile in self.config['dynamic_shapes']:
                    cmd.append(f'--minShapes={profile["min"]}')
                    cmd.append(f'--optShapes={profile["opt"]}')
                    cmd.append(f'--maxShapes={profile["max"]}')

            logger.info(f"Running: {' '.join(cmd)}")
            
            # Execute trtexec
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False
            )

            if result.returncode != 0:
                logger.error(f"trtexec failed with return code {result.returncode}")
                logger.error(f"stdout: {result.stdout}")
                logger.error(f"stderr: {result.stderr}")
                raise RuntimeError("TensorRT engine build failed")

            logger.info(result.stdout)
            logger.info(f"✓ TensorRT engine built successfully: {engine_path}")
            
            return engine_path

        except FileNotFoundError:
            logger.error("trtexec not found. Make sure TensorRT is installed and in PATH")
            raise
        except Exception as e:
            logger.error(f"TensorRT conversion failed: {e}")
            raise

    def validate_model(self, original_path: str, engine_path: str):
        """
        Validate converted model against original.

        Args:
            original_path: Path to original model
            engine_path: Path to TensorRT engine
        """
        logger.info("Validating converted model...")
        logger.warning("Model validation not yet implemented")
        # TODO: Implement validation logic
        # - Load both models
        # - Run inference with same inputs
        # - Compare outputs
        # - Report accuracy metrics

    def _confirm_overwrite(self) -> bool:
        """Ask user to confirm file overwrite."""
        # In non-interactive mode, default to not overwriting
        return False
