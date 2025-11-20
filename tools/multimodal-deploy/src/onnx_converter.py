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

"""ONNX conversion utilities"""

import os
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import torch
import onnx
from onnx import checker, shape_inference

logger = logging.getLogger(__name__)


class ONNXConverter:
    """Handles PyTorch to ONNX conversion"""
    
    def __init__(self, output_dir: str):
        """
        Initialize ONNXConverter
        
        Args:
            output_dir: Directory to save ONNX models
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def convert_to_onnx(
        self,
        model: torch.nn.Module,
        model_name: str,
        input_shapes: Dict[str, Tuple[int, ...]],
        input_names: List[str],
        output_names: List[str],
        dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None,
        opset_version: int = 17
    ) -> str:
        """
        Convert PyTorch model to ONNX
        
        Args:
            model: PyTorch model
            model_name: Name for the output ONNX file
            input_shapes: Dictionary mapping input names to shapes
            input_names: List of input tensor names
            output_names: List of output tensor names
            dynamic_axes: Dynamic axes specification for variable-length inputs
            opset_version: ONNX opset version
            
        Returns:
            Path to the generated ONNX file
        """
        logger.info(f"Converting model to ONNX: {model_name}")
        
        onnx_path = self.output_dir / f"{model_name}.onnx"
        
        try:
            # Create dummy inputs
            dummy_inputs = {}
            for name, shape in input_shapes.items():
                if name in input_names:
                    dummy_inputs[name] = torch.randn(*shape)
            
            # Convert to tuple if multiple inputs
            if len(dummy_inputs) == 1:
                dummy_input = list(dummy_inputs.values())[0]
            else:
                dummy_input = tuple(dummy_inputs.values())
            
            # Set up dynamic axes if not provided
            if dynamic_axes is None:
                dynamic_axes = {}
                for name in input_names:
                    dynamic_axes[name] = {0: "batch_size"}
                for name in output_names:
                    dynamic_axes[name] = {0: "batch_size"}
            
            logger.info(f"Input shapes: {input_shapes}")
            logger.info(f"Dynamic axes: {dynamic_axes}")
            
            # Export to ONNX
            torch.onnx.export(
                model,
                dummy_input,
                str(onnx_path),
                export_params=True,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                verbose=False
            )
            
            logger.info(f"ONNX model exported to: {onnx_path}")
            
            # Validate ONNX model
            self.validate_onnx(str(onnx_path))
            
            return str(onnx_path)
            
        except Exception as e:
            logger.error(f"Failed to convert model to ONNX: {e}")
            raise
    
    def validate_onnx(self, onnx_path: str) -> bool:
        """
        Validate ONNX model
        
        Args:
            onnx_path: Path to ONNX model file
            
        Returns:
            True if validation succeeds
        """
        logger.info(f"Validating ONNX model: {onnx_path}")
        
        try:
            # Load and check model
            model = onnx.load(onnx_path)
            checker.check_model(model)
            
            # Infer shapes
            model_with_shapes = shape_inference.infer_shapes(model)
            
            logger.info("ONNX model validation successful")
            
            # Log model info
            self._log_model_info(model_with_shapes)
            
            return True
            
        except Exception as e:
            logger.error(f"ONNX model validation failed: {e}")
            raise
    
    def _log_model_info(self, model: onnx.ModelProto):
        """Log ONNX model information"""
        logger.info("ONNX Model Information:")
        logger.info(f"  IR Version: {model.ir_version}")
        logger.info(f"  Producer: {model.producer_name} {model.producer_version}")
        logger.info(f"  Opset: {model.opset_import[0].version}")
        
        graph = model.graph
        logger.info(f"  Inputs ({len(graph.input)}):")
        for inp in graph.input:
            shape = [dim.dim_value if dim.dim_value > 0 else dim.dim_param 
                    for dim in inp.type.tensor_type.shape.dim]
            logger.info(f"    - {inp.name}: {shape}")
        
        logger.info(f"  Outputs ({len(graph.output)}):")
        for out in graph.output:
            shape = [dim.dim_value if dim.dim_value > 0 else dim.dim_param 
                    for dim in out.type.tensor_type.shape.dim]
            logger.info(f"    - {out.name}: {shape}")
    
    def optimize_onnx(self, onnx_path: str) -> str:
        """
        Optimize ONNX model
        
        Args:
            onnx_path: Path to ONNX model file
            
        Returns:
            Path to optimized ONNX file
        """
        logger.info(f"Optimizing ONNX model: {onnx_path}")
        
        try:
            import onnxruntime as ort
            from onnxruntime.transformers import optimizer
            
            optimized_path = onnx_path.replace(".onnx", "_optimized.onnx")
            
            # Use ONNX Runtime optimizer
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_options.optimized_model_filepath = optimized_path
            
            # Create session to trigger optimization
            ort.InferenceSession(onnx_path, sess_options, providers=['CPUExecutionProvider'])
            
            logger.info(f"Optimized ONNX model saved to: {optimized_path}")
            return optimized_path
            
        except Exception as e:
            logger.warning(f"ONNX optimization failed, using original model: {e}")
            return onnx_path
