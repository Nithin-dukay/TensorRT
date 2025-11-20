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

"""Validation utilities for models and deployments"""

import os
import logging
import time
from typing import Dict, Any, Optional
import numpy as np

logger = logging.getLogger(__name__)


class Validator:
    """Validates models and deployments"""
    
    def __init__(self):
        """Initialize Validator"""
        pass
    
    def validate_onnx_compatibility(self, onnx_path: str) -> Dict[str, Any]:
        """
        Validate ONNX model compatibility with TensorRT
        
        Args:
            onnx_path: Path to ONNX model
            
        Returns:
            Dictionary with validation results
        """
        logger.info(f"Validating ONNX compatibility: {onnx_path}")
        
        results = {
            "compatible": True,
            "warnings": [],
            "errors": [],
            "unsupported_ops": []
        }
        
        try:
            import onnx
            from onnx import checker
            
            # Load model
            model = onnx.load(onnx_path)
            
            # Check model
            try:
                checker.check_model(model)
            except Exception as e:
                results["errors"].append(f"ONNX model check failed: {e}")
                results["compatible"] = False
            
            # Check for known unsupported operators
            unsupported_ops = ["OneHot", "IsNan", "NonMaxSuppression", "TopK"]
            
            for node in model.graph.node:
                if node.op_type in unsupported_ops:
                    results["unsupported_ops"].append(node.op_type)
                    results["warnings"].append(
                        f"Operator '{node.op_type}' may not be fully supported in TensorRT"
                    )
            
            if results["unsupported_ops"]:
                logger.warning(f"Found potentially unsupported operators: {results['unsupported_ops']}")
            
            # Check opset version
            opset_version = model.opset_import[0].version
            if opset_version < 11:
                results["warnings"].append(
                    f"ONNX opset version {opset_version} is old. Consider using opset 13 or higher."
                )
            
            logger.info("ONNX compatibility validation completed")
            
        except Exception as e:
            logger.error(f"ONNX compatibility validation failed: {e}")
            results["errors"].append(str(e))
            results["compatible"] = False
        
        return results
    
    def validate_triton_deployment(
        self,
        model_name: str,
        triton_url: str = "localhost:8000",
        timeout: int = 60
    ) -> Dict[str, Any]:
        """
        Validate Triton deployment
        
        Args:
            model_name: Name of the model
            triton_url: Triton server URL
            timeout: Timeout in seconds
            
        Returns:
            Dictionary with validation results
        """
        logger.info(f"Validating Triton deployment for: {model_name}")
        
        results = {
            "server_live": False,
            "server_ready": False,
            "model_ready": False,
            "model_metadata": None,
            "errors": []
        }
        
        try:
            import tritonclient.http as httpclient
            
            # Create client
            triton_client = httpclient.InferenceServerClient(url=triton_url)
            
            # Wait for server to be ready
            start_time = time.time()
            while time.time() - start_time < timeout:
                try:
                    if triton_client.is_server_live():
                        results["server_live"] = True
                        logger.info("Triton server is live")
                        break
                except Exception:
                    time.sleep(1)
            
            if not results["server_live"]:
                results["errors"].append("Triton server is not live")
                return results
            
            # Check if server is ready
            if triton_client.is_server_ready():
                results["server_ready"] = True
                logger.info("Triton server is ready")
            else:
                results["errors"].append("Triton server is not ready")
                return results
            
            # Wait for model to be ready
            start_time = time.time()
            while time.time() - start_time < timeout:
                try:
                    if triton_client.is_model_ready(model_name):
                        results["model_ready"] = True
                        logger.info(f"Model '{model_name}' is ready")
                        break
                except Exception:
                    time.sleep(1)
            
            if not results["model_ready"]:
                results["errors"].append(f"Model '{model_name}' is not ready")
                return results
            
            # Get model metadata
            try:
                metadata = triton_client.get_model_metadata(model_name)
                results["model_metadata"] = {
                    "name": metadata.name,
                    "versions": metadata.versions,
                    "platform": metadata.platform,
                    "inputs": [{"name": inp.name, "shape": inp.shape, "datatype": inp.datatype} 
                              for inp in metadata.inputs],
                    "outputs": [{"name": out.name, "shape": out.shape, "datatype": out.datatype} 
                               for out in metadata.outputs]
                }
                logger.info(f"Model metadata retrieved successfully")
            except Exception as e:
                results["errors"].append(f"Failed to get model metadata: {e}")
            
            logger.info("Triton deployment validation completed successfully")
            
        except ImportError:
            logger.error("tritonclient not installed. Install with: pip install tritonclient[all]")
            results["errors"].append("tritonclient not installed")
        except Exception as e:
            logger.error(f"Triton deployment validation failed: {e}")
            results["errors"].append(str(e))
        
        return results
    
    def validate_inference(
        self,
        model_name: str,
        inputs: Dict[str, np.ndarray],
        triton_url: str = "localhost:8000"
    ) -> Dict[str, Any]:
        """
        Validate inference with sample inputs
        
        Args:
            model_name: Name of the model
            inputs: Dictionary of input tensors
            triton_url: Triton server URL
            
        Returns:
            Dictionary with validation results
        """
        logger.info(f"Validating inference for: {model_name}")
        
        results = {
            "success": False,
            "latency_ms": None,
            "outputs": None,
            "errors": []
        }
        
        try:
            import tritonclient.http as httpclient
            
            triton_client = httpclient.InferenceServerClient(url=triton_url)
            
            # Prepare inputs
            triton_inputs = []
            for name, data in inputs.items():
                inp = httpclient.InferInput(name, data.shape, str(data.dtype).upper())
                inp.set_data_from_numpy(data, binary_data=True)
                triton_inputs.append(inp)
            
            # Get output names from metadata
            metadata = triton_client.get_model_metadata(model_name)
            triton_outputs = [
                httpclient.InferRequestedOutput(out.name, binary_data=True)
                for out in metadata.outputs
            ]
            
            # Run inference
            start_time = time.time()
            response = triton_client.infer(
                model_name=model_name,
                inputs=triton_inputs,
                outputs=triton_outputs
            )
            latency = (time.time() - start_time) * 1000
            
            results["latency_ms"] = latency
            results["success"] = True
            
            # Get outputs
            outputs = {}
            for out in metadata.outputs:
                outputs[out.name] = response.as_numpy(out.name)
            
            results["outputs"] = outputs
            
            logger.info(f"Inference validation successful. Latency: {latency:.2f}ms")
            
        except Exception as e:
            logger.error(f"Inference validation failed: {e}")
            results["errors"].append(str(e))
        
        return results
    
    def check_system_requirements(self) -> Dict[str, Any]:
        """
        Check system requirements for deployment
        
        Returns:
            Dictionary with system information
        """
        logger.info("Checking system requirements")
        
        info = {
            "cuda_available": False,
            "tensorrt_available": False,
            "triton_available": False,
            "gpu_info": [],
            "warnings": []
        }
        
        # Check CUDA
        try:
            import torch
            if torch.cuda.is_available():
                info["cuda_available"] = True
                info["cuda_version"] = torch.version.cuda
                info["gpu_count"] = torch.cuda.device_count()
                info["gpu_info"] = [
                    {
                        "id": i,
                        "name": torch.cuda.get_device_name(i),
                        "memory_gb": torch.cuda.get_device_properties(i).total_memory / 1e9
                    }
                    for i in range(torch.cuda.device_count())
                ]
                logger.info(f"CUDA available: {info['cuda_version']}")
            else:
                info["warnings"].append("CUDA not available")
        except ImportError:
            info["warnings"].append("PyTorch not installed")
        
        # Check TensorRT
        try:
            import tensorrt as trt
            info["tensorrt_available"] = True
            info["tensorrt_version"] = trt.__version__
            logger.info(f"TensorRT available: {info['tensorrt_version']}")
        except ImportError:
            info["warnings"].append("TensorRT not installed")
        
        # Check Triton client
        try:
            import tritonclient
            info["triton_available"] = True
            logger.info("Triton client available")
        except ImportError:
            info["warnings"].append("Triton client not installed")
        
        return info
