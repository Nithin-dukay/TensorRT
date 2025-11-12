#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Model Validator Module

Provides validation and health check utilities for deployed models.
"""

import logging
import time
from typing import Dict, List, Optional, Any, Tuple
import numpy as np

logger = logging.getLogger(__name__)


class ModelValidator:
    """Validates models and deployment configurations."""
    
    def __init__(self):
        """Initialize Model Validator."""
        pass
    
    def validate_onnx_model(self, onnx_path: str) -> Tuple[bool, List[str]]:
        """
        Validate ONNX model.
        
        Args:
            onnx_path: Path to ONNX model
            
        Returns:
            Tuple of (is_valid, list of issues)
        """
        issues = []
        
        try:
            import onnx
            from onnx import checker, shape_inference
            
            logger.info(f"Validating ONNX model: {onnx_path}")
            
            # Load model
            model = onnx.load(onnx_path)
            
            # Check model
            try:
                checker.check_model(model)
                logger.info("✓ ONNX model structure is valid")
            except Exception as e:
                issues.append(f"Model structure validation failed: {e}")
            
            # Check for shape inference
            try:
                inferred_model = shape_inference.infer_shapes(model)
                logger.info("✓ Shape inference successful")
            except Exception as e:
                issues.append(f"Shape inference failed: {e}")
            
            # Check inputs and outputs
            if len(model.graph.input) == 0:
                issues.append("Model has no inputs defined")
            else:
                logger.info(f"✓ Model has {len(model.graph.input)} input(s)")
            
            if len(model.graph.output) == 0:
                issues.append("Model has no outputs defined")
            else:
                logger.info(f"✓ Model has {len(model.graph.output)} output(s)")
            
            # Check for dynamic shapes
            has_dynamic = False
            for input_tensor in model.graph.input:
                for dim in input_tensor.type.tensor_type.shape.dim:
                    if dim.dim_value == 0 or dim.dim_param:
                        has_dynamic = True
                        break
            
            if has_dynamic:
                logger.info("ℹ Model has dynamic shapes (will require optimization profiles)")
            
            return len(issues) == 0, issues
            
        except Exception as e:
            issues.append(f"Failed to load ONNX model: {e}")
            return False, issues
    
    def validate_tensorrt_engine(self, engine_path: str) -> Tuple[bool, List[str]]:
        """
        Validate TensorRT engine.
        
        Args:
            engine_path: Path to TensorRT engine
            
        Returns:
            Tuple of (is_valid, list of issues)
        """
        issues = []
        
        try:
            import tensorrt as trt
            
            logger.info(f"Validating TensorRT engine: {engine_path}")
            
            TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
            runtime = trt.Runtime(TRT_LOGGER)
            
            # Load engine
            with open(engine_path, 'rb') as f:
                engine = runtime.deserialize_cuda_engine(f.read())
            
            if engine is None:
                issues.append("Failed to deserialize engine")
                return False, issues
            
            logger.info("✓ Engine loaded successfully")
            
            # Check bindings
            num_bindings = engine.num_bindings
            if num_bindings == 0:
                issues.append("Engine has no bindings")
            else:
                logger.info(f"✓ Engine has {num_bindings} binding(s)")
            
            # Check inputs and outputs
            num_inputs = sum(1 for i in range(num_bindings) if engine.binding_is_input(i))
            num_outputs = num_bindings - num_inputs
            
            logger.info(f"  - Inputs: {num_inputs}")
            logger.info(f"  - Outputs: {num_outputs}")
            
            if num_inputs == 0:
                issues.append("Engine has no input bindings")
            if num_outputs == 0:
                issues.append("Engine has no output bindings")
            
            return len(issues) == 0, issues
            
        except ImportError:
            issues.append("TensorRT Python package not available")
            logger.warning("TensorRT validation skipped (package not installed)")
            return True, issues  # Don't fail if TensorRT not available
        except Exception as e:
            issues.append(f"Engine validation failed: {e}")
            return False, issues
    
    def validate_triton_config(self, config_path: str) -> Tuple[bool, List[str]]:
        """
        Validate Triton model configuration.
        
        Args:
            config_path: Path to config.pbtxt
            
        Returns:
            Tuple of (is_valid, list of issues)
        """
        issues = []
        
        try:
            logger.info(f"Validating Triton config: {config_path}")
            
            with open(config_path, 'r') as f:
                config_content = f.read()
            
            # Basic validation checks
            required_fields = ['name:', 'platform:', 'input', 'output']
            for field in required_fields:
                if field not in config_content:
                    issues.append(f"Missing required field: {field}")
            
            if 'name:' in config_content:
                logger.info("✓ Model name defined")
            
            if 'platform:' in config_content:
                if 'tensorrt' in config_content.lower():
                    logger.info("✓ Platform set to TensorRT")
                else:
                    issues.append("Platform is not set to TensorRT")
            
            if 'input' in config_content:
                logger.info("✓ Input configuration present")
            
            if 'output' in config_content:
                logger.info("✓ Output configuration present")
            
            # Check for recommended optimizations
            if 'dynamic_batching' in config_content:
                logger.info("✓ Dynamic batching enabled")
            else:
                logger.info("ℹ Dynamic batching not configured (recommended for better throughput)")
            
            if 'optimization' in config_content:
                logger.info("✓ Optimization settings present")
            
            return len(issues) == 0, issues
            
        except Exception as e:
            issues.append(f"Config validation failed: {e}")
            return False, issues
    
    def test_triton_inference(
        self,
        model_name: str,
        triton_url: str = 'localhost:8001',
        test_inputs: Optional[Dict[str, np.ndarray]] = None,
        timeout: int = 30
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Test inference on deployed Triton model.
        
        Args:
            model_name: Name of the model in Triton
            triton_url: Triton server URL
            test_inputs: Dictionary of input tensors for testing
            timeout: Timeout in seconds
            
        Returns:
            Tuple of (success, results)
        """
        try:
            import tritonclient.grpc as grpcclient
            from tritonclient.utils import np_to_triton_dtype
            
            logger.info(f"Testing inference for model: {model_name}")
            logger.info(f"Triton server: {triton_url}")
            
            # Create client
            client = grpcclient.InferenceServerClient(url=triton_url)
            
            # Check if server is live
            if not client.is_server_live():
                return False, {'error': 'Triton server is not live'}
            
            logger.info("✓ Triton server is live")
            
            # Check if server is ready
            if not client.is_server_ready():
                return False, {'error': 'Triton server is not ready'}
            
            logger.info("✓ Triton server is ready")
            
            # Check if model is ready
            if not client.is_model_ready(model_name):
                return False, {'error': f'Model {model_name} is not ready'}
            
            logger.info(f"✓ Model {model_name} is ready")
            
            # Get model metadata
            metadata = client.get_model_metadata(model_name)
            logger.info(f"Model metadata: {metadata}")
            
            # Get model config
            config = client.get_model_config(model_name)
            logger.info(f"Model config retrieved")
            
            # Prepare test inputs if not provided
            if test_inputs is None:
                test_inputs = self._generate_test_inputs(metadata)
            
            # Create inference inputs
            inputs = []
            for input_name, input_data in test_inputs.items():
                input_obj = grpcclient.InferInput(
                    input_name,
                    input_data.shape,
                    np_to_triton_dtype(input_data.dtype)
                )
                input_obj.set_data_from_numpy(input_data)
                inputs.append(input_obj)
            
            # Run inference
            logger.info("Running test inference...")
            start_time = time.time()
            
            results = client.infer(
                model_name=model_name,
                inputs=inputs,
                timeout=timeout
            )
            
            inference_time = time.time() - start_time
            
            logger.info(f"✓ Inference successful (took {inference_time:.3f}s)")
            
            # Extract outputs
            outputs = {}
            for output in metadata.outputs:
                output_data = results.as_numpy(output.name)
                outputs[output.name] = {
                    'shape': output_data.shape,
                    'dtype': str(output_data.dtype),
                    'sample': output_data.flatten()[:5].tolist()  # First 5 values
                }
            
            return True, {
                'inference_time': inference_time,
                'outputs': outputs,
                'metadata': {
                    'name': metadata.name,
                    'versions': metadata.versions,
                    'platform': metadata.platform,
                }
            }
            
        except Exception as e:
            logger.error(f"Inference test failed: {e}")
            return False, {'error': str(e)}
    
    def _generate_test_inputs(self, metadata) -> Dict[str, np.ndarray]:
        """Generate random test inputs based on model metadata."""
        test_inputs = {}
        
        for input_info in metadata.inputs:
            # Create random input with appropriate shape
            shape = [1] + list(input_info.shape)  # Add batch dimension
            
            # Replace -1 (dynamic) with 1
            shape = [s if s > 0 else 1 for s in shape]
            
            # Generate random data
            if 'INT' in input_info.datatype:
                test_inputs[input_info.name] = np.random.randint(0, 100, shape).astype(np.int32)
            else:
                test_inputs[input_info.name] = np.random.randn(*shape).astype(np.float32)
        
        return test_inputs
    
    def run_health_check(
        self,
        onnx_path: Optional[str] = None,
        engine_path: Optional[str] = None,
        config_path: Optional[str] = None,
        triton_url: Optional[str] = None,
        model_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Run comprehensive health check.
        
        Args:
            onnx_path: Path to ONNX model
            engine_path: Path to TensorRT engine
            config_path: Path to Triton config
            triton_url: Triton server URL
            model_name: Model name in Triton
            
        Returns:
            Dictionary with health check results
        """
        results = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'checks': {}
        }
        
        # Validate ONNX model
        if onnx_path:
            is_valid, issues = self.validate_onnx_model(onnx_path)
            results['checks']['onnx'] = {
                'valid': is_valid,
                'issues': issues
            }
        
        # Validate TensorRT engine
        if engine_path:
            is_valid, issues = self.validate_tensorrt_engine(engine_path)
            results['checks']['tensorrt'] = {
                'valid': is_valid,
                'issues': issues
            }
        
        # Validate Triton config
        if config_path:
            is_valid, issues = self.validate_triton_config(config_path)
            results['checks']['triton_config'] = {
                'valid': is_valid,
                'issues': issues
            }
        
        # Test Triton inference
        if triton_url and model_name:
            success, test_results = self.test_triton_inference(model_name, triton_url)
            results['checks']['triton_inference'] = {
                'success': success,
                'results': test_results
            }
        
        # Overall status
        all_valid = all(
            check.get('valid', check.get('success', False))
            for check in results['checks'].values()
        )
        results['overall_status'] = 'PASSED' if all_valid else 'FAILED'
        
        return results
