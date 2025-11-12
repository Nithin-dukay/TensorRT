#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Triton Inference Server configuration generator."""

import os
import logging
import shutil
from typing import Optional, Dict, Any, List
from pathlib import Path


class TritonConfigGenerator:
    """Generate Triton Inference Server model repository and configurations."""
    
    def __init__(
        self,
        model_name: str,
        output_dir: str,
        config: Dict[str, Any],
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize Triton config generator.
        
        Args:
            model_name: Name of the model
            output_dir: Base output directory
            config: Configuration dictionary
            logger: Logger instance
        """
        self.model_name = model_name
        self.output_dir = output_dir
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        
        self.model_repo_path = os.path.join(output_dir, 'triton_model_repository')
        self.model_path = os.path.join(self.model_repo_path, model_name)
        self.model_version_path = os.path.join(self.model_path, '1')
    
    def create_model_repository(self, engine_path: str) -> str:
        """
        Create Triton model repository structure.
        
        Args:
            engine_path: Path to TensorRT engine file
            
        Returns:
            Path to model repository
        """
        self.logger.info(f"Creating Triton model repository: {self.model_repo_path}")
        
        # Create directory structure
        os.makedirs(self.model_version_path, exist_ok=True)
        
        # Copy engine file to model version directory
        engine_filename = 'model.plan'
        dest_engine_path = os.path.join(self.model_version_path, engine_filename)
        
        self.logger.info(f"Copying engine to: {dest_engine_path}")
        shutil.copy2(engine_path, dest_engine_path)
        
        # Generate config.pbtxt
        config_path = os.path.join(self.model_path, 'config.pbtxt')
        self._generate_config_pbtxt(config_path)
        
        self.logger.info(f"Model repository created: {self.model_repo_path}")
        return self.model_repo_path
    
    def _generate_config_pbtxt(self, output_path: str) -> None:
        """Generate Triton config.pbtxt file."""
        triton_config = self.config.get('triton', {})
        model_config = self.config.get('model', {})
        
        # Get configuration parameters
        max_batch_size = triton_config.get('max_batch_size', 0)
        platform = 'tensorrt_plan'
        
        # Get input/output specifications
        inputs = self._get_input_specs()
        outputs = self._get_output_specs()
        
        # Get instance group configuration
        instance_groups = triton_config.get('instance_group', [
            {'count': 1, 'kind': 'KIND_GPU'}
        ])
        
        # Get dynamic batching configuration
        dynamic_batching = triton_config.get('dynamic_batching', {})
        
        # Get optimization configuration
        optimization = triton_config.get('optimization', {})
        
        # Generate config content
        config_content = self._build_config_content(
            max_batch_size=max_batch_size,
            platform=platform,
            inputs=inputs,
            outputs=outputs,
            instance_groups=instance_groups,
            dynamic_batching=dynamic_batching,
            optimization=optimization,
        )
        
        # Write config file
        with open(output_path, 'w') as f:
            f.write(config_content)
        
        self.logger.info(f"Generated config.pbtxt: {output_path}")
    
    def _get_input_specs(self) -> List[Dict[str, Any]]:
        """Get input specifications from config."""
        model_config = self.config.get('model', {})
        triton_config = self.config.get('triton', {})
        
        # Try to get from triton config first
        if 'inputs' in triton_config:
            return triton_config['inputs']
        
        # Try to infer from model config
        input_names = model_config.get('input_names', ['input'])
        
        # Default input spec
        inputs = []
        for name in input_names:
            inputs.append({
                'name': name,
                'data_type': 'TYPE_FP32',
                'dims': [-1],  # Dynamic dimension
            })
        
        return inputs
    
    def _get_output_specs(self) -> List[Dict[str, Any]]:
        """Get output specifications from config."""
        model_config = self.config.get('model', {})
        triton_config = self.config.get('triton', {})
        
        # Try to get from triton config first
        if 'outputs' in triton_config:
            return triton_config['outputs']
        
        # Try to infer from model config
        output_names = model_config.get('output_names', ['output'])
        
        # Default output spec
        outputs = []
        for name in output_names:
            outputs.append({
                'name': name,
                'data_type': 'TYPE_FP32',
                'dims': [-1],  # Dynamic dimension
            })
        
        return outputs
    
    def _build_config_content(
        self,
        max_batch_size: int,
        platform: str,
        inputs: List[Dict[str, Any]],
        outputs: List[Dict[str, Any]],
        instance_groups: List[Dict[str, Any]],
        dynamic_batching: Dict[str, Any],
        optimization: Dict[str, Any],
    ) -> str:
        """Build config.pbtxt content."""
        lines = []
        
        # Basic configuration
        lines.append(f'name: "{self.model_name}"')
        lines.append(f'platform: "{platform}"')
        lines.append(f'max_batch_size: {max_batch_size}')
        lines.append('')
        
        # Input specifications
        for input_spec in inputs:
            lines.append('input [')
            lines.append('  {')
            lines.append(f'    name: "{input_spec["name"]}"')
            lines.append(f'    data_type: {input_spec["data_type"]}')
            dims_str = ', '.join(map(str, input_spec['dims']))
            lines.append(f'    dims: [ {dims_str} ]')
            
            # Optional reshape
            if 'reshape' in input_spec:
                reshape_str = ', '.join(map(str, input_spec['reshape']))
                lines.append(f'    reshape: {{ shape: [ {reshape_str} ] }}')
            
            lines.append('  }')
            lines.append(']')
        
        lines.append('')
        
        # Output specifications
        for output_spec in outputs:
            lines.append('output [')
            lines.append('  {')
            lines.append(f'    name: "{output_spec["name"]}"')
            lines.append(f'    data_type: {output_spec["data_type"]}')
            dims_str = ', '.join(map(str, output_spec['dims']))
            lines.append(f'    dims: [ {dims_str} ]')
            
            # Optional reshape
            if 'reshape' in output_spec:
                reshape_str = ', '.join(map(str, output_spec['reshape']))
                lines.append(f'    reshape: {{ shape: [ {reshape_str} ] }}')
            
            lines.append('  }')
            lines.append(']')
        
        lines.append('')
        
        # Instance group configuration
        for instance_group in instance_groups:
            lines.append('instance_group [')
            lines.append('  {')
            lines.append(f'    count: {instance_group.get("count", 1)}')
            lines.append(f'    kind: {instance_group.get("kind", "KIND_GPU")}')
            
            if 'gpus' in instance_group:
                gpus_str = ', '.join(map(str, instance_group['gpus']))
                lines.append(f'    gpus: [ {gpus_str} ]')
            
            lines.append('  }')
            lines.append(']')
        
        lines.append('')
        
        # Dynamic batching
        if dynamic_batching:
            lines.append('dynamic_batching {')
            
            if 'preferred_batch_size' in dynamic_batching:
                batch_sizes = dynamic_batching['preferred_batch_size']
                batch_str = ', '.join(map(str, batch_sizes))
                lines.append(f'  preferred_batch_size: [ {batch_str} ]')
            
            if 'max_queue_delay_microseconds' in dynamic_batching:
                delay = dynamic_batching['max_queue_delay_microseconds']
                lines.append(f'  max_queue_delay_microseconds: {delay}')
            
            lines.append('}')
            lines.append('')
        
        # Optimization
        if optimization:
            lines.append('optimization {')
            
            if 'priority' in optimization:
                lines.append(f'  priority: {optimization["priority"]}')
            
            if 'cuda' in optimization:
                cuda_config = optimization['cuda']
                lines.append('  cuda {')
                
                if 'graphs' in cuda_config:
                    lines.append(f'    graphs: {str(cuda_config["graphs"]).lower()}')
                
                if 'busy_wait_events' in cuda_config:
                    lines.append(f'    busy_wait_events: {str(cuda_config["busy_wait_events"]).lower()}')
                
                lines.append('  }')
            
            lines.append('}')
            lines.append('')
        
        return '\n'.join(lines)
    
    def validate_repository(self) -> bool:
        """
        Validate model repository structure.
        
        Returns:
            True if valid, False otherwise
        """
        # Check model directory exists
        if not os.path.exists(self.model_path):
            self.logger.error(f"Model directory not found: {self.model_path}")
            return False
        
        # Check config.pbtxt exists
        config_path = os.path.join(self.model_path, 'config.pbtxt')
        if not os.path.exists(config_path):
            self.logger.error(f"config.pbtxt not found: {config_path}")
            return False
        
        # Check version directory exists
        if not os.path.exists(self.model_version_path):
            self.logger.error(f"Version directory not found: {self.model_version_path}")
            return False
        
        # Check model file exists
        model_file = os.path.join(self.model_version_path, 'model.plan')
        if not os.path.exists(model_file):
            self.logger.error(f"Model file not found: {model_file}")
            return False
        
        self.logger.info("Model repository validation successful")
        return True
    
    def generate_client_example(self, output_path: Optional[str] = None) -> str:
        """
        Generate example client code for testing.
        
        Args:
            output_path: Path to save client example
            
        Returns:
            Path to generated client example
        """
        if output_path is None:
            output_path = os.path.join(self.output_dir, 'client_example.py')
        
        client_code = self._build_client_code()
        
        with open(output_path, 'w') as f:
            f.write(client_code)
        
        self.logger.info(f"Generated client example: {output_path}")
        return output_path
    
    def _build_client_code(self) -> str:
        """Build example client code."""
        triton_config = self.config.get('triton', {})
        inputs = self._get_input_specs()
        outputs = self._get_output_specs()
        
        code = f'''#!/usr/bin/env python3
"""
Example Triton Inference Server client for {self.model_name}
"""

import numpy as np
import tritonclient.http as httpclient
from tritonclient.utils import InferenceServerException

# Configuration
TRITON_URL = "localhost:8000"
MODEL_NAME = "{self.model_name}"
MODEL_VERSION = "1"

def main():
    # Create client
    try:
        triton_client = httpclient.InferenceServerClient(url=TRITON_URL)
    except Exception as e:
        print(f"Failed to create client: {{e}}")
        return
    
    # Check server health
    if not triton_client.is_server_live():
        print("Server is not live")
        return
    
    if not triton_client.is_server_ready():
        print("Server is not ready")
        return
    
    # Check model status
    if not triton_client.is_model_ready(MODEL_NAME, MODEL_VERSION):
        print(f"Model {{MODEL_NAME}} is not ready")
        return
    
    print(f"Server and model {{MODEL_NAME}} are ready")
    
    # Prepare inputs
    inputs = []
'''
        
        # Add input preparation
        for i, input_spec in enumerate(inputs):
            name = input_spec['name']
            dtype = self._triton_dtype_to_numpy(input_spec['data_type'])
            
            code += f'''    
    # Input {i}: {name}
    input_data_{i} = np.random.randn(1, 3, 224, 224).astype({dtype})
    input_{i} = httpclient.InferInput("{name}", input_data_{i}.shape, "{input_spec['data_type']}")
    input_{i}.set_data_from_numpy(input_data_{i})
    inputs.append(input_{i})
'''
        
        code += '''
    
    # Prepare outputs
    outputs = []
'''
        
        # Add output preparation
        for i, output_spec in enumerate(outputs):
            name = output_spec['name']
            code += f'''    output_{i} = httpclient.InferRequestedOutput("{name}")
    outputs.append(output_{i})
'''
        
        code += '''
    
    # Run inference
    try:
        results = triton_client.infer(
            model_name=MODEL_NAME,
            model_version=MODEL_VERSION,
            inputs=inputs,
            outputs=outputs
        )
        
        print("Inference successful!")
        
        # Get results
'''
        
        for i, output_spec in enumerate(outputs):
            name = output_spec['name']
            code += f'''        output_data_{i} = results.as_numpy("{name}")
        print(f"Output {i} ({name}) shape: {{output_data_{i}.shape}}")
'''
        
        code += '''        
    except InferenceServerException as e:
        print(f"Inference failed: {e}")

if __name__ == "__main__":
    main()
'''
        
        return code
    
    def _triton_dtype_to_numpy(self, triton_dtype: str) -> str:
        """Convert Triton data type to numpy dtype string."""
        dtype_map = {
            'TYPE_FP32': 'np.float32',
            'TYPE_FP16': 'np.float16',
            'TYPE_INT32': 'np.int32',
            'TYPE_INT64': 'np.int64',
            'TYPE_UINT8': 'np.uint8',
            'TYPE_INT8': 'np.int8',
        }
        return dtype_map.get(triton_dtype, 'np.float32')
