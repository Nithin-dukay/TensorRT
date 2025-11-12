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
Triton Inference Server deployment and configuration
"""

import os
import shutil
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)


class TritonDeployer:
    """Handles deployment of TensorRT models to Triton Inference Server."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the Triton deployer.

        Args:
            config: Configuration dictionary
        """
        self.config = config

    def deploy(
        self,
        engine_path: str,
        model_repo: str,
        model_name: str,
        version: str = "1",
        max_batch_size: int = 8,
        instance_count: int = 1
    ):
        """
        Deploy TensorRT engine to Triton model repository.

        Args:
            engine_path: Path to TensorRT engine
            model_repo: Path to Triton model repository
            model_name: Name of the model in Triton
            version: Model version
            max_batch_size: Maximum batch size
            instance_count: Number of model instances
        """
        logger.info(f"Deploying model to Triton: {model_name}")

        # Create model directory structure
        model_dir = Path(model_repo) / model_name
        version_dir = model_dir / version
        version_dir.mkdir(parents=True, exist_ok=True)

        # Copy engine to version directory
        engine_dest = version_dir / "model.plan"
        shutil.copy(engine_path, engine_dest)
        logger.info(f"Copied engine to: {engine_dest}")

        # Generate config.pbtxt
        config_path = model_dir / "config.pbtxt"
        config_content = self._generate_config(
            model_name,
            max_batch_size,
            instance_count
        )
        
        with open(config_path, 'w') as f:
            f.write(config_content)
        
        logger.info(f"Generated Triton config: {config_path}")
        logger.info("✓ Model deployed to Triton repository")

    def _generate_config(
        self,
        model_name: str,
        max_batch_size: int,
        instance_count: int
    ) -> str:
        """
        Generate Triton model configuration.

        Args:
            model_name: Name of the model
            max_batch_size: Maximum batch size
            instance_count: Number of model instances

        Returns:
            Configuration content as string
        """
        # Get input/output configuration from config
        inputs = self.config.get('inputs', [])
        outputs = self.config.get('outputs', [])

        # Generate input configurations
        input_configs = []
        for i, inp in enumerate(inputs):
            name = inp.get('name', f'input_{i}')
            dtype = inp.get('dtype', 'TYPE_FP32')
            dims = inp.get('dims', [-1])
            
            input_config = f"""
input [
  {{
    name: "{name}"
    data_type: {dtype}
    dims: [{', '.join(map(str, dims))}]
  }}
]"""
            input_configs.append(input_config)

        # Generate output configurations
        output_configs = []
        for i, out in enumerate(outputs):
            name = out.get('name', f'output_{i}')
            dtype = out.get('dtype', 'TYPE_FP32')
            dims = out.get('dims', [-1])
            
            output_config = f"""
output [
  {{
    name: "{name}"
    data_type: {dtype}
    dims: [{', '.join(map(str, dims))}]
  }}
]"""
            output_configs.append(output_config)

        # Build complete configuration
        config = f"""name: "{model_name}"
platform: "tensorrt_plan"
max_batch_size: {max_batch_size}
{''.join(input_configs)}
{''.join(output_configs)}

instance_group [
  {{
    count: {instance_count}
    kind: KIND_GPU
  }}
]

dynamic_batching {{
  preferred_batch_size: [ 1, 2, 4, 8 ]
  max_queue_delay_microseconds: 100
}}

optimization {{
  cuda {{
    graphs: true
  }}
}}
"""
        return config

    def generate_client_example(
        self,
        model_name: str,
        output_path: str
    ):
        """
        Generate example client code for the deployed model.

        Args:
            model_name: Name of the deployed model
            output_path: Path to save the example client code
        """
        client_code = f'''#!/usr/bin/env python3
"""
Example Triton client for {model_name}
"""

import numpy as np
import tritonclient.http as httpclient
from tritonclient.utils import InferenceServerException

def main():
    # Create Triton client
    triton_client = httpclient.InferenceServerClient(url="localhost:8000")
    
    # Check if model is ready
    if not triton_client.is_model_ready("{model_name}"):
        print("Model is not ready")
        return
    
    # Get model metadata
    metadata = triton_client.get_model_metadata("{model_name}")
    print(f"Model metadata: {{metadata}}")
    
    # Prepare input data (example)
    # TODO: Replace with actual input data
    input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
    
    # Create input object
    inputs = [
        httpclient.InferInput("input_0", input_data.shape, "FP32")
    ]
    inputs[0].set_data_from_numpy(input_data)
    
    # Create output object
    outputs = [
        httpclient.InferRequestedOutput("output_0")
    ]
    
    # Perform inference
    try:
        response = triton_client.infer(
            "{model_name}",
            inputs=inputs,
            outputs=outputs
        )
        
        # Get output
        output_data = response.as_numpy("output_0")
        print(f"Output shape: {{output_data.shape}}")
        print(f"Output: {{output_data}}")
        
    except InferenceServerException as e:
        print(f"Inference failed: {{e}}")

if __name__ == "__main__":
    main()
'''
        
        with open(output_path, 'w') as f:
            f.write(client_code)
        
        os.chmod(output_path, 0o755)
        logger.info(f"Generated client example: {output_path}")

    def validate_deployment(
        self,
        model_repo: str,
        model_name: str
    ) -> bool:
        """
        Validate that the model is properly deployed.

        Args:
            model_repo: Path to Triton model repository
            model_name: Name of the model

        Returns:
            True if deployment is valid, False otherwise
        """
        model_dir = Path(model_repo) / model_name
        
        # Check if model directory exists
        if not model_dir.exists():
            logger.error(f"Model directory not found: {model_dir}")
            return False
        
        # Check if config.pbtxt exists
        config_path = model_dir / "config.pbtxt"
        if not config_path.exists():
            logger.error(f"Config file not found: {config_path}")
            return False
        
        # Check if at least one version exists
        version_dirs = [d for d in model_dir.iterdir() if d.is_dir() and d.name.isdigit()]
        if not version_dirs:
            logger.error(f"No version directories found in: {model_dir}")
            return False
        
        # Check if engine file exists in version directory
        for version_dir in version_dirs:
            engine_path = version_dir / "model.plan"
            if not engine_path.exists():
                logger.error(f"Engine file not found: {engine_path}")
                return False
        
        logger.info("✓ Deployment validation passed")
        return True

    def start_triton_server(
        self,
        model_repo: str,
        http_port: int = 8000,
        grpc_port: int = 8001,
        metrics_port: int = 8002
    ):
        """
        Start Triton Inference Server (for Docker deployment).

        Args:
            model_repo: Path to model repository
            http_port: HTTP port
            grpc_port: gRPC port
            metrics_port: Metrics port
        """
        logger.info("Starting Triton Inference Server...")
        logger.info(f"Model repository: {model_repo}")
        logger.info(f"HTTP port: {http_port}")
        logger.info(f"gRPC port: {grpc_port}")
        logger.info(f"Metrics port: {metrics_port}")
        
        # This would typically be called from Docker entrypoint
        # The actual server start command would be:
        # tritonserver --model-repository={model_repo} --http-port={http_port} ...
        
        logger.warning("Triton server start should be called from Docker container")
