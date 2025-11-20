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

"""Triton Inference Server configuration generator"""

import os
import logging
import shutil
from pathlib import Path
from typing import Dict, Any, List, Tuple

logger = logging.getLogger(__name__)


class TritonConfigGenerator:
    """Generates Triton model repository and configuration"""
    
    def __init__(self, model_repository: str):
        """
        Initialize TritonConfigGenerator
        
        Args:
            model_repository: Path to Triton model repository
        """
        self.model_repository = Path(model_repository)
        self.model_repository.mkdir(parents=True, exist_ok=True)
        
    def create_model_repository(
        self,
        model_name: str,
        engine_path: str,
        inputs: List[Dict[str, Any]],
        outputs: List[Dict[str, Any]],
        max_batch_size: int = 0,
        instance_group: Optional[List[Dict[str, Any]]] = None,
        dynamic_batching: Optional[Dict[str, Any]] = None,
        optimization: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Create Triton model repository structure
        
        Args:
            model_name: Name of the model
            engine_path: Path to TensorRT engine file
            inputs: List of input specifications
            outputs: List of output specifications
            max_batch_size: Maximum batch size (0 for dynamic)
            instance_group: Instance group configuration
            dynamic_batching: Dynamic batching configuration
            optimization: Optimization configuration
            
        Returns:
            Path to model directory in repository
        """
        logger.info(f"Creating Triton model repository for: {model_name}")
        
        # Create model directory structure
        model_dir = self.model_repository / model_name
        version_dir = model_dir / "1"
        version_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy engine file
        engine_dest = version_dir / "model.plan"
        shutil.copy2(engine_path, engine_dest)
        logger.info(f"Copied engine to: {engine_dest}")
        
        # Generate config.pbtxt
        config_path = model_dir / "config.pbtxt"
        config_content = self._generate_config(
            model_name=model_name,
            inputs=inputs,
            outputs=outputs,
            max_batch_size=max_batch_size,
            instance_group=instance_group,
            dynamic_batching=dynamic_batching,
            optimization=optimization
        )
        
        with open(config_path, 'w') as f:
            f.write(config_content)
        
        logger.info(f"Generated config at: {config_path}")
        logger.info(f"Model repository created at: {model_dir}")
        
        return str(model_dir)
    
    def _generate_config(
        self,
        model_name: str,
        inputs: List[Dict[str, Any]],
        outputs: List[Dict[str, Any]],
        max_batch_size: int = 0,
        instance_group: Optional[List[Dict[str, Any]]] = None,
        dynamic_batching: Optional[Dict[str, Any]] = None,
        optimization: Optional[Dict[str, Any]] = None
    ) -> str:
        """Generate Triton config.pbtxt content"""
        
        config_lines = [
            f'name: "{model_name}"',
            'platform: "tensorrt_plan"',
            f'max_batch_size: {max_batch_size}',
            ''
        ]
        
        # Add inputs
        for inp in inputs:
            config_lines.append('input [')
            config_lines.append('  {')
            config_lines.append(f'    name: "{inp["name"]}"')
            config_lines.append(f'    data_type: {self._get_triton_dtype(inp["dtype"])}')
            config_lines.append(f'    dims: [ {", ".join(map(str, inp["dims"]))} ]')
            
            if "reshape" in inp:
                config_lines.append(f'    reshape {{ shape: [ {", ".join(map(str, inp["reshape"]))} ] }}')
            
            config_lines.append('  }')
            config_lines.append(']')
        
        # Add outputs
        for out in outputs:
            config_lines.append('output [')
            config_lines.append('  {')
            config_lines.append(f'    name: "{out["name"]}"')
            config_lines.append(f'    data_type: {self._get_triton_dtype(out["dtype"])}')
            config_lines.append(f'    dims: [ {", ".join(map(str, out["dims"]))} ]')
            
            if "reshape" in out:
                config_lines.append(f'    reshape {{ shape: [ {", ".join(map(str, out["reshape"]))} ] }}')
            
            config_lines.append('  }')
            config_lines.append(']')
        
        # Add instance group
        if instance_group:
            config_lines.append('')
            config_lines.append('instance_group [')
            for group in instance_group:
                config_lines.append('  {')
                config_lines.append(f'    count: {group.get("count", 1)}')
                config_lines.append(f'    kind: {group.get("kind", "KIND_GPU")}')
                if "gpus" in group:
                    config_lines.append(f'    gpus: [ {", ".join(map(str, group["gpus"]))} ]')
                config_lines.append('  }')
            config_lines.append(']')
        
        # Add dynamic batching
        if dynamic_batching:
            config_lines.append('')
            config_lines.append('dynamic_batching {')
            if "preferred_batch_size" in dynamic_batching:
                sizes = ", ".join(map(str, dynamic_batching["preferred_batch_size"]))
                config_lines.append(f'  preferred_batch_size: [ {sizes} ]')
            if "max_queue_delay_microseconds" in dynamic_batching:
                config_lines.append(f'  max_queue_delay_microseconds: {dynamic_batching["max_queue_delay_microseconds"]}')
            config_lines.append('}')
        
        # Add optimization
        if optimization:
            config_lines.append('')
            config_lines.append('optimization {')
            if "cuda" in optimization:
                config_lines.append('  cuda {')
                if "graphs" in optimization["cuda"]:
                    config_lines.append(f'    graphs: {optimization["cuda"]["graphs"]}')
                config_lines.append('  }')
            config_lines.append('}')
        
        return '\n'.join(config_lines) + '\n'
    
    def _get_triton_dtype(self, dtype: str) -> str:
        """Convert dtype string to Triton data type"""
        dtype_map = {
            "float32": "TYPE_FP32",
            "float16": "TYPE_FP16",
            "int32": "TYPE_INT32",
            "int64": "TYPE_INT64",
            "int8": "TYPE_INT8",
            "uint8": "TYPE_UINT8",
            "bool": "TYPE_BOOL",
        }
        return dtype_map.get(dtype.lower(), "TYPE_FP32")
    
    def generate_client_example(
        self,
        model_name: str,
        inputs: List[Dict[str, Any]],
        outputs: List[Dict[str, Any]],
        output_path: str
    ):
        """
        Generate example Triton client code
        
        Args:
            model_name: Name of the model
            inputs: List of input specifications
            outputs: List of output specifications
            output_path: Path to save client example
        """
        logger.info(f"Generating Triton client example: {output_path}")
        
        client_code = f'''#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""
Example Triton client for {model_name}
"""

import numpy as np
import tritonclient.http as httpclient
from tritonclient.utils import triton_to_np_dtype

# Setup connection to Triton Inference Server
triton_client = httpclient.InferenceServerClient(url="localhost:8000")

# Check server health
if triton_client.is_server_live():
    print("Triton server is live")
else:
    print("Triton server is not responding")
    exit(1)

# Check if model is ready
if triton_client.is_model_ready("{model_name}"):
    print(f"Model '{model_name}' is ready")
else:
    print(f"Model '{model_name}' is not ready")
    exit(1)

# Prepare inputs
'''
        
        for inp in inputs:
            client_code += f'''
# Input: {inp["name"]}
{inp["name"]}_data = np.random.randn(*{inp["dims"]}).astype(np.{inp["dtype"]})
{inp["name"]}_input = httpclient.InferInput("{inp["name"]}", {inp["name"]}_data.shape, "{inp["dtype"].upper()}")
{inp["name"]}_input.set_data_from_numpy({inp["name"]}_data, binary_data=True)
'''
        
        client_code += f'''
# Prepare outputs
'''
        
        for out in outputs:
            client_code += f'''{out["name"]}_output = httpclient.InferRequestedOutput("{out["name"]}", binary_data=True)
'''
        
        input_names = ", ".join([f'{inp["name"]}_input' for inp in inputs])
        output_names = ", ".join([f'{out["name"]}_output' for out in outputs])
        
        client_code += f'''
# Send inference request
results = triton_client.infer(
    model_name="{model_name}",
    inputs=[{input_names}],
    outputs=[{output_names}]
)

# Get results
'''
        
        for out in outputs:
            client_code += f'''{out["name"]}_result = results.as_numpy("{out["name"]}")
print(f"{out["name"]} shape: {{{out["name"]}_result.shape}}")
print(f"{out["name"]} sample: {{{out["name"]}_result.flatten()[:5]}}")
'''
        
        with open(output_path, 'w') as f:
            f.write(client_code)
        
        os.chmod(output_path, 0o755)
        logger.info(f"Client example saved to: {output_path}")
