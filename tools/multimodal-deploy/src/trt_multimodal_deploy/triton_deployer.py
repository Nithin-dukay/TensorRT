"""
SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Triton Server Deployment Module
Handles deployment of TensorRT engines to Triton Inference Server
"""

import logging
import os
import shutil
from pathlib import Path
from typing import Optional, Dict, Any, List
import json

logger = logging.getLogger(__name__)


class TritonDeployer:
    """Deploys TensorRT engines to Triton Inference Server."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize Triton deployer.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.triton_config = config.get('triton', {})
        
    def deploy(
        self,
        engine_path: Path,
        model_repo: Path,
        model_name: Optional[str] = None,
        http_port: int = 8000,
        grpc_port: int = 8001,
        metrics_port: int = 8002,
    ) -> Path:
        """
        Deploy TensorRT engine to Triton Server.
        
        Args:
            engine_path: Path to TensorRT engine
            model_repo: Triton model repository path
            model_name: Model name (default: derived from engine)
            http_port: HTTP endpoint port
            grpc_port: gRPC endpoint port
            metrics_port: Metrics endpoint port
            
        Returns:
            Path to model repository
        """
        model_repo = Path(model_repo)
        model_repo.mkdir(parents=True, exist_ok=True)
        
        if model_name is None:
            model_name = engine_path.stem
        
        logger.info(f"Deploying model: {model_name}")
        logger.info(f"Model repository: {model_repo}")
        
        # Create model directory structure
        model_dir = model_repo / model_name
        version_dir = model_dir / "1"
        version_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy engine to model repository
        engine_dest = version_dir / "model.plan"
        logger.info(f"Copying engine to: {engine_dest}")
        shutil.copy2(engine_path, engine_dest)
        
        # Generate Triton config
        config_path = model_dir / "config.pbtxt"
        self._generate_triton_config(
            config_path,
            model_name,
            engine_path
        )
        
        logger.info(f"✓ Model deployed to Triton repository")
        logger.info(f"  Model name: {model_name}")
        logger.info(f"  Version: 1")
        logger.info(f"  Engine: {engine_dest}")
        logger.info(f"  Config: {config_path}")
        
        # Generate deployment instructions
        self._generate_deployment_instructions(
            model_repo,
            model_name,
            http_port,
            grpc_port,
            metrics_port
        )
        
        return model_repo
    
    def _generate_triton_config(
        self,
        config_path: Path,
        model_name: str,
        engine_path: Path
    ):
        """Generate Triton model configuration."""
        logger.info("Generating Triton configuration...")
        
        # Try to extract engine information
        input_configs = []
        output_configs = []
        
        try:
            import tensorrt as trt
            
            TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
            runtime = trt.Runtime(TRT_LOGGER)
            
            with open(engine_path, 'rb') as f:
                engine = runtime.deserialize_cuda_engine(f.read())
            
            if engine:
                # Extract input/output information
                for i in range(engine.num_bindings):
                    binding_name = engine.get_binding_name(i)
                    binding_shape = engine.get_binding_shape(i)
                    binding_dtype = engine.get_binding_dtype(i)
                    is_input = engine.binding_is_input(i)
                    
                    # Convert TensorRT dtype to Triton dtype
                    dtype_map = {
                        trt.DataType.FLOAT: "TYPE_FP32",
                        trt.DataType.HALF: "TYPE_FP16",
                        trt.DataType.INT8: "TYPE_INT8",
                        trt.DataType.INT32: "TYPE_INT32",
                        trt.DataType.BOOL: "TYPE_BOOL",
                    }
                    
                    triton_dtype = dtype_map.get(binding_dtype, "TYPE_FP32")
                    
                    # Convert shape (handle dynamic dimensions)
                    shape_str = " ".join([str(d) if d > 0 else "-1" for d in binding_shape])
                    
                    config_entry = {
                        'name': binding_name,
                        'data_type': triton_dtype,
                        'dims': shape_str,
                    }
                    
                    if is_input:
                        input_configs.append(config_entry)
                    else:
                        output_configs.append(config_entry)
                
                logger.info(f"✓ Extracted {len(input_configs)} inputs and {len(output_configs)} outputs")
                
        except Exception as e:
            logger.warning(f"Could not extract engine info: {e}")
            logger.warning("Using default configuration")
            
            # Default configuration
            input_configs = [{
                'name': 'input',
                'data_type': 'TYPE_FP32',
                'dims': '-1 -1',
            }]
            output_configs = [{
                'name': 'output',
                'data_type': 'TYPE_FP32',
                'dims': '-1 -1',
            }]
        
        # Generate config.pbtxt
        config_content = self._create_config_pbtxt(
            model_name,
            input_configs,
            output_configs
        )
        
        with open(config_path, 'w') as f:
            f.write(config_content)
        
        logger.info(f"✓ Configuration saved to: {config_path}")
    
    def _create_config_pbtxt(
        self,
        model_name: str,
        input_configs: List[Dict],
        output_configs: List[Dict]
    ) -> str:
        """Create Triton config.pbtxt content."""
        
        config = f'''name: "{model_name}"
platform: "tensorrt_plan"
max_batch_size: 8
default_model_filename: "model.plan"

'''
        
        # Add input configurations
        for input_cfg in input_configs:
            config += f'''input [
  {{
    name: "{input_cfg['name']}"
    data_type: {input_cfg['data_type']}
    dims: [ {input_cfg['dims']} ]
  }}
]

'''
        
        # Add output configurations
        for output_cfg in output_configs:
            config += f'''output [
  {{
    name: "{output_cfg['name']}"
    data_type: {output_cfg['data_type']}
    dims: [ {output_cfg['dims']} ]
  }}
]

'''
        
        # Add instance group for GPU
        config += '''instance_group [
  {
    count: 1
    kind: KIND_GPU
    gpus: [ 0 ]
  }
]

# Dynamic batching configuration
dynamic_batching {
  preferred_batch_size: [ 1, 2, 4, 8 ]
  max_queue_delay_microseconds: 100
}

# Optimization
optimization {
  cuda {
    graphs: true
  }
}
'''
        
        return config
    
    def _generate_deployment_instructions(
        self,
        model_repo: Path,
        model_name: str,
        http_port: int,
        grpc_port: int,
        metrics_port: int
    ):
        """Generate deployment instructions and scripts."""
        
        # Create start script
        start_script = model_repo / "start_triton.sh"
        
        script_content = f'''#!/bin/bash
# Triton Server Startup Script
# Generated by TensorRT Multi-Modal Deployment Tool

echo "Starting Triton Inference Server..."
echo "Model Repository: {model_repo.absolute()}"
echo "HTTP Port: {http_port}"
echo "gRPC Port: {grpc_port}"
echo "Metrics Port: {metrics_port}"
echo ""

# Check if running in Docker
if [ -f /.dockerenv ]; then
    echo "Running in Docker container"
    TRITON_CMD="tritonserver"
else
    echo "Running on host system"
    # Adjust this if tritonserver is in a different location
    TRITON_CMD="tritonserver"
fi

# Start Triton Server
$TRITON_CMD \\
    --model-repository={model_repo.absolute()} \\
    --http-port={http_port} \\
    --grpc-port={grpc_port} \\
    --metrics-port={metrics_port} \\
    --log-verbose=1 \\
    --strict-model-config=false

echo ""
echo "Triton Server stopped"
'''
        
        with open(start_script, 'w') as f:
            f.write(script_content)
        
        start_script.chmod(0o755)
        logger.info(f"✓ Start script created: {start_script}")
        
        # Create Docker run command
        docker_cmd = model_repo / "docker_run.sh"
        
        docker_content = f'''#!/bin/bash
# Docker Run Command for Triton Server
# Generated by TensorRT Multi-Modal Deployment Tool

docker run --gpus all --rm \\
    -p {http_port}:{http_port} \\
    -p {grpc_port}:{grpc_port} \\
    -p {metrics_port}:{metrics_port} \\
    -v {model_repo.absolute()}:/models \\
    nvcr.io/nvidia/tritonserver:24.11-py3 \\
    tritonserver \\
        --model-repository=/models \\
        --http-port={http_port} \\
        --grpc-port={grpc_port} \\
        --metrics-port={metrics_port} \\
        --log-verbose=1
'''
        
        with open(docker_cmd, 'w') as f:
            f.write(docker_content)
        
        docker_cmd.chmod(0o755)
        logger.info(f"✓ Docker run script created: {docker_cmd}")
        
        # Create test client script
        test_script = model_repo / "test_client.py"
        
        test_content = f'''#!/usr/bin/env python3
"""
Test client for Triton Inference Server
Generated by TensorRT Multi-Modal Deployment Tool
"""

import numpy as np
import sys

try:
    import tritonclient.http as httpclient
except ImportError:
    print("Error: tritonclient not installed")
    print("Install with: pip install tritonclient[all]")
    sys.exit(1)

def test_inference():
    """Test inference with Triton Server."""
    
    # Create client
    client = httpclient.InferenceServerClient(url="localhost:{http_port}")
    
    # Check server health
    if not client.is_server_live():
        print("Error: Triton Server is not live")
        return False
    
    print("✓ Triton Server is live")
    
    if not client.is_server_ready():
        print("Error: Triton Server is not ready")
        return False
    
    print("✓ Triton Server is ready")
    
    # Check model
    if not client.is_model_ready("{model_name}"):
        print(f"Error: Model '{model_name}' is not ready")
        return False
    
    print(f"✓ Model '{model_name}' is ready")
    
    # Get model metadata
    metadata = client.get_model_metadata("{model_name}")
    print(f"\\nModel Metadata:")
    print(f"  Name: {{metadata['name']}}")
    print(f"  Versions: {{metadata['versions']}}")
    print(f"  Platform: {{metadata['platform']}}")
    
    # Get model config
    config = client.get_model_config("{model_name}")
    print(f"\\nModel Config:")
    print(f"  Max Batch Size: {{config['config']['max_batch_size']}}")
    
    print("\\n✓ All tests passed!")
    print(f"\\nServer endpoints:")
    print(f"  HTTP: http://localhost:{http_port}")
    print(f"  gRPC: localhost:{grpc_port}")
    print(f"  Metrics: http://localhost:{metrics_port}/metrics")
    
    return True

if __name__ == "__main__":
    try:
        success = test_inference()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"Error: {{e}}")
        sys.exit(1)
'''
        
        with open(test_script, 'w') as f:
            f.write(test_content)
        
        test_script.chmod(0o755)
        logger.info(f"✓ Test client created: {test_script}")
        
        # Create README
        readme = model_repo / "README.md"
        
        readme_content = f'''# Triton Inference Server Deployment

Model: **{model_name}**

## Quick Start

### Option 1: Docker (Recommended)

```bash
# Run Triton Server in Docker
./docker_run.sh
```

### Option 2: Native

```bash
# Run Triton Server natively
./start_triton.sh
```

## Testing

```bash
# Install test dependencies
pip install tritonclient[all]

# Run test client
python test_client.py
```

## Endpoints

- **HTTP**: http://localhost:{http_port}
- **gRPC**: localhost:{grpc_port}
- **Metrics**: http://localhost:{metrics_port}/metrics

## Model Information

- **Repository**: {model_repo.absolute()}
- **Model Name**: {model_name}
- **Version**: 1
- **Platform**: TensorRT

## Client Examples

### Python (HTTP)

```python
import tritonclient.http as httpclient
import numpy as np

client = httpclient.InferenceServerClient(url="localhost:{http_port}")

# Prepare input
input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
inputs = [httpclient.InferInput("input", input_data.shape, "FP32")]
inputs[0].set_data_from_numpy(input_data)

# Run inference
outputs = [httpclient.InferRequestedOutput("output")]
response = client.infer("{model_name}", inputs, outputs=outputs)

# Get result
output_data = response.as_numpy("output")
print(output_data)
```

### cURL

```bash
# Health check
curl http://localhost:{http_port}/v2/health/ready

# Model status
curl http://localhost:{http_port}/v2/models/{model_name}

# Model metadata
curl http://localhost:{http_port}/v2/models/{model_name}/config
```

## Troubleshooting

### Server won't start
- Check GPU availability: `nvidia-smi`
- Verify model repository structure
- Check logs for errors

### Model not loading
- Verify engine file exists: `{model_name}/1/model.plan`
- Check config.pbtxt syntax
- Review Triton logs

## Documentation

- [Triton Server Documentation](https://docs.nvidia.com/deeplearning/triton-inference-server/)
- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
'''
        
        with open(readme, 'w') as f:
            f.write(readme_content)
        
        logger.info(f"✓ README created: {readme}")
