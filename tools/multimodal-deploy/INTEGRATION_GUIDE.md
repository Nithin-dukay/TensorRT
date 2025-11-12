# Integration Guide

This guide explains how to integrate the TensorRT Multi-Modal Deployment Tool into your existing workflows and applications.

## Table of Contents

- [Python API Integration](#python-api-integration)
- [CI/CD Integration](#cicd-integration)
- [Cloud Platform Integration](#cloud-platform-integration)
- [Custom Model Integration](#custom-model-integration)
- [Production Deployment](#production-deployment)

## Python API Integration

### Basic Workflow

```python
from multimodal_deploy import (
    ModelLoader,
    ONNXExporter,
    TRTBuilder,
    TritonConfigGenerator,
    Logger
)

# Initialize logger
logger = Logger()

# Step 1: Load model
model_loader = ModelLoader(logger=logger)
model, processor, config = model_loader.load_from_huggingface(
    model_name="openai/whisper-large-v3",
    trust_remote_code=False
)

# Step 2: Export to ONNX (requires model-specific implementation)
# For pre-exported ONNX models, skip this step

# Step 3: Build TensorRT engine
trt_builder = TRTBuilder(logger=logger)
engine_path = trt_builder.build_engine(
    onnx_path="whisper.onnx",
    engine_path="whisper.plan",
    precision="fp16",
    max_workspace_size=4 * (1 << 30)
)

# Step 4: Create Triton configuration
engine_info = trt_builder.get_engine_info(engine_path)
triton_gen = TritonConfigGenerator(logger=logger)
triton_gen.create_model_repository(
    repo_path="./triton_repo",
    model_name="whisper",
    engine_path=engine_path,
    engine_info=engine_info,
    max_batch_size=16,
    dynamic_batching=True
)

logger.success("Deployment complete!")
```

### Advanced Usage

#### Custom Optimization Profiles

```python
from multimodal_deploy import TRTBuilder

builder = TRTBuilder()

# Define custom optimization profiles
profiles = [
    {
        "input_ids": (
            (1, 128),    # min shape
            (4, 512),    # optimal shape
            (16, 2048)   # max shape
        ),
        "attention_mask": (
            (1, 128),
            (4, 512),
            (16, 2048)
        )
    }
]

engine_path = builder.build_engine(
    onnx_path="model.onnx",
    engine_path="model.plan",
    precision="fp16",
    optimization_profiles=profiles
)
```

#### Benchmarking

```python
from multimodal_deploy import TRTBuilder

builder = TRTBuilder()

# Build engine
engine_path = builder.build_engine(...)

# Benchmark performance
results = builder.benchmark_engine(
    engine_path=engine_path,
    num_iterations=100,
    warmup_iterations=10
)

print(f"Mean latency: {results['mean_latency_ms']:.2f} ms")
print(f"Throughput: {results['throughput_fps']:.2f} FPS")
```

#### Ensemble Models

```python
from multimodal_deploy import TritonConfigGenerator

triton_gen = TritonConfigGenerator()

# Define ensemble pipeline
models = [
    {
        "name": "preprocessor",
        "inputs": [{"name": "raw_input", "dtype": "TYPE_STRING", "dims": [-1]}],
        "outputs": [{"name": "processed", "dtype": "TYPE_FP32", "dims": [512]}],
        "input_map": [{"key": "raw_input", "value": "INPUT"}],
        "output_map": [{"key": "processed", "value": "preprocessor_output"}]
    },
    {
        "name": "model",
        "inputs": [{"name": "input", "dtype": "TYPE_FP32", "dims": [512]}],
        "outputs": [{"name": "output", "dtype": "TYPE_FP32", "dims": [128]}],
        "input_map": [{"key": "input", "value": "preprocessor_output"}],
        "output_map": [{"key": "output", "value": "OUTPUT"}]
    }
]

triton_gen.create_ensemble_config(
    repo_path="./triton_repo",
    ensemble_name="pipeline",
    models=models
)
```

## CI/CD Integration

### GitHub Actions

```yaml
# .github/workflows/deploy-model.yml
name: Deploy Multi-Modal Model

on:
  push:
    branches: [ main ]
  workflow_dispatch:

jobs:
  deploy:
    runs-on: ubuntu-latest
    
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Docker Buildx
      uses: docker/setup-buildx-action@v2
    
    - name: Build deployment image
      run: |
        docker build -f docker/multimodal-builder.Dockerfile \
          -t tensorrt-multimodal-builder:latest .
    
    - name: Deploy model
      run: |
        docker run --gpus all \
          -v $(pwd)/models:/models \
          -v $(pwd)/output:/output \
          tensorrt-multimodal-builder:latest \
          trt-multimodal-deploy \
            --config configs/whisper.yaml \
            --onnx-path /models/whisper.onnx \
            --enable-triton \
            --output-dir /output
    
    - name: Upload artifacts
      uses: actions/upload-artifact@v3
      with:
        name: deployment-artifacts
        path: output/
```

### GitLab CI

```yaml
# .gitlab-ci.yml
stages:
  - build
  - deploy

build-image:
  stage: build
  script:
    - docker build -f docker/multimodal-builder.Dockerfile -t $CI_REGISTRY_IMAGE:latest .
    - docker push $CI_REGISTRY_IMAGE:latest

deploy-model:
  stage: deploy
  script:
    - docker run --gpus all
        -v $CI_PROJECT_DIR/models:/models
        -v $CI_PROJECT_DIR/output:/output
        $CI_REGISTRY_IMAGE:latest
        trt-multimodal-deploy
          --config configs/whisper.yaml
          --onnx-path /models/whisper.onnx
          --enable-triton
          --output-dir /output
  artifacts:
    paths:
      - output/
```

## Cloud Platform Integration

### AWS

#### Using EC2 with GPU

```bash
# Launch EC2 instance with GPU (e.g., g5.xlarge)
# Install NVIDIA drivers and Docker

# Deploy using Docker Compose
git clone https://github.com/NVIDIA/TensorRT.git
cd TensorRT/docker
docker-compose -f docker-compose.multimodal.yml up -d

# Deploy model
docker exec -it trt-model-builder bash
trt-multimodal-deploy --config /opt/multimodal-deploy/configs/whisper.yaml \
                      --onnx-path /workspace/whisper.onnx \
                      --enable-triton \
                      --output-dir /triton_repo
```

#### Using ECS with Triton

```json
{
  "family": "triton-multimodal",
  "containerDefinitions": [
    {
      "name": "triton-server",
      "image": "tensorrt-multimodal-deploy:latest",
      "memory": 16384,
      "cpu": 4,
      "essential": true,
      "portMappings": [
        {"containerPort": 8000, "protocol": "tcp"},
        {"containerPort": 8001, "protocol": "tcp"},
        {"containerPort": 8002, "protocol": "tcp"}
      ],
      "command": [
        "tritonserver",
        "--model-repository=/models"
      ],
      "mountPoints": [
        {
          "sourceVolume": "models",
          "containerPath": "/models"
        }
      ],
      "resourceRequirements": [
        {
          "type": "GPU",
          "value": "1"
        }
      ]
    }
  ]
}
```

### Google Cloud Platform

#### Using GKE with GPU

```yaml
# deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: triton-multimodal
spec:
  replicas: 1
  selector:
    matchLabels:
      app: triton-multimodal
  template:
    metadata:
      labels:
        app: triton-multimodal
    spec:
      containers:
      - name: triton-server
        image: tensorrt-multimodal-deploy:latest
        command: ["tritonserver", "--model-repository=/models"]
        ports:
        - containerPort: 8000
        - containerPort: 8001
        - containerPort: 8002
        resources:
          limits:
            nvidia.com/gpu: 1
        volumeMounts:
        - name: models
          mountPath: /models
      volumes:
      - name: models
        persistentVolumeClaim:
          claimName: models-pvc
---
apiVersion: v1
kind: Service
metadata:
  name: triton-service
spec:
  selector:
    app: triton-multimodal
  ports:
  - name: http
    port: 8000
    targetPort: 8000
  - name: grpc
    port: 8001
    targetPort: 8001
  - name: metrics
    port: 8002
    targetPort: 8002
  type: LoadBalancer
```

### Azure

#### Using AKS with GPU

```bash
# Create AKS cluster with GPU nodes
az aks create \
  --resource-group myResourceGroup \
  --name myAKSCluster \
  --node-count 1 \
  --node-vm-size Standard_NC6s_v3 \
  --enable-cluster-autoscaler \
  --min-count 1 \
  --max-count 3

# Deploy Triton
kubectl apply -f deployment.yaml
```

## Custom Model Integration

### Adding a New Model

1. **Create model configuration:**

```yaml
# configs/my_model.yaml
model: "organization/my-model"
model_name: "my-model"
trust_remote_code: true

onnx:
  opset_version: 17
  dynamic_axes:
    batch: 0
  input_names: ["input"]
  output_names: ["output"]

tensorrt:
  precision: "fp16"
  workspace_size: 4
  optimization_profiles:
    - name: "default"
      inputs:
        input:
          shape: [1, 512]
          dynamic_axes: [0, 1]
          min_shape: [1, 128]
          opt_shape: [1, 512]
          max_shape: [4, 2048]

triton:
  enable: true
  max_batch_size: 8
  instance_count: 1
  dynamic_batching: true
```

2. **Export model to ONNX:**

```python
import torch
from transformers import AutoModel

# Load model
model = AutoModel.from_pretrained("organization/my-model")
model.eval()

# Create dummy input
dummy_input = torch.zeros(1, 512, dtype=torch.long)

# Export to ONNX
torch.onnx.export(
    model,
    dummy_input,
    "my_model.onnx",
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {0: "batch", 1: "sequence"},
        "output": {0: "batch", 1: "sequence"}
    },
    opset_version=17
)
```

3. **Deploy:**

```bash
trt-multimodal-deploy \
  --config configs/my_model.yaml \
  --onnx-path my_model.onnx \
  --enable-triton
```

### Custom Preprocessing/Postprocessing

```python
# custom_pipeline.py
from multimodal_deploy import TritonConfigGenerator

# Create preprocessing model (Python backend)
preprocess_config = """
name: "preprocess"
backend: "python"
max_batch_size: 16

input [
  {
    name: "raw_text"
    data_type: TYPE_STRING
    dims: [ -1 ]
  }
]

output [
  {
    name: "input_ids"
    data_type: TYPE_INT32
    dims: [ -1 ]
  }
]

instance_group [
  {
    count: 1
    kind: KIND_CPU
  }
]
"""

# Save preprocessing config
with open("triton_repo/preprocess/config.pbtxt", "w") as f:
    f.write(preprocess_config)

# Create preprocessing implementation
preprocess_impl = """
import triton_python_backend_utils as pb_utils
from transformers import AutoTokenizer

class TritonPythonModel:
    def initialize(self, args):
        self.tokenizer = AutoTokenizer.from_pretrained("model-name")
    
    def execute(self, requests):
        responses = []
        for request in requests:
            text = pb_utils.get_input_tensor_by_name(request, "raw_text")
            text = text.as_numpy()[0].decode('utf-8')
            
            tokens = self.tokenizer(text, return_tensors="np")
            input_ids = tokens["input_ids"]
            
            output_tensor = pb_utils.Tensor("input_ids", input_ids)
            responses.append(pb_utils.InferenceResponse([output_tensor]))
        
        return responses
"""

# Save implementation
with open("triton_repo/preprocess/1/model.py", "w") as f:
    f.write(preprocess_impl)
```

## Production Deployment

### High Availability Setup

```yaml
# docker-compose-ha.yml
version: '3.8'

services:
  triton-1:
    image: tensorrt-multimodal-deploy:latest
    command: tritonserver --model-repository=/models
    volumes:
      - ./triton_repo:/models
    deploy:
      resources:
        reservations:
          devices:
            - capabilities: [gpu]
              device_ids: ['0']
  
  triton-2:
    image: tensorrt-multimodal-deploy:latest
    command: tritonserver --model-repository=/models
    volumes:
      - ./triton_repo:/models
    deploy:
      resources:
        reservations:
          devices:
            - capabilities: [gpu]
              device_ids: ['1']
  
  nginx:
    image: nginx:latest
    ports:
      - "8000:8000"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf
    depends_on:
      - triton-1
      - triton-2
```

### Monitoring and Logging

```python
# monitoring.py
import requests
import time
from prometheus_client import start_http_server, Gauge

# Prometheus metrics
latency_gauge = Gauge('triton_inference_latency_ms', 'Inference latency in milliseconds')
throughput_gauge = Gauge('triton_inference_throughput_fps', 'Inference throughput in FPS')

def collect_metrics():
    """Collect metrics from Triton Server"""
    response = requests.get('http://localhost:8002/metrics')
    metrics = response.text
    
    # Parse and update Prometheus metrics
    # ... parsing logic ...
    
    return metrics

if __name__ == '__main__':
    start_http_server(9090)
    
    while True:
        collect_metrics()
        time.sleep(10)
```

### Auto-scaling

```yaml
# kubernetes-hpa.yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: triton-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: triton-multimodal
  minReplicas: 1
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Pods
    pods:
      metric:
        name: triton_queue_time
      target:
        type: AverageValue
        averageValue: "100"
```

## Best Practices

1. **Version Control**: Keep model versions in separate directories
2. **Testing**: Always test in staging before production
3. **Monitoring**: Set up comprehensive monitoring and alerting
4. **Backup**: Regularly backup model repositories
5. **Security**: Use authentication and encryption for production deployments
6. **Documentation**: Document model-specific requirements and configurations

## Support

For integration support:
- Check [README.md](README.md) for basic usage
- See [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for common issues
- Visit [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
