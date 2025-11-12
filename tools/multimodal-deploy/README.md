# TensorRT Multi-Modal Model Deployment Tool

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![TensorRT](https://img.shields.io/badge/TensorRT-10.13.3.9-brightgreen.svg)](https://developer.nvidia.com/tensorrt)

**One-click containerized workflow for deploying multi-modal models through the ONNX → TensorRT → Triton Server pipeline.**

This tool addresses GitHub Issue #4640 by providing a production-grade, integrated solution for deploying multi-modal AI models (FLUX, Qwen-VL, LLaVA, Whisper, Wan2.2, etc.) with minimal manual configuration.

## 🚀 Features

- **One-Click Deployment**: Single command to convert and deploy models
- **Multi-Modal Support**: Pre-configured templates for popular models (FLUX, Qwen-VL, LLaVA, Whisper, Wan2.2)
- **Automated Pipeline**: Model → ONNX → TensorRT → Triton Server
- **Dynamic Shape Profiles**: Auto-detection and configuration of dynamic shapes
- **Quantization Support**: FP16 and INT8 precision modes
- **Triton Integration**: Automatic Triton Server model repository setup
- **Docker-First**: Fully containerized with CUDA, TensorRT, and Triton Server
- **Troubleshooting**: Built-in validation and error reporting

## 📋 Prerequisites

### Hardware
- NVIDIA GPU with compute capability 7.0+ (Volta, Turing, Ampere, Ada, Hopper, Blackwell)
- Recommended: H100/H200, RTX 5090, B200, B300, A100, RTX 4090

### Software
- Docker >= 19.03
- NVIDIA Container Toolkit
- CUDA 12.9 or 13.0 (included in Docker image)

## 🔧 Installation

### Option 1: Docker (Recommended)

```bash
# Clone the TensorRT repository
git clone https://github.com/NVIDIA/TensorRT.git
cd TensorRT/tools/multimodal-deploy

# Build the Docker image
docker build -t trt-multimodal:latest .

# Or use Docker Compose
docker-compose build
```

### Option 2: Native Installation

```bash
# Install TensorRT (see main TensorRT README)
pip install tensorrt

# Install the deployment tool
cd tools/multimodal-deploy
pip install -e .
```

## 🎯 Quick Start

### Example 1: Deploy FLUX Model with Docker

```bash
# One-click deployment with Docker Compose
MODEL_ID=black-forest-labs/FLUX.1-dev \
MODEL_TYPE=flux \
ENABLE_FP16=true \
docker-compose --profile auto-deploy up
```

The model will be automatically:
1. Downloaded from HuggingFace
2. Converted to ONNX
3. Optimized to TensorRT engine
4. Deployed to Triton Server

Access the server at:
- HTTP: `http://localhost:8000`
- gRPC: `localhost:8001`
- Metrics: `http://localhost:8002/metrics`

### Example 2: Deploy Whisper Model

```bash
docker run --rm --gpus all \
  -v $(pwd)/models:/models \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  trt-multimodal:latest \
  auto-deploy \
  --model openai/whisper-large-v3 \
  --model-type whisper \
  --fp16 \
  --auto-profiles
```

### Example 3: Convert Only (No Triton)

```bash
docker run --rm --gpus all \
  -v $(pwd)/models:/models \
  -v $(pwd)/output:/output \
  trt-multimodal:latest \
  convert \
  --model Qwen/Qwen2-VL-7B-Instruct \
  --model-type qwen-vl \
  --convert-only \
  --fp16 \
  --output-dir /output
```

### Example 4: Native CLI Usage

```bash
# Deploy with auto-configuration
trt-multimodal-deploy \
  --model liuhaotian/llava-v1.6-vicuna-7b \
  --model-type llava \
  --enable-triton \
  --auto-profiles \
  --fp16

# Deploy with custom configuration
trt-multimodal-deploy \
  --model my-custom-model \
  --config my_config.yaml \
  --enable-triton \
  --triton-model-repo ./triton_models

# INT8 quantization
trt-multimodal-deploy \
  --model openai/whisper-large-v3 \
  --int8 \
  --calibration-data ./calibration_data \
  --enable-triton
```

## 📁 Project Structure

```
multimodal-deploy/
├── bin/
│   └── trt-multimodal-deploy          # CLI entry point
├── multimodal_deploy/
│   ├── __init__.py
│   ├── cli.py                         # Command-line interface
│   ├── converter.py                   # Model conversion pipeline
│   ├── triton_deployer.py             # Triton Server integration
│   ├── config_manager.py              # Configuration management
│   └── utils.py                       # Utility functions
├── configs/
│   ├── flux.yaml                      # FLUX model template
│   ├── qwen-vl.yaml                   # Qwen-VL template
│   ├── llava.yaml                     # LLaVA template
│   ├── whisper.yaml                   # Whisper template
│   └── wan.yaml                       # Wan2.2 template
├── examples/
│   └── client_example.py              # Example Triton client
├── docs/
│   └── TROUBLESHOOTING.md             # Troubleshooting guide
├── Dockerfile                         # Multi-stage Docker build
├── docker-compose.yml                 # Docker Compose configuration
├── setup.py                           # Python package setup
├── requirements.txt                   # Python dependencies
└── README.md                          # This file
```

## 🔍 Supported Models

### Pre-configured Templates

| Model Type | Example Model | Template |
|------------|---------------|----------|
| **FLUX** | black-forest-labs/FLUX.1-dev | `flux.yaml` |
| **Qwen-VL** | Qwen/Qwen2-VL-7B-Instruct | `qwen-vl.yaml` |
| **LLaVA** | liuhaotian/llava-v1.6-vicuna-7b | `llava.yaml` |
| **Whisper** | openai/whisper-large-v3 | `whisper.yaml` |
| **Wan2.2** | Wan2.2 multi-modal | `wan.yaml` |

### Custom Models

For custom models, create a YAML configuration file:

```yaml
model:
  framework: pytorch
  type: custom
  precision: fp16

conversion:
  onnx:
    opset_version: 17
    dynamic_axes:
      input: {0: 'batch', 1: 'sequence'}
  
  tensorrt:
    workspace_size: 4096
    fp16: true
    int8: false

triton:
  platform: tensorrt_plan
  max_batch_size: 8
  instance_count: 1

inputs:
  - name: input
    dtype: TYPE_FP32
    dims: [-1]

outputs:
  - name: output
    dtype: TYPE_FP32
    dims: [-1]
```

## 🐳 Docker Usage

### Build Options

```bash
# Build with specific CUDA version
docker build --build-arg CUDA_VERSION=13.0.0 -t trt-multimodal:cuda13 .

# Build with specific Triton version
docker build --build-arg TRITON_VERSION=24.11 -t trt-multimodal:triton24.11 .
```

### Docker Compose Profiles

```bash
# Conversion only
docker-compose --profile convert up

# Auto-deployment with Triton
docker-compose --profile auto-deploy up

# Triton Server only (with pre-converted models)
docker-compose up triton-server
```

### Volume Mounts

- `/models`: Triton model repository
- `/configs`: Configuration files
- `/output`: Conversion output directory
- `/root/.cache/huggingface`: HuggingFace cache

## 📊 Performance Optimization

### FP16 Precision

```bash
trt-multimodal-deploy --model <model> --fp16 --enable-triton
```

Benefits:
- 2x faster inference
- 50% memory reduction
- Minimal accuracy loss

### INT8 Quantization

```bash
trt-multimodal-deploy \
  --model <model> \
  --int8 \
  --calibration-data ./calib_data \
  --enable-triton
```

Benefits:
- 4x faster inference
- 75% memory reduction
- Requires calibration data

### Dynamic Batching

Automatically enabled in Triton configuration for optimal throughput.

## 🔧 Advanced Configuration

### Custom Dynamic Shapes

```yaml
conversion:
  tensorrt:
    min_shapes:
      input: [1, 1, 224, 224]
    opt_shapes:
      input: [4, 3, 224, 224]
    max_shapes:
      input: [16, 3, 224, 224]
```

### Multiple GPU Instances

```yaml
triton:
  instance_count: 2  # Run 2 instances per GPU
```

### Custom Triton Configuration

The tool generates optimized `config.pbtxt` files with:
- Dynamic batching
- CUDA graph optimization
- Optimal instance placement

## 🧪 Testing

### Validate Deployment

```bash
# Check Triton server health
curl http://localhost:8000/v2/health/ready

# Get model metadata
curl http://localhost:8000/v2/models/<model_name>

# Run inference (see examples/client_example.py)
python examples/client_example.py
```

### Example Client

```python
import tritonclient.http as httpclient
import numpy as np

# Create client
client = httpclient.InferenceServerClient(url="localhost:8000")

# Prepare input
input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
inputs = [httpclient.InferInput("input", input_data.shape, "FP32")]
inputs[0].set_data_from_numpy(input_data)

# Inference
response = client.infer("model_name", inputs=inputs)
output = response.as_numpy("output")
```

## 🐛 Troubleshooting

See [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) for common issues and solutions.

### Common Issues

1. **ONNX Conversion Errors**: Unsupported operators (OneHot, IsNan)
   - Solution: Use model-specific export scripts or update ONNX opset

2. **TensorRT Build Failures**: Dynamic shape configuration
   - Solution: Use `--auto-profiles` or specify shapes in config

3. **Triton Deployment Issues**: Incorrect input/output configuration
   - Solution: Verify model metadata and update config.pbtxt

4. **CUDA Out of Memory**: Model too large
   - Solution: Reduce batch size, enable FP16/INT8, or use model parallelism

## 📚 Documentation

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [Triton Inference Server](https://github.com/triton-inference-server/server)
- [ONNX Documentation](https://onnx.ai/onnx/)
- [Troubleshooting Guide](docs/TROUBLESHOOTING.md)

## 🤝 Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](../../CONTRIBUTING.md) for guidelines.

## 📄 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](../../LICENSE) file for details.

## 🙏 Acknowledgments

- NVIDIA TensorRT Team
- NVIDIA Triton Team
- Community contributors

## 📞 Support

- GitHub Issues: [TensorRT Issues](https://github.com/NVIDIA/TensorRT/issues)
- Forums: [TensorRT Discussion Forums](https://devtalk.nvidia.com/default/board/304/tensorrt/)
- Email: tensorrt@nvidia.com

## 🗺️ Roadmap

- [ ] Support for more model architectures
- [ ] Automatic calibration data generation for INT8
- [ ] Multi-GPU deployment support
- [ ] Model ensemble pipelines
- [ ] Performance benchmarking tools
- [ ] Web UI for deployment management

---

**Built with ❤️ by NVIDIA CORPORATION**
