# TensorRT Multi-Modal Model Deployment Tool

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![TensorRT](https://img.shields.io/badge/TensorRT-10.13.3-green.svg)](https://developer.nvidia.com/tensorrt)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

A comprehensive, production-ready toolkit for deploying multi-modal models (FLUX, Qwen-VL, LLaVA, Whisper, etc.) through the **ONNX → TensorRT → Triton Server** pipeline with one-click containerized workflow.

## 🚀 Features

- **One-Click Deployment**: Automated end-to-end deployment from model to production
- **Multi-Modal Support**: Vision, Language, Speech, and Multi-Modal models
- **Containerized Workflow**: Docker-based deployment for reproducibility
- **Optimization Profiles**: Automatic dynamic shape profile generation
- **Triton Integration**: Production-ready Triton Inference Server configuration
- **Performance Benchmarking**: Built-in latency and throughput measurement
- **Operator Validation**: Automatic TensorRT operator compatibility checking
- **Flexible Configuration**: YAML-based configuration for popular models

## 📋 Table of Contents

- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Docker Deployment](#docker-deployment)
- [Configuration](#configuration)
- [Supported Models](#supported-models)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)

## 🔧 Prerequisites

### Hardware Requirements
- NVIDIA GPU with compute capability 7.5+ (Turing, Ampere, Ada, Hopper, Blackwell)
- Recommended: H100, H200, A100, RTX 4090, RTX 5090, B200, B300
- Minimum 16GB GPU memory (varies by model)

### Software Requirements
- NVIDIA Driver: 525.x or later
- CUDA: 12.x or 13.x
- Docker: 19.03+ (for containerized deployment)
- NVIDIA Container Toolkit (for Docker GPU support)

### Python Requirements (for native installation)
- Python 3.10, 3.11, or 3.12
- TensorRT 10.0.0+
- PyTorch 2.0.0+
- ONNX 1.14.0+

## 📦 Installation

### Option 1: Docker Installation (Recommended)

```bash
# Clone TensorRT repository
git clone https://github.com/NVIDIA/TensorRT.git
cd TensorRT

# Build Docker images
docker build -f docker/multimodal-builder.Dockerfile -t tensorrt-multimodal-builder:latest .
docker build -f docker/multimodal-deploy.Dockerfile -t tensorrt-multimodal-deploy:latest .

# Or use Docker Compose
cd docker
docker-compose -f docker-compose.multimodal.yml build
```

### Option 2: Native Installation

```bash
# Clone repository
git clone https://github.com/NVIDIA/TensorRT.git
cd TensorRT/tools/multimodal-deploy

# Install dependencies
pip install -r requirements.txt

# Install the tool
pip install -e .
```

## 🚀 Quick Start

### Using Pre-configured Models

```bash
# Deploy Whisper model using configuration file
trt-multimodal-deploy --config configs/whisper.yaml --onnx-path whisper.onnx

# Deploy FLUX model with Triton Server
trt-multimodal-deploy \
  --config configs/flux.yaml \
  --onnx-path flux.onnx \
  --enable-triton \
  --benchmark

# Deploy LLaVA with custom settings
trt-multimodal-deploy \
  --model llava-hf/llava-1.5-7b-hf \
  --onnx-path llava.onnx \
  --precision fp16 \
  --enable-triton \
  --max-batch-size 8
```

### Using Docker Compose (One-Click Deployment)

```bash
cd docker

# Start all services
docker-compose -f docker-compose.multimodal.yml up -d

# Access model builder container
docker exec -it trt-model-builder bash

# Inside container, deploy a model
trt-multimodal-deploy \
  --config /opt/multimodal-deploy/configs/whisper.yaml \
  --onnx-path /workspace/whisper.onnx \
  --enable-triton \
  --output-dir /workspace/deployment

# Triton Server will automatically serve the model
# Access at http://localhost:8000
```

## 📖 Usage

### Command Line Interface

```bash
trt-multimodal-deploy [OPTIONS]

Options:
  Model Source:
    --model TEXT              HuggingFace model identifier
    --model-path TEXT         Path to local model directory
    --config TEXT             Path to configuration YAML file

  Model Options:
    --model-name TEXT         Custom model name for deployment
    --revision TEXT           Model revision/commit hash
    --hf-token TEXT           HuggingFace API token
    --trust-remote-code       Trust remote code execution

  ONNX Options:
    --onnx-path TEXT          Path to existing ONNX model (required)
    --opset-version INT       ONNX opset version (default: 17)

  TensorRT Options:
    --precision TEXT          Precision mode: fp32, fp16, int8 (default: fp16)
    --workspace-size INT      Max workspace size in GB (default: 4)
    --auto-profiles           Auto-generate optimization profiles

  Triton Options:
    --enable-triton           Generate Triton Server configuration
    --max-batch-size INT      Maximum batch size (default: 16)
    --instance-count INT      Number of model instances (default: 1)
    --dynamic-batching        Enable dynamic batching

  Output Options:
    --output-dir TEXT         Output directory (default: ./deployment_output)
    --cache-dir TEXT          Cache directory for downloaded models

  Benchmark Options:
    --benchmark               Benchmark the engine after building
    --benchmark-iterations INT Number of iterations (default: 100)

  Other Options:
    --force                   Force deployment even with warnings
    --verbose                 Enable verbose logging
```

### Python API

```python
from multimodal_deploy import ModelLoader, ONNXExporter, TRTBuilder, TritonConfigGenerator

# Initialize components
model_loader = ModelLoader()
onnx_exporter = ONNXExporter()
trt_builder = TRTBuilder()
triton_generator = TritonConfigGenerator()

# Load model
model, processor, config = model_loader.load_from_huggingface(
    model_name="openai/whisper-large-v3"
)

# Build TensorRT engine
engine_path = trt_builder.build_engine(
    onnx_path="whisper.onnx",
    engine_path="whisper.plan",
    precision="fp16",
    max_workspace_size=4 * (1 << 30)
)

# Create Triton configuration
engine_info = trt_builder.get_engine_info(engine_path)
triton_generator.create_model_repository(
    repo_path="./triton_repo",
    model_name="whisper",
    engine_path=engine_path,
    engine_info=engine_info
)
```

## 🐳 Docker Deployment

### Architecture

The deployment system consists of three Docker services:

1. **model-builder**: ONNX→TensorRT conversion environment
2. **triton-server**: Production inference server
3. **dev-environment**: Interactive development shell

### Workflow

```bash
# 1. Start services
docker-compose -f docker-compose.multimodal.yml up -d

# 2. Build model in builder container
docker exec -it trt-model-builder bash
trt-multimodal-deploy --config /opt/multimodal-deploy/configs/whisper.yaml \
                      --onnx-path /workspace/whisper.onnx \
                      --enable-triton \
                      --output-dir /triton_repo

# 3. Triton Server automatically loads the model
# Test inference
curl -X POST http://localhost:8000/v2/models/whisper/infer \
  -H "Content-Type: application/json" \
  -d @inference_request.json

# 4. Monitor with Triton metrics
curl http://localhost:8002/metrics
```

### Volume Mapping

- `./models`: Downloaded model weights
- `./workspace`: Working directory for conversions
- `./onnx`: ONNX model files
- `./engines`: TensorRT engine files
- `./triton_repo`: Triton model repository

## ⚙️ Configuration

### YAML Configuration Format

```yaml
# Model Configuration
model: "openai/whisper-large-v3"
model_name: "whisper-large-v3"
revision: null
trust_remote_code: false

# ONNX Export Settings
onnx:
  opset_version: 17
  dynamic_axes:
    batch: 0
    sequence: 1
  input_names: ["input_features", "decoder_input_ids"]
  output_names: ["logits"]

# TensorRT Build Settings
tensorrt:
  precision: "fp16"
  workspace_size: 4  # GB
  optimization_profiles:
    - name: "default"
      inputs:
        input_features:
          shape: [1, 80, 3000]
          dynamic_axes: [0, 2]
          min_shape: [1, 80, 1500]
          opt_shape: [1, 80, 3000]
          max_shape: [8, 80, 6000]

# Triton Server Settings
triton:
  enable: true
  max_batch_size: 16
  instance_count: 1
  dynamic_batching: true
  preferred_batch_sizes: [1, 2, 4, 8, 16]

# Deployment Settings
deployment:
  output_dir: "./deployment_output/whisper"
  cache_dir: "~/.cache/trt-multimodal/whisper"
  benchmark: true
  benchmark_iterations: 100
```

## 🎯 Supported Models

### Pre-configured Models

| Model | Type | Config File | Hardware Requirement |
|-------|------|-------------|---------------------|
| FLUX.1 | Text-to-Image | `configs/flux.yaml` | H100, A100, RTX 4090 (24GB+) |
| Qwen-VL | Vision-Language | `configs/qwen-vl.yaml` | A100, H100, RTX 4090 |
| LLaVA | Vision-Language | `configs/llava.yaml` | RTX 3090, 4090, A100 |
| Whisper | Speech-to-Text | `configs/whisper.yaml` | T4, RTX 3090, 4090, A100 |

### Adding Custom Models

1. Create a YAML configuration file
2. Export your model to ONNX format
3. Run deployment with your config

```bash
trt-multimodal-deploy --config my_model.yaml --onnx-path my_model.onnx
```

## 🔍 Troubleshooting

### Common Issues

#### 1. Unsupported ONNX Operators

**Error**: `Unsupported operator: OneHot, IsNan`

**Solution**:
- Use ONNX simplifier: `python -m onnxsim model.onnx model_simplified.onnx`
- Update to latest TensorRT version
- Use Polygraphy for operator analysis: `polygraphy inspect model model.onnx`

#### 2. Dynamic Shape Errors

**Error**: `Shape mismatch in optimization profile`

**Solution**:
- Verify min/opt/max shapes in configuration
- Ensure all dynamic axes are properly defined
- Use `--auto-profiles` for automatic profile generation

#### 3. Out of Memory

**Error**: `CUDA out of memory`

**Solution**:
- Reduce `max_batch_size`
- Decrease `workspace_size`
- Use INT8 precision instead of FP16
- Enable model parallelism for large models

#### 4. Triton Server Not Starting

**Error**: `Model failed to load`

**Solution**:
- Validate model repository: Check `config.pbtxt` syntax
- Verify engine file exists in version directory
- Check Triton logs: `docker logs trt-triton-server`
- Ensure GPU is accessible: `nvidia-smi` inside container

### Debug Mode

Enable verbose logging for detailed troubleshooting:

```bash
trt-multimodal-deploy --verbose --config my_config.yaml --onnx-path model.onnx
```

### Getting Help

- Check [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- Visit [Triton Server Documentation](https://docs.nvidia.com/deeplearning/triton-inference-server/)
- Open an issue on [GitHub](https://github.com/NVIDIA/TensorRT/issues)

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](../../CONTRIBUTING.md) for guidelines.

### Development Setup

```bash
# Clone repository
git clone https://github.com/NVIDIA/TensorRT.git
cd TensorRT/tools/multimodal-deploy

# Install in development mode
pip install -e ".[dev]"

# Run tests
pytest tests/

# Format code
black multimodal_deploy/
```

## 📄 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](../../LICENSE) file for details.

## 🙏 Acknowledgments

- NVIDIA TensorRT Team
- NVIDIA Triton Inference Server Team
- HuggingFace Transformers Community
- ONNX Community

## 📞 Contact

- For technical support: [TensorRT Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
- For business inquiries: researchinquiries@nvidia.com
- For press inquiries: hmarinez@nvidia.com

---

**Note**: This tool is part of the TensorRT Open Source Software project. For the latest updates and releases, visit the [TensorRT GitHub repository](https://github.com/NVIDIA/TensorRT).
