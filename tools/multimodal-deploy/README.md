# TensorRT Multi-Modal Model Deployment Tool

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![TensorRT](https://img.shields.io/badge/TensorRT-10.13.3-brightgreen.svg)](https://developer.nvidia.com/tensorrt)
[![Triton](https://img.shields.io/badge/Triton-24.11-brightgreen.svg)](https://developer.nvidia.com/triton-inference-server)

**One-click containerized workflow for deploying multi-modal models using the ONNX → TensorRT → Triton Server pipeline.**

## 🚀 Features

- **Automated Pipeline**: Complete model-to-production workflow in a single command
- **Multi-Modal Support**: Vision-Language (FLUX, Qwen-VL, LLaVA), Audio (Whisper), and more
- **Operator Compatibility**: Built-in checks and workarounds for problematic ONNX operators
- **Dynamic Shapes**: Automatic detection and configuration of dynamic shape profiles
- **Optimization**: FP16/INT8 quantization support with TensorRT
- **Production Ready**: Triton Server integration with auto-generated configs
- **Containerized**: Docker and Docker Compose support for reproducible deployments
- **GPU Support**: Optimized for H100/H200, RTX 5090, B200, B300, and other NVIDIA GPUs

## 📋 Table of Contents

- [Quick Start](#quick-start)
- [Installation](#installation)
- [Usage](#usage)
- [Supported Models](#supported-models)
- [Configuration](#configuration)
- [Docker Deployment](#docker-deployment)
- [Examples](#examples)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)

## ⚡ Quick Start

### Option 1: Docker (Recommended)

```bash
# Build the container
docker-compose build

# Run interactive deployment
docker-compose run trt-multimodal

# Inside container, deploy a model
trt-multimodal-deploy \
  --model openai/whisper-large-v3 \
  --enable-triton \
  --fp16 \
  --auto-profiles
```

### Option 2: Native Installation

```bash
# Install the tool
cd tools/multimodal-deploy
pip install -e ".[full]"

# Deploy a model
trt-multimodal-deploy \
  --model openai/whisper-large-v3 \
  --enable-triton \
  --fp16 \
  --auto-profiles
```

## 📦 Installation

### Prerequisites

- **NVIDIA GPU** with compute capability >= 7.0
- **CUDA** 12.9 or 13.0
- **TensorRT** 10.13.3 or later
- **Python** 3.8 - 3.11
- **Docker** (optional, for containerized deployment)

### Install from Source

```bash
# Clone TensorRT repository
git clone https://github.com/NVIDIA/TensorRT.git
cd TensorRT/tools/multimodal-deploy

# Install with all dependencies
pip install -e ".[full]"

# Or install minimal version (requires manual dependency management)
pip install -e .
```

### Verify Installation

```bash
# Check installation
trt-multimodal-deploy --help

# Verify environment
python -c "import tensorrt; print(f'TensorRT: {tensorrt.__version__}')"
```

## 🎯 Usage

### Basic Command Structure

```bash
trt-multimodal-deploy \
  --model <model_name> \
  [--config <config_file>] \
  [--enable-triton] \
  [--fp16] \
  [--auto-profiles]
```

### Common Workflows

#### 1. Full Pipeline (Model → ONNX → TensorRT → Triton)

```bash
trt-multimodal-deploy \
  --model black-forest-labs/FLUX.1-dev \
  --revision 357b94aee9d50ec88e5e6dd9550fd7f957cb1baa \
  --enable-triton \
  --config configs/flux.yaml \
  --fp16 \
  --auto-profiles \
  --output-dir ./output/flux
```

#### 2. ONNX Export Only

```bash
trt-multimodal-deploy \
  --model Qwen/Qwen2-VL-7B-Instruct \
  --stage onnx \
  --output-dir ./models/qwen_vl
```

#### 3. TensorRT Engine from Existing ONNX

```bash
trt-multimodal-deploy \
  --onnx-path ./models/model.onnx \
  --stage trt \
  --fp16 \
  --workspace-size 8192 \
  --output-dir ./engines
```

#### 4. Deploy Existing Engine to Triton

```bash
trt-multimodal-deploy \
  --onnx-path ./models/model.onnx \
  --stage triton \
  --enable-triton \
  --triton-port 8000 \
  --output-dir ./triton_repo
```

### Command-Line Options

#### Model Source
- `--model`: HuggingFace model ID or local path
- `--revision`: Specific model revision/commit hash
- `--onnx-path`: Path to existing ONNX model

#### Configuration
- `--config`: Path to YAML configuration file
- `--output-dir`: Output directory (default: ./output)
- `--model-name`: Custom model name for deployment

#### Pipeline Control
- `--stage`: Pipeline stage [onnx|trt|triton|all] (default: all)
- `--auto-profiles`: Auto-detect dynamic shape profiles

#### TensorRT Optimization
- `--fp16`: Enable FP16 precision
- `--int8`: Enable INT8 precision
- `--calibration-data`: Path to INT8 calibration data
- `--workspace-size`: Max workspace size in MB (default: 4096)
- `--min-batch`, `--opt-batch`, `--max-batch`: Batch size range

#### Triton Server
- `--enable-triton`: Enable Triton Server deployment
- `--triton-port`: HTTP port (default: 8000)
- `--triton-grpc-port`: gRPC port (default: 8001)
- `--triton-metrics-port`: Metrics port (default: 8002)

#### Debugging
- `--verbose`, `-v`: Enable verbose logging
- `--debug`: Enable debug mode
- `--log-file`: Path to log file

## 🎨 Supported Models

### Vision-Language Models

| Model | Config | Status |
|-------|--------|--------|
| FLUX.1-dev | `configs/flux.yaml` | ✅ Supported |
| Qwen2-VL | `configs/qwen_vl.yaml` | ✅ Supported |
| LLaVA 1.5 | `configs/llava.yaml` | ✅ Supported |
| CLIP | Custom config | ⚠️ Manual export |

### Audio Models

| Model | Config | Status |
|-------|--------|--------|
| Whisper Large V3 | `configs/whisper.yaml` | ✅ Supported |
| Whisper Medium | Custom config | ✅ Supported |

### Diffusion Models

| Model | Config | Status |
|-------|--------|--------|
| FLUX.1 | `configs/flux.yaml` | ✅ Supported |
| Stable Diffusion | Custom config | ✅ Supported |

## ⚙️ Configuration

### Configuration File Format

```yaml
model:
  name: "model-name"
  revision: "commit-hash"
  custom_name: "deployment-name"
  type: "vision-language"

onnx:
  opset_version: 17
  dynamic_axes:
    input_ids:
      0: "batch"
      1: "sequence"

tensorrt:
  workspace_size_mb: 4096
  fp16: true
  int8: false
  min_batch: 1
  opt_batch: 2
  max_batch: 8

triton:
  http_port: 8000
  grpc_port: 8001
  metrics_port: 8002
  max_batch_size: 8
```

### Pre-configured Templates

Use pre-configured templates for popular models:

```bash
# FLUX diffusion model
trt-multimodal-deploy --model black-forest-labs/FLUX.1-dev --config configs/flux.yaml

# Qwen vision-language model
trt-multimodal-deploy --model Qwen/Qwen2-VL-7B-Instruct --config configs/qwen_vl.yaml

# Whisper audio model
trt-multimodal-deploy --model openai/whisper-large-v3 --config configs/whisper.yaml

# LLaVA vision-language model
trt-multimodal-deploy --model llava-hf/llava-1.5-7b-hf --config configs/llava.yaml
```

## 🐳 Docker Deployment

### Build Container

```bash
# Build with Docker Compose
docker-compose build

# Or build manually
docker build -t trt-multimodal:latest .
```

### Run Deployment Container

```bash
# Interactive mode
docker-compose run trt-multimodal

# Run specific command
docker-compose run trt-multimodal \
  trt-multimodal-deploy --model openai/whisper-large-v3 --fp16
```

### Run Triton Server

```bash
# Start Triton Server with deployed models
docker-compose --profile triton-only up triton-server

# Or use generated scripts
cd output/triton_model_repo
./docker_run.sh
```

### Volume Mounts

- `./models` → `/workspace/models`: Model storage
- `./output` → `/workspace/output`: Output files
- `./configs` → `/workspace/configs`: Configuration files

## 📚 Examples

### Example 1: Deploy Whisper for Speech-to-Text

```bash
# Full pipeline with FP16 optimization
trt-multimodal-deploy \
  --model openai/whisper-large-v3 \
  --config configs/whisper.yaml \
  --enable-triton \
  --fp16 \
  --output-dir ./output/whisper

# Start Triton Server
cd output/whisper/triton_model_repo
./start_triton.sh

# Test inference
python test_client.py
```

### Example 2: Deploy FLUX Diffusion Model

```bash
# Deploy with custom batch sizes
trt-multimodal-deploy \
  --model black-forest-labs/FLUX.1-dev \
  --config configs/flux.yaml \
  --enable-triton \
  --fp16 \
  --min-batch 1 \
  --opt-batch 1 \
  --max-batch 4 \
  --workspace-size 8192 \
  --output-dir ./output/flux
```

### Example 3: Deploy Qwen-VL with INT8

```bash
# Deploy with INT8 quantization
trt-multimodal-deploy \
  --model Qwen/Qwen2-VL-7B-Instruct \
  --config configs/qwen_vl.yaml \
  --enable-triton \
  --fp16 \
  --int8 \
  --calibration-data ./calibration_data \
  --output-dir ./output/qwen_vl
```

### Example 4: Multi-Stage Deployment

```bash
# Stage 1: Export to ONNX
trt-multimodal-deploy \
  --model llava-hf/llava-1.5-7b-hf \
  --stage onnx \
  --output-dir ./models/llava

# Stage 2: Build TensorRT engine
trt-multimodal-deploy \
  --onnx-path ./models/llava/model.onnx \
  --stage trt \
  --fp16 \
  --output-dir ./engines/llava

# Stage 3: Deploy to Triton
trt-multimodal-deploy \
  --onnx-path ./models/llava/model.onnx \
  --stage triton \
  --enable-triton \
  --output-dir ./triton_repo
```

## 🔧 Troubleshooting

### Common Issues

#### 1. ONNX Export Fails with Operator Errors

**Problem**: Unsupported operators like `OneHot`, `IsNan`, `NonZero`

**Solution**:
- Use `--auto-profiles` for automatic operator compatibility
- Try different opset versions in config file
- Check operator workarounds in logs

```bash
trt-multimodal-deploy \
  --model <model> \
  --auto-profiles \
  --verbose
```

#### 2. TensorRT Build Fails

**Problem**: Insufficient GPU memory or unsupported operations

**Solution**:
- Reduce workspace size: `--workspace-size 2048`
- Use FP16 to reduce memory: `--fp16`
- Check GPU memory: `nvidia-smi`

#### 3. Triton Server Won't Start

**Problem**: Model configuration errors

**Solution**:
- Verify model repository structure
- Check config.pbtxt syntax
- Review Triton logs: `--log-verbose=1`

#### 4. Dynamic Shape Errors

**Problem**: Shape mismatch during inference

**Solution**:
- Adjust batch size ranges: `--min-batch`, `--max-batch`
- Use `--auto-profiles` for automatic detection
- Manually configure dynamic_axes in config file

### Debug Mode

Enable detailed logging for troubleshooting:

```bash
trt-multimodal-deploy \
  --model <model> \
  --debug \
  --log-file deployment.log
```

### Environment Validation

Check your environment setup:

```bash
python -c "from trt_multimodal_deploy.utils import validate_environment; validate_environment()"
```

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](../../CONTRIBUTING.md) for guidelines.

### Development Setup

```bash
# Install in development mode
pip install -e ".[dev]"

# Run tests
pytest tests/

# Format code
black src/
```

## 📄 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](../../LICENSE) file for details.

## 🙏 Acknowledgments

- NVIDIA TensorRT Team
- NVIDIA Triton Inference Server Team
- HuggingFace Community
- Open Source Contributors

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
- **Discussions**: [TensorRT Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
- **Documentation**: [TensorRT Docs](https://docs.nvidia.com/deeplearning/tensorrt/)
- **Enterprise Support**: [NVIDIA AI Enterprise](https://www.nvidia.com/en-us/data-center/products/ai-enterprise/)

## 🗺️ Roadmap

- [ ] Support for more model architectures
- [ ] Automatic INT8 calibration
- [ ] Multi-GPU deployment
- [ ] Cloud deployment templates (AWS, Azure, GCP)
- [ ] Performance benchmarking tools
- [ ] Web UI for deployment management

---

**Made with ❤️ by NVIDIA**
