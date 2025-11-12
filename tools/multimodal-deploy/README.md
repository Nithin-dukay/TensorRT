# TensorRT Multi-Modal Model Deployment Tool

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![TensorRT](https://img.shields.io/badge/TensorRT-10.13.3.9-green.svg)](https://developer.nvidia.com/tensorrt)
[![Triton](https://img.shields.io/badge/Triton-24.07-green.svg)](https://github.com/triton-inference-server)

**One-click containerized workflow for multi-modal model deployment: Model → ONNX → TensorRT → Triton Server**

This tool addresses [GitHub Issue #4640](https://github.com/NVIDIA/TensorRT/issues/4640) by providing an automated, production-ready deployment pipeline for multi-modal models including FLUX, Qwen-VL, LLaVA, Whisper, and more.

## 🚀 Features

- **Automated End-to-End Pipeline**: Model download → ONNX export → TensorRT optimization → Triton deployment
- **Multi-Modal Support**: Vision, Language, Audio, and Multi-Modal architectures
- **Pre-configured Profiles**: Built-in support for popular models (FLUX, Qwen, LLaVA, Whisper, CLIP, etc.)
- **Flexible Deployment**: Docker, Docker Compose, or native deployment options
- **Optimization Options**: FP32, FP16, INT8 precision with dynamic batching
- **Production Ready**: Automatic Triton config generation with best practices
- **Validation & Benchmarking**: Built-in testing and performance measurement
- **Error Handling**: Comprehensive error detection and troubleshooting guidance

## 📋 Table of Contents

- [Quick Start](#quick-start)
- [Installation](#installation)
- [Usage](#usage)
- [Supported Models](#supported-models)
- [Docker Deployment](#docker-deployment)
- [Advanced Configuration](#advanced-configuration)
- [Examples](#examples)
- [Troubleshooting](#troubleshooting)
- [Architecture](#architecture)

## ⚡ Quick Start

### One-Click Docker Deployment

```bash
# Clone the repository
cd TensorRT/tools/multimodal-deploy

# Deploy a model with Docker Compose
MODEL_ID=openai/whisper-base docker-compose --profile complete up

# Access Triton Server
# HTTP: http://localhost:8000
# gRPC: localhost:8001
# Metrics: http://localhost:8002
```

### Native Deployment

```bash
# Install dependencies
pip install -r requirements.txt

# Deploy a model
python trt_multimodal_deploy.py \
  --model openai/whisper-base \
  --precision fp16 \
  --enable-triton \
  --auto-deploy
```

## 🔧 Installation

### Prerequisites

- **Hardware**: NVIDIA GPU (Compute Capability 7.0+)
  - Recommended: H100, H200, A100, RTX 5090, RTX 4090
- **Software**:
  - CUDA 12.x or 13.x
  - TensorRT 10.13.3.9+
  - Docker with NVIDIA Container Toolkit (for containerized deployment)
  - Python 3.10+

### Option 1: Docker Installation (Recommended)

```bash
# Build the Docker image
cd TensorRT/tools/multimodal-deploy
docker build -t trt-multimodal-deploy:latest .

# Run the container
docker run --rm --gpus all \
  -v $(pwd)/output:/workspace/output \
  trt-multimodal-deploy:latest --help
```

### Option 2: Native Installation

```bash
# Install TensorRT (if not already installed)
# Download from: https://developer.nvidia.com/tensorrt

# Install Python dependencies
cd TensorRT/tools/multimodal-deploy
pip install -r requirements.txt

# Make CLI executable
chmod +x trt_multimodal_deploy.py
export PATH="$PATH:$(pwd)"
```

## 📖 Usage

### Basic Usage

```bash
trt-multimodal-deploy --model <model_id> [options]
```

### Common Options

| Option | Description | Default |
|--------|-------------|---------|
| `--model` | Model identifier (HuggingFace repo or local path) | Required |
| `--precision` | Precision mode (fp32, fp16, int8) | fp16 |
| `--enable-triton` | Enable Triton Inference Server deployment | False |
| `--auto-deploy` | Automatically start Triton Server | False |
| `--docker` | Use Docker for deployment | False |
| `--output-dir` | Output directory for generated files | ./output |
| `--validate` | Validate the deployment | False |
| `--benchmark` | Run performance benchmarks | False |

### Full Options

```bash
trt-multimodal-deploy --help
```

## 🎯 Supported Models

The tool includes pre-configured profiles for popular multi-modal models:

### Text-to-Image Models
- **FLUX** (black-forest-labs/FLUX.1-dev)
- **Stable Diffusion** (stabilityai/stable-diffusion-*)

### Vision-Language Models
- **Qwen-VL** (Qwen/Qwen2-VL-*)
- **Qwen2-Image** (Qwen/Qwen2-*)
- **LLaVA** (liuhaotian/llava-*)
- **CLIP** (openai/clip-*)

### Audio Models
- **Whisper** (openai/whisper-*)
- **Wav2Vec2** (facebook/wav2vec2-*)

### Vision Models
- **Vision Transformer (ViT)** (google/vit-*)

### Language Models
- **BERT** (bert-base-uncased, etc.)

### Custom Models
The tool supports custom models with manual configuration.

## 🐳 Docker Deployment

### Using Docker Compose

#### 1. Deploy Only (Generate TRT Engine)

```bash
MODEL_ID=openai/whisper-base \
PRECISION=fp16 \
docker-compose --profile deploy up
```

#### 2. Serve Only (Start Triton Server)

```bash
# After deployment, start Triton Server
docker-compose --profile server up -d
```

#### 3. Complete Workflow (Deploy + Serve)

```bash
MODEL_ID=Qwen/Qwen2-VL-7B-Instruct \
PRECISION=fp16 \
docker-compose --profile complete up
```

### Using Docker Run

```bash
# Build image
docker build -t trt-multimodal-deploy .

# Run deployment
docker run --rm --gpus all \
  -v $(pwd)/output:/workspace/output \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  trt-multimodal-deploy \
  --model openai/whisper-base \
  --precision fp16 \
  --enable-triton \
  --output-dir /workspace/output

# Start Triton Server
docker run -d --rm --gpus all \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v $(pwd)/output/model_repository:/models \
  nvcr.io/nvidia/tritonserver:24.07-py3 \
  tritonserver --model-repository=/models
```

## ⚙️ Advanced Configuration

### Custom Configuration File

Create a YAML configuration file for advanced settings:

```yaml
# config.yaml
model:
  type: multimodal
  framework: transformers

optimization:
  precision: fp16
  workspace_size: 8192
  max_batch_size: 16

triton:
  dynamic_batching: true
  max_queue_delay: 100
  instance_group:
    - count: 2
      kind: KIND_GPU
      gpus: [0, 1]

inputs:
  - name: input_ids
    shape: [1, 512]
    dtype: int64
  - name: pixel_values
    shape: [1, 3, 224, 224]
    dtype: float32

outputs:
  - name: logits
    shape: [1, 512, 32000]
    dtype: float32
```

Use the configuration:

```bash
trt-multimodal-deploy \
  --model custom/my-model \
  --config config.yaml \
  --enable-triton
```

### Dynamic Shape Profiles

For models with dynamic input shapes:

```bash
trt-multimodal-deploy \
  --model openai/whisper-large-v3 \
  --auto-profiles \
  --enable-triton
```

### Quantization (INT8)

```bash
trt-multimodal-deploy \
  --model bert-base-uncased \
  --precision int8 \
  --enable-triton
```

Note: INT8 quantization requires calibration data for optimal accuracy.

## 📚 Examples

### Example 1: Deploy FLUX Model

```bash
trt-multimodal-deploy \
  --model black-forest-labs/FLUX.1-dev \
  --revision 357b94aee9d50ec88e5e6dd9550fd7f957cb1baa \
  --precision fp16 \
  --workspace-size 8192 \
  --enable-triton \
  --auto-deploy \
  --validate \
  --benchmark
```

### Example 2: Deploy Qwen-VL with Custom Batch Size

```bash
trt-multimodal-deploy \
  --model Qwen/Qwen2-VL-7B-Instruct \
  --precision fp16 \
  --batch-size 1 \
  --max-batch-size 8 \
  --enable-triton \
  --triton-model-name qwen_vl \
  --output-dir ./qwen_output
```

### Example 3: Deploy Whisper for Speech Recognition

```bash
trt-multimodal-deploy \
  --model openai/whisper-large-v3 \
  --precision fp16 \
  --max-batch-size 16 \
  --enable-triton \
  --auto-deploy \
  --docker
```

### Example 4: Deploy LLaVA Vision-Language Model

```bash
trt-multimodal-deploy \
  --model liuhaotian/llava-v1.5-7b \
  --precision fp16 \
  --enable-triton \
  --validate \
  --output-dir ./llava_output
```

### Example 5: Custom Model with Manual Configuration

```bash
trt-multimodal-deploy \
  --model custom/my-multimodal-model \
  --input-shapes "input_ids:1,512,attention_mask:1,512,pixel_values:1,3,224,224" \
  --output-names "logits" \
  --precision fp16 \
  --enable-triton
```

## 🔍 Troubleshooting

### Common Issues

#### 1. Unsupported ONNX Operators

**Error**: `Unsupported operator: OneHot, IsNan, etc.`

**Solutions**:
- Try a different ONNX opset version
- Use Polygraphy to identify problematic operators
- Consider using TensorRT plugins for custom ops
- Simplify the model architecture

```bash
# Inspect ONNX model
polygraphy inspect model output/onnx/model.onnx

# Check operator support
polygraphy inspect capability output/onnx/model.onnx
```

#### 2. Out of Memory Errors

**Error**: `Out of memory` or `CUDA OOM`

**Solutions**:
- Reduce workspace size: `--workspace-size 2048`
- Reduce batch size: `--batch-size 1`
- Use a GPU with more memory
- Enable memory optimization flags

#### 3. Dynamic Shape Issues

**Error**: Shape-related errors during conversion

**Solutions**:
- Use `--auto-profiles` for automatic shape detection
- Manually specify input shapes with `--input-shapes`
- Verify shapes are compatible with the model

#### 4. Triton Server Not Starting

**Error**: Triton Server fails to start

**Solutions**:
- Check model repository structure
- Validate config.pbtxt syntax
- Ensure TensorRT engine is compatible
- Check GPU availability

```bash
# Validate model repository
ls -R output/model_repository/

# Test Triton Server manually
tritonserver --model-repository=output/model_repository --log-verbose=1
```

### Debug Mode

Enable verbose logging for detailed troubleshooting:

```bash
trt-multimodal-deploy \
  --model <model_id> \
  --verbose \
  --log-file deployment.log
```

## 🏗️ Architecture

### Workflow Overview

```
┌─────────────────┐
│  Model Source   │
│ (HuggingFace)   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  ONNX Export    │
│  (Optimum/      │
│   torch.onnx)   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ TensorRT Conv.  │
│  (trtexec +     │
│   optimization) │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Triton Config   │
│  (Auto-gen      │
│   config.pbtxt) │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Triton Server   │
│  (Production    │
│   Deployment)   │
└─────────────────┘
```

### Component Architecture

- **Model Profile Manager**: Detects and manages model configurations
- **ONNX Exporter**: Exports models from various frameworks to ONNX
- **TensorRT Converter**: Optimizes ONNX models to TensorRT engines
- **Triton Config Generator**: Creates Triton model repository and configs
- **Deployment Orchestrator**: Coordinates the end-to-end workflow

## 🤝 Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](../../CONTRIBUTING.md) for guidelines.

## 📄 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](../../LICENSE) file for details.

## 🙏 Acknowledgments

- NVIDIA TensorRT Team
- NVIDIA Triton Inference Server Team
- HuggingFace Community
- Contributors to Issue #4640

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
- **Discussions**: [TensorRT Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
- **Documentation**: [TensorRT Docs](https://docs.nvidia.com/deeplearning/tensorrt/)

## 🔗 Related Resources

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [Triton Inference Server](https://github.com/triton-inference-server/server)
- [ONNX Documentation](https://onnx.ai/)
- [Polygraphy](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)

---

**Note**: This tool is designed for production deployment of multi-modal models. For research and experimentation, consider using the models directly with their native frameworks.
