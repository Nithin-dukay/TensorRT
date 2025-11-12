# Quick Start Guide

## TensorRT Multi-Modal Deployment Tool

This guide will help you get started with deploying multi-modal models using TensorRT and Triton Server.

## Prerequisites

Before you begin, ensure you have:

- NVIDIA GPU (compute capability >= 7.0)
- CUDA 12.9 or 13.0
- Docker with NVIDIA Container Toolkit (for containerized deployment)
- OR TensorRT 10.13.3+ installed natively

## Installation

### Option 1: Docker (Recommended)

```bash
cd tools/multimodal-deploy

# Build the container
docker-compose build

# Run the container
docker-compose run trt-multimodal
```

### Option 2: Native Installation

```bash
cd tools/multimodal-deploy

# Install dependencies
pip install -e ".[full]"
```

## Your First Deployment

### Deploy Whisper (Speech-to-Text)

```bash
# Using the example script
./examples/deploy_whisper.sh

# Or manually
trt-multimodal-deploy \
  --model openai/whisper-large-v3 \
  --config configs/whisper.yaml \
  --enable-triton \
  --fp16 \
  --output-dir ./output/whisper
```

### Start Triton Server

```bash
cd output/whisper/triton_model_repo
./start_triton.sh
```

### Test the Deployment

```bash
# Install test client
pip install tritonclient[all]

# Run test
python test_client.py
```

## Common Commands

### Check Environment

```bash
# Verify GPU
nvidia-smi

# Check TensorRT
python -c "import tensorrt; print(tensorrt.__version__)"
```

### Deploy Different Models

```bash
# FLUX Diffusion Model
trt-multimodal-deploy \
  --model black-forest-labs/FLUX.1-dev \
  --config configs/flux.yaml \
  --enable-triton \
  --fp16

# Qwen Vision-Language Model
trt-multimodal-deploy \
  --model Qwen/Qwen2-VL-7B-Instruct \
  --config configs/qwen_vl.yaml \
  --enable-triton \
  --fp16

# LLaVA Vision-Language Model
trt-multimodal-deploy \
  --model llava-hf/llava-1.5-7b-hf \
  --config configs/llava.yaml \
  --enable-triton \
  --fp16
```

## Troubleshooting

### Issue: Out of Memory

**Solution**: Reduce workspace size or batch size

```bash
trt-multimodal-deploy \
  --model <model> \
  --workspace-size 2048 \
  --max-batch 4
```

### Issue: ONNX Export Fails

**Solution**: Use auto-profiles and verbose logging

```bash
trt-multimodal-deploy \
  --model <model> \
  --auto-profiles \
  --verbose
```

### Issue: Triton Won't Start

**Solution**: Check model repository structure

```bash
# Verify structure
ls -R output/*/triton_model_repo/

# Check logs
./start_triton.sh 2>&1 | tee triton.log
```

## Next Steps

1. Read the full [README.md](README.md) for detailed documentation
2. Explore [example scripts](examples/) for common use cases
3. Customize [configuration files](configs/) for your models
4. Check [TensorRT documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
5. Review [Triton Server documentation](https://docs.nvidia.com/deeplearning/triton-inference-server/)

## Getting Help

- GitHub Issues: https://github.com/NVIDIA/TensorRT/issues
- TensorRT Forums: https://forums.developer.nvidia.com/c/ai/tensorrt/
- Documentation: https://docs.nvidia.com/deeplearning/tensorrt/

## Example Workflow

```bash
# 1. Build container
docker-compose build

# 2. Run container
docker-compose run trt-multimodal

# 3. Inside container, deploy model
trt-multimodal-deploy \
  --model openai/whisper-large-v3 \
  --config /workspace/configs/whisper.yaml \
  --enable-triton \
  --fp16 \
  --output-dir /workspace/output/whisper

# 4. Start Triton (in another terminal)
docker-compose --profile triton-only up triton-server

# 5. Test inference
python /workspace/output/whisper/triton_model_repo/test_client.py
```

Happy deploying! 🚀
