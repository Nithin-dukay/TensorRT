# Quick Start Guide

Get started with TensorRT Multi-Modal Deployment in 5 minutes!

## Prerequisites

- NVIDIA GPU with CUDA support
- Docker with NVIDIA Container Toolkit (recommended)
- OR: TensorRT 10.13.3.9+ installed natively

## Option 1: Docker (Recommended)

### Step 1: Build the Container

```bash
cd TensorRT/tools/multimodal-deploy
docker build -t trt-multimodal-deploy:latest .
```

### Step 2: Deploy a Model

```bash
# Deploy Whisper model
docker run --rm --gpus all \
  -v $(pwd)/output:/workspace/output \
  trt-multimodal-deploy:latest \
  --model openai/whisper-base \
  --precision fp16 \
  --enable-triton \
  --output-dir /workspace/output
```

### Step 3: Start Triton Server

```bash
docker run -d --rm --gpus all \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v $(pwd)/output/model_repository:/models \
  nvcr.io/nvidia/tritonserver:24.07-py3 \
  tritonserver --model-repository=/models
```

### Step 4: Test the Deployment

```bash
curl http://localhost:8000/v2/health/ready
```

## Option 2: Docker Compose (One Command!)

```bash
cd TensorRT/tools/multimodal-deploy

# Set your model
export MODEL_ID=openai/whisper-base
export PRECISION=fp16

# Deploy and serve
docker-compose --profile complete up
```

Access Triton at:
- HTTP: http://localhost:8000
- gRPC: localhost:8001
- Metrics: http://localhost:8002

## Option 3: Native Installation

### Step 1: Install Dependencies

```bash
cd TensorRT/tools/multimodal-deploy
pip install -r requirements.txt
```

### Step 2: Deploy a Model

```bash
python trt_multimodal_deploy.py \
  --model openai/whisper-base \
  --precision fp16 \
  --enable-triton \
  --auto-deploy
```

## Common Models

### Whisper (Speech-to-Text)
```bash
trt-multimodal-deploy --model openai/whisper-large-v3 --precision fp16 --enable-triton
```

### CLIP (Vision-Language)
```bash
trt-multimodal-deploy --model openai/clip-vit-base-patch32 --precision fp16 --enable-triton
```

### LLaVA (Vision-Language)
```bash
trt-multimodal-deploy --model liuhaotian/llava-v1.5-7b --precision fp16 --enable-triton
```

### Qwen-VL (Vision-Language)
```bash
trt-multimodal-deploy --model Qwen/Qwen2-VL-7B-Instruct --precision fp16 --enable-triton
```

## Next Steps

- Read the [full README](README.md) for detailed documentation
- Check [examples/](examples/) for model-specific configurations
- See [CONTRIBUTING.md](CONTRIBUTING.md) to add support for new models

## Troubleshooting

### GPU Not Found
```bash
# Check GPU availability
nvidia-smi

# Verify Docker GPU access
docker run --rm --gpus all nvidia/cuda:12.9.0-base-ubuntu22.04 nvidia-smi
```

### Out of Memory
Reduce workspace size or batch size:
```bash
trt-multimodal-deploy --model <model> --workspace-size 2048 --batch-size 1
```

### Model Not Found
Ensure you have access to the HuggingFace model:
```bash
huggingface-cli login
```

## Support

- Issues: https://github.com/NVIDIA/TensorRT/issues
- Forums: https://forums.developer.nvidia.com/c/ai/tensorrt/
