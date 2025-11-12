# Quick Start Guide

Get started with TensorRT Multi-Modal Model Deployment in 5 minutes.

## Prerequisites

- NVIDIA GPU (Compute Capability 7.5+)
- NVIDIA Driver (525.x or newer)
- Docker with NVIDIA Container Toolkit
- OR: CUDA 12.x/13.x + TensorRT 10.x + Python 3.8+

## Option 1: Docker (Recommended)

### Step 1: Clone and Navigate

```bash
cd tools/multimodal-deploy
```

### Step 2: Deploy with Docker Compose

```bash
# Deploy FLUX model (all-in-one: convert + serve)
MODEL_NAME=flux MODEL_CONFIG=flux.yaml docker-compose --profile all up
```

That's it! The service will:
1. Download the model from HuggingFace
2. Convert to ONNX
3. Build TensorRT engine
4. Start Triton Server

### Step 3: Test the Deployment

```bash
# In another terminal
docker-compose --profile client up
```

Or use curl:
```bash
curl http://localhost:8000/v2/health/ready
```

## Option 2: Native Installation

### Step 1: Install the Tool

```bash
cd tools/multimodal-deploy
pip install -e .
```

### Step 2: Check Environment

```bash
trt-multimodal-deploy --check-env
```

### Step 3: Deploy a Model

```bash
# Deploy FLUX diffusion model
trt-multimodal-deploy \
  --model black-forest-labs/FLUX.1-dev \
  --config configs/flux.yaml \
  --enable-triton \
  --precision fp16 \
  --output-dir ./models
```

### Step 4: Start Triton Server

```bash
tritonserver --model-repository=./models/triton_model_repository
```

### Step 5: Test Inference

```bash
python examples/test_triton_client.py --model flux --test-inference
```

## Supported Models

### FLUX (Diffusion)
```bash
trt-multimodal-deploy --model flux --config configs/flux.yaml --enable-triton
```

### Qwen (Language)
```bash
trt-multimodal-deploy --model qwen --config configs/qwen.yaml --enable-triton
```

### LLaVA (Vision-Language)
```bash
trt-multimodal-deploy --model llava --config configs/llava.yaml --enable-triton
```

### Whisper (Speech)
```bash
trt-multimodal-deploy --model whisper --config configs/whisper.yaml --enable-triton
```

## Common Commands

### Check Server Health
```bash
curl http://localhost:8000/v2/health/live
curl http://localhost:8000/v2/health/ready
```

### List Models
```bash
curl http://localhost:8000/v2/models
```

### Get Model Metadata
```bash
curl http://localhost:8000/v2/models/flux
```

### View Logs
```bash
# Docker
docker-compose logs -f triton

# Native
# Check tritonserver output
```

## Next Steps

- Read the [full README](README.md) for detailed documentation
- Check [TROUBLESHOOTING.md](TROUBLESHOOTING.md) if you encounter issues
- Explore [examples/](examples/) for more usage patterns
- Customize [configs/](configs/) for your models

## Performance Tips

1. **Use FP16**: 2-3x faster than FP32
   ```bash
   --precision fp16
   ```

2. **Enable Dynamic Batching**: Better throughput
   ```yaml
   triton:
     dynamic_batching:
       preferred_batch_size: [1, 2, 4, 8]
   ```

3. **Multiple Instances**: Higher concurrency
   ```yaml
   triton:
     instance_group:
       - count: 2
         kind: "KIND_GPU"
   ```

## Getting Help

- **Documentation**: [README.md](README.md)
- **Troubleshooting**: [TROUBLESHOOTING.md](TROUBLESHOOTING.md)
- **Issues**: [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
- **Forums**: [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
