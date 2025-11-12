# Quick Reference Card

## Installation

```bash
# Clone repository
git clone https://github.com/NVIDIA/TensorRT.git
cd TensorRT/tools/multimodal-deploy

# Quick setup
./quickstart.sh

# Or manual Docker build
docker build -t tensorrt-multimodal-deploy:latest .
```

## Basic Usage

```bash
# Deploy a model
trt-multimodal-deploy --model <model-id> --fp16 --enable-triton

# With Docker
docker run --gpus all -v $(pwd)/workspace:/workspace/deployment_workspace \
  tensorrt-multimodal-deploy:latest \
  trt-multimodal-deploy --model <model-id> --fp16 --enable-triton

# With Docker Compose
docker-compose up -d
docker-compose exec trt-deploy trt-multimodal-deploy --model <model-id> --fp16 --enable-triton
```

## Common Commands

### Deploy Whisper
```bash
trt-multimodal-deploy --model openai/whisper-large-v3 --fp16 --enable-triton
```

### Deploy FLUX
```bash
trt-multimodal-deploy --model black-forest-labs/FLUX.1-dev --fp16 --workspace 8192 --enable-triton
```

### Deploy Qwen-VL
```bash
trt-multimodal-deploy --model Qwen/Qwen-VL --fp16 --enable-triton
```

### Deploy LLaVA
```bash
trt-multimodal-deploy --model liuhaotian/llava-v1.5-7b --fp16 --enable-triton
```

## CLI Options

| Option | Description | Example |
|--------|-------------|---------|
| `--model` | HuggingFace model ID | `--model openai/whisper-base` |
| `--fp16` | Enable FP16 precision | `--fp16` |
| `--int8` | Enable INT8 precision | `--int8` |
| `--enable-triton` | Setup Triton Server | `--enable-triton` |
| `--workspace` | Workspace size (MB) | `--workspace 8192` |
| `--validate` | Validate deployment | `--validate` |
| `--config` | Use config file | `--config config.yaml` |

## Configuration File

```yaml
# config.yaml
model: openai/whisper-large-v3
fp16: true
enable_triton: true
max_batch_size: 16
validate: true
```

Use with: `trt-multimodal-deploy --config config.yaml`

## Triton Server

### Start Triton
```bash
docker run --gpus all --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v $(pwd)/triton_model_repository:/models \
  nvcr.io/nvidia/tritonserver:24.07-py3 \
  tritonserver --model-repository=/models
```

### Test Triton
```bash
# Health check
curl http://localhost:8000/v2/health/ready

# List models
curl http://localhost:8000/v2/models
```

## Troubleshooting

### Check GPU
```bash
nvidia-smi
```

### Check Docker GPU Access
```bash
docker run --rm --gpus all nvidia/cuda:12.9.0-base-ubuntu22.04 nvidia-smi
```

### Inspect ONNX Model
```bash
polygraphy inspect model model.onnx
```

### Inspect TensorRT Engine
```bash
polygraphy inspect model model.plan
```

### View Logs
```bash
# Deployment tool
trt-multimodal-deploy --model <model> --verbose

# Triton server
docker logs triton-inference-server
```

## File Locations

| Item | Location |
|------|----------|
| ONNX models | `deployment_workspace/<model>/<model>.onnx` |
| TensorRT engines | `deployment_workspace/<model>/<model>.plan` |
| Triton repository | `triton_model_repository/` |
| Model profiles | `model_profiles/*.yaml` |
| Examples | `examples/*.yaml` |

## Environment Variables

```bash
# HuggingFace token
export HF_TOKEN=your_token

# CUDA devices
export CUDA_VISIBLE_DEVICES=0,1

# Cache directory
export HF_HOME=/path/to/cache
```

## Performance Tips

1. **Use FP16**: `--fp16` for 2-3x speedup
2. **Increase workspace**: `--workspace 8192` for large models
3. **Batch size**: `--max-batch-size 16` for throughput
4. **Multiple instances**: `--instance-count 2` for concurrency
5. **CUDA graphs**: Enabled by default

## Common Issues

| Issue | Solution |
|-------|----------|
| Out of memory | Use `--fp16` and increase `--workspace` |
| Operator not supported | Use ONNX opset 17+ |
| Triton won't load | Check `config.pbtxt` and model path |
| Slow inference | Enable FP16, increase batch size |
| GPU not detected | Install NVIDIA Container Toolkit |

## Support

- **Documentation**: [README.md](README.md)
- **Troubleshooting**: [TROUBLESHOOTING.md](TROUBLESHOOTING.md)
- **Issues**: https://github.com/NVIDIA/TensorRT/issues
- **Forums**: https://forums.developer.nvidia.com/c/ai/tensorrt/18

## Quick Links

- [TensorRT Docs](https://docs.nvidia.com/deeplearning/tensorrt/)
- [Triton Docs](https://github.com/triton-inference-server/server)
- [HuggingFace Hub](https://huggingface.co/models)
- [ONNX Docs](https://onnx.ai/)

---

**Version**: 1.0.0 | **Last Updated**: November 2024
