# TensorRT Multi-Modal Model Deployment Tool

A one-click containerized workflow for deploying multi-modal models using the ONNX→TensorRT→Triton Server pipeline.

## Overview

This tool automates the entire deployment pipeline for multi-modal models (FLUX, Qwen, LLaVA, Whisper, etc.) from model download to production-ready Triton Server deployment.

## Features

- 🚀 **One-Click Deployment**: Single command to deploy models
- 🔄 **Automated Pipeline**: ONNX export → TensorRT optimization → Triton Server setup
- 🎯 **Multi-Modal Support**: Vision, Language, Audio, and Diffusion models
- ⚡ **Optimization**: FP16/INT8 quantization support
- 🐳 **Containerized**: Docker-based deployment for reproducibility
- 🔍 **Validation**: Built-in health checks and compatibility detection
- 📊 **Dynamic Shapes**: Automatic profile configuration

## Supported Models

- **Diffusion Models**: FLUX.1-dev, Stable Diffusion
- **Vision-Language**: Qwen-VL, LLaVA
- **Language Models**: Qwen, GPT-style models
- **Speech**: Whisper (ASR)
- **Custom Models**: Extensible configuration system

## Quick Start

### Prerequisites

- Docker with NVIDIA Container Toolkit
- NVIDIA GPU (Compute Capability 7.5+)
- CUDA 12.x or 13.x

### Installation

```bash
cd tools/multimodal-deploy
pip install -e .
```

### Basic Usage

#### Deploy a Model with Triton Server

```bash
trt-multimodal-deploy \
  --model black-forest-labs/FLUX.1-dev \
  --enable-triton \
  --output-dir ./models \
  --precision fp16
```

#### Using Docker Compose (Recommended)

```bash
# Edit docker-compose.yml to specify your model
docker-compose up -d
```

#### Custom Configuration

```bash
trt-multimodal-deploy \
  --config configs/flux.yaml \
  --model-path ./my_model \
  --enable-triton \
  --auto-profiles \
  --quantization int8
```

## Configuration

### Model Configuration Files

Configuration files are located in `configs/` directory:

- `flux.yaml` - FLUX diffusion models
- `qwen.yaml` - Qwen language models
- `llava.yaml` - LLaVA vision-language models
- `whisper.yaml` - Whisper speech models

### Example Configuration (flux.yaml)

```yaml
model:
  name: "flux"
  type: "diffusion"
  framework: "pytorch"
  
conversion:
  opset_version: 17
  dynamic_axes:
    input: [0, 2, 3]
    output: [0, 2, 3]
  
tensorrt:
  precision: "fp16"
  max_workspace_size: 8589934592  # 8GB
  profiles:
    - name: "default"
      min_shapes: {"input": [1, 3, 512, 512]}
      opt_shapes: {"input": [1, 3, 1024, 1024]}
      max_shapes: {"input": [4, 3, 2048, 2048]}
      
triton:
  max_batch_size: 4
  instance_group:
    - count: 1
      kind: "KIND_GPU"
```

## CLI Reference

### Main Command

```bash
trt-multimodal-deploy [OPTIONS]
```

### Options

- `--model MODEL_NAME` - HuggingFace model name or local path
- `--config CONFIG_FILE` - Path to configuration YAML file
- `--output-dir DIR` - Output directory for models (default: ./models)
- `--enable-triton` - Enable Triton Server deployment
- `--precision {fp32,fp16,int8}` - Model precision (default: fp16)
- `--auto-profiles` - Automatically detect and configure dynamic shapes
- `--quantization {none,fp16,int8}` - Quantization mode
- `--validate` - Run validation after conversion
- `--verbose` - Enable verbose logging
- `--docker-build` - Build Docker image
- `--docker-run` - Run in Docker container

## Docker Deployment

### Build the Container

```bash
docker build -f Dockerfile.multimodal -t trt-multimodal:latest .
```

### Run with Docker

```bash
docker run --rm --gpus all \
  -v $(pwd)/models:/models \
  -v $(pwd)/configs:/configs \
  trt-multimodal:latest \
  --model flux \
  --config /configs/flux.yaml \
  --enable-triton
```

### Docker Compose

```bash
# Start services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

## Advanced Usage

### Custom Model Deployment

1. Create a configuration file:

```yaml
model:
  name: "my_custom_model"
  type: "custom"
  input_names: ["input_ids", "attention_mask"]
  output_names: ["logits"]
  
conversion:
  opset_version: 17
  
tensorrt:
  precision: "fp16"
  profiles:
    - name: "default"
      min_shapes: {"input_ids": [1, 128]}
      opt_shapes: {"input_ids": [4, 512]}
      max_shapes: {"input_ids": [8, 2048]}
```

2. Deploy:

```bash
trt-multimodal-deploy \
  --config my_config.yaml \
  --model-path ./my_model \
  --enable-triton
```

### Quantization

#### FP16 (Recommended)

```bash
trt-multimodal-deploy --model flux --precision fp16
```

#### INT8 (Requires Calibration)

```bash
trt-multimodal-deploy \
  --model flux \
  --quantization int8 \
  --calibration-data ./calibration_dataset
```

## Troubleshooting

### Common Issues

#### 1. Unsupported ONNX Operators

**Error**: `Unsupported ONNX operator: OneHot`

**Solution**: The tool automatically attempts to use compatible opset versions. If issues persist:
- Check `--opset-version` flag
- Use `--verbose` for detailed logs
- Refer to TensorRT operator support matrix

#### 2. Dynamic Shape Errors

**Error**: `Shape mismatch during inference`

**Solution**:
- Use `--auto-profiles` for automatic detection
- Manually configure profiles in config file
- Ensure min/opt/max shapes cover your use case

#### 3. Out of Memory

**Error**: `CUDA out of memory`

**Solution**:
- Reduce `max_workspace_size` in config
- Use smaller batch sizes
- Enable INT8 quantization
- Use model parallelism for large models

#### 4. Triton Server Connection Issues

**Error**: `Failed to connect to Triton Server`

**Solution**:
- Check if server is running: `docker ps`
- Verify port mapping: default is 8000 (HTTP), 8001 (gRPC)
- Check logs: `docker-compose logs triton`

### Debug Mode

Enable verbose logging:

```bash
trt-multimodal-deploy --model flux --verbose --validate
```

## Architecture

```
┌─────────────────┐
│  Model Source   │ (HuggingFace, Local, Custom)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  ONNX Export    │ (PyTorch/TF → ONNX)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ TensorRT Build  │ (ONNX → TRT Engine)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Triton Config   │ (Model Repository Setup)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Triton Server   │ (Production Deployment)
└─────────────────┘
```

## Performance Tips

1. **Use FP16**: 2-3x speedup with minimal accuracy loss
2. **Optimize Batch Size**: Test different batch sizes for your hardware
3. **Dynamic Batching**: Enable in Triton for better throughput
4. **Model Instances**: Configure multiple instances for high concurrency
5. **Workspace Size**: Increase for better optimization (if memory allows)

## Examples

### Example 1: Deploy FLUX Diffusion Model

```bash
trt-multimodal-deploy \
  --model black-forest-labs/FLUX.1-dev \
  --config configs/flux.yaml \
  --enable-triton \
  --precision fp16 \
  --output-dir ./flux_deployment
```

### Example 2: Deploy Whisper ASR

```bash
trt-multimodal-deploy \
  --model openai/whisper-large-v3 \
  --config configs/whisper.yaml \
  --enable-triton \
  --precision fp16
```

### Example 3: Deploy Qwen-VL

```bash
trt-multimodal-deploy \
  --model Qwen/Qwen-VL-Chat \
  --config configs/qwen.yaml \
  --enable-triton \
  --auto-profiles \
  --precision fp16
```

## API Reference

### Python API

```python
from multimodal_deploy import ModelDeployer

deployer = ModelDeployer(
    model_name="flux",
    config_path="configs/flux.yaml",
    output_dir="./models",
    precision="fp16"
)

# Convert to ONNX
deployer.export_onnx()

# Build TensorRT engine
deployer.build_tensorrt()

# Generate Triton config
deployer.setup_triton()

# Deploy
deployer.deploy()
```

## Contributing

Contributions are welcome! Please see the main TensorRT [CONTRIBUTING.md](../../CONTRIBUTING.md) for guidelines.

## License

Apache 2.0 - See [LICENSE](../../LICENSE) for details.

## Support

- **Issues**: [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
- **Documentation**: [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- **Forums**: [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)

## Acknowledgments

This tool builds upon:
- [TensorRT](https://developer.nvidia.com/tensorrt)
- [Triton Inference Server](https://github.com/triton-inference-server)
- [ONNX](https://onnx.ai/)
- [Polygraphy](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)
