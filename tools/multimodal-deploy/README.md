# TensorRT Multi-Modal Deployment Tool

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![TensorRT](https://img.shields.io/badge/TensorRT-10.13.3.9-green.svg)](https://developer.nvidia.com/tensorrt)

**One-Click Containerized Workflow for Multi-Modal Model Deployment (ONNX→TRT + Triton Server)**

This tool addresses GitHub Issue #4640 by providing a production-grade, automated pipeline for deploying multi-modal models (vision, NLP, audio, multi-modal) using the ONNX→TensorRT→Triton Server workflow.

## 🎯 Features

- **Automated Model Conversion**: PyTorch/HuggingFace → ONNX with operator compatibility checking
- **TensorRT Optimization**: Automatic engine building with FP16/INT8 quantization support
- **Dynamic Shape Profiles**: Auto-configuration for variable batch sizes and sequence lengths
- **Triton Integration**: Automatic model repository setup with optimized configurations
- **Validation & Health Checks**: Comprehensive testing and validation utilities
- **Docker Support**: Production-ready containerized deployment
- **Multi-Modal Support**: Vision, NLP, Audio, and Multi-Modal models (FLUX, Qwen, LLaVA, Whisper, etc.)

## 🚀 Quick Start

### Installation

#### Option 1: Using Docker (Recommended)

```bash
cd tools/multimodal-deploy
docker build -f docker/Dockerfile.multimodal -t trt-multimodal-deploy:latest .
docker run --gpus all -it -v $(pwd):/workspace trt-multimodal-deploy:latest
```

#### Option 2: Local Installation

```bash
cd tools/multimodal-deploy
pip install -e .
```

### One-Click Deployment

Deploy a model with a single command:

```bash
trt-multimodal-deploy deploy \
  --model bert-base-uncased \
  --framework huggingface \
  --precision fp16 \
  --batch-sizes 1,8,32 \
  --enable-triton
```

This command will:
1. Download and convert the model to ONNX
2. Build an optimized TensorRT engine
3. Setup Triton Inference Server model repository
4. Provide instructions to start the server

### Using Docker Compose

For complete deployment with Triton server:

```bash
cd tools/multimodal-deploy/docker
docker-compose up -d
```

## 📖 Usage

### Command-Line Interface

The tool provides several commands for different stages of the deployment pipeline:

#### 1. Convert Model to ONNX

```bash
trt-multimodal-deploy convert \
  --model bert-base-uncased \
  --framework huggingface \
  --output-dir ./models \
  --opset-version 17
```

**Supported Frameworks:**
- `huggingface`: HuggingFace Transformers models
- `pytorch`: PyTorch models (.pt, .pth files)
- `onnx`: Already-converted ONNX models

#### 2. Build TensorRT Engine

```bash
trt-multimodal-deploy build \
  --onnx ./models/bert-base-uncased.onnx \
  --output bert_engine \
  --precision fp16 \
  --batch-sizes 1,8,32 \
  --workspace 8192
```

**Precision Options:**
- `fp32`: Full precision (baseline)
- `fp16`: Half precision (2x faster, recommended)
- `int8`: 8-bit quantization (4x faster, requires calibration)

#### 3. Setup Triton Repository

```bash
trt-multimodal-deploy setup-triton \
  --engine ./engines/bert_engine.plan \
  --model-name bert \
  --repository ./model_repository \
  --max-batch-size 32 \
  --dynamic-batching
```

#### 4. Validate Deployment

```bash
# Validate ONNX model
trt-multimodal-deploy validate --onnx ./models/model.onnx

# Validate TensorRT engine
trt-multimodal-deploy validate --engine ./engines/model.plan

# Test Triton inference
trt-multimodal-deploy validate \
  --triton-url localhost:8001 \
  --model-name bert
```

### Configuration Files

Use YAML configuration files for complex deployments:

```yaml
# config.yaml
model_name: bert-base-uncased
framework: huggingface

conversion:
  input_shapes:
    input_ids: [1, 128]
    attention_mask: [1, 128]
  dynamic_axes:
    input_ids:
      0: batch_size
      1: sequence_length
  opset_version: 17

build:
  precision: fp16
  workspace_size: 8192
  use_cuda_graph: true
  batch_sizes: [1, 8, 32]

triton:
  max_batch_size: 32
  dynamic_batching: true
  preferred_batch_sizes: [1, 4, 8, 16, 32]
  instance_group:
    - count: 2
      kind: KIND_GPU
```

Then deploy with:

```bash
trt-multimodal-deploy deploy \
  --model bert-base-uncased \
  --config config.yaml
```

## 🎨 Supported Models

### Vision Models
- ResNet, EfficientNet, Vision Transformers (ViT)
- FLUX.1-dev, Stable Diffusion
- Object Detection: YOLO, EfficientDet

### NLP Models
- BERT, RoBERTa, DeBERTa
- GPT-2, GPT-Neo
- T5, BART

### Multi-Modal Models
- CLIP, ALIGN
- LLaVA, Qwen-VL
- Flamingo, BLIP

### Audio Models
- Whisper (Speech-to-Text)
- Wav2Vec2
- HuBERT

## 🔧 Advanced Usage

### Custom Dynamic Shapes

```bash
trt-multimodal-deploy deploy \
  --model my-model \
  --config custom_shapes.yaml \
  --auto-profiles
```

### INT8 Quantization

```bash
trt-multimodal-deploy build \
  --onnx model.onnx \
  --output model_int8 \
  --precision int8 \
  --calibration-cache ./calibration.cache
```

### Ensemble Models

For multi-stage pipelines (e.g., preprocessing → model → postprocessing):

```python
from trt_multimodal_deploy import TritonConfigGenerator

config_gen = TritonConfigGenerator()
config_gen.generate_ensemble_config(
    ensemble_name="my_pipeline",
    models=[
        {"name": "preprocessor", "inputs": [...], "outputs": [...]},
        {"name": "model", "inputs": [...], "outputs": [...]},
        {"name": "postprocessor", "inputs": [...], "outputs": [...]}
    ]
)
```

## 🐳 Docker Deployment

### Build Custom Image

```bash
cd tools/multimodal-deploy
docker build -f docker/Dockerfile.multimodal -t my-deployment:latest .
```

### Run with Docker Compose

```bash
# Start services
docker-compose up -d

# Deploy a model
docker-compose exec trt-deploy trt-multimodal-deploy deploy \
  --model bert-base-uncased \
  --enable-triton

# Check Triton server status
curl http://localhost:8000/v2/health/ready

# Stop services
docker-compose down
```

## 📊 Performance Optimization

### Best Practices

1. **Use FP16 precision** for 2x speedup with minimal accuracy loss
2. **Enable CUDA graphs** for reduced kernel launch overhead
3. **Configure dynamic batching** in Triton for better throughput
4. **Use optimization profiles** for variable input shapes
5. **Enable model warmup** to avoid cold-start latency

### Benchmarking

```bash
# Use Triton's perf_analyzer
docker run -it --net=host nvcr.io/nvidia/tritonserver:24.07-py3-sdk \
  perf_analyzer -m bert -u localhost:8001 --concurrency-range 1:4
```

## 🔍 Troubleshooting

### Common Issues

#### 1. Unsupported ONNX Operators

**Error**: `Operator 'OneHot' not supported in TensorRT`

**Solution**: 
- Try a different ONNX opset version: `--opset-version 16`
- Use Polygraphy to replace unsupported ops
- Check TensorRT operator support: https://docs.nvidia.com/deeplearning/tensorrt/operators/

#### 2. Dynamic Shape Errors

**Error**: `Shape mismatch during inference`

**Solution**:
- Ensure optimization profiles cover your input range
- Use `--auto-profiles` flag
- Manually specify shapes in config file

#### 3. Out of Memory

**Error**: `CUDA out of memory`

**Solution**:
- Reduce `--workspace` size
- Lower `--max-batch-size`
- Use INT8 quantization
- Enable model instance groups with smaller batch sizes

#### 4. Triton Model Not Ready

**Error**: `Model not ready`

**Solution**:
- Check Triton logs: `docker logs triton-inference-server`
- Validate config: `trt-multimodal-deploy validate --config config.pbtxt`
- Ensure engine file is in correct location: `model_repository/model_name/1/model.plan`

## 🧪 Testing

Run the test suite:

```bash
cd tools/multimodal-deploy
python -m pytest tests/
```

## 📚 Examples

See the `examples/` directory for complete deployment examples:

- `examples/bert_deployment.sh` - BERT model deployment
- `examples/resnet_deployment.sh` - ResNet50 deployment
- `examples/whisper_deployment.sh` - Whisper audio model
- `examples/flux_deployment.sh` - FLUX diffusion model

## 🤝 Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](../../CONTRIBUTING.md) for guidelines.

## 📄 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](../../LICENSE) file for details.

## 🙏 Acknowledgments

- NVIDIA TensorRT Team
- NVIDIA Triton Inference Server Team
- HuggingFace Transformers
- ONNX Community

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
- **Discussions**: [TensorRT Forums](https://forums.developer.nvidia.com/c/accelerated-computing/deep-learning/tensorrt/)
- **Documentation**: [TensorRT Docs](https://docs.nvidia.com/deeplearning/tensorrt/)

## 🗺️ Roadmap

- [ ] Support for more model architectures
- [ ] Automatic calibration for INT8 quantization
- [ ] Web UI for deployment management
- [ ] Kubernetes deployment templates
- [ ] Performance profiling dashboard
- [ ] Multi-GPU deployment support

---

**Note**: This tool addresses GitHub Issue #4640 and provides the requested one-click containerized workflow for multi-modal model deployment. For questions or feature requests, please open an issue on GitHub.
