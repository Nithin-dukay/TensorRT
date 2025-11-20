# TensorRT Multi-Modal Model Deployment Tool

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![TensorRT](https://img.shields.io/badge/TensorRT-10.13.3-brightgreen.svg)](https://developer.nvidia.com/tensorrt)
[![Triton](https://img.shields.io/badge/Triton-24.07-brightgreen.svg)](https://github.com/triton-inference-server)

**One-click containerized workflow for deploying multi-modal models using ONNX → TensorRT → Triton Server pipeline.**

This tool addresses GitHub Issue #4640 by providing a production-grade, automated deployment solution for multi-modal models (Vision, Language, Audio, Diffusion) with minimal manual configuration.

## 🚀 Features

- **One-Click Deployment**: Single command to convert, optimize, and deploy models
- **Multi-Modal Support**: Vision (ResNet, ViT), Language (BERT, GPT), Audio (Whisper), Diffusion (FLUX, Stable Diffusion), Vision-Language (LLaVA, Qwen-VL)
- **Automated Pipeline**: Model loading → ONNX conversion → TensorRT optimization → Triton deployment
- **HuggingFace Integration**: Direct model loading from HuggingFace Hub
- **Dynamic Shape Support**: Automatic optimization profile generation for variable batch sizes and sequence lengths
- **Precision Options**: FP16 and INT8 quantization support
- **Validation Tools**: Built-in compatibility checking and deployment validation
- **Docker Support**: Containerized environment with all dependencies pre-installed
- **Production Ready**: Triton Inference Server integration with optimized configurations

## 📋 Prerequisites

### Hardware Requirements
- NVIDIA GPU with compute capability 7.5+ (Turing, Ampere, Ada Lovelace, Hopper, Blackwell)
- Recommended: H100, H200, RTX 5090, B200, B300, A100, RTX 4090

### Software Requirements
- CUDA 12.x or 13.x
- Docker with NVIDIA Container Toolkit
- Python 3.10+
- TensorRT 10.13.3+

## 🔧 Installation

### Option 1: Docker (Recommended)

```bash
# Clone the repository
git clone https://github.com/NVIDIA/TensorRT.git
cd TensorRT/tools/multimodal-deploy

# Build the Docker image
docker build -f Dockerfile.multimodal -t trt-multimodal:latest .

# Or use Docker Compose
docker-compose build
```

### Option 2: Native Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Install TensorRT (if not already installed)
pip install tensorrt

# Make CLI tool executable
chmod +x trt_multimodal_deploy.py

# Add to PATH (optional)
export PATH="$PATH:$(pwd)"
```

## 📖 Quick Start

### Example 1: Deploy ResNet-50 with Triton

```bash
trt-multimodal-deploy \
  --model microsoft/resnet-50 \
  --model-name resnet50 \
  --enable-triton \
  --fp16 \
  --work-dir ./workspace/resnet50
```

### Example 2: Deploy FLUX Diffusion Model

```bash
trt-multimodal-deploy \
  --config configs/flux.yaml \
  --verbose
```

### Example 3: Deploy Whisper Speech-to-Text

```bash
trt-multimodal-deploy \
  --config configs/whisper.yaml
```

### Example 4: Deploy from Local Model

```bash
trt-multimodal-deploy \
  --model-path ./my_model \
  --model-name my_model \
  --enable-triton \
  --fp16
```

## 🐳 Docker Usage

### Using Docker Compose (Easiest)

```bash
# Start the deployment environment
docker-compose up -d

# Run deployment inside container
docker exec -it trt-multimodal-converter bash
trt-multimodal-deploy --config /opt/multimodal-deploy/configs/flux.yaml

# Triton server will automatically serve the model
# Access at http://localhost:8000
```

### Using Docker Run

```bash
# Run conversion
docker run --gpus all --rm \
  -v $(pwd)/workspace:/workspace \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  trt-multimodal:latest \
  trt-multimodal-deploy \
    --model microsoft/resnet-50 \
    --model-name resnet50 \
    --enable-triton \
    --fp16

# Start Triton Server
docker run --gpus all --rm \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v $(pwd)/workspace/resnet50/model_repository:/models \
  nvcr.io/nvidia/tritonserver:24.07-py3 \
  tritonserver --model-repository=/models
```

## 📝 Configuration Files

Configuration files provide fine-grained control over the deployment process. See `configs/` directory for examples.

### Configuration Structure

```yaml
# Model source
model: "huggingface/model-name"
revision: "commit-hash"  # Optional
model_name: "deployment_name"

# Input/Output specification
input_names: ["input_ids", "attention_mask"]
output_names: ["logits"]

input_shapes:
  input_ids: [1, 512]
  attention_mask: [1, 512]

# Dynamic shapes for variable inputs
dynamic_axes:
  input_ids:
    0: "batch_size"
    1: "sequence_length"

min_shapes:
  input_ids: [1, 1]
opt_shapes:
  input_ids: [1, 256]
max_shapes:
  input_ids: [4, 512]

# TensorRT settings
fp16: true
int8: false
workspace_size: 4096  # MB
use_cuda_graph: true

# Triton settings
enable_triton: true
max_batch_size: 0  # Dynamic

triton_inputs:
  - name: "input_ids"
    dtype: "int64"
    dims: [512]

triton_outputs:
  - name: "logits"
    dtype: "float32"
    dims: [512, 32000]

instance_group:
  - count: 1
    kind: "KIND_GPU"
    gpus: [0]

dynamic_batching:
  preferred_batch_size: [1, 2, 4]
  max_queue_delay_microseconds: 100

optimization:
  cuda:
    graphs: true
```

## 🎯 Supported Models

### Vision Models
- ResNet (all variants)
- EfficientNet
- Vision Transformer (ViT)
- DINO
- CLIP Vision Encoder

### Language Models
- BERT, RoBERTa, DeBERTa
- GPT-2, GPT-Neo
- T5, BART
- Qwen, LLaMA (with modifications)

### Audio Models
- Whisper (all sizes)
- Wav2Vec2
- HuBERT

### Diffusion Models
- FLUX.1 (Dev, Schnell)
- Stable Diffusion (1.5, 2.1, XL, 3.0, 3.5)
- ControlNet
- Stable Cascade

### Multi-Modal Models
- LLaVA (1.5, 1.6)
- Qwen-VL
- CLIP (full model)

## 🔍 CLI Reference

```
Usage: trt-multimodal-deploy [OPTIONS]

Options:
  --model TEXT              HuggingFace model name
  --model-path TEXT         Local path to model
  --model-name TEXT         Name for deployed model [required]
  --revision TEXT           Model revision/commit hash
  --config TEXT             Path to YAML configuration file
  --enable-triton           Enable Triton Inference Server setup
  --fp16                    Enable FP16 precision
  --int8                    Enable INT8 precision
  --work-dir TEXT           Working directory for outputs
  --triton-url TEXT         Triton server URL for validation
  --verbose                 Enable verbose logging
  --help                    Show this message and exit
```

## 🧪 Testing Deployment

After deployment, test your model with the generated client:

```bash
# The tool generates a client script automatically
python workspace/<model_name>/<model_name>_client.py
```

Or use the Triton client directly:

```python
import tritonclient.http as httpclient
import numpy as np

# Connect to Triton
client = httpclient.InferenceServerClient(url="localhost:8000")

# Check model status
if client.is_model_ready("resnet50"):
    print("Model is ready!")

# Prepare input
input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
inputs = [httpclient.InferInput("input", input_data.shape, "FP32")]
inputs[0].set_data_from_numpy(input_data)

# Run inference
outputs = [httpclient.InferRequestedOutput("output")]
results = client.infer("resnet50", inputs, outputs=outputs)

# Get results
output = results.as_numpy("output")
print(f"Output shape: {output.shape}")
```

## 🐛 Troubleshooting

### Common Issues

#### 1. ONNX Conversion Errors

**Problem**: Unsupported operators (OneHot, IsNan, NonMaxSuppression)

**Solution**:
- Use a higher ONNX opset version: `--opset-version 17`
- Simplify model architecture
- Check operator compatibility: [TensorRT Operator Support](https://docs.nvidia.com/deeplearning/tensorrt/support-matrix/index.html)

#### 2. TensorRT Build Failures

**Problem**: Out of memory during engine building

**Solution**:
```bash
# Increase workspace size
trt-multimodal-deploy --workspace-size 8192 ...

# Or reduce batch size in optimization profiles
```

**Problem**: Unsupported layer types

**Solution**:
- Enable verbose mode to see detailed errors: `--verbose`
- Check TensorRT version compatibility
- Consider using TensorRT plugins for custom operators

#### 3. Dynamic Shape Issues

**Problem**: Shape mismatch errors

**Solution**:
```yaml
# Ensure min/opt/max shapes are properly configured
min_shapes:
  input: [1, 3, 224, 224]
opt_shapes:
  input: [1, 3, 224, 224]
max_shapes:
  input: [8, 3, 224, 224]
```

#### 4. Triton Deployment Issues

**Problem**: Model not loading in Triton

**Solution**:
- Check Triton logs: `docker logs triton-inference-server`
- Verify config.pbtxt syntax
- Ensure TensorRT versions match between build and runtime
- Check file permissions on model repository

#### 5. CUDA/GPU Issues

**Problem**: CUDA out of memory

**Solution**:
- Reduce batch size
- Enable FP16: `--fp16`
- Reduce workspace size
- Use smaller optimization profiles

**Problem**: GPU not detected

**Solution**:
```bash
# Verify NVIDIA Docker runtime
docker run --rm --gpus all nvidia/cuda:12.0-base nvidia-smi

# Check NVIDIA Container Toolkit installation
nvidia-ctk --version
```

### Validation Tools

```bash
# Check system requirements
python -c "from src.validator import Validator; v = Validator(); print(v.check_system_requirements())"

# Validate ONNX compatibility
python -c "from src.validator import Validator; v = Validator(); print(v.validate_onnx_compatibility('model.onnx'))"

# Validate Triton deployment
python -c "from src.validator import Validator; v = Validator(); print(v.validate_triton_deployment('model_name'))"
```

## 📊 Performance Optimization

### Best Practices

1. **Use FP16 for Modern GPUs**
   ```bash
   --fp16  # 2-3x speedup on Ampere/Ada/Hopper
   ```

2. **Enable CUDA Graphs**
   ```yaml
   use_cuda_graph: true  # Reduces kernel launch overhead
   ```

3. **Optimize Batch Sizes**
   ```yaml
   dynamic_batching:
     preferred_batch_size: [1, 2, 4, 8]
   ```

4. **Use Appropriate Workspace Size**
   ```bash
   --workspace-size 8192  # Larger = more optimization opportunities
   ```

5. **Profile Your Model**
   ```bash
   # TensorRT includes profiling in verbose mode
   --verbose
   ```

## 🤝 Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](../../CONTRIBUTING.md) for guidelines.

## 📄 License

This project is licensed under the Apache License 2.0 - see [LICENSE](../../LICENSE) for details.

## 🙏 Acknowledgments

- NVIDIA TensorRT Team
- NVIDIA Triton Inference Server Team
- HuggingFace for model hosting
- Open source community

## 📚 Additional Resources

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [Triton Inference Server Documentation](https://github.com/triton-inference-server/server)
- [ONNX Documentation](https://onnx.ai/)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [Triton Model Configuration](https://github.com/triton-inference-server/server/blob/main/docs/model_configuration.md)

## 💬 Support

- GitHub Issues: [TensorRT Issues](https://github.com/NVIDIA/TensorRT/issues)
- NVIDIA Developer Forums: [TensorRT Forum](https://forums.developer.nvidia.com/c/ai/tensorrt/)
- Triton Discussion: [Triton GitHub Discussions](https://github.com/triton-inference-server/server/discussions)

## 🗺️ Roadmap

- [ ] Support for quantization-aware training (QAT)
- [ ] Automatic calibration for INT8
- [ ] Multi-GPU deployment support
- [ ] Kubernetes deployment templates
- [ ] Performance benchmarking suite
- [ ] Web UI for deployment management
- [ ] Support for more model architectures
- [ ] Integration with MLOps platforms

---

**Note**: This tool is part of the TensorRT OSS project and addresses GitHub Issue #4640. For production deployments, always validate performance and accuracy for your specific use case.
