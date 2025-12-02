# TensorRT Quick Start Guide

## For Users with NVIDIA GPU (SM 7.5+) and ONNX Support

### Option 1: Easiest Installation (Recommended)

```bash
# Install TensorRT with ONNX support
pip install tensorrt

# Verify installation
python3 -c "import tensorrt as trt; print(f'TensorRT {trt.__version__} installed successfully!')"
```

That's it! The pip package includes ONNX parser support out of the box.

### Option 2: Check System Compatibility First

```bash
# Clone the repository
git clone https://github.com/NVIDIA/TensorRT.git
cd TensorRT

# Run compatibility checker
python3 tools/check_system_compatibility.py
```

### Option 3: Docker Setup (For Development)

```bash
# Clone repository
git clone -b main https://github.com/NVIDIA/TensorRT.git
cd TensorRT
git submodule update --init --recursive

# Build Docker container
./docker/build.sh --file docker/ubuntu-22.04.Dockerfile --tag tensorrt-ubuntu22.04-cuda13.0

# Launch container
./docker/launch.sh --tag tensorrt-ubuntu22.04-cuda13.0 --gpus all
```

### Test Your Installation

```python
import tensorrt as trt

# Create logger and builder
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))

# Create ONNX parser
parser = trt.OnnxParser(network, logger)

if parser:
    print("✓ TensorRT with ONNX support is working!")
else:
    print("✗ ONNX parser not available")
```

### Need More Details?

See the [Complete Installation Guide](TENSORRT_INSTALLATION_GUIDE.md) for:
- Detailed system requirements
- Building from source
- Troubleshooting common issues
- Advanced configuration options

### Minimum Requirements

- **GPU**: NVIDIA GPU with compute capability SM 7.5 or higher
  - RTX 20/30/40/50 series
  - A100, A10, H100, etc.
- **CUDA**: 12.9 or 13.0 (recommended)
- **Python**: 3.10, 3.11, 3.12, or 3.13
- **OS**: Linux (Ubuntu 20.04+, RHEL 8+) or Windows 10/11

### Getting Help

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [TensorRT Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
- [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
