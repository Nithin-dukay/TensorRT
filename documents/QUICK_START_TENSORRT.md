# Quick Start: TensorRT with ONNX Support

This is a quick reference for setting up TensorRT on NVIDIA hardware with SM 7.5+.

## ⚡ Fastest Installation (Recommended)

```bash
# 1. Verify your system
python3 tools/check_system_compatibility.py

# 2. Install TensorRT (includes ONNX support)
pip3 install tensorrt

# 3. Install additional dependencies
pip3 install onnx onnxruntime numpy

# 4. Verify installation
python3 -c "import tensorrt as trt; print(f'TensorRT {trt.__version__} installed successfully!')"
```

## 🔍 System Requirements

- **GPU**: NVIDIA GPU with compute capability SM 7.5 or higher
  - RTX 20/30/40/50 series
  - A100, A10, H100, etc.
- **Driver**: Latest NVIDIA driver (≥ 450.x)
- **Python**: 3.10, 3.11, 3.12, or 3.13
- **CUDA**: 11.8+ (for source builds; not required for pip install)

## 📝 Quick Test

```python
import tensorrt as trt
import numpy as np

# Create logger
logger = trt.Logger(trt.Logger.WARNING)

# Test ONNX parser
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)

print("✓ TensorRT with ONNX support is working!")
```

## 📚 Full Documentation

For detailed instructions, troubleshooting, and advanced topics, see:
- [Complete Installation Guide](TENSORRT_INSTALLATION_GUIDE.md)
- [Main README](../README.md)

## 🆘 Common Issues

**Issue**: `ImportError: No module named 'tensorrt'`
```bash
pip3 install --upgrade tensorrt
```

**Issue**: GPU not detected
```bash
nvidia-smi  # Check if driver is working
```

**Issue**: Compute capability too low
- TensorRT 10.x requires SM 7.5+
- Check your GPU: `nvidia-smi --query-gpu=compute_cap --format=csv`

## 🔗 Resources

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [ONNX-TensorRT](https://github.com/onnx/onnx-tensorrt)
- [TensorRT Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
