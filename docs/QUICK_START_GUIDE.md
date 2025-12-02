# TensorRT Quick Start Guide

## For Users with NVIDIA GPU (SM 7.5+)

### Step 1: Verify Your System

```bash
# Check if you have an NVIDIA GPU
nvidia-smi

# Run our compatibility checker
python3 tools/check_system_compatibility.py
```

### Step 2: Install TensorRT (Easiest Method)

```bash
# Install TensorRT with ONNX support
pip install tensorrt

# Optional: Install ONNX tools
pip install onnx onnxruntime
```

### Step 3: Verify Installation

```python
import tensorrt as trt

# Check version
print(f"TensorRT version: {trt.__version__}")

# Test ONNX parser
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)
print("✓ ONNX Parser is available!")
```

### Step 4: Run Your First Model

```python
import tensorrt as trt
import numpy as np

def build_engine_from_onnx(onnx_file_path):
    """Build TensorRT engine from ONNX file"""
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX
    with open(onnx_file_path, 'rb') as model:
        if not parser.parse(model.read()):
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None
    
    # Build engine
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
    
    # Enable FP16 if supported
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    
    return builder.build_serialized_network(network, config)

# Use it
# engine = build_engine_from_onnx('your_model.onnx')
```

## Need More Help?

📖 **[Complete Installation Guide](TENSORRT_INSTALLATION_GUIDE.md)** - Detailed instructions for all installation methods

🐛 **Troubleshooting** - See the [Troubleshooting section](TENSORRT_INSTALLATION_GUIDE.md#troubleshooting) in the installation guide

💬 **Community Support** - [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/17)

## Supported GPUs (SM 7.5+)

- ✅ RTX 20 series (Turing)
- ✅ RTX 30 series (Ampere)
- ✅ RTX 40 series (Ada Lovelace)
- ✅ RTX 50 series (Blackwell)
- ✅ A100, A10, A30 (Ampere)
- ✅ H100, H200 (Hopper)
- ✅ And newer architectures

Check your GPU: https://developer.nvidia.com/cuda-gpus
