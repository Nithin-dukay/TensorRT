# TensorRT Installation Guide with ONNX Support

This guide provides comprehensive instructions for setting up TensorRT with ONNX support on NVIDIA hardware with compute capability SM 7.5 or higher.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Verify Your System](#verify-your-system)
3. [Installation Methods](#installation-methods)
   - [Method 1: Pip Installation (Recommended)](#method-1-pip-installation-recommended)
   - [Method 2: Docker Setup](#method-2-docker-setup)
   - [Method 3: Build from Source](#method-3-build-from-source)
4. [Verify Installation](#verify-installation)
5. [ONNX Support](#onnx-support)
6. [Troubleshooting](#troubleshooting)

---

## Prerequisites

### Hardware Requirements

- **NVIDIA GPU** with compute capability **SM 7.5 or higher**
  - Supported GPUs include:
    - RTX 20 series (Turing: SM 7.5)
    - RTX 30 series (Ampere: SM 8.0, 8.6)
    - RTX 40 series (Ada Lovelace: SM 8.9)
    - RTX 50 series (Blackwell: SM 10.0, 12.0)
    - A100, A10, A30 (Ampere: SM 8.0, 8.6)
    - H100, H200 (Hopper: SM 9.0)
    - And newer architectures

### Software Requirements

- **Operating System**: Linux (Ubuntu 20.04/22.04/24.04, RHEL 8/9, or similar)
- **NVIDIA Driver**: Latest recommended (≥ 525.x for CUDA 12.x, ≥ 450.x for CUDA 11.x)
- **CUDA Toolkit**: 
  - CUDA 12.9.0 or CUDA 13.0.0 (recommended)
  - CUDA 11.8+ (minimum)
- **Python**: 3.10, 3.11, 3.12, or 3.13
- **pip**: Version 19.0 or higher

### Optional Requirements

- **cuDNN**: 8.9 or higher (optional, for some advanced features)
- **Docker**: For containerized development environment
- **CMake**: 3.31+ (only for building from source)

---

## Verify Your System

Before installation, verify your system meets the requirements:

### Check GPU Compute Capability

```bash
# Using nvidia-smi
nvidia-smi --query-gpu=name,compute_cap --format=csv

# Or use the provided verification script
python3 tools/check_system_compatibility.py
```

### Check CUDA Installation

```bash
nvcc --version
# Should show CUDA 11.8 or higher
```

### Check Python Version

```bash
python3 --version
# Should show Python 3.10 or higher
```

---

## Installation Methods

### Method 1: Pip Installation (Recommended)

This is the **easiest and fastest** method for most users. The pip package includes ONNX parser support.

#### Step 1: Install TensorRT

```bash
# Upgrade pip first
pip3 install --upgrade pip

# Install TensorRT (includes ONNX parser)
pip3 install tensorrt
```

#### Step 2: Install Additional Dependencies (Optional)

```bash
# For ONNX model conversion and validation
pip3 install onnx onnxruntime

# For working with models
pip3 install numpy pillow

# For CUDA Python bindings (optional)
pip3 install cuda-python
```

#### Step 3: Verify Installation

```bash
python3 -c "import tensorrt as trt; print(f'TensorRT version: {trt.__version__}')"
```

**Expected output:**
```
TensorRT version: 10.13.3
```

---

### Method 2: Docker Setup

Docker provides a pre-configured environment with all dependencies. Ideal for development and testing.

#### Prerequisites

```bash
# Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh

# Install NVIDIA Container Toolkit
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
  sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

#### Step 1: Clone TensorRT Repository

```bash
git clone -b main https://github.com/nvidia/TensorRT
cd TensorRT
git submodule update --init --recursive
```

#### Step 2: Build Docker Container

```bash
# For Ubuntu 22.04 with CUDA 13.0 (default)
./docker/build.sh --file docker/ubuntu-22.04.Dockerfile --tag tensorrt-ubuntu22.04-cuda13.0

# For Rocky Linux 8 with CUDA 12.9
./docker/build.sh --file docker/rockylinux8.Dockerfile --tag tensorrt-rockylinux8-cuda12.9
```

#### Step 3: Launch Container

```bash
./docker/launch.sh --tag tensorrt-ubuntu22.04-cuda13.0 --gpus all
```

Inside the container, TensorRT is pre-installed at `/usr/lib/x86_64-linux-gnu`.

---

### Method 3: Build from Source

Building from source gives you access to the latest features and allows customization.

#### Step 1: Install Prerequisites

```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install -y \
    build-essential \
    cmake \
    git \
    pkg-config \
    wget \
    python3 \
    python3-pip \
    python3-dev

# Install CUDA Toolkit (if not already installed)
# Download from: https://developer.nvidia.com/cuda-downloads
```

#### Step 2: Clone Repository

```bash
git clone -b main https://github.com/nvidia/TensorRT
cd TensorRT
git submodule update --init --recursive
```

#### Step 3: Download TensorRT GA Release

```bash
cd ~/Downloads

# For CUDA 13.0
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz
tar -xvzf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz

# Set environment variable
export TRT_LIBPATH=$(pwd)/TensorRT-10.13.3.9
```

#### Step 4: Build TensorRT OSS

```bash
cd /path/to/TensorRT
mkdir -p build && cd build

# Configure with CMake
cmake .. \
  -DTRT_LIB_DIR=$TRT_LIBPATH \
  -DTRT_OUT_DIR=$(pwd)/out \
  -DGPU_ARCHS="75 80 86 89 90"

# Build (use all CPU cores)
make -j$(nproc)
```

#### Step 5: Install Python Bindings

```bash
# Install TensorRT Python package from GA release
pip3 install $TRT_LIBPATH/python/tensorrt-*-cp3*-linux_x86_64.whl
```

#### Step 6: Set Environment Variables

```bash
# Add to ~/.bashrc or ~/.zshrc
export LD_LIBRARY_PATH=$TRT_LIBPATH/lib:$LD_LIBRARY_PATH
export PATH=/path/to/TensorRT/build/out:$PATH
```

---

## Verify Installation

### Test 1: Import TensorRT

```python
import tensorrt as trt

# Print version
print(f"TensorRT version: {trt.__version__}")

# Create a logger (required for TensorRT operations)
logger = trt.Logger(trt.Logger.WARNING)
print("TensorRT logger created successfully!")

# Check available plugins
registry = trt.get_plugin_registry()
print(f"Number of registered plugins: {len(registry.plugin_creator_list)}")
```

### Test 2: Check ONNX Parser

```python
import tensorrt as trt

# Create logger
logger = trt.Logger(trt.Logger.WARNING)

# Create builder, network, and parser
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)

print("ONNX parser created successfully!")
print(f"TensorRT supports ONNX opset version: {parser.supports_model_v2()}")
```

### Test 3: Simple Engine Build

```python
import tensorrt as trt
import numpy as np

# Create logger
logger = trt.Logger(trt.Logger.WARNING)

# Create builder and network
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))

# Add a simple input layer
input_tensor = network.add_input(name="input", dtype=trt.float32, shape=(1, 3, 224, 224))

# Add a simple identity layer
identity = network.add_identity(input_tensor)
identity.get_output(0).name = "output"
network.mark_output(identity.get_output(0))

# Build engine
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB

serialized_engine = builder.build_serialized_network(network, config)

if serialized_engine:
    print("✓ Successfully built TensorRT engine!")
    print(f"  Engine size: {len(serialized_engine)} bytes")
else:
    print("✗ Failed to build engine")
```

---

## ONNX Support

TensorRT includes built-in ONNX parser support. Here's how to use it:

### Convert ONNX Model to TensorRT

```python
import tensorrt as trt
import numpy as np

def build_engine_from_onnx(onnx_file_path, engine_file_path):
    """Convert ONNX model to TensorRT engine"""
    
    # Create logger
    logger = trt.Logger(trt.Logger.WARNING)
    
    # Create builder
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    print(f"Loading ONNX file: {onnx_file_path}")
    with open(onnx_file_path, 'rb') as model:
        if not parser.parse(model.read()):
            print("ERROR: Failed to parse ONNX file")
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None
    
    print(f"✓ Successfully parsed ONNX model")
    print(f"  Network inputs: {[network.get_input(i).name for i in range(network.num_inputs)]}")
    print(f"  Network outputs: {[network.get_output(i).name for i in range(network.num_outputs)]}")
    
    # Build engine
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
    
    # Enable FP16 if supported
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("✓ FP16 mode enabled")
    
    print("Building TensorRT engine... This may take a few minutes")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("ERROR: Failed to build engine")
        return None
    
    # Save engine
    with open(engine_file_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"✓ Engine saved to {engine_file_path}")
    return serialized_engine

# Example usage
# build_engine_from_onnx("model.onnx", "model.engine")
```

### Supported ONNX Operators

TensorRT supports most common ONNX operators. To check supported operators:

```python
import tensorrt as trt

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)

# Check ONNX support
print(f"ONNX parser version: {parser.supports_model_v2()}")
```

For the complete list of supported operators, see:
- [TensorRT ONNX Operator Support](https://github.com/onnx/onnx-tensorrt/blob/main/docs/operators.md)

---

## Troubleshooting

### Issue 1: "No module named 'tensorrt'"

**Solution:**
```bash
# Ensure pip installation completed successfully
pip3 install --upgrade tensorrt

# Check installation
pip3 show tensorrt

# Verify Python can find the module
python3 -c "import sys; print('\n'.join(sys.path))"
```

### Issue 2: "CUDA driver version is insufficient"

**Solution:**
```bash
# Check current driver version
nvidia-smi

# Update NVIDIA driver
# Ubuntu/Debian:
sudo apt-get update
sudo apt-get install -y nvidia-driver-535  # or latest version

# Reboot after driver update
sudo reboot
```

### Issue 3: Compute Capability Not Supported

**Error:** `GPU compute capability X.X is not supported`

**Solution:**
- Verify your GPU has SM 7.5 or higher:
  ```bash
  nvidia-smi --query-gpu=compute_cap --format=csv,noheader
  ```
- If your GPU is older than SM 7.5, you'll need to use an older TensorRT version or upgrade your hardware.

### Issue 4: ONNX Parser Errors

**Error:** `Failed to parse ONNX file`

**Solution:**
```bash
# Verify ONNX model is valid
pip3 install onnx
python3 -c "import onnx; model = onnx.load('model.onnx'); onnx.checker.check_model(model)"

# Check ONNX opset version
python3 -c "import onnx; print(onnx.load('model.onnx').opset_import[0].version)"

# If opset is too new, try converting to a compatible version
pip3 install onnx-simplifier
python3 -m onnxsim model.onnx model_simplified.onnx
```

### Issue 5: Out of Memory During Engine Build

**Solution:**
```python
# Reduce workspace size
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)  # 256MB instead of 1GB

# Or enable memory optimization
config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
```

### Issue 6: Library Not Found (libcudnn.so, libnvinfer.so)

**Solution:**
```bash
# Add TensorRT libraries to LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/path/to/TensorRT/lib:$LD_LIBRARY_PATH

# Make permanent by adding to ~/.bashrc
echo 'export LD_LIBRARY_PATH=/path/to/TensorRT/lib:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc

# Verify libraries can be found
ldconfig -p | grep nvinfer
```

---

## Additional Resources

- **TensorRT Documentation**: https://docs.nvidia.com/deeplearning/tensorrt/
- **TensorRT Developer Guide**: https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/
- **TensorRT Quick Start Guide**: https://docs.nvidia.com/deeplearning/tensorrt/quick-start-guide/
- **ONNX-TensorRT GitHub**: https://github.com/onnx/onnx-tensorrt
- **TensorRT Forums**: https://forums.developer.nvidia.com/c/ai/tensorrt/
- **TensorRT Release Notes**: https://docs.nvidia.com/deeplearning/tensorrt/release-notes/

---

## Getting Help

If you encounter issues not covered in this guide:

1. Check the [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/) for known issues
2. Search [TensorRT Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
3. Open an issue on [GitHub](https://github.com/NVIDIA/TensorRT/issues)
4. For enterprise support, see [NVIDIA AI Enterprise](https://www.nvidia.com/en-us/data-center/products/ai-enterprise/)

---

**Last Updated**: December 2025  
**TensorRT Version**: 10.13.3.9  
**Supported CUDA Versions**: 12.9, 13.0
