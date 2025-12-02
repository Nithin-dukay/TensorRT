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
7. [Next Steps](#next-steps)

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

  > **Check your GPU**: Visit [NVIDIA CUDA GPUs](https://developer.nvidia.com/cuda-gpus) to find your GPU's compute capability.

### Software Requirements

- **Operating System**: Linux (Ubuntu 20.04+, RHEL 8+, etc.) or Windows 10/11
- **NVIDIA Driver**: Version 525.60.13 or later (for CUDA 12.x) or 450.80.02+ (for CUDA 11.x)
- **CUDA Toolkit**: 12.9 or 13.0 (recommended), or 11.8+
- **Python**: 3.8, 3.9, 3.10, 3.11, or 3.12
- **pip**: Version 19.0 or later

### Optional (for building from source)

- **cuDNN**: 8.9 or later
- **CMake**: 3.13 or later
- **GCC/G++**: 7.5 or later (Linux)
- **Visual Studio**: 2019 or later (Windows)

---

## Verify Your System

Before installation, verify your system meets the requirements:

### Check NVIDIA GPU and Compute Capability

```bash
# Install nvidia-smi if not already available (usually comes with NVIDIA drivers)
nvidia-smi

# Check compute capability using Python
python3 -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
```

Or use our compatibility checker script:

```bash
# Download and run the system compatibility checker
cd TensorRT
python3 tools/check_system_compatibility.py
```

### Check CUDA Installation

```bash
nvcc --version
# or
cat /usr/local/cuda/version.txt
```

### Check Python Version

```bash
python3 --version
pip3 --version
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

# Optional: Install additional packages for development
pip3 install tensorrt[numpy]  # Includes numpy
```

#### Step 2: Install ONNX Runtime (Optional but Recommended)

```bash
pip3 install onnx onnxruntime
```

#### Step 3: Verify Installation

```bash
python3 -c "import tensorrt as trt; print(f'TensorRT version: {trt.__version__}')"
```

**That's it!** You now have TensorRT with ONNX support installed.

---

### Method 2: Docker Setup

Docker provides a consistent environment with all dependencies pre-installed. This is ideal for development and testing.

#### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) >= 19.03
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)

#### Step 1: Install NVIDIA Container Toolkit

```bash
# Ubuntu/Debian
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
  sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

#### Step 2: Clone TensorRT Repository

```bash
git clone -b main https://github.com/nvidia/TensorRT TensorRT
cd TensorRT
git submodule update --init --recursive
```

#### Step 3: Build Docker Container

```bash
# For Ubuntu 22.04 with CUDA 13.0 (default)
./docker/build.sh --file docker/ubuntu-22.04.Dockerfile --tag tensorrt-ubuntu22.04-cuda13.0

# For Rocky Linux 8 with CUDA 12.9
./docker/build.sh --file docker/rockylinux8.Dockerfile --tag tensorrt-rockylinux8-cuda12.9
```

#### Step 4: Launch Container

```bash
./docker/launch.sh --tag tensorrt-ubuntu22.04-cuda13.0 --gpus all
```

Inside the container, TensorRT libraries are pre-installed at `/usr/lib/x86_64-linux-gnu`.

---

### Method 3: Build from Source

Building from source gives you the latest features and allows customization. This method is for advanced users.

#### Step 1: Install Prerequisites

**Ubuntu/Debian:**

```bash
sudo apt-get update
sudo apt-get install -y \
    build-essential \
    cmake \
    git \
    wget \
    pkg-config \
    python3 \
    python3-pip \
    python3-dev \
    libssl-dev
```

**RHEL/CentOS/Rocky Linux:**

```bash
sudo dnf groupinstall "Development Tools"
sudo dnf install -y cmake git wget python3 python3-pip python3-devel openssl-devel
```

#### Step 2: Install CUDA Toolkit

Download and install from [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads).

```bash
# Example for Ubuntu 22.04
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.0-1_all.deb
sudo dpkg -i cuda-keyring_1.0-1_all.deb
sudo apt-get update
sudo apt-get -y install cuda-toolkit-13-0
```

#### Step 3: Download TensorRT GA Build

```bash
cd ~/Downloads

# For CUDA 13.0
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz
tar -xvzf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz
export TRT_LIBPATH=$(pwd)/TensorRT-10.13.3.9

# For CUDA 12.9
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz
tar -xvzf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz
export TRT_LIBPATH=$(pwd)/TensorRT-10.13.3.9
```

#### Step 4: Clone TensorRT OSS Repository

```bash
git clone -b main https://github.com/nvidia/TensorRT TensorRT
cd TensorRT
git submodule update --init --recursive
export TRT_OSSPATH=$(pwd)
```

#### Step 5: Build TensorRT OSS

```bash
cd $TRT_OSSPATH
mkdir -p build && cd build

# Configure CMake
cmake .. \
  -DTRT_LIB_DIR=$TRT_LIBPATH \
  -DTRT_OUT_DIR=$(pwd)/out \
  -DCUDA_VERSION=13.0 \
  -DGPU_ARCHS="75 80 86 89 90"

# Build (use all available cores)
make -j$(nproc)
```

**For specific GPU architecture** (faster compilation):

```bash
# For RTX 30 series (SM 8.6)
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=$(pwd)/out -DGPU_ARCHS="86"

# For RTX 40 series (SM 8.9)
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=$(pwd)/out -DGPU_ARCHS="89"

# For H100 (SM 9.0)
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=$(pwd)/out -DGPU_ARCHS="90"
```

#### Step 6: Set Environment Variables

```bash
export LD_LIBRARY_PATH=$TRT_LIBPATH/lib:$TRT_OSSPATH/build/out:$LD_LIBRARY_PATH
export PATH=$TRT_OSSPATH/build/out:$PATH
```

Add these to your `~/.bashrc` or `~/.zshrc` for persistence:

```bash
echo "export TRT_LIBPATH=$TRT_LIBPATH" >> ~/.bashrc
echo "export TRT_OSSPATH=$TRT_OSSPATH" >> ~/.bashrc
echo "export LD_LIBRARY_PATH=\$TRT_LIBPATH/lib:\$TRT_OSSPATH/build/out:\$LD_LIBRARY_PATH" >> ~/.bashrc
echo "export PATH=\$TRT_OSSPATH/build/out:\$PATH" >> ~/.bashrc
source ~/.bashrc
```

---

## Verify Installation

### Test 1: Import TensorRT in Python

```python
import tensorrt as trt

# Print TensorRT version
print(f"TensorRT version: {trt.__version__}")

# Create a logger
logger = trt.Logger(trt.Logger.WARNING)
print(f"Logger created successfully: {logger}")

# Check builder
builder = trt.Builder(logger)
print(f"Builder created successfully: {builder}")
```

### Test 2: Check ONNX Parser

```python
import tensorrt as trt

# Create logger
logger = trt.Logger(trt.Logger.WARNING)

# Try to create ONNX parser
try:
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    print("✓ ONNX Parser is available and working!")
    print(f"  Parser version: {parser.get_error_desc(0) if parser.num_errors > 0 else 'OK'}")
except Exception as e:
    print(f"✗ ONNX Parser error: {e}")
```

### Test 3: Run a Sample Application

```bash
# If built from source, run sample applications
cd $TRT_OSSPATH/build/out
./sample_onnx_mnist
```

---

## ONNX Support

TensorRT includes built-in ONNX support through the ONNX parser. Here's how to use it:

### Convert and Run ONNX Model

```python
import tensorrt as trt
import numpy as np

# Create logger
logger = trt.Logger(trt.Logger.WARNING)

# Load ONNX model
def build_engine_from_onnx(onnx_file_path):
    """Build TensorRT engine from ONNX file"""
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX file
    with open(onnx_file_path, 'rb') as model:
        if not parser.parse(model.read()):
            print('ERROR: Failed to parse the ONNX file.')
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None
    
    # Build engine
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
    
    # Enable FP16 if supported
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    
    serialized_engine = builder.build_serialized_network(network, config)
    
    return serialized_engine

# Example usage
# engine = build_engine_from_onnx('model.onnx')
```

### Install Additional ONNX Tools

```bash
# Install ONNX and related tools
pip3 install onnx onnxruntime onnx-simplifier

# For model conversion from PyTorch/TensorFlow
pip3 install torch torchvision  # PyTorch
pip3 install tf2onnx  # TensorFlow to ONNX
```

### Example: Convert PyTorch Model to ONNX

```python
import torch
import torch.onnx

# Example model
model = torch.nn.Sequential(
    torch.nn.Linear(10, 20),
    torch.nn.ReLU(),
    torch.nn.Linear(20, 1)
)

# Dummy input
dummy_input = torch.randn(1, 10)

# Export to ONNX
torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
)

print("Model exported to model.onnx")
```

---

## Troubleshooting

### Issue 1: "No module named 'tensorrt'"

**Solution:**

```bash
# Ensure pip installation completed successfully
pip3 install --upgrade tensorrt

# Check Python path
python3 -c "import sys; print('\n'.join(sys.path))"

# Try installing with --user flag
pip3 install --user tensorrt
```

### Issue 2: "CUDA driver version is insufficient"

**Solution:**

Update your NVIDIA driver:

```bash
# Ubuntu
sudo apt-get update
sudo apt-get install -y nvidia-driver-535  # or latest version

# Check driver version
nvidia-smi
```

### Issue 3: Compute Capability Not Supported

**Error:** "GPU compute capability X.X is not supported"

**Solution:**

TensorRT requires SM 7.5 or higher. If your GPU is older:

1. Check your GPU's compute capability: [NVIDIA CUDA GPUs](https://developer.nvidia.com/cuda-gpus)
2. If SM < 7.5, you'll need to upgrade your GPU
3. For SM 7.0-7.2 GPUs, consider using an older TensorRT version (not recommended)

### Issue 4: ONNX Parser Not Found

**Solution:**

```bash
# Reinstall TensorRT with ONNX support
pip3 uninstall tensorrt
pip3 install tensorrt

# If building from source, ensure BUILD_PARSERS=ON
cd $TRT_OSSPATH/build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DBUILD_PARSERS=ON
make -j$(nproc)
```

### Issue 5: Library Loading Errors

**Error:** "cannot open shared object file: No such file or directory"

**Solution:**

```bash
# Add TensorRT libraries to LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# For pip installation
export LD_LIBRARY_PATH=$(python3 -c "import tensorrt; import os; print(os.path.dirname(tensorrt.__file__))")/lib:$LD_LIBRARY_PATH

# Make permanent
echo "export LD_LIBRARY_PATH=/usr/local/cuda/lib64:\$LD_LIBRARY_PATH" >> ~/.bashrc
source ~/.bashrc
```

### Issue 6: CMake Build Failures

**Solution:**

```bash
# Clean build directory
cd $TRT_OSSPATH
rm -rf build
mkdir build && cd build

# Ensure all prerequisites are installed
sudo apt-get install -y build-essential cmake git wget pkg-config

# Verify CUDA installation
nvcc --version

# Rebuild with verbose output
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=$(pwd)/out
make VERBOSE=1 -j$(nproc)
```

### Issue 7: Python Version Mismatch

**Solution:**

```bash
# Check Python version
python3 --version

# TensorRT supports Python 3.8-3.12
# If using unsupported version, install compatible Python:
sudo apt-get install python3.10 python3.10-dev python3.10-venv
python3.10 -m pip install tensorrt
```

---

## Next Steps

### 1. Explore Samples

```bash
cd $TRT_OSSPATH/samples
ls -la

# Try ONNX MNIST sample
cd sampleOnnxMNIST
python3 sample.py
```

### 2. Read Documentation

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [TensorRT Quick Start Guide](https://docs.nvidia.com/deeplearning/tensorrt/quick-start-guide/index.html)
- [TensorRT Sample Support Guide](https://docs.nvidia.com/deeplearning/tensorrt/sample-support-guide/index.html)
- [ONNX-TensorRT GitHub](https://github.com/onnx/onnx-tensorrt)

### 3. Join the Community

- [TensorRT Discussion Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/17)
- [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
- [NVIDIA Developer Newsletter](https://www.nvidia.com/en-us/deep-learning-ai/triton-tensorrt-newsletter/)

### 4. Optimize Your Models

- Learn about [TensorRT optimization techniques](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#optimization)
- Explore [INT8 quantization](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)
- Try [dynamic shapes](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#work_dynamic_shapes)

---

## Additional Resources

### Performance Benchmarking

```bash
# Install trtexec (included with TensorRT)
trtexec --onnx=model.onnx --saveEngine=model.trt --fp16

# Run inference benchmark
trtexec --loadEngine=model.trt --iterations=1000
```

### Useful Commands

```bash
# Check TensorRT version
python3 -c "import tensorrt; print(tensorrt.__version__)"

# List available CUDA devices
python3 -c "import torch; print(f'CUDA devices: {torch.cuda.device_count()}')"

# Check GPU memory
nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv

# Monitor GPU usage in real-time
watch -n 1 nvidia-smi
```

---

## Support

If you encounter issues not covered in this guide:

1. Check [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html) for known issues
2. Search [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
3. Ask on [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/17)
4. For enterprise support, consider [NVIDIA AI Enterprise](https://www.nvidia.com/en-us/data-center/products/ai-enterprise/)

---

**Last Updated:** December 2024  
**TensorRT Version:** 10.13.3.9  
**Supported CUDA Versions:** 12.9, 13.0
