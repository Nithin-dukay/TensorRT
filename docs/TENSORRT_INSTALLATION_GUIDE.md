# TensorRT Installation Guide with ONNX Support

This comprehensive guide will help you set up TensorRT with ONNX support on NVIDIA hardware with compute capability SM 7.5 or higher.

## Table of Contents
- [Prerequisites](#prerequisites)
- [System Requirements Check](#system-requirements-check)
- [Installation Methods](#installation-methods)
  - [Method 1: Pip Installation (Recommended)](#method-1-pip-installation-recommended)
  - [Method 2: Docker Setup](#method-2-docker-setup)
  - [Method 3: Build from Source](#method-3-build-from-source)
- [Verifying ONNX Support](#verifying-onnx-support)
- [Testing Your Installation](#testing-your-installation)
- [Troubleshooting](#troubleshooting)

---

## Prerequisites

### Hardware Requirements
- **NVIDIA GPU** with compute capability **SM 7.5 or higher**
  - Supported GPUs include:
    - RTX 20 series (Turing: SM 7.5)
    - RTX 30 series (Ampere: SM 8.0, 8.6, 8.7)
    - RTX 40 series (Ada Lovelace: SM 8.9)
    - RTX 50 series (Blackwell: SM 10.0, 12.0)
    - A100, A10, A30 (Ampere: SM 8.0)
    - H100, H200 (Hopper: SM 9.0)
    - And other professional/datacenter GPUs

### Software Requirements
- **Operating System**: Linux (Ubuntu 20.04/22.04/24.04, RHEL 8/9, Rocky Linux 8/9) or Windows 10/11
- **NVIDIA Driver**: Latest recommended (≥ 525.x for CUDA 12.x, ≥ 450.x for CUDA 11.x)
- **CUDA Toolkit**: 
  - CUDA 12.9.0 or CUDA 13.0.0 (recommended)
  - CUDA 11.8+ (minimum)
- **Python**: 3.10, 3.11, 3.12, or 3.13
- **cuDNN**: 8.9 or later (optional but recommended for some operations)

---

## System Requirements Check

Before installation, verify your system meets the requirements:

### Check GPU Compute Capability

**Linux:**
```bash
# Using nvidia-smi
nvidia-smi --query-gpu=name,compute_cap --format=csv

# Or using CUDA samples (if installed)
/usr/local/cuda/extras/demo_suite/deviceQuery
```

**Python method:**
```python
import torch
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}")
    print(f"Compute Capability: {props.major}.{props.minor}")
    if props.major * 10 + props.minor >= 75:
        print("✓ Your GPU supports TensorRT (SM 7.5+)")
    else:
        print("✗ Your GPU does not meet minimum requirements (SM 7.5+)")
else:
    print("No CUDA-capable GPU detected")
```

### Automated System Check

We provide a convenience script to check your system:

```bash
# Clone the repository
git clone https://github.com/NVIDIA/TensorRT.git
cd TensorRT

# Run the compatibility checker
python3 tools/check_system_compatibility.py
```

---

## Installation Methods

### Method 1: Pip Installation (Recommended)

This is the **easiest and fastest** method for most users. The pip package includes ONNX parser support.

#### Step 1: Install TensorRT

```bash
# Ensure pip is up to date
pip install --upgrade pip

# Install TensorRT (includes ONNX parser)
pip install tensorrt

# Optional: Install additional packages for development
pip install tensorrt[numpy]  # Includes numpy
```

#### Step 2: Verify Installation

```python
import tensorrt as trt
print(f"TensorRT version: {trt.__version__}")

# Check ONNX parser availability
print(f"ONNX parser available: {hasattr(trt, 'OnnxParser')}")
```

**Expected output:**
```
TensorRT version: 10.13.3.9
ONNX parser available: True
```

#### Step 3: Install ONNX (for model conversion)

```bash
pip install onnx onnxruntime
```

---

### Method 2: Docker Setup

Docker provides a consistent environment with all dependencies pre-installed. This is ideal for development and testing.

#### Prerequisites
- Docker ≥ 19.03
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)

#### Step 1: Install NVIDIA Container Toolkit

**Ubuntu/Debian:**
```bash
# Add the package repositories
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
    sudo tee /etc/apt/sources.list.d/nvidia-docker.list

# Install nvidia-container-toolkit
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
```

**RHEL/CentOS/Rocky Linux:**
```bash
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.repo | \
    sudo tee /etc/yum.repos.d/nvidia-docker.repo

sudo yum install -y nvidia-container-toolkit
sudo systemctl restart docker
```

#### Step 2: Clone TensorRT Repository

```bash
git clone -b main https://github.com/NVIDIA/TensorRT.git
cd TensorRT
git submodule update --init --recursive
```

#### Step 3: Build Docker Container

**For Ubuntu 22.04 with CUDA 13.0:**
```bash
./docker/build.sh --file docker/ubuntu-22.04.Dockerfile --tag tensorrt-ubuntu22.04-cuda13.0
```

**For Rocky Linux 8 with CUDA 12.9:**
```bash
./docker/build.sh --file docker/rockylinux8.Dockerfile --tag tensorrt-rockylinux8-cuda12.9
```

#### Step 4: Launch Container

```bash
./docker/launch.sh --tag tensorrt-ubuntu22.04-cuda13.0 --gpus all
```

Inside the container, TensorRT and ONNX parser are pre-installed and ready to use.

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
    pkg-config \
    wget \
    python3 \
    python3-pip \
    python3-dev \
    libssl-dev
```

**RHEL/Rocky Linux:**
```bash
sudo dnf groupinstall "Development Tools"
sudo dnf install -y cmake git pkg-config wget python3 python3-pip python3-devel openssl-devel
```

#### Step 2: Install CUDA Toolkit

Download and install from [NVIDIA CUDA Downloads](https://developer.nvidia.com/cuda-downloads).

**Example for Ubuntu 22.04:**
```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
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
# wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz
# tar -xvzf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz
# export TRT_LIBPATH=$(pwd)/TensorRT-10.13.3.9
```

#### Step 4: Clone and Build TensorRT OSS

```bash
# Clone repository
git clone -b main https://github.com/NVIDIA/TensorRT.git
cd TensorRT
git submodule update --init --recursive

# Create build directory
mkdir -p build && cd build

# Configure CMake
# For SM 7.5+ GPUs (default includes 75, 80, 86, 87, 89, 90, 100, 120)
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=$(pwd)/out

# Or specify specific GPU architectures to reduce build time
# For RTX 3090 (SM 8.6):
# cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=$(pwd)/out -DGPU_ARCHS="86"

# Build (use all CPU cores)
make -j$(nproc)
```

#### Step 5: Install Python Bindings

```bash
# Install TensorRT Python package from the GA build
pip install $TRT_LIBPATH/python/tensorrt-*-cp3*-linux_x86_64.whl

# Set library path
export LD_LIBRARY_PATH=$TRT_LIBPATH/lib:$(pwd)/out:$LD_LIBRARY_PATH
```

---

## Verifying ONNX Support

After installation, verify that ONNX parser is available:

### Python Verification

```python
import tensorrt as trt

# Create a logger
logger = trt.Logger(trt.Logger.WARNING)

# Try to create an ONNX parser
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)

if parser:
    print("✓ ONNX parser is available and working!")
    print(f"  TensorRT version: {trt.__version__}")
    print(f"  ONNX parser version: {parser.get_onnx_parser_version()}")
else:
    print("✗ ONNX parser is not available")
```

### Command-line Verification (if built from source)

```bash
# Check if ONNX parser library exists
ls -lh $TRT_LIBPATH/lib/libnvonnxparser.so*

# Or in build output
ls -lh build/out/libnvonnxparser.so*
```

---

## Testing Your Installation

### Test 1: Basic TensorRT Functionality

```python
import tensorrt as trt
import numpy as np

# Create logger
logger = trt.Logger(trt.Logger.INFO)

# Create builder
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))

# Add a simple layer
input_tensor = network.add_input(name="input", dtype=trt.float32, shape=(1, 3, 224, 224))
layer = network.add_identity(input_tensor)
layer.get_output(0).name = "output"
network.mark_output(layer.get_output(0))

# Build engine
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
serialized_engine = builder.build_serialized_network(network, config)

if serialized_engine:
    print("✓ Successfully built a TensorRT engine!")
else:
    print("✗ Failed to build engine")
```

### Test 2: ONNX Model Conversion

Create a simple ONNX model and convert it to TensorRT:

```python
import tensorrt as trt
import numpy as np

# For this test, you'll need an ONNX model
# Here's how to create a simple one using PyTorch:
try:
    import torch
    import torch.nn as nn
    
    # Create a simple model
    class SimpleModel(nn.Module):
        def __init__(self):
            super(SimpleModel, self).__init__()
            self.conv = nn.Conv2d(3, 16, 3, padding=1)
            self.relu = nn.ReLU()
        
        def forward(self, x):
            return self.relu(self.conv(x))
    
    # Export to ONNX
    model = SimpleModel()
    dummy_input = torch.randn(1, 3, 224, 224)
    torch.onnx.export(model, dummy_input, "simple_model.onnx", 
                      input_names=['input'], output_names=['output'],
                      dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}})
    
    print("✓ Created ONNX model: simple_model.onnx")
    
    # Convert ONNX to TensorRT
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    with open("simple_model.onnx", "rb") as f:
        if parser.parse(f.read()):
            print("✓ Successfully parsed ONNX model!")
            
            # Build engine
            config = builder.create_builder_config()
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
            serialized_engine = builder.build_serialized_network(network, config)
            
            if serialized_engine:
                print("✓ Successfully converted ONNX model to TensorRT!")
                
                # Save engine
                with open("simple_model.trt", "wb") as f:
                    f.write(serialized_engine)
                print("✓ Saved TensorRT engine to simple_model.trt")
            else:
                print("✗ Failed to build TensorRT engine")
        else:
            print("✗ Failed to parse ONNX model")
            for i in range(parser.num_errors):
                print(parser.get_error(i))
                
except ImportError:
    print("PyTorch not installed. Skipping ONNX model creation test.")
    print("Install with: pip install torch torchvision")
```

### Test 3: Run TensorRT Samples (if built from source)

```bash
cd TensorRT/build/out

# Run sample MNIST
./sample_mnist

# Run ONNX MNIST sample
./sample_onnx_mnist

# Run dynamic shapes sample
./sample_dynamic_reshape
```

---

## Troubleshooting

### Issue 1: "No module named 'tensorrt'"

**Solution:**
```bash
# Ensure pip installation completed successfully
pip install --upgrade tensorrt

# Check if installed
pip list | grep tensorrt

# If using virtual environment, ensure it's activated
source venv/bin/activate  # Linux
# or
venv\Scripts\activate  # Windows
```

### Issue 2: "CUDA driver version is insufficient"

**Solution:**
- Update your NVIDIA driver to the latest version
- Check compatibility: CUDA 12.x requires driver ≥ 525.x, CUDA 11.x requires driver ≥ 450.x

```bash
# Check current driver version
nvidia-smi

# Update driver (Ubuntu)
sudo ubuntu-drivers autoinstall
sudo reboot
```

### Issue 3: "Could not load dynamic library 'libnvinfer.so'"

**Solution:**
```bash
# Add TensorRT library path to LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$TRT_LIBPATH/lib:$LD_LIBRARY_PATH

# Make it permanent (add to ~/.bashrc)
echo 'export LD_LIBRARY_PATH=$TRT_LIBPATH/lib:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

### Issue 4: "GPU compute capability is insufficient"

**Solution:**
- Verify your GPU's compute capability: `nvidia-smi --query-gpu=compute_cap --format=csv`
- TensorRT requires SM 7.5+. If your GPU is older, you'll need to upgrade hardware.

### Issue 5: ONNX Parser Not Found

**Solution:**
```bash
# If using pip installation, reinstall
pip uninstall tensorrt
pip install tensorrt

# If building from source, ensure BUILD_PARSERS is ON
cd TensorRT/build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=$(pwd)/out -DBUILD_PARSERS=ON
make -j$(nproc)
```

### Issue 6: Import Error on Windows

**Solution:**
```powershell
# Ensure CUDA bin directory is in PATH
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin;$env:PATH"

# Add TensorRT lib to PATH
$env:PATH = "$env:TRT_LIBPATH\lib;$env:PATH"
```

### Issue 7: Version Mismatch Errors

**Solution:**
- Ensure CUDA, cuDNN, and TensorRT versions are compatible
- Check [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/) for compatibility matrix

### Issue 8: Out of Memory During Build

**Solution:**
```bash
# Reduce parallel jobs
make -j4  # Instead of -j$(nproc)

# Or build specific architectures only
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=$(pwd)/out -DGPU_ARCHS="86"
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
4. For enterprise support, consider [NVIDIA AI Enterprise](https://www.nvidia.com/en-us/data-center/products/ai-enterprise/)

---

**Last Updated**: December 2025  
**TensorRT Version**: 10.13.3.9  
**Supported CUDA Versions**: 12.9, 13.0
