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

# For specific GPU architecture (e.g., RTX 3090 = SM 8.6)
# cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=$(pwd)/out -DGPU_ARCHS="86"

# Build (use all CPU cores)
make -j$(nproc)
```

#### Step 5: Set Environment Variables

```bash
export TRT_OSSPATH=/path/to/TensorRT
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$TRT_OSSPATH/build/out:$TRT_LIBPATH/lib
export PATH=$PATH:$TRT_OSSPATH/build/out
```

Add these to your `~/.bashrc` or `~/.zshrc` for persistence.

#### Step 6: Install Python Bindings

```bash
cd $TRT_LIBPATH/python
pip install tensorrt-10.13.3.9-cp310-none-linux_x86_64.whl
# Adjust the wheel filename based on your Python version
```

---

## Verifying ONNX Support

TensorRT includes built-in ONNX parser support. Here's how to verify it:

### Python Verification

```python
import tensorrt as trt

# Create a logger
logger = trt.Logger(trt.Logger.WARNING)

# Create a builder
builder = trt.Builder(logger)

# Create a network with explicit batch
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))

# Create ONNX parser
parser = trt.OnnxParser(network, logger)

print("✓ ONNX parser is available and working!")
print(f"TensorRT version: {trt.__version__}")
print(f"ONNX parser version: {parser.get_onnx_parser_version()}")
```

### Command-Line Verification (if built from source)

```bash
# Check if ONNX parser library exists
ls -la $TRT_OSSPATH/build/out/libnvonnxparser.so*

# Or in the TensorRT GA package
ls -la $TRT_LIBPATH/lib/libnvonnxparser.so*
```

---

## Testing Your Installation

### Test 1: Basic TensorRT Functionality

```python
import tensorrt as trt
import numpy as np

# Create logger
logger = trt.Logger(trt.Logger.INFO)

# Create builder and network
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
    print("✓ Successfully built TensorRT engine!")
else:
    print("✗ Failed to build engine")
```

### Test 2: ONNX Model Conversion

```python
import tensorrt as trt
import onnx

# Create a simple ONNX model for testing
def create_test_onnx_model():
    import onnx
    from onnx import helper, TensorProto
    
    # Create input
    input_tensor = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 3, 224, 224])
    output_tensor = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 3, 224, 224])
    
    # Create identity node
    node = helper.make_node('Identity', ['input'], ['output'])
    
    # Create graph
    graph = helper.make_graph([node], 'test_model', [input_tensor], [output_tensor])
    
    # Create model
    model = helper.make_model(graph, producer_name='tensorrt_test')
    
    # Save model
    onnx.save(model, 'test_model.onnx')
    return 'test_model.onnx'

# Create test model
onnx_file = create_test_onnx_model()

# Parse ONNX model with TensorRT
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)

# Read and parse ONNX file
with open(onnx_file, 'rb') as model:
    if parser.parse(model.read()):
        print("✓ Successfully parsed ONNX model!")
        print(f"Network has {network.num_layers} layers")
        print(f"Network has {network.num_inputs} inputs")
        print(f"Network has {network.num_outputs} outputs")
    else:
        print("✗ Failed to parse ONNX model")
        for error in range(parser.num_errors):
            print(parser.get_error(error))
```

### Test 3: Run Sample Application (if built from source)

```bash
cd $TRT_OSSPATH/build/out

# Run ONNX MNIST sample
./sample_onnx_mnist

# Run other samples
./sample_dynamic_reshape
./sample_int8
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

# Verify Python can find it
python3 -c "import tensorrt; print(tensorrt.__version__)"
```

### Issue 2: "CUDA driver version is insufficient"

**Solution:**
- Update your NVIDIA driver to the latest version
- For CUDA 12.x, you need driver ≥ 525.x
- For CUDA 13.x, you need driver ≥ 545.x

```bash
# Check current driver version
nvidia-smi

# Update driver (Ubuntu)
sudo apt-get update
sudo apt-get install --upgrade nvidia-driver-545
```

### Issue 3: "GPU compute capability is insufficient"

**Solution:**
- Verify your GPU's compute capability: `nvidia-smi --query-gpu=compute_cap --format=csv`
- TensorRT requires SM 7.5 or higher
- If your GPU is older (e.g., GTX 1080 = SM 6.1), you'll need to upgrade hardware

### Issue 4: "libnvinfer.so: cannot open shared object file"

**Solution:**
```bash
# Add TensorRT library path to LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/path/to/TensorRT/lib

# For pip installation, libraries should be in Python site-packages
python3 -c "import tensorrt; import os; print(os.path.dirname(tensorrt.__file__))"

# Add to ~/.bashrc for persistence
echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/path/to/TensorRT/lib' >> ~/.bashrc
source ~/.bashrc
```

### Issue 5: "ONNX parser not found"

**Solution:**
- If using pip: ONNX parser is included, ensure you have the latest version
- If building from source: Ensure `BUILD_PARSERS=ON` in CMake (default)

```bash
# Rebuild with parsers explicitly enabled
cd $TRT_OSSPATH/build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=$(pwd)/out -DBUILD_PARSERS=ON
make -j$(nproc)
```

### Issue 6: CMake version too old

**Solution:**
```bash
# Install newer CMake (requires 3.13+, recommended 3.27+)
wget https://github.com/Kitware/CMake/releases/download/v3.27.9/cmake-3.27.9-Linux-x86_64.sh
chmod +x cmake-3.27.9-Linux-x86_64.sh
sudo ./cmake-3.27.9-Linux-x86_64.sh --prefix=/usr/local --exclude-subdir --skip-license
```

### Issue 7: Python version incompatibility

**Solution:**
- TensorRT 10.x supports Python 3.10, 3.11, 3.12, 3.13
- Check your Python version: `python3 --version`
- Install compatible Python version if needed

```bash
# Ubuntu: Install Python 3.10
sudo apt-get install python3.10 python3.10-dev python3.10-venv
python3.10 -m pip install tensorrt
```

### Issue 8: Out of memory during build

**Solution:**
```bash
# Reduce parallel jobs
make -j4  # Instead of -j$(nproc)

# Or build specific targets only
make -j4 nvinfer_plugin
make -j4 nvonnxparser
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
3. Review [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
4. For bugs, create a new issue with:
   - GPU model and compute capability
   - CUDA version
   - TensorRT version
   - Operating system
   - Complete error message
   - Minimal reproducible example

---

**Last Updated**: December 2025  
**TensorRT Version**: 10.13.3.9  
**Supported CUDA Versions**: 12.9, 13.0
