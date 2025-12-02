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

Docker provides a pre-configured environment with all dependencies installed.

#### Step 1: Install Docker and NVIDIA Container Toolkit

```bash
# Install Docker (if not already installed)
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

#### Step 2: Clone TensorRT OSS Repository

```bash
git clone -b main https://github.com/nvidia/TensorRT TensorRT
cd TensorRT
git submodule update --init --recursive
```

#### Step 3: Build Docker Container

```bash
# For Ubuntu 22.04 with CUDA 13.0 (default)
./docker/build.sh --file docker/ubuntu-22.04.Dockerfile --tag tensorrt-ubuntu22.04-cuda13.0

# For CUDA 12.9
./docker/build.sh --file docker/ubuntu-22.04.Dockerfile --tag tensorrt-ubuntu22.04-cuda12.9
```

#### Step 4: Launch Container

```bash
./docker/launch.sh --tag tensorrt-ubuntu22.04-cuda13.0 --gpus all
```

Inside the container, TensorRT libraries are pre-installed at `/usr/lib/x86_64-linux-gnu`.

---

### Method 3: Build from Source

Building from source gives you access to the latest features and allows customization.

#### Step 1: Clone Repository

```bash
git clone -b main https://github.com/nvidia/TensorRT TensorRT
cd TensorRT
git submodule update --init --recursive
```

#### Step 2: Download TensorRT GA Release

```bash
cd ~/Downloads

# For CUDA 13.0
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz
tar -xvzf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz

# Set environment variable
export TRT_LIBPATH=$(pwd)/TensorRT-10.13.3.9
```

#### Step 3: Install Build Dependencies

```bash
# Install system packages
sudo apt-get update
sudo apt-get install -y build-essential cmake git pkg-config wget

# Install Python dependencies
pip3 install --upgrade pip
pip3 install numpy onnx
```

#### Step 4: Build TensorRT OSS

```bash
cd $HOME/TensorRT
mkdir -p build && cd build

# Configure CMake
cmake .. \
  -DTRT_LIB_DIR=$TRT_LIBPATH \
  -DTRT_OUT_DIR=$(pwd)/out \
  -DGPU_ARCHS="75 80 86 89 90"

# Build (use all CPU cores)
make -j$(nproc)
```

#### Step 5: Set Environment Variables

```bash
export LD_LIBRARY_PATH=$HOME/TensorRT/build/out:$TRT_LIBPATH/lib:$LD_LIBRARY_PATH
export PATH=$HOME/TensorRT/build/out:$PATH
```

Add these to your `~/.bashrc` for persistence:

```bash
echo 'export TRT_LIBPATH=$HOME/Downloads/TensorRT-10.13.3.9' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=$HOME/TensorRT/build/out:$TRT_LIBPATH/lib:$LD_LIBRARY_PATH' >> ~/.bashrc
echo 'export PATH=$HOME/TensorRT/build/out:$PATH' >> ~/.bashrc
source ~/.bashrc
```

---

## Verify Installation

### Test 1: Import TensorRT in Python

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

### Test 3: Run a Sample (if built from source)

```bash
cd $HOME/TensorRT/build/out
./sample_onnx_mnist
```

---

## ONNX Support

TensorRT includes built-in ONNX parser support. Here's how to use it:

### Convert ONNX Model to TensorRT Engine

```python
import tensorrt as trt
import numpy as np

def build_engine_from_onnx(onnx_file_path, engine_file_path):
    """Convert ONNX model to TensorRT engine"""
    
    # Create logger
    logger = trt.Logger(trt.Logger.WARNING)
    
    # Create builder and network
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    print(f"Loading ONNX file from {onnx_file_path}...")
    with open(onnx_file_path, 'rb') as model:
        if not parser.parse(model.read()):
            print("ERROR: Failed to parse the ONNX file.")
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None
    
    print("ONNX file parsed successfully!")
    
    # Build engine
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
    
    # Enable FP16 if supported
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("FP16 mode enabled")
    
    print("Building TensorRT engine... This may take a few minutes.")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("ERROR: Failed to build engine")
        return None
    
    # Save engine to file
    with open(engine_file_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"Engine saved to {engine_file_path}")
    return serialized_engine

# Example usage
# build_engine_from_onnx("model.onnx", "model.engine")
```

### Load and Run TensorRT Engine

```python
import tensorrt as trt
import numpy as np
import pycuda.driver as cuda
import pycuda.autoinit

def load_engine(engine_file_path):
    """Load TensorRT engine from file"""
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    
    with open(engine_file_path, 'rb') as f:
        engine_data = f.read()
    
    engine = runtime.deserialize_cuda_engine(engine_data)
    return engine

def infer(engine, input_data):
    """Run inference with TensorRT engine"""
    context = engine.create_execution_context()
    
    # Allocate buffers
    inputs, outputs, bindings = [], [], []
    stream = cuda.Stream()
    
    for i in range(engine.num_io_tensors):
        tensor_name = engine.get_tensor_name(i)
        size = trt.volume(context.get_tensor_shape(tensor_name))
        dtype = trt.nptype(engine.get_tensor_dtype(tensor_name))
        
        # Allocate host and device buffers
        host_mem = cuda.pagelocked_empty(size, dtype)
        device_mem = cuda.mem_alloc(host_mem.nbytes)
        bindings.append(int(device_mem))
        
        if engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
            inputs.append({'host': host_mem, 'device': device_mem})
        else:
            outputs.append({'host': host_mem, 'device': device_mem})
    
    # Copy input data to device
    np.copyto(inputs[0]['host'], input_data.ravel())
    cuda.memcpy_htod_async(inputs[0]['device'], inputs[0]['host'], stream)
    
    # Run inference
    context.execute_async_v3(stream_handle=stream.handle)
    
    # Copy output back to host
    cuda.memcpy_dtoh_async(outputs[0]['host'], outputs[0]['device'], stream)
    stream.synchronize()
    
    return outputs[0]['host']

# Example usage
# engine = load_engine("model.engine")
# output = infer(engine, input_data)
```

### Supported ONNX Operators

TensorRT supports most common ONNX operators. For a complete list, see:
- [TensorRT ONNX Operator Support](https://github.com/onnx/onnx-tensorrt/blob/main/docs/operators.md)

---

## Troubleshooting

### Issue 1: "ImportError: No module named 'tensorrt'"

**Solution:**
```bash
# Ensure pip installation completed successfully
pip3 install --upgrade tensorrt

# Check Python path
python3 -c "import sys; print('\n'.join(sys.path))"

# If using virtual environment, ensure it's activated
source venv/bin/activate
```

### Issue 2: "GPU compute capability is less than 7.5"

**Solution:**
- TensorRT 10.x requires GPU with SM 7.5 or higher
- Check your GPU: `nvidia-smi --query-gpu=name,compute_cap --format=csv`
- If your GPU is older, consider using TensorRT 8.x (supports SM 5.3+)

### Issue 3: "CUDA driver version is insufficient"

**Solution:**
```bash
# Check current driver version
nvidia-smi

# Update NVIDIA driver
sudo apt-get update
sudo apt-get install -y nvidia-driver-535  # or latest version

# Reboot system
sudo reboot
```

### Issue 4: "Failed to parse ONNX model"

**Solution:**
- Verify ONNX model is valid: `python3 -c "import onnx; onnx.checker.check_model('model.onnx')"`
- Check ONNX opset version compatibility
- Simplify model using ONNX simplifier: `pip3 install onnx-simplifier && python3 -m onnxsim model.onnx model_simplified.onnx`

### Issue 5: "Out of memory" during engine build

**Solution:**
```python
# Reduce workspace size in config
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)  # 256MB instead of 1GB

# Or use smaller batch size
# Or build on a machine with more GPU memory
```

### Issue 6: Library not found errors

**Solution:**
```bash
# Add TensorRT libraries to LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/tensorrt_libs:$LD_LIBRARY_PATH

# Or for source build
export LD_LIBRARY_PATH=$TRT_LIBPATH/lib:$LD_LIBRARY_PATH

# Make permanent by adding to ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/tensorrt_libs:$LD_LIBRARY_PATH' >> ~/.bashrc
```

---

## Additional Resources

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT Quick Start Guide](https://docs.nvidia.com/deeplearning/tensorrt/quick-start-guide/)
- [ONNX-TensorRT GitHub](https://github.com/onnx/onnx-tensorrt)
- [TensorRT Discussion Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/)

---

## Getting Help

If you encounter issues not covered in this guide:

1. Check the [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/) for known issues
2. Search [TensorRT Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
3. Review [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
4. For enterprise support, consider [NVIDIA AI Enterprise](https://www.nvidia.com/en-us/data-center/products/ai-enterprise/)

---

**Last Updated:** December 2025  
**TensorRT Version:** 10.13.3.9  
**Supported CUDA Versions:** 12.9, 13.0
