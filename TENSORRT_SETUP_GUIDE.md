# TensorRT Setup Guide for NVIDIA GPUs (SM 7.5+) with ONNX Support

This guide will help you set up TensorRT on systems with NVIDIA hardware that has compute capability SM 7.5 or higher, with full ONNX support.

## Table of Contents
- [Prerequisites](#prerequisites)
- [GPU Compatibility Check](#gpu-compatibility-check)
- [Installation Methods](#installation-methods)
  - [Method 1: Quick Install via pip (Recommended for Beginners)](#method-1-quick-install-via-pip-recommended-for-beginners)
  - [Method 2: Docker Container (Recommended for Development)](#method-2-docker-container-recommended-for-development)
  - [Method 3: Build from Source (Advanced)](#method-3-build-from-source-advanced)
- [Verifying Your Installation](#verifying-your-installation)
- [ONNX Support Setup](#onnx-support-setup)
- [Quick Start Example](#quick-start-example)
- [Troubleshooting](#troubleshooting)
- [Next Steps](#next-steps)

---

## Prerequisites

Before installing TensorRT, ensure you have:

### Hardware Requirements
- **NVIDIA GPU** with compute capability **SM 7.5 or higher**
  - Examples: RTX 2060/2070/2080, RTX 3000 series, RTX 4000 series, RTX 5000 series, Tesla T4, A100, H100, etc.
  - [Check full GPU compatibility list](https://developer.nvidia.com/cuda-gpus)

### Software Requirements
- **Operating System**: Linux (Ubuntu 20.04/22.04/24.04, Rocky Linux 8, etc.) or Windows 10/11
- **NVIDIA Driver**: Latest recommended (≥ 525.x for CUDA 12.x)
- **CUDA Toolkit**: 12.9 or 13.0 (recommended)
- **Python**: 3.10, 3.11, 3.12, or 3.13
- **pip**: Version 19.0 or higher

---

## GPU Compatibility Check

Before proceeding, verify your GPU's compute capability:

### On Linux:
```bash
# Check if NVIDIA GPU is detected
nvidia-smi

# Check compute capability
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

### On Windows:
```powershell
# Check if NVIDIA GPU is detected
nvidia-smi

# Check compute capability
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

### Using Python:
```python
import subprocess
result = subprocess.run(['nvidia-smi', '--query-gpu=name,compute_cap', '--format=csv'], 
                       capture_output=True, text=True)
print(result.stdout)
```

**Expected Output Example:**
```
name, compute_cap
NVIDIA GeForce RTX 3080, 8.6
```

If your compute capability is **7.5 or higher**, you're good to go! ✅

**Common GPU Compute Capabilities:**
- SM 7.5: RTX 2060, 2070, 2080, Tesla T4
- SM 8.0: A100
- SM 8.6: RTX 3060, 3070, 3080, 3090
- SM 8.9: RTX 4060, 4070, 4080, 4090, L4, L40S
- SM 9.0: H100, H200
- SM 10.0: B100, B200 (Blackwell)
- SM 12.0: GB202, GB203 (RTX 50 series)

---

## Installation Methods

### Method 1: Quick Install via pip (Recommended for Beginners)

This is the fastest way to get started with TensorRT and includes ONNX support out of the box.

#### Step 1: Install CUDA Toolkit
Download and install CUDA from [NVIDIA's website](https://developer.nvidia.com/cuda-downloads).

#### Step 2: Install TensorRT via pip
```bash
# Ensure pip is up to date
pip install --upgrade pip

# Install TensorRT (includes ONNX parser)
pip install tensorrt

# Install additional dependencies for ONNX support
pip install onnx onnxruntime numpy
```

#### Step 3: Verify Installation
```bash
python -c "import tensorrt as trt; print(f'TensorRT version: {trt.__version__}')"
```

**Expected Output:**
```
TensorRT version: 10.x.x
```

---

### Method 2: Docker Container (Recommended for Development)

Using Docker ensures a consistent environment with all dependencies pre-installed.

#### Step 1: Install Docker and NVIDIA Container Toolkit

**On Ubuntu/Debian:**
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

#### Step 2: Clone TensorRT OSS Repository
```bash
git clone -b main https://github.com/nvidia/TensorRT TensorRT
cd TensorRT
git submodule update --init --recursive
```

#### Step 3: Build TensorRT Docker Container
```bash
# For Ubuntu 22.04 with CUDA 13.0 (default)
./docker/build.sh --file docker/ubuntu-22.04.Dockerfile --tag tensorrt-ubuntu22.04-cuda13.0

# For Rocky Linux 8 with CUDA 12.9
./docker/build.sh --file docker/rockylinux8.Dockerfile --tag tensorrt-rockylinux8-cuda12.9
```

#### Step 4: Launch the Container
```bash
# Launch with GPU access
./docker/launch.sh --tag tensorrt-ubuntu22.04-cuda13.0 --gpus all

# Inside the container, verify TensorRT
python3 -c "import tensorrt as trt; print(f'TensorRT version: {trt.__version__}')"
```

---

### Method 3: Build from Source (Advanced)

Building from source gives you the latest features and allows customization.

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
    libcudnn8 \
    libcudnn8-dev

# Install Python packages
pip3 install numpy onnx
```

#### Step 2: Download TensorRT GA Release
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

#### Step 3: Clone and Build TensorRT OSS
```bash
git clone -b main https://github.com/nvidia/TensorRT TensorRT
cd TensorRT
git submodule update --init --recursive

# Create build directory
mkdir -p build && cd build

# Configure CMake (builds ONNX parser by default)
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=$(pwd)/out

# Build (use all CPU cores)
make -j$(nproc)
```

#### Step 4: Install Built Libraries
```bash
# Add to your .bashrc or .zshrc
export LD_LIBRARY_PATH=$TRT_LIBPATH/lib:$(pwd)/out:$LD_LIBRARY_PATH
export PATH=$TRT_LIBPATH/bin:$PATH
```

---

## Verifying Your Installation

Use the provided verification script to check your setup:

```bash
# Download and run the verification script
python3 scripts/verify_gpu_setup.py
```

Or manually verify:

```python
import sys

# Check Python version
print(f"Python version: {sys.version}")

# Check CUDA availability
try:
    import torch
    print(f"PyTorch CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Compute capability: {torch.cuda.get_device_capability(0)}")
except ImportError:
    print("PyTorch not installed (optional)")

# Check TensorRT
try:
    import tensorrt as trt
    print(f"TensorRT version: {trt.__version__}")
    print("TensorRT installed successfully! ✅")
except ImportError:
    print("TensorRT not found! ❌")
    sys.exit(1)

# Check ONNX support
try:
    import onnx
    print(f"ONNX version: {onnx.__version__}")
    print("ONNX support available! ✅")
except ImportError:
    print("ONNX not installed! ❌")
    print("Install with: pip install onnx")
```

---

## ONNX Support Setup

TensorRT includes built-in ONNX parser support. Here's how to ensure it's properly configured:

### Install ONNX Python Package
```bash
pip install onnx onnxruntime
```

### Verify ONNX Parser
```python
import tensorrt as trt

# Create TensorRT logger
logger = trt.Logger(trt.Logger.WARNING)

# Create builder and network with ONNX parser flag
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)

print("ONNX parser created successfully! ✅")
print(f"TensorRT supports ONNX opset version: {parser.get_supported_opset()}")
```

### ONNX Model Compatibility
TensorRT's ONNX parser supports:
- **ONNX opset versions**: 7-21 (check with `parser.get_supported_opset()`)
- **Common operators**: Conv, MatMul, Add, Relu, Softmax, etc.
- **Dynamic shapes**: Supported with explicit batch mode
- **Custom operators**: Can be implemented as TensorRT plugins

---

## Quick Start Example

Here's a complete example of converting an ONNX model to TensorRT and running inference:

```python
import tensorrt as trt
import numpy as np
import onnx

# 1. Create a simple ONNX model (for demonstration)
def create_sample_onnx_model(filename="model.onnx"):
    """Create a simple ONNX model for testing"""
    from onnx import helper, TensorProto
    
    # Create a simple model: Y = X * 2 + 1
    X = helper.make_tensor_value_info('X', TensorProto.FLOAT, [1, 3, 224, 224])
    Y = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [1, 3, 224, 224])
    
    mul_node = helper.make_node('Mul', ['X', 'two'], ['mul_out'])
    add_node = helper.make_node('Add', ['mul_out', 'one'], ['Y'])
    
    two = helper.make_tensor('two', TensorProto.FLOAT, [1], [2.0])
    one = helper.make_tensor('one', TensorProto.FLOAT, [1], [1.0])
    
    graph = helper.make_graph(
        [mul_node, add_node],
        'simple_model',
        [X], [Y],
        [two, one]
    )
    
    model = helper.make_model(graph, producer_name='tensorrt-example')
    onnx.save(model, filename)
    print(f"Created sample ONNX model: {filename}")

# 2. Build TensorRT engine from ONNX
def build_engine_from_onnx(onnx_file_path, engine_file_path="model.engine"):
    """Build TensorRT engine from ONNX model"""
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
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
        print("FP16 mode enabled")
    
    print("Building TensorRT engine... This may take a few minutes.")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("Failed to build engine")
        return None
    
    # Save engine to file
    with open(engine_file_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"Engine saved to {engine_file_path}")
    return serialized_engine

# 3. Run inference
def run_inference(engine_file_path="model.engine"):
    """Load engine and run inference"""
    logger = trt.Logger(trt.Logger.WARNING)
    
    # Load engine
    with open(engine_file_path, 'rb') as f:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(f.read())
    
    # Create execution context
    context = engine.create_execution_context()
    
    print(f"Engine loaded successfully!")
    print(f"Number of bindings: {engine.num_bindings}")
    print(f"Input shape: {engine.get_binding_shape(0)}")
    print(f"Output shape: {engine.get_binding_shape(1)}")
    
    return engine, context

# Run the example
if __name__ == "__main__":
    print("=== TensorRT ONNX Quick Start Example ===\n")
    
    # Step 1: Create sample ONNX model
    create_sample_onnx_model("model.onnx")
    
    # Step 2: Build TensorRT engine
    build_engine_from_onnx("model.onnx", "model.engine")
    
    # Step 3: Load and verify engine
    engine, context = run_inference("model.engine")
    
    print("\n✅ Success! TensorRT is working with ONNX support.")
    print("\nNext steps:")
    print("1. Try with your own ONNX models")
    print("2. Explore TensorRT samples in the 'samples/' directory")
    print("3. Check out demos in the 'demo/' directory")
```

Save this as `quickstart_onnx.py` and run:
```bash
python quickstart_onnx.py
```

---

## Troubleshooting

### Issue: "ImportError: No module named 'tensorrt'"
**Solution:**
```bash
pip install tensorrt
# Or if using conda:
conda install -c conda-forge tensorrt
```

### Issue: "CUDA driver version is insufficient"
**Solution:** Update your NVIDIA driver:
```bash
# Ubuntu
sudo ubuntu-drivers autoinstall
sudo reboot

# Or download from: https://www.nvidia.com/Download/index.aspx
```

### Issue: "GPU compute capability is less than 7.5"
**Solution:** TensorRT 10.x requires SM 7.5+. For older GPUs:
- Use TensorRT 8.x (supports SM 5.3+)
- Upgrade your GPU hardware

### Issue: "ONNX parser not found"
**Solution:**
- If using pip: ONNX parser is included by default
- If building from source: Ensure `BUILD_PARSERS=ON` in CMake (default)
```bash
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DBUILD_PARSERS=ON
```

### Issue: "Out of memory" during engine build
**Solution:**
```python
# Reduce workspace size
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)  # 256MB

# Or use smaller batch sizes
```

### Issue: "Unsupported ONNX operator"
**Solution:**
1. Check supported operators: [TensorRT ONNX Support Matrix](https://github.com/onnx/onnx-tensorrt/blob/main/docs/operators.md)
2. Simplify your ONNX model using ONNX simplifier:
```bash
pip install onnx-simplifier
python -m onnxsim input.onnx output.onnx
```
3. Implement custom operator as TensorRT plugin (see `plugin/` directory)

### Issue: Docker container can't access GPU
**Solution:**
```bash
# Verify NVIDIA Container Toolkit is installed
nvidia-ctk --version

# Test GPU access in Docker
docker run --rm --gpus all nvidia/cuda:12.0-base nvidia-smi
```

---

## Next Steps

Now that you have TensorRT set up with ONNX support, explore these resources:

### 1. **Official Documentation**
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [TensorRT Quick Start Guide](https://docs.nvidia.com/deeplearning/tensorrt/quick-start-guide/index.html)
- [ONNX-TensorRT Documentation](https://github.com/onnx/onnx-tensorrt)

### 2. **Sample Applications**
```bash
# Explore samples in this repository
cd samples/python/
ls -la

# Try the ONNX samples
cd samples/python/onnx_packnet/
python3 onnx_packnet.py
```

### 3. **Demo Applications**
- **BERT**: `demo/BERT/` - Natural Language Processing
- **Diffusion**: `demo/Diffusion/` - Stable Diffusion models
- **EfficientDet**: `demo/EfficientDet/` - Object detection

### 4. **Performance Optimization**
- Enable FP16/INT8 quantization for faster inference
- Use dynamic shapes for variable input sizes
- Profile your models with `trtexec` tool
- Explore TensorRT plugins for custom operators

### 5. **Community Resources**
- [TensorRT Discussion Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/17)
- [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
- [NVIDIA Developer Blog](https://developer.nvidia.com/blog/tag/tensorrt/)

---

## Additional Resources

### Useful Commands

```bash
# Check TensorRT version
python -c "import tensorrt as trt; print(trt.__version__)"

# Check CUDA version
nvcc --version

# Check GPU info
nvidia-smi

# Build ONNX model with trtexec (command-line tool)
trtexec --onnx=model.onnx --saveEngine=model.engine --fp16

# Profile engine performance
trtexec --loadEngine=model.engine --iterations=100
```

### Environment Variables

```bash
# Add to ~/.bashrc or ~/.zshrc

# TensorRT library path
export LD_LIBRARY_PATH=/path/to/TensorRT/lib:$LD_LIBRARY_PATH

# CUDA paths
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Python path (if needed)
export PYTHONPATH=/path/to/TensorRT/python:$PYTHONPATH
```

---

## Support

If you encounter issues:

1. **Check the logs**: TensorRT provides detailed error messages
2. **Search existing issues**: [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
3. **Ask on forums**: [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/17)
4. **Report bugs**: Use the issue template in this repository

For enterprise support, consider [NVIDIA AI Enterprise](https://www.nvidia.com/en-us/data-center/products/ai-enterprise/).

---

**Happy optimizing with TensorRT! 🚀**
