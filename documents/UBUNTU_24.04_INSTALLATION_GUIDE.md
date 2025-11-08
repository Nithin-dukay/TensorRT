# TensorRT Installation Guide for Ubuntu 24.04

This guide provides instructions for installing TensorRT on Ubuntu 24.04 systems, addressing common package installation issues.

## Table of Contents
- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Installation Methods](#installation-methods)
  - [Method 1: Using Tar Archive (Recommended)](#method-1-using-tar-archive-recommended)
  - [Method 2: Using Debian Packages](#method-2-using-debian-packages)
- [Common Issues and Solutions](#common-issues-and-solutions)
- [Verification](#verification)

## Overview

TensorRT 10.13.3.9 is available for Ubuntu 24.04 with CUDA 12.9 and CUDA 13.0. This guide focuses on proper installation to avoid package dependency issues.

## Prerequisites

- Ubuntu 24.04 LTS
- CUDA Toolkit 12.9 or 13.0
- Python 3.10 or higher
- Root or sudo access

## Installation Methods

### Method 1: Using Tar Archive (Recommended)

This is the recommended method for Ubuntu 24.04 as it avoids package dependency issues.

#### For CUDA 13.0:

```bash
# Download TensorRT
cd ~/Downloads
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz

# Extract the archive
tar -xvzf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz

# Set environment variables
export TRT_LIBPATH=$(pwd)/TensorRT-10.13.3.9
export LD_LIBRARY_PATH=$TRT_LIBPATH/lib:$LD_LIBRARY_PATH

# Install Python wheel (for Python 3.12 on Ubuntu 24.04)
pip install TensorRT-10.13.3.9/python/tensorrt-10.13.3.9-cp312-none-linux_x86_64.whl

# Optional: Copy libraries to system path
sudo cp -a TensorRT-10.13.3.9/lib/*.so* /usr/lib/x86_64-linux-gnu/
```

#### For CUDA 12.9:

```bash
# Download TensorRT
cd ~/Downloads
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz

# Extract the archive
tar -xvzf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz

# Set environment variables
export TRT_LIBPATH=$(pwd)/TensorRT-10.13.3.9
export LD_LIBRARY_PATH=$TRT_LIBPATH/lib:$LD_LIBRARY_PATH

# Install Python wheel (for Python 3.12 on Ubuntu 24.04)
pip install TensorRT-10.13.3.9/python/tensorrt-10.13.3.9-cp312-none-linux_x86_64.whl

# Optional: Copy libraries to system path
sudo cp -a TensorRT-10.13.3.9/lib/*.so* /usr/lib/x86_64-linux-gnu/
```

### Method 2: Using Debian Packages

If you need to use Debian packages from the NVIDIA repository, follow these instructions carefully.

#### Setup NVIDIA Repository

```bash
# Add NVIDIA package repository
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
```

#### Install TensorRT Packages (Correct Method)

**IMPORTANT**: Do NOT use wildcard patterns like `'libnvinfer*=10.13.3.9-1+cuda12.9'` as they will attempt to install unavailable packages such as:
- `libnvinfer-doc`
- `libnvinfer-*-cross-amd64` packages
- Other development cross-compilation packages

Instead, install only the core packages explicitly:

```bash
# For CUDA 12.9
sudo apt-get install -y \
    libnvinfer10=10.13.3.9-1+cuda12.9 \
    libnvinfer-plugin10=10.13.3.9-1+cuda12.9 \
    libnvinfer-lean10=10.13.3.9-1+cuda12.9 \
    libnvinfer-dispatch10=10.13.3.9-1+cuda12.9 \
    libnvinfer-vc-plugin10=10.13.3.9-1+cuda12.9 \
    libnvonnxparsers10=10.13.3.9-1+cuda12.9 \
    libnvinfer-headers-dev=10.13.3.9-1+cuda12.9 \
    libnvinfer-dev=10.13.3.9-1+cuda12.9 \
    libnvinfer-plugin-dev=10.13.3.9-1+cuda12.9 \
    libnvinfer-lean-dev=10.13.3.9-1+cuda12.9 \
    libnvinfer-dispatch-dev=10.13.3.9-1+cuda12.9 \
    libnvinfer-vc-plugin-dev=10.13.3.9-1+cuda12.9 \
    libnvonnxparsers-dev=10.13.3.9-1+cuda12.9 \
    python3-libnvinfer=10.13.3.9-1+cuda12.9 \
    python3-libnvinfer-lean=10.13.3.9-1+cuda12.9 \
    python3-libnvinfer-dispatch=10.13.3.9-1+cuda12.9
```

#### Alternative: Install Core Runtime Only

If you only need runtime libraries (not development headers):

```bash
# For CUDA 12.9 - Runtime only
sudo apt-get install -y \
    libnvinfer10=10.13.3.9-1+cuda12.9 \
    libnvinfer-plugin10=10.13.3.9-1+cuda12.9 \
    libnvinfer-lean10=10.13.3.9-1+cuda12.9 \
    libnvinfer-dispatch10=10.13.3.9-1+cuda12.9 \
    libnvinfer-vc-plugin10=10.13.3.9-1+cuda12.9 \
    libnvonnxparsers10=10.13.3.9-1+cuda12.9 \
    python3-libnvinfer=10.13.3.9-1+cuda12.9
```

#### Install TensorRT Meta-Package (If Available)

You can also try installing the tensorrt meta-package, which should pull in the correct dependencies:

```bash
# For CUDA 12.9
sudo apt-get install -y tensorrt=10.13.3.9-1+cuda12.9
```

## Common Issues and Solutions

### Issue 1: Package Not Found Errors

**Problem**: 
```
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-doc' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-dev-cross-amd64' was not found
```

**Solution**: 
These packages don't exist in the repository for this version. Use the explicit package list provided above instead of wildcards.

### Issue 2: Wildcard Expansion Issues

**Problem**: Using patterns like `'libnvinfer*=10.13.3.9-1+cuda12.9'` tries to install all packages matching the pattern, including unavailable ones.

**Solution**: 
- Use explicit package names (see installation commands above)
- OR use the tar archive installation method
- OR use the tensorrt meta-package if available

### Issue 3: Python Version Mismatch

**Problem**: Ubuntu 24.04 ships with Python 3.12, but you might have the wrong wheel.

**Solution**: 
Ensure you're installing the correct Python wheel:
```bash
# For Python 3.12 (Ubuntu 24.04 default)
pip install tensorrt-10.13.3.9-cp312-none-linux_x86_64.whl

# Check your Python version
python3 --version
```

### Issue 4: Missing CUDA Dependencies

**Problem**: TensorRT requires specific CUDA versions.

**Solution**: 
Install the matching CUDA toolkit:
```bash
# For CUDA 12.9
sudo apt-get install cuda-toolkit-12-9

# For CUDA 13.0
sudo apt-get install cuda-toolkit-13-0
```

## Verification

After installation, verify TensorRT is correctly installed:

### Verify Library Installation

```bash
# Check if libraries are available
ldconfig -p | grep nvinfer

# Expected output should include:
# libnvinfer.so.10 (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/libnvinfer.so.10
# libnvinfer_plugin.so.10 (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/libnvinfer_plugin.so.10
```

### Verify Python Installation

```bash
# Test Python import
python3 -c "import tensorrt; print(tensorrt.__version__)"

# Expected output: 10.13.3.9
```

### Run Sample Application

```bash
# If you have the TensorRT samples
cd /usr/src/tensorrt/samples/sampleMNIST
make
../../bin/sample_mnist
```

## Additional Resources

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/)
- [TensorRT GitHub Repository](https://github.com/NVIDIA/TensorRT)
- [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)

## Support

For issues and bug reports:
- GitHub Issues: https://github.com/NVIDIA/TensorRT/issues
- NVIDIA Developer Forums: https://forums.developer.nvidia.com/c/ai/tensorrt/

## Notes

- Ubuntu 24.04 support was added in TensorRT 10.13.x series
- Always match your TensorRT version with your CUDA version
- The tar archive installation method is more flexible and avoids package dependency issues
- Cross-compilation packages (`*-cross-amd64`) are typically not needed for native x86_64 builds
