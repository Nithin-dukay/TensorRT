# TensorRT Installation Guide for Ubuntu 24.04

## Overview

This document provides guidance for installing TensorRT on Ubuntu 24.04 systems, addressing known issues with Debian package repositories.

## Known Issues

### Issue #4593: Broken Debian Repository for Ubuntu 24.04

**Problem**: The TensorRT Debian repository for version 10.13.3.9-1+cuda12.9 on Ubuntu 24.04 contains incomplete package metadata. When using wildcard patterns like `'libnvinfer*=10.13.3.9-1+cuda12.9'`, apt attempts to install packages that don't exist in the repository, including:

- `libnvinfer-doc`
- `libnvinfer-lean-dev-cross-amd64`
- `libnvinfer-dev-cross-amd64`
- `libnvinfer-dispatch-dev-cross-amd64`
- `libnvinfer-plugin-dev-cross-amd64`
- `libnvinfer-vc-plugin-dev-cross-amd64`
- `libnvonnxparsers-dev-cross-amd64`

**Error Message**:
```
E: Version '10.13.3.9-1+cuda12.9' for 'libnvonnxparsers-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-doc' was not found
...
```

## Recommended Installation Methods

### Method 1: Tarball Installation (Recommended)

The most reliable method for Ubuntu 24.04 is to use the official TensorRT tarball distribution:

#### For CUDA 13.0:
```bash
cd ~/Downloads
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz
tar -xvzf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz
export TRT_LIBPATH=$(pwd)/TensorRT-10.13.3.9

# Copy libraries to system path
sudo cp -a TensorRT-10.13.3.9/lib/*.so* /usr/lib/x86_64-linux-gnu/

# Install Python bindings
pip install TensorRT-10.13.3.9/python/tensorrt-10.13.3.9-cp3*-none-linux_x86_64.whl
```

#### For CUDA 12.9:
```bash
cd ~/Downloads
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz
tar -xvzf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz
export TRT_LIBPATH=$(pwd)/TensorRT-10.13.3.9

# Copy libraries to system path
sudo cp -a TensorRT-10.13.3.9/lib/*.so* /usr/lib/x86_64-linux-gnu/

# Install Python bindings
pip install TensorRT-10.13.3.9/python/tensorrt-10.13.3.9-cp3*-none-linux_x86_64.whl
```

### Method 2: Docker Container (Recommended for Development)

Use the provided Docker container for Ubuntu 24.04:

```bash
# Build the container
./docker/build.sh --file docker/ubuntu-24.04.Dockerfile --tag tensorrt-ubuntu24.04-cuda13.0

# Launch the container
./docker/launch.sh --tag tensorrt-ubuntu24.04-cuda13.0 --gpus all
```

### Method 3: Debian Packages with Explicit Package Names

If you must use Debian packages, **avoid wildcard patterns** and specify exact package names:

```bash
# Install core TensorRT packages (adjust version as needed)
sudo apt-get install -y \
    tensorrt=10.13.3.9-1+cuda12.9 \
    libnvinfer10=10.13.3.9-1+cuda12.9 \
    libnvinfer-headers-dev=10.13.3.9-1+cuda12.9 \
    libnvinfer-dev=10.13.3.9-1+cuda12.9 \
    libnvinfer-plugin10=10.13.3.9-1+cuda12.9 \
    libnvinfer-plugin-dev=10.13.3.9-1+cuda12.9 \
    libnvonnxparsers10=10.13.3.9-1+cuda12.9 \
    libnvonnxparsers-dev=10.13.3.9-1+cuda12.9 \
    python3-libnvinfer=10.13.3.9-1+cuda12.9 \
    python3-libnvinfer-dev=10.13.3.9-1+cuda12.9
```

**Important Notes**:
- Do NOT use wildcard patterns like `'libnvinfer*=version'` or `'libnvonnxparsers*=version'`
- Only install packages that actually exist in the repository
- Cross-compilation packages (`*-cross-amd64`) are not available for all versions
- The `libnvinfer-doc` package may not be available in all repository versions

### Method 4: Python Package (For Python-only Usage)

If you only need TensorRT for Python applications:

```bash
pip install tensorrt==10.13.3.9
```

This installs the TensorRT Python bindings and required libraries.

## Verification

After installation, verify TensorRT is correctly installed:

```python
import tensorrt as trt
print(f"TensorRT version: {trt.__version__}")
```

Or check library availability:

```bash
ldconfig -p | grep nvinfer
```

## Additional Resources

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/)
- [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)

## Related Issues

- Issue #4593: Broken deb repo for Ubuntu 24.04 (trt 10.13.3.9-1+cuda12.9)
- Issue #4545: Previous package installation guidance

## Support

For additional support, please:
1. Check the [TensorRT Discussion Forums](https://devtalk.nvidia.com/default/board/304/tensorrt/)
2. Review existing [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
3. Create a new issue following the [contribution guidelines](../CONTRIBUTING.md)
