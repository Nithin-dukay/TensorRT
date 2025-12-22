# TensorRT Installation Guide for Ubuntu 24.04

## Issue Overview

When installing TensorRT 10.13.3.9-1+cuda12.9 on Ubuntu 24.04, using wildcard patterns for package installation may fail due to missing packages in the Debian repository.

### Problem

The following command fails:
```bash
sudo apt-get install -y tensorrt=10.13.3.9-1+cuda12.9 \
  'python3-libnvinfer*=10.13.3.9-1+cuda12.9' \
  'libnvonnxparsers*=10.13.3.9-1+cuda12.9' \
  'libnvinfer*=10.13.3.9-1+cuda12.9'
```

**Error messages:**
- `Package libnvinfer-doc is not available`
- `Package libnvinfer-lean-dev-cross-amd64 is not available`
- `Package libnvinfer-dev-cross-amd64 is not available`
- `Package libnvinfer-dispatch-dev-cross-amd64 is not available`
- `Package libnvinfer-plugin-dev-cross-amd64 is not available`
- `Package libnvinfer-vc-plugin-dev-cross-amd64 is not available`
- `Package libnvonnxparsers-dev-cross-amd64 is not available`

## Solution

### Option 1: Install Core Packages Only (Recommended)

Instead of using wildcards, explicitly install only the core packages that are available:

```bash
sudo apt-get install -y \
  tensorrt=10.13.3.9-1+cuda12.9 \
  libnvinfer10=10.13.3.9-1+cuda12.9 \
  libnvinfer-headers-dev=10.13.3.9-1+cuda12.9 \
  libnvinfer-dev=10.13.3.9-1+cuda12.9 \
  libnvinfer-headers-plugin-dev=10.13.3.9-1+cuda12.9 \
  libnvinfer-plugin10=10.13.3.9-1+cuda12.9 \
  libnvinfer-plugin-dev=10.13.3.9-1+cuda12.9 \
  libnvinfer-lean10=10.13.3.9-1+cuda12.9 \
  libnvinfer-lean-dev=10.13.3.9-1+cuda12.9 \
  libnvinfer-dispatch10=10.13.3.9-1+cuda12.9 \
  libnvinfer-dispatch-dev=10.13.3.9-1+cuda12.9 \
  libnvonnxparsers10=10.13.3.9-1+cuda12.9 \
  libnvonnxparsers-dev=10.13.3.9-1+cuda12.9 \
  python3-libnvinfer=10.13.3.9-1+cuda12.9 \
  python3-libnvinfer-dev=10.13.3.9-1+cuda12.9
```

### Option 2: Query Available Packages First

Before installation, check which packages are actually available:

```bash
# List all available TensorRT packages for the specific version
apt-cache search libnvinfer | grep 10.13.3.9

# Or use apt-cache madison to see available versions
apt-cache madison libnvinfer10
apt-cache madison libnvonnxparsers10
apt-cache madison python3-libnvinfer
```

### Option 3: Install Without Version Pinning (Latest Version)

If you don't need a specific version, install the latest available:

```bash
sudo apt-get install -y tensorrt
```

This will automatically pull in all required dependencies.

### Option 4: Use TensorRT Tarball Installation

For more control, download and install from the official tarball:

```bash
# Download TensorRT tarball
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz

# Extract
tar -xvzf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz

# Set environment variables
export TRT_LIBPATH=$(pwd)/TensorRT-10.13.3.9
export LD_LIBRARY_PATH=$TRT_LIBPATH/lib:$LD_LIBRARY_PATH

# Install Python bindings
cd TensorRT-10.13.3.9/python
pip install tensorrt-*-cp3*-none-linux_x86_64.whl
```

## Understanding the Package Structure

### Core Runtime Packages
- `libnvinfer10` - Core TensorRT runtime library
- `libnvinfer-plugin10` - TensorRT plugin library
- `libnvinfer-lean10` - Lean runtime (subset of core)
- `libnvinfer-dispatch10` - Dispatch library

### Development Packages
- `libnvinfer-dev` - Development headers and libraries
- `libnvinfer-headers-dev` - Header files
- `libnvinfer-plugin-dev` - Plugin development files
- `libnvinfer-lean-dev` - Lean development files
- `libnvinfer-dispatch-dev` - Dispatch development files

### Parser Packages
- `libnvonnxparsers10` - ONNX parser runtime
- `libnvonnxparsers-dev` - ONNX parser development files

### Python Packages
- `python3-libnvinfer` - Python bindings for TensorRT
- `python3-libnvinfer-dev` - Python development files

### Packages NOT Available (Do Not Install)
These packages are referenced in the repository metadata but are not actually available:
- `libnvinfer-doc` - Documentation (not packaged separately)
- `libnvinfer-*-cross-amd64` - Cross-compilation packages (not in standard repo)
- `libnvinfer-vc-plugin-dev-cross-amd64` - VC plugin cross-compile (not available)

## Verification

After installation, verify TensorRT is correctly installed:

```bash
# Check installed packages
dpkg -l | grep nvinfer

# Verify Python bindings
python3 -c "import tensorrt; print(tensorrt.__version__)"

# Check library paths
ldconfig -p | grep nvinfer
```

## Complete Installation Example

Here's a complete example for Ubuntu 24.04 with CUDA 12.9:

```bash
# Update package lists
sudo apt-get update

# Install CUDA dependencies (if not already installed)
sudo apt-get install -y cuda-toolkit-12-9

# Install cuDNN (if needed)
sudo apt-get install -y cudnn9-cuda-12

# Install TensorRT with specific version
sudo apt-get install -y \
  tensorrt=10.13.3.9-1+cuda12.9 \
  libnvinfer10=10.13.3.9-1+cuda12.9 \
  libnvinfer-dev=10.13.3.9-1+cuda12.9 \
  libnvinfer-plugin10=10.13.3.9-1+cuda12.9 \
  libnvinfer-plugin-dev=10.13.3.9-1+cuda12.9 \
  libnvonnxparsers10=10.13.3.9-1+cuda12.9 \
  libnvonnxparsers-dev=10.13.3.9-1+cuda12.9 \
  python3-libnvinfer=10.13.3.9-1+cuda12.9

# Verify installation
python3 -c "import tensorrt; print(f'TensorRT version: {tensorrt.__version__}')"
```

## Troubleshooting

### Issue: Package not found
**Solution:** Ensure you have added the NVIDIA CUDA repository:
```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
```

### Issue: Version conflicts
**Solution:** Use `--allow-downgrades` if you need to downgrade:
```bash
sudo apt-get install --allow-downgrades -y tensorrt=10.13.3.9-1+cuda12.9
```

### Issue: Dependency conflicts
**Solution:** Install dependencies separately first:
```bash
sudo apt-get install -y cudnn9-cuda-12 libnccl2 libnccl-dev
```

## Related Issues

- GitHub Issue #4593: Broken deb repo for Ubuntu 24.04 (trt 10.13.3.9-1+cuda12.9)
- GitHub Issue #4545: Previous version installation guidance

## Additional Resources

- [TensorRT Installation Guide](https://docs.nvidia.com/deeplearning/tensorrt/install-guide/index.html)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html)
- [NVIDIA Developer Zone](https://developer.nvidia.com/tensorrt)
