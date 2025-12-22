# TensorRT Quick Installation Reference

This guide provides quick copy-paste commands for common TensorRT installation scenarios.

## Table of Contents
- [Ubuntu 24.04 with CUDA 12.9](#ubuntu-2404-with-cuda-129)
- [Ubuntu 22.04 with CUDA 13.0](#ubuntu-2204-with-cuda-130)
- [Using the Package Checker Script](#using-the-package-checker-script)
- [Python-Only Installation](#python-only-installation)
- [Troubleshooting Quick Fixes](#troubleshooting-quick-fixes)

---

## Ubuntu 24.04 with CUDA 12.9

### TensorRT 10.13.3.9-1+cuda12.9

**⚠️ IMPORTANT:** Do NOT use wildcard patterns like `'libnvinfer*=10.13.3.9-1+cuda12.9'` as they will fail!

#### Step 1: Add NVIDIA Repository (if not already added)
```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
```

#### Step 2: Install TensorRT (Correct Method)
```bash
sudo apt-get install -y \
  tensorrt=10.13.3.9-1+cuda12.9 \
  libnvinfer10=10.13.3.9-1+cuda12.9 \
  libnvinfer-dev=10.13.3.9-1+cuda12.9 \
  libnvinfer-headers-dev=10.13.3.9-1+cuda12.9 \
  libnvinfer-plugin10=10.13.3.9-1+cuda12.9 \
  libnvinfer-plugin-dev=10.13.3.9-1+cuda12.9 \
  libnvinfer-headers-plugin-dev=10.13.3.9-1+cuda12.9 \
  libnvinfer-lean10=10.13.3.9-1+cuda12.9 \
  libnvinfer-lean-dev=10.13.3.9-1+cuda12.9 \
  libnvinfer-dispatch10=10.13.3.9-1+cuda12.9 \
  libnvinfer-dispatch-dev=10.13.3.9-1+cuda12.9 \
  libnvonnxparsers10=10.13.3.9-1+cuda12.9 \
  libnvonnxparsers-dev=10.13.3.9-1+cuda12.9 \
  python3-libnvinfer=10.13.3.9-1+cuda12.9 \
  python3-libnvinfer-dev=10.13.3.9-1+cuda12.9
```

#### Step 3: Verify Installation
```bash
python3 -c "import tensorrt; print(f'TensorRT version: {tensorrt.__version__}')"
dpkg -l | grep nvinfer
```

---

## Ubuntu 22.04 with CUDA 13.0

### TensorRT 10.13.3.9-1+cuda13.0

#### Step 1: Add NVIDIA Repository
```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
```

#### Step 2: Install TensorRT
```bash
sudo apt-get install -y \
  tensorrt=10.13.3.9-1+cuda13.0 \
  libnvinfer10=10.13.3.9-1+cuda13.0 \
  libnvinfer-dev=10.13.3.9-1+cuda13.0 \
  libnvinfer-headers-dev=10.13.3.9-1+cuda13.0 \
  libnvinfer-plugin10=10.13.3.9-1+cuda13.0 \
  libnvinfer-plugin-dev=10.13.3.9-1+cuda13.0 \
  libnvinfer-headers-plugin-dev=10.13.3.9-1+cuda13.0 \
  libnvinfer-lean10=10.13.3.9-1+cuda13.0 \
  libnvinfer-lean-dev=10.13.3.9-1+cuda13.0 \
  libnvinfer-dispatch10=10.13.3.9-1+cuda13.0 \
  libnvinfer-dispatch-dev=10.13.3.9-1+cuda13.0 \
  libnvonnxparsers10=10.13.3.9-1+cuda13.0 \
  libnvonnxparsers-dev=10.13.3.9-1+cuda13.0 \
  python3-libnvinfer=10.13.3.9-1+cuda13.0 \
  python3-libnvinfer-dev=10.13.3.9-1+cuda13.0
```

---

## Using the Package Checker Script

The repository includes a helper script to automatically detect available packages:

### Check Available Packages (Dry Run)
```bash
cd /path/to/TensorRT
./scripts/check_tensorrt_packages.sh --version 10.13.3.9-1+cuda12.9 --dry-run
```

### Check and Install
```bash
./scripts/check_tensorrt_packages.sh --version 10.13.3.9-1+cuda12.9 --cuda 12.9
```

### Verbose Output
```bash
./scripts/check_tensorrt_packages.sh --version 10.13.3.9-1+cuda12.9 --dry-run --verbose
```

---

## Python-Only Installation

If you only need Python bindings and don't require system-wide installation:

### Using pip (Recommended for Python-only)
```bash
pip install tensorrt
```

### Using pip with specific version
```bash
pip install tensorrt==10.13.3.9
```

### Verify pip installation
```bash
python3 -c "import tensorrt; print(tensorrt.__version__)"
```

---

## Troubleshooting Quick Fixes

### Issue: "Package not found"

**Check repository configuration:**
```bash
apt-cache policy | grep nvidia
ls -la /etc/apt/sources.list.d/cuda*
```

**Update package cache:**
```bash
sudo apt-get update
```

**Search for available versions:**
```bash
apt-cache madison tensorrt
apt-cache madison libnvinfer10
```

---

### Issue: "Version not found"

**List all available TensorRT versions:**
```bash
apt-cache madison tensorrt | head -20
```

**Install latest version without pinning:**
```bash
sudo apt-get install -y tensorrt
```

---

### Issue: Dependency conflicts

**Install dependencies first:**
```bash
# Install CUDA toolkit
sudo apt-get install -y cuda-toolkit-12-9

# Install cuDNN
sudo apt-get install -y cudnn9-cuda-12

# Install NCCL
sudo apt-get install -y libnccl2 libnccl-dev
```

**Then install TensorRT:**
```bash
sudo apt-get install -y tensorrt=10.13.3.9-1+cuda12.9 [other packages...]
```

---

### Issue: "libnvinfer-doc not available" or similar cross-compile package errors

**Solution:** These packages don't exist in the standard repository. Use the explicit package list provided above instead of wildcards.

**Packages that DON'T exist (do not try to install):**
- `libnvinfer-doc`
- `libnvinfer-*-cross-amd64` (all cross-compile variants)
- `libnvinfer-vc-plugin-dev-cross-amd64`
- `libnvonnxparsers-dev-cross-amd64`

---

### Issue: Python bindings not working

**Check Python version:**
```bash
python3 --version  # Should be >= 3.10, <= 3.13
```

**Reinstall Python bindings:**
```bash
sudo apt-get install --reinstall python3-libnvinfer python3-libnvinfer-dev
```

**Check PYTHONPATH:**
```bash
python3 -c "import sys; print('\n'.join(sys.path))"
```

---

### Issue: Library not found at runtime

**Update library cache:**
```bash
sudo ldconfig
```

**Check library paths:**
```bash
ldconfig -p | grep nvinfer
```

**Add to LD_LIBRARY_PATH if needed:**
```bash
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
```

---

## Complete Installation Script

Here's a complete script for Ubuntu 24.04 with CUDA 12.9:

```bash
#!/bin/bash
set -e

echo "Installing TensorRT 10.13.3.9 for Ubuntu 24.04 with CUDA 12.9..."

# Add NVIDIA repository
echo "Adding NVIDIA CUDA repository..."
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
rm cuda-keyring_1.1-1_all.deb

# Update package cache
echo "Updating package cache..."
sudo apt-get update

# Install CUDA and dependencies
echo "Installing CUDA toolkit and dependencies..."
sudo apt-get install -y cuda-toolkit-12-9 cudnn9-cuda-12

# Install TensorRT
echo "Installing TensorRT..."
sudo apt-get install -y \
  tensorrt=10.13.3.9-1+cuda12.9 \
  libnvinfer10=10.13.3.9-1+cuda12.9 \
  libnvinfer-dev=10.13.3.9-1+cuda12.9 \
  libnvinfer-headers-dev=10.13.3.9-1+cuda12.9 \
  libnvinfer-plugin10=10.13.3.9-1+cuda12.9 \
  libnvinfer-plugin-dev=10.13.3.9-1+cuda12.9 \
  libnvinfer-headers-plugin-dev=10.13.3.9-1+cuda12.9 \
  libnvinfer-lean10=10.13.3.9-1+cuda12.9 \
  libnvinfer-lean-dev=10.13.3.9-1+cuda12.9 \
  libnvinfer-dispatch10=10.13.3.9-1+cuda12.9 \
  libnvinfer-dispatch-dev=10.13.3.9-1+cuda12.9 \
  libnvonnxparsers10=10.13.3.9-1+cuda12.9 \
  libnvonnxparsers-dev=10.13.3.9-1+cuda12.9 \
  python3-libnvinfer=10.13.3.9-1+cuda12.9 \
  python3-libnvinfer-dev=10.13.3.9-1+cuda12.9

# Update library cache
echo "Updating library cache..."
sudo ldconfig

# Verify installation
echo "Verifying installation..."
if python3 -c "import tensorrt; print(f'TensorRT version: {tensorrt.__version__}')" 2>/dev/null; then
    echo "✓ TensorRT installation successful!"
    python3 -c "import tensorrt; print(f'TensorRT version: {tensorrt.__version__}')"
else
    echo "✗ Warning: Could not verify Python bindings"
fi

echo "Installation complete!"
```

Save this as `install_tensorrt_ubuntu2404.sh`, make it executable with `chmod +x install_tensorrt_ubuntu2404.sh`, and run it.

---

## Additional Resources

- [Detailed Installation Guide](UBUNTU_PACKAGE_INSTALLATION.md)
- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [GitHub Issue #4593](https://github.com/NVIDIA/TensorRT/issues/4593)
- [GitHub Issue #4545](https://github.com/NVIDIA/TensorRT/issues/4545)

---

## Getting Help

If you encounter issues:

1. Check the [detailed installation guide](UBUNTU_PACKAGE_INSTALLATION.md)
2. Use the package checker script: `./scripts/check_tensorrt_packages.sh`
3. Search existing [GitHub issues](https://github.com/NVIDIA/TensorRT/issues)
4. Create a new issue using the [package installation template](../.github/ISSUE_TEMPLATE/package_installation.md)
