# Resolution for GitHub Issue #4593: Broken deb repo for Ubuntu 24.04

## Issue Summary

**Issue**: [#4593](https://github.com/NVIDIA/TensorRT/issues/4593) - Broken deb repo for Ubuntu 24.04 (trt 10.13.3.9-1+cuda12.9)

**Problem**: The installation command that worked for TensorRT 10.13.2.6 fails for version 10.13.3.9 on Ubuntu 24.04:

```bash
# This command fails:
sudo apt-get install tensorrt=10.13.3.9-1+cuda12.9 \
    'python3-libnvinfer*=10.13.3.9-1+cuda12.9' \
    'libnvonnxparsers*=10.13.3.9-1+cuda12.9' \
    'libnvinfer*=10.13.3.9-1+cuda12.9'
```

**Error**: Apt attempts to install non-existent packages like:
- `libnvinfer-doc`
- `libnvinfer-lean-dev-cross-amd64`
- `libnvinfer-dev-cross-amd64`
- `libnvinfer-dispatch-dev-cross-amd64`
- `libnvinfer-plugin-dev-cross-amd64`
- `libnvinfer-vc-plugin-dev-cross-amd64`
- `libnvonnxparsers-dev-cross-amd64`

## Root Cause

The wildcard pattern `'libnvinfer*=version'` causes apt to attempt installing ALL packages matching the pattern, including packages that:
1. Don't exist in the repository
2. Are cross-compilation packages not available in standard repos
3. Have been renamed or removed in newer versions

## Solutions Implemented

### 1. Documentation

Created comprehensive documentation to guide users:

- **[UBUNTU_24.04_INSTALLATION.md](UBUNTU_24.04_INSTALLATION.md)**: Complete installation guide for Ubuntu 24.04
- **[INSTALLATION_FAQ.md](INSTALLATION_FAQ.md)**: FAQ addressing common installation issues
- **This document**: Resolution summary for Issue #4593

### 2. Docker Support

Created a new Dockerfile for Ubuntu 24.04 x86_64:
- **File**: `docker/ubuntu-24.04.Dockerfile`
- **Usage**:
  ```bash
  ./docker/build.sh --file docker/ubuntu-24.04.Dockerfile --tag tensorrt-ubuntu24.04-cuda13.0
  ./docker/launch.sh --tag tensorrt-ubuntu24.04-cuda13.0 --gpus all
  ```

### 3. Helper Script

Created a utility script to identify available packages:
- **File**: `scripts/list_tensorrt_packages.sh`
- **Usage**:
  ```bash
  ./scripts/list_tensorrt_packages.sh 10.13.3.9-1+cuda12.9
  ```

### 4. README Updates

Updated the main README.md to:
- Include Ubuntu 24.04 x86_64 Docker build example
- Add warning about Debian repository issues
- Reference the Ubuntu 24.04 installation guide

## Recommended Installation Methods

### Method 1: Tarball Installation (Recommended for Ubuntu 24.04)

```bash
# Download
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz

# Extract
tar -xvzf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz

# Install libraries
sudo cp -a TensorRT-10.13.3.9/lib/*.so* /usr/lib/x86_64-linux-gnu/

# Install Python bindings
pip install TensorRT-10.13.3.9/python/tensorrt-10.13.3.9-cp3*-none-linux_x86_64.whl
```

### Method 2: Docker Container (Recommended for Development)

```bash
./docker/build.sh --file docker/ubuntu-24.04.Dockerfile --tag tensorrt-ubuntu24.04-cuda13.0
./docker/launch.sh --tag tensorrt-ubuntu24.04-cuda13.0 --gpus all
```

### Method 3: Debian Packages with Explicit Names (If Required)

**DO NOT use wildcards**. Instead, specify exact package names:

```bash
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

**Note**: Verify package availability first using:
```bash
./scripts/list_tensorrt_packages.sh 10.13.3.9-1+cuda12.9
```

### Method 4: Python Package (Python-only Usage)

```bash
pip install tensorrt==10.13.3.9
```

## Key Takeaways

1. **Never use wildcard patterns** with version specifications in apt commands
2. **Ubuntu 24.04 users should prefer tarball or Docker** installation methods
3. **Always verify package availability** before attempting installation
4. **Cross-compilation packages** are not available in standard repositories

## Files Changed/Added

### New Files
1. `documents/UBUNTU_24.04_INSTALLATION.md` - Ubuntu 24.04 installation guide
2. `documents/INSTALLATION_FAQ.md` - Installation FAQ
3. `documents/ISSUE_4593_RESOLUTION.md` - This resolution document
4. `docker/ubuntu-24.04.Dockerfile` - Docker support for Ubuntu 24.04 x86_64
5. `scripts/list_tensorrt_packages.sh` - Package availability checker

### Modified Files
1. `README.md` - Added Ubuntu 24.04 x86_64 example and warning

## Testing

To verify the solution:

### Test 1: Docker Build
```bash
cd /path/to/TensorRT
./docker/build.sh --file docker/ubuntu-24.04.Dockerfile --tag tensorrt-ubuntu24.04-cuda13.0
```

### Test 2: Package Listing Script
```bash
./scripts/list_tensorrt_packages.sh 10.13.3.9-1+cuda12.9
```

### Test 3: Tarball Installation (in a clean Ubuntu 24.04 environment)
```bash
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz
tar -xvzf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz
sudo cp -a TensorRT-10.13.3.9/lib/*.so* /usr/lib/x86_64-linux-gnu/
pip install TensorRT-10.13.3.9/python/tensorrt-10.13.3.9-cp312-none-linux_x86_64.whl
python3 -c "import tensorrt as trt; print(f'TensorRT version: {trt.__version__}')"
```

## Additional Resources

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/)
- [NVIDIA Developer Forums](https://devtalk.nvidia.com/default/board/304/tensorrt/)

## Status

✅ **RESOLVED** - Multiple workarounds and solutions provided

Users experiencing this issue should:
1. Read the [Ubuntu 24.04 Installation Guide](UBUNTU_24.04_INSTALLATION.md)
2. Use the recommended tarball or Docker installation method
3. Avoid wildcard patterns in apt commands
4. Use the package listing script to verify availability

## Related Issues

- [Issue #4545](https://github.com/NVIDIA/TensorRT/issues/4545) - Previous installation guidance (for 10.13.2.6)
- [Issue #4593](https://github.com/NVIDIA/TensorRT/issues/4593) - This issue (for 10.13.3.9)
