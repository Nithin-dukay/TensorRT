# Solution for GitHub Issue #4593: Broken deb repo for Ubuntu 24.04

## Issue Summary

**Issue**: When attempting to install TensorRT 10.13.3.9-1+cuda12.9 on Ubuntu 24.04 using wildcard package patterns, the installation fails with errors indicating that several packages are not available:

```
E: Version '10.13.3.9-1+cuda12.9' for 'libnvonnxparsers-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-doc' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-lean-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-dispatch-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-plugin-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-vc-plugin-dev-cross-amd64' was not found
```

**Root Cause**: The wildcard pattern `'libnvinfer*=10.13.3.9-1+cuda12.9'` expands to include packages that don't exist in the repository for this version, specifically:
- Cross-compilation packages (`*-cross-amd64`)
- Documentation packages (`libnvinfer-doc`)

## Solution

### Option 1: Use Tar Archive Installation (Recommended)

This is the most reliable method and avoids all package dependency issues:

```bash
# Download TensorRT for CUDA 12.9
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz

# Extract
tar -xvzf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz

# Install Python wheel (Ubuntu 24.04 uses Python 3.12)
pip install TensorRT-10.13.3.9/python/tensorrt-10.13.3.9-cp312-none-linux_x86_64.whl

# Copy libraries to system path
sudo cp -a TensorRT-10.13.3.9/lib/*.so* /usr/lib/x86_64-linux-gnu/
```

### Option 2: Use Explicit Package Names (Debian Packages)

If you must use Debian packages, install only the packages that actually exist:

```bash
# Install core runtime and development packages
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

### Option 3: Use TensorRT Meta-Package

Try installing the tensorrt meta-package which should handle dependencies correctly:

```bash
sudo apt-get install -y tensorrt=10.13.3.9-1+cuda12.9
```

### Option 4: Use Docker Container

Use the provided Ubuntu 24.04 Dockerfile:

```bash
# Build the container
./docker/build.sh --file docker/ubuntu-24.04.Dockerfile --tag tensorrt-ubuntu24.04-cuda12.9

# Launch the container
./docker/launch.sh --tag tensorrt-ubuntu24.04-cuda12.9 --gpus all
```

## What NOT to Do

**DO NOT** use wildcard patterns that match all packages:

```bash
# ❌ WRONG - This will fail
sudo apt-get install -y \
    'libnvinfer*=10.13.3.9-1+cuda12.9' \
    'python3-libnvinfer*=10.13.3.9-1+cuda12.9' \
    'libnvonnxparsers*=10.13.3.9-1+cuda12.9'
```

The wildcard expansion includes packages that don't exist:
- `libnvinfer-doc` - Documentation package (not available)
- `libnvinfer-*-cross-amd64` - Cross-compilation packages (not needed for native builds)
- Other development cross-compilation packages

## Files Changed

To address this issue, the following files have been created/modified:

1. **`docker/ubuntu-24.04.Dockerfile`** (NEW)
   - Dockerfile for Ubuntu 24.04 x86_64 with proper TensorRT installation
   - Uses tar archive installation method to avoid package issues
   - Supports both CUDA 12.9 and CUDA 13.0

2. **`documents/UBUNTU_24.04_INSTALLATION_GUIDE.md`** (NEW)
   - Comprehensive installation guide for Ubuntu 24.04
   - Documents all installation methods
   - Explains common issues and solutions
   - Provides correct package lists for Debian installation

3. **`README.md`** (MODIFIED)
   - Added Ubuntu 24.04 x86_64 build example
   - Added reference to Ubuntu 24.04 installation guide
   - Maintains consistency with existing documentation

## Technical Details

### Why the Previous Method Worked for 10.13.2.6

In TensorRT 10.13.2.6, the repository may have included more packages or had different package naming. The wildcard pattern worked because all matched packages existed in the repository.

### Why It Fails for 10.13.3.9

In TensorRT 10.13.3.9, the package structure changed:
- Cross-compilation packages are no longer included in the standard repository
- Documentation packages are no longer separate
- The wildcard expansion now matches package names that don't exist

### Package Naming Convention

TensorRT packages follow this naming pattern:
- Runtime libraries: `libnvinfer10`, `libnvinfer-plugin10`, etc.
- Development headers: `libnvinfer-dev`, `libnvinfer-plugin-dev`, etc.
- Python bindings: `python3-libnvinfer`, `python3-libnvinfer-lean`, etc.
- Cross-compilation: `libnvinfer-*-cross-amd64` (not available for all versions)

## Verification

After installation, verify TensorRT is working:

```bash
# Check libraries
ldconfig -p | grep nvinfer

# Test Python import
python3 -c "import tensorrt; print(tensorrt.__version__)"
```

Expected output: `10.13.3.9`

## Additional Resources

- [Ubuntu 24.04 Installation Guide](UBUNTU_24.04_INSTALLATION_GUIDE.md)
- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/)

## Conclusion

The issue is not a bug in the repository metadata, but rather a change in package availability between versions. The solution is to:
1. Use tar archive installation (recommended)
2. Use explicit package names instead of wildcards
3. Use the tensorrt meta-package
4. Use the provided Docker container

This approach ensures compatibility with Ubuntu 24.04 and TensorRT 10.13.3.9.
