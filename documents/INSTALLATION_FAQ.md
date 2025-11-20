# TensorRT Installation FAQ

This document addresses frequently asked questions and common issues related to TensorRT installation.

## Table of Contents

- [Debian Package Installation Issues](#debian-package-installation-issues)
- [Ubuntu 24.04 Specific Issues](#ubuntu-2404-specific-issues)
- [Version-Specific Issues](#version-specific-issues)
- [General Installation Questions](#general-installation-questions)

## Debian Package Installation Issues

### Q: Why does `apt-get install 'libnvinfer*=10.13.3.9-1+cuda12.9'` fail?

**A:** Using wildcard patterns with apt version specifications causes apt to attempt installing ALL packages matching the pattern, including those that don't exist in the repository. This is a known issue tracked in [GitHub Issue #4593](https://github.com/NVIDIA/TensorRT/issues/4593).

**Error symptoms:**
```
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-doc' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-dev-cross-amd64' was not found
```

**Solution:** Use explicit package names instead of wildcards:
```bash
sudo apt-get install -y \
    tensorrt=10.13.3.9-1+cuda12.9 \
    libnvinfer10=10.13.3.9-1+cuda12.9 \
    libnvinfer-dev=10.13.3.9-1+cuda12.9 \
    libnvinfer-plugin10=10.13.3.9-1+cuda12.9 \
    libnvonnxparsers10=10.13.3.9-1+cuda12.9 \
    python3-libnvinfer=10.13.3.9-1+cuda12.9
```

### Q: How can I find which TensorRT packages are available for my version?

**A:** Use the provided script:
```bash
./scripts/list_tensorrt_packages.sh 10.13.3.9-1+cuda12.9
```

Or manually check with:
```bash
apt-cache madison tensorrt
apt-cache madison libnvinfer10
```

### Q: What packages do I actually need to install?

**A:** For most use cases, you need:

**Minimum installation:**
- `tensorrt` - Meta-package
- `libnvinfer10` - Core inference library
- `python3-libnvinfer` - Python bindings (if using Python)

**Development installation:**
- All of the above, plus:
- `libnvinfer-dev` - Development headers
- `libnvinfer-plugin10` - Plugin library
- `libnvinfer-plugin-dev` - Plugin development headers
- `libnvonnxparsers10` - ONNX parser library
- `libnvonnxparsers-dev` - ONNX parser development headers

## Ubuntu 24.04 Specific Issues

### Q: Why is Ubuntu 24.04 installation different from other versions?

**A:** Ubuntu 24.04 is a newer LTS release, and the TensorRT Debian repository has incomplete package metadata for this version. Some packages that exist for Ubuntu 22.04 are not available or have different names in the Ubuntu 24.04 repository.

### Q: What's the recommended installation method for Ubuntu 24.04?

**A:** We recommend using the tarball installation method:

```bash
# Download the tarball
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz

# Extract
tar -xvzf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-13.0.tar.gz

# Install libraries
sudo cp -a TensorRT-10.13.3.9/lib/*.so* /usr/lib/x86_64-linux-gnu/

# Install Python bindings
pip install TensorRT-10.13.3.9/python/tensorrt-10.13.3.9-cp3*-none-linux_x86_64.whl
```

See [Ubuntu 24.04 Installation Guide](UBUNTU_24.04_INSTALLATION.md) for complete instructions.

### Q: Can I use Docker instead for Ubuntu 24.04?

**A:** Yes! This is actually the recommended approach for development:

```bash
# Build the container
./docker/build.sh --file docker/ubuntu-24.04.Dockerfile --tag tensorrt-ubuntu24.04-cuda13.0

# Launch the container
./docker/launch.sh --tag tensorrt-ubuntu24.04-cuda13.0 --gpus all
```

## Version-Specific Issues

### Q: The installation instructions from Issue #4545 don't work anymore. What changed?

**A:** Issue #4545 provided guidance for TensorRT 10.13.2.6, which used wildcard patterns:
```bash
# OLD (worked for 10.13.2.6, broken for 10.13.3.9)
apt-get install 'libnvinfer*=10.13.2.6-1+cuda12.9'
```

For TensorRT 10.13.3.9 and later, the repository structure changed, and wildcard patterns no longer work. Use explicit package names instead.

### Q: Which packages are NOT available in version 10.13.3.9?

**A:** The following packages are commonly unavailable or have changed:
- `libnvinfer-doc` - Documentation package (may not exist)
- `*-cross-amd64` packages - Cross-compilation packages (not in standard repos)
- Some variant packages may have been renamed or removed

Always verify package availability before installation.

## General Installation Questions

### Q: Should I use apt packages, tarballs, or pip?

**A:** It depends on your use case:

| Method | Best For | Pros | Cons |
|--------|----------|------|------|
| **pip** | Python-only projects | Easy, no root needed | Limited to Python API |
| **Tarball** | Ubuntu 24.04, custom installs | Always works, latest version | Manual installation |
| **apt** | Ubuntu 22.04 and earlier | System integration, easy updates | Repository issues on 24.04 |
| **Docker** | Development, CI/CD | Isolated, reproducible | Requires Docker setup |

### Q: How do I verify my TensorRT installation?

**A:** Check the installation with:

```bash
# Check library availability
ldconfig -p | grep nvinfer

# Check Python bindings
python3 -c "import tensorrt as trt; print(f'TensorRT version: {trt.__version__}')"

# Check installed packages (if using apt)
dpkg -l | grep tensorrt
dpkg -l | grep nvinfer
```

### Q: I'm getting "cannot find -lnvinfer" during compilation. What's wrong?

**A:** This means the linker can't find the TensorRT libraries. Solutions:

1. **Set library path:**
   ```bash
   export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
   ```

2. **Update ldconfig:**
   ```bash
   sudo ldconfig
   ```

3. **Verify installation:**
   ```bash
   ls -la /usr/lib/x86_64-linux-gnu/libnvinfer*
   ```

### Q: Can I install multiple TensorRT versions simultaneously?

**A:** Yes, but it requires careful management:

1. **Using tarballs:** Extract to different directories and set `LD_LIBRARY_PATH` accordingly
2. **Using Docker:** Create separate containers for each version
3. **Using apt:** Not recommended - apt doesn't support multiple versions well

### Q: What's the difference between libnvinfer10, libnvinfer-lean10, and libnvinfer-dispatch10?

**A:**
- **libnvinfer10**: Full TensorRT inference library (most common)
- **libnvinfer-lean10**: Lightweight version with reduced functionality
- **libnvinfer-dispatch10**: Runtime dispatcher for plugin management

For most users, `libnvinfer10` is sufficient.

### Q: Do I need CUDA and cuDNN installed before TensorRT?

**A:**
- **CUDA**: Yes, required. TensorRT needs CUDA runtime libraries.
- **cuDNN**: Optional for TensorRT OSS builds, but recommended for optimal performance.

### Q: Where can I get more help?

**A:**
1. Check the [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
2. Search [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
3. Ask on [NVIDIA Developer Forums](https://devtalk.nvidia.com/default/board/304/tensorrt/)
4. Review the [Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/)

## Related Issues

- [Issue #4593](https://github.com/NVIDIA/TensorRT/issues/4593) - Broken deb repo for Ubuntu 24.04
- [Issue #4545](https://github.com/NVIDIA/TensorRT/issues/4545) - Previous installation guidance

## Contributing

Found an issue or have a question not covered here? Please:
1. Check existing [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
2. Create a new issue following our [Contribution Guidelines](../CONTRIBUTING.md)
3. Include your environment details (OS, CUDA version, TensorRT version)
