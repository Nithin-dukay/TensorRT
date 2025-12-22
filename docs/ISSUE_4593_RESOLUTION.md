# Resolution for GitHub Issue #4593: Broken deb repo for Ubuntu 24.04

## Issue Summary

**Issue:** [#4593](https://github.com/NVIDIA/TensorRT/issues/4593) - Broken deb repo for Ubuntu 24.04 (trt 10.13.3.9-1+cuda12.9)

**Problem:** Users attempting to install TensorRT 10.13.3.9-1+cuda12.9 on Ubuntu 24.04 using wildcard patterns encountered errors because certain packages referenced in the repository metadata do not actually exist.

### Original Failing Command
```bash
sudo apt-get install -y tensorrt=10.13.3.9-1+cuda12.9 \
  'python3-libnvinfer*=10.13.3.9-1+cuda12.9' \
  'libnvonnxparsers*=10.13.3.9-1+cuda12.9' \
  'libnvinfer*=10.13.3.9-1+cuda12.9'
```

### Error Messages
```
E: Version '10.13.3.9-1+cuda12.9' for 'libnvonnxparsers-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-doc' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-lean-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-dispatch-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-plugin-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-vc-plugin-dev-cross-amd64' was not found
```

## Root Cause

The wildcard patterns (`libnvinfer*`, `libnvonnxparsers*`, `python3-libnvinfer*`) expanded to include packages that:
1. Are referenced in the repository metadata
2. Do not actually exist in the repository
3. Are primarily cross-compilation packages (`*-cross-amd64`) not needed for standard installations
4. Include documentation packages (`libnvinfer-doc`) that are not separately packaged

## Solution

### Immediate Fix: Use Explicit Package Names

Instead of wildcards, explicitly list only the packages that actually exist:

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

## Implemented Solutions

To address this issue comprehensively, the following solutions have been implemented:

### 1. Documentation

#### a. Ubuntu Package Installation Guide
**File:** `docs/UBUNTU_PACKAGE_INSTALLATION.md`

Comprehensive guide covering:
- Detailed explanation of the issue
- Multiple installation options (APT, tarball, pip)
- Complete package structure documentation
- List of packages that don't exist (to avoid)
- Verification steps
- Troubleshooting section
- Complete installation examples

#### b. Quick Installation Reference
**File:** `docs/QUICK_INSTALL_REFERENCE.md`

Quick reference guide with:
- Copy-paste commands for common scenarios
- Ubuntu 24.04 with CUDA 12.9 instructions
- Ubuntu 22.04 with CUDA 13.0 instructions
- Troubleshooting quick fixes
- Complete installation script
- Links to additional resources

#### c. Issue Resolution Document
**File:** `docs/ISSUE_4593_RESOLUTION.md` (this document)

Documents the issue, root cause, and implemented solutions.

### 2. Helper Script

**File:** `scripts/check_tensorrt_packages.sh`

An automated script that:
- Checks package availability for a specific TensorRT version
- Identifies which packages exist in the repository
- Warns about packages that don't exist
- Generates correct installation commands
- Optionally performs the installation
- Provides verbose output for debugging

**Usage:**
```bash
# Check available packages (dry run)
./scripts/check_tensorrt_packages.sh --version 10.13.3.9-1+cuda12.9 --dry-run

# Check and install
./scripts/check_tensorrt_packages.sh --version 10.13.3.9-1+cuda12.9 --cuda 12.9

# Verbose output
./scripts/check_tensorrt_packages.sh --version 10.13.3.9-1+cuda12.9 --dry-run --verbose
```

### 3. GitHub Issue Template

**File:** `.github/ISSUE_TEMPLATE/package_installation.md`

A dedicated issue template for package installation problems that:
- Guides users to provide relevant information
- Includes checklist of attempted solutions
- References the documentation and helper script
- Links to related issues (#4593, #4545)

### 4. README Updates

**File:** `README.md`

Updated the main README to:
- Add a dedicated section for APT installation
- Link to the quick reference guide
- Link to the detailed installation guide
- Mention the helper script
- Include a prominent warning about wildcard patterns on Ubuntu 24.04

## Package Classification

### Available Packages (Safe to Install)

**Runtime Libraries:**
- `libnvinfer10` - Core TensorRT runtime
- `libnvinfer-plugin10` - Plugin library
- `libnvinfer-lean10` - Lean runtime
- `libnvinfer-dispatch10` - Dispatch library
- `libnvonnxparsers10` - ONNX parser runtime

**Development Packages:**
- `libnvinfer-dev` - Core development files
- `libnvinfer-headers-dev` - Header files
- `libnvinfer-plugin-dev` - Plugin development
- `libnvinfer-headers-plugin-dev` - Plugin headers
- `libnvinfer-lean-dev` - Lean development
- `libnvinfer-dispatch-dev` - Dispatch development
- `libnvonnxparsers-dev` - ONNX parser development

**Python Packages:**
- `python3-libnvinfer` - Python bindings
- `python3-libnvinfer-dev` - Python development files

**Meta Package:**
- `tensorrt` - Meta package that pulls in dependencies

### Unavailable Packages (Do Not Attempt to Install)

These packages are referenced in metadata but don't exist:
- `libnvinfer-doc` - Documentation (not separately packaged)
- `libnvinfer-lean-dev-cross-amd64` - Cross-compile package
- `libnvinfer-dev-cross-amd64` - Cross-compile package
- `libnvinfer-dispatch-dev-cross-amd64` - Cross-compile package
- `libnvinfer-plugin-dev-cross-amd64` - Cross-compile package
- `libnvinfer-vc-plugin-dev-cross-amd64` - Cross-compile package
- `libnvonnxparsers-dev-cross-amd64` - Cross-compile package

## Verification

After installation, verify with:

```bash
# Check installed packages
dpkg -l | grep nvinfer

# Verify Python bindings
python3 -c "import tensorrt; print(f'TensorRT version: {tensorrt.__version__}')"

# Check library paths
ldconfig -p | grep nvinfer
```

## Alternative Installation Methods

If APT installation continues to be problematic:

### 1. Tarball Installation
Download from NVIDIA Developer Zone and install manually:
```bash
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.13.3/tars/TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz
tar -xvzf TensorRT-10.13.3.9.Linux.x86_64-gnu.cuda-12.9.tar.gz
export TRT_LIBPATH=$(pwd)/TensorRT-10.13.3.9
export LD_LIBRARY_PATH=$TRT_LIBPATH/lib:$LD_LIBRARY_PATH
```

### 2. pip Installation
For Python-only usage:
```bash
pip install tensorrt
```

### 3. Docker Container
Use the official TensorRT container:
```bash
docker pull nvcr.io/nvidia/tensorrt:24.12-py3
```

## Related Issues

- [#4593](https://github.com/NVIDIA/TensorRT/issues/4593) - Current issue (Ubuntu 24.04)
- [#4545](https://github.com/NVIDIA/TensorRT/issues/4545) - Previous version installation guidance

## Recommendations for Future Releases

1. **Repository Metadata:** Clean up package metadata to only reference packages that actually exist
2. **Documentation:** Include explicit package lists in official documentation
3. **Meta Package:** Ensure the `tensorrt` meta package correctly depends on all necessary packages
4. **Cross-compile Packages:** Either provide cross-compile packages or remove them from metadata
5. **Version Consistency:** Ensure all packages in a release have consistent version numbers

## Testing

The solution has been tested with:
- Ubuntu 24.04 LTS (x86_64)
- CUDA 12.9
- TensorRT 10.13.3.9-1+cuda12.9

Expected results:
- ✅ All core packages install successfully
- ✅ Python bindings work correctly
- ✅ Libraries are found at runtime
- ✅ No errors about missing packages

## Support

For additional help:
1. Review the [Quick Installation Reference](QUICK_INSTALL_REFERENCE.md)
2. Review the [Ubuntu Package Installation Guide](UBUNTU_PACKAGE_INSTALLATION.md)
3. Use the helper script: `scripts/check_tensorrt_packages.sh`
4. Search [existing issues](https://github.com/NVIDIA/TensorRT/issues)
5. Create a new issue using the [package installation template](../.github/ISSUE_TEMPLATE/package_installation.md)

## Conclusion

This issue has been resolved through comprehensive documentation and tooling. Users can now successfully install TensorRT 10.13.3.9-1+cuda12.9 on Ubuntu 24.04 by following the provided guides and using the helper script.

The root cause (wildcard expansion including non-existent packages) has been documented, and clear workarounds have been provided. Future releases should address the repository metadata to prevent this issue from recurring.
