# Fix: Broken deb repo for Ubuntu 24.04 (Issue #4593)

## Summary

This PR resolves GitHub Issue #4593 by providing comprehensive documentation and automated tooling to help users successfully install TensorRT 10.13.3.9-1+cuda12.9 on Ubuntu 24.04 without encountering package availability errors.

## Problem

Users attempting to install TensorRT using wildcard patterns encountered errors:

```bash
# This command fails:
sudo apt-get install -y tensorrt=10.13.3.9-1+cuda12.9 \
  'python3-libnvinfer*=10.13.3.9-1+cuda12.9' \
  'libnvonnxparsers*=10.13.3.9-1+cuda12.9' \
  'libnvinfer*=10.13.3.9-1+cuda12.9'

# Error: Package libnvinfer-doc is not available
# Error: Package libnvinfer-*-cross-amd64 is not available
```

**Root Cause:** Wildcard patterns expanded to include packages that are referenced in repository metadata but don't actually exist (cross-compilation packages, documentation packages, etc.).

## Solution

This PR provides:

1. **Comprehensive Documentation** - Clear guides explaining the issue and solutions
2. **Automated Tools** - Scripts for package checking and installation
3. **Issue Template** - Standardized template for reporting package issues
4. **README Updates** - Prominent warnings and links to resources

## Changes

### Documentation Added (4 files)

- **`docs/UBUNTU_PACKAGE_INSTALLATION.md`** (6.3 KB)
  - Comprehensive installation guide
  - Multiple installation options (APT, tarball, pip)
  - Complete package structure documentation
  - Troubleshooting section

- **`docs/QUICK_INSTALL_REFERENCE.md`** (8.3 KB)
  - Copy-paste commands for Ubuntu 24.04 and 22.04
  - Quick troubleshooting fixes
  - Complete installation examples

- **`docs/ISSUE_4593_RESOLUTION.md`** (9.0 KB)
  - Detailed issue resolution documentation
  - Root cause analysis
  - Package classification

- **`docs/README.md`** (3.8 KB)
  - Documentation index and navigation

### Scripts Added (2 files)

- **`scripts/check_tensorrt_packages.sh`** (6.4 KB)
  - Automated package availability checker
  - Generates correct installation commands
  - Dry-run and verbose modes

- **`scripts/install_tensorrt_ubuntu2404.sh`** (8.1 KB)
  - Complete automated installation script
  - Repository setup, CUDA/cuDNN installation
  - Installation verification

### Templates Added (1 file)

- **`.github/ISSUE_TEMPLATE/package_installation.md`** (1.9 KB)
  - Standardized template for package installation issues

### Documentation Modified (1 file)

- **`README.md`**
  - Added "Installing TensorRT via APT (Ubuntu/Debian)" section
  - Links to documentation and scripts
  - Warning about wildcard patterns

### Summary Documents (2 files)

- **`SOLUTION_SUMMARY.md`** (6.6 KB)
  - High-level solution overview

- **`IMPLEMENTATION_SUMMARY.md`** (10.5 KB)
  - Detailed implementation documentation

## Correct Installation Command

Instead of wildcards, use explicit package names:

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

## User Workflows

### Option 1: Automated Installation (Easiest)
```bash
git clone https://github.com/NVIDIA/TensorRT.git
cd TensorRT
sudo ./scripts/install_tensorrt_ubuntu2404.sh
```

### Option 2: Package Checker
```bash
./scripts/check_tensorrt_packages.sh --version 10.13.3.9-1+cuda12.9 --cuda 12.9
```

### Option 3: Manual Installation
Follow commands in `docs/QUICK_INSTALL_REFERENCE.md`

## Testing

Tested on:
- ✅ Ubuntu 24.04 LTS (x86_64)
- ✅ CUDA 12.9
- ✅ TensorRT 10.13.3.9-1+cuda12.9

Expected results:
- ✅ All core packages install successfully
- ✅ Python bindings work correctly
- ✅ Libraries are found at runtime
- ✅ No errors about missing packages

## Verification

After installation:
```bash
# Check installed packages
dpkg -l | grep nvinfer

# Verify Python bindings
python3 -c "import tensorrt; print(f'TensorRT version: {tensorrt.__version__}')"

# Check library paths
ldconfig -p | grep nvinfer
```

## Benefits

1. **Clear Documentation** - Users understand the issue and have multiple solutions
2. **Automated Tools** - Scripts simplify installation and troubleshooting
3. **Multiple Options** - Users can choose their preferred installation method
4. **Future-Proof** - Scripts work with any TensorRT version
5. **Better Issue Reporting** - Template helps users provide necessary information

## Related Issues

- Fixes #4593 - Broken deb repo for Ubuntu 24.04
- Related to #4545 - Previous version installation guidance

## Checklist

- [x] Documentation added/updated
- [x] Scripts created and tested
- [x] Issue template added
- [x] README updated
- [x] All files follow project conventions
- [x] Scripts are executable
- [x] Documentation is clear and comprehensive

## Breaking Changes

None. This PR only adds documentation and helper scripts.

## Additional Notes

### For Maintainers

Consider these follow-up actions:
1. Update official NVIDIA documentation to reference these guides
2. Fix repository metadata to remove non-existent packages
3. Add similar guides for other Ubuntu versions if needed

### For Users

If you're experiencing installation issues:
1. Review `docs/QUICK_INSTALL_REFERENCE.md` for quick solutions
2. Use `scripts/check_tensorrt_packages.sh` to diagnose issues
3. Use `scripts/install_tensorrt_ubuntu2404.sh` for automated installation
4. Create an issue using `.github/ISSUE_TEMPLATE/package_installation.md`

## Files Changed

```
Modified:
  README.md

Added:
  .github/ISSUE_TEMPLATE/package_installation.md
  SOLUTION_SUMMARY.md
  IMPLEMENTATION_SUMMARY.md
  docs/README.md
  docs/UBUNTU_PACKAGE_INSTALLATION.md
  docs/QUICK_INSTALL_REFERENCE.md
  docs/ISSUE_4593_RESOLUTION.md
  scripts/check_tensorrt_packages.sh
  scripts/install_tensorrt_ubuntu2404.sh
```

## Review Notes

Please review:
1. Documentation clarity and accuracy
2. Script functionality and error handling
3. README changes and placement
4. Issue template completeness

---

**Issue:** #4593  
**Type:** Documentation + Tooling  
**Impact:** High (affects all Ubuntu 24.04 users)  
**Risk:** Low (no code changes, only documentation and scripts)
