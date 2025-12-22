# TensorRT Documentation

This directory contains additional documentation for TensorRT installation and usage.

## Installation Guides

### Ubuntu Package Installation

For users installing TensorRT via APT package manager on Ubuntu/Debian systems:

- **[Quick Install Reference](QUICK_INSTALL_REFERENCE.md)** - Copy-paste commands for common scenarios
  - Ubuntu 24.04 with CUDA 12.9
  - Ubuntu 22.04 with CUDA 13.0
  - Quick troubleshooting fixes
  - Complete installation scripts

- **[Ubuntu Package Installation Guide](UBUNTU_PACKAGE_INSTALLATION.md)** - Comprehensive installation guide
  - Detailed explanation of package structure
  - Multiple installation methods (APT, tarball, pip)
  - Troubleshooting section
  - Verification steps

### Issue Resolution

- **[Issue #4593 Resolution](ISSUE_4593_RESOLUTION.md)** - Detailed resolution for Ubuntu 24.04 package installation issues
  - Root cause analysis
  - Implemented solutions
  - Package classification
  - Alternative installation methods

## Helper Scripts

Located in the `scripts/` directory:

- **`check_tensorrt_packages.sh`** - Automated package availability checker
  ```bash
  ./scripts/check_tensorrt_packages.sh --version 10.13.3.9-1+cuda12.9 --dry-run
  ```

- **`install_tensorrt_ubuntu2404.sh`** - Complete installation script for Ubuntu 24.04
  ```bash
  sudo ./scripts/install_tensorrt_ubuntu2404.sh
  ```

## Quick Start

### For Ubuntu 24.04 Users

If you're experiencing issues installing TensorRT 10.13.3.9-1+cuda12.9 on Ubuntu 24.04:

1. **Read the quick reference:** [QUICK_INSTALL_REFERENCE.md](QUICK_INSTALL_REFERENCE.md)
2. **Use the installation script:**
   ```bash
   sudo ./scripts/install_tensorrt_ubuntu2404.sh
   ```
3. **Or use the package checker:**
   ```bash
   ./scripts/check_tensorrt_packages.sh --version 10.13.3.9-1+cuda12.9 --cuda 12.9
   ```

### Common Issue: Wildcard Pattern Errors

**Problem:** Installation fails with errors like:
```
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-doc' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-*-cross-amd64' was not found
```

**Solution:** Don't use wildcard patterns. Use explicit package names instead.

See [UBUNTU_PACKAGE_INSTALLATION.md](UBUNTU_PACKAGE_INSTALLATION.md) for the correct package list.

## Documentation Structure

```
docs/
├── README.md                           # This file
├── UBUNTU_PACKAGE_INSTALLATION.md      # Comprehensive APT installation guide
├── QUICK_INSTALL_REFERENCE.md          # Quick reference with copy-paste commands
└── ISSUE_4593_RESOLUTION.md            # Detailed issue resolution documentation
```

## Related Resources

### Official Documentation
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [TensorRT Installation Guide](https://docs.nvidia.com/deeplearning/tensorrt/install-guide/index.html)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html)

### GitHub Resources
- [Main README](../README.md)
- [Contributing Guide](../CONTRIBUTING.md)
- [Changelog](../CHANGELOG.md)

### Issue Templates
- [Package Installation Issue Template](../.github/ISSUE_TEMPLATE/package_installation.md)
- [Bug Report Template](../.github/ISSUE_TEMPLATE/bug_report.md)

## Getting Help

If you encounter issues:

1. **Check the documentation:**
   - Start with [QUICK_INSTALL_REFERENCE.md](QUICK_INSTALL_REFERENCE.md)
   - Review [UBUNTU_PACKAGE_INSTALLATION.md](UBUNTU_PACKAGE_INSTALLATION.md)

2. **Use the helper scripts:**
   - Run `./scripts/check_tensorrt_packages.sh` to diagnose issues
   - Use `./scripts/install_tensorrt_ubuntu2404.sh` for automated installation

3. **Search existing issues:**
   - [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
   - Related: [#4593](https://github.com/NVIDIA/TensorRT/issues/4593), [#4545](https://github.com/NVIDIA/TensorRT/issues/4545)

4. **Create a new issue:**
   - Use the [package installation template](../.github/ISSUE_TEMPLATE/package_installation.md)
   - Provide all requested information for faster resolution

## Contributing

Found an issue with the documentation or have suggestions for improvement?

1. Check the [Contributing Guide](../CONTRIBUTING.md)
2. Create an issue or pull request
3. Follow the [Coding Guidelines](../CODING-GUIDELINES.md)

## License

This documentation is part of the TensorRT OSS project and is licensed under the Apache 2.0 License. See [LICENSE](../LICENSE) for details.
