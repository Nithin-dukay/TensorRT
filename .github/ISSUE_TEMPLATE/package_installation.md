---
name: Package Installation Issue
about: Report issues with TensorRT package installation via APT/DEB repositories
title: '[Package] '
labels: 'installation, package-manager'
assignees: ''

---

## Description
<!-- A clear and concise description of the installation issue -->

## Environment

**Operating System:**
- Distribution: <!-- e.g., Ubuntu 24.04, Ubuntu 22.04, Debian 12 -->
- Architecture: <!-- e.g., x86_64, aarch64 -->

**TensorRT Version:**
- Version: <!-- e.g., 10.13.3.9-1+cuda12.9 -->

**CUDA Version:**
- Version: <!-- e.g., 12.9, 13.0 -->

**Installation Method:**
- [ ] APT package manager
- [ ] Tarball installation
- [ ] pip install tensorrt
- [ ] Other (please specify)

## Installation Command

```bash
# Paste the exact command you used for installation
```

## Error Output

```
# Paste the complete error output here
```

## Package Availability Check

Please run the following command and paste the output:

```bash
# Check available packages
apt-cache search libnvinfer | grep <your-version>

# Check specific package
apt-cache madison tensorrt
apt-cache madison libnvinfer10
```

**Output:**
```
# Paste output here
```

## Repository Configuration

```bash
# Check NVIDIA repository configuration
cat /etc/apt/sources.list.d/cuda*.list
```

**Output:**
```
# Paste output here
```

## Additional Context

<!-- Add any other context about the problem here -->

## Attempted Solutions

<!-- List any solutions you've already tried -->
- [ ] Updated package cache (`apt-get update`)
- [ ] Checked repository configuration
- [ ] Tried installing without version pinning
- [ ] Consulted [Ubuntu Package Installation Guide](../../docs/UBUNTU_PACKAGE_INSTALLATION.md)
- [ ] Used the package checker script (`scripts/check_tensorrt_packages.sh`)

## Related Issues

<!-- Link to any related issues -->
- Related to #4593 (Ubuntu 24.04 package issues)
- Related to #4545 (Previous version installation)
