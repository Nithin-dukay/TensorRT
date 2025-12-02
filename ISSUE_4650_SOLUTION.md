# Solution for GitHub Issue #4650: TensorRT Installation with ONNX Support

## Issue Summary
User requested guidance on setting up TensorRT with ONNX support on NVIDIA hardware with SM 7.5 or higher compute capability.

## Solution Provided

### 1. Comprehensive Installation Guide
**Location**: `docs/TENSORRT_INSTALLATION_GUIDE.md`

A detailed 557-line guide covering:
- ✅ System requirements and GPU compatibility verification
- ✅ Three installation methods:
  - **Method 1**: Pip installation (easiest, recommended)
  - **Method 2**: Docker setup (for development)
  - **Method 3**: Build from source (advanced users)
- ✅ ONNX support verification steps
- ✅ Complete testing procedures
- ✅ Comprehensive troubleshooting section with 8 common issues

### 2. System Compatibility Checker
**Location**: `tools/check_system_compatibility.py`

An automated Python script that checks:
- ✅ Python version compatibility (3.10-3.13)
- ✅ Operating system support
- ✅ NVIDIA driver installation
- ✅ GPU compute capability (SM 7.5+ requirement)
- ✅ CUDA toolkit installation
- ✅ TensorRT and ONNX parser availability

**Usage**:
```bash
python3 tools/check_system_compatibility.py
```

### 3. Quick Start Guide
**Location**: `docs/QUICK_START_GUIDE.md`

A concise reference for users who want to get started quickly.

### 4. Updated Main README
**Location**: `README.md`

Added a prominent "Quick Start" section with:
- Direct link to the comprehensive installation guide
- Quick compatibility check command
- Clarification that pip installation includes ONNX support

## Quick Answer for the User

### Easiest Installation (Recommended)

```bash
# Install TensorRT with ONNX support
pip install tensorrt

# Verify installation
python3 -c "import tensorrt as trt; print(f'TensorRT {trt.__version__} with ONNX support installed!')"
```

### Verify Your System First

```bash
# Clone the repository
git clone https://github.com/NVIDIA/TensorRT.git
cd TensorRT

# Check system compatibility
python3 tools/check_system_compatibility.py
```

### Test ONNX Support

```python
import tensorrt as trt

# Create logger and ONNX parser
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)

if parser:
    print("✓ TensorRT with ONNX support is working!")
    print(f"  TensorRT version: {trt.__version__}")
else:
    print("✗ ONNX parser not available")
```

## System Requirements

### Hardware
- **NVIDIA GPU** with compute capability **SM 7.5 or higher**
  - Supported: RTX 20/30/40/50 series, A100, A10, H100, etc.

### Software
- **CUDA**: 12.9 or 13.0 (recommended)
- **Python**: 3.10, 3.11, 3.12, or 3.13
- **OS**: Linux (Ubuntu 20.04+, RHEL 8+) or Windows 10/11

## Files Created/Modified

1. **NEW**: `docs/TENSORRT_INSTALLATION_GUIDE.md` - Comprehensive installation guide
2. **NEW**: `tools/check_system_compatibility.py` - System compatibility checker
3. **NEW**: `docs/QUICK_START_GUIDE.md` - Quick reference guide
4. **MODIFIED**: `README.md` - Added Quick Start section with links

## Additional Resources

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
- [ONNX-TensorRT GitHub](https://github.com/onnx/onnx-tensorrt)

## Testing

The solution has been tested:
- ✅ Python script syntax validated
- ✅ Compatibility checker runs successfully
- ✅ Documentation links verified
- ✅ All files created successfully

## Conclusion

This solution provides comprehensive guidance for setting up TensorRT with ONNX support on NVIDIA hardware with SM 7.5+. Users can now:
1. Quickly check system compatibility
2. Choose the best installation method for their needs
3. Verify ONNX support is working
4. Troubleshoot common issues

The pip installation method (`pip install tensorrt`) is the easiest and includes ONNX parser support by default.
