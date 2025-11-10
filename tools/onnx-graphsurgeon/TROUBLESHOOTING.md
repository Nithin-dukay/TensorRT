# ONNX GraphSurgeon Troubleshooting Guide

## Common Issues and Solutions

### ModuleNotFoundError: No module named 'onnx.mapping'

**Error Message:**
```
AttributeError: module 'onnx' has no attribute 'mapping'. Did you mean: '_mapping'?
```

**Full Traceback Example:**
```python
File "/path/to/onnx_graphsurgeon/importers/onnx_importer.py", line 86, in get_numpy_type
    if onnx_type != onnx.TensorProto.BFLOAT16 and onnx_type in onnx.mapping.TENSOR_TYPE_TO_NP_TYPE:
AttributeError: module 'onnx' has no attribute 'mapping'. Did you mean: '_mapping'?
```

#### Root Cause

This error occurs when using an outdated version of `onnx-graphsurgeon` (< 0.4.0) with a newer version of the ONNX library. The `onnx.mapping` module was deprecated and removed in newer ONNX versions.

#### Solution

**Option 1: Update onnx-graphsurgeon (Recommended)**

Update to the latest version of `onnx-graphsurgeon` which uses the new ONNX API:

```bash
# Uninstall the old version
pip uninstall onnx-graphsurgeon

# Install the latest version from NGC
pip install onnx-graphsurgeon --extra-index-url https://pypi.ngc.nvidia.com

# Or install from source
cd tools/onnx-graphsurgeon
pip install .
```

**Option 2: Use Compatible ONNX Version**

If you cannot update `onnx-graphsurgeon`, downgrade ONNX to a compatible version:

```bash
pip install "onnx>=1.12.0,<1.15.0"
```

**Option 3: Build from Source**

Build and install the latest version from the TensorRT repository:

```bash
git clone https://github.com/NVIDIA/TensorRT.git
cd TensorRT/tools/onnx-graphsurgeon
pip install .
```

#### Version Compatibility

| onnx-graphsurgeon Version | ONNX Version | Status |
|---------------------------|--------------|--------|
| >= 0.4.0 | >= 1.14.0, <= 1.16.1 | ✅ Compatible (uses new API) |
| < 0.4.0 | >= 1.15.0 | ❌ Incompatible (uses deprecated API) |
| < 0.4.0 | < 1.15.0 | ✅ Compatible |

#### Verification

After updating, verify the installation:

```python
import onnx_graphsurgeon as gs
print(f"onnx-graphsurgeon version: {gs.__version__}")

import onnx
print(f"ONNX version: {onnx.__version__}")

# Test import functionality
import onnx.helper
assert hasattr(onnx.helper, 'get_all_tensor_dtypes'), "ONNX helper API not available"
print("✅ Installation verified successfully")
```

#### What Changed in v0.4.0

The fix replaced the deprecated `onnx.mapping.TENSOR_TYPE_TO_NP_TYPE` API with the new ONNX helper functions:

**Before (< 0.4.0):**
```python
if onnx_type != onnx.TensorProto.BFLOAT16 and onnx_type in onnx.mapping.TENSOR_TYPE_TO_NP_TYPE:
    return onnx.mapping.TENSOR_TYPE_TO_NP_TYPE[onnx_type]
```

**After (>= 0.4.0):**
```python
if (onnx_type not in numpy_unsupported_types 
    and onnx_type in onnx.helper.get_all_tensor_dtypes()):
    return onnx.helper.tensor_dtype_to_np_dtype(onnx_type)
```

### Related Issues

- GitHub Issue #4611: ModuleNotFoundError: No module named 'onnx.mapping'
- ONNX Issue #6267: DLL initialization issue on Windows with ONNX > 1.16.1

### Additional Resources

- [ONNX GraphSurgeon README](./README.md)
- [ONNX GraphSurgeon CHANGELOG](./CHANGELOG.md)
- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [ONNX Python API Overview](https://github.com/onnx/onnx/blob/main/docs/PythonAPIOverview.md)

### Getting Help

If you continue to experience issues:

1. Check the [CHANGELOG](./CHANGELOG.md) for known issues and fixes
2. Verify your environment setup and package versions
3. Open an issue on the [TensorRT GitHub repository](https://github.com/NVIDIA/TensorRT/issues)
4. Include the following information:
   - `onnx-graphsurgeon` version (`python -c "import onnx_graphsurgeon as gs; print(gs.__version__)"`)
   - ONNX version (`python -c "import onnx; print(onnx.__version__)"`)
   - Python version (`python --version`)
   - Full error traceback
   - Minimal reproducible example
