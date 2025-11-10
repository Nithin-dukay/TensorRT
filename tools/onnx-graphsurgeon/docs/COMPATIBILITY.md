# ONNX GraphSurgeon Compatibility Guide

## Version Compatibility Matrix

### ONNX GraphSurgeon vs ONNX

| onnx-graphsurgeon | ONNX | Python | Status | Notes |
|-------------------|------|--------|--------|-------|
| 0.5.8 (current) | 1.14.0 - 1.16.1 | 3.10 - 3.13 | ✅ Supported | Current stable release |
| 0.5.0 - 0.5.7 | 1.14.0 - 1.16.1 | 3.10 - 3.13 | ✅ Supported | Stable releases |
| 0.4.0 - 0.4.1 | 1.12.0 - 1.16.1 | 3.8 - 3.11 | ✅ Supported | Uses new ONNX helper API |
| < 0.4.0 | < 1.15.0 | 3.6 - 3.10 | ⚠️ Legacy | Uses deprecated onnx.mapping API |
| < 0.4.0 | >= 1.15.0 | Any | ❌ Incompatible | onnx.mapping removed |

## Breaking Changes

### Version 0.4.0 (2023-08-16)

**Migration from deprecated ONNX API**

- **What changed**: Replaced `onnx.mapping.TENSOR_TYPE_TO_NP_TYPE` with `onnx.helper.get_all_tensor_dtypes()` and `onnx.helper.tensor_dtype_to_np_dtype()`
- **Why**: The `onnx.mapping` module was deprecated and removed in ONNX 1.15+
- **Impact**: Users with onnx-graphsurgeon < 0.4.0 cannot use ONNX >= 1.15.0
- **Migration**: Update to onnx-graphsurgeon >= 0.4.0

**Code Changes:**

```python
# Old API (< 0.4.0) - DEPRECATED
if onnx_type in onnx.mapping.TENSOR_TYPE_TO_NP_TYPE:
    return onnx.mapping.TENSOR_TYPE_TO_NP_TYPE[onnx_type]

# New API (>= 0.4.0) - CURRENT
if onnx_type in onnx.helper.get_all_tensor_dtypes():
    return onnx.helper.tensor_dtype_to_np_dtype(onnx_type)
```

## Known Issues

### Issue #4611: ModuleNotFoundError: No module named 'onnx.mapping'

**Symptoms:**
```
AttributeError: module 'onnx' has no attribute 'mapping'
```

**Affected Versions:**
- onnx-graphsurgeon < 0.4.0 with ONNX >= 1.15.0

**Resolution:**
1. Update onnx-graphsurgeon to >= 0.4.0, OR
2. Downgrade ONNX to < 1.15.0

See [TROUBLESHOOTING.md](../TROUBLESHOOTING.md) for detailed instructions.

### ONNX Issue #6267: Windows DLL Initialization

**Symptoms:**
- DLL initialization failures on Windows with ONNX > 1.16.1

**Affected Versions:**
- ONNX > 1.16.1 on Windows

**Resolution:**
- Use ONNX <= 1.16.1 (enforced in setup.py)

## Dependency Requirements

### Core Dependencies

```
numpy
onnx>=1.14.0,<=1.16.1
```

### Optional Dependencies

For development and testing:
```
pytest
onnxruntime
```

## Platform Support

| Platform | Status | Notes |
|----------|--------|-------|
| Linux x86_64 | ✅ Fully Supported | Primary development platform |
| Windows x86_64 | ✅ Fully Supported | ONNX version pinned to <= 1.16.1 |
| macOS x86_64 | ✅ Fully Supported | |
| macOS ARM64 | ✅ Fully Supported | Apple Silicon |
| Linux ARM64 | ✅ Supported | |

## Python Version Support

| Python Version | Status | Notes |
|----------------|--------|-------|
| 3.13 | ✅ Supported | Latest |
| 3.12 | ✅ Supported | |
| 3.11 | ✅ Supported | |
| 3.10 | ✅ Supported | Minimum recommended |
| 3.9 | ⚠️ Legacy | May work but not officially tested |
| 3.8 | ⚠️ Legacy | May work but not officially tested |
| < 3.8 | ❌ Unsupported | |

## Upgrading Guide

### From < 0.4.0 to >= 0.4.0

1. **Check your ONNX version:**
   ```bash
   python -c "import onnx; print(onnx.__version__)"
   ```

2. **Update onnx-graphsurgeon:**
   ```bash
   pip install --upgrade onnx-graphsurgeon --extra-index-url https://pypi.ngc.nvidia.com
   ```

3. **Verify installation:**
   ```python
   import onnx_graphsurgeon as gs
   import onnx
   print(f"onnx-graphsurgeon: {gs.__version__}")
   print(f"ONNX: {onnx.__version__}")
   ```

4. **Test your code:**
   - No API changes required for user code
   - Internal implementation changes are transparent

### From 0.4.x to 0.5.x

No breaking changes. Update normally:
```bash
pip install --upgrade onnx-graphsurgeon --extra-index-url https://pypi.ngc.nvidia.com
```

## Testing Compatibility

To test compatibility in your environment:

```python
import sys
import onnx
import onnx_graphsurgeon as gs
import numpy as np

print(f"Python: {sys.version}")
print(f"NumPy: {np.__version__}")
print(f"ONNX: {onnx.__version__}")
print(f"ONNX GraphSurgeon: {gs.__version__}")

# Test basic functionality
try:
    # Test import
    model = onnx.load("path/to/model.onnx")
    graph = gs.import_onnx(model)
    
    # Test export
    new_model = gs.export_onnx(graph)
    
    print("✅ All compatibility tests passed")
except Exception as e:
    print(f"❌ Compatibility test failed: {e}")
```

## Getting Help

If you encounter compatibility issues:

1. Check [TROUBLESHOOTING.md](../TROUBLESHOOTING.md)
2. Review [CHANGELOG.md](../CHANGELOG.md) for version-specific changes
3. Open an issue on [GitHub](https://github.com/NVIDIA/TensorRT/issues) with:
   - Python version
   - ONNX version
   - onnx-graphsurgeon version
   - Full error traceback
   - Minimal reproducible example

## References

- [ONNX Python API Documentation](https://github.com/onnx/onnx/blob/main/docs/PythonAPIOverview.md)
- [ONNX Versioning](https://github.com/onnx/onnx/blob/main/docs/Versioning.md)
- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
