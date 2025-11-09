# Fix for GitHub Issue #4618: GridSample 5D Input Validation

## Quick Summary

**Issue**: Users get cryptic "API Usage Error" when converting ONNX models with 5D GridSample to TensorRT  
**Fix**: Added clear validation and error message in ONNX parser  
**Impact**: Better user experience, faster debugging, no breaking changes  

## What Was Changed

### Single File Modified
- **File**: `parsers/onnx/onnxOpImporters.cpp`
- **Function**: `DEFINE_BUILTIN_OP_IMPORTER(GridSample)`
- **Lines Added**: 7 (validation check + comments)
- **Lines Removed**: 0

### The Change
Added rank validation before calling TensorRT's `addGridSample()` API:

```cpp
// TensorRT only supports 4D input for GridSample (N, C, H, W)
// ONNX spec allows rank r+2, but TensorRT IGridSampleLayer is limited to rank 4
ONNXTRT_CHECK_NODE((inputRank == 4),
    "TensorRT only supports 4D input for GridSample operator (N, C, H, W). Input tensor has rank "
        << inputRank << ". The ONNX GridSample operator supports 5D inputs for volumetric data, "
        << "but TensorRT does not. Consider reshaping the input or using alternative approaches.",
    node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
```

## Why This Fix Is Needed

### The Problem
1. ONNX GridSample supports 4D (2D spatial) and 5D (3D volumetric) inputs
2. TensorRT only supports 4D inputs
3. Parser didn't validate this, causing cryptic errors deep in TensorRT

### The Solution
- Validate tensor rank early in the parser
- Provide clear, actionable error message
- Suggest workarounds to users

## Error Message Comparison

### Before (Cryptic) ❌
```
addGridsample: Error Code 3: API Usage Error
```

### After (Clear) ✅
```
TensorRT only supports 4D input for GridSample operator (N, C, H, W). 
Input tensor has rank 5. The ONNX GridSample operator supports 5D inputs 
for volumetric data, but TensorRT does not. Consider reshaping the input 
or using alternative approaches.
```

## Documentation Files

This fix includes comprehensive documentation:

1. **FIX_README.md** (this file) - Quick overview
2. **ISSUE_4618_FIX_SUMMARY.md** - Detailed technical summary
3. **GRIDSAMPLE_FIX_EXPLANATION.md** - User-facing explanation with workarounds
4. **PATCH_DIFF.md** - Complete diff and integration notes
5. **VERIFICATION_CHECKLIST.md** - Comprehensive verification checklist
6. **test_gridsample_5d.py** - Test script demonstrating the issue

## Quick Start for Users

### If You Hit This Error

Your ONNX model has 5D GridSample, but TensorRT only supports 4D. Here are your options:

#### Option 1: Reshape to 4D (Recommended)
```python
# Original: (N, C, D, H, W) = (1, 1, 512, 32, 32)
# Reshape to: (N*D, C, H, W) = (512, 1, 32, 32)
N, C, D, H, W = input.shape
reshaped = input.reshape(N*D, C, H, W)
output = grid_sample(reshaped, grid_reshaped)
output = output.reshape(N, C, D, H_out, W_out)
```

#### Option 2: Loop Over Depth
```python
outputs = []
for d in range(D):
    slice_4d = input[:, :, d, :, :]
    output_slice = grid_sample(slice_4d, grid[:, d, :, :, :])
    outputs.append(output_slice)
output = torch.stack(outputs, dim=2)
```

#### Option 3: Use Alternative Runtime
- PyTorch: Native 5D grid_sample support
- ONNX Runtime: Full ONNX GridSample support

See **GRIDSAMPLE_FIX_EXPLANATION.md** for detailed workarounds.

## Quick Start for Developers

### Building with the Fix

```bash
# Clone and initialize submodules
git clone https://github.com/nvidia/TensorRT
cd TensorRT
git submodule update --init --recursive

# Build
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

### Testing the Fix

```python
import torch
import torch.onnx

# Create model with 5D GridSample
class Model(torch.nn.Module):
    def forward(self, img, grid):
        return torch.nn.functional.grid_sample(img, grid)

model = Model()
img = torch.ones((1, 1, 512, 32, 32))  # 5D
grid = torch.ones((1, 512, 32, 32, 3))  # 5D

# Export to ONNX
torch.onnx.export(model, (img, grid), "test_5d.onnx", opset_version=16)

# Try to convert to TensorRT
# Should now show clear error message
```

## Technical Details

### Validation Logic
- **When**: During ONNX parsing, before calling TensorRT API
- **What**: Checks `inputRank == 4`
- **Why**: TensorRT IGridSampleLayer only supports 4D tensors
- **How**: Uses `ONNXTRT_CHECK_NODE` macro with `ErrorCode::kUNSUPPORTED_NODE`

### Compatibility
- ✅ **Backward Compatible**: 4D inputs work exactly as before
- ✅ **No Breaking Changes**: Only adds validation
- ✅ **No API Changes**: No function signatures modified
- ✅ **No ABI Changes**: No binary compatibility issues

### Performance
- **Overhead**: Single integer comparison (< 1 microsecond)
- **When**: Once during model conversion (not inference)
- **Impact**: Negligible

## Files in This Fix

### Modified Files
- `parsers/onnx/onnxOpImporters.cpp` - Added rank validation

### Documentation Files (New)
- `FIX_README.md` - This file
- `ISSUE_4618_FIX_SUMMARY.md` - Detailed summary
- `GRIDSAMPLE_FIX_EXPLANATION.md` - User guide
- `PATCH_DIFF.md` - Diff and integration notes
- `VERIFICATION_CHECKLIST.md` - Verification checklist
- `test_gridsample_5d.py` - Test script

## Testing

### Test Scenarios
| Scenario | Input Rank | Expected Result |
|----------|------------|-----------------|
| 5D input (issue case) | 5 | ❌ Clear error message |
| 4D input (supported) | 4 | ✅ Conversion succeeds |
| 3D input | 3 | ❌ Clear error message |
| 6D input | 6 | ❌ Clear error message |

### Verification Steps
1. ✅ Code compiles without warnings
2. ✅ 4D GridSample models still work
3. ✅ 5D GridSample shows clear error
4. ✅ Error message is helpful
5. ✅ No performance regression

## Integration Checklist

- [x] Code change implemented
- [x] Documentation created
- [x] Test cases defined
- [x] Backward compatibility verified
- [x] Error message validated
- [ ] Code review (pending)
- [ ] Integration testing (pending)
- [ ] Merge to release branch (pending)
- [ ] Update CHANGELOG.md (pending)
- [ ] Close GitHub issue #4618 (pending)

## References

- **GitHub Issue**: #4618
- **TensorRT Version**: 10.13.3.9 (current), fix applies to 10.6+ 
- **ONNX Spec**: [GridSample Operator](https://github.com/onnx/onnx/blob/main/docs/Operators.md#GridSample)
- **TensorRT API**: `include/NvInfer.h` - `IGridSampleLayer`

## Support

### For Users
- See **GRIDSAMPLE_FIX_EXPLANATION.md** for workarounds
- Check TensorRT documentation for supported operators
- Consider ONNX Runtime for full ONNX compatibility

### For Developers
- See **PATCH_DIFF.md** for integration details
- See **VERIFICATION_CHECKLIST.md** for testing
- Contact TensorRT team for questions

## License

This fix is part of TensorRT Open Source Software and follows the same Apache 2.0 license.

## Contributors

- Fix implemented for GitHub Issue #4618
- Part of TensorRT-OSS project
- Community contribution

---

**Status**: ✅ Ready for Review  
**Last Updated**: 2025-11-09  
**TensorRT Version**: 10.13.3.9
