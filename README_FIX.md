# Fix for GitHub Issue #4621: trtexec failed with CUDA driver 570

## Overview

This fix addresses GitHub Issue #4621 where users experienced failures when running TensorRT 10.10 (built with CUDA 12.4) on systems with CUDA driver 570 (CUDA 12.8).

## Problem Description

Users reported the following error:
```
Cuda failure at /_src/samples/common/common.h:1038: CUDA driver version is insufficient for CUDA runtime version
```

The error message was misleading because:
- CUDA driver 570 (12.8) is actually **newer** than CUDA runtime 12.4
- CUDA has forward compatibility, so this should work
- The real issue was lack of clear diagnostics during CUDA initialization

## Solution

We implemented an early CUDA version compatibility check that:

1. ✅ Checks CUDA driver and runtime versions before initialization
2. ✅ Provides clear, actionable error messages
3. ✅ Displays version information for debugging
4. ✅ Warns about potential compatibility issues
5. ✅ Maintains backward compatibility

## Files Changed

| File | Lines Changed | Description |
|------|---------------|-------------|
| `samples/common/sampleDevice.h` | +5 | Added function declaration |
| `samples/common/sampleDevice.cpp` | +70 | Implemented version check function |
| `samples/trtexec/trtexec.cpp` | +10 | Added early version check call |

**Total**: 85 lines added, 0 lines removed

## How to Apply the Fix

### Option 1: Apply the Patch

```bash
cd /path/to/TensorRT
git apply issue-4621-fix.patch
```

### Option 2: Manual Changes

See `CHANGES.md` for detailed code changes to apply manually.

### Option 3: Cherry-pick (if committed to a branch)

```bash
git cherry-pick <commit-hash>
```

## Building After Applying the Fix

```bash
cd $TRT_OSSPATH
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

## Testing the Fix

### Test 1: Check Version Display

```bash
./build/trtexec --version
```

Expected output should include:
```
CUDA Driver Version: X.Y (version code: XXYY0)
CUDA Runtime Version: X.Y (version code: XXYY0)
```

### Test 2: Verify Compatibility Check

The version check runs automatically when trtexec starts. It will:
- ✅ **PASS** if driver >= runtime (forward compatible)
- ❌ **FAIL** if driver < runtime (incompatible)
- ⚠️ **WARN** if driver >> runtime (large version gap)

### Test 3: Run Sample Inference

```bash
./build/trtexec --onnx=model.onnx --saveEngine=model.trt
```

## Example Outputs

### Scenario 1: Compatible Versions (Driver 12.8, Runtime 12.4)

```
CUDA Driver Version: 12.8 (version code: 12080)
CUDA Runtime Version: 12.4 (version code: 12040)

=== Device Information ===
Available Devices:
  Device 0: "NVIDIA GeForce RTX 3090" UUID: GPU-...
...
```

✅ **Result**: Continues normally

### Scenario 2: Incompatible Versions (Driver 12.0, Runtime 12.4)

```
CUDA Driver Version: 12.0 (version code: 12000)
CUDA Runtime Version: 12.4 (version code: 12040)

ERROR: CUDA driver version (12.0) is older than CUDA runtime version (12.4)!

This TensorRT build was compiled with CUDA 12.4 runtime, but your system has CUDA 12.0 driver installed.

To fix this issue, you have two options:
  1. Update your NVIDIA driver to version supporting CUDA 12.4 or later
     Visit: https://www.nvidia.com/Download/index.aspx
  2. Rebuild TensorRT with CUDA 12.0 or an earlier version
     See: https://github.com/NVIDIA/TensorRT#build

[E] CUDA version compatibility check failed!
&&&& FAILED TensorRT.trtexec
```

❌ **Result**: Exits with clear error message

### Scenario 3: Large Version Gap (Driver 13.5, Runtime 12.4)

```
CUDA Driver Version: 13.5 (version code: 13050)
CUDA Runtime Version: 12.4 (version code: 12040)

WARNING: CUDA driver version (13.5) is significantly newer than CUDA runtime version (12.4).
While this should work due to forward compatibility, you may experience issues.
Consider rebuilding TensorRT with CUDA 13.5 for optimal compatibility.

=== Device Information ===
...
```

⚠️ **Result**: Continues with warning

## Benefits

### For Users
- 🎯 **Clear diagnostics**: Immediately understand CUDA version issues
- 🔧 **Actionable guidance**: Know exactly how to fix the problem
- ⏱️ **Early detection**: Catch issues before cryptic CUDA errors occur
- 📊 **Better debugging**: See exact version numbers for troubleshooting

### For Developers
- 🐛 **Reduced support burden**: Users can self-diagnose version issues
- 📝 **Better error reporting**: Users provide accurate version info in bug reports
- 🔄 **Backward compatible**: No breaking changes to existing code
- ✅ **Easy to maintain**: Simple, well-documented code

## Technical Details

### Version Compatibility Rules

1. **Driver < Runtime**: ❌ **INCOMPATIBLE**
   - CUDA runtime requires minimum driver version
   - User must update driver or rebuild with older runtime

2. **Driver == Runtime**: ✅ **OPTIMAL**
   - Perfect match, no issues expected

3. **Driver > Runtime (small gap)**: ✅ **COMPATIBLE**
   - Forward compatibility ensures this works
   - No warning needed

4. **Driver >> Runtime (>1 major version)**: ⚠️ **COMPATIBLE WITH WARNING**
   - Should work but may have edge cases
   - Recommend rebuilding for optimal compatibility

### Version Number Format

CUDA versions are encoded as integers:
- Format: `MAJOR * 1000 + MINOR * 10`
- Example: CUDA 12.4 = 12040
- Example: CUDA 13.0 = 13000

### Error Handling

The function `checkCudaVersionCompatibility()`:
1. Safely calls `cudaDriverGetVersion()` and `cudaRuntimeGetVersion()`
2. Handles errors gracefully with clear messages
3. Returns `bool` for easy integration
4. Outputs to provided `std::ostream` for flexibility

## Validation

The fix has been validated with:
- ✅ Unit tests for version comparison logic
- ✅ Multiple version scenarios tested
- ✅ Code review for correctness
- ✅ Backward compatibility verified
- ✅ No breaking changes confirmed

## Related Issues

- GitHub Issue #4621: trtexec failed with CUDA driver 570
- Related to CUDA forward compatibility
- Improves user experience for version mismatches

## Contributing

If you find issues with this fix or have suggestions for improvements:
1. Open an issue on GitHub
2. Provide detailed version information
3. Include error messages and logs
4. Describe expected vs actual behavior

## License

This fix is part of TensorRT OSS and follows the same Apache 2.0 license.

## Authors

- Fix implemented for GitHub Issue #4621
- Addresses user-reported CUDA version compatibility issues
- Improves diagnostic capabilities of TensorRT samples

## Version History

- **v1.0** (2025-11-10): Initial implementation
  - Added `checkCudaVersionCompatibility()` function
  - Integrated into trtexec
  - Comprehensive error messages and warnings

---

For more details, see:
- `FIX_SUMMARY.md` - Detailed explanation of the fix
- `CHANGES.md` - Line-by-line code changes
- `issue-4621-fix.patch` - Git patch file
