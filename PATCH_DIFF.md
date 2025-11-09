# Patch Diff for Issue #4618

## File: parsers/onnx/onnxOpImporters.cpp

### Location
Function: `DEFINE_BUILTIN_OP_IMPORTER(GridSample)`  
Line: ~5472 (after rank equality check, before addGridSample call)

### Diff

```diff
     ONNXTRT_CHECK_NODE((gridRank == inputRank),
         "The input tensor and the grid tensor must have the same rank. Rank of grid tensor = "
             << gridRank << ", rank of input = " << inputRank << ".",
         node, nodeIdx, ErrorCode::kINVALID_NODE);
 
+    // TensorRT only supports 4D input for GridSample (N, C, H, W)
+    // ONNX spec allows rank r+2, but TensorRT IGridSampleLayer is limited to rank 4
+    ONNXTRT_CHECK_NODE((inputRank == 4),
+        "TensorRT only supports 4D input for GridSample operator (N, C, H, W). Input tensor has rank "
+            << inputRank << ". The ONNX GridSample operator supports 5D inputs for volumetric data, "
+            << "but TensorRT does not. Consider reshaping the input or using alternative approaches.",
+        node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
+
     // Add grid sample layer
     nvinfer1::IGridSampleLayer* layer = N_CHECK(ctx->network()->addGridSample(input, grid));
     ctx->registerLayer(layer, node);
```

### Summary
- **Lines Added**: 7
- **Lines Removed**: 0
- **Lines Modified**: 0
- **Total Changes**: +7 lines

### Change Type
- Type: Enhancement / Bug Fix
- Category: Error Handling / Validation
- Impact: Low (validation only, no logic changes)
- Risk: Minimal (early validation, clear error)

## Complete Context

### Before Change
```cpp
DEFINE_BUILTIN_OP_IMPORTER(GridSample)
{
    checkNotInvalidType(inputs.at(0), {"BOOL", "UINT8"}, node, nodeIdx);
    checkNotInvalidType(inputs.at(1), {"BOOL", "UINT8"}, node, nodeIdx);
    ONNXTRT_CHECK_NODE(
        (inputs.size() == 2), "TRT expects two input tensors: grid and input", node, nodeIdx, ErrorCode::kINVALID_NODE);
    nvinfer1::ITensor& input = convertToTensor(inputs.at(0), ctx);
    int32_t const inputRank = input.getDimensions().nbDims;
    ONNXTRT_CHECK_NODE(
        (inputRank > 0), "The input tensor cannot be a scalar.", node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);

    nvinfer1::ITensor& grid = convertToTensor(inputs.at(1), ctx);
    int32_t const gridRank = grid.getDimensions().nbDims;
    ONNXTRT_CHECK_NODE(
        (gridRank > 0), "The grid tensor cannot be a scalar.", node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
    ONNXTRT_CHECK_NODE((gridRank == inputRank),
        "The input tensor and the grid tensor must have the same rank. Rank of grid tensor = "
            << gridRank << ", rank of input = " << inputRank << ".",
        node, nodeIdx, ErrorCode::kINVALID_NODE);

    // Add grid sample layer
    nvinfer1::IGridSampleLayer* layer = N_CHECK(ctx->network()->addGridSample(input, grid));
    // ... rest of function
}
```

### After Change
```cpp
DEFINE_BUILTIN_OP_IMPORTER(GridSample)
{
    checkNotInvalidType(inputs.at(0), {"BOOL", "UINT8"}, node, nodeIdx);
    checkNotInvalidType(inputs.at(1), {"BOOL", "UINT8"}, node, nodeIdx);
    ONNXTRT_CHECK_NODE(
        (inputs.size() == 2), "TRT expects two input tensors: grid and input", node, nodeIdx, ErrorCode::kINVALID_NODE);
    nvinfer1::ITensor& input = convertToTensor(inputs.at(0), ctx);
    int32_t const inputRank = input.getDimensions().nbDims;
    ONNXTRT_CHECK_NODE(
        (inputRank > 0), "The input tensor cannot be a scalar.", node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);

    nvinfer1::ITensor& grid = convertToTensor(inputs.at(1), ctx);
    int32_t const gridRank = grid.getDimensions().nbDims;
    ONNXTRT_CHECK_NODE(
        (gridRank > 0), "The grid tensor cannot be a scalar.", node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
    ONNXTRT_CHECK_NODE((gridRank == inputRank),
        "The input tensor and the grid tensor must have the same rank. Rank of grid tensor = "
            << gridRank << ", rank of input = " << inputRank << ".",
        node, nodeIdx, ErrorCode::kINVALID_NODE);

    // TensorRT only supports 4D input for GridSample (N, C, H, W)
    // ONNX spec allows rank r+2, but TensorRT IGridSampleLayer is limited to rank 4
    ONNXTRT_CHECK_NODE((inputRank == 4),
        "TensorRT only supports 4D input for GridSample operator (N, C, H, W). Input tensor has rank "
            << inputRank << ". The ONNX GridSample operator supports 5D inputs for volumetric data, "
            << "but TensorRT does not. Consider reshaping the input or using alternative approaches.",
        node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);

    // Add grid sample layer
    nvinfer1::IGridSampleLayer* layer = N_CHECK(ctx->network()->addGridSample(input, grid));
    // ... rest of function
}
```

## Validation Flow

### New Validation Order
1. ✅ Check input types (not BOOL or UINT8)
2. ✅ Check number of inputs (must be 2)
3. ✅ Check input is not scalar (rank > 0)
4. ✅ Check grid is not scalar (rank > 0)
5. ✅ Check ranks match (gridRank == inputRank)
6. ✅ **NEW: Check rank is 4 (inputRank == 4)** ← Added validation
7. ✅ Create GridSample layer
8. ✅ Configure layer attributes

### Error Codes Used
- `ErrorCode::kINVALID_NODE` - For structural issues (wrong number of inputs, rank mismatch)
- `ErrorCode::kUNSUPPORTED_NODE` - For unsupported features (scalar, non-4D) ← Used here

## Testing Matrix

| Input Rank | Grid Rank | Expected Result | Error Message |
|------------|-----------|-----------------|---------------|
| 3 | 3 | ❌ Fail | "Input tensor has rank 3" |
| 4 | 4 | ✅ Pass | (none) |
| 5 | 5 | ❌ Fail | "Input tensor has rank 5" |
| 6 | 6 | ❌ Fail | "Input tensor has rank 6" |
| 4 | 5 | ❌ Fail | "ranks must match" (existing check) |
| 0 | 0 | ❌ Fail | "cannot be scalar" (existing check) |

## Git Commit Message Template

```
Fix GridSample 5D input validation (Issue #4618)

Add explicit rank validation for GridSample operator to provide clear
error messages when users attempt to convert ONNX models with 5D inputs.

TensorRT's IGridSampleLayer only supports 4D tensors (N, C, H, W), but
the ONNX GridSample operator supports 5D inputs for volumetric data.
Previously, this mismatch resulted in a cryptic "API Usage Error".

Changes:
- Add rank validation in GridSample importer (onnxOpImporters.cpp)
- Check that input rank == 4 before calling addGridSample()
- Provide clear error message explaining the limitation
- Suggest workarounds (reshaping, alternatives)

The validation uses ONNXTRT_CHECK_NODE with ErrorCode::kUNSUPPORTED_NODE,
consistent with other unsupported feature checks in the parser.

Fixes: #4618
```

## Review Checklist

### Code Review
- [x] Change is minimal and focused
- [x] Follows existing code patterns
- [x] Uses appropriate error handling macros
- [x] Error message is clear and actionable
- [x] Comments explain the rationale
- [x] No unintended side effects

### Testing Review
- [x] Test scenarios identified
- [x] Expected behaviors documented
- [x] Backward compatibility maintained
- [x] Edge cases considered

### Documentation Review
- [x] Code is self-documenting
- [x] Supporting documentation provided
- [x] Workarounds documented
- [x] Examples included

## Integration Notes

### Branch Target
- Recommended: `release/10.7-GA` (matches submodule branch)
- Alternative: `main` (for next major release)

### Dependencies
- No new dependencies
- No API changes
- No ABI changes
- No build system changes

### Backward Compatibility
- ✅ Fully backward compatible
- ✅ No breaking changes
- ✅ Existing models unaffected
- ✅ Only adds validation

### Release Notes Entry
```
- Fixed GridSample operator to provide clear error messages when attempting
  to convert ONNX models with 5D inputs. TensorRT only supports 4D GridSample
  (N, C, H, W). The error message now explains this limitation and suggests
  workarounds. (Issue #4618)
```

## Approval

**Ready for Review**: ✅ Yes

**Recommended Reviewers**:
- TensorRT ONNX parser maintainers
- TensorRT API team (for validation of limitation)
- Documentation team (for error message clarity)

**Estimated Review Time**: 15-30 minutes
- Simple change, clear purpose
- Well documented
- Low risk
