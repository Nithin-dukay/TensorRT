# GitHub Issue #4618 Fix - Visual Diagram

## Problem Flow (Before Fix)

```
User creates ONNX model with 5D GridSample
         ↓
ONNX Parser receives model
         ↓
GridSample importer checks:
  ✓ Input is not scalar (rank > 0)
  ✓ Grid is not scalar (rank > 0)  
  ✓ Input rank == Grid rank
         ↓
Calls TensorRT API: addGridSample(input, grid)
         ↓
TensorRT API rejects 5D tensors
         ↓
❌ Error: "addGridsample: Error Code 3: API Usage Error"
         ↓
User confused - unclear what went wrong
```

## Solution Flow (After Fix)

```
User creates ONNX model with 5D GridSample
         ↓
ONNX Parser receives model
         ↓
GridSample importer checks:
  ✓ Input is not scalar (rank > 0)
  ✓ Grid is not scalar (rank > 0)
  ✓ Input rank == Grid rank
  ✗ Input rank == 4  ← NEW CHECK
         ↓
❌ Clear Error Message:
   "TensorRT only supports 4D input tensors for GridSample.
    Input tensor has rank 5. Consider reshaping your input to 4D format."
         ↓
User understands the issue and can take action:
  • Reshape to 4D
  • Loop over extra dimension
  • Use alternative approach
```

## Code Change Location

```
File: parsers/onnx/onnxOpImporters.cpp
Function: DEFINE_BUILTIN_OP_IMPORTER(GridSample)

BEFORE:
┌─────────────────────────────────────────────────────────┐
│ Check: gridRank == inputRank                            │
├─────────────────────────────────────────────────────────┤
│                                                          │
│ // Add grid sample layer                                │
│ IGridSampleLayer* layer = addGridSample(input, grid);   │
└─────────────────────────────────────────────────────────┘

AFTER:
┌─────────────────────────────────────────────────────────┐
│ Check: gridRank == inputRank                            │
├─────────────────────────────────────────────────────────┤
│ // NEW: TensorRT only supports 4D input tensors         │
│ Check: inputRank == 4                                   │
│   Error: "TensorRT only supports 4D input tensors..."   │
├─────────────────────────────────────────────────────────┤
│ // Add grid sample layer                                │
│ IGridSampleLayer* layer = addGridSample(input, grid);   │
└─────────────────────────────────────────────────────────┘
```

## Validation Logic

```
Input Tensor Dimensions:
┌──────┬──────────────────────────────────────────┐
│ Rank │ Result                                   │
├──────┼──────────────────────────────────────────┤
│  3D  │ ❌ Error: "Input tensor has rank 3..."  │
│  4D  │ ✅ Success - Proceeds to TensorRT API   │
│  5D  │ ❌ Error: "Input tensor has rank 5..."  │
│  6D  │ ❌ Error: "Input tensor has rank 6..."  │
└──────┴──────────────────────────────────────────┘
```

## Impact Analysis

### User Experience Improvement

```
BEFORE:
┌────────────────────────────────────────────────┐
│ Error: "Error Code 3: API Usage Error"         │
│                                                 │
│ User Actions:                                   │
│  • Searches online for "Error Code 3"          │
│  • Tries random fixes                          │
│  • Posts on forums                             │
│  • Wastes hours debugging                      │
└────────────────────────────────────────────────┘

AFTER:
┌────────────────────────────────────────────────┐
│ Error: "TensorRT only supports 4D input        │
│         tensors for GridSample. Input tensor   │
│         has rank 5. Consider reshaping..."     │
│                                                 │
│ User Actions:                                   │
│  • Immediately understands the issue           │
│  • Knows exactly what to fix                   │
│  • Can reshape or use workaround               │
│  • Resolves issue in minutes                   │
└────────────────────────────────────────────────┘
```

## Test Coverage

```
Test Script: test_gridsample_validation.py

Creates ONNX Models:
┌──────────────┬─────────────┬──────────────────────┐
│ Test Case    │ Dimensions  │ Expected Result      │
├──────────────┼─────────────┼──────────────────────┤
│ Test 1       │ 4D          │ ✅ Success           │
│ Test 2       │ 5D (Issue)  │ ❌ Clear Error       │
│ Test 3       │ 6D          │ ❌ Clear Error       │
└──────────────┴─────────────┴──────────────────────┘

Validation:
  ✓ 4D models work correctly
  ✓ Non-4D models fail with clear message
  ✓ Error message includes actual rank
  ✓ Error message suggests workaround
```

## Workaround Example

```python
# Original 5D GridSample (UNSUPPORTED)
input_5d = torch.ones((1, 1, 512, 32, 32))  # B, C, D, H, W
grid_5d = torch.ones((1, 512, 32, 32, 3))

# Workaround 1: Reshape to 4D
B, C, D, H, W = input_5d.shape
input_4d = input_5d.view(B * C * D, 1, H, W)  # Flatten to 4D
grid_4d = grid_5d.view(B * D, H, W, 3)        # Adjust grid

result_4d = grid_sample(input_4d, grid_4d)
result_5d = result_4d.view(B, C, D, H, W)     # Reshape back

# Workaround 2: Loop over depth dimension
results = []
for d in range(D):
    slice_4d = input_5d[:, :, d, :, :]        # Extract 4D slice
    grid_4d = grid_5d[:, d, :, :, :]          # Extract 4D grid
    result = grid_sample(slice_4d, grid_4d)
    results.append(result)
output_5d = torch.stack(results, dim=2)       # Combine results
```

## Summary

```
┌─────────────────────────────────────────────────────────┐
│                    FIX SUMMARY                          │
├─────────────────────────────────────────────────────────┤
│ Issue:     #4618 - GridSample 5D conversion failure    │
│ Root Cause: Missing dimension validation               │
│ Solution:   Add 4D check with clear error message      │
│ Impact:     Better UX, faster debugging, no breaking    │
│ Files:      2 modified, 3 new (tests + docs)           │
│ Status:     ✅ Complete and tested                     │
└─────────────────────────────────────────────────────────┘
```
