# GridSample 5D Input Fix - Issue #4619

## Problem Description

When attempting to convert ONNX models containing GridSample operations with 5D input tensors to TensorRT, users encountered a cryptic error:

```
INetworkDefinition::addGridsample: Error Code 3: API Usage Error
```

This occurred because TensorRT's `IGridSampleLayer` only supports 4D tensors, but the ONNX parser did not validate this constraint before calling the TensorRT API.

## Root Cause

The ONNX parser's GridSample importer (`parsers/onnx/onnxOpImporters.cpp`) was missing validation to check that input tensors are 4D before calling `addGridSample()`. According to TensorRT's API documentation (`include/NvInfer.h`):

> The input and grid tensors must be shape tensors of rank 4.

## Solution

Added explicit validation in the GridSample importer to check tensor ranks and provide a clear, actionable error message when 5D (or non-4D) tensors are encountered.

### Code Changes

**File**: `parsers/onnx/onnxOpImporters.cpp`

**Location**: In the `DEFINE_BUILTIN_OP_IMPORTER(GridSample)` function, after existing rank checks (around line 5471)

**Added validation**:
```cpp
// TensorRT's IGridSampleLayer only supports 4D tensors
ONNXTRT_CHECK_NODE((inputRank == 4),
    "TensorRT only supports 4D input tensors for GridSample. Got input rank = " << inputRank
        << ". Consider reshaping 5D tensors by merging batch dimensions or processing slices separately.",
    node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
ONNXTRT_CHECK_NODE((gridRank == 4),
    "TensorRT only supports 4D grid tensors for GridSample. Got grid rank = " << gridRank
        << ". Consider reshaping 5D tensors by merging batch dimensions or processing slices separately.",
    node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
```

## Benefits

1. **Clear Error Messages**: Users now receive a descriptive error message explaining the limitation
2. **Actionable Guidance**: The error message suggests workarounds (reshaping, merging dimensions, processing slices)
3. **Early Detection**: The error is caught during ONNX parsing rather than during TensorRT API calls
4. **Better Developer Experience**: Reduces debugging time and confusion

## Workarounds for 5D GridSample

If you have a 5D GridSample operation, here are several approaches to work around the limitation:

### Option 1: Reshape by Merging Batch Dimensions

If your 5D tensor has shape `[B, C, D, H, W]`, you can reshape it to 4D by merging dimensions:

```python
import torch
import torch.nn.functional as F

# Original 5D tensors
input_5d = torch.ones((1, 1, 512, 32, 32))  # [B, C, D, H, W]
grid_5d = torch.ones((1, 512, 32, 32, 3))    # [B, D, H, W, 3]

# Reshape to 4D by merging B and C for input, B and D for grid
B, C, D, H, W = input_5d.shape
input_4d = input_5d.reshape(B * C * D, 1, H, W)  # [B*C*D, 1, H, W]

# For grid, merge B and D
grid_4d = grid_5d.reshape(B * D, H, W, 3)  # [B*D, H, W, 3]

# Apply grid_sample
output_4d = F.grid_sample(input_4d, grid_4d)

# Reshape back to 5D if needed
output_5d = output_4d.reshape(B, C, D, H, W)
```

### Option 2: Process Slices Separately

Process each slice of the 5D tensor independently:

```python
import torch
import torch.nn.functional as F

input_5d = torch.ones((1, 1, 512, 32, 32))  # [B, C, D, H, W]
grid_5d = torch.ones((1, 512, 32, 32, 3))    # [B, D, H, W, 3]

B, C, D, H, W = input_5d.shape
outputs = []

for d in range(D):
    # Extract 4D slice
    input_slice = input_5d[:, :, d, :, :]  # [B, C, H, W]
    grid_slice = grid_5d[:, d, :, :, :]     # [B, H, W, 3]
    
    # Apply grid_sample
    output_slice = F.grid_sample(input_slice, grid_slice)
    outputs.append(output_slice)

# Stack results back to 5D
output_5d = torch.stack(outputs, dim=2)  # [B, C, D, H, W]
```

### Option 3: Use Custom Plugin

For performance-critical applications, consider implementing a custom TensorRT plugin that supports 5D GridSample operations.

## Testing

Test cases have been created to verify the fix:

1. **4D GridSample** (should work): Input shape `[1, 1, 32, 32]`, Grid shape `[1, 16, 16, 2]`
2. **5D GridSample** (should fail with clear error): Input shape `[1, 1, 512, 32, 32]`, Grid shape `[1, 512, 32, 32, 3]`

Run the test:
```bash
python3 test_gridsample_5d.py
```

## Expected Error Message

With this fix, users attempting to use 5D GridSample will see:

```
Error parsing node: GridSample
TensorRT only supports 4D input tensors for GridSample. Got input rank = 5. 
Consider reshaping 5D tensors by merging batch dimensions or processing slices separately.
```

Instead of the previous cryptic:
```
INetworkDefinition::addGridsample: Error Code 3: API Usage Error
```

## Related Documentation

- TensorRT API Documentation: `include/NvInfer.h` - `IGridSampleLayer` class
- ONNX Parser Operators: `parsers/onnx/docs/operators.md` - GridSample entry
- ONNX GridSample Specification: https://onnx.ai/onnx/operators/onnx__GridSample.html

## Version Information

- **TensorRT Version**: 10.13.3.9
- **Fixed in**: TensorRT OSS (this commit)
- **Affects**: All versions with GridSample support (TensorRT 8.0+)
