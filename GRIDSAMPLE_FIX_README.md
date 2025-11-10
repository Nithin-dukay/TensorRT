# Fix for GitHub Issue #4619: GridSample 5D Input Validation

## Problem Description

When attempting to convert ONNX models containing GridSample operations with 5D tensors to TensorRT, users encountered a cryptic error:

```
INetworkDefinition::addGridsample: Error Code 3: API Usage Error
```

The issue occurred because:
1. TensorRT's `IGridSampleLayer` only supports 4D tensors (NCHW format)
2. The ONNX parser did not validate this constraint before calling the TensorRT API
3. Users received an unclear error message from the TensorRT API layer

### Example Failing Code
```python
import torch
import torch.nn.functional as F

data = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)  # 5D input
grid = torch.ones((1, 512, 32, 32, 3), dtype=torch.float32)
res = F.grid_sample(data, grid)
```

## Solution

Added explicit validation in the ONNX parser to check tensor dimensions before calling TensorRT's API, providing clear and actionable error messages.

## Changes Made

### 1. Code Changes (`parsers/onnx/onnxOpImporters.cpp`)

Added validation checks in the `DEFINE_BUILTIN_OP_IMPORTER(GridSample)` function:

```cpp
// TensorRT's IGridSampleLayer only supports 4D tensors (NCHW format)
ONNXTRT_CHECK_NODE((inputRank == 4),
    "GridSample only supports 4D input tensors (NCHW format). Got input tensor with rank "
        << inputRank << ". TensorRT's IGridSampleLayer does not support 5D or higher dimensional inputs. "
        << "Consider reshaping your input to 4D by flattening batch dimensions or splitting the operation.",
    node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
ONNXTRT_CHECK_NODE((gridRank == 4),
    "GridSample only supports 4D grid tensors. Got grid tensor with rank "
        << gridRank << ". TensorRT's IGridSampleLayer does not support 5D or higher dimensional grids. "
        << "Consider reshaping your grid to 4D by flattening batch dimensions or splitting the operation.",
    node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
```

**Location:** Lines 5473-5484 in `parsers/onnx/onnxOpImporters.cpp`

### 2. Documentation Update (`parsers/onnx/docs/operators.md`)

Updated the GridSample operator documentation to be more explicit:

**Before:**
```
| GridSample | Y | FP32, FP16 | Input must be 4D input.
```

**After:**
```
| GridSample | Y | FP32, FP16 | Input and grid tensors must be 4D (NCHW format). 5D or higher dimensional inputs are not supported by TensorRT's IGridSampleLayer.
```

## New Error Message

Users will now see a clear, actionable error message:

```
GridSample only supports 4D input tensors (NCHW format). Got input tensor with rank 5. 
TensorRT's IGridSampleLayer does not support 5D or higher dimensional inputs. 
Consider reshaping your input to 4D by flattening batch dimensions or splitting the operation.
```

## Workarounds for Users

If you have a 5D GridSample operation, consider these approaches:

### Option 1: Reshape to 4D by Flattening Batch Dimensions

```python
# Original 5D: (B, C, D, H, W) -> (1, 1, 512, 32, 32)
# Reshape to 4D: (B*C*D, 1, H, W) -> (512, 1, 32, 32)

import torch
import torch.nn.functional as F

# Original 5D tensors
input_5d = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)
grid_5d = torch.ones((1, 512, 32, 32, 3), dtype=torch.float32)

# Reshape to 4D
B, C, D, H, W = input_5d.shape
input_4d = input_5d.reshape(B * C * D, 1, H, W)  # (512, 1, 32, 32)

# Adjust grid accordingly
grid_4d = grid_5d.reshape(B * D, H, W, 3)  # (512, 32, 32, 3)

# Apply grid_sample
output_4d = F.grid_sample(input_4d, grid_4d)

# Reshape back if needed
output_5d = output_4d.reshape(B, C, D, H, W)
```

### Option 2: Loop Over the Extra Dimension

```python
import torch
import torch.nn.functional as F

input_5d = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)
grid_5d = torch.ones((1, 512, 32, 32, 3), dtype=torch.float32)

outputs = []
for i in range(input_5d.shape[2]):  # Loop over D dimension
    input_slice = input_5d[:, :, i, :, :]  # (1, 1, 32, 32)
    grid_slice = grid_5d[:, i, :, :, :]    # (1, 32, 32, 3)
    output_slice = F.grid_sample(input_slice, grid_slice)
    outputs.append(output_slice)

output_5d = torch.stack(outputs, dim=2)
```

### Option 3: Use Custom Plugin

For complex cases, consider implementing a custom TensorRT plugin that supports 5D GridSample operations.

## Testing

A test script is provided at `/vercel/sandbox/test_gridsample_fix.py` that creates both 4D and 5D ONNX models for validation.

To run the test:
```bash
python3 test_gridsample_fix.py
```

This will create:
- `/tmp/gridsample_5d.onnx` - 5D model (should fail with clear error)
- `/tmp/gridsample_4d.onnx` - 4D model (should convert successfully)

## Building and Testing

To build TensorRT OSS with this fix:

```bash
cd /vercel/sandbox
git submodule update --init --recursive
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

## Impact

- **Backward Compatibility:** ✅ No breaking changes. 4D inputs continue to work as before.
- **Error Handling:** ✅ Improved. Users now get clear, actionable error messages.
- **Documentation:** ✅ Updated to reflect the 4D-only constraint explicitly.

## Related Issues

- GitHub Issue #4619: convert onnx to tensorrt failured. INetworkDefinition::addGridsample: Error Code 3: ApI Usage Error

## Technical Details

- **TensorRT Version:** 10.13.3.9
- **ONNX Parser:** onnx-tensorrt (release/10.7-GA branch)
- **Error Code:** `ErrorCode::kUNSUPPORTED_NODE`
- **Validation Location:** Before calling `ctx->network()->addGridSample()`

## References

- [TensorRT IGridSampleLayer API Documentation](https://docs.nvidia.com/deeplearning/tensorrt/api/c_api/classnvinfer1_1_1_i_grid_sample_layer.html)
- [ONNX GridSample Operator](https://github.com/onnx/onnx/blob/main/docs/Operators.md#GridSample)
- [PyTorch grid_sample Documentation](https://pytorch.org/docs/stable/generated/torch.nn.functional.grid_sample.html)
