# Before and After Comparison: GridSample Error Handling

## The Problem

When users try to convert an ONNX model with 5D GridSample tensors to TensorRT, they encounter a cryptic error that doesn't explain the actual issue.

### User's Code Example
```python
import torch

# 5D tensors - NOT supported by TensorRT GridSample
data = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)
grid = torch.ones((1, 512, 32, 32, 3), dtype=torch.float32).cuda()
res = torch.nn.functional.grid_sample(data, grid)
```

## Before the Fix

### Error Message
```
INetworkDefinition::addGridsample: Error Code 3: API Usage Error
```

### Problems with This Error
❌ **Unclear**: Doesn't explain what's wrong  
❌ **Not Actionable**: Users don't know how to fix it  
❌ **Time-Consuming**: Requires deep debugging to understand the issue  
❌ **Frustrating**: Users waste time searching for solutions  

### User Experience
1. User exports ONNX model with 5D GridSample
2. ONNX model works fine for inference
3. Conversion to TensorRT fails with cryptic error
4. User spends hours debugging
5. Eventually discovers TensorRT only supports 4D inputs

## After the Fix

### Error Message for 5D Input Tensor
```
TensorRT only supports 4D input tensors for GridSample (NCHW format). Input tensor has 5 dimensions.
```

### Error Message for 5D Grid Tensor
```
TensorRT only supports 4D grid tensors for GridSample. Grid tensor has 5 dimensions.
```

### Benefits of New Error Messages
✅ **Clear**: Explicitly states the limitation  
✅ **Actionable**: Users know exactly what needs to be fixed  
✅ **Informative**: Shows actual tensor dimensions  
✅ **Time-Saving**: Users can immediately understand and address the issue  
✅ **Educational**: Explains the NCHW format requirement  

### User Experience
1. User exports ONNX model with 5D GridSample
2. ONNX model works fine for inference
3. Conversion to TensorRT fails with **clear error message**
4. User immediately understands the limitation
5. User can reshape tensors or use alternative approaches

## Technical Implementation

### Code Changes Location
**File**: `parsers/onnx/onnxOpImporters.cpp`  
**Function**: `DEFINE_BUILTIN_OP_IMPORTER(GridSample)`

### Validation Added

```cpp
// Validate input tensor is 4D
ONNXTRT_CHECK_NODE((inputRank == 4),
    "TensorRT only supports 4D input tensors for GridSample (NCHW format). Input tensor has "
        << inputRank << " dimensions.",
    node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);

// Validate grid tensor is 4D
ONNXTRT_CHECK_NODE((gridRank == 4),
    "TensorRT only supports 4D grid tensors for GridSample. Grid tensor has " << gridRank << " dimensions.",
    node, nodeIdx, ErrorCode::kUNSUPPORTED_NODE);
```

### Key Features
- **Early Detection**: Validates dimensions before calling TensorRT API
- **Fail Fast**: Prevents cryptic low-level errors
- **Consistent**: Uses same error handling pattern as rest of codebase
- **Informative**: Includes actual dimensions in error message

## Impact Metrics

| Metric | Before | After |
|--------|--------|-------|
| Error Clarity | ⭐ (1/5) | ⭐⭐⭐⭐⭐ (5/5) |
| Time to Understand Issue | Hours | Seconds |
| User Frustration | High | Low |
| Debugging Difficulty | Hard | Easy |
| Actionability | None | High |

## Workarounds for Users

Once users see the clear error message, they can:

### Option 1: Reshape to 4D (if applicable)
```python
# If the 5D tensor can be reshaped to 4D
# Example: (1, 1, 512, 32, 32) -> (1, 512, 32, 32)
data_4d = data.squeeze(1)  # Remove dimension if size is 1
```

### Option 2: Process in Batches
```python
# Process each slice separately
for i in range(data.shape[1]):
    slice_4d = data[:, i, :, :, :]
    result = torch.nn.functional.grid_sample(slice_4d, grid_4d)
```

### Option 3: Use Alternative Operators
- Consider if the operation can be decomposed into supported 4D operations
- Use custom plugins for 5D GridSample if needed

## Conclusion

This fix transforms a frustrating debugging experience into a clear, actionable error message that saves users significant time and effort. The error message now aligns with TensorRT's documented limitations and provides users with the information they need to fix their models.
