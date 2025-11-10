# Fix for GitHub Issue #3456: Dynamic Shapes Myelin Error

## Overview

This directory contains example code and documentation for fixing the TensorRT error:

```
[runner.cpp::executeMyelinGraph::715] Error Code 1: Myelin 
([myelinGraphExecute] Called without resolved dynamic shapes.)
```

## Files

1. **ISSUE_3456_SOLUTION.md** - Comprehensive solution documentation
2. **dynamic_shapes_fix_example.cpp** - Code examples showing incorrect vs correct implementations
3. **test_dynamic_shapes_fix.cpp** - Test suite for validating the fix

## Quick Fix Summary

The error occurs when `executeV2()` is called without all dynamic input shapes being properly specified. To fix:

### 1. Use Modern API

Replace deprecated `setBindingDimensions()` with `setInputShape()`:

```cpp
// OLD (Deprecated)
context->setBindingDimensions(index, dims);

// NEW (Correct)
context->setInputShape(tensorName, dims);
```

### 2. Validate Before Execution

Always check that all input dimensions are specified:

```cpp
if (!context->allInputDimensionsSpecified()) {
    std::cerr << "Error: Not all input dimensions specified!" << std::endl;
    return false;
}
```

### 3. Handle Shape Tensors

Check if tensors are shape tensors and handle them appropriately:

```cpp
if (engine->isShapeInferenceIO(tensorName)) {
    // Use setTensorAddress() for shape tensors
    context->setTensorAddress(tensorName, shapeData);
} else {
    // Use setInputShape() for regular dynamic tensors
    context->setInputShape(tensorName, dims);
}
```

## Complete Example

```cpp
bool runInference(ICudaEngine* engine, IExecutionContext* context, 
                  BufferManager& buffers, int numKeypoints0, int numKeypoints1) {
    
    // 1. Set input shapes
    if (!context->setInputShape("keypoints_0", Dims3(1, numKeypoints0, 2)) ||
        !context->setInputShape("keypoints_1", Dims3(1, numKeypoints1, 2)) ||
        !context->setInputShape("descriptors_0", Dims3(1, numKeypoints0, 256)) ||
        !context->setInputShape("descriptors_1", Dims3(1, numKeypoints1, 256))) {
        std::cerr << "Failed to set input shapes" << std::endl;
        return false;
    }
    
    // 2. CRITICAL: Validate all dimensions are specified
    if (!context->allInputDimensionsSpecified()) {
        std::cerr << "Not all input dimensions specified!" << std::endl;
        return false;
    }
    
    // 3. Copy data and execute
    buffers.copyInputToDevice();
    bool status = context->executeV2(buffers.getDeviceBindings());
    
    if (!status) {
        std::cerr << "Inference failed!" << std::endl;
        return false;
    }
    
    return true;
}
```

## Debugging Tips

If you still encounter the error after implementing the fix:

### 1. Print All Tensor Information

```cpp
for (int i = 0; i < engine->getNbIOTensors(); i++) {
    const char* name = engine->getIOTensorName(i);
    auto mode = engine->getTensorIOMode(name);
    auto dims = context->getTensorShape(name);
    bool isShapeTensor = engine->isShapeInferenceIO(name);
    
    std::cout << "Tensor: " << name << std::endl;
    std::cout << "  Mode: " << (mode == TensorIOMode::kINPUT ? "INPUT" : "OUTPUT") << std::endl;
    std::cout << "  Shape: " << dims << std::endl;
    std::cout << "  Is Shape Tensor: " << (isShapeTensor ? "YES" : "NO") << std::endl;
}
```

### 2. Check for Unresolved Dimensions

Look for dimensions with value `-1` or `0` in output tensors - this indicates missing input specifications.

### 3. Verify Optimization Profiles

If using multiple optimization profiles, ensure you've selected the correct one:

```cpp
context->setOptimizationProfileAsync(profileIndex, stream);
```

## Common Mistakes

1. **Not checking `allInputDimensionsSpecified()`** - This is the most common cause of the error
2. **Using deprecated API** - `setBindingDimensions()` is deprecated, use `setInputShape()`
3. **Forgetting shape tensors** - Shape tensors need `setTensorAddress()`, not `setInputShape()`
4. **Not checking return values** - Always check if `setInputShape()` returns `true`
5. **Setting shapes after copying data** - Set shapes before copying input data to device

## Testing Your Fix

1. Compile the test program:
   ```bash
   g++ -o test_fix test_dynamic_shapes_fix.cpp -I/path/to/tensorrt/include -L/path/to/tensorrt/lib -lnvinfer -lcudart
   ```

2. Run with your engine:
   ```bash
   ./test_fix your_engine.trt
   ```

3. Verify all checks pass before running actual inference

## References

- TensorRT Documentation: [Dynamic Shapes](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#work_dynamic_shapes)
- Sample Code: `samples/sampleDynamicReshape/sampleDynamicReshape.cpp`
- Sample Code: `demo/BERT/infer_c/bert_infer.h`
- API Reference: `include/NvInferRuntime.h`

## Support

For additional help:
- TensorRT Forums: https://devtalk.nvidia.com/default/board/304/tensorrt/
- GitHub Issues: https://github.com/NVIDIA/TensorRT/issues
- Documentation: https://docs.nvidia.com/deeplearning/tensorrt/

## Version Information

This fix applies to:
- TensorRT 8.6.1 and later
- CUDA 11.8 and later
- All GPU architectures supporting TensorRT

The deprecated `setBindingDimensions()` API should be replaced with `setInputShape()` in all new code.
