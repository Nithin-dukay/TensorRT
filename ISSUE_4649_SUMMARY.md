# GitHub Issue #4649 - Summary and Solution

## Issue Title
**enqueueV3() returns false, don't know how to debug**

## Problem Description
User's TensorRT inference code is failing with `enqueueV3()` returning `false` (status: 0), indicating that the inference execution failed. The error message shows:
```
status: 0
ERROR: TensorRT inference failed
```

## Root Cause Analysis

After analyzing the provided code and comparing it with TensorRT examples in the codebase, the issue stems from **incomplete tensor address binding**:

### The Model Structure
The output shows the model has **3 IO tensors**:
```
nbBindings name: input
nbBindings name: onnx::Softmax_504
nbBindings name: output
```

This indicates:
- 1 input tensor: `input`
- 2 output tensors: `onnx::Softmax_504` and `output`

### The Bug
The original code has this logic:
```cpp
for (int i = 0; i < nbBindings; ++i) {
    auto name = mEngine->getIOTensorName(i);
    if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
        inputIndex = i;
    else if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT)
        outputIndex = i;  // BUG: This overwrites the previous output index!
}
```

**Problem**: The code only tracks ONE output index, so when it encounters the second output tensor, it overwrites the first one. This means:
- Only memory for `input` and `output` is allocated
- `onnx::Softmax_504` has NO memory allocated
- `setTensorAddress()` is NOT called for `onnx::Softmax_504`

### Why enqueueV3() Fails

According to TensorRT documentation and the codebase:
1. **ALL IO tensors must have addresses set** before calling `enqueueV3()`
2. The function `setTensorAddress()` must be called for every input and output tensor
3. If any tensor is missing its address, `enqueueV3()` will return `false`

From `include/NvInferRuntime.h`:
```cpp
//! \\brief Enqueue inference on a stream.
//!
//! \\return True if the kernels were enqueued successfully, false otherwise.
bool enqueueV3(cudaStream_t stream) noexcept
```

The function returns `false` when:
- Not all tensor addresses are set
- Input dimensions are not properly specified
- There's a shape mismatch or invalid configuration

## Solution

### Key Changes Required:

1. **Track ALL output tensors** (not just one)
2. **Allocate memory for ALL outputs**
3. **Call setTensorAddress() for ALL IO tensors**
4. **Validate with allInputDimensionsSpecified()**

### Implementation Pattern:

```cpp
// 1. Collect all input and output tensor names
std::vector<std::string> inputNames;
std::vector<std::string> outputNames;

for (int i = 0; i < nbBindings; ++i) {
    auto name = mEngine->getIOTensorName(i);
    if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
        inputNames.push_back(name);
    } else {
        outputNames.push_back(name);
    }
}

// 2. Allocate memory for ALL outputs
std::vector<void*> output_mems;
for (const auto& outputName : outputNames) {
    auto shape = context->getTensorShape(outputName.c_str());
    size_t size = getMemorySize(shape, sizeof(float));
    void* mem;
    cudaMalloc(&mem, size);
    output_mems.push_back(mem);
}

// 3. Set addresses for ALL tensors
context->setTensorAddress(inputNames[0].c_str(), input_mem);
for (size_t i = 0; i < outputNames.size(); ++i) {
    context->setTensorAddress(outputNames[i].c_str(), output_mems[i]);
}

// 4. Validate before inference
if (!context->allInputDimensionsSpecified()) {
    std::cerr << "ERROR: Not all input dimensions specified" << std::endl;
    return false;
}

// 5. Now enqueueV3() will succeed
bool status = context->enqueueV3(stream);
```

## Additional Best Practices

### 1. Error Checking
Always check return values:
```cpp
if (!context->setTensorAddress(name, ptr)) {
    std::cerr << "Failed to set tensor address for " << name << std::endl;
}
```

### 2. Dimension Validation
```cpp
if (!context->allInputDimensionsSpecified()) {
    std::cerr << "Not all input dimensions specified" << std::endl;
    return false;
}
```

### 3. Shape Inference for Debugging
```cpp
if (!status) {
    std::vector<const char*> tensorNames;
    for (int i = 0; i < nbBindings; ++i) {
        tensorNames.push_back(mEngine->getIOTensorName(i));
    }
    int32_t result = context->inferShapes(tensorNames.size(), tensorNames.data());
    if (result < 0) {
        std::cerr << "inferShapes failed: " << result << std::endl;
    }
}
```

### 4. Memory Management
Ensure proper cleanup on all error paths:
```cpp
// On error, free all allocated memory
cudaFree(input_mem);
for (auto mem : output_mems) {
    cudaFree(mem);
}
cudaStreamDestroy(stream);
```

## Testing the Fix

After applying the fix, you should see:
```
Total IO Tensors: 3
Tensor 0: input [INPUT]
Tensor 1: onnx::Softmax_504 [OUTPUT]
Tensor 2: output [OUTPUT]
Input size: 602112 bytes
Output 'onnx::Softmax_504' size: XXXX bytes
Output 'output' size: XXXX bytes
Setting tensor addresses...
  Set address for input: input
  Set address for output: onnx::Softmax_504
  Set address for output: output
All input dimensions specified: OK
Executing inference...
status: 1
Inference completed successfully!
```

## References

- TensorRT API Documentation: `include/NvInferRuntime.h`
- Example implementation: `demo/BERT/infer_c/bert_infer.h`
- Sample code: `samples/common/sampleInference.cpp`

## Related TensorRT Concepts

1. **IO Tensors**: In TensorRT, both inputs and outputs are called "IO tensors"
2. **Tensor Addresses**: Must be set for ALL IO tensors before inference
3. **Dynamic Shapes**: Require `setInputShape()` before inference
4. **Execution Context**: Each context can have different input shapes
5. **Stream Execution**: `enqueueV3()` is asynchronous and requires stream synchronization

## Common Pitfalls to Avoid

1. ❌ Assuming only one output tensor
2. ❌ Not checking `setTensorAddress()` return values
3. ❌ Forgetting to call `allInputDimensionsSpecified()`
4. ❌ Not allocating memory for intermediate output tensors
5. ❌ Using wrong tensor names (case-sensitive!)
6. ❌ Not synchronizing the stream before reading outputs

## Conclusion

The issue was caused by incomplete tensor address binding. TensorRT requires ALL IO tensors (including intermediate outputs) to have their addresses set before `enqueueV3()` can execute successfully. The solution is to properly enumerate all output tensors, allocate memory for each, and set their addresses in the execution context.
