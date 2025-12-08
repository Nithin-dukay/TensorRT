# Solution for Issue #4649: enqueueV3() Returns False

## Problem Summary

The `enqueueV3()` function is returning `false`, causing TensorRT inference to fail. The output shows:
```
nbBindings name: input
nbBindings name: onnx::Softmax_504
nbBindings name: output
status: 0
ERROR: TensorRT inference failed
```

## Root Cause Analysis

### Critical Issues Identified:

1. **Missing Tensor Address Assignment**
   - Your engine has **3 I/O tensors** but you only set addresses for 2
   - The tensor `onnx::Softmax_504` is an output tensor that needs its address set
   - **TensorRT requires ALL tensor addresses to be set before calling `enqueueV3()`**

2. **Incorrect Tensor Indexing Logic**
   ```cpp
   // WRONG: This only finds the FIRST input and FIRST output
   for (int i = 0; i < nbBindings; ++i) {
       if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
           inputIndex = i;  // Overwrites, keeps only last
       else if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT)
           outputIndex = i;  // Overwrites, keeps only last
   }
   ```
   This logic assumes only 1 input and 1 output, but you have 2 outputs!

3. **Missing Validation Check**
   - No call to `context->allInputDimensionsSpecified()` before `enqueueV3()`
   - This check is mandatory for dynamic shapes

4. **Insufficient Error Diagnostics**
   - Not checking `cudaGetLastError()` to see if previous CUDA operations failed
   - Not verifying return values of `setTensorAddress()`

## Detailed Explanation

### Why enqueueV3() Returns False

According to TensorRT documentation, `enqueueV3()` returns `false` when:

1. **Not all tensor addresses are set** ✓ (Your issue)
   - Before calling `enqueueV3()`, you must call `setTensorAddress()` for EVERY input and output tensor
   - Your code only sets addresses for `input` and `output`, missing `onnx::Softmax_504`

2. **Input dimensions not specified**
   - For dynamic shapes, all input shapes must be set via `setInputShape()`
   - Must verify with `allInputDimensionsSpecified()` returning `true`

3. **Previous CUDA errors**
   - Any unchecked CUDA error will cause subsequent operations to fail
   - Always check `cudaGetLastError()` after CUDA operations

4. **Memory alignment issues**
   - TensorRT requires 256-byte alignment for device pointers
   - `cudaMalloc()` provides proper alignment, but manual allocation might not

5. **Invalid tensor shapes**
   - Shape dimensions must be compatible with the engine's requirements
   - Negative dimensions (except -1 for dynamic) are invalid

### Understanding Your Engine's Tensors

Your output shows:
```
nbBindings name: input              → INPUT tensor
nbBindings name: onnx::Softmax_504  → OUTPUT tensor (intermediate)
nbBindings name: output             → OUTPUT tensor (final)
```

This suggests your ONNX model has:
- 1 input: `input`
- 2 outputs: `onnx::Softmax_504` (intermediate softmax result) and `output` (final result)

**You must allocate memory and set addresses for ALL THREE tensors.**

## The Fix

### Key Changes Required:

1. **Handle ALL tensors, not just first input/output**
   ```cpp
   std::vector<std::string> inputNames;
   std::vector<std::string> outputNames;
   
   for (int i = 0; i < nbIOTensors; ++i) {
       const char* name = mEngine->getIOTensorName(i);
       if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
           inputNames.push_back(name);
       else
           outputNames.push_back(name);
   }
   ```

2. **Allocate and set addresses for ALL tensors**
   ```cpp
   std::vector<void*> deviceBuffers(nbIOTensors, nullptr);
   
   for (int i = 0; i < nbIOTensors; ++i) {
       const char* name = mEngine->getIOTensorName(i);
       auto shape = context->getTensorShape(name);
       size_t bufferSize = getMemorySize(shape, sizeof(float));
       
       cudaMalloc(&deviceBuffers[i], bufferSize);
       context->setTensorAddress(name, deviceBuffers[i]);  // CRITICAL!
   }
   ```

3. **Verify all inputs are specified**
   ```cpp
   if (!context->allInputDimensionsSpecified()) {
       std::cerr << "ERROR: Not all input dimensions specified!" << std::endl;
       return false;
   }
   ```

4. **Check for CUDA errors**
   ```cpp
   bool status = context->enqueueV3(stream);
   if (!status) {
       cudaError_t err = cudaGetLastError();
       if (err != cudaSuccess) {
           std::cerr << "CUDA Error: " << cudaGetErrorString(err) << std::endl;
       }
       return false;
   }
   ```

## Complete Fixed Code

See `fixed_tensorrt_infer.cpp` for the complete corrected implementation.

### Key Improvements:

✅ Handles multiple inputs and outputs correctly  
✅ Sets tensor addresses for ALL tensors  
✅ Validates input dimensions before inference  
✅ Comprehensive error checking and diagnostics  
✅ Proper memory management and cleanup  
✅ Clear logging for debugging  

## Debugging Checklist

When `enqueueV3()` returns false, check:

- [ ] **All tensor addresses set?**
  ```cpp
  for (int i = 0; i < nbIOTensors; ++i) {
      const char* name = mEngine->getIOTensorName(i);
      void* addr = context->getTensorAddress(name);
      if (addr == nullptr) {
          std::cerr << "Missing address for: " << name << std::endl;
      }
  }
  ```

- [ ] **All input dimensions specified?**
  ```cpp
  if (!context->allInputDimensionsSpecified()) {
      std::cerr << "Input dimensions not fully specified!" << std::endl;
  }
  ```

- [ ] **CUDA errors present?**
  ```cpp
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
      std::cerr << "CUDA Error: " << cudaGetErrorString(err) << std::endl;
  }
  ```

- [ ] **Sufficient GPU memory?**
  ```cpp
  size_t free, total;
  cudaMemGetInfo(&free, &total);
  std::cout << "GPU Memory: " << free << " / " << total << " bytes free" << std::endl;
  ```

- [ ] **Correct tensor shapes?**
  ```cpp
  for (int i = 0; i < nbIOTensors; ++i) {
      const char* name = mEngine->getIOTensorName(i);
      auto shape = context->getTensorShape(name);
      std::cout << name << " shape: ";
      for (int j = 0; j < shape.nbDims; ++j) {
          std::cout << shape.d[j] << " ";
      }
      std::cout << std::endl;
  }
  ```

## Additional Recommendations

### 1. Enable TensorRT Logging

```cpp
class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            std::cout << "[TRT] " << msg << std::endl;
    }
} gLogger;

// Use when creating runtime
mRuntime = nvinfer1::createInferRuntime(gLogger);
```

### 2. Use Error Recorder

```cpp
class ErrorRecorder : public nvinfer1::IErrorRecorder {
    // Implement error recording for detailed diagnostics
};

auto errorRecorder = std::make_unique<ErrorRecorder>();
context->setErrorRecorder(errorRecorder.get());
```

### 3. Validate Engine After Deserialization

```cpp
if (!mEngine) {
    std::cerr << "Engine deserialization failed!" << std::endl;
    return false;
}

std::cout << "Engine Info:" << std::endl;
std::cout << "  Max batch size: " << mEngine->getMaxBatchSize() << std::endl;
std::cout << "  Device memory size: " << mEngine->getDeviceMemorySize() << std::endl;
std::cout << "  Nb optimization profiles: " << mEngine->getNbOptimizationProfiles() << std::endl;
```

### 4. Check Optimization Profile (for Dynamic Shapes)

```cpp
if (mEngine->getNbOptimizationProfiles() > 0) {
    // Set optimization profile if using dynamic shapes
    context->setOptimizationProfileAsync(0, stream);
    cudaStreamSynchronize(stream);
}
```

### 5. Verify Memory Alignment

```cpp
void* ptr;
cudaMalloc(&ptr, size);
// Check alignment
if (reinterpret_cast<uintptr_t>(ptr) % 256 != 0) {
    std::cerr << "WARNING: Memory not 256-byte aligned!" << std::endl;
}
```

## Common Pitfalls to Avoid

1. **Don't assume tensor count**: Always iterate through ALL tensors
2. **Don't skip intermediate outputs**: Set addresses for all outputs, even if you don't need them
3. **Don't ignore return values**: Check every TensorRT and CUDA function call
4. **Don't forget synchronization**: Call `cudaStreamSynchronize()` before and after inference
5. **Don't mix up indices**: Use tensor names, not indices, for `setTensorAddress()`

## Testing Your Fix

After applying the fix, you should see:
```
Total I/O Tensors: 3
Tensor[0]: input | Mode: INPUT | DataType: 0
Tensor[1]: onnx::Softmax_504 | Mode: OUTPUT | DataType: 0
Tensor[2]: output | Mode: OUTPUT | DataType: 0
Found 1 input(s) and 2 output(s)
Input 'input' size: 602112 bytes
Allocated and set address for 'input': 602112 bytes
Allocated and set address for 'onnx::Softmax_504': XXXXX bytes
Allocated and set address for 'output': XXXXX bytes
Image loaded: 150528 elements
Running inference...
Inference enqueued successfully!
Output 'onnx::Softmax_504' retrieved: XXXXX elements
Output 'output' retrieved: XXXXX elements
Inference completed successfully!
```

## References

- [TensorRT IExecutionContext Documentation](https://docs.nvidia.com/deeplearning/tensorrt/api/c_api/classnvinfer1_1_1_i_execution_context.html)
- [TensorRT Best Practices Guide](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/index.html)
- [TensorRT Developer Guide - Executing Inference](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#perform-inference)

## Summary

The issue was caused by **not setting tensor addresses for all output tensors**. TensorRT requires addresses for ALL I/O tensors before `enqueueV3()` can execute. The fixed code properly handles multiple outputs and includes comprehensive error checking.
