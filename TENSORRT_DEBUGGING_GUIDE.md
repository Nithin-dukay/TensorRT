# TensorRT enqueueV3() Debugging Guide

## Quick Checklist

When `enqueueV3()` returns `false`, check these items in order:

### ✅ 1. All Tensor Addresses Set
```cpp
// Print all IO tensors
int nbBindings = mEngine->getNbIOTensors();
for (int i = 0; i < nbBindings; ++i) {
    const char* name = mEngine->getIOTensorName(i);
    auto mode = mEngine->getTensorIOMode(name);
    std::cout << "Tensor: " << name 
              << " Mode: " << (mode == TensorIOMode::kINPUT ? "INPUT" : "OUTPUT")
              << std::endl;
}

// Verify setTensorAddress() was called for ALL tensors
for (int i = 0; i < nbBindings; ++i) {
    const char* name = mEngine->getIOTensorName(i);
    if (!context->setTensorAddress(name, deviceMemory[i])) {
        std::cerr << "Failed to set address for: " << name << std::endl;
    }
}
```

### ✅ 2. Input Dimensions Specified
```cpp
// For dynamic shape models, set input shapes
context->setInputShape("input", nvinfer1::Dims4{1, 3, 224, 224});

// Verify all dimensions are set
if (!context->allInputDimensionsSpecified()) {
    std::cerr << "ERROR: Not all input dimensions specified!" << std::endl;
    return false;
}
```

### ✅ 3. Memory Allocation
```cpp
// Ensure memory is allocated for ALL tensors
for (int i = 0; i < nbBindings; ++i) {
    const char* name = mEngine->getIOTensorName(i);
    auto shape = context->getTensorShape(name);
    size_t size = calculateSize(shape);
    
    void* mem;
    cudaError_t err = cudaMalloc(&mem, size);
    if (err != cudaSuccess) {
        std::cerr << "cudaMalloc failed for " << name 
                  << ": " << cudaGetErrorString(err) << std::endl;
        return false;
    }
}
```

### ✅ 4. Valid CUDA Stream
```cpp
cudaStream_t stream;
cudaError_t err = cudaStreamCreate(&stream);
if (err != cudaSuccess) {
    std::cerr << "Failed to create stream: " << cudaGetErrorString(err) << std::endl;
    return false;
}
```

### ✅ 5. Shape Inference
```cpp
// Use inferShapes() to validate tensor shapes
std::vector<const char*> tensorNames;
for (int i = 0; i < nbBindings; ++i) {
    tensorNames.push_back(mEngine->getIOTensorName(i));
}

int32_t result = context->inferShapes(tensorNames.size(), tensorNames.data());
if (result < 0) {
    std::cerr << "inferShapes failed with code: " << result << std::endl;
    // result < 0 indicates an error
}
```

## Common Error Patterns

### Error 1: Missing Output Tensor Addresses
**Symptom**: `enqueueV3()` returns false, no error message

**Cause**: Not all output tensors have addresses set

**Solution**:
```cpp
// BAD: Only handles one output
int outputIndex = -1;
for (int i = 0; i < nbBindings; ++i) {
    if (mode == OUTPUT) outputIndex = i;  // Overwrites previous!
}

// GOOD: Handle all outputs
std::vector<std::string> outputNames;
for (int i = 0; i < nbBindings; ++i) {
    if (mode == OUTPUT) outputNames.push_back(name);
}
```

### Error 2: Dynamic Shapes Not Set
**Symptom**: `allInputDimensionsSpecified()` returns false

**Cause**: `setInputShape()` not called for dynamic inputs

**Solution**:
```cpp
// For each input with dynamic dimensions
const char* inputName = "input";
nvinfer1::Dims inputShape = {4, {1, 3, 224, 224}};
if (!context->setInputShape(inputName, inputShape)) {
    std::cerr << "Failed to set input shape" << std::endl;
}
```

### Error 3: Incorrect Memory Size
**Symptom**: CUDA errors or incorrect results

**Cause**: Memory allocated doesn't match tensor size

**Solution**:
```cpp
// Always calculate size from actual tensor shape
auto shape = context->getTensorShape(tensorName);
size_t size = 1;
for (int i = 0; i < shape.nbDims; ++i) {
    if (shape.d[i] < 0) {
        std::cerr << "Dimension " << i << " is -1 (unknown)" << std::endl;
        return false;
    }
    size *= shape.d[i];
}
size *= sizeof(float);  // or appropriate data type
```

### Error 4: Optimization Profile Not Set
**Symptom**: `enqueueV3()` fails with dynamic shapes

**Cause**: Optimization profile not selected

**Solution**:
```cpp
// For engines with multiple optimization profiles
int profileIndex = 0;  // Use appropriate profile
if (!context->setOptimizationProfileAsync(profileIndex, stream)) {
    std::cerr << "Failed to set optimization profile" << std::endl;
}
```

## Debugging Workflow

### Step 1: Enable Verbose Logging
```cpp
class VerboseLogger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        std::cout << "[TRT " << severity << "] " << msg << std::endl;
    }
};
```

### Step 2: Print All Tensor Information
```cpp
void printTensorInfo(nvinfer1::ICudaEngine* engine, 
                     nvinfer1::IExecutionContext* context) {
    int nbBindings = engine->getNbIOTensors();
    std::cout << "\n=== Tensor Information ===" << std::endl;
    
    for (int i = 0; i < nbBindings; ++i) {
        const char* name = engine->getIOTensorName(i);
        auto mode = engine->getTensorIOMode(name);
        auto dtype = engine->getTensorDataType(name);
        auto shape = context->getTensorShape(name);
        
        std::cout << "Tensor " << i << ": " << name << std::endl;
        std::cout << "  Mode: " << (mode == TensorIOMode::kINPUT ? "INPUT" : "OUTPUT") << std::endl;
        std::cout << "  DataType: " << (int)dtype << std::endl;
        std::cout << "  Shape: (";
        for (int j = 0; j < shape.nbDims; ++j) {
            std::cout << shape.d[j];
            if (j < shape.nbDims - 1) std::cout << ", ";
        }
        std::cout << ")" << std::endl;
    }
    std::cout << "========================\n" << std::endl;
}
```

### Step 3: Validate Before Inference
```cpp
bool validateBeforeInference(nvinfer1::IExecutionContext* context) {
    // Check 1: All input dimensions specified
    if (!context->allInputDimensionsSpecified()) {
        std::cerr << "FAIL: Not all input dimensions specified" << std::endl;
        return false;
    }
    std::cout << "PASS: All input dimensions specified" << std::endl;
    
    // Check 2: All tensor addresses set (implicit - no direct API)
    // This is validated by enqueueV3() itself
    
    return true;
}
```

### Step 4: Check CUDA Errors
```cpp
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ \
                      << " - " << cudaGetErrorString(err) << std::endl; \
            return false; \
        } \
    } while(0)

// Usage
CUDA_CHECK(cudaMalloc(&ptr, size));
CUDA_CHECK(cudaMemcpyAsync(dst, src, size, kind, stream));
```

## Complete Debugging Template

```cpp
bool debugInference(nvinfer1::ICudaEngine* engine, 
                   nvinfer1::IExecutionContext* context,
                   cudaStream_t stream) {
    std::cout << "\n=== Starting Inference Debug ===" << std::endl;
    
    // 1. Print tensor information
    printTensorInfo(engine, context);
    
    // 2. Validate configuration
    if (!validateBeforeInference(context)) {
        return false;
    }
    
    // 3. Check CUDA state
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "CUDA error before inference: " 
                  << cudaGetErrorString(err) << std::endl;
        return false;
    }
    
    // 4. Attempt inference
    std::cout << "Calling enqueueV3()..." << std::endl;
    bool status = context->enqueueV3(stream);
    
    if (!status) {
        std::cerr << "enqueueV3() returned false!" << std::endl;
        
        // Additional diagnostics
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl;
        }
        
        return false;
    }
    
    std::cout << "enqueueV3() succeeded!" << std::endl;
    
    // 5. Wait and check for errors
    CUDA_CHECK(cudaStreamSynchronize(stream));
    
    std::cout << "=== Inference Debug Complete ===\n" << std::endl;
    return true;
}
```

## Performance Tips

Once your inference is working:

1. **Reuse execution contexts** - Don't create/destroy for each inference
2. **Use CUDA graphs** - For fixed input shapes, capture as CUDA graph
3. **Batch processing** - Process multiple inputs together when possible
4. **Async execution** - Don't synchronize unnecessarily
5. **Memory pooling** - Reuse allocated device memory

## Additional Resources

- TensorRT Developer Guide: https://docs.nvidia.com/deeplearning/tensorrt/
- API Reference: `include/NvInferRuntime.h`
- Sample Code: `samples/` directory
- BERT Example: `demo/BERT/infer_c/bert_infer.h`

## Quick Reference: Common Return Values

| Function | Return Value | Meaning |
|----------|--------------|---------|
| `enqueueV3()` | `true` | Inference enqueued successfully |
| `enqueueV3()` | `false` | Failed to enqueue (check setup) |
| `setTensorAddress()` | `true` | Address set successfully |
| `setTensorAddress()` | `false` | Invalid tensor name or nullptr |
| `setInputShape()` | `true` | Shape set successfully |
| `setInputShape()` | `false` | Invalid shape or tensor name |
| `allInputDimensionsSpecified()` | `true` | All inputs configured |
| `allInputDimensionsSpecified()` | `false` | Missing input dimensions |
| `inferShapes()` | `>= 0` | Number of tensors with updated shapes |
| `inferShapes()` | `< 0` | Error occurred |
