# Issue #4649 Debugging Checklist

## Pre-Flight Checklist for enqueueV3()

Use this checklist to debug why `enqueueV3()` returns false:

### ✅ Step 1: Engine and Context Creation
- [ ] Engine pointer is not null
- [ ] Execution context created successfully
- [ ] Engine has at least one I/O tensor

**Debug Code:**
```cpp
if (!mEngine) {
    std::cerr << "Engine is null!" << std::endl;
    return false;
}
std::cout << "Engine has " << mEngine->getNbIOTensors() << " I/O tensors" << std::endl;
```

---

### ✅ Step 2: Optimization Profile Setup ⚠️ CRITICAL
- [ ] Checked number of optimization profiles
- [ ] Set optimization profile 0 (or appropriate profile)
- [ ] Synchronized stream after setting profile
- [ ] `setOptimizationProfileAsync()` returned true

**Debug Code:**
```cpp
int32_t numProfiles = mEngine->getNbOptimizationProfiles();
std::cout << "Number of profiles: " << numProfiles << std::endl;

if (numProfiles > 0) {
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    bool success = context->setOptimizationProfileAsync(0, stream);
    std::cout << "setOptimizationProfileAsync returned: " << success << std::endl;
    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);
    
    if (!success) {
        std::cerr << "FAILED to set optimization profile!" << std::endl;
        return false;
    }
}
```

**Common Issue:** If this returns false, your engine may not have been built with optimization profiles, or you're trying to set an invalid profile index.

---

### ✅ Step 3: Input Tensor Configuration
- [ ] Found input tensor name
- [ ] Input tensor data type is correct (e.g., FLOAT)
- [ ] `setInputShape()` returned true
- [ ] Input shape dimensions are valid (no negative values except -1 for dynamic)

**Debug Code:**
```cpp
const char* inputName = "input"; // Your input tensor name
auto inputShape = nvinfer1::Dims4{1, 3, 224, 224};

std::cout << "Setting input shape for: " << inputName << std::endl;
std::cout << "Shape: [" << inputShape.d[0] << ", " << inputShape.d[1] 
          << ", " << inputShape.d[2] << ", " << inputShape.d[3] << "]" << std::endl;

bool success = context->setInputShape(inputName, inputShape);
std::cout << "setInputShape returned: " << success << std::endl;

if (!success) {
    std::cerr << "FAILED to set input shape!" << std::endl;
    auto currentShape = context->getTensorShape(inputName);
    std::cerr << "Current shape has " << currentShape.nbDims << " dims" << std::endl;
    return false;
}
```

---

### ✅ Step 4: Dimension Validation ⚠️ CRITICAL
- [ ] `allInputDimensionsSpecified()` returns true
- [ ] All input shapes have been set
- [ ] No dynamic dimensions remain unspecified

**Debug Code:**
```cpp
bool allSpecified = context->allInputDimensionsSpecified();
std::cout << "allInputDimensionsSpecified: " << allSpecified << std::endl;

if (!allSpecified) {
    std::cerr << "NOT all input dimensions are specified!" << std::endl;
    std::cerr << "Check if you have multiple inputs or dynamic shapes" << std::endl;
    
    // List all input tensors
    for (int i = 0; i < mEngine->getNbIOTensors(); ++i) {
        auto name = mEngine->getIOTensorName(i);
        if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
            auto shape = context->getTensorShape(name);
            std::cout << "Input '" << name << "' shape: [";
            for (int j = 0; j < shape.nbDims; ++j) {
                std::cout << shape.d[j];
                if (j < shape.nbDims - 1) std::cout << ", ";
            }
            std::cout << "]" << std::endl;
        }
    }
    return false;
}
```

---

### ✅ Step 5: Output Shape Validation
- [ ] Output tensor name found
- [ ] Output shape has no -1 dimensions
- [ ] Output shape is valid after input shapes are set

**Debug Code:**
```cpp
const char* outputName = "output"; // Your output tensor name
auto outputShape = context->getTensorShape(outputName);

std::cout << "Output '" << outputName << "' shape: [";
bool hasUnresolved = false;
for (int i = 0; i < outputShape.nbDims; ++i) {
    std::cout << outputShape.d[i];
    if (i < outputShape.nbDims - 1) std::cout << ", ";
    if (outputShape.d[i] == -1) {
        hasUnresolved = true;
    }
}
std::cout << "]" << std::endl;

if (hasUnresolved) {
    std::cerr << "Output shape has UNRESOLVED dimensions (-1)!" << std::endl;
    std::cerr << "This means input shapes are not fully specified" << std::endl;
    return false;
}
```

---

### ✅ Step 6: Memory Allocation
- [ ] Input memory allocated successfully
- [ ] Output memory allocated successfully
- [ ] Memory sizes match tensor dimensions
- [ ] No CUDA allocation errors

**Debug Code:**
```cpp
size_t inputSize = /* calculate from input_shape */;
size_t outputSize = /* calculate from output_shape */;

std::cout << "Allocating input: " << inputSize << " bytes" << std::endl;
std::cout << "Allocating output: " << outputSize << " bytes" << std::endl;

void* inputMem = nullptr;
void* outputMem = nullptr;

cudaError_t err = cudaMalloc(&inputMem, inputSize);
if (err != cudaSuccess) {
    std::cerr << "Input cudaMalloc FAILED: " << cudaGetErrorString(err) << std::endl;
    return false;
}

err = cudaMalloc(&outputMem, outputSize);
if (err != cudaSuccess) {
    std::cerr << "Output cudaMalloc FAILED: " << cudaGetErrorString(err) << std::endl;
    cudaFree(inputMem);
    return false;
}

std::cout << "Memory allocated successfully" << std::endl;
```

---

### ✅ Step 7: Tensor Address Binding
- [ ] `setTensorAddress()` called for input - returned true
- [ ] `setTensorAddress()` called for output - returned true
- [ ] Addresses set AFTER shape validation
- [ ] Memory pointers are valid (not null)

**Debug Code:**
```cpp
std::cout << "Setting tensor addresses..." << std::endl;
std::cout << "Input address: " << inputMem << std::endl;
std::cout << "Output address: " << outputMem << std::endl;

bool success = context->setTensorAddress(inputName, inputMem);
std::cout << "setTensorAddress(input) returned: " << success << std::endl;
if (!success) {
    std::cerr << "FAILED to set input tensor address!" << std::endl;
    return false;
}

success = context->setTensorAddress(outputName, outputMem);
std::cout << "setTensorAddress(output) returned: " << success << std::endl;
if (!success) {
    std::cerr << "FAILED to set output tensor address!" << std::endl;
    return false;
}
```

---

### ✅ Step 8: Input Data Transfer
- [ ] Input data copied to device successfully
- [ ] Input data size matches allocated memory
- [ ] Stream synchronized after copy
- [ ] No CUDA errors

**Debug Code:**
```cpp
std::cout << "Copying input data to device..." << std::endl;
std::cout << "Host data size: " << hostInput.size() * sizeof(float) << " bytes" << std::endl;
std::cout << "Expected size: " << inputSize << " bytes" << std::endl;

if (hostInput.size() * sizeof(float) != inputSize) {
    std::cerr << "SIZE MISMATCH!" << std::endl;
    return false;
}

cudaError_t err = cudaMemcpyAsync(inputMem, hostInput.data(), inputSize,
                                   cudaMemcpyHostToDevice, stream);
if (err != cudaSuccess) {
    std::cerr << "cudaMemcpyAsync FAILED: " << cudaGetErrorString(err) << std::endl;
    return false;
}

err = cudaStreamSynchronize(stream);
if (err != cudaSuccess) {
    std::cerr << "cudaStreamSynchronize FAILED: " << cudaGetErrorString(err) << std::endl;
    return false;
}

std::cout << "Input data copied successfully" << std::endl;
```

---

### ✅ Step 9: Pre-Inference CUDA Error Check
- [ ] No pending CUDA errors
- [ ] Stream is valid
- [ ] All previous operations succeeded

**Debug Code:**
```cpp
// Clear any previous errors
cudaGetLastError();

// Check for any pending errors
cudaError_t err = cudaGetLastError();
if (err != cudaSuccess) {
    std::cerr << "CUDA error before enqueueV3: " << cudaGetErrorString(err) << std::endl;
    return false;
}

std::cout << "No CUDA errors detected before inference" << std::endl;
```

---

### ✅ Step 10: enqueueV3() Call
- [ ] All previous steps passed
- [ ] Stream is valid
- [ ] Context is valid

**Debug Code:**
```cpp
std::cout << "\n========================================" << std::endl;
std::cout << "Calling enqueueV3()..." << std::endl;
std::cout << "========================================" << std::endl;

bool status = context->enqueueV3(stream);

std::cout << "enqueueV3() returned: " << (status ? "TRUE ✓" : "FALSE ✗") << std::endl;

if (!status) {
    std::cerr << "\nenqueueV3() FAILED!" << std::endl;
    
    // Check for CUDA errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) << std::endl;
    }
    
    std::cerr << "\nReview the checklist above to find the issue." << std::endl;
    return false;
}

std::cout << "Inference successful!" << std::endl;
```

---

## Common Failure Patterns

### Pattern 1: Missing Optimization Profile
**Symptom:** `enqueueV3()` returns false immediately
**Cause:** Never called `setOptimizationProfileAsync()`
**Fix:** Add optimization profile setup (Step 2)

### Pattern 2: Unspecified Input Dimensions
**Symptom:** `allInputDimensionsSpecified()` returns false
**Cause:** Dynamic shapes not set, or multiple inputs with some unset
**Fix:** Set all input shapes and verify (Steps 3-4)

### Pattern 3: Unresolved Output Dimensions
**Symptom:** Output shape contains -1
**Cause:** Input shapes not fully specified
**Fix:** Ensure all inputs are set before checking outputs (Step 5)

### Pattern 4: Tensor Addresses Set Too Early
**Symptom:** `setTensorAddress()` returns false
**Cause:** Called before shapes are validated
**Fix:** Move address setting after Step 4 (Step 7)

### Pattern 5: CUDA Errors
**Symptom:** Previous CUDA operations failed
**Cause:** Memory allocation, copy, or synchronization errors
**Fix:** Check all CUDA return values (Steps 6, 8, 9)

---

## Quick Diagnostic Script

Run this to get a complete diagnostic:

```cpp
void diagnoseInferenceSetup(nvinfer1::ICudaEngine* engine, 
                            nvinfer1::IExecutionContext* context)
{
    std::cout << "\n=== TensorRT Inference Diagnostic ===" << std::endl;
    
    // Engine info
    std::cout << "\n[Engine]" << std::endl;
    std::cout << "  I/O Tensors: " << engine->getNbIOTensors() << std::endl;
    std::cout << "  Optimization Profiles: " << engine->getNbOptimizationProfiles() << std::endl;
    
    // List all tensors
    std::cout << "\n[Tensors]" << std::endl;
    for (int i = 0; i < engine->getNbIOTensors(); ++i) {
        auto name = engine->getIOTensorName(i);
        auto mode = engine->getTensorIOMode(name);
        auto dtype = engine->getTensorDataType(name);
        auto shape = context->getTensorShape(name);
        
        std::cout << "  " << i << ". " << name;
        std::cout << " [" << (mode == nvinfer1::TensorIOMode::kINPUT ? "INPUT" : "OUTPUT") << "]";
        std::cout << " dtype=" << static_cast<int>(dtype);
        std::cout << " shape=[";
        for (int j = 0; j < shape.nbDims; ++j) {
            std::cout << shape.d[j];
            if (j < shape.nbDims - 1) std::cout << ", ";
        }
        std::cout << "]" << std::endl;
    }
    
    // Context state
    std::cout << "\n[Context State]" << std::endl;
    std::cout << "  All input dimensions specified: " 
              << (context->allInputDimensionsSpecified() ? "YES" : "NO") << std::endl;
    std::cout << "  Optimization profile: " << context->getOptimizationProfile() << std::endl;
    
    // CUDA state
    std::cout << "\n[CUDA State]" << std::endl;
    cudaError_t err = cudaGetLastError();
    std::cout << "  Last CUDA error: " << cudaGetErrorString(err) << std::endl;
    
    size_t freeMem, totalMem;
    cudaMemGetInfo(&freeMem, &totalMem);
    std::cout << "  GPU Memory: " << (freeMem / 1024 / 1024) << " MB free / " 
              << (totalMem / 1024 / 1024) << " MB total" << std::endl;
    
    std::cout << "\n====================================\n" << std::endl;
}
```

Call this before `enqueueV3()` to see the complete state of your inference setup.
