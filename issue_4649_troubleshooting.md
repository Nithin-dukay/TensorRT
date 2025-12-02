# Troubleshooting Guide: enqueueV3() Returns False

## Quick Diagnostic Checklist

Run through this checklist to identify why `enqueueV3()` is failing:

```
□ Is optimization profile set?
□ Does setInputShape() return true?
□ Does allInputDimensionsSpecified() return true?
□ Are output shapes fully resolved (no -1 dimensions)?
□ Does setTensorAddress() return true for all tensors?
□ Is there sufficient GPU memory?
□ Are there any CUDA errors?
□ Is the engine compatible with the runtime?
```

---

## Diagnostic Steps

### Step 1: Check Optimization Profile

**Problem:** Profile not set or invalid

**Symptoms:**
- `enqueueV3()` returns false immediately
- No other error messages

**Diagnosis:**
```cpp
// Check if profile is set
int32_t currentProfile = context->getOptimizationProfile();
std::cout << "Current optimization profile: " << currentProfile << std::endl;

// Check number of profiles
int32_t numProfiles = mEngine->getNbOptimizationProfiles();
std::cout << "Number of profiles: " << numProfiles << std::endl;
```

**Expected Output:**
```
Current optimization profile: 0 (or valid profile number)
Number of profiles: 1 (or more)
```

**Problem Indicators:**
```
Current optimization profile: -1  ← ❌ Profile not set!
```

**Solution:**
```cpp
cudaStream_t profileStream;
cudaStreamCreate(&profileStream);
if (!context->setOptimizationProfileAsync(0, profileStream)) {
    std::cerr << "Failed to set optimization profile!" << std::endl;
    // Check if profile index is valid
    if (numProfiles == 0) {
        std::cerr << "Engine has no optimization profiles!" << std::endl;
    }
}
cudaStreamSynchronize(profileStream);
cudaStreamDestroy(profileStream);
```

---

### Step 2: Validate Input Shapes

**Problem:** Input shapes not set or invalid

**Symptoms:**
- `enqueueV3()` returns false
- `allInputDimensionsSpecified()` returns false

**Diagnosis:**
```cpp
// Check all input tensors
for (int i = 0; i < mEngine->getNbIOTensors(); ++i) {
    auto name = mEngine->getIOTensorName(i);
    if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
        auto dims = context->getTensorShape(name);
        std::cout << "Input '" << name << "' shape: [";
        for (int j = 0; j < dims.nbDims; ++j) {
            std::cout << dims.d[j];
            if (j < dims.nbDims - 1) std::cout << ", ";
        }
        std::cout << "]" << std::endl;
        
        // Check for unresolved dimensions
        for (int j = 0; j < dims.nbDims; ++j) {
            if (dims.d[j] == -1) {
                std::cerr << "  ❌ Dimension " << j << " is unresolved!" << std::endl;
            }
        }
    }
}

// Check if all inputs are specified
bool allSpecified = context->allInputDimensionsSpecified();
std::cout << "All input dimensions specified: " 
          << (allSpecified ? "YES ✅" : "NO ❌") << std::endl;
```

**Expected Output:**
```
Input 'input' shape: [1, 3, 224, 224]
All input dimensions specified: YES ✅
```

**Problem Indicators:**
```
Input 'input' shape: [-1, 3, 224, 224]  ← ❌ Unresolved dimension!
All input dimensions specified: NO ❌
```

**Solution:**
```cpp
// Set input shape explicitly
nvinfer1::Dims4 input_shape = {1, 3, 224, 224};
if (!context->setInputShape(inputName.c_str(), input_shape)) {
    std::cerr << "Failed to set input shape!" << std::endl;
    
    // Check optimization profile constraints
    if (numProfiles > 0) {
        auto minDims = mEngine->getProfileShape(inputName.c_str(), 0, 
                                                 nvinfer1::OptProfileSelector::kMIN);
        auto maxDims = mEngine->getProfileShape(inputName.c_str(), 0, 
                                                 nvinfer1::OptProfileSelector::kMAX);
        std::cerr << "Profile constraints:" << std::endl;
        std::cerr << "  Min: [";
        for (int i = 0; i < minDims.nbDims; ++i) {
            std::cerr << minDims.d[i];
            if (i < minDims.nbDims - 1) std::cerr << ", ";
        }
        std::cerr << "]" << std::endl;
        std::cerr << "  Max: [";
        for (int i = 0; i < maxDims.nbDims; ++i) {
            std::cerr << maxDims.d[i];
            if (i < maxDims.nbDims - 1) std::cerr << ", ";
        }
        std::cerr << "]" << std::endl;
    }
}
```

---

### Step 3: Validate Output Shapes

**Problem:** Output shapes have unresolved dimensions

**Symptoms:**
- Output shape contains -1
- Memory allocation may fail or be incorrect

**Diagnosis:**
```cpp
for (int i = 0; i < mEngine->getNbIOTensors(); ++i) {
    auto name = mEngine->getIOTensorName(i);
    if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT) {
        auto dims = context->getTensorShape(name);
        std::cout << "Output '" << name << "' shape: [";
        bool hasUnresolved = false;
        for (int j = 0; j < dims.nbDims; ++j) {
            std::cout << dims.d[j];
            if (j < dims.nbDims - 1) std::cout << ", ";
            if (dims.d[j] == -1) {
                hasUnresolved = true;
            }
        }
        std::cout << "]";
        if (hasUnresolved) {
            std::cout << " ❌ HAS UNRESOLVED DIMENSIONS!";
        } else {
            std::cout << " ✅";
        }
        std::cout << std::endl;
    }
}
```

**Expected Output:**
```
Output 'output' shape: [1, 1000] ✅
```

**Problem Indicators:**
```
Output 'output' shape: [1, -1] ❌ HAS UNRESOLVED DIMENSIONS!
```

**Solution:**
- Ensure all input shapes are set correctly
- Check if the model has data-dependent output shapes
- Verify optimization profile is set

---

### Step 4: Check Tensor Addresses

**Problem:** Tensor addresses not set or invalid

**Symptoms:**
- `enqueueV3()` returns false
- May see CUDA errors

**Diagnosis:**
```cpp
// Check if addresses are set
for (int i = 0; i < mEngine->getNbIOTensors(); ++i) {
    auto name = mEngine->getIOTensorName(i);
    void const* addr = context->getTensorAddress(name);
    std::cout << "Tensor '" << name << "' address: " << addr;
    if (addr == nullptr) {
        std::cout << " ❌ NOT SET!";
    } else {
        std::cout << " ✅";
    }
    std::cout << std::endl;
}
```

**Expected Output:**
```
Tensor 'input' address: 0x7f8a4c000000 ✅
Tensor 'output' address: 0x7f8a4c100000 ✅
```

**Problem Indicators:**
```
Tensor 'input' address: 0x0 ❌ NOT SET!
```

**Solution:**
```cpp
// Set addresses with validation
if (!context->setTensorAddress(inputName.c_str(), input_mem)) {
    std::cerr << "Failed to set input tensor address!" << std::endl;
    std::cerr << "  Tensor name: " << inputName << std::endl;
    std::cerr << "  Address: " << input_mem << std::endl;
}

if (!context->setTensorAddress(outputName.c_str(), output_mem)) {
    std::cerr << "Failed to set output tensor address!" << std::endl;
    std::cerr << "  Tensor name: " << outputName << std::endl;
    std::cerr << "  Address: " << output_mem << std::endl;
}
```

---

### Step 5: Check CUDA Errors

**Problem:** CUDA errors preventing execution

**Symptoms:**
- `enqueueV3()` returns false
- GPU operations fail

**Diagnosis:**
```cpp
// Check for CUDA errors before enqueueV3
cudaError_t err = cudaGetLastError();
if (err != cudaSuccess) {
    std::cerr << "CUDA Error before enqueueV3: " 
              << cudaGetErrorString(err) << std::endl;
}

// Call enqueueV3
bool status = context->enqueueV3(stream);

// Check for CUDA errors after enqueueV3
err = cudaGetLastError();
if (err != cudaSuccess) {
    std::cerr << "CUDA Error after enqueueV3: " 
              << cudaGetErrorString(err) << std::endl;
}
```

**Common CUDA Errors:**
```
cudaErrorMemoryAllocation       → Out of GPU memory
cudaErrorInvalidValue           → Invalid parameter
cudaErrorInvalidDevicePointer   → Invalid memory address
cudaErrorLaunchFailure          → Kernel launch failed
```

**Solution:**
```cpp
// Check GPU memory
size_t free_mem, total_mem;
cudaMemGetInfo(&free_mem, &total_mem);
std::cout << "GPU Memory: " << (free_mem / 1024 / 1024) << " MB free / "
          << (total_mem / 1024 / 1024) << " MB total" << std::endl;

// Ensure sufficient memory
size_t required_mem = input_size + output_size;
if (free_mem < required_mem) {
    std::cerr << "Insufficient GPU memory!" << std::endl;
    std::cerr << "  Required: " << (required_mem / 1024 / 1024) << " MB" << std::endl;
    std::cerr << "  Available: " << (free_mem / 1024 / 1024) << " MB" << std::endl;
}
```

---

### Step 6: Verify Engine Compatibility

**Problem:** Engine/runtime version mismatch

**Symptoms:**
- `enqueueV3()` returns false
- May see warnings about version mismatch

**Diagnosis:**
```cpp
// Check TensorRT version
std::cout << "TensorRT version: " 
          << NV_TENSORRT_MAJOR << "."
          << NV_TENSORRT_MINOR << "."
          << NV_TENSORRT_PATCH << std::endl;

// Check engine capability
auto capability = mEngine->getEngineCapability();
std::cout << "Engine capability: " << static_cast<int>(capability) << std::endl;

// Check if engine has hardware compatibility
std::cout << "Engine hardware compatibility: " 
          << (mEngine->getHardwareCompatibilityLevel() == 
              nvinfer1::HardwareCompatibilityLevel::kNONE ? "None" : "Ampere+")
          << std::endl;
```

**Solution:**
- Rebuild engine with same TensorRT version as runtime
- Ensure engine was built for correct GPU architecture
- Check CUDA version compatibility

---

## Common Error Patterns

### Pattern 1: Immediate Failure
```
enqueueV3() returns: FALSE
No other errors
```
**Likely Cause:** Optimization profile not set
**Fix:** Add `setOptimizationProfileAsync(0, stream)`

---

### Pattern 2: Shape-Related Failure
```
enqueueV3() returns: FALSE
allInputDimensionsSpecified() returns: FALSE
```
**Likely Cause:** Input shapes not set correctly
**Fix:** Ensure `setInputShape()` succeeds for all inputs

---

### Pattern 3: Memory-Related Failure
```
enqueueV3() returns: FALSE
CUDA Error: cudaErrorMemoryAllocation
```
**Likely Cause:** Insufficient GPU memory
**Fix:** Check available memory, reduce batch size, or use smaller model

---

### Pattern 4: Address-Related Failure
```
enqueueV3() returns: FALSE
CUDA Error: cudaErrorInvalidDevicePointer
```
**Likely Cause:** Invalid tensor addresses
**Fix:** Ensure `cudaMalloc()` succeeded and addresses are set correctly

---

## Comprehensive Debug Script

Add this to your code for complete diagnostics:

```cpp
void debugEnqueueV3Failure(nvinfer1::IExecutionContext* context, 
                           nvinfer1::ICudaEngine* engine)
{
    std::cout << "\n========== DEBUG INFORMATION ==========" << std::endl;
    
    // 1. Check optimization profile
    int32_t currentProfile = context->getOptimizationProfile();
    int32_t numProfiles = engine->getNbOptimizationProfiles();
    std::cout << "Optimization Profile: " << currentProfile 
              << " (total: " << numProfiles << ")" << std::endl;
    if (currentProfile == -1) {
        std::cout << "  ❌ PROBLEM: Profile not set!" << std::endl;
    }
    
    // 2. Check all tensors
    int nbTensors = engine->getNbIOTensors();
    std::cout << "\nTensors (" << nbTensors << " total):" << std::endl;
    
    for (int i = 0; i < nbTensors; ++i) {
        auto name = engine->getIOTensorName(i);
        auto mode = engine->getTensorIOMode(name);
        auto dtype = engine->getTensorDataType(name);
        auto dims = context->getTensorShape(name);
        void const* addr = context->getTensorAddress(name);
        
        std::cout << "  [" << i << "] " << name << std::endl;
        std::cout << "      Mode: " << (mode == nvinfer1::TensorIOMode::kINPUT ? "INPUT" : "OUTPUT") << std::endl;
        std::cout << "      Type: " << static_cast<int>(dtype) << std::endl;
        std::cout << "      Shape: [";
        bool hasUnresolved = false;
        for (int j = 0; j < dims.nbDims; ++j) {
            std::cout << dims.d[j];
            if (j < dims.nbDims - 1) std::cout << ", ";
            if (dims.d[j] == -1) hasUnresolved = true;
        }
        std::cout << "]";
        if (hasUnresolved) std::cout << " ❌ UNRESOLVED";
        std::cout << std::endl;
        std::cout << "      Address: " << addr;
        if (addr == nullptr) std::cout << " ❌ NOT SET";
        std::cout << std::endl;
    }
    
    // 3. Check input dimensions
    bool allSpecified = context->allInputDimensionsSpecified();
    std::cout << "\nAll Input Dimensions Specified: " 
              << (allSpecified ? "YES ✅" : "NO ❌") << std::endl;
    
    // 4. Check CUDA errors
    cudaError_t err = cudaGetLastError();
    std::cout << "\nCUDA Status: ";
    if (err == cudaSuccess) {
        std::cout << "OK ✅" << std::endl;
    } else {
        std::cout << "ERROR ❌" << std::endl;
        std::cout << "  " << cudaGetErrorString(err) << std::endl;
    }
    
    // 5. Check GPU memory
    size_t free_mem, total_mem;
    cudaMemGetInfo(&free_mem, &total_mem);
    std::cout << "\nGPU Memory:" << std::endl;
    std::cout << "  Free: " << (free_mem / 1024 / 1024) << " MB" << std::endl;
    std::cout << "  Total: " << (total_mem / 1024 / 1024) << " MB" << std::endl;
    std::cout << "  Used: " << ((total_mem - free_mem) / 1024 / 1024) << " MB" << std::endl;
    
    std::cout << "======================================\n" << std::endl;
}

// Usage:
if (!context->enqueueV3(stream)) {
    std::cerr << "enqueueV3() failed!" << std::endl;
    debugEnqueueV3Failure(context.get(), mEngine);
    return false;
}
```

---

## Environment Variables for Debugging

Enable verbose TensorRT logging:
```bash
export TRT_LOGGER_VERBOSITY=VERBOSE
```

Enable CUDA error checking:
```bash
export CUDA_LAUNCH_BLOCKING=1
```

Enable CUDA memory checking:
```bash
export CUDA_MEMCHECK=1
```

---

## Quick Fix Checklist

If `enqueueV3()` fails, apply these fixes in order:

1. ✅ **Add optimization profile setup**
   ```cpp
   cudaStream_t s;
   cudaStreamCreate(&s);
   context->setOptimizationProfileAsync(0, s);
   cudaStreamSynchronize(s);
   cudaStreamDestroy(s);
   ```

2. ✅ **Validate input shape setting**
   ```cpp
   if (!context->setInputShape(name, shape)) {
       return false;
   }
   ```

3. ✅ **Check all inputs specified**
   ```cpp
   if (!context->allInputDimensionsSpecified()) {
       return false;
   }
   ```

4. ✅ **Validate output shapes**
   ```cpp
   auto dims = context->getTensorShape(name);
   for (int i = 0; i < dims.nbDims; ++i) {
       if (dims.d[i] == -1) return false;
   }
   ```

5. ✅ **Validate tensor addresses**
   ```cpp
   if (!context->setTensorAddress(name, addr)) {
       return false;
   }
   ```

---

## Still Not Working?

If you've applied all fixes and it still fails:

1. **Check the engine file:**
   - Is it corrupted?
   - Was it built with the same TensorRT version?
   - Was it built for the correct GPU architecture?

2. **Rebuild the engine:**
   ```bash
   # Use trtexec to rebuild
   trtexec --onnx=model.onnx --saveEngine=model.engine --verbose
   ```

3. **Test with a simple model:**
   - Create a minimal test case
   - Use a known-working model (e.g., ResNet50)

4. **Check system resources:**
   ```bash
   nvidia-smi  # Check GPU status
   dmesg | grep -i cuda  # Check for kernel errors
   ```

5. **Contact NVIDIA support:**
   - Provide full debug output
   - Include engine file and model
   - Share TensorRT and CUDA versions

---

## Success Indicators

You know it's working when you see:

```
✅ Optimization profile: 0
✅ All input dimensions specified: YES
✅ All output shapes resolved (no -1)
✅ All tensor addresses set
✅ CUDA status: OK
✅ enqueueV3() returns: TRUE
✅ Output data retrieved successfully
```

Good luck! 🚀
