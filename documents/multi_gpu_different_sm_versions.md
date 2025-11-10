# Multi-GPU Inference with Different SM Versions

## Issue Overview

**GitHub Issue:** #4526

**Problem:** When attempting to create TensorRT execution contexts for engines built on multiple GPUs with different compute capabilities (SM versions), users encounter the following error:

```
ERROR: ICudaEngine::createExecutionContext: Error Code 1: Myelin ([::0] Compiled assuming that device 0 was SM 75, but device 0 is SM 86.)
```

This error occurs when:
1. You have multiple GPUs with different architectures (e.g., RTX 3060 with SM 8.6 and RTX 2080 Ti with SM 7.5)
2. You build separate engine files for each GPU using `trtexec --device=N`
3. You attempt to deserialize and create execution contexts for both engines in the same application

## Root Cause

TensorRT's Myelin compiler generates device-specific optimized code during engine building. When deserializing an engine, TensorRT needs to know the target device's SM (Streaming Multiprocessor) version to properly initialize the compiled kernels.

The error occurs because:
1. The CUDA runtime maintains a "current device" context
2. When you deserialize an engine without explicitly setting the device, TensorRT assumes the current device's SM version
3. If the current device's SM version doesn't match the engine's target SM version, Myelin detects the mismatch and fails

## Solution

The solution is straightforward: **Call `cudaSetDevice()` BEFORE deserializing each engine and creating its execution context.**

### Correct Implementation Pattern

```cpp
#include <cuda_runtime.h>
#include "NvInfer.h"

// Structure to hold per-GPU resources
struct GpuContext {
    int deviceId;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
};

// Initialize contexts for multiple GPUs
std::vector<GpuContext> initializeMultiGpu(
    const std::vector<std::string>& enginePaths,
    nvinfer1::ILogger& logger)
{
    std::vector<GpuContext> contexts;
    
    for (size_t i = 0; i < enginePaths.size(); ++i) {
        GpuContext ctx;
        ctx.deviceId = i;
        
        // CRITICAL STEP 1: Set the device BEFORE any TensorRT operations
        cudaSetDevice(ctx.deviceId);
        
        // Load engine data from file
        std::vector<char> engineData = loadEngineFile(enginePaths[i]);
        
        // CRITICAL STEP 2: Create runtime on the correct device
        ctx.runtime.reset(nvinfer1::createInferRuntime(logger));
        
        // CRITICAL STEP 3: Deserialize engine on the correct device
        ctx.engine.reset(ctx.runtime->deserializeCudaEngine(
            engineData.data(), engineData.size()));
        
        // CRITICAL STEP 4: Create execution context on the correct device
        ctx.context.reset(ctx.engine->createExecutionContext());
        
        contexts.push_back(std::move(ctx));
    }
    
    return contexts;
}
```

### Incorrect Implementation (Will Fail)

```cpp
// DON'T DO THIS - Will cause SM version mismatch errors

// Set device once at the beginning
cudaSetDevice(0);

// Create runtime
auto runtime = nvinfer1::createInferRuntime(logger);

// Deserialize engine for GPU 0 - OK
auto engine0 = runtime->deserializeCudaEngine(engineData0, size0);
auto context0 = engine0->createExecutionContext();

// Deserialize engine for GPU 1 - FAILS!
// Still on device 0, but engine1 was built for device 1's SM version
auto engine1 = runtime->deserializeCudaEngine(engineData1, size1);
auto context1 = engine1->createExecutionContext();  // ERROR!
```

## Step-by-Step Workflow

### 1. Build Engines for Each GPU

Each GPU must have its own engine file built specifically for its architecture:

```bash
# Build engine for GPU 0 (e.g., RTX 3060, SM 8.6)
trtexec --onnx=model.onnx \
        --saveEngine=engine_gpu0.engine \
        --device=0

# Build engine for GPU 1 (e.g., RTX 2080 Ti, SM 7.5)
trtexec --onnx=model.onnx \
        --saveEngine=engine_gpu1.engine \
        --device=1
```

**Important:** The `--device=N` flag ensures the engine is built with the correct SM version for that GPU.

### 2. Initialize Contexts Correctly

```cpp
// For GPU 0
cudaSetDevice(0);
auto runtime0 = createInferRuntime(logger);
auto engine0 = runtime0->deserializeCudaEngine(engineData0, size0);
auto context0 = engine0->createExecutionContext();

// For GPU 1
cudaSetDevice(1);
auto runtime1 = createInferRuntime(logger);
auto engine1 = runtime1->deserializeCudaEngine(engineData1, size1);
auto context1 = engine1->createExecutionContext();
```

### 3. Run Inference on Specific GPU

```cpp
void runInference(GpuContext& ctx, const InputData& input) {
    // Set device for this GPU
    cudaSetDevice(ctx.deviceId);
    
    // Allocate buffers on this GPU
    void* deviceInput;
    void* deviceOutput;
    cudaMalloc(&deviceInput, inputSize);
    cudaMalloc(&deviceOutput, outputSize);
    
    // Copy input to GPU
    cudaMemcpy(deviceInput, input.data(), inputSize, cudaMemcpyHostToDevice);
    
    // Set tensor addresses
    ctx.context->setTensorAddress("input", deviceInput);
    ctx.context->setTensorAddress("output", deviceOutput);
    
    // Execute inference
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    ctx.context->enqueueV3(stream);
    cudaStreamSynchronize(stream);
    
    // Copy output from GPU
    cudaMemcpy(output.data(), deviceOutput, outputSize, cudaMemcpyDeviceToHost);
    
    // Cleanup
    cudaStreamDestroy(stream);
    cudaFree(deviceInput);
    cudaFree(deviceOutput);
}
```

## Why `cudaDeviceReset()` Is Not a Solution

Some users report that calling `cudaDeviceReset()` between engine deserializations appears to work. However, this is **NOT a proper solution** because:

1. **Destroys all CUDA contexts:** `cudaDeviceReset()` destroys ALL CUDA contexts and resources on the current device
2. **Invalidates existing objects:** Any previously created TensorRT engines, contexts, or CUDA memory allocations become invalid
3. **Causes undefined behavior:** Using invalidated objects leads to crashes and unpredictable behavior
4. **Not thread-safe:** Cannot be used in multi-threaded applications
5. **Performance overhead:** Recreating CUDA contexts is expensive

## Understanding SM Versions

SM (Streaming Multiprocessor) version represents a GPU's compute capability:

| GPU Architecture | SM Version | Example GPUs |
|-----------------|------------|--------------|
| Turing | 7.5 | RTX 2080 Ti, Tesla T4 |
| Ampere | 8.0 | A100 |
| Ampere | 8.6 | RTX 3060, RTX 3090 |
| Ada Lovelace | 8.9 | RTX 4090 |
| Hopper | 9.0 | H100 |
| Blackwell | 10.0 | B100 |

**Key Point:** TensorRT engines are **NOT portable** across different SM versions. An engine built for SM 8.6 will not work on SM 7.5 and vice versa.

## Best Practices

### 1. One Engine Per GPU Architecture

Build separate engines for each unique SM version in your system:

```bash
# Identify GPU architectures
nvidia-smi --query-gpu=index,name,compute_cap --format=csv

# Build engines accordingly
for device_id in 0 1 2 3; do
    trtexec --onnx=model.onnx \
            --saveEngine=engine_gpu${device_id}.engine \
            --device=${device_id}
done
```

### 2. Set Device Before TensorRT Operations

Always call `cudaSetDevice()` before:
- Creating IRuntime
- Deserializing ICudaEngine
- Creating IExecutionContext
- Allocating device memory
- Running inference

### 3. Use Helper Functions

The TensorRT samples now include helper functions:

```cpp
#include "sampleDevice.h"

// Set device and log information
sample::setDeviceForEngine(deviceId, std::cout);

// Get compute capability
int32_t sm = sample::getDeviceComputeCapability(deviceId);
```

### 4. Organize Multi-GPU Code

```cpp
class MultiGpuInference {
private:
    struct GpuContext {
        int deviceId;
        int smVersion;
        std::unique_ptr<IRuntime> runtime;
        std::unique_ptr<ICudaEngine> engine;
        std::unique_ptr<IExecutionContext> context;
        cudaStream_t stream;
    };
    
    std::vector<GpuContext> contexts_;
    
public:
    void initialize(const std::vector<std::string>& enginePaths) {
        for (size_t i = 0; i < enginePaths.size(); ++i) {
            GpuContext ctx;
            ctx.deviceId = i;
            
            // Set device before TensorRT operations
            cudaSetDevice(ctx.deviceId);
            
            // Get SM version
            ctx.smVersion = getDeviceComputeCapability(ctx.deviceId);
            
            // Initialize TensorRT objects
            ctx.runtime.reset(createInferRuntime(logger_));
            auto engineData = loadEngine(enginePaths[i]);
            ctx.engine.reset(ctx.runtime->deserializeCudaEngine(
                engineData.data(), engineData.size()));
            ctx.context.reset(ctx.engine->createExecutionContext());
            
            // Create stream
            cudaStreamCreate(&ctx.stream);
            
            contexts_.push_back(std::move(ctx));
        }
    }
    
    void runInference(int gpuId, const InputData& input, OutputData& output) {
        auto& ctx = contexts_[gpuId];
        cudaSetDevice(ctx.deviceId);
        
        // Run inference on this GPU
        // ...
    }
};
```

## Sample Code

A complete working example is available in the TensorRT samples:

```bash
cd samples/sampleMultiGPU
mkdir build && cd build
cmake ..
make

# Run the sample
./sample_multi_gpu engine_gpu0.engine engine_gpu1.engine
```

See `samples/sampleMultiGPU/README.md` for detailed usage instructions.

## Troubleshooting

### Error: "Compiled assuming that device 0 was SM X, but device 0 is SM Y"

**Solution:** Call `cudaSetDevice()` before deserializing the engine.

### Error: "Failed to deserialize engine"

**Possible causes:**
1. Engine was built with a different TensorRT version
2. Engine file is corrupted
3. Wrong device is set

**Solution:** Rebuild the engine with the same TensorRT version and ensure the correct device is set.

### Performance Issues

**Possible causes:**
1. Engines not optimized for their target GPUs
2. Memory transfers between host and device
3. Synchronization overhead

**Solution:**
1. Build engines with `--best` flag for maximum performance
2. Use pinned memory for faster transfers
3. Use asynchronous operations with CUDA streams

## References

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [CUDA Multi-GPU Programming](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#multi-device-system)
- [TensorRT Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/index.html)
- Sample: `samples/sampleMultiGPU`

## Summary

When working with multiple GPUs that have different SM versions:

1. ✅ **DO:** Call `cudaSetDevice()` before deserializing each engine
2. ✅ **DO:** Build separate engines for each GPU architecture
3. ✅ **DO:** Set the device before creating execution contexts
4. ❌ **DON'T:** Use `cudaDeviceReset()` as a workaround
5. ❌ **DON'T:** Try to use engines across different SM versions
6. ❌ **DON'T:** Deserialize multiple engines without setting the device

Following these guidelines ensures correct and efficient multi-GPU inference with TensorRT.
