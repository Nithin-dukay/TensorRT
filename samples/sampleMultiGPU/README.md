# Multi-GPU Inference with Different SM Versions

## Description

This sample demonstrates the **correct pattern** for using TensorRT engines on multiple GPUs with different compute capabilities (SM versions). It addresses the common issue where creating execution contexts for engines built on different GPU architectures fails with errors like:

```
ERROR: ICudaEngine::createExecutionContext: Error Code 1: Myelin ([::0] Compiled assuming that device 0 was SM 75, but device 0 is SM 86.)
```

## Problem Statement

When working with multiple GPUs that have different compute capabilities (e.g., RTX 3060 with SM 8.6 and RTX 2080 Ti with SM 7.5), users may encounter errors when trying to:

1. Build separate engines for each GPU using `trtexec`
2. Deserialize and create execution contexts for both engines in the same application

The error occurs because TensorRT's Myelin compiler makes assumptions about the current CUDA device's SM version during engine deserialization and context creation.

## Solution

The key to solving this issue is to **call `cudaSetDevice()` BEFORE deserializing each engine and creating its execution context**. This ensures that TensorRT uses the correct SM version for each target device.

### Correct Pattern

```cpp
// For each GPU with its own engine file
for (int deviceId = 0; deviceId < numGPUs; ++deviceId) {
    // CRITICAL: Set device BEFORE any TensorRT operations
    cudaSetDevice(deviceId);
    
    // Create runtime on this device
    IRuntime* runtime = createInferRuntime(logger);
    
    // Deserialize engine built for this specific GPU
    ICudaEngine* engine = runtime->deserializeCudaEngine(engineData, engineSize);
    
    // Create execution context on this device
    IExecutionContext* context = engine->createExecutionContext();
    
    // Store these objects for later use
    // ...
}
```

### Incorrect Pattern (Will Fail)

```cpp
// DON'T DO THIS - Will cause SM version mismatch errors
cudaSetDevice(0);  // Set device once at the beginning

// Deserialize engine for GPU 0 - OK
ICudaEngine* engine0 = runtime0->deserializeCudaEngine(engineData0, size0);
IExecutionContext* context0 = engine0->createExecutionContext();

// Deserialize engine for GPU 1 - FAILS!
// Still on device 0, but engine1 was built for device 1's SM version
ICudaEngine* engine1 = runtime1->deserializeCudaEngine(engineData1, size1);
IExecutionContext* context1 = engine1->createExecutionContext();  // ERROR!
```

## Building the Sample

### Prerequisites

- TensorRT 10.0 or later
- CUDA 12.0 or later
- Multiple NVIDIA GPUs (optional, but recommended for testing)
- CMake 3.13 or later

### Compilation

From the TensorRT root directory:

```bash
cd samples/sampleMultiGPU
mkdir build && cd build
cmake ..
make -j$(nproc)
```

Or build all samples:

```bash
cd <TensorRT root>/build
make -j$(nproc)
```

## Running the Sample

### Step 1: Build Engines for Each GPU

First, build a separate engine for each GPU using `trtexec`. **Each engine must be built on (or for) its target GPU's architecture.**

```bash
# Build engine for GPU 0 (e.g., RTX 3060, SM 8.6)
trtexec --onnx=model.onnx --saveEngine=engine_gpu0.engine --device=0

# Build engine for GPU 1 (e.g., RTX 2080 Ti, SM 7.5)
trtexec --onnx=model.onnx --saveEngine=engine_gpu1.engine --device=1
```

**Important Notes:**
- The `--device=N` flag ensures the engine is built with the correct SM version for that GPU
- Each engine file is optimized for its specific GPU architecture
- Do NOT try to use an engine built for one GPU on a different GPU with a different SM version

### Step 2: Run the Sample

```bash
./sampleMultiGPU engine_gpu0.engine engine_gpu1.engine
```

The sample will:
1. Detect all available CUDA devices
2. Print information about each device (name, SM version, memory)
3. Initialize each GPU context by:
   - Setting the correct CUDA device
   - Creating a runtime
   - Deserializing the engine
   - Creating an execution context
4. Demonstrate that all contexts were created successfully

## Key Concepts

### 1. SM Version (Compute Capability)

The SM (Streaming Multiprocessor) version represents a GPU's compute capability:
- SM 7.5 = Compute Capability 7.5 (e.g., RTX 2080 Ti, Tesla T4)
- SM 8.6 = Compute Capability 8.6 (e.g., RTX 3060, RTX 3090)
- SM 8.9 = Compute Capability 8.9 (e.g., RTX 4090)
- SM 9.0 = Compute Capability 9.0 (e.g., H100)

### 2. Why Device Must Be Set Before Deserialization

TensorRT's Myelin compiler generates device-specific code during engine building. When deserializing an engine, TensorRT needs to know the target device's SM version to properly load and initialize the compiled kernels. If the current CUDA device doesn't match the engine's target SM version, you'll get a mismatch error.

### 3. Engine Portability

TensorRT engines are **NOT portable** across different GPU architectures (different SM versions). An engine built for SM 8.6 will not work correctly on SM 7.5 and vice versa. Always build separate engines for each GPU architecture in your system.

### 4. Why `cudaDeviceReset()` Seems to Work

Calling `cudaDeviceReset()` between engine deserializations may appear to solve the problem, but it:
- Destroys ALL CUDA contexts and resources on the current device
- Invalidates previously allocated memory and TensorRT objects
- Is NOT a proper solution for multi-GPU scenarios
- Can lead to crashes and undefined behavior

## Best Practices for Multi-GPU Inference

### 1. Build Separate Engines

```bash
# For each GPU in your system
for device_id in 0 1 2 3; do
    trtexec --onnx=model.onnx \
            --saveEngine=engine_gpu${device_id}.engine \
            --device=${device_id}
done
```

### 2. Initialize Contexts Correctly

```cpp
struct GpuContext {
    int deviceId;
    std::unique_ptr<IRuntime> runtime;
    std::unique_ptr<ICudaEngine> engine;
    std::unique_ptr<IExecutionContext> context;
};

std::vector<GpuContext> initializeGpus(const std::vector<std::string>& enginePaths) {
    std::vector<GpuContext> contexts;
    
    for (size_t i = 0; i < enginePaths.size(); ++i) {
        GpuContext ctx;
        ctx.deviceId = i;
        
        // CRITICAL: Set device before TensorRT operations
        cudaSetDevice(ctx.deviceId);
        
        // Load engine data
        std::vector<char> engineData = loadEngineFile(enginePaths[i]);
        
        // Create runtime and deserialize engine
        ctx.runtime.reset(createInferRuntime(logger));
        ctx.engine.reset(ctx.runtime->deserializeCudaEngine(
            engineData.data(), engineData.size()));
        
        // Create execution context
        ctx.context.reset(ctx.engine->createExecutionContext());
        
        contexts.push_back(std::move(ctx));
    }
    
    return contexts;
}
```

### 3. Run Inference on Specific GPU

```cpp
void runInference(GpuContext& ctx, const InputData& input, OutputData& output) {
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
    
    // Copy output from GPU
    cudaMemcpy(output.data(), deviceOutput, outputSize, cudaMemcpyDeviceToHost);
    
    // Cleanup
    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);
    cudaFree(deviceInput);
    cudaFree(deviceOutput);
}
```

### 4. Parallel Inference on Multiple GPUs

```cpp
void parallelInference(std::vector<GpuContext>& contexts,
                      const std::vector<InputData>& inputs,
                      std::vector<OutputData>& outputs) {
    std::vector<std::thread> threads;
    
    for (size_t i = 0; i < contexts.size(); ++i) {
        threads.emplace_back([&, i]() {
            runInference(contexts[i], inputs[i], outputs[i]);
        });
    }
    
    for (auto& thread : threads) {
        thread.join();
    }
}
```

## Troubleshooting

### Error: "Compiled assuming that device 0 was SM X, but device 0 is SM Y"

**Cause:** You're trying to use an engine built for one SM version on a GPU with a different SM version, or you didn't call `cudaSetDevice()` before deserializing the engine.

**Solution:**
1. Ensure you build separate engines for each GPU
2. Call `cudaSetDevice(deviceId)` BEFORE deserializing each engine
3. Verify the engine file matches the target GPU

### Error: "Failed to deserialize engine"

**Cause:** The engine file may be corrupted, or there's a TensorRT version mismatch.

**Solution:**
1. Rebuild the engine with the same TensorRT version you're using for inference
2. Verify the engine file is not corrupted
3. Check that the engine was built for the correct GPU architecture

### Performance Issues

**Cause:** Engines may not be optimized for their target GPUs.

**Solution:**
1. Build engines with appropriate optimization flags
2. Use `--best` flag in trtexec for maximum performance
3. Consider using timing caches for consistent performance

## Additional Resources

- [TensorRT Developer Guide - Multi-GPU](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [TensorRT Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/index.html)
- [CUDA Multi-GPU Programming](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#multi-device-system)

## License

This sample is licensed under the Apache 2.0 license. See the LICENSE file for details.

## Related GitHub Issues

- Issue #4526: TensorRT Engine Fails to Create Context Simultaneously on Multiple GPUs
