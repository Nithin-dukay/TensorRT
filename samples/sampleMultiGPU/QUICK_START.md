# Quick Start Guide: Multi-GPU Inference with Different SM Versions

## The Problem

You have multiple GPUs with different architectures and get this error:
```
ERROR: ICudaEngine::createExecutionContext: Error Code 1: Myelin 
([::0] Compiled assuming that device 0 was SM 75, but device 0 is SM 86.)
```

## The Solution (TL;DR)

**Call `cudaSetDevice()` BEFORE deserializing each engine!**

## Quick Fix

### ❌ Wrong (Causes Error)
```cpp
// Set device once
cudaSetDevice(0);

// Deserialize both engines
auto engine0 = runtime0->deserializeCudaEngine(data0, size0);  // OK
auto engine1 = runtime1->deserializeCudaEngine(data1, size1);  // ERROR!
```

### ✅ Correct (Works!)
```cpp
// Set device for GPU 0
cudaSetDevice(0);
auto engine0 = runtime0->deserializeCudaEngine(data0, size0);  // OK

// Set device for GPU 1
cudaSetDevice(1);
auto engine1 = runtime1->deserializeCudaEngine(data1, size1);  // OK!
```

## Step-by-Step

### 1. Build Engines (One Per GPU)
```bash
# GPU 0 (e.g., RTX 3060)
trtexec --onnx=model.onnx --saveEngine=gpu0.engine --device=0

# GPU 1 (e.g., RTX 2080 Ti)
trtexec --onnx=model.onnx --saveEngine=gpu1.engine --device=1
```

### 2. Initialize Contexts Correctly
```cpp
#include <cuda_runtime.h>
#include "NvInfer.h"

// GPU 0
cudaSetDevice(0);  // ← CRITICAL!
auto runtime0 = createInferRuntime(logger);
auto engine0 = runtime0->deserializeCudaEngine(data0, size0);
auto context0 = engine0->createExecutionContext();

// GPU 1
cudaSetDevice(1);  // ← CRITICAL!
auto runtime1 = createInferRuntime(logger);
auto engine1 = runtime1->deserializeCudaEngine(data1, size1);
auto context1 = engine1->createExecutionContext();
```

### 3. Run Inference
```cpp
// Inference on GPU 0
cudaSetDevice(0);
context0->enqueueV3(stream0);

// Inference on GPU 1
cudaSetDevice(1);
context1->enqueueV3(stream1);
```

## Complete Example

See `sampleMultiGPU.cpp` for a full working example.

## Common Mistakes

### ❌ Using `cudaDeviceReset()`
```cpp
// DON'T DO THIS!
cudaSetDevice(0);
auto engine0 = runtime0->deserializeCudaEngine(data0, size0);
cudaDeviceReset();  // ← Destroys everything!
cudaSetDevice(1);
auto engine1 = runtime1->deserializeCudaEngine(data1, size1);
```
**Why it's wrong:** Destroys all CUDA resources, invalidates engine0.

### ❌ Reusing Engines Across GPUs
```cpp
// DON'T DO THIS!
cudaSetDevice(0);
auto engine = runtime->deserializeCudaEngine(data, size);

cudaSetDevice(1);
// Trying to use engine built for GPU 0 on GPU 1
auto context = engine->createExecutionContext();  // ERROR!
```
**Why it's wrong:** Engines are not portable across different SM versions.

## Key Rules

1. **One engine per GPU architecture** (different SM versions need different engines)
2. **Set device before deserializing** each engine
3. **Set device before creating** each context
4. **Set device before running** inference on each GPU

## Need More Help?

- **Full Documentation:** See `README.md` in this directory
- **Technical Details:** See `/documents/multi_gpu_different_sm_versions.md`
- **Sample Code:** See `sampleMultiGPU.cpp`

## Quick Reference

| Action | Required Before |
|--------|----------------|
| Deserialize engine | `cudaSetDevice(deviceId)` |
| Create context | `cudaSetDevice(deviceId)` |
| Run inference | `cudaSetDevice(deviceId)` |
| Allocate memory | `cudaSetDevice(deviceId)` |

## That's It!

Just remember: **Set the device before TensorRT operations!**

For more details, see the full README.md.
