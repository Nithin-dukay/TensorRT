# TensorRT Memory Management Best Practices

## Overview

This guide provides best practices for managing GPU memory when building and running TensorRT engines, particularly in memory-constrained environments like NVIDIA T4 GPUs (15GB VRAM).

**Related**: GitHub Issue #4582 - OOM errors during engine build on T4 GPUs with TensorRT 10.12

## Table of Contents

1. [Understanding TensorRT Memory Usage](#understanding-tensorrt-memory-usage)
2. [Common Causes of OOM Errors](#common-causes-of-oom-errors)
3. [Best Practices for Engine Building](#best-practices-for-engine-building)
4. [Memory-Efficient Configuration](#memory-efficient-configuration)
5. [Sequential Engine Builds](#sequential-engine-builds)
6. [Monitoring and Debugging](#monitoring-and-debugging)
7. [GPU-Specific Recommendations](#gpu-specific-recommendations)

## Understanding TensorRT Memory Usage

TensorRT uses GPU memory in several ways during engine building:

### 1. Workspace Memory
- Used for intermediate computations during layer execution
- Configurable via `set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, size)`
- Default can be very large (4GB+)

### 2. Model Weights
- ONNX model weights loaded into GPU memory
- Size depends on model architecture
- Temporarily duplicated during optimization

### 3. Timing Cache
- Stores performance measurements for different tactics
- Grows during engine builds
- Can be reused across builds

### 4. Compilation Cache
- Stores compiled kernels
- Reduces build time for subsequent builds
- Consumes GPU memory

### 5. Intermediate Buffers
- Created during ONNX parsing and network optimization
- Automatically managed by TensorRT
- Can cause memory spikes

## Common Causes of OOM Errors

### 1. Excessive Workspace Size
**Problem**: Default workspace size may be too large for your GPU.

**Solution**:
```python
config = builder.create_builder_config()
# For T4 (15GB), use 2GB workspace
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 * (1 << 30))
```

### 2. Memory Fragmentation
**Problem**: Sequential builds without cleanup cause fragmentation.

**Solution**:
```python
import gc

# After each engine build
del engine
del builder
del network
gc.collect()

# If using PyTorch
torch.cuda.empty_cache()
```

### 3. Accumulated Cache Data
**Problem**: Timing and compilation caches grow over time.

**Solution**:
```python
# Periodically clear caches
import os
if os.path.exists("timing.cache"):
    os.remove("timing.cache")
```

### 4. Large ONNX Models
**Problem**: Models with many parameters consume significant memory during parsing.

**Solution**:
- Use external data format for large ONNX models
- Enable FP16 to reduce memory footprint
- Consider model pruning or quantization

### 5. Multiple Optimization Profiles
**Problem**: Each profile increases memory usage.

**Solution**:
- Use minimal number of profiles
- Combine similar shapes into single profile

## Best Practices for Engine Building

### 1. Set Explicit Memory Limits

Always set workspace memory limits based on your GPU:

```python
import tensorrt as trt

builder = trt.Builder(logger)
config = builder.create_builder_config()

# GPU-specific limits
GPU_WORKSPACE_LIMITS = {
    "T4": 2 * (1 << 30),      # 2GB for T4
    "V100": 4 * (1 << 30),    # 4GB for V100
    "A100": 8 * (1 << 30),    # 8GB for A100
}

# Set appropriate limit
config.set_memory_pool_limit(
    trt.MemoryPoolType.WORKSPACE,
    GPU_WORKSPACE_LIMITS["T4"]
)
```

### 2. Use Timing Cache

Reuse timing cache across builds to reduce memory usage:

```python
def setup_timing_cache(config, cache_path):
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            cache_data = f.read()
        timing_cache = config.create_timing_cache(cache_data)
        config.set_timing_cache(timing_cache, ignore_mismatch=True)

def save_timing_cache(config, cache_path):
    timing_cache = config.get_timing_cache()
    with open(cache_path, "wb") as f:
        f.write(memoryview(timing_cache.serialize()))
```

### 3. Enable FP16 for Memory Savings

FP16 reduces memory usage by ~50%:

```python
if config.platform_has_fast_fp16:
    config.set_flag(trt.BuilderFlag.FP16)
```

### 4. Disable Unnecessary Tactics

Reduce memory usage by disabling unused tactics:

```python
# Disable cuDNN tactics if not needed
tactic_sources = config.get_tactic_sources()
tactic_sources &= ~(1 << int(trt.TacticSource.CUDNN))
config.set_tactic_sources(tactic_sources)
```

### 5. Implement Retry Logic

Handle transient OOM errors with retry:

```python
def build_engine_with_retry(onnx_path, max_retries=3):
    for attempt in range(max_retries):
        try:
            # Reduce workspace on retry
            workspace_gb = 2.0 * (0.7 ** attempt)
            engine = build_engine(onnx_path, workspace_gb)
            return engine
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                if attempt < max_retries - 1:
                    cleanup_gpu_memory()
                    continue
            raise
    return None
```

## Memory-Efficient Configuration

### Complete Example

```python
import tensorrt as trt
import gc
import os

def build_memory_efficient_engine(onnx_path, engine_path):
    """Build TensorRT engine with memory-efficient settings."""
    
    # Initialize
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    config = builder.create_builder_config()
    
    try:
        # 1. Set workspace limit (2GB for T4)
        config.set_memory_pool_limit(
            trt.MemoryPoolType.WORKSPACE,
            2 * (1 << 30)
        )
        
        # 2. Enable FP16 if supported
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        
        # 3. Setup timing cache
        cache_path = "timing.cache"
        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                cache = config.create_timing_cache(f.read())
                config.set_timing_cache(cache, ignore_mismatch=True)
        
        # 4. Parse ONNX
        with open(onnx_path, "rb") as f:
            if not parser.parse(f.read()):
                raise RuntimeError("Failed to parse ONNX")
        
        # 5. Build engine
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine is None:
            raise RuntimeError("Failed to build engine")
        
        # 6. Save timing cache
        timing_cache = config.get_timing_cache()
        with open(cache_path, "wb") as f:
            f.write(memoryview(timing_cache.serialize()))
        
        # 7. Save engine
        with open(engine_path, "wb") as f:
            f.write(serialized_engine)
        
        # 8. Deserialize for use
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(serialized_engine)
        
        return engine
        
    finally:
        # 9. Cleanup
        del parser
        del network
        del config
        del builder
        gc.collect()
```

## Sequential Engine Builds

When building multiple engines sequentially (common in pipelines):

### 1. Proper Cleanup Between Builds

```python
def build_multiple_engines(onnx_paths):
    engines = []
    
    for onnx_path in onnx_paths:
        # Build engine
        engine = build_engine(onnx_path)
        engines.append(engine)
        
        # Critical: Cleanup between builds
        gc.collect()
        
        # If using PyTorch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        # Give system time to release memory
        import time
        time.sleep(0.5)
    
    return engines
```

### 2. Serialize Engines Immediately

Don't keep all engines in memory:

```python
def build_and_save_engines(onnx_paths, engine_dir):
    for onnx_path in onnx_paths:
        engine_path = os.path.join(
            engine_dir,
            os.path.basename(onnx_path).replace(".onnx", ".engine")
        )
        
        # Build and save
        engine = build_engine(onnx_path)
        with open(engine_path, "wb") as f:
            f.write(engine.serialize())
        
        # Immediately release
        del engine
        gc.collect()
```

### 3. Use Process Isolation

For maximum reliability, build each engine in a separate process:

```python
from multiprocessing import Process

def build_engine_process(onnx_path, engine_path):
    engine = build_engine(onnx_path)
    with open(engine_path, "wb") as f:
        f.write(engine.serialize())

def build_engines_isolated(onnx_paths, engine_paths):
    for onnx_path, engine_path in zip(onnx_paths, engine_paths):
        p = Process(target=build_engine_process, args=(onnx_path, engine_path))
        p.start()
        p.join()  # Wait for completion
```

## Monitoring and Debugging

### 1. Monitor GPU Memory

```python
import subprocess

def get_gpu_memory():
    """Get GPU memory usage in MB."""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True
    )
    used, total = map(int, result.stdout.strip().split(","))
    return used, total

# Log before and after
used_before, total = get_gpu_memory()
print(f"GPU Memory before: {used_before}MB / {total}MB")

engine = build_engine(onnx_path)

used_after, _ = get_gpu_memory()
print(f"GPU Memory after: {used_after}MB / {total}MB")
print(f"Memory increase: {used_after - used_before}MB")
```

### 2. Use PyCUDA for Detailed Monitoring

```python
import pycuda.driver as cuda
import pycuda.autoinit

def log_gpu_memory(prefix=""):
    free, total = cuda.mem_get_info()
    used = total - free
    print(f"{prefix}GPU Memory: {used/(1024**2):.1f}MB / {total/(1024**2):.1f}MB "
          f"({100*used/total:.1f}% used)")

log_gpu_memory("Before build: ")
engine = build_engine(onnx_path)
log_gpu_memory("After build: ")
```

### 3. Enable TensorRT Logging

```python
logger = trt.Logger(trt.Logger.VERBOSE)
# This will show detailed memory allocation info
```

### 4. Check for Memory Leaks

```python
import tracemalloc

tracemalloc.start()

# Your engine building code
engine = build_engine(onnx_path)

current, peak = tracemalloc.get_traced_memory()
print(f"Current memory: {current / 1024**2:.1f}MB")
print(f"Peak memory: {peak / 1024**2:.1f}MB")

tracemalloc.stop()
```

## GPU-Specific Recommendations

### NVIDIA T4 (15GB VRAM)

```python
# Conservative settings for T4
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 * (1 << 30))  # 2GB
config.set_flag(trt.BuilderFlag.FP16)  # Enable FP16
# Avoid building very large models without optimization
```

### NVIDIA V100 (16/32GB VRAM)

```python
# Moderate settings for V100
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * (1 << 30))  # 4GB
config.set_flag(trt.BuilderFlag.FP16)  # Optional
```

### NVIDIA A100 (40/80GB VRAM)

```python
# Generous settings for A100
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 * (1 << 30))  # 8GB
# Can handle larger models and more optimization profiles
```

## Docker Considerations

When running in Docker containers:

### 1. Use Appropriate Base Image

```dockerfile
# Use devel image for better memory management tools
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

# Not: nvidia/cuda:12.8.1-runtime-ubuntu22.04
```

### 2. Set GPU Memory Limits

```bash
# Limit GPU memory available to container
docker run --gpus '"device=0,memory=12GB"' your_image
```

### 3. Monitor Container Memory

```bash
# In another terminal
docker stats container_name
```

## Troubleshooting

### Issue: Random OOM Errors (1 in 30 builds)

**Cause**: Memory fragmentation or race conditions

**Solution**:
1. Add explicit cleanup between builds
2. Implement retry logic with memory cleanup
3. Use process isolation for each build
4. Reduce workspace size

### Issue: OOM During ONNX Parsing

**Cause**: Large model with many weights

**Solution**:
1. Use ONNX external data format
2. Increase host RAM
3. Enable FP16 mode
4. Consider model optimization (pruning, quantization)

### Issue: OOM on First Build Only

**Cause**: Initial cache allocation

**Solution**:
1. Pre-allocate caches with smaller dummy model
2. Increase workspace gradually
3. Clear existing caches before build

### Issue: Gradual Memory Increase Over Multiple Builds

**Cause**: Memory leak or incomplete cleanup

**Solution**:
1. Use process isolation
2. Add explicit `del` statements
3. Call `gc.collect()` after each build
4. Check for circular references

## Summary Checklist

- [ ] Set explicit workspace memory limits
- [ ] Enable FP16 if supported
- [ ] Use timing cache for faster builds
- [ ] Implement proper cleanup between builds
- [ ] Add retry logic for transient OOM errors
- [ ] Monitor GPU memory usage
- [ ] Use process isolation for critical pipelines
- [ ] Test with multiple sequential builds
- [ ] Document memory requirements for your models
- [ ] Consider model optimization techniques

## Additional Resources

- [TensorRT Developer Guide - Memory Management](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [TensorRT Best Practices Guide](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/index.html)
- [NVIDIA GPU Memory Management](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#memory-management)
- [TensorRT Python API Reference](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/index.html)

## Contributing

If you discover additional best practices or solutions, please contribute to this document or open an issue on GitHub.
