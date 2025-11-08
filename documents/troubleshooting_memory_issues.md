# Troubleshooting Memory Issues in TensorRT Engine Building

## Issue #4594: Memory Allocation Failures and Missing Node Implementations

### Problem Description

When building TensorRT engines from ONNX models (particularly large models like LLaVA 7B), users may encounter errors such as:

```
[W] [TRT] Requested amount of GPU memory (26429388928 bytes) could not be allocated. 
    There may not be enough free memory for allocation to succeed.
[E] Error[9]: Error Code: 9: Skipping tactic 0x0000000000000000 due to exception 
    [region-alloc.cpp:allocate:60] 26429388928-byte region '__mye346323-consts' allocation failed.
[E] Error[10]: IBuilder::buildSerializedNetworkToStream: Error Code 10: Internal Error 
    (Could not find any implementation for node {ForeignNode[/model/Unsqueeze + /model/Unsqueeze_1.../Cast]}. 
    In computeCosts at optimizer/common/tactic/optimizer.cpp:4115)
```

### Root Causes

This error typically occurs due to one or both of the following reasons:

1. **Insufficient GPU Memory**: The builder requires more GPU memory than is available on the device during the engine building phase.

2. **Memory Pool Limitations**: TensorRT uses different memory pools (workspace, DLA SRAM, etc.) with default size limits that may be insufficient for large models.

3. **Optimization Level**: Higher builder optimization levels (default is 3) explore more tactics, which requires more memory during the build process.

4. **Tactic Selection**: TensorRT tries multiple implementation tactics for operations, and some may require excessive memory.

### Solutions

#### Solution 1: Reduce Builder Optimization Level

The `--builderOptimizationLevel` flag controls how aggressively TensorRT optimizes the engine. Lower values use less memory during building:

```bash
trtexec --onnx=llava.onnx \
        --saveEngine=llava.engine \
        --builderOptimizationLevel=0
```

Valid values: 0-5 (default: 3)
- Level 0: Fastest build time, least memory usage, may result in slower inference
- Level 5: Slowest build time, most memory usage, best inference performance

**Recommendation**: Start with level 0 or 1 for large models, then gradually increase if memory permits.

#### Solution 2: Limit Workspace Memory Pool Size

Control the workspace memory pool size to prevent TensorRT from attempting to allocate more memory than available:

```bash
trtexec --onnx=llava.onnx \
        --saveEngine=llava.engine \
        --memPoolSize=workspace:4G \
        --builderOptimizationLevel=1
```

The `--memPoolSize` flag accepts the following memory pools:
- `workspace`: GPU memory for intermediate buffers (most important for this issue)
- `dlaSRAM`: Fast software-managed RAM for DLA
- `dlaLocalDRAM`: Host RAM for DLA intermediate tensors
- `dlaGlobalDRAM`: Host RAM for DLA weights and metadata
- `tacticSharedMem`: Shared memory for tactics

**Size Suffixes**: K, M, G (base-2: KiB, MiB, GiB)

**Example with multiple pools**:
```bash
trtexec --onnx=model.onnx \
        --saveEngine=model.engine \
        --memPoolSize=workspace:2G,tacticSharedMem:48K
```

#### Solution 3: Use FP16 or INT8 Precision

Reducing precision can significantly decrease memory requirements:

```bash
# FP16 precision (half the memory of FP32)
trtexec --onnx=llava.onnx \
        --saveEngine=llava_fp16.engine \
        --fp16 \
        --memPoolSize=workspace:4G \
        --builderOptimizationLevel=1

# INT8 precision (quarter the memory of FP32, requires calibration)
trtexec --onnx=llava.onnx \
        --saveEngine=llava_int8.engine \
        --int8 \
        --memPoolSize=workspace:2G \
        --builderOptimizationLevel=1
```

#### Solution 4: Limit Tactic Sources

Disable certain tactic sources to reduce the number of implementations TensorRT tries:

```bash
trtexec --onnx=llava.onnx \
        --saveEngine=llava.engine \
        --tacticSources=-CUDNN,-CUBLAS_LT \
        --memPoolSize=workspace:4G \
        --builderOptimizationLevel=1
```

Available tactic sources:
- `CUBLAS`: NVIDIA cuBLAS library
- `CUBLAS_LT`: NVIDIA cuBLAS-LT library
- `CUDNN`: NVIDIA cuDNN library
- `EDGE_MASK_CONVOLUTIONS`: Edge mask convolution tactics
- `JIT_CONVOLUTIONS`: JIT-compiled convolutions

Use `+` to enable and `-` to disable specific sources.

#### Solution 5: Limit Maximum Number of Tactics

Reduce the number of tactics TensorRT evaluates:

```bash
trtexec --onnx=llava.onnx \
        --saveEngine=llava.engine \
        --maxTactics=10 \
        --memPoolSize=workspace:4G \
        --builderOptimizationLevel=1
```

Default value is -1 (TensorRT decides). Lower values speed up building and reduce memory usage.

#### Solution 6: Build on a System with More GPU Memory

If possible, build the engine on a system with more GPU memory (e.g., A100 with 40GB or 80GB), then deploy the built engine to the target system (RTX 3090 with 24GB). The engine file is portable across GPUs with the same compute capability.

```bash
# On high-memory system (e.g., A100)
trtexec --onnx=llava.onnx \
        --saveEngine=llava.engine \
        --builderOptimizationLevel=3

# Copy llava.engine to RTX 3090 system and run inference
trtexec --loadEngine=llava.engine
```

#### Solution 7: Use Timing Cache

Enable timing cache to avoid re-evaluating tactics across builds:

```bash
# First build (creates cache)
trtexec --onnx=llava.onnx \
        --saveEngine=llava.engine \
        --timingCacheFile=timing.cache \
        --memPoolSize=workspace:4G \
        --builderOptimizationLevel=1

# Subsequent builds (reuses cache)
trtexec --onnx=llava_modified.onnx \
        --saveEngine=llava_modified.engine \
        --timingCacheFile=timing.cache \
        --memPoolSize=workspace:4G \
        --builderOptimizationLevel=1
```

### Recommended Command for RTX 3090 (24GB VRAM)

For large models like LLaVA 7B on RTX 3090:

```bash
trtexec --onnx=llava.onnx \
        --saveEngine=llava.engine \
        --fp16 \
        --memPoolSize=workspace:8G \
        --builderOptimizationLevel=1 \
        --maxTactics=20 \
        --timingCacheFile=llava_timing.cache
```

### Debugging Steps

1. **Check Available GPU Memory**:
   ```bash
   nvidia-smi
   ```

2. **Monitor Memory During Build**:
   ```bash
   # In another terminal
   watch -n 1 nvidia-smi
   ```

3. **Enable Memory Monitoring**:
   ```bash
   trtexec --onnx=model.onnx \
           --saveEngine=model.engine \
           --monitorMemory
   ```

4. **Inspect ONNX Model**:
   ```bash
   # Using Polygraphy (included in TensorRT)
   polygraphy inspect model model.onnx --show layers
   ```

5. **Test with Smaller Batch Size**:
   If the model has dynamic batch dimensions, try building with smaller shapes:
   ```bash
   trtexec --onnx=model.onnx \
           --saveEngine=model.engine \
           --minShapes=input:1x3x224x224 \
           --optShapes=input:1x3x224x224 \
           --maxShapes=input:4x3x224x224
   ```

### Understanding the Error Messages

#### "Could not find any implementation for node"

This error often appears as a **secondary symptom** of memory allocation failures. When TensorRT cannot allocate enough memory to evaluate tactics for a node, it may report that no implementation was found. The actual issue is usually memory-related, not a missing operator implementation.

**Key indicators**:
- The error appears after memory allocation warnings
- The node mentioned (e.g., Unsqueeze, Cast) is a standard ONNX operator that TensorRT supports
- The error mentions "ForeignNode" which indicates a fused subgraph

#### "region allocation failed"

This indicates that TensorRT's memory allocator could not allocate a contiguous block of GPU memory of the requested size. This can happen even if there is technically enough free memory due to fragmentation.

### Environment-Specific Considerations

#### CUDA Version Compatibility
- TensorRT 10.13.3 supports CUDA 12.9 and 13.0
- Ensure your CUDA version matches the TensorRT build

#### cuDNN Version
- TensorRT 10.13.3 requires cuDNN 8.9.x
- Verify cuDNN installation: `ldconfig -p | grep cudnn`

#### Driver Version
- NVIDIA Driver 580.82.07 is compatible
- Minimum driver version for CUDA 13.0: 545.23.06

### Additional Resources

- [TensorRT Developer Guide - Memory Management](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#memory)
- [TensorRT Best Practices Guide](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/index.html)
- [trtexec Documentation](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#trtexec)
- [ONNX-TensorRT Parser](https://github.com/onnx/onnx-tensorrt)

### Summary

For the specific issue reported (#4594) with LLaVA 7B on RTX 3090:

1. The error is primarily a **memory allocation issue**, not a missing operator
2. The "Could not find any implementation" error is a consequence of memory exhaustion
3. **Recommended solution**: Use the command provided in "Recommended Command for RTX 3090" section
4. If that fails, consider building on a system with more GPU memory or further reducing the workspace size and optimization level

### Quick Reference Table

| Symptom | Solution | Command Flag |
|---------|----------|--------------|
| Out of memory during build | Reduce workspace size | `--memPoolSize=workspace:4G` |
| Build takes too long | Lower optimization level | `--builderOptimizationLevel=0` |
| Need faster inference | Use FP16 | `--fp16` |
| Reduce memory usage | Use INT8 | `--int8` |
| Too many tactics tried | Limit tactics | `--maxTactics=10` |
| Specific library issues | Disable tactic source | `--tacticSources=-CUDNN` |
| Repeated builds | Use timing cache | `--timingCacheFile=cache.bin` |
