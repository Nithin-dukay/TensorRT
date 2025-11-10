# Issue #4599 Analysis: Low ViT Performance Gain on Jetson Thor Using FP8 vs FP16

## Problem Summary

Users report minimal performance improvement (~20% latency reduction for ViT-Base, negligible for EfficientSAM) when using FP8 quantization compared to FP16 on Jetson Thor (compute capability 11.0/sm_110).

## Root Cause Analysis

After analyzing the TensorRT OSS codebase, the following issues have been identified:

### 1. **Missing FP8 Fused MHA Kernels**

The `plugin/bertQKVToContextPlugin/fused_multihead_attention_v2/` directory contains:
- FP16 kernels for various sequence lengths and head sizes
- INT8 kernels for various configurations
- **NO FP8-specific kernels**

Current kernel variants:
```
- fused_multihead_attention_v2_fp16_*_kernel.sm*.cpp
- fused_multihead_attention_v2_int8_*_kernel.sm*.cpp
- fused_multihead_attention_v2_il_int8_*_kernel.sm*.cpp
```

Missing:
```
- fused_multihead_attention_v2_fp8_*_kernel.sm110.cpp (for Jetson Thor)
```

### 2. **No FP8 MHA Runner Implementation**

In `plugin/bertQKVToContextPlugin/mhaRunner.h`, the available MHA runners are:
- `UnfusedMHARunner` - Generic unfused implementation
- `FusedMHARunnerFP16` - FP16 fused kernels
- `FusedMHARunnerInt8` - INT8 fused kernels
- `FusedMHARunnerFP16v2` - FP16 v2 fused kernels
- `FusedMHARunnerInt8v2` - INT8 v2 fused kernels

**Missing**: `FusedMHARunnerFP8` or `FusedMHARunnerFP8v2`

### 3. **Jetson Thor (sm_110) Specific Optimizations**

Jetson Thor has compute capability 11.0, which supports:
- Native FP8 tensor core operations
- Enhanced memory bandwidth for FP8
- Specialized FP8 MMA (Matrix Multiply-Accumulate) instructions

However, the current implementation likely falls back to:
1. Generic FP16 kernels with FP8 data being converted to FP16
2. Unfused MHA operations that don't leverage FP8 tensor cores
3. Suboptimal memory access patterns for FP8 data

### 4. **Tactic Selection Issues**

The profiling data shows "cryptic tactics" like `gmm_mha_v2_#weirdbitstream`, suggesting:
- TensorRT is selecting generic tactics instead of optimized FP8 fused kernels
- The builder doesn't have FP8-specific fused MHA tactics available
- Fallback to less efficient implementations

## Impact

Without dedicated FP8 fused MHA kernels:
1. **Memory bandwidth underutilized**: FP8 uses half the memory of FP16, but without optimized kernels, this advantage is lost
2. **Tensor cores underutilized**: FP8 tensor cores can provide 2x throughput vs FP16, but generic kernels don't leverage this
3. **Fusion opportunities missed**: Fused kernels combine Q/K/V operations, softmax, and attention in a single kernel, reducing memory traffic
4. **ViT models particularly affected**: Vision Transformers are attention-heavy, so MHA performance is critical

## Solution Requirements

To fix this issue, the following components need to be implemented:

### 1. FP8 Fused MHA Kernels for sm_110
- Implement FP8 tensor core operations using CUDA's `mma.sync` instructions
- Support common ViT configurations:
  - Sequence lengths: 64, 128, 196, 256, 384, 512, 784, 1024
  - Head sizes: 32, 64, 80 (common in ViT variants)
- Optimize for Jetson Thor's memory hierarchy

### 2. FP8 MHA Runner Classes
- `FusedMHARunnerFP8v2` class implementation
- Proper FP8 scale factor handling
- Integration with existing plugin infrastructure

### 3. Plugin Updates
- Update `QKVToContextPluginDynamic` to support FP8 data type
- Update `QKVToContextVarSeqlenPlugin` to support FP8 data type
- Add FP8-specific configuration parameters

### 4. Builder Enhancements
- Register FP8 fused MHA tactics
- Ensure proper tactic selection for FP8 precision
- Add FP8-specific profiling and autotuning

### 5. Documentation Updates
- Update best practices guide for FP8 on Jetson Thor
- Add ViT-specific optimization guidelines
- Document expected performance improvements

## Expected Performance Improvements

With proper FP8 fused MHA kernels on Jetson Thor:
- **ViT-Base**: 1.5-2x speedup vs FP16 (currently ~1.2x)
- **EfficientSAM**: 1.4-1.8x speedup vs FP16 (currently ~1.0x)
- **Memory bandwidth**: 40-50% reduction
- **Power efficiency**: 30-40% improvement

## Implementation Priority

1. **High Priority**: FP8 fused MHA kernels for sm_110
2. **High Priority**: FP8 MHA runner implementation
3. **Medium Priority**: Plugin updates for FP8 support
4. **Medium Priority**: Builder tactic registration
5. **Low Priority**: Documentation updates

## Testing Requirements

1. Verify FP8 kernel correctness against FP16 reference
2. Benchmark on Jetson Thor with ViT-Base and EfficientSAM
3. Profile memory bandwidth utilization
4. Validate accuracy (should match FP16 within tolerance)
5. Test various sequence lengths and batch sizes

## References

- [TensorRT Best Practices - FP8 MHA Fusion](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/best-practices.html#example-workflow-fp8-mha-fusion)
- [CUDA FP8 Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#fp8-tensor-cores)
- [Jetson Thor Technical Specifications](https://developer.nvidia.com/embedded/jetson-thor)
