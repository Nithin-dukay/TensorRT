# Issue #4599 Solution: FP8 Fused MHA Support for Jetson Thor

## Overview

This document provides a comprehensive solution to enable high-performance FP8 fused Multi-Head Attention (MHA) kernels for Jetson Thor (sm_110), addressing the performance gap between FP8 and FP16 inference for Vision Transformer models.

## Solution Architecture

### Phase 1: FP8 Kernel Implementation

#### 1.1 Create FP8 Fused MHA Kernel Templates

Create new kernel files in `plugin/bertQKVToContextPlugin/fused_multihead_attention_v2/`:

```
fused_multihead_attention_v2_fp8_64_64_kernel.sm110.cpp
fused_multihead_attention_v2_fp8_96_64_kernel.sm110.cpp
fused_multihead_attention_v2_fp8_128_64_kernel.sm110.cpp
fused_multihead_attention_v2_fp8_196_64_kernel.sm110.cpp  # ViT-specific
fused_multihead_attention_v2_fp8_256_64_kernel.sm110.cpp
fused_multihead_attention_v2_fp8_384_64_kernel.sm110.cpp
fused_multihead_attention_v2_fp8_512_64_kernel.sm110.cpp
fused_multihead_attention_v2_fp8_784_64_kernel.sm110.cpp  # ViT-specific
fused_multihead_attention_v2_fp8_1024_64_kernel.sm110.cpp
```

#### 1.2 Key Kernel Features

**FP8 Tensor Core Operations:**
```cuda
// Use native FP8 tensor core instructions
// sm_110 supports __nv_fp8_e4m3 and __nv_fp8_e5m2 types
#include <cuda_fp8.h>

// Example MMA operation for FP8
__device__ void fp8_mma_sync(
    float* d,                    // Output accumulator (FP32)
    const __nv_fp8_e4m3* a,     // Input A (FP8 E4M3)
    const __nv_fp8_e4m3* b,     // Input B (FP8 E4M3)
    const float* c,              // Input C (FP32)
    const float scale_a,         // Scale factor for A
    const float scale_b          // Scale factor for B
) {
    // Use PTX mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}
```

**Optimized Memory Access:**
```cuda
// Coalesced FP8 loads with proper alignment
__device__ void load_fp8_qkv(
    __nv_fp8_e4m3* smem_q,
    __nv_fp8_e4m3* smem_k,
    __nv_fp8_e4m3* smem_v,
    const __nv_fp8_e4m3* gmem_qkv,
    int tid, int stride
) {
    // Load 16 bytes (16 FP8 values) per thread
    uint4 data = *reinterpret_cast<const uint4*>(gmem_qkv + tid * 16);
    
    // Distribute to Q, K, V shared memory
    // Optimized layout for tensor core access
    *reinterpret_cast<uint4*>(smem_q + tid * 16) = data;
}
```

**Fused Softmax with FP8:**
```cuda
// Fused softmax that maintains FP32 precision for stability
__device__ void fused_softmax_fp8(
    float* output,              // FP32 output for numerical stability
    const __nv_fp8_e4m3* qk,   // FP8 Q*K^T result
    const float scale,          // Softmax scale (1/sqrt(d))
    int seq_len
) {
    // Compute max in FP32
    float max_val = -FLT_MAX;
    for (int i = 0; i < seq_len; i++) {
        float val = __half2float(__nv_cvt_fp8_to_halfraw(qk[i])) * scale;
        max_val = fmaxf(max_val, val);
    }
    
    // Compute exp and sum in FP32
    float sum = 0.0f;
    for (int i = 0; i < seq_len; i++) {
        float val = __half2float(__nv_cvt_fp8_to_halfraw(qk[i])) * scale;
        output[i] = expf(val - max_val);
        sum += output[i];
    }
    
    // Normalize
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < seq_len; i++) {
        output[i] *= inv_sum;
    }
}
```

### Phase 2: FP8 MHA Runner Implementation

#### 2.1 Add FP8 Runner Class to mhaRunner.h

```cpp
class FusedMHARunnerFP8v2 : public MHARunner
{
public:
    FusedMHARunnerFP8v2(
        int32_t const numHeads, 
        int32_t const sm,
        float const scaleQKV,      // FP8 scale for QKV input
        float const scaleOutput,   // FP8 scale for output
        bool const useE4M3 = true  // Use E4M3 (default) vs E5M2
    );
    ~FusedMHARunnerFP8v2() = default;

    virtual void setup(int32_t S, int32_t B, int32_t headSize) override;

    void run(
        nvinfer1::PluginTensorDesc const& inputDesc,
        nvinfer1::PluginTensorDesc const& outputDesc,
        void const* qkvPtr,
        void const* maskPtr,
        void* output,
        void* workspace,
        cudaStream_t stream,
        nvinfer1::pluginInternal::cublasHandle_t cublas
    ) override;

    void run(
        nvinfer1::PluginTensorDesc const* inputDesc,
        nvinfer1::PluginTensorDesc const* outputDesc,
        void const* const* inputs,
        void* const* outputs,
        void* workspace,
        cudaStream_t stream,
        nvinfer1::pluginInternal::cublasHandle_t cublas
    ) override;

    size_t getWorkspaceSize() const override;
    void deserialize(void const* data, size_t length) override;
    bool isValid(int32_t headSize, int32_t s) const override;

private:
    float mScaleQKV;
    float mScaleOutput;
    bool mUseE4M3;
    int32_t mSm;
    class mhaImpl;
    std::unique_ptr<mhaImpl> pimpl;
};
```

#### 2.2 Implement FP8 Runner in mhaRunner.cu

```cpp
// Implementation details
class FusedMHARunnerFP8v2::mhaImpl
{
public:
    mhaImpl(int32_t numHeads, int32_t sm, float scaleQKV, float scaleOutput, bool useE4M3)
        : mNumHeads(numHeads)
        , mSm(sm)
        , mScaleQKV(scaleQKV)
        , mScaleOutput(scaleOutput)
        , mUseE4M3(useE4M3)
    {
        // Initialize kernel function pointers based on sm version
        initializeKernels();
    }

    void initializeKernels()
    {
        // Load FP8 kernels for sm_110
        if (mSm == 110) {
            // Register kernel variants for different sequence lengths
            registerKernel(64, 64, &fused_mha_fp8_64_64_sm110);
            registerKernel(128, 64, &fused_mha_fp8_128_64_sm110);
            registerKernel(196, 64, &fused_mha_fp8_196_64_sm110);
            registerKernel(256, 64, &fused_mha_fp8_256_64_sm110);
            registerKernel(384, 64, &fused_mha_fp8_384_64_sm110);
            registerKernel(512, 64, &fused_mha_fp8_512_64_sm110);
            registerKernel(784, 64, &fused_mha_fp8_784_64_sm110);
            registerKernel(1024, 64, &fused_mha_fp8_1024_64_sm110);
        }
    }

    void run(/* parameters */)
    {
        // Select appropriate kernel based on sequence length and head size
        auto kernel = selectKernel(seqLen, headSize);
        
        // Configure kernel launch parameters
        dim3 grid = computeGridDim(B, numHeads, seqLen);
        dim3 block = computeBlockDim(headSize);
        
        // Launch kernel with FP8 parameters
        kernel<<<grid, block, sharedMemSize, stream>>>(
            params.qkv_ptr,
            params.o_ptr,
            params.packed_mask_ptr,
            mScaleQKV,
            mScaleOutput,
            B, numHeads, seqLen, headSize
        );
    }

private:
    int32_t mNumHeads;
    int32_t mSm;
    float mScaleQKV;
    float mScaleOutput;
    bool mUseE4M3;
    std::map<std::pair<int, int>, void*> mKernelMap;
};

bool FusedMHARunnerFP8v2::isValid(int32_t headSize, int32_t s) const
{
    // FP8 kernels are valid for sm_110+ (Jetson Thor)
    if (mSm < 110) {
        return false;
    }
    
    // Support common ViT configurations
    bool validSeqLen = (s == 64 || s == 96 || s == 128 || s == 196 || 
                        s == 256 || s == 384 || s == 512 || s == 784 || s == 1024);
    bool validHeadSize = (headSize == 32 || headSize == 64 || headSize == 80);
    
    return validSeqLen && validHeadSize;
}
```

### Phase 3: Plugin Integration

#### 3.1 Update qkvToContextPlugin.cpp

Add FP8 support to the plugin configuration:

```cpp
void QKVToContextVarSeqlenPlugin::createMHARunner()
{
    // ... existing code ...
    
    // Add FP8 runner creation
    if (mType == DataType::kFP8)
    {
        if (mSM >= 110)  // Jetson Thor and newer
        {
            // Use optimized FP8 fused kernels
            mDispatcher.reset(new FusedMHARunnerFP8v2(
                mNumHeads, 
                mSM,
                mInputQKVScale,   // FP8 input scale
                mOutputCtxScale,  // FP8 output scale
                true              // Use E4M3 format
            ));
        }
        else
        {
            // Fallback to unfused for older GPUs
            mDispatcher.reset(new UnfusedMHARunner(mType, mNumHeads, mSM));
        }
    }
    // ... existing FP16/INT8 code ...
}

bool QKVToContextVarSeqlenPlugin::supportsFormatCombination(
    int32_t pos, 
    DynamicPluginTensorDesc const* inOut, 
    int32_t nbInputs, 
    int32_t nbOutputs
) noexcept
{
    // ... existing code ...
    
    // Add FP8 format support
    if (inOut[pos].desc.type == DataType::kFP8)
    {
        // FP8 is only supported on sm_110+
        if (mSM >= 110)
        {
            return inOut[pos].desc.format == TensorFormat::kLINEAR;
        }
        return false;
    }
    
    // ... existing format checks ...
}
```

#### 3.2 Add FP8 Plugin Attributes

Update plugin creator to handle FP8-specific attributes:

```cpp
class QKVToContextVarSeqlenPluginCreator : public nvinfer1::IPluginCreatorV3One
{
public:
    QKVToContextVarSeqlenPluginCreator()
    {
        // ... existing attributes ...
        
        // Add FP8-specific attributes
        mPluginAttributes.emplace_back(
            PluginField("input_qkv_scale", nullptr, PluginFieldType::kFLOAT32, 1));
        mPluginAttributes.emplace_back(
            PluginField("output_ctx_scale", nullptr, PluginFieldType::kFLOAT32, 1));
        mPluginAttributes.emplace_back(
            PluginField("use_fp8_e4m3", nullptr, PluginFieldType::kINT32, 1));
        
        mFC.nbFields = mPluginAttributes.size();
        mFC.fields = mPluginAttributes.data();
    }
    
    // ... rest of implementation ...
};
```

### Phase 4: Builder and Tactic Registration

#### 4.1 Register FP8 Tactics

Ensure TensorRT builder can discover and profile FP8 fused MHA tactics:

```cpp
// In plugin registration code
void registerFP8MHATactics()
{
    // Register FP8 fused MHA tactics for sm_110
    auto registry = getPluginRegistry();
    
    // Create tactic for each supported configuration
    for (int seqLen : {64, 96, 128, 196, 256, 384, 512, 784, 1024})
    {
        for (int headSize : {32, 64, 80})
        {
            std::string tacticName = "fused_mha_fp8_" + 
                                    std::to_string(seqLen) + "_" + 
                                    std::to_string(headSize) + "_sm110";
            
            // Register tactic with builder
            registry->registerTactic(
                tacticName,
                DataType::kFP8,
                seqLen,
                headSize,
                110  // min SM version
            );
        }
    }
}
```

### Phase 5: CMake Build Configuration

#### 5.1 Update CMakeLists.txt

Add FP8 kernel compilation for sm_110:

```cmake
# In plugin/bertQKVToContextPlugin/fused_multihead_attention_v2/CMakeLists.txt

# Add FP8 kernels for sm_110 (Jetson Thor)
if(GPU_ARCHS MATCHES "110")
    set(FP8_KERNEL_FILES
        fused_multihead_attention_v2_fp8_64_64_kernel.sm110.cpp
        fused_multihead_attention_v2_fp8_96_64_kernel.sm110.cpp
        fused_multihead_attention_v2_fp8_128_64_kernel.sm110.cpp
        fused_multihead_attention_v2_fp8_196_64_kernel.sm110.cpp
        fused_multihead_attention_v2_fp8_256_64_kernel.sm110.cpp
        fused_multihead_attention_v2_fp8_384_64_kernel.sm110.cpp
        fused_multihead_attention_v2_fp8_512_64_kernel.sm110.cpp
        fused_multihead_attention_v2_fp8_784_64_kernel.sm110.cpp
        fused_multihead_attention_v2_fp8_1024_64_kernel.sm110.cpp
    )
    
    # Compile FP8 kernels with appropriate flags
    foreach(KERNEL_FILE ${FP8_KERNEL_FILES})
        set_source_files_properties(${KERNEL_FILE} PROPERTIES
            COMPILE_FLAGS "-gencode arch=compute_110,code=sm_110 -DFP8_MHA=1"
        )
    endforeach()
    
    list(APPEND FMHA_V2_SOURCES ${FP8_KERNEL_FILES})
    add_definitions(-DENABLE_SM110)
endif()
```

### Phase 6: Testing and Validation

#### 6.1 Unit Tests

Create test file `test_fp8_mha_jetson_thor.cpp`:

```cpp
#include <gtest/gtest.h>
#include "qkvToContextPlugin.h"

class FP8MHATest : public ::testing::Test {
protected:
    void SetUp() override {
        // Initialize CUDA context
        cudaSetDevice(0);
        
        // Check if device supports FP8
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        if (prop.major < 11) {
            GTEST_SKIP() << "FP8 MHA requires sm_110+";
        }
    }
};

TEST_F(FP8MHATest, ViTBase_Seq196_Head64) {
    // Test ViT-Base configuration: 196 patches, 64 head size
    int B = 1, H = 12, S = 196, D = 64;
    
    // Create plugin
    auto plugin = createFP8MHAPlugin(H, D);
    
    // Allocate tensors
    auto qkv = allocateFP8Tensor({S, B, 3 * H * D});
    auto output = allocateFP8Tensor({S, B, H * D});
    
    // Run inference
    plugin->enqueue(qkv, output, stream);
    
    // Validate output
    EXPECT_TRUE(validateOutput(output, reference));
}

TEST_F(FP8MHATest, PerformanceVsFP16) {
    // Benchmark FP8 vs FP16
    auto fp8_time = benchmarkFP8MHA();
    auto fp16_time = benchmarkFP16MHA();
    
    // FP8 should be at least 1.5x faster
    EXPECT_LT(fp8_time, fp16_time * 0.67);
}
```

#### 6.2 Integration Tests

Test with actual ViT and EfficientSAM models:

```bash
# Test ViT-Base with FP8
trtexec --onnx=vitb_fp8.onnx \
        --fp8 \
        --stronglyTyped \
        --saveEngine=vitb_fp8_optimized.engine \
        --verbose \
        --dumpProfile \
        --profilingVerbosity=detailed

# Test EfficientSAM with FP8
trtexec --onnx=sam_s_fp8.onnx \
        --fp8 \
        --stronglyTyped \
        --saveEngine=sam_s_fp8_optimized.engine \
        --verbose \
        --dumpProfile \
        --profilingVerbosity=detailed
```

### Phase 7: Documentation

#### 7.1 Update Best Practices Guide

Add section to TensorRT documentation:

```markdown
## FP8 Optimization for Vision Transformers on Jetson Thor

### Overview
Jetson Thor (sm_110) provides native FP8 tensor core support, enabling up to 2x 
performance improvement for attention-heavy models like Vision Transformers.

### Requirements
- TensorRT 10.13.3+
- Jetson Thor DevKit
- CUDA 13.0+
- FP8-quantized ONNX model with Q/DQ nodes

### Usage
1. Quantize model to FP8 using TensorRT Model Optimizer:
   ```bash
   python3 -m modelopt.onnx.quantization \
       --onnx_path=model.onnx \
       --quantize_mode=fp8 \
       --output_path=model_fp8.onnx
   ```

2. Build engine with FP8 precision:
   ```bash
   trtexec --onnx=model_fp8.onnx \
           --fp8 \
           --stronglyTyped \
           --saveEngine=model_fp8.engine
   ```

3. Verify fused MHA kernels are used:
   ```bash
   trtexec --loadEngine=model_fp8.engine \
           --dumpLayerInfo \
           --profilingVerbosity=detailed
   ```
   
   Look for "fused_mha_fp8" in the layer info output.

### Expected Performance
- ViT-Base: 1.5-2.0x speedup vs FP16
- ViT-Large: 1.6-2.1x speedup vs FP16
- EfficientSAM: 1.4-1.8x speedup vs FP16

### Troubleshooting
If FP8 performance is not improved:
1. Check that fused MHA kernels are selected (not unfused)
2. Verify Q/DQ nodes are placed correctly around attention ops
3. Ensure --stronglyTyped flag is used during engine build
4. Check that GPU architecture is correctly detected (sm_110)
```

## Implementation Timeline

### Week 1-2: Kernel Development
- Implement FP8 tensor core operations
- Create kernel templates for common sequence lengths
- Optimize memory access patterns

### Week 3: Runner Implementation
- Implement FusedMHARunnerFP8v2 class
- Add kernel selection logic
- Integrate with existing plugin infrastructure

### Week 4: Plugin Integration
- Update plugin classes for FP8 support
- Add FP8-specific attributes
- Update format combination checks

### Week 5: Testing
- Unit tests for kernel correctness
- Integration tests with ViT and EfficientSAM
- Performance benchmarking

### Week 6: Documentation and Release
- Update documentation
- Create examples and tutorials
- Prepare release notes

## Success Metrics

1. **Performance**: FP8 achieves 1.5-2x speedup vs FP16 on Jetson Thor
2. **Accuracy**: FP8 output matches FP16 within 0.1% relative error
3. **Coverage**: Support for 90%+ of ViT model configurations
4. **Adoption**: Fused FP8 kernels selected by builder in 95%+ of cases

## Risk Mitigation

1. **Numerical Stability**: Use FP32 accumulation for softmax
2. **Backward Compatibility**: Maintain fallback to unfused kernels
3. **Testing Coverage**: Comprehensive unit and integration tests
4. **Performance Regression**: Continuous benchmarking in CI/CD

## References

- [CUDA FP8 Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#fp8-tensor-cores)
- [TensorRT Plugin API](https://docs.nvidia.com/deeplearning/tensorrt/api/c_api/namespacenvinfer1_1_1plugin.html)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Vision Transformer (ViT)](https://arxiv.org/abs/2010.11929)
