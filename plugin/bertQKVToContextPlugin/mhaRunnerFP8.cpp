/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "mhaRunner.h"
#include "fused_multihead_attention_v2/fused_multihead_attention_v2_fp8.h"
#include "common/bertCommon.h"
#include <cuda_runtime.h>
#include <map>
#include <memory>

namespace nvinfer1
{
namespace plugin
{
namespace bert
{

////////////////////////////////////////////////////////////////////////////////////////////////////
// FusedMHARunnerFP8v2 Implementation
////////////////////////////////////////////////////////////////////////////////////////////////////

class FusedMHARunnerFP8v2::mhaImpl
{
public:
    mhaImpl(int32_t numHeads, int32_t sm, float scaleQKV, float scaleOutput, bool useE4M3)
        : mNumHeads(numHeads)
        , mSm(sm)
        , mScaleQKV(scaleQKV)
        , mScaleOutput(scaleOutput)
        , mUseE4M3(useE4M3)
        , mParams()
    {
        PLUGIN_ASSERT(sm >= 110);  // FP8 fused MHA requires sm_110+
        initializeKernelMap();
    }

    ~mhaImpl() = default;

    void setup(int32_t S, int32_t B, int32_t headSize)
    {
        mS = S;
        mB = B;
        mHeadSize = headSize;
        
        // Setup FP8-specific parameters
        mParams.clear();
        mParams.b = B;
        mParams.h = mNumHeads;
        mParams.s = S;
        mParams.d = headSize;
        mParams.scale_qkv = mScaleQKV;
        mParams.scale_output = mScaleOutput;
        mParams.use_e4m3 = mUseE4M3;
        
        // Compute scaling factors for BMM operations
        // scale_bmm1: for Q*K^T
        // scale_softmax: for softmax (1/sqrt(d))
        // scale_bmm2: for attention*V
        float rsqrt_head_size = 1.0f / std::sqrt(static_cast<float>(headSize));
        mParams.scale_bmm1 = reinterpret_cast<uint32_t&>(mScaleQKV);
        mParams.scale_softmax = reinterpret_cast<uint32_t&>(rsqrt_head_size);
        mParams.scale_bmm2 = reinterpret_cast<uint32_t&>(mScaleOutput);
    }

    void run(
        void const* qkvPtr,
        void const* maskPtr,
        void* output,
        void* workspace,
        cudaStream_t stream)
    {
        // Set input/output pointers
        mParams.qkv_ptr = const_cast<void*>(qkvPtr);
        mParams.o_ptr = output;
        mParams.packed_mask_ptr = const_cast<void*>(maskPtr);
        
        // Compute strides
        int32_t hidden_size = mNumHeads * mHeadSize;
        mParams.qkv_stride_in_bytes = 3 * mB * hidden_size;  // 3 for Q, K, V
        mParams.o_stride_in_bytes = mB * hidden_size;
        
        // Validate parameters
        PLUGIN_ASSERT(validate_fp8_params(mParams));
        
        // Select and launch appropriate kernel
        auto kernel_key = std::make_pair(mS, mHeadSize);
        auto it = mKernelMap.find(kernel_key);
        
        if (it != mKernelMap.end())
        {
            // Launch fused FP8 kernel
            it->second(mParams, stream);
        }
        else
        {
            // Fallback: this should not happen if isValid() is checked properly
            PLUGIN_FAIL("No FP8 fused MHA kernel available for S=%d, D=%d", mS, mHeadSize);
        }
    }

    size_t getWorkspaceSize() const
    {
        // FP8 fused kernels require minimal workspace
        // Mainly for softmax scratch buffers
        size_t workspace_size = 0;
        
        // Workspace for max/sum reduction in softmax (per head per batch)
        workspace_size += mB * mNumHeads * sizeof(float) * 2;  // max and sum
        
        // Align to 256 bytes
        workspace_size = (workspace_size + 255) & ~255;
        
        return workspace_size;
    }

    bool isValid(int32_t headSize, int32_t s) const
    {
        return is_fp8_mha_supported(mSm, s, headSize);
    }

private:
    void initializeKernelMap()
    {
#if defined(ENABLE_SM110)
        if (mSm >= 110)
        {
            // Register FP8 kernels for head size 64 (most common)
            mKernelMap[{64, 64}] = fused_mha_fp8_64_64_sm110;
            mKernelMap[{96, 64}] = fused_mha_fp8_96_64_sm110;
            mKernelMap[{128, 64}] = fused_mha_fp8_128_64_sm110;
            mKernelMap[{196, 64}] = fused_mha_fp8_196_64_sm110;  // ViT-Base
            mKernelMap[{256, 64}] = fused_mha_fp8_256_64_sm110;
            mKernelMap[{384, 64}] = fused_mha_fp8_384_64_sm110;
            mKernelMap[{512, 64}] = fused_mha_fp8_512_64_sm110;
            mKernelMap[{784, 64}] = fused_mha_fp8_784_64_sm110;  // ViT-Large
            mKernelMap[{1024, 64}] = fused_mha_fp8_1024_64_sm110;
            
            // TODO: Add kernels for head size 32 and 80 when available
        }
#endif
    }

    int32_t mNumHeads;
    int32_t mSm;
    int32_t mS{0};
    int32_t mB{0};
    int32_t mHeadSize{0};
    float mScaleQKV;
    float mScaleOutput;
    bool mUseE4M3;
    
    Fused_multihead_attention_params_fp8 mParams;
    
    // Map from (sequence_length, head_size) to kernel function
    using KernelFunc = void (*)(Fused_multihead_attention_params_fp8 const&, cudaStream_t);
    std::map<std::pair<int32_t, int32_t>, KernelFunc> mKernelMap;
};

////////////////////////////////////////////////////////////////////////////////////////////////////
// FusedMHARunnerFP8v2 Public Interface
////////////////////////////////////////////////////////////////////////////////////////////////////

FusedMHARunnerFP8v2::FusedMHARunnerFP8v2(
    int32_t const numHeads,
    int32_t const sm,
    float const scaleQKV,
    float const scaleOutput,
    bool const useE4M3)
    : MHARunner(nvinfer1::DataType::kFP8, numHeads)
    , mScaleQKV(scaleQKV)
    , mScaleOutput(scaleOutput)
    , mUseE4M3(useE4M3)
    , mSm(sm)
{
    pimpl = std::make_unique<mhaImpl>(numHeads, sm, scaleQKV, scaleOutput, useE4M3);
}

void FusedMHARunnerFP8v2::setup(int32_t S, int32_t B, int32_t headSize)
{
    MHARunner::setup(S, B, headSize);
    pimpl->setup(S, B, headSize);
}

void FusedMHARunnerFP8v2::run(
    nvinfer1::PluginTensorDesc const& inputDesc,
    nvinfer1::PluginTensorDesc const& outputDesc,
    void const* qkvPtr,
    void const* maskPtr,
    void* output,
    void* workspace,
    cudaStream_t stream,
    nvinfer1::pluginInternal::cublasHandle_t cublas)
{
    // Validate input/output types
    PLUGIN_ASSERT(inputDesc.type == nvinfer1::DataType::kFP8);
    PLUGIN_ASSERT(outputDesc.type == nvinfer1::DataType::kFP8);
    
    pimpl->run(qkvPtr, maskPtr, output, workspace, stream);
}

void FusedMHARunnerFP8v2::run(
    nvinfer1::PluginTensorDesc const* inputDesc,
    nvinfer1::PluginTensorDesc const* outputDesc,
    void const* const* inputs,
    void* const* outputs,
    void* workspace,
    cudaStream_t stream,
    nvinfer1::pluginInternal::cublasHandle_t cublas)
{
    // Validate input/output types
    PLUGIN_ASSERT(inputDesc[0].type == nvinfer1::DataType::kFP8);
    PLUGIN_ASSERT(outputDesc[0].type == nvinfer1::DataType::kFP8);
    
    void const* qkvPtr = inputs[0];
    void const* maskPtr = (inputDesc[1].dims.nbDims > 0) ? inputs[1] : nullptr;
    void* output = outputs[0];
    
    pimpl->run(qkvPtr, maskPtr, output, workspace, stream);
}

size_t FusedMHARunnerFP8v2::getWorkspaceSize() const
{
    return pimpl->getWorkspaceSize();
}

void FusedMHARunnerFP8v2::deserialize(void const* data, size_t length)
{
    // Deserialize FP8-specific parameters
    char const* d = static_cast<char const*>(data);
    
    // Read base class data
    MHARunner::deserialize(d, length);
    size_t base_size = MHARunner::getSerializationSize();
    d += base_size;
    
    // Read FP8-specific data
    read(d, mScaleQKV);
    read(d, mScaleOutput);
    read(d, mUseE4M3);
    read(d, mSm);
    
    // Recreate implementation with deserialized parameters
    pimpl = std::make_unique<mhaImpl>(mNumHeads, mSm, mScaleQKV, mScaleOutput, mUseE4M3);
    
    // Restore state if needed
    if (mS > 0 && mB > 0 && mHeadSize > 0)
    {
        pimpl->setup(mS, mB, mHeadSize);
    }
}

size_t FusedMHARunnerFP8v2::getSerializationSize() const noexcept
{
    // Base class size + FP8-specific parameters
    return MHARunner::getSerializationSize() + 
           sizeof(mScaleQKV) + 
           sizeof(mScaleOutput) + 
           sizeof(mUseE4M3) + 
           sizeof(mSm);
}

void FusedMHARunnerFP8v2::serialize(void* buffer) const noexcept
{
    // Serialize base class data
    MHARunner::serialize(buffer);
    char* d = static_cast<char*>(buffer) + MHARunner::getSerializationSize();
    
    // Serialize FP8-specific data
    write(d, mScaleQKV);
    write(d, mScaleOutput);
    write(d, mUseE4M3);
    write(d, mSm);
}

bool FusedMHARunnerFP8v2::isValid(int32_t headSize, int32_t s) const
{
    return pimpl->isValid(headSize, s);
}

} // namespace bert
} // namespace plugin
} // namespace nvinfer1
