/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace nvinfer1
{
namespace plugin
{

// Optimized kernel for applying attention mask with FP16
// Processes multiple elements per thread for better memory coalescing
template <typename T>
__global__ void applyAttentionMaskKernel(
    T const* __restrict__ scores,
    int32_t const* __restrict__ mask,
    T* __restrict__ output,
    int32_t batch,
    int32_t numHeads,
    int32_t seqLenQ,
    int32_t seqLenK,
    float maskValue,
    bool useCausalMask)
{
    // Calculate global position
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t totalElements = batch * numHeads * seqLenQ * seqLenK;
    
    if (idx >= totalElements)
        return;

    // Decompose linear index into [batch, head, q, k]
    int32_t k = idx % seqLenK;
    int32_t q = (idx / seqLenK) % seqLenQ;
    int32_t head = (idx / (seqLenK * seqLenQ)) % numHeads;
    int32_t b = idx / (seqLenK * seqLenQ * numHeads);

    // Load score value
    T score = scores[idx];
    
    // Apply causal mask if enabled (lower triangular)
    bool isMasked = false;
    if (useCausalMask && k > q)
    {
        isMasked = true;
    }
    
    // Apply explicit mask if provided
    if (mask != nullptr && !isMasked)
    {
        // Mask shape: [batch, seqLen] or [batch, 1, 1, seqLen]
        int32_t maskIdx = b * seqLenK + k;
        isMasked = (mask[maskIdx] == 0);
    }
    
    // Apply mask value
    if (isMasked)
    {
        if constexpr (std::is_same<T, half>::value)
        {
            score = __float2half(__half2float(score) + maskValue);
        }
        else
        {
            score = score + static_cast<T>(maskValue);
        }
    }
    
    // Write output
    output[idx] = score;
}

// Specialized kernel for FP16 with vectorized loads (half2)
__global__ void applyAttentionMaskKernelFP16Vectorized(
    half const* __restrict__ scores,
    int32_t const* __restrict__ mask,
    half* __restrict__ output,
    int32_t batch,
    int32_t numHeads,
    int32_t seqLenQ,
    int32_t seqLenK,
    float maskValue,
    bool useCausalMask)
{
    // Process 2 elements per thread using half2
    int32_t idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    int32_t totalElements = batch * numHeads * seqLenQ * seqLenK;
    
    if (idx >= totalElements)
        return;

    half2 maskVal = __float2half2_rn(maskValue);
    
    // Load 2 consecutive elements
    half2 score2;
    if (idx + 1 < totalElements)
    {
        score2 = *reinterpret_cast<half2 const*>(&scores[idx]);
    }
    else
    {
        score2.x = scores[idx];
        score2.y = __float2half(0.0f);
    }
    
    // Process first element
    {
        int32_t k = idx % seqLenK;
        int32_t q = (idx / seqLenK) % seqLenQ;
        int32_t b = idx / (seqLenK * seqLenQ * numHeads);
        
        bool isMasked = false;
        if (useCausalMask && k > q)
            isMasked = true;
        
        if (mask != nullptr && !isMasked)
        {
            int32_t maskIdx = b * seqLenK + k;
            isMasked = (mask[maskIdx] == 0);
        }
        
        if (isMasked)
            score2.x = __hadd(score2.x, maskVal.x);
    }
    
    // Process second element
    if (idx + 1 < totalElements)
    {
        int32_t k = (idx + 1) % seqLenK;
        int32_t q = ((idx + 1) / seqLenK) % seqLenQ;
        int32_t b = (idx + 1) / (seqLenK * seqLenQ * numHeads);
        
        bool isMasked = false;
        if (useCausalMask && k > q)
            isMasked = true;
        
        if (mask != nullptr && !isMasked)
        {
            int32_t maskIdx = b * seqLenK + k;
            isMasked = (mask[maskIdx] == 0);
        }
        
        if (isMasked)
            score2.y = __hadd(score2.y, maskVal.y);
    }
    
    // Write output
    *reinterpret_cast<half2*>(&output[idx]) = score2;
}

// Kernel for float mask input (pre-computed additive mask)
template <typename T>
__global__ void applyAttentionMaskKernelFloatMask(
    T const* __restrict__ scores,
    T const* __restrict__ mask,
    T* __restrict__ output,
    int32_t batch,
    int32_t numHeads,
    int32_t seqLenQ,
    int32_t seqLenK,
    bool useCausalMask)
{
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t totalElements = batch * numHeads * seqLenQ * seqLenK;
    
    if (idx >= totalElements)
        return;

    int32_t k = idx % seqLenK;
    int32_t q = (idx / seqLenK) % seqLenQ;
    int32_t b = idx / (seqLenK * seqLenQ * numHeads);

    T score = scores[idx];
    
    // Apply causal mask
    if (useCausalMask && k > q)
    {
        if constexpr (std::is_same<T, half>::value)
        {
            score = __float2half(-10000.0f);
        }
        else
        {
            score = static_cast<T>(-1e9);
        }
    }
    else if (mask != nullptr)
    {
        // Add pre-computed mask value
        // Mask shape: [batch, 1, 1, seqLen] or [batch, seqLen]
        int32_t maskIdx = b * seqLenK + k;
        if constexpr (std::is_same<T, half>::value)
        {
            score = __hadd(score, mask[maskIdx]);
        }
        else
        {
            score = score + mask[maskIdx];
        }
    }
    
    output[idx] = score;
}

// Host function to launch kernel with integer mask
template <typename T>
int32_t applyAttentionMask(
    cudaStream_t stream,
    T const* scores,
    int32_t const* mask,
    T* output,
    int32_t batch,
    int32_t numHeads,
    int32_t seqLenQ,
    int32_t seqLenK,
    float maskValue,
    bool useCausalMask)
{
    int32_t totalElements = batch * numHeads * seqLenQ * seqLenK;
    
    // Use vectorized kernel for FP16 when possible
    if constexpr (std::is_same<T, half>::value)
    {
        if (totalElements % 2 == 0)
        {
            int32_t threadsPerBlock = 256;
            int32_t numBlocks = (totalElements / 2 + threadsPerBlock - 1) / threadsPerBlock;
            
            applyAttentionMaskKernelFP16Vectorized<<<numBlocks, threadsPerBlock, 0, stream>>>(
                reinterpret_cast<half const*>(scores),
                mask,
                reinterpret_cast<half*>(output),
                batch, numHeads, seqLenQ, seqLenK,
                maskValue, useCausalMask);
            
            return cudaGetLastError();
        }
    }
    
    // Standard kernel
    int32_t threadsPerBlock = 256;
    int32_t numBlocks = (totalElements + threadsPerBlock - 1) / threadsPerBlock;
    
    applyAttentionMaskKernel<T><<<numBlocks, threadsPerBlock, 0, stream>>>(
        scores, mask, output,
        batch, numHeads, seqLenQ, seqLenK,
        maskValue, useCausalMask);
    
    return cudaGetLastError();
}

// Host function to launch kernel with float mask
template <typename T>
int32_t applyAttentionMaskFP(
    cudaStream_t stream,
    T const* scores,
    T const* mask,
    T* output,
    int32_t batch,
    int32_t numHeads,
    int32_t seqLenQ,
    int32_t seqLenK,
    float maskValue,
    bool useCausalMask)
{
    int32_t totalElements = batch * numHeads * seqLenQ * seqLenK;
    int32_t threadsPerBlock = 256;
    int32_t numBlocks = (totalElements + threadsPerBlock - 1) / threadsPerBlock;
    
    applyAttentionMaskKernelFloatMask<T><<<numBlocks, threadsPerBlock, 0, stream>>>(
        scores, mask, output,
        batch, numHeads, seqLenQ, seqLenK,
        useCausalMask);
    
    return cudaGetLastError();
}

// Explicit template instantiations
template int32_t applyAttentionMask<float>(cudaStream_t, float const*, int32_t const*, float*,
    int32_t, int32_t, int32_t, int32_t, float, bool);

template int32_t applyAttentionMask<half>(cudaStream_t, half const*, int32_t const*, half*,
    int32_t, int32_t, int32_t, int32_t, float, bool);

template int32_t applyAttentionMaskFP<float>(cudaStream_t, float const*, float const*, float*,
    int32_t, int32_t, int32_t, int32_t, float, bool);

template int32_t applyAttentionMaskFP<half>(cudaStream_t, half const*, half const*, half*,
    int32_t, int32_t, int32_t, int32_t, float, bool);

} // namespace plugin
} // namespace nvinfer1
