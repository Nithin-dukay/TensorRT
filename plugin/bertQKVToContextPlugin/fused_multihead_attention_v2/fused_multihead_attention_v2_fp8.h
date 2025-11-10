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

#ifndef _BERT_FMHAV2_FP8_H
#define _BERT_FMHAV2_FP8_H

#include "fused_multihead_attention_v2.h"
#include <cuda_fp8.h>

namespace nvinfer1
{
namespace plugin
{
namespace bert
{

// FP8-specific parameters extending the base v2 parameters
struct Fused_multihead_attention_params_fp8 : public Fused_multihead_attention_params_v2
{
    // FP8 scale factors for input QKV tensor
    float scale_qkv{1.0f};
    
    // FP8 scale factor for output tensor
    float scale_output{1.0f};
    
    // Whether to use E4M3 (true) or E5M2 (false) format
    // E4M3 is preferred for most cases due to better dynamic range
    bool use_e4m3{true};
    
    // Amax values for dynamic scaling (optional)
    float* amax_qkv{nullptr};
    float* amax_output{nullptr};
    
    void clear()
    {
        Fused_multihead_attention_params_v2::clear();
        scale_qkv = 1.0f;
        scale_output = 1.0f;
        use_e4m3 = true;
        amax_qkv = nullptr;
        amax_output = nullptr;
    }
};

////////////////////////////////////////////////////////////////////////////////////////////////////
// FP8 Kernel Declarations for sm_110 (Jetson Thor)
////////////////////////////////////////////////////////////////////////////////////////////////////

#if defined(ENABLE_SM110)

// FP8 E4M3 kernels for common ViT configurations
extern unsigned char cubin_fmha_v2_fp8_64_64_sm110_cu_cubin[];
extern unsigned char cubin_fmha_v2_fp8_96_64_sm110_cu_cubin[];
extern unsigned char cubin_fmha_v2_fp8_128_64_sm110_cu_cubin[];
extern unsigned char cubin_fmha_v2_fp8_196_64_sm110_cu_cubin[];  // ViT-Base: 14x14 patches
extern unsigned char cubin_fmha_v2_fp8_256_64_sm110_cu_cubin[];
extern unsigned char cubin_fmha_v2_fp8_384_64_sm110_cu_cubin[];
extern unsigned char cubin_fmha_v2_fp8_512_64_sm110_cu_cubin[];
extern unsigned char cubin_fmha_v2_fp8_784_64_sm110_cu_cubin[];  // ViT-Large: 28x28 patches
extern unsigned char cubin_fmha_v2_fp8_1024_64_sm110_cu_cubin[];

// FP8 E4M3 kernels for head size 32 (some ViT variants)
extern unsigned char cubin_fmha_v2_fp8_128_32_sm110_cu_cubin[];
extern unsigned char cubin_fmha_v2_fp8_196_32_sm110_cu_cubin[];
extern unsigned char cubin_fmha_v2_fp8_256_32_sm110_cu_cubin[];
extern unsigned char cubin_fmha_v2_fp8_512_32_sm110_cu_cubin[];

// FP8 E4M3 kernels for head size 80 (some ViT variants)
extern unsigned char cubin_fmha_v2_fp8_196_80_sm110_cu_cubin[];
extern unsigned char cubin_fmha_v2_fp8_256_80_sm110_cu_cubin[];
extern unsigned char cubin_fmha_v2_fp8_384_80_sm110_cu_cubin[];

// Cubin sizes
extern uint32_t cubin_fmha_v2_fp8_64_64_sm110_cu_cubin_len;
extern uint32_t cubin_fmha_v2_fp8_96_64_sm110_cu_cubin_len;
extern uint32_t cubin_fmha_v2_fp8_128_64_sm110_cu_cubin_len;
extern uint32_t cubin_fmha_v2_fp8_196_64_sm110_cu_cubin_len;
extern uint32_t cubin_fmha_v2_fp8_256_64_sm110_cu_cubin_len;
extern uint32_t cubin_fmha_v2_fp8_384_64_sm110_cu_cubin_len;
extern uint32_t cubin_fmha_v2_fp8_512_64_sm110_cu_cubin_len;
extern uint32_t cubin_fmha_v2_fp8_784_64_sm110_cu_cubin_len;
extern uint32_t cubin_fmha_v2_fp8_1024_64_sm110_cu_cubin_len;

#endif // defined(ENABLE_SM110)

////////////////////////////////////////////////////////////////////////////////////////////////////
// FP8 Kernel Launcher Functions
////////////////////////////////////////////////////////////////////////////////////////////////////

#if defined(ENABLE_SM110)

// Launch FP8 fused MHA kernel for sequence length 64, head size 64
void fused_mha_fp8_64_64_sm110(
    Fused_multihead_attention_params_fp8 const& params,
    cudaStream_t stream);

// Launch FP8 fused MHA kernel for sequence length 96, head size 64
void fused_mha_fp8_96_64_sm110(
    Fused_multihead_attention_params_fp8 const& params,
    cudaStream_t stream);

// Launch FP8 fused MHA kernel for sequence length 128, head size 64
void fused_mha_fp8_128_64_sm110(
    Fused_multihead_attention_params_fp8 const& params,
    cudaStream_t stream);

// Launch FP8 fused MHA kernel for sequence length 196, head size 64 (ViT-Base)
void fused_mha_fp8_196_64_sm110(
    Fused_multihead_attention_params_fp8 const& params,
    cudaStream_t stream);

// Launch FP8 fused MHA kernel for sequence length 256, head size 64
void fused_mha_fp8_256_64_sm110(
    Fused_multihead_attention_params_fp8 const& params,
    cudaStream_t stream);

// Launch FP8 fused MHA kernel for sequence length 384, head size 64
void fused_mha_fp8_384_64_sm110(
    Fused_multihead_attention_params_fp8 const& params,
    cudaStream_t stream);

// Launch FP8 fused MHA kernel for sequence length 512, head size 64
void fused_mha_fp8_512_64_sm110(
    Fused_multihead_attention_params_fp8 const& params,
    cudaStream_t stream);

// Launch FP8 fused MHA kernel for sequence length 784, head size 64 (ViT-Large)
void fused_mha_fp8_784_64_sm110(
    Fused_multihead_attention_params_fp8 const& params,
    cudaStream_t stream);

// Launch FP8 fused MHA kernel for sequence length 1024, head size 64
void fused_mha_fp8_1024_64_sm110(
    Fused_multihead_attention_params_fp8 const& params,
    cudaStream_t stream);

#endif // defined(ENABLE_SM110)

////////////////////////////////////////////////////////////////////////////////////////////////////
// Helper Functions for FP8 MHA
////////////////////////////////////////////////////////////////////////////////////////////////////

// Check if FP8 fused MHA is supported for given configuration
inline bool is_fp8_mha_supported(int32_t sm, int32_t seq_len, int32_t head_size)
{
    // FP8 fused MHA requires sm_110 or higher (Jetson Thor)
    if (sm < 110)
    {
        return false;
    }
    
    // Check if we have a kernel for this configuration
    bool valid_seq_len = (seq_len == 64 || seq_len == 96 || seq_len == 128 || 
                          seq_len == 196 || seq_len == 256 || seq_len == 384 || 
                          seq_len == 512 || seq_len == 784 || seq_len == 1024);
    
    bool valid_head_size = (head_size == 32 || head_size == 64 || head_size == 80);
    
    return valid_seq_len && valid_head_size;
}

// Get optimal FP8 format for given use case
inline bool should_use_e4m3(bool is_activation)
{
    // E4M3 is preferred for activations due to better dynamic range
    // E5M2 might be better for gradients (training), but we focus on inference
    return true;  // Always use E4M3 for inference
}

// Compute optimal scale factor for FP8 quantization
inline float compute_fp8_scale(float amax, bool use_e4m3)
{
    // E4M3 range: [-448, 448]
    // E5M2 range: [-57344, 57344]
    float max_val = use_e4m3 ? 448.0f : 57344.0f;
    
    // Avoid division by zero
    if (amax < 1e-10f)
    {
        return 1.0f;
    }
    
    // Scale factor to map amax to max representable value
    return max_val / amax;
}

// Validate FP8 parameters
inline bool validate_fp8_params(Fused_multihead_attention_params_fp8 const& params)
{
    // Check scale factors are positive
    if (params.scale_qkv <= 0.0f || params.scale_output <= 0.0f)
    {
        return false;
    }
    
    // Check dimensions are valid
    if (params.b <= 0 || params.h <= 0 || params.s <= 0 || params.d <= 0)
    {
        return false;
    }
    
    // Check pointers are valid
    if (params.qkv_ptr == nullptr || params.o_ptr == nullptr)
    {
        return false;
    }
    
    return true;
}

} // namespace bert
} // namespace plugin
} // namespace nvinfer1

#endif // _BERT_FMHAV2_FP8_H
