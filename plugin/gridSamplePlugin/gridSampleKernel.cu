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

#include "gridSamplePlugin.h"
#include <cuda_fp16.h>

using namespace nvinfer1::plugin;

template <typename T>
__device__ __forceinline__ T safe_downgrade_to_int_range(T x)
{
    return x;
}

template <>
__device__ __forceinline__ float safe_downgrade_to_int_range(float x)
{
    if (x > static_cast<float>(INT_MAX - 1) || x < static_cast<float>(INT_MIN))
    {
        return static_cast<float>(0);
    }
    return x;
}

template <typename T>
__device__ __forceinline__ T clip_coordinates(T x, int32_t clip_limit)
{
    return min(max(x, static_cast<T>(0)), static_cast<T>(clip_limit - 1));
}

template <typename T>
__device__ __forceinline__ T reflect_coordinates(T x, int32_t twice_low, int32_t twice_high)
{
    if (twice_low == twice_high)
    {
        return static_cast<T>(0);
    }
    T min_val = static_cast<T>(twice_low) / 2;
    T span = static_cast<T>(twice_high - twice_low) / 2;
    x = fabs(x - min_val);
    T extra = fmod(x, span);
    int32_t flips = static_cast<int32_t>(floor(x / span));
    if (flips % 2 == 0)
    {
        return extra + min_val;
    }
    else
    {
        return span - extra + min_val;
    }
}

template <typename T>
__device__ __forceinline__ T grid_sampler_compute_source_index(
    T coord, int32_t size, GridSamplePaddingMode padding_mode, bool align_corners)
{
    if (align_corners)
    {
        coord = ((coord + static_cast<T>(1)) / static_cast<T>(2)) * (size - 1);
    }
    else
    {
        coord = ((coord + static_cast<T>(1)) * size - static_cast<T>(1)) / static_cast<T>(2);
    }
    return coord;
}

template <typename T>
__device__ __forceinline__ T grid_sampler_unnormalize(T coord, int32_t size, bool align_corners)
{
    if (align_corners)
    {
        return ((coord + static_cast<T>(1)) / static_cast<T>(2)) * (size - 1);
    }
    else
    {
        return ((coord + static_cast<T>(1)) * size - static_cast<T>(1)) / static_cast<T>(2);
    }
}

template <typename T>
__device__ __forceinline__ bool within_bounds_2d(int32_t h, int32_t w, int32_t H, int32_t W)
{
    return h >= 0 && h < H && w >= 0 && w < W;
}

template <typename T>
__global__ void gridSampleKernel(T const* input, T const* grid, T* output, int32_t N, int32_t C, int32_t H_in,
    int32_t W_in, int32_t H_out, int32_t W_out, GridSampleInterpolationMode interpolationMode,
    GridSamplePaddingMode paddingMode, bool alignCorners)
{
    int32_t const index = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t const total_count = N * C * H_out * W_out;

    if (index >= total_count)
        return;

    int32_t const w_out = index % W_out;
    int32_t const h_out = (index / W_out) % H_out;
    int32_t const c = (index / (W_out * H_out)) % C;
    int32_t const n = index / (C * W_out * H_out);

    // Get grid coordinates
    int32_t const grid_offset = n * H_out * W_out * 2 + h_out * W_out * 2 + w_out * 2;
    T const x = grid[grid_offset];
    T const y = grid[grid_offset + 1];

    T ix = grid_sampler_unnormalize(x, W_in, alignCorners);
    T iy = grid_sampler_unnormalize(y, H_in, alignCorners);

    if (interpolationMode == GridSampleInterpolationMode::kBILINEAR)
    {
        // Bilinear interpolation
        int32_t ix_nw = static_cast<int32_t>(floor(safe_downgrade_to_int_range(ix)));
        int32_t iy_nw = static_cast<int32_t>(floor(safe_downgrade_to_int_range(iy)));
        int32_t ix_ne = ix_nw + 1;
        int32_t iy_ne = iy_nw;
        int32_t ix_sw = ix_nw;
        int32_t iy_sw = iy_nw + 1;
        int32_t ix_se = ix_nw + 1;
        int32_t iy_se = iy_nw + 1;

        T nw_weight = (ix_se - ix) * (iy_se - iy);
        T ne_weight = (ix - ix_sw) * (iy_sw - iy);
        T sw_weight = (ix_ne - ix) * (iy - iy_ne);
        T se_weight = (ix - ix_nw) * (iy - iy_nw);

        T val = static_cast<T>(0);

        auto get_value_bounded = [&](int32_t iy_b, int32_t ix_b) -> T {
            if (paddingMode == GridSamplePaddingMode::kZEROS)
            {
                if (within_bounds_2d<T>(iy_b, ix_b, H_in, W_in))
                {
                    int32_t const input_offset = n * C * H_in * W_in + c * H_in * W_in + iy_b * W_in + ix_b;
                    return input[input_offset];
                }
                return static_cast<T>(0);
            }
            else if (paddingMode == GridSamplePaddingMode::kBORDER)
            {
                iy_b = max(0, min(iy_b, H_in - 1));
                ix_b = max(0, min(ix_b, W_in - 1));
                int32_t const input_offset = n * C * H_in * W_in + c * H_in * W_in + iy_b * W_in + ix_b;
                return input[input_offset];
            }
            else // REFLECTION
            {
                iy_b = static_cast<int32_t>(reflect_coordinates(static_cast<T>(iy_b), 0, 2 * H_in));
                ix_b = static_cast<int32_t>(reflect_coordinates(static_cast<T>(ix_b), 0, 2 * W_in));
                iy_b = clip_coordinates(static_cast<T>(iy_b), H_in);
                ix_b = clip_coordinates(static_cast<T>(ix_b), W_in);
                int32_t const input_offset = n * C * H_in * W_in + c * H_in * W_in + iy_b * W_in + ix_b;
                return input[input_offset];
            }
        };

        val += nw_weight * get_value_bounded(iy_nw, ix_nw);
        val += ne_weight * get_value_bounded(iy_ne, ix_ne);
        val += sw_weight * get_value_bounded(iy_sw, ix_sw);
        val += se_weight * get_value_bounded(iy_se, ix_se);

        output[index] = val;
    }
    else if (interpolationMode == GridSampleInterpolationMode::kNEAREST)
    {
        // Nearest neighbor interpolation
        int32_t ix_nearest = static_cast<int32_t>(round(safe_downgrade_to_int_range(ix)));
        int32_t iy_nearest = static_cast<int32_t>(round(safe_downgrade_to_int_range(iy)));

        T val = static_cast<T>(0);

        if (paddingMode == GridSamplePaddingMode::kZEROS)
        {
            if (within_bounds_2d<T>(iy_nearest, ix_nearest, H_in, W_in))
            {
                int32_t const input_offset
                    = n * C * H_in * W_in + c * H_in * W_in + iy_nearest * W_in + ix_nearest;
                val = input[input_offset];
            }
        }
        else if (paddingMode == GridSamplePaddingMode::kBORDER)
        {
            iy_nearest = max(0, min(iy_nearest, H_in - 1));
            ix_nearest = max(0, min(ix_nearest, W_in - 1));
            int32_t const input_offset = n * C * H_in * W_in + c * H_in * W_in + iy_nearest * W_in + ix_nearest;
            val = input[input_offset];
        }
        else // REFLECTION
        {
            iy_nearest = static_cast<int32_t>(reflect_coordinates(static_cast<T>(iy_nearest), 0, 2 * H_in));
            ix_nearest = static_cast<int32_t>(reflect_coordinates(static_cast<T>(ix_nearest), 0, 2 * W_in));
            iy_nearest = clip_coordinates(static_cast<T>(iy_nearest), H_in);
            ix_nearest = clip_coordinates(static_cast<T>(ix_nearest), W_in);
            int32_t const input_offset = n * C * H_in * W_in + c * H_in * W_in + iy_nearest * W_in + ix_nearest;
            val = input[input_offset];
        }

        output[index] = val;
    }
}

template <typename T>
cudaError_t gridSampleKernelLauncher(T const* input, T const* grid, T* output, int32_t N, int32_t C, int32_t H_in,
    int32_t W_in, int32_t H_out, int32_t W_out, GridSampleInterpolationMode interpolationMode,
    GridSamplePaddingMode paddingMode, bool alignCorners, cudaStream_t stream)
{
    int32_t const total_count = N * C * H_out * W_out;
    int32_t const threads = 256;
    int32_t const blocks = (total_count + threads - 1) / threads;

    gridSampleKernel<T><<<blocks, threads, 0, stream>>>(
        input, grid, output, N, C, H_in, W_in, H_out, W_out, interpolationMode, paddingMode, alignCorners);

    return cudaGetLastError();
}

// Explicit template instantiation
template cudaError_t gridSampleKernelLauncher<float>(float const* input, float const* grid, float* output, int32_t N,
    int32_t C, int32_t H_in, int32_t W_in, int32_t H_out, int32_t W_out, GridSampleInterpolationMode interpolationMode,
    GridSamplePaddingMode paddingMode, bool alignCorners, cudaStream_t stream);

template cudaError_t gridSampleKernelLauncher<__half>(__half const* input, __half const* grid, __half* output,
    int32_t N, int32_t C, int32_t H_in, int32_t W_in, int32_t H_out, int32_t W_out,
    GridSampleInterpolationMode interpolationMode, GridSamplePaddingMode paddingMode, bool alignCorners,
    cudaStream_t stream);
