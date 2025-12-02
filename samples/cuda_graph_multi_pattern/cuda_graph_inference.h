/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifndef CUDA_GRAPH_INFERENCE_H
#define CUDA_GRAPH_INFERENCE_H

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace nvinfer1;

//!
//! \brief Helper structure to hold CUDA graph context
//!
struct GraphContext
{
    cudaGraphExec_t graphExec{nullptr};
    void* inputBuffer{nullptr};
    void* outputBuffer{nullptr};
    Dims inputShape;
    size_t inputSize{0};
    size_t outputSize{0};

    ~GraphContext()
    {
        if (graphExec)
        {
            cudaGraphExecDestroy(graphExec);
        }
        if (inputBuffer)
        {
            cudaFree(inputBuffer);
        }
        if (outputBuffer)
        {
            cudaFree(outputBuffer);
        }
    }
};

//!
//! \brief Approach 1: Separate CUDA graphs for each pattern
//!
//! This approach creates and caches a separate CUDA graph for each unique
//! input pattern. Each graph has its own fixed tensor addresses.
//!
class SeparateGraphsInference
{
public:
    SeparateGraphsInference(ICudaEngine* engine);
    ~SeparateGraphsInference();

    //!
    //! \brief Run inference for a specific pattern
    //!
    //! \param patternId Unique identifier for the input pattern
    //! \param shape Input tensor shape
    //! \param inputData Host pointer to input data
    //! \param outputData Host pointer to output data buffer
    //!
    void infer(const std::string& patternId, const Dims& shape, const void* inputData, void* outputData);

private:
    GraphContext& getOrCreateGraph(const std::string& patternId, const Dims& shape);
    size_t calculateBufferSize(const Dims& shape, DataType dtype);

    ICudaEngine* mEngine;
    IExecutionContext* mContext;
    cudaStream_t mStream;
    std::map<std::string, GraphContext> mGraphCache;
};

//!
//! \brief Approach 2: Separate execution contexts for each pattern
//!
//! This approach creates a separate execution context for each pattern,
//! providing better isolation between patterns.
//!
class SeparateContextsInference
{
public:
    SeparateContextsInference(ICudaEngine* engine);
    ~SeparateContextsInference();

    void infer(const std::string& patternId, const Dims& shape, const void* inputData, void* outputData);

private:
    struct PatternContext
    {
        IExecutionContext* context{nullptr};
        cudaGraphExec_t graphExec{nullptr};
        void* inputBuffer{nullptr};
        void* outputBuffer{nullptr};
        Dims inputShape;
        size_t inputSize{0};
        size_t outputSize{0};

        ~PatternContext()
        {
            if (graphExec)
            {
                cudaGraphExecDestroy(graphExec);
            }
            if (context)
            {
                delete context;
            }
            if (inputBuffer)
            {
                cudaFree(inputBuffer);
            }
            if (outputBuffer)
            {
                cudaFree(outputBuffer);
            }
        }
    };

    PatternContext& getOrCreateContext(const std::string& patternId, const Dims& shape);
    size_t calculateBufferSize(const Dims& shape, DataType dtype);

    ICudaEngine* mEngine;
    cudaStream_t mStream;
    std::map<std::string, PatternContext> mContextCache;
};

//!
//! \brief Approach 3: Fixed buffers with data copying
//!
//! This approach uses fixed tensor addresses and copies data to/from
//! these buffers. Best for models with a single or few input shapes.
//!
class FixedBuffersInference
{
public:
    FixedBuffersInference(ICudaEngine* engine, const Dims& fixedShape);
    ~FixedBuffersInference();

    //!
    //! \brief Run inference with fixed buffers
    //!
    //! \param inputData Host pointer to input data
    //! \param outputData Host pointer to output data buffer
    //!
    //! \note Input shape must match the fixed shape specified in constructor
    //!
    void infer(const void* inputData, void* outputData);

    //!
    //! \brief Reinitialize with a new shape
    //!
    //! This will destroy the old graph and create a new one.
    //!
    void reinitialize(const Dims& newShape);

private:
    void initialize(const Dims& shape);
    void cleanup();
    size_t calculateBufferSize(const Dims& shape, DataType dtype);

    ICudaEngine* mEngine;
    IExecutionContext* mContext;
    cudaStream_t mStream;
    cudaGraphExec_t mGraphExec;
    void* mInputBuffer;
    void* mOutputBuffer;
    Dims mCurrentShape;
    size_t mInputSize;
    size_t mOutputSize;
};

//!
//! \brief Utility class for managing CUDA graph cache with LRU eviction
//!
class GraphCacheManager
{
public:
    GraphCacheManager(size_t maxCacheSize = 10);
    ~GraphCacheManager() = default;

    //!
    //! \brief Get or create a graph for the given pattern
    //!
    GraphContext* getOrCreate(const std::string& patternId,
        std::function<GraphContext*()> createFunc);

    //!
    //! \brief Clear all cached graphs
    //!
    void clear();

    //!
    //! \brief Get current cache size
    //!
    size_t size() const { return mCache.size(); }

private:
    void evictLRU();

    size_t mMaxCacheSize;
    std::map<std::string, std::unique_ptr<GraphContext>> mCache;
    std::vector<std::string> mLRUList; // Most recently used at the end
};

//!
//! \brief Helper function to create a pattern ID from shape
//!
std::string createPatternId(const Dims& shape);

//!
//! \brief Helper function to compare two Dims
//!
bool dimsEqual(const Dims& a, const Dims& b);

#endif // CUDA_GRAPH_INFERENCE_H
