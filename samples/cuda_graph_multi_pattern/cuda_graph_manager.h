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

#ifndef CUDA_GRAPH_MANAGER_H
#define CUDA_GRAPH_MANAGER_H

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace sample
{

//!
//! \brief Manages multiple CUDA graphs for different input patterns
//!
//! This class demonstrates the correct way to use CUDA graphs with TensorRT
//! when handling multiple input patterns. Each unique pattern gets its own
//! CUDA graph with fixed tensor addresses.
//!
class CudaGraphManager
{
public:
    //!
    //! \brief Constructor
    //!
    //! \param engine The TensorRT engine to use
    //! \param maxCacheSize Maximum number of graphs to cache (LRU eviction)
    //!
    CudaGraphManager(nvinfer1::ICudaEngine* engine, size_t maxCacheSize = 10);

    //!
    //! \brief Destructor - cleans up all graphs and contexts
    //!
    ~CudaGraphManager();

    //!
    //! \brief Execute inference with CUDA graph for given pattern
    //!
    //! \param patternId Unique identifier for this input pattern
    //! \param inputShapes Map of tensor names to their shapes
    //! \param inputData Map of tensor names to their host data pointers
    //! \param outputData Map of tensor names to their host data pointers
    //! \param stream CUDA stream to use for execution
    //!
    //! \return True if successful, false otherwise
    //!
    bool execute(
        const std::string& patternId,
        const std::map<std::string, nvinfer1::Dims>& inputShapes,
        const std::map<std::string, const void*>& inputData,
        std::map<std::string, void*>& outputData,
        cudaStream_t stream);

    //!
    //! \brief Get or create a graph for the given pattern
    //!
    //! If a graph for this pattern doesn't exist, it will be created and cached.
    //! If the cache is full, the least recently used graph will be evicted.
    //!
    //! \param patternId Unique identifier for this input pattern
    //! \param inputShapes Map of tensor names to their shapes
    //! \param stream CUDA stream to use for graph capture
    //!
    //! \return Pointer to the graph context, or nullptr on error
    //!
    struct GraphContext;
    GraphContext* getOrCreateGraph(
        const std::string& patternId,
        const std::map<std::string, nvinfer1::Dims>& inputShapes,
        cudaStream_t stream);

    //!
    //! \brief Clear all cached graphs
    //!
    void clearCache();

    //!
    //! \brief Get the number of cached graphs
    //!
    size_t getCacheSize() const { return mGraphCache.size(); }

    //!
    //! \brief Enable/disable verbose logging
    //!
    void setVerbose(bool verbose) { mVerbose = verbose; }

private:
    //!
    //! \brief Context for a single CUDA graph
    //!
    struct GraphContext
    {
        std::unique_ptr<nvinfer1::IExecutionContext> context;
        cudaGraphExec_t graphExec{nullptr};
        std::map<std::string, void*> deviceBuffers;
        std::map<std::string, nvinfer1::Dims> shapes;
        std::map<std::string, size_t> bufferSizes;
        std::chrono::steady_clock::time_point lastUsed;

        ~GraphContext()
        {
            if (graphExec)
            {
                cudaGraphExecDestroy(graphExec);
            }
            for (auto& pair : deviceBuffers)
            {
                cudaFree(pair.second);
            }
        }
    };

    //!
    //! \brief Allocate device buffers for a graph context
    //!
    bool allocateBuffers(GraphContext* ctx, const std::map<std::string, nvinfer1::Dims>& shapes);

    //!
    //! \brief Capture a CUDA graph for the given context
    //!
    bool captureGraph(GraphContext* ctx, cudaStream_t stream);

    //!
    //! \brief Evict the least recently used graph from cache
    //!
    void evictLRU();

    //!
    //! \brief Calculate buffer size for given shape and data type
    //!
    size_t calculateBufferSize(const nvinfer1::Dims& dims, nvinfer1::DataType dtype) const;

    nvinfer1::ICudaEngine* mEngine;
    std::map<std::string, std::unique_ptr<GraphContext>> mGraphCache;
    size_t mMaxCacheSize;
    bool mVerbose{false};
};

//!
//! \brief Helper class to demonstrate incorrect CUDA graph usage
//!
//! This class intentionally implements the WRONG pattern to show what NOT to do.
//! It reuses the same CUDA graph with different tensor addresses, which causes
//! the bug described in Issue #4651.
//!
class IncorrectCudaGraphUsage
{
public:
    IncorrectCudaGraphUsage(nvinfer1::ICudaEngine* engine);
    ~IncorrectCudaGraphUsage();

    //!
    //! \brief Execute inference - INCORRECT implementation
    //!
    //! This will produce incorrect results when alternating between patterns
    //! because it reuses the same graph with different tensor addresses.
    //!
    bool execute(
        const std::map<std::string, nvinfer1::Dims>& inputShapes,
        const std::map<std::string, const void*>& inputData,
        std::map<std::string, void*>& outputData,
        cudaStream_t stream);

private:
    nvinfer1::ICudaEngine* mEngine;
    std::unique_ptr<nvinfer1::IExecutionContext> mContext;
    cudaGraphExec_t mGraphExec{nullptr};
    std::map<std::string, void*> mDeviceBuffers;
    bool mGraphCaptured{false};
};

} // namespace sample

#endif // CUDA_GRAPH_MANAGER_H
