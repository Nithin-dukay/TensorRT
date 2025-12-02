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

namespace sample {

//!
//! \brief Manages CUDA graphs for TensorRT inference with multiple input patterns
//!
//! This class demonstrates the correct way to use CUDA graphs with TensorRT when
//! handling multiple input patterns. It addresses the issue where alternating
//! request patterns can produce inconsistent outputs due to improper state management.
//!
//! Key features:
//! - Maintains separate CUDA graphs for each unique input pattern
//! - Properly manages tensor addresses during graph capture
//! - Implements efficient graph caching and reuse
//! - Handles dynamic input shapes correctly
//!
class CudaGraphManager
{
public:
    //!
    //! \brief Constructor
    //!
    //! \param engine The TensorRT engine to use for inference
    //! \param maxCachedGraphs Maximum number of graphs to cache (0 = unlimited)
    //!
    CudaGraphManager(nvinfer1::ICudaEngine* engine, size_t maxCachedGraphs = 10);

    //!
    //! \brief Destructor - cleans up all CUDA graphs and contexts
    //!
    ~CudaGraphManager();

    //!
    //! \brief Run inference with CUDA graph for the given input pattern
    //!
    //! This method will:
    //! 1. Generate a pattern key based on input shapes
    //! 2. Look up or create a CUDA graph for this pattern
    //! 3. Copy input data to device buffers
    //! 4. Launch the CUDA graph
    //! 5. Copy output data back to host
    //!
    //! \param inputShapes Map of tensor names to their shapes
    //! \param inputData Map of tensor names to their host data pointers
    //! \param outputData Map of tensor names to their host data pointers (output)
    //! \param stream CUDA stream to use for operations
    //!
    //! \return true on success, false on failure
    //!
    bool infer(
        const std::map<std::string, nvinfer1::Dims>& inputShapes,
        const std::map<std::string, void*>& inputData,
        std::map<std::string, void*>& outputData,
        cudaStream_t stream = nullptr);

    //!
    //! \brief Invalidate and remove a cached graph for a specific pattern
    //!
    //! \param patternKey The pattern key to invalidate
    //!
    void invalidateGraph(const std::string& patternKey);

    //!
    //! \brief Clear all cached graphs
    //!
    void clearAllGraphs();

    //!
    //! \brief Get the number of cached graphs
    //!
    //! \return Number of graphs currently in cache
    //!
    size_t getCachedGraphCount() const { return mGraphCache.size(); }

    //!
    //! \brief Enable or disable verbose logging
    //!
    //! \param verbose true to enable verbose logging
    //!
    void setVerbose(bool verbose) { mVerbose = verbose; }

private:
    //!
    //! \brief Structure to hold graph-related data for a specific pattern
    //!
    struct GraphData
    {
        cudaGraph_t graph{nullptr};
        cudaGraphExec_t graphExec{nullptr};
        nvinfer1::IExecutionContext* context{nullptr};
        std::map<std::string, void*> deviceBuffers;
        std::map<std::string, size_t> bufferSizes;
        std::map<std::string, nvinfer1::Dims> shapes;
        uint64_t lastUsedTimestamp{0};
    };

    //!
    //! \brief Generate a unique key for an input pattern
    //!
    //! \param inputShapes Map of tensor names to their shapes
    //! \return Unique string key for this pattern
    //!
    std::string generatePatternKey(const std::map<std::string, nvinfer1::Dims>& inputShapes) const;

    //!
    //! \brief Create and cache a new CUDA graph for the given pattern
    //!
    //! \param patternKey Unique key for this pattern
    //! \param inputShapes Map of tensor names to their shapes
    //! \param stream CUDA stream to use
    //!
    //! \return Pointer to GraphData on success, nullptr on failure
    //!
    GraphData* createGraph(
        const std::string& patternKey,
        const std::map<std::string, nvinfer1::Dims>& inputShapes,
        cudaStream_t stream);

    //!
    //! \brief Allocate device buffers for a specific pattern
    //!
    //! \param graphData The GraphData structure to populate
    //! \param inputShapes Map of tensor names to their shapes
    //!
    //! \return true on success, false on failure
    //!
    bool allocateBuffers(GraphData& graphData, const std::map<std::string, nvinfer1::Dims>& inputShapes);

    //!
    //! \brief Free device buffers for a GraphData structure
    //!
    //! \param graphData The GraphData structure to clean up
    //!
    void freeBuffers(GraphData& graphData);

    //!
    //! \brief Evict least recently used graph if cache is full
    //!
    void evictLRUGraph();

    //!
    //! \brief Calculate buffer size for a tensor
    //!
    //! \param dims Tensor dimensions
    //! \param dataType Tensor data type
    //!
    //! \return Size in bytes
    //!
    size_t calculateBufferSize(const nvinfer1::Dims& dims, nvinfer1::DataType dataType) const;

    //!
    //! \brief Get current timestamp for LRU tracking
    //!
    //! \return Current timestamp
    //!
    uint64_t getCurrentTimestamp() const;

    //!
    //! \brief Log message if verbose mode is enabled
    //!
    template<typename... Args>
    void log(const char* format, Args... args) const;

    nvinfer1::ICudaEngine* mEngine;
    std::map<std::string, std::unique_ptr<GraphData>> mGraphCache;
    size_t mMaxCachedGraphs;
    bool mVerbose{false};
    cudaStream_t mDefaultStream{nullptr};
    bool mOwnsDefaultStream{false};
};

} // namespace sample

#endif // CUDA_GRAPH_MANAGER_H
