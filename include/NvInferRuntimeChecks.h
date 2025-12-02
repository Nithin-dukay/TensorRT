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

#ifndef NV_INFER_RUNTIME_CHECKS_H
#define NV_INFER_RUNTIME_CHECKS_H

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace nvinfer1
{
namespace runtime_checks
{

//!
//! \brief Helper class to track tensor addresses and detect potential CUDA graph issues
//!
//! This class helps detect common mistakes when using CUDA graphs with TensorRT,
//! particularly the issue described in GitHub Issue #4651 where tensor addresses
//! change after graph capture, leading to inconsistent outputs.
//!
//! Usage:
//!   CudaGraphValidator validator;
//!   validator.recordTensorAddresses(context);
//!   // ... capture CUDA graph ...
//!   validator.validateTensorAddresses(context);  // Warns if addresses changed
//!
class CudaGraphValidator
{
public:
    //!
    //! \brief Record current tensor addresses from an execution context
    //!
    //! Call this before capturing a CUDA graph to record the tensor addresses
    //! that will be captured in the graph.
    //!
    //! \param context The execution context to record addresses from
    //! \param graphId Optional identifier for this graph (for tracking multiple graphs)
    //!
    void recordTensorAddresses(IExecutionContext* context, const std::string& graphId = "default")
    {
        if (!context)
        {
            std::cerr << "[CudaGraphValidator] ERROR: Null context provided" << std::endl;
            return;
        }

        ICudaEngine const& engine = context->getEngine();
        std::map<std::string, void const*> addresses;

        for (int32_t i = 0; i < engine.getNbIOTensors(); ++i)
        {
            char const* name = engine.getIOTensorName(i);
            void const* addr = context->getTensorAddress(name);
            addresses[name] = addr;
        }

        mRecordedAddresses[graphId] = addresses;
        mGraphCaptured[graphId] = false;
    }

    //!
    //! \brief Mark that a CUDA graph has been captured
    //!
    //! Call this after successfully capturing a CUDA graph.
    //!
    //! \param graphId Identifier for this graph
    //!
    void markGraphCaptured(const std::string& graphId = "default")
    {
        mGraphCaptured[graphId] = true;
    }

    //!
    //! \brief Validate that tensor addresses haven't changed since recording
    //!
    //! Call this before launching a CUDA graph to verify that tensor addresses
    //! are still the same as when the graph was captured. If addresses have changed,
    //! this will print a warning.
    //!
    //! \param context The execution context to validate
    //! \param graphId Identifier for this graph
    //!
    //! \return True if addresses are valid, false if they have changed
    //!
    bool validateTensorAddresses(IExecutionContext* context, const std::string& graphId = "default")
    {
        if (!context)
        {
            std::cerr << "[CudaGraphValidator] ERROR: Null context provided" << std::endl;
            return false;
        }

        if (mRecordedAddresses.find(graphId) == mRecordedAddresses.end())
        {
            std::cerr << "[CudaGraphValidator] WARNING: No recorded addresses for graph '" 
                      << graphId << "'. Call recordTensorAddresses() first." << std::endl;
            return false;
        }

        if (!mGraphCaptured[graphId])
        {
            std::cerr << "[CudaGraphValidator] WARNING: Graph '" << graphId 
                      << "' has not been marked as captured. Call markGraphCaptured() after capture." 
                      << std::endl;
        }

        ICudaEngine const& engine = context->getEngine();
        std::map<std::string, void const*> const& recordedAddresses = mRecordedAddresses[graphId];
        bool allValid = true;

        for (int32_t i = 0; i < engine.getNbIOTensors(); ++i)
        {
            char const* name = engine.getIOTensorName(i);
            void const* currentAddr = context->getTensorAddress(name);
            
            auto it = recordedAddresses.find(name);
            if (it == recordedAddresses.end())
            {
                std::cerr << "[CudaGraphValidator] WARNING: Tensor '" << name 
                          << "' was not recorded" << std::endl;
                allValid = false;
                continue;
            }

            void const* recordedAddr = it->second;
            if (currentAddr != recordedAddr)
            {
                std::cerr << "[CudaGraphValidator] ERROR: Tensor address changed for '" << name << "'!" 
                          << std::endl;
                std::cerr << "  Recorded address: " << recordedAddr << std::endl;
                std::cerr << "  Current address:  " << currentAddr << std::endl;
                std::cerr << "  This will cause the CUDA graph to use stale addresses!" << std::endl;
                std::cerr << "  Solution: Either use the same addresses, or recapture the graph." 
                          << std::endl;
                allValid = false;
            }
        }

        return allValid;
    }

    //!
    //! \brief Clear recorded addresses for a specific graph
    //!
    //! \param graphId Identifier for the graph to clear
    //!
    void clearGraph(const std::string& graphId = "default")
    {
        mRecordedAddresses.erase(graphId);
        mGraphCaptured.erase(graphId);
    }

    //!
    //! \brief Clear all recorded addresses
    //!
    void clearAll()
    {
        mRecordedAddresses.clear();
        mGraphCaptured.clear();
    }

private:
    std::map<std::string, std::map<std::string, void const*>> mRecordedAddresses;
    std::map<std::string, bool> mGraphCaptured;
};

//!
//! \brief Helper class to detect shape changes that require graph recapture
//!
class ShapeChangeDetector
{
public:
    //!
    //! \brief Record current input shapes
    //!
    //! \param context The execution context
    //! \param graphId Identifier for this graph
    //!
    void recordShapes(IExecutionContext* context, const std::string& graphId = "default")
    {
        if (!context)
        {
            return;
        }

        ICudaEngine const& engine = context->getEngine();
        std::map<std::string, Dims> shapes;

        for (int32_t i = 0; i < engine.getNbIOTensors(); ++i)
        {
            char const* name = engine.getIOTensorName(i);
            if (engine.getTensorIOMode(name) == TensorIOMode::kINPUT)
            {
                shapes[name] = context->getTensorShape(name);
            }
        }

        mRecordedShapes[graphId] = shapes;
    }

    //!
    //! \brief Check if shapes have changed since recording
    //!
    //! \param context The execution context
    //! \param graphId Identifier for this graph
    //!
    //! \return True if shapes have changed, false otherwise
    //!
    bool shapesChanged(IExecutionContext* context, const std::string& graphId = "default")
    {
        if (!context)
        {
            return false;
        }

        if (mRecordedShapes.find(graphId) == mRecordedShapes.end())
        {
            return true; // No recorded shapes, consider it changed
        }

        ICudaEngine const& engine = context->getEngine();
        std::map<std::string, Dims> const& recordedShapes = mRecordedShapes[graphId];

        for (int32_t i = 0; i < engine.getNbIOTensors(); ++i)
        {
            char const* name = engine.getIOTensorName(i);
            if (engine.getTensorIOMode(name) == TensorIOMode::kINPUT)
            {
                Dims currentShape = context->getTensorShape(name);
                auto it = recordedShapes.find(name);
                
                if (it == recordedShapes.end())
                {
                    return true;
                }

                Dims const& recordedShape = it->second;
                if (!dimsEqual(currentShape, recordedShape))
                {
                    std::cerr << "[ShapeChangeDetector] WARNING: Shape changed for '" << name << "'!" 
                              << std::endl;
                    std::cerr << "  Recorded shape: " << recordedShape << std::endl;
                    std::cerr << "  Current shape:  " << currentShape << std::endl;
                    std::cerr << "  CUDA graph must be recaptured!" << std::endl;
                    return true;
                }
            }
        }

        return false;
    }

    //!
    //! \brief Clear recorded shapes
    //!
    void clear(const std::string& graphId = "default")
    {
        mRecordedShapes.erase(graphId);
    }

private:
    bool dimsEqual(Dims const& a, Dims const& b) const
    {
        if (a.nbDims != b.nbDims)
        {
            return false;
        }
        for (int32_t i = 0; i < a.nbDims; ++i)
        {
            if (a.d[i] != b.d[i])
            {
                return false;
            }
        }
        return true;
    }

    std::map<std::string, std::map<std::string, Dims>> mRecordedShapes;
};

//!
//! \brief RAII helper for CUDA graph validation
//!
//! This class provides automatic validation of CUDA graph usage through RAII.
//! It records tensor addresses on construction and validates them on destruction.
//!
//! Usage:
//!   {
//!       CudaGraphGuard guard(context, "my_graph");
//!       // ... capture CUDA graph ...
//!       guard.markCaptured();
//!   }  // Automatically validates on destruction
//!
class CudaGraphGuard
{
public:
    CudaGraphGuard(IExecutionContext* context, const std::string& graphId = "default")
        : mContext(context)
        , mGraphId(graphId)
        , mValidateOnDestroy(false)
    {
        mValidator.recordTensorAddresses(context, graphId);
        mShapeDetector.recordShapes(context, graphId);
    }

    ~CudaGraphGuard()
    {
        if (mValidateOnDestroy && mContext)
        {
            mValidator.validateTensorAddresses(mContext, mGraphId);
        }
    }

    void markCaptured()
    {
        mValidator.markGraphCaptured(mGraphId);
        mValidateOnDestroy = true;
    }

    bool validate()
    {
        return mValidator.validateTensorAddresses(mContext, mGraphId);
    }

    bool shapesChanged()
    {
        return mShapeDetector.shapesChanged(mContext, mGraphId);
    }

private:
    IExecutionContext* mContext;
    std::string mGraphId;
    CudaGraphValidator mValidator;
    ShapeChangeDetector mShapeDetector;
    bool mValidateOnDestroy;
};

} // namespace runtime_checks
} // namespace nvinfer1

//!
//! \brief Macro to enable CUDA graph validation in debug builds
//!
#ifdef NDEBUG
#define TRT_CUDA_GRAPH_VALIDATE(context, graphId) ((void)0)
#define TRT_CUDA_GRAPH_RECORD(context, graphId) ((void)0)
#define TRT_CUDA_GRAPH_MARK_CAPTURED(graphId) ((void)0)
#else
#define TRT_CUDA_GRAPH_VALIDATE(context, graphId) \
    do { \
        static nvinfer1::runtime_checks::CudaGraphValidator validator; \
        validator.validateTensorAddresses(context, graphId); \
    } while(0)

#define TRT_CUDA_GRAPH_RECORD(context, graphId) \
    do { \
        static nvinfer1::runtime_checks::CudaGraphValidator validator; \
        validator.recordTensorAddresses(context, graphId); \
    } while(0)

#define TRT_CUDA_GRAPH_MARK_CAPTURED(graphId) \
    do { \
        static nvinfer1::runtime_checks::CudaGraphValidator validator; \
        validator.markGraphCaptured(graphId); \
    } while(0)
#endif

#endif // NV_INFER_RUNTIME_CHECKS_H
