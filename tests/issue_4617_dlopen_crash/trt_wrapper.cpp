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

#include "trt_wrapper.h"
#include "NvInfer.h"
#include <iostream>
#include <memory>

//!
//! \brief Simple logger for TensorRT
//!
class Logger : public nvinfer1::ILogger
{
public:
    void log(Severity severity, const char* msg) noexcept override
    {
        // Only print errors and warnings
        if (severity <= Severity::kWARNING)
        {
            std::cout << "[TRT] " << msg << std::endl;
        }
    }
} gLogger;

extern "C" int test_tensorrt_builder()
{
    std::cout << "  Creating TensorRT builder..." << std::endl;

    // Create a TensorRT builder
    // This is where TensorRT loads libnvinfer_builder_resource.so internally
    nvinfer1::IBuilder* builder = nvinfer1::createInferBuilder(gLogger);
    if (!builder)
    {
        std::cerr << "  ERROR: Failed to create TensorRT builder" << std::endl;
        return 1;
    }

    std::cout << "  Builder created successfully" << std::endl;
    std::cout << "  TensorRT version: " << NV_TENSORRT_MAJOR << "." 
              << NV_TENSORRT_MINOR << "." << NV_TENSORRT_PATCH << std::endl;

    // Perform some basic operations
    std::cout << "  Testing builder operations..." << std::endl;
    
    // Get platform capabilities
    int32_t numDLAEngines = builder->getNbDLACores();
    std::cout << "  Number of DLA engines: " << numDLAEngines << std::endl;

    // Clean up - destroy the builder
    std::cout << "  Destroying builder..." << std::endl;
    delete builder;
    std::cout << "  Builder destroyed" << std::endl;

    // The issue: When this library is unloaded via dlclose(), TensorRT's
    // static destructors will try to dlclose() libnvinfer_builder_resource.so
    // This causes a crash due to destructor ordering issues in glibc when
    // the parent library is being unloaded.

    return 0;
}
