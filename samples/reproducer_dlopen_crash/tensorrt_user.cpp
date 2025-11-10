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

//!
//! \file tensorrt_user.cpp
//! \brief Shared library that uses TensorRT IBuilder
//!
//! This shared library is loaded via dlopen() and uses TensorRT's IBuilder interface.
//! The issue occurs when this library is unloaded and TensorRT's static destructor
//! attempts to call dlclose() on libnvinfer_builder_resource.so.
//!

#include "NvInfer.h"
#include <iostream>
#include <memory>

// Simple logger for TensorRT
class SimpleLogger : public nvinfer1::ILogger
{
public:
    void log(Severity severity, const char* msg) noexcept override
    {
        // Only print warnings and errors
        if (severity <= Severity::kWARNING)
        {
            std::cout << "[TensorRT] " << msg << std::endl;
        }
    }
} gLogger;

//!
//! \brief Test function that creates and destroys a TensorRT IBuilder
//!
//! This function demonstrates typical TensorRT usage that triggers the bug.
//! The IBuilder is created and destroyed within this function, but the issue
//! occurs later when the library is unloaded and static destructors run.
//!
extern "C" int testTensorRT()
{
    std::cout << "  [tensorrt_user] Creating TensorRT builder..." << std::endl;
    
    // Create a TensorRT builder
    // This will internally load libnvinfer_builder_resource.so
    nvinfer1::IBuilder* builder = nvinfer1::createInferBuilder(gLogger);
    
    if (!builder)
    {
        std::cerr << "  [tensorrt_user] ERROR: Failed to create TensorRT builder" << std::endl;
        return 1;
    }
    
    std::cout << "  [tensorrt_user] Builder created successfully" << std::endl;
    std::cout << "  [tensorrt_user] TensorRT version: " 
              << NV_TENSORRT_MAJOR << "." 
              << NV_TENSORRT_MINOR << "." 
              << NV_TENSORRT_PATCH << std::endl;
    
    // Query some builder properties
    int32_t numDLACores = builder->getNbDLACores();
    std::cout << "  [tensorrt_user] Number of DLA cores: " << numDLACores << std::endl;
    
    // Create a simple network to ensure builder is fully initialized
    uint32_t flags = 1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    nvinfer1::INetworkDefinition* network = builder->createNetworkV2(flags);
    
    if (network)
    {
        std::cout << "  [tensorrt_user] Network created successfully" << std::endl;
        delete network;
        std::cout << "  [tensorrt_user] Network destroyed" << std::endl;
    }
    
    // Destroy the builder
    std::cout << "  [tensorrt_user] Destroying builder..." << std::endl;
    delete builder;
    std::cout << "  [tensorrt_user] Builder destroyed successfully" << std::endl;
    
    // At this point, TensorRT has loaded libnvinfer_builder_resource.so
    // The bug will manifest when this shared library is unloaded (dlclose)
    // and TensorRT's static destructor tries to dlclose() the resource library
    
    return 0;
}

//!
//! \brief Alternative test using RAII pattern
//!
//! This demonstrates that the issue is not related to how the builder is managed,
//! but rather to the static destructor behavior.
//!
extern "C" int testTensorRTWithRAII()
{
    std::cout << "  [tensorrt_user] Testing with RAII pattern..." << std::endl;
    
    {
        std::unique_ptr<nvinfer1::IBuilder, void(*)(nvinfer1::IBuilder*)> builder(
            nvinfer1::createInferBuilder(gLogger),
            [](nvinfer1::IBuilder* b) { delete b; }
        );
        
        if (!builder)
        {
            std::cerr << "  [tensorrt_user] ERROR: Failed to create builder" << std::endl;
            return 1;
        }
        
        std::cout << "  [tensorrt_user] Builder created and will be auto-destroyed" << std::endl;
    }
    
    std::cout << "  [tensorrt_user] Builder auto-destroyed" << std::endl;
    return 0;
}
