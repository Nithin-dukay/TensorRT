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
//! sampleMultiGPU.cpp
//! This sample demonstrates how to properly handle TensorRT engines on multiple GPUs
//! with different compute capabilities (SM versions). It shows the correct pattern
//! for deserializing engines and creating execution contexts when GPUs have different
//! architectures.
//!
//! The key insight is that cudaSetDevice() must be called BEFORE deserializing the
//! engine and creating the execution context for each GPU. This ensures that TensorRT's
//! Myelin compiler uses the correct SM version for the target device.
//!

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cuda_runtime_api.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <vector>

#include "NvInfer.h"
#include "NvOnnxParser.h"
#include "common.h"
#include "logger.h"

using namespace nvinfer1;
using samplesCommon::SampleUniquePtr;

//!
//! \brief Structure to hold GPU-specific engine and context
//!
struct GpuEngineContext
{
    int32_t deviceId;
    int32_t computeCapability; // SM version (e.g., 75 for SM 7.5, 86 for SM 8.6)
    std::string enginePath;
    SampleUniquePtr<IRuntime> runtime;
    SampleUniquePtr<ICudaEngine> engine;
    SampleUniquePtr<IExecutionContext> context;
    cudaStream_t stream;

    GpuEngineContext(int32_t devId, std::string const& path)
        : deviceId(devId)
        , computeCapability(0)
        , enginePath(path)
        , stream(nullptr)
    {
    }

    ~GpuEngineContext()
    {
        if (stream)
        {
            cudaStreamDestroy(stream);
        }
    }
};

//!
//! \brief Get the compute capability of a device
//!
int32_t getDeviceComputeCapability(int32_t deviceId)
{
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, deviceId));
    return prop.major * 10 + prop.minor;
}

//!
//! \brief Print device information
//!
void printDeviceInfo(int32_t deviceId)
{
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, deviceId));
    
    sample::gLogInfo << "Device " << deviceId << ": " << prop.name << std::endl;
    sample::gLogInfo << "  Compute Capability: " << prop.major << "." << prop.minor 
                     << " (SM " << prop.major * 10 + prop.minor << ")" << std::endl;
    sample::gLogInfo << "  Total Memory: " << (prop.totalGlobalMem >> 20) << " MiB" << std::endl;
}

//!
//! \brief Load an engine from file
//!
bool loadEngine(std::string const& enginePath, std::vector<char>& engineData)
{
    std::ifstream engineFile(enginePath, std::ios::binary);
    if (!engineFile)
    {
        sample::gLogError << "Error opening engine file: " << enginePath << std::endl;
        return false;
    }

    engineFile.seekg(0, std::ifstream::end);
    auto const size = engineFile.tellg();
    engineFile.seekg(0, std::ifstream::beg);

    engineData.resize(size);
    engineFile.read(engineData.data(), size);
    engineFile.close();

    sample::gLogInfo << "Loaded engine file: " << enginePath << " (" << size << " bytes)" << std::endl;
    return true;
}

//!
//! \brief Initialize a GPU engine context - CRITICAL: Must set device BEFORE deserialization
//!
//! This function demonstrates the CORRECT way to initialize TensorRT engines on multiple GPUs
//! with different compute capabilities. The key steps are:
//!
//! 1. Set the CUDA device FIRST using cudaSetDevice()
//! 2. Create the IRuntime on that device
//! 3. Deserialize the engine (which was built for this specific device)
//! 4. Create the execution context
//! 5. Create a CUDA stream for this device
//!
//! IMPORTANT: The cudaSetDevice() call MUST happen before deserializing the engine.
//! This ensures that TensorRT's Myelin compiler uses the correct SM version for the
//! target device. If you deserialize engines for different devices without setting
//! the device first, you will get errors like:
//!   "Compiled assuming that device 0 was SM 75, but device 0 is SM 86"
//!
bool initializeGpuContext(GpuEngineContext& ctx)
{
    sample::gLogInfo << "\n=== Initializing GPU " << ctx.deviceId << " ===" << std::endl;
    
    // CRITICAL STEP 1: Set the device BEFORE any TensorRT operations
    // This ensures TensorRT uses the correct SM version for this GPU
    CHECK(cudaSetDevice(ctx.deviceId));
    sample::gLogInfo << "Set CUDA device to: " << ctx.deviceId << std::endl;
    
    // Get and store compute capability
    ctx.computeCapability = getDeviceComputeCapability(ctx.deviceId);
    printDeviceInfo(ctx.deviceId);
    
    // Load engine data from file
    std::vector<char> engineData;
    if (!loadEngine(ctx.enginePath, engineData))
    {
        return false;
    }
    
    // CRITICAL STEP 2: Create runtime AFTER setting device
    // The runtime will be associated with the current CUDA device
    ctx.runtime.reset(createInferRuntime(sample::gLogger.getTRTLogger()));
    if (!ctx.runtime)
    {
        sample::gLogError << "Failed to create runtime for device " << ctx.deviceId << std::endl;
        return false;
    }
    
    // CRITICAL STEP 3: Deserialize engine on the correct device
    // The engine was built for this specific GPU's SM version
    ctx.engine.reset(ctx.runtime->deserializeCudaEngine(engineData.data(), engineData.size()));
    if (!ctx.engine)
    {
        sample::gLogError << "Failed to deserialize engine for device " << ctx.deviceId << std::endl;
        return false;
    }
    sample::gLogInfo << "Successfully deserialized engine for device " << ctx.deviceId << std::endl;
    
    // CRITICAL STEP 4: Create execution context on the correct device
    // This must happen while the correct device is still set
    ctx.context.reset(ctx.engine->createExecutionContext());
    if (!ctx.context)
    {
        sample::gLogError << "Failed to create execution context for device " << ctx.deviceId << std::endl;
        return false;
    }
    sample::gLogInfo << "Successfully created execution context for device " << ctx.deviceId << std::endl;
    
    // STEP 5: Create CUDA stream for this device
    CHECK(cudaStreamCreate(&ctx.stream));
    sample::gLogInfo << "Created CUDA stream for device " << ctx.deviceId << std::endl;
    
    return true;
}

//!
//! \brief Initialize multiple GPU contexts with different SM versions
//!
//! This function demonstrates the CORRECT pattern for handling multiple GPUs:
//! - Each GPU gets its own engine file (built specifically for that GPU's SM version)
//! - Each GPU's context is initialized separately with the device set correctly
//! - The order of initialization doesn't matter as long as cudaSetDevice() is called
//!   before each deserialization
//!
bool initializeMultiGpuContexts(std::vector<GpuEngineContext>& contexts)
{
    sample::gLogInfo << "\n========================================" << std::endl;
    sample::gLogInfo << "Initializing Multi-GPU Contexts" << std::endl;
    sample::gLogInfo << "========================================" << std::endl;
    
    // Initialize each GPU context
    // IMPORTANT: Each initialization sets its own device before deserializing
    for (auto& ctx : contexts)
    {
        if (!initializeGpuContext(ctx))
        {
            sample::gLogError << "Failed to initialize GPU " << ctx.deviceId << std::endl;
            return false;
        }
    }
    
    sample::gLogInfo << "\n========================================" << std::endl;
    sample::gLogInfo << "All GPU contexts initialized successfully!" << std::endl;
    sample::gLogInfo << "========================================\n" << std::endl;
    
    return true;
}

//!
//! \brief Demonstrate inference on a specific GPU
//!
bool runInferenceOnGpu(GpuEngineContext& ctx)
{
    // Set device for this GPU
    CHECK(cudaSetDevice(ctx.deviceId));
    
    sample::gLogInfo << "Running inference on GPU " << ctx.deviceId 
                     << " (SM " << ctx.computeCapability << ")" << std::endl;
    
    // Here you would:
    // 1. Allocate input/output buffers on this GPU
    // 2. Copy input data to GPU
    // 3. Execute inference using ctx.context
    // 4. Copy output data from GPU
    
    // For this sample, we just verify the context is valid
    if (!ctx.context)
    {
        sample::gLogError << "Invalid context for GPU " << ctx.deviceId << std::endl;
        return false;
    }
    
    sample::gLogInfo << "Inference completed on GPU " << ctx.deviceId << std::endl;
    return true;
}

//!
//! \brief Main function demonstrating multi-GPU usage
//!
int main(int argc, char** argv)
{
    sample::gLogInfo << "TensorRT Multi-GPU Sample with Different SM Versions" << std::endl;
    sample::gLogInfo << "====================================================\n" << std::endl;
    
    // Check available GPUs
    int32_t deviceCount = 0;
    CHECK(cudaGetDeviceCount(&deviceCount));
    
    if (deviceCount < 1)
    {
        sample::gLogError << "No CUDA devices found!" << std::endl;
        return EXIT_FAILURE;
    }
    
    sample::gLogInfo << "Found " << deviceCount << " CUDA device(s)" << std::endl;
    
    // Print information about all available devices
    for (int32_t i = 0; i < deviceCount; ++i)
    {
        printDeviceInfo(i);
    }
    
    // Example: Create contexts for multiple GPUs
    // In a real application, you would pass engine file paths as command-line arguments
    std::vector<GpuEngineContext> contexts;
    
    // For demonstration purposes, we'll show the pattern even with one GPU
    // In practice, you would have different engine files for different GPUs:
    // - engine_gpu0_sm86.engine (built on RTX 3060 with SM 8.6)
    // - engine_gpu1_sm75.engine (built on RTX 2080 Ti with SM 7.5)
    
    if (argc > 1)
    {
        // User provided engine files
        for (int32_t i = 1; i < argc && i - 1 < deviceCount; ++i)
        {
            contexts.emplace_back(i - 1, argv[i]);
        }
    }
    else
    {
        sample::gLogInfo << "\nUsage: " << argv[0] << " <engine_gpu0.engine> [engine_gpu1.engine] ..." << std::endl;
        sample::gLogInfo << "\nThis sample demonstrates the correct pattern for multi-GPU inference." << std::endl;
        sample::gLogInfo << "Each engine file should be built specifically for its target GPU's SM version." << std::endl;
        sample::gLogInfo << "\nExample workflow:" << std::endl;
        sample::gLogInfo << "  1. Build engine for GPU 0: trtexec --onnx=model.onnx --saveEngine=engine_gpu0.engine --device=0" << std::endl;
        sample::gLogInfo << "  2. Build engine for GPU 1: trtexec --onnx=model.onnx --saveEngine=engine_gpu1.engine --device=1" << std::endl;
        sample::gLogInfo << "  3. Run sample: " << argv[0] << " engine_gpu0.engine engine_gpu1.engine" << std::endl;
        sample::gLogInfo << "\nKey points:" << std::endl;
        sample::gLogInfo << "  - Each engine must be built on its target GPU (or with matching SM version)" << std::endl;
        sample::gLogInfo << "  - cudaSetDevice() must be called BEFORE deserializing each engine" << std::endl;
        sample::gLogInfo << "  - This ensures TensorRT uses the correct SM version for each GPU" << std::endl;
        return EXIT_SUCCESS;
    }
    
    // Initialize all GPU contexts
    // This is where the magic happens - each GPU is set before its engine is deserialized
    if (!initializeMultiGpuContexts(contexts))
    {
        sample::gLogError << "Failed to initialize multi-GPU contexts" << std::endl;
        return EXIT_FAILURE;
    }
    
    // Run inference on each GPU
    sample::gLogInfo << "\n=== Running Inference on All GPUs ===" << std::endl;
    for (auto& ctx : contexts)
    {
        if (!runInferenceOnGpu(ctx))
        {
            sample::gLogError << "Inference failed on GPU " << ctx.deviceId << std::endl;
            return EXIT_FAILURE;
        }
    }
    
    sample::gLogInfo << "\n=== Multi-GPU Sample Completed Successfully ===" << std::endl;
    
    return EXIT_SUCCESS;
}
