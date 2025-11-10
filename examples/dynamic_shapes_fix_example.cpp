/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Example code demonstrating the fix for GitHub Issue #3456
 * Error: [runner.cpp::executeMyelinGraph::715] Error Code 1: Myelin 
 *        ([myelinGraphExecute] Called without resolved dynamic shapes.)
 *
 * This example shows the correct way to handle dynamic shapes in TensorRT
 * when using models with dynamic input dimensions.
 */

#include "NvInfer.h"
#include <iostream>
#include <vector>
#include <cuda_runtime_api.h>

using namespace nvinfer1;

// Example structure for managing buffers (simplified)
struct BufferManager {
    std::vector<void*> deviceBuffers;
    
    void* getDeviceBuffer(const char* name) {
        // Implementation would return the appropriate buffer
        return nullptr;
    }
    
    void** getDeviceBindings() {
        return deviceBuffers.data();
    }
    
    void copyInputToDevice() {
        // Copy host buffers to device
    }
};

// INCORRECT IMPLEMENTATION (causes the error)
bool inferenceIncorrect(ICudaEngine* engine, IExecutionContext* context, 
                       BufferManager& buffers, int numKeypoints0, int numKeypoints1) {
    // Using deprecated API
    const int keypoints_0_index = engine->getBindingIndex("keypoints_0");
    const int keypoints_1_index = engine->getBindingIndex("keypoints_1");
    const int descriptors_0_index = engine->getBindingIndex("descriptors_0");
    const int descriptors_1_index = engine->getBindingIndex("descriptors_1");
    
    // PROBLEM 1: Using deprecated setBindingDimensions
    context->setBindingDimensions(keypoints_0_index, Dims3(1, numKeypoints0, 2));
    context->setBindingDimensions(keypoints_1_index, Dims3(1, numKeypoints1, 2));
    context->setBindingDimensions(descriptors_0_index, Dims3(1, numKeypoints0, 256));
    context->setBindingDimensions(descriptors_1_index, Dims3(1, numKeypoints1, 256));
    
    // PROBLEM 2: Not checking if all dimensions are specified
    // PROBLEM 3: Not handling shape tensors
    
    buffers.copyInputToDevice();
    
    // This will fail with the Myelin error!
    bool status = context->executeV2(buffers.getDeviceBindings());
    
    return status;
}

// CORRECT IMPLEMENTATION (fixes the error)
bool inferenceCorrect(ICudaEngine* engine, IExecutionContext* context, 
                     BufferManager& buffers, int numKeypoints0, int numKeypoints1) {
    
    // Use modern API with tensor names
    const char* keypoints_0_name = "keypoints_0";
    const char* keypoints_1_name = "keypoints_1";
    const char* descriptors_0_name = "descriptors_0";
    const char* descriptors_1_name = "descriptors_1";
    
    std::cout << "Setting input shapes..." << std::endl;
    
    // FIX 1: Use setInputShape() instead of setBindingDimensions()
    if (!context->setInputShape(keypoints_0_name, Dims3(1, numKeypoints0, 2))) {
        std::cerr << "Failed to set input shape for " << keypoints_0_name << std::endl;
        return false;
    }
    
    if (!context->setInputShape(keypoints_1_name, Dims3(1, numKeypoints1, 2))) {
        std::cerr << "Failed to set input shape for " << keypoints_1_name << std::endl;
        return false;
    }
    
    if (!context->setInputShape(descriptors_0_name, Dims3(1, numKeypoints0, 256))) {
        std::cerr << "Failed to set input shape for " << descriptors_0_name << std::endl;
        return false;
    }
    
    if (!context->setInputShape(descriptors_1_name, Dims3(1, numKeypoints1, 256))) {
        std::cerr << "Failed to set input shape for " << descriptors_1_name << std::endl;
        return false;
    }
    
    // FIX 2: CRITICAL - Check if all input dimensions are specified
    if (!context->allInputDimensionsSpecified()) {
        std::cerr << "ERROR: Not all input dimensions are specified!" << std::endl;
        
        // Debug information
        std::cerr << "Checking all tensors:" << std::endl;
        for (int i = 0; i < engine->getNbIOTensors(); i++) {
            const char* tensorName = engine->getIOTensorName(i);
            auto mode = engine->getTensorIOMode(tensorName);
            
            if (mode == TensorIOMode::kINPUT) {
                auto dims = context->getTensorShape(tensorName);
                std::cerr << "  Input: " << tensorName << " shape: ";
                for (int d = 0; d < dims.nbDims; d++) {
                    std::cerr << dims.d[d];
                    if (d < dims.nbDims - 1) std::cerr << "x";
                }
                std::cerr << std::endl;
                
                // FIX 3: Check for shape tensors
                if (engine->isShapeInferenceIO(tensorName)) {
                    std::cerr << "    WARNING: '" << tensorName 
                              << "' is a SHAPE TENSOR!" << std::endl;
                    std::cerr << "    You must use setTensorAddress() for this tensor, "
                              << "not setInputShape()!" << std::endl;
                }
            }
        }
        return false;
    }
    
    // Verify output shapes are resolved
    std::cout << "Verifying output shapes..." << std::endl;
    for (int i = 0; i < engine->getNbIOTensors(); i++) {
        const char* tensorName = engine->getIOTensorName(i);
        auto mode = engine->getTensorIOMode(tensorName);
        
        if (mode == TensorIOMode::kOUTPUT) {
            auto dims = context->getTensorShape(tensorName);
            std::cout << "  Output: " << tensorName << " shape: ";
            for (int d = 0; d < dims.nbDims; d++) {
                std::cout << dims.d[d];
                if (d < dims.nbDims - 1) std::cout << "x";
            }
            std::cout << std::endl;
            
            // Check for unresolved dimensions
            for (int d = 0; d < dims.nbDims; d++) {
                if (dims.d[d] == -1 || dims.d[d] == 0) {
                    std::cerr << "    WARNING: Dimension " << d 
                              << " is not resolved (value: " << dims.d[d] << ")" << std::endl;
                }
            }
        }
    }
    
    // Copy input data to device
    buffers.copyInputToDevice();
    
    // Now executeV2 should succeed
    std::cout << "Executing inference..." << std::endl;
    bool status = context->executeV2(buffers.getDeviceBindings());
    
    if (!status) {
        std::cerr << "Inference execution failed!" << std::endl;
        return false;
    }
    
    std::cout << "Inference completed successfully!" << std::endl;
    return true;
}

// BEST PRACTICE: Using modern setTensorAddress API
bool inferenceModern(ICudaEngine* engine, IExecutionContext* context, 
                    BufferManager& buffers, int numKeypoints0, int numKeypoints1,
                    cudaStream_t stream) {
    
    std::cout << "Using modern TensorRT API..." << std::endl;
    
    // Set input shapes first
    const char* keypoints_0_name = "keypoints_0";
    const char* keypoints_1_name = "keypoints_1";
    const char* descriptors_0_name = "descriptors_0";
    const char* descriptors_1_name = "descriptors_1";
    
    if (!context->setInputShape(keypoints_0_name, Dims3(1, numKeypoints0, 2)) ||
        !context->setInputShape(keypoints_1_name, Dims3(1, numKeypoints1, 2)) ||
        !context->setInputShape(descriptors_0_name, Dims3(1, numKeypoints0, 256)) ||
        !context->setInputShape(descriptors_1_name, Dims3(1, numKeypoints1, 256))) {
        std::cerr << "Failed to set input shapes" << std::endl;
        return false;
    }
    
    // Verify all dimensions are specified
    if (!context->allInputDimensionsSpecified()) {
        std::cerr << "Not all input dimensions are specified" << std::endl;
        return false;
    }
    
    // Set tensor addresses for all I/O tensors
    for (int i = 0; i < engine->getNbIOTensors(); i++) {
        const char* tensorName = engine->getIOTensorName(i);
        void* bufferPtr = buffers.getDeviceBuffer(tensorName);
        
        if (!context->setTensorAddress(tensorName, bufferPtr)) {
            std::cerr << "Failed to set tensor address for " << tensorName << std::endl;
            return false;
        }
    }
    
    // Use enqueueV3 (modern API) instead of executeV2
    bool status = context->enqueueV3(stream);
    
    if (!status) {
        std::cerr << "Inference execution failed!" << std::endl;
        return false;
    }
    
    // Wait for completion
    cudaStreamSynchronize(stream);
    
    std::cout << "Inference completed successfully!" << std::endl;
    return true;
}

// Helper function to print all tensor information
void printEngineInfo(ICudaEngine* engine, IExecutionContext* context) {
    std::cout << "\n=== Engine Tensor Information ===" << std::endl;
    std::cout << "Number of I/O Tensors: " << engine->getNbIOTensors() << std::endl;
    std::cout << "Number of Optimization Profiles: " << engine->getNbOptimizationProfiles() << std::endl;
    
    for (int i = 0; i < engine->getNbIOTensors(); i++) {
        const char* tensorName = engine->getIOTensorName(i);
        auto mode = engine->getTensorIOMode(tensorName);
        auto dims = context->getTensorShape(tensorName);
        bool isShapeTensor = engine->isShapeInferenceIO(tensorName);
        
        std::cout << "\nTensor[" << i << "]: " << tensorName << std::endl;
        std::cout << "  Type: " << (mode == TensorIOMode::kINPUT ? "INPUT" : 
                                    mode == TensorIOMode::kOUTPUT ? "OUTPUT" : "NONE") << std::endl;
        std::cout << "  Shape: ";
        for (int d = 0; d < dims.nbDims; d++) {
            std::cout << dims.d[d];
            if (d < dims.nbDims - 1) std::cout << "x";
        }
        std::cout << std::endl;
        std::cout << "  Is Shape Tensor: " << (isShapeTensor ? "YES" : "NO") << std::endl;
        
        if (isShapeTensor) {
            std::cout << "  NOTE: This tensor requires setTensorAddress(), not setInputShape()" << std::endl;
        }
    }
    std::cout << "================================\n" << std::endl;
}

// Main example
int main() {
    std::cout << "TensorRT Dynamic Shapes - Issue #3456 Fix Example\n" << std::endl;
    
    // Note: This is a demonstration. In real code, you would:
    // 1. Load or build your engine
    // 2. Create execution context
    // 3. Allocate buffers
    // 4. Call the correct inference function
    
    std::cout << "Key Points to Remember:\n" << std::endl;
    std::cout << "1. Use setInputShape() for dynamic input tensors (not setBindingDimensions())" << std::endl;
    std::cout << "2. Always check allInputDimensionsSpecified() before executeV2()" << std::endl;
    std::cout << "3. Use setTensorAddress() for shape tensors (isShapeInferenceIO() == true)" << std::endl;
    std::cout << "4. Check return values of all TensorRT API calls" << std::endl;
    std::cout << "5. Verify output dimensions are resolved (no -1 or 0 values)" << std::endl;
    
    return 0;
}
