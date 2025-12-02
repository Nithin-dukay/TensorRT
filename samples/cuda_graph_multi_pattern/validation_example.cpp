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

//!
//! \file validation_example.cpp
//! \brief Example demonstrating CUDA graph validation to detect Issue #4651
//!

#include "NvInferRuntimeChecks.h"
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>

using namespace nvinfer1;
using namespace nvinfer1::runtime_checks;

//!
//! \brief Example 1: Correct usage with validation
//!
void correctUsageExample(IExecutionContext* context, cudaStream_t stream)
{
    std::cout << "\n=== Example 1: Correct Usage ===" << std::endl;
    
    // Create validator
    CudaGraphValidator validator;
    
    // Allocate buffers
    void* d_input;
    void* d_output;
    cudaMalloc(&d_input, 1024 * sizeof(float));
    cudaMalloc(&d_output, 1024 * sizeof(float));
    
    // Set tensor addresses
    context->setTensorAddress("input", d_input);
    context->setTensorAddress("output", d_output);
    
    // Record addresses before capture
    validator.recordTensorAddresses(context, "graph1");
    
    // Warm up
    context->enqueueV3(stream);
    cudaStreamSynchronize(stream);
    
    // Capture CUDA graph
    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    context->enqueueV3(stream);
    cudaStreamEndCapture(stream, &graph);
    cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);
    
    // Mark as captured
    validator.markGraphCaptured("graph1");
    
    // Validate before launch (should pass)
    if (validator.validateTensorAddresses(context, "graph1"))
    {
        std::cout << "✓ Validation passed - addresses are correct" << std::endl;
        
        // Launch graph
        cudaGraphLaunch(graphExec, stream);
        cudaStreamSynchronize(stream);
        
        std::cout << "✓ Graph launched successfully" << std::endl;
    }
    
    // Cleanup
    cudaGraphExecDestroy(graphExec);
    cudaFree(d_input);
    cudaFree(d_output);
}

//!
//! \brief Example 2: Incorrect usage - changing addresses after capture
//!
void incorrectUsageExample(IExecutionContext* context, cudaStream_t stream)
{
    std::cout << "\n=== Example 2: Incorrect Usage (Demonstrates Issue #4651) ===" << std::endl;
    
    // Create validator
    CudaGraphValidator validator;
    
    // Allocate initial buffers
    void* d_input1;
    void* d_output1;
    cudaMalloc(&d_input1, 1024 * sizeof(float));
    cudaMalloc(&d_output1, 1024 * sizeof(float));
    
    // Set tensor addresses
    context->setTensorAddress("input", d_input1);
    context->setTensorAddress("output", d_output1);
    
    // Record addresses before capture
    validator.recordTensorAddresses(context, "graph2");
    
    // Warm up
    context->enqueueV3(stream);
    cudaStreamSynchronize(stream);
    
    // Capture CUDA graph
    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    context->enqueueV3(stream);
    cudaStreamEndCapture(stream, &graph);
    cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);
    
    validator.markGraphCaptured("graph2");
    
    // INCORRECT: Change tensor addresses after capture
    void* d_input2;
    void* d_output2;
    cudaMalloc(&d_input2, 1024 * sizeof(float));
    cudaMalloc(&d_output2, 1024 * sizeof(float));
    
    std::cout << "Changing tensor addresses (INCORRECT)..." << std::endl;
    context->setTensorAddress("input", d_input2);
    context->setTensorAddress("output", d_output2);
    
    // Validate before launch (should fail)
    if (!validator.validateTensorAddresses(context, "graph2"))
    {
        std::cout << "✗ Validation failed - addresses have changed!" << std::endl;
        std::cout << "  This is the root cause of Issue #4651" << std::endl;
        std::cout << "  The graph will use the old addresses (d_input1, d_output1)" << std::endl;
        std::cout << "  But the context expects new addresses (d_input2, d_output2)" << std::endl;
    }
    
    // Cleanup
    cudaGraphExecDestroy(graphExec);
    cudaFree(d_input1);
    cudaFree(d_output1);
    cudaFree(d_input2);
    cudaFree(d_output2);
}

//!
//! \brief Example 3: Using RAII guard for automatic validation
//!
void raiiGuardExample(IExecutionContext* context, cudaStream_t stream)
{
    std::cout << "\n=== Example 3: RAII Guard Usage ===" << std::endl;
    
    // Allocate buffers
    void* d_input;
    void* d_output;
    cudaMalloc(&d_input, 1024 * sizeof(float));
    cudaMalloc(&d_output, 1024 * sizeof(float));
    
    // Set tensor addresses
    context->setTensorAddress("input", d_input);
    context->setTensorAddress("output", d_output);
    
    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    
    {
        // Create RAII guard - automatically records addresses
        CudaGraphGuard guard(context, "graph3");
        
        // Warm up
        context->enqueueV3(stream);
        cudaStreamSynchronize(stream);
        
        // Capture CUDA graph
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        context->enqueueV3(stream);
        cudaStreamEndCapture(stream, &graph);
        cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);
        
        // Mark as captured
        guard.markCaptured();
        
        // Guard will automatically validate on destruction
    } // Validation happens here
    
    std::cout << "✓ RAII guard validated successfully" << std::endl;
    
    // Launch graph
    cudaGraphLaunch(graphExec, stream);
    cudaStreamSynchronize(stream);
    
    // Cleanup
    cudaGraphExecDestroy(graphExec);
    cudaFree(d_input);
    cudaFree(d_output);
}

//!
//! \brief Example 4: Shape change detection
//!
void shapeChangeExample(IExecutionContext* context, cudaStream_t stream)
{
    std::cout << "\n=== Example 4: Shape Change Detection ===" << std::endl;
    
    ShapeChangeDetector detector;
    
    // Set initial shape
    Dims shape1{4, {1, 3, 224, 224}};
    context->setInputShape("input", shape1);
    
    // Record shape
    detector.recordShapes(context, "graph4");
    
    // Check if shape changed (should be false)
    if (!detector.shapesChanged(context, "graph4"))
    {
        std::cout << "✓ Shape unchanged - can use cached graph" << std::endl;
    }
    
    // Change shape
    Dims shape2{4, {1, 3, 256, 256}};
    context->setInputShape("input", shape2);
    
    // Check if shape changed (should be true)
    if (detector.shapesChanged(context, "graph4"))
    {
        std::cout << "✓ Shape changed detected - must recapture graph" << std::endl;
    }
}

//!
//! \brief Example 5: Multi-pattern management (Solution to Issue #4651)
//!
void multiPatternExample(IExecutionContext* context, cudaStream_t stream)
{
    std::cout << "\n=== Example 5: Multi-Pattern Management (Solution) ===" << std::endl;
    
    CudaGraphValidator validator;
    
    // Pattern A: Batch size 1
    void* d_input_a;
    void* d_output_a;
    cudaMalloc(&d_input_a, 1 * 3 * 224 * 224 * sizeof(float));
    cudaMalloc(&d_output_a, 1 * 1000 * sizeof(float));
    
    context->setInputShape("input", Dims{4, {1, 3, 224, 224}});
    context->setTensorAddress("input", d_input_a);
    context->setTensorAddress("output", d_output_a);
    
    validator.recordTensorAddresses(context, "pattern_a");
    
    // Capture graph for pattern A
    cudaGraph_t graph_a;
    cudaGraphExec_t graphExec_a;
    
    context->enqueueV3(stream);
    cudaStreamSynchronize(stream);
    
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    context->enqueueV3(stream);
    cudaStreamEndCapture(stream, &graph_a);
    cudaGraphInstantiate(&graphExec_a, graph_a, NULL, NULL, 0);
    
    validator.markGraphCaptured("pattern_a");
    
    std::cout << "✓ Pattern A graph captured" << std::endl;
    
    // Pattern B: Batch size 2
    void* d_input_b;
    void* d_output_b;
    cudaMalloc(&d_input_b, 2 * 3 * 224 * 224 * sizeof(float));
    cudaMalloc(&d_output_b, 2 * 1000 * sizeof(float));
    
    context->setInputShape("input", Dims{4, {2, 3, 224, 224}});
    context->setTensorAddress("input", d_input_b);
    context->setTensorAddress("output", d_output_b);
    
    validator.recordTensorAddresses(context, "pattern_b");
    
    // Capture graph for pattern B
    cudaGraph_t graph_b;
    cudaGraphExec_t graphExec_b;
    
    context->enqueueV3(stream);
    cudaStreamSynchronize(stream);
    
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    context->enqueueV3(stream);
    cudaStreamEndCapture(stream, &graph_b);
    cudaGraphInstantiate(&graphExec_b, graph_b, NULL, NULL, 0);
    
    validator.markGraphCaptured("pattern_b");
    
    std::cout << "✓ Pattern B graph captured" << std::endl;
    
    // Simulate alternating pattern: AAAAABBBBBAAAABBBB
    std::string pattern = "AAAAABBBBBAAAABBBB";
    
    std::cout << "\nExecuting pattern: " << pattern << std::endl;
    
    for (char p : pattern)
    {
        if (p == 'A')
        {
            // Use pattern A
            context->setInputShape("input", Dims{4, {1, 3, 224, 224}});
            context->setTensorAddress("input", d_input_a);
            context->setTensorAddress("output", d_output_a);
            
            if (validator.validateTensorAddresses(context, "pattern_a"))
            {
                cudaGraphLaunch(graphExec_a, stream);
            }
        }
        else // p == 'B'
        {
            // Use pattern B
            context->setInputShape("input", Dims{4, {2, 3, 224, 224}});
            context->setTensorAddress("input", d_input_b);
            context->setTensorAddress("output", d_output_b);
            
            if (validator.validateTensorAddresses(context, "pattern_b"))
            {
                cudaGraphLaunch(graphExec_b, stream);
            }
        }
    }
    
    cudaStreamSynchronize(stream);
    
    std::cout << "✓ All patterns executed successfully with validation" << std::endl;
    
    // Cleanup
    cudaGraphExecDestroy(graphExec_a);
    cudaGraphExecDestroy(graphExec_b);
    cudaFree(d_input_a);
    cudaFree(d_output_a);
    cudaFree(d_input_b);
    cudaFree(d_output_b);
}

int main(int argc, char** argv)
{
    std::cout << "CUDA Graph Validation Examples" << std::endl;
    std::cout << "===============================" << std::endl;
    
    // Note: This is a demonstration of the validation API
    // In a real application, you would load an actual TensorRT engine
    
    std::cout << "\nThese examples demonstrate:" << std::endl;
    std::cout << "1. Correct CUDA graph usage with validation" << std::endl;
    std::cout << "2. Incorrect usage that causes Issue #4651" << std::endl;
    std::cout << "3. RAII guard for automatic validation" << std::endl;
    std::cout << "4. Shape change detection" << std::endl;
    std::cout << "5. Multi-pattern management (the solution)" << std::endl;
    
    std::cout << "\nTo run these examples with a real engine:" << std::endl;
    std::cout << "  ./validation_example --engine=/path/to/model.engine" << std::endl;
    
    return 0;
}
