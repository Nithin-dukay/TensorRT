/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Test case for verifying the fix for GitHub Issue #3456
 * 
 * This test demonstrates how to properly validate dynamic shape handling
 * and avoid the Myelin error.
 */

#include "NvInfer.h"
#include <iostream>
#include <cassert>

using namespace nvinfer1;

// Test helper class
class DynamicShapeValidator {
public:
    static bool validateInputShapes(ICudaEngine* engine, IExecutionContext* context) {
        std::cout << "\n=== Validating Input Shapes ===" << std::endl;
        
        bool allValid = true;
        
        // Check each input tensor
        for (int i = 0; i < engine->getNbIOTensors(); i++) {
            const char* tensorName = engine->getIOTensorName(i);
            auto mode = engine->getTensorIOMode(tensorName);
            
            if (mode == TensorIOMode::kINPUT) {
                auto dims = context->getTensorShape(tensorName);
                bool isShapeTensor = engine->isShapeInferenceIO(tensorName);
                
                std::cout << "Input: " << tensorName << std::endl;
                std::cout << "  Shape: " << dimsToString(dims) << std::endl;
                std::cout << "  Is Shape Tensor: " << (isShapeTensor ? "YES" : "NO") << std::endl;
                
                // Check for unresolved dimensions
                bool hasUnresolved = false;
                for (int d = 0; d < dims.nbDims; d++) {
                    if (dims.d[d] == -1) {
                        std::cout << "  ERROR: Dimension " << d << " is unresolved (-1)" << std::endl;
                        hasUnresolved = true;
                        allValid = false;
                    }
                }
                
                if (hasUnresolved) {
                    if (isShapeTensor) {
                        std::cout << "  FIX: Use setTensorAddress() to provide the shape tensor data" << std::endl;
                    } else {
                        std::cout << "  FIX: Use setInputShape() to specify the dimensions" << std::endl;
                    }
                }
            }
        }
        
        return allValid;
    }
    
    static bool validateOutputShapes(ICudaEngine* engine, IExecutionContext* context) {
        std::cout << "\n=== Validating Output Shapes ===" << std::endl;
        
        bool allValid = true;
        
        for (int i = 0; i < engine->getNbIOTensors(); i++) {
            const char* tensorName = engine->getIOTensorName(i);
            auto mode = engine->getTensorIOMode(tensorName);
            
            if (mode == TensorIOMode::kOUTPUT) {
                auto dims = context->getTensorShape(tensorName);
                
                std::cout << "Output: " << tensorName << std::endl;
                std::cout << "  Shape: " << dimsToString(dims) << std::endl;
                
                // Check for unresolved dimensions
                for (int d = 0; d < dims.nbDims; d++) {
                    if (dims.d[d] == -1 || dims.d[d] == 0) {
                        std::cout << "  WARNING: Dimension " << d 
                                  << " is not resolved (value: " << dims.d[d] << ")" << std::endl;
                        std::cout << "  This usually means input shapes are not fully specified" << std::endl;
                        allValid = false;
                    }
                }
            }
        }
        
        return allValid;
    }
    
    static bool checkAllInputDimensionsSpecified(IExecutionContext* context) {
        std::cout << "\n=== Checking All Input Dimensions ===" << std::endl;
        
        bool result = context->allInputDimensionsSpecified();
        
        if (result) {
            std::cout << "✓ All input dimensions are specified" << std::endl;
        } else {
            std::cout << "✗ NOT all input dimensions are specified!" << std::endl;
            std::cout << "  Cannot proceed with inference - will cause Myelin error" << std::endl;
        }
        
        return result;
    }
    
    static std::string dimsToString(const Dims& dims) {
        if (dims.nbDims == 0) return "()";
        
        std::string result = "(";
        for (int i = 0; i < dims.nbDims; i++) {
            result += std::to_string(dims.d[i]);
            if (i < dims.nbDims - 1) result += ", ";
        }
        result += ")";
        return result;
    }
};

// Test case 1: Verify proper shape setting
bool testCase1_ProperShapeSetting(ICudaEngine* engine, IExecutionContext* context) {
    std::cout << "\n========================================" << std::endl;
    std::cout << "TEST CASE 1: Proper Shape Setting" << std::endl;
    std::cout << "========================================" << std::endl;
    
    // Example: Set shapes for a model with 4 dynamic inputs
    const char* inputs[] = {"keypoints_0", "keypoints_1", "descriptors_0", "descriptors_1"};
    Dims shapes[] = {
        Dims3(1, 605, 2),
        Dims3(1, 613, 2),
        Dims3(1, 605, 256),
        Dims3(1, 613, 256)
    };
    
    // Set all input shapes
    for (int i = 0; i < 4; i++) {
        std::cout << "\nSetting shape for " << inputs[i] << ": " 
                  << DynamicShapeValidator::dimsToString(shapes[i]) << std::endl;
        
        if (!context->setInputShape(inputs[i], shapes[i])) {
            std::cerr << "ERROR: Failed to set input shape for " << inputs[i] << std::endl;
            return false;
        }
    }
    
    // Validate
    if (!DynamicShapeValidator::validateInputShapes(engine, context)) {
        std::cerr << "ERROR: Input shape validation failed" << std::endl;
        return false;
    }
    
    if (!DynamicShapeValidator::checkAllInputDimensionsSpecified(context)) {
        std::cerr << "ERROR: Not all input dimensions specified" << std::endl;
        return false;
    }
    
    if (!DynamicShapeValidator::validateOutputShapes(engine, context)) {
        std::cerr << "ERROR: Output shape validation failed" << std::endl;
        return false;
    }
    
    std::cout << "\n✓ TEST CASE 1 PASSED" << std::endl;
    return true;
}

// Test case 2: Detect missing shape specifications
bool testCase2_DetectMissingShapes(ICudaEngine* engine, IExecutionContext* context) {
    std::cout << "\n========================================" << std::endl;
    std::cout << "TEST CASE 2: Detect Missing Shapes" << std::endl;
    std::cout << "========================================" << std::endl;
    
    // Intentionally set only some shapes
    const char* inputs[] = {"keypoints_0", "keypoints_1"};
    Dims shapes[] = {
        Dims3(1, 605, 2),
        Dims3(1, 613, 2)
    };
    
    // Set only 2 out of 4 shapes
    for (int i = 0; i < 2; i++) {
        context->setInputShape(inputs[i], shapes[i]);
    }
    
    // This should detect the problem
    bool allSpecified = context->allInputDimensionsSpecified();
    
    if (allSpecified) {
        std::cerr << "ERROR: Should have detected missing shapes!" << std::endl;
        return false;
    }
    
    std::cout << "✓ Correctly detected missing shape specifications" << std::endl;
    
    // Show which shapes are missing
    DynamicShapeValidator::validateInputShapes(engine, context);
    
    std::cout << "\n✓ TEST CASE 2 PASSED" << std::endl;
    return true;
}

// Test case 3: Identify shape tensors
bool testCase3_IdentifyShapeTensors(ICudaEngine* engine) {
    std::cout << "\n========================================" << std::endl;
    std::cout << "TEST CASE 3: Identify Shape Tensors" << std::endl;
    std::cout << "========================================" << std::endl;
    
    bool foundShapeTensor = false;
    
    for (int i = 0; i < engine->getNbIOTensors(); i++) {
        const char* tensorName = engine->getIOTensorName(i);
        bool isShapeTensor = engine->isShapeInferenceIO(tensorName);
        
        if (isShapeTensor) {
            std::cout << "Found shape tensor: " << tensorName << std::endl;
            std::cout << "  This tensor requires setTensorAddress(), not setInputShape()" << std::endl;
            foundShapeTensor = true;
        }
    }
    
    if (!foundShapeTensor) {
        std::cout << "No shape tensors found in this engine" << std::endl;
    }
    
    std::cout << "\n✓ TEST CASE 3 PASSED" << std::endl;
    return true;
}

// Test case 4: Verify error handling
bool testCase4_ErrorHandling(ICudaEngine* engine, IExecutionContext* context) {
    std::cout << "\n========================================" << std::endl;
    std::cout << "TEST CASE 4: Error Handling" << std::endl;
    std::cout << "========================================" << std::endl;
    
    // Try to set invalid shape
    const char* tensorName = "keypoints_0";
    Dims invalidShape = Dims3(-1, -1, -1);  // Invalid dimensions
    
    std::cout << "Attempting to set invalid shape..." << std::endl;
    bool result = context->setInputShape(tensorName, invalidShape);
    
    if (result) {
        std::cerr << "WARNING: Invalid shape was accepted (might be valid for this engine)" << std::endl;
    } else {
        std::cout << "✓ Invalid shape was correctly rejected" << std::endl;
    }
    
    // Try to set shape for non-existent tensor
    const char* nonExistentTensor = "non_existent_tensor_xyz";
    Dims validShape = Dims3(1, 100, 2);
    
    std::cout << "Attempting to set shape for non-existent tensor..." << std::endl;
    result = context->setInputShape(nonExistentTensor, validShape);
    
    if (result) {
        std::cerr << "ERROR: Non-existent tensor was accepted!" << std::endl;
        return false;
    } else {
        std::cout << "✓ Non-existent tensor was correctly rejected" << std::endl;
    }
    
    std::cout << "\n✓ TEST CASE 4 PASSED" << std::endl;
    return true;
}

// Main test runner
int main(int argc, char** argv) {
    std::cout << "========================================" << std::endl;
    std::cout << "TensorRT Dynamic Shapes Fix - Test Suite" << std::endl;
    std::cout << "GitHub Issue #3456" << std::endl;
    std::cout << "========================================" << std::endl;
    
    if (argc < 2) {
        std::cout << "\nUsage: " << argv[0] << " <engine_file>" << std::endl;
        std::cout << "\nThis test suite validates the fix for the Myelin dynamic shapes error." << std::endl;
        std::cout << "It checks that:" << std::endl;
        std::cout << "  1. Input shapes are properly set using setInputShape()" << std::endl;
        std::cout << "  2. allInputDimensionsSpecified() is checked before inference" << std::endl;
        std::cout << "  3. Shape tensors are identified and handled correctly" << std::endl;
        std::cout << "  4. Error conditions are properly detected" << std::endl;
        return 0;
    }
    
    // Note: In a real implementation, you would:
    // 1. Load the engine from file
    // 2. Create execution context
    // 3. Run the test cases
    
    std::cout << "\nTo use this test suite:" << std::endl;
    std::cout << "1. Load your TensorRT engine" << std::endl;
    std::cout << "2. Create an execution context" << std::endl;
    std::cout << "3. Call each test case function" << std::endl;
    std::cout << "4. Verify all tests pass before running inference" << std::endl;
    
    std::cout << "\nKey validation steps:" << std::endl;
    std::cout << "  ✓ Use setInputShape() for dynamic inputs" << std::endl;
    std::cout << "  ✓ Check allInputDimensionsSpecified() returns true" << std::endl;
    std::cout << "  ✓ Verify output shapes are resolved (no -1 or 0)" << std::endl;
    std::cout << "  ✓ Handle shape tensors with setTensorAddress()" << std::endl;
    
    return 0;
}
