# Solution for GitHub Issue #3456: Dynamic Shapes Error

## Problem Analysis

The error `[runner.cpp::executeMyelinGraph::715] Error Code 1: Myelin ([myelinGraphExecute] Called without resolved dynamic shapes.)` occurs when `executeV2()` is called without all dynamic input shapes being properly specified.

### Root Causes Identified:

1. **Using Deprecated API**: The code uses `setBindingDimensions()` which is deprecated. The modern API is `setInputShape()`.

2. **Missing Validation**: The code doesn't check if all input dimensions are specified before calling `executeV2()`.

3. **Potential Shape Tensor Issue**: The output dimensions show `(0, 2)` and `(0)`, suggesting that some tensors might be **shape tensors** that require `setTensorAddress()` instead of `setInputShape()`.

4. **Missing Shape Tensor Handling**: If the model has shape inference inputs/outputs (tensors used in shape calculations), they need special handling via `isShapeInferenceIO()` and `setTensorAddress()`.

## Solution

### Step 1: Update to Modern TensorRT API

Replace the deprecated `setBindingDimensions()` with `setInputShape()`:

```cpp
// OLD (Deprecated):
context_->setBindingDimensions(keypoints_0_index, Dims3(1, features0.cols(), 2));

// NEW (Recommended):
context_->setInputShape(lightglue_config_.input_tensor_names[0].c_str(), 
                        Dims3(1, features0.cols(), 2));
```

### Step 2: Check for Shape Tensors

Before setting shapes, check if tensors are shape inference tensors:

```cpp
// Check if this is a shape tensor
bool isShapeTensor = engine_->isShapeInferenceIO(tensorName);
```

### Step 3: Add Validation Before Execution

Always validate that all input dimensions are specified:

```cpp
if (!context_->allInputDimensionsSpecified()) {
    std::cerr << "Error: Not all input dimensions are specified!" << std::endl;
    return false;
}
```

### Complete Fixed Code Example

```cpp
bool LightGlueInference::infer(const Features& features0, const Features& features1) {
    // Get tensor names (modern API)
    const char* keypoints_0_name = lightglue_config_.input_tensor_names[0].c_str();
    const char* keypoints_1_name = lightglue_config_.input_tensor_names[1].c_str();
    const char* descriptors_0_name = lightglue_config_.input_tensor_names[2].c_str();
    const char* descriptors_1_name = lightglue_config_.input_tensor_names[3].c_str();
    const char* output_match_name = lightglue_config_.output_tensor_names[0].c_str();
    const char* output_score_name = lightglue_config_.output_tensor_names[1].c_str();

    // Set input shapes for dynamic tensors
    if (!context_->setInputShape(keypoints_0_name, Dims3(1, features0.cols(), 2))) {
        std::cerr << "Failed to set input shape for " << keypoints_0_name << std::endl;
        return false;
    }
    
    if (!context_->setInputShape(keypoints_1_name, Dims3(1, features1.cols(), 2))) {
        std::cerr << "Failed to set input shape for " << keypoints_1_name << std::endl;
        return false;
    }
    
    if (!context_->setInputShape(descriptors_0_name, Dims3(1, features0.cols(), 256))) {
        std::cerr << "Failed to set input shape for " << descriptors_0_name << std::endl;
        return false;
    }
    
    if (!context_->setInputShape(descriptors_1_name, Dims3(1, features1.cols(), 256))) {
        std::cerr << "Failed to set input shape for " << descriptors_1_name << std::endl;
        return false;
    }

    // CRITICAL: Verify all input dimensions are specified
    if (!context_->allInputDimensionsSpecified()) {
        std::cerr << "Error: Not all input dimensions are specified!" << std::endl;
        
        // Debug: Print which tensors have unspecified dimensions
        for (int i = 0; i < engine_->getNbIOTensors(); i++) {
            const char* tensorName = engine_->getIOTensorName(i);
            auto mode = engine_->getTensorIOMode(tensorName);
            if (mode == nvinfer1::TensorIOMode::kINPUT) {
                auto dims = context_->getTensorShape(tensorName);
                std::cerr << "Input tensor: " << tensorName << " shape: " << dims << std::endl;
                
                // Check if this is a shape tensor
                if (engine_->isShapeInferenceIO(tensorName)) {
                    std::cerr << "  -> This is a SHAPE TENSOR! Use setTensorAddress() instead." << std::endl;
                }
            }
        }
        return false;
    }

    // Get output dimensions after setting input shapes
    keypoints_0_dims_ = context_->getTensorShape(keypoints_0_name);
    keypoints_1_dims_ = context_->getTensorShape(keypoints_1_name);
    descriptors_0_dims_ = context_->getTensorShape(descriptors_0_name);
    descriptors_1_dims_ = context_->getTensorShape(descriptors_1_name);
    output_match_dims_ = context_->getTensorShape(output_match_name);
    output_score_dims_ = context_->getTensorShape(output_score_name);

    std::cout << "Input shapes: " 
              << keypoints_0_dims_ << " " << keypoints_1_dims_ << " "
              << descriptors_0_dims_ << " " << descriptors_1_dims_ << std::endl;
    std::cout << "Output shapes: " 
              << output_match_dims_ << " " << output_score_dims_ << std::endl;

    // Process input data
    if (!process_input(buffers, norm_keypoints0, norm_keypoints1)) {
        std::cerr << "Failed to process input" << std::endl;
        return false;
    }

    // Copy input to device
    buffers.copyInputToDevice();

    // Execute inference
    bool status = context_->executeV2(buffers.getDeviceBindings().data());

    if (!status) {
        std::cerr << "Inference failed! Output dims: " << output_match_dims_ << std::endl;
        return false;
    }

    return true;
}
```

### Alternative: Using Modern setTensorAddress API

For even better code, consider using the modern `setTensorAddress()` API instead of `executeV2()`:

```cpp
// Set tensor addresses (modern approach)
for (int i = 0; i < engine_->getNbIOTensors(); i++) {
    const char* tensorName = engine_->getIOTensorName(i);
    void* bufferPtr = buffers.getDeviceBuffer(tensorName);
    
    if (!context_->setTensorAddress(tensorName, bufferPtr)) {
        std::cerr << "Failed to set tensor address for " << tensorName << std::endl;
        return false;
    }
}

// Use enqueueV3 instead of executeV2
bool status = context_->enqueueV3(stream);
```

## Key Points to Remember

1. **Always check `allInputDimensionsSpecified()`** before calling `executeV2()` or `enqueueV3()`.

2. **Use `setInputShape()`** for regular dynamic input tensors (execution tensors).

3. **Use `setTensorAddress()`** for shape tensors (tensors with `isShapeInferenceIO() == true`).

4. **Check return values** of all TensorRT API calls - they return `false` on failure.

5. **Debug output dimensions**: If output dimensions show zeros or unexpected values, it usually means:
   - Not all input shapes are set
   - Shape tensors need their addresses set
   - There's a mismatch between expected and actual shapes

## Additional Debugging Steps

If the issue persists, add this diagnostic code:

```cpp
// Diagnostic: Check all tensors
std::cout << "=== Engine Tensor Information ===" << std::endl;
for (int i = 0; i < engine_->getNbIOTensors(); i++) {
    const char* tensorName = engine_->getIOTensorName(i);
    auto mode = engine_->getTensorIOMode(tensorName);
    auto dims = context_->getTensorShape(tensorName);
    bool isShapeTensor = engine_->isShapeInferenceIO(tensorName);
    
    std::cout << "Tensor[" << i << "]: " << tensorName << std::endl;
    std::cout << "  Mode: " << (mode == nvinfer1::TensorIOMode::kINPUT ? "INPUT" : "OUTPUT") << std::endl;
    std::cout << "  Shape: " << dims << std::endl;
    std::cout << "  Is Shape Tensor: " << (isShapeTensor ? "YES" : "NO") << std::endl;
}
```

## References

- TensorRT Sample: `/vercel/sandbox/samples/sampleDynamicReshape/sampleDynamicReshape.cpp` (lines 429-434)
- TensorRT Sample: `/vercel/sandbox/demo/BERT/infer_c/bert_infer.h` (lines 180-184)
- TensorRT API Documentation: `include/NvInferRuntime.h`

## Testing the Fix

After implementing the fix:

1. Compile and run the application
2. Check that all input dimensions are printed correctly (no zeros)
3. Verify that `allInputDimensionsSpecified()` returns `true`
4. Confirm that `executeV2()` succeeds without errors
5. Validate output results

The error should be resolved once all dynamic input shapes are properly specified and validated before execution.
