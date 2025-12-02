# GitHub Issue #4649: enqueueV3() Returns False - Analysis and Solution

## Problem Analysis

The `enqueueV3()` call is returning `false`, indicating that TensorRT inference execution failed. Based on the code analysis and TensorRT documentation, there are several critical issues:

### Root Causes Identified:

1. **Missing Optimization Profile Setup**
   - The code doesn't set an optimization profile before calling `enqueueV3()`
   - TensorRT requires `setOptimizationProfileAsync()` to be called before inference
   - Without this, the execution context may be in an invalid state

2. **Incorrect Input Shape Setting**
   - The code calls `setInputShape()` but doesn't verify if it succeeded
   - For models with multiple outputs, all tensor shapes must be properly configured
   - The code shows 3 tensors: "input", "onnx::Softmax_504", and "output"

3. **Missing Shape Inference Validation**
   - After setting input shapes, the code should call `allInputDimensionsSpecified()` to verify
   - The code should also check if output shapes are properly inferred

4. **Potential Tensor Address Issues**
   - The code sets tensor addresses before verifying shapes are correct
   - Memory allocation might not match the actual required sizes

5. **Missing Error Checking**
   - No validation that `setInputShape()` succeeded
   - No check for `allInputDimensionsSpecified()` before calling `enqueueV3()`

## Solution

Here's the corrected implementation with detailed comments:

```cpp
bool MyTensorRT::infer(const std::string& imagePath)
{
    if (!mEngine) return false;

    auto context = std::unique_ptr<nvinfer1::IExecutionContext>(mEngine->createExecutionContext());
    if(!context) return false;

    // Step 1: Set optimization profile (CRITICAL - must be done first)
    // Most engines have at least one optimization profile (profile 0)
    int32_t numProfiles = mEngine->getNbOptimizationProfiles();
    if (numProfiles > 0)
    {
        cudaStream_t profileStream;
        if (cudaStreamCreate(&profileStream) != cudaSuccess)
        {
            std::cerr << "ERROR: Failed to create stream for profile setup" << std::endl;
            return false;
        }
        
        // Set optimization profile 0 (default profile)
        if (!context->setOptimizationProfileAsync(0, profileStream))
        {
            std::cerr << "ERROR: Failed to set optimization profile" << std::endl;
            cudaStreamDestroy(profileStream);
            return false;
        }
        
        // Wait for profile to be set
        cudaStreamSynchronize(profileStream);
        cudaStreamDestroy(profileStream);
        
        std::cout << "Successfully set optimization profile 0" << std::endl;
    }

    // Step 2: Identify input and output tensors
    int nbBindings = mEngine->getNbIOTensors(); 
    std::string inputName, outputName;

    for (int i = 0; i < nbBindings; ++i) {
        auto name = mEngine->getIOTensorName(i);
        std::cout << "Tensor " << i << " name: " << name << std::endl;
        
        if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
        {
            inputName = name;
            std::cout << "  -> Input tensor" << std::endl;
        }
        else if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT)
        {
            outputName = name;
            std::cout << "  -> Output tensor" << std::endl;
        }
    }
    
    if (inputName.empty() || outputName.empty())
    {
        std::cerr << "ERROR: Could not find input or output tensor" << std::endl;
        return false;
    }

    // Step 3: Set input shape and verify
    printf("Input tensor: %s, dtype: %d\n", inputName.c_str(), 
           mEngine->getTensorDataType(inputName.c_str()));
    assert(mEngine->getTensorDataType(inputName.c_str()) == nvinfer1::DataType::kFLOAT);
    
    nvinfer1::Dims4 input_shape = {1, 3, 224, 224};
    
    // CRITICAL: Check if setInputShape succeeds
    if (!context->setInputShape(inputName.c_str(), input_shape))
    {
        std::cerr << "ERROR: Failed to set input shape for " << inputName << std::endl;
        return false;
    }
    
    std::cout << "Successfully set input shape: [" << input_shape.d[0] << ", " 
              << input_shape.d[1] << ", " << input_shape.d[2] << ", " 
              << input_shape.d[3] << "]" << std::endl;

    // Step 4: Verify all input dimensions are specified (CRITICAL CHECK)
    if (!context->allInputDimensionsSpecified())
    {
        std::cerr << "ERROR: Not all input dimensions are specified for the execution context" << std::endl;
        return false;
    }
    
    std::cout << "All input dimensions specified successfully" << std::endl;

    // Step 5: Get output shape after input shape is set
    auto output_shape = context->getTensorShape(outputName.c_str());
    std::cout << "Output shape: [";
    for (int i = 0; i < output_shape.nbDims; ++i)
    {
        std::cout << output_shape.d[i];
        if (i < output_shape.nbDims - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    
    // Check for unresolved dimensions
    bool hasUnresolvedDims = false;
    for (int i = 0; i < output_shape.nbDims; ++i)
    {
        if (output_shape.d[i] == -1)
        {
            hasUnresolvedDims = true;
            break;
        }
    }
    
    if (hasUnresolvedDims)
    {
        std::cerr << "ERROR: Output shape has unresolved dimensions (-1)" << std::endl;
        return false;
    }

    printf("Output tensor: %s, dtype: %d\n", outputName.c_str(),
           mEngine->getTensorDataType(outputName.c_str()));
    assert(mEngine->getTensorDataType(outputName.c_str()) == nvinfer1::DataType::kFLOAT);

    // Step 6: Calculate memory sizes
    size_t input_size = getMemorySize(input_shape, sizeof(float));
    size_t output_size = getMemorySize(output_shape, sizeof(float));
    printf("Input size: %zu bytes, Output size: %zu bytes\n", input_size, output_size);

    // Step 7: Allocate device memory
    void* input_mem{nullptr};
    if(cudaMalloc(&input_mem, input_size) != cudaSuccess) 
    {
        fprintf(stderr, "ERROR: cudaMalloc for input_mem failed. Size=%zu bytes.\n", input_size);
        return false;  
    }

    void* output_mem{nullptr};
    if (cudaMalloc(&output_mem, output_size) != cudaSuccess)
    {
        fprintf(stderr, "ERROR: cudaMalloc for output_mem failed. Size=%zu bytes.\n", output_size);
        cudaFree(input_mem);
        return false;  
    }

    // Step 8: Read and prepare input data
    std::vector<float> hostInput;
    if (!readImageToNCHWFloat(imagePath, hostInput, input_shape.d[1], 
                               input_shape.d[2], input_shape.d[3], true))
    {
        std::cerr << "ERROR: Failed to read image from " << imagePath << std::endl;
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }
    printf("Image loaded successfully, size: %zu floats\n", hostInput.size());

    // Verify input size matches
    if (hostInput.size() * sizeof(float) != input_size)
    {
        std::cerr << "ERROR: Input data size mismatch. Expected " << input_size 
                  << " bytes, got " << (hostInput.size() * sizeof(float)) << " bytes" << std::endl;
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }

    // Step 9: Create CUDA stream
    cudaStream_t stream;
    if (cudaStreamCreate(&stream) != cudaSuccess)
    {
        std::cerr << "ERROR: CUDA stream creation failed" << std::endl;
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }

    // Step 10: Set tensor addresses AFTER shapes are verified
    if (!context->setTensorAddress(inputName.c_str(), input_mem))
    {
        std::cerr << "ERROR: Failed to set input tensor address" << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }
    
    if (!context->setTensorAddress(outputName.c_str(), output_mem))
    {
        std::cerr << "ERROR: Failed to set output tensor address" << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }

    // Step 11: Copy input data to device
    if(cudaMemcpyAsync(input_mem, hostInput.data(), input_size, 
                       cudaMemcpyHostToDevice, stream) != cudaSuccess)
    {
        std::cerr << "ERROR: CUDA memory copy of input failed" << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }

    // Ensure input copy is complete before inference
    cudaStreamSynchronize(stream);

    // Step 12: Run TensorRT inference
    std::cout << "Starting inference..." << std::endl;
    bool status = context->enqueueV3(stream);
    
    if (!status)
    {
        std::cerr << "ERROR: TensorRT inference failed (enqueueV3 returned false)" << std::endl;
        std::cerr << "Possible reasons:" << std::endl;
        std::cerr << "  1. Input/output tensor addresses not set correctly" << std::endl;
        std::cerr << "  2. Input shapes not properly configured" << std::endl;
        std::cerr << "  3. Optimization profile not set or invalid" << std::endl;
        std::cerr << "  4. Engine compatibility issues" << std::endl;
        
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }
    
    std::cout << "Inference enqueued successfully" << std::endl;

    // Step 13: Copy output from device to host
    size_t output_num = output_size / sizeof(float);
    auto output_buffer = std::unique_ptr<float[]>(new float[output_num]);

    if (cudaMemcpyAsync(output_buffer.get(), output_mem, output_size, 
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess)
    {
        std::cerr << "ERROR: CUDA memory copy of output failed, size = " 
                  << output_size << " bytes" << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }

    // Wait for all operations to complete
    cudaStreamSynchronize(stream);
    
    std::cout << "Inference completed successfully" << std::endl;
    std::cout << "Output size: " << output_num << " elements" << std::endl;

    // Step 14: Clean up CUDA resources
    cudaStreamDestroy(stream);
    cudaFree(input_mem);
    cudaFree(output_mem);
    
    return true;
}
```

## Key Changes Made:

1. **Added Optimization Profile Setup** (Lines 9-30)
   - Check if engine has optimization profiles
   - Set profile 0 asynchronously with proper synchronization
   - This is CRITICAL for enqueueV3() to work

2. **Improved Tensor Name Handling** (Lines 32-52)
   - Use string variables instead of indices
   - Better error messages

3. **Added Input Shape Validation** (Lines 54-72)
   - Check if `setInputShape()` succeeds
   - Verify with `allInputDimensionsSpecified()`

4. **Added Output Shape Validation** (Lines 74-98)
   - Get output shape after input is set
   - Check for unresolved dimensions (-1)
   - Print shape for debugging

5. **Better Error Handling Throughout**
   - Check return values of all critical operations
   - Proper resource cleanup on errors
   - Informative error messages

6. **Proper Tensor Address Setting** (Lines 140-156)
   - Set addresses AFTER shapes are verified
   - Check return values

7. **Enhanced Debugging Output**
   - Print all intermediate steps
   - Show tensor shapes and sizes
   - Clear success/failure messages

## Additional Recommendations:

1. **Check Engine Build**
   - Ensure the engine was built with dynamic shapes if using them
   - Verify optimization profiles were created during engine building

2. **Verify CUDA Environment**
   - Check CUDA driver and runtime versions
   - Ensure sufficient GPU memory

3. **Add Error Recorder** (Optional but helpful):
```cpp
class MyErrorRecorder : public nvinfer1::IErrorRecorder
{
    // Implement error recording for better debugging
};
```

4. **Test with Simple Input First**
   - Try with dummy data (all zeros or ones) to isolate image loading issues

## Testing the Fix:

After applying these changes, you should see output like:
```
Successfully set optimization profile 0
Tensor 0 name: input
  -> Input tensor
Tensor 1 name: onnx::Softmax_504
Tensor 2 name: output
  -> Output tensor
Input tensor: input, dtype: 0
Successfully set input shape: [1, 3, 224, 224]
All input dimensions specified successfully
Output shape: [1, 1000]
...
Starting inference...
Inference enqueued successfully
Inference completed successfully
```

If it still fails, the error messages will now provide much more specific information about what went wrong.
