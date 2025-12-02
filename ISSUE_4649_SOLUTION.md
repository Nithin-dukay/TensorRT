# Solution for GitHub Issue #4649: enqueueV3() Returns False

## Problem Analysis

The `enqueueV3()` function is returning `false` because not all IO tensor addresses have been set. The model has **3 IO tensors**:
1. `input` (input tensor)
2. `onnx::Softmax_504` (intermediate/output tensor)
3. `output` (output tensor)

However, the code only sets tensor addresses for the input and one output, missing the middle tensor `onnx::Softmax_504`.

## Root Causes

1. **Incomplete tensor address binding**: The code iterates through tensors but only identifies one input and one output, ignoring the second output tensor
2. **Missing validation**: No check for `allInputDimensionsSpecified()` before calling `enqueueV3()`
3. **Incorrect tensor enumeration**: The loop assumes only one input and one output, but the model has multiple outputs

## Solution

### Key Changes Required:

1. **Handle all IO tensors**: Allocate memory and set addresses for ALL IO tensors
2. **Add validation**: Check `allInputDimensionsSpecified()` before inference
3. **Proper error handling**: Add CUDA error checking and better diagnostics

### Fixed Code:

```cpp
bool MyTensorRT::infer(const std::string& imagePath)
{
    if (!mEngine) return false;

    auto context = std::unique_ptr<nvinfer1::IExecutionContext>(mEngine->createExecutionContext());
    if(!context) return false;

    int nbBindings = mEngine->getNbIOTensors(); 
    std::cout << "Total IO Tensors: " << nbBindings << std::endl;
    
    // Store all tensor information
    std::vector<std::string> inputNames;
    std::vector<std::string> outputNames;
    
    for (int i = 0; i < nbBindings; ++i) {
        auto name = mEngine->getIOTensorName(i);
        std::cout << "Tensor " << i << " name: " << name << std::endl;
        
        if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
            inputNames.push_back(name);
            std::cout << "  -> INPUT tensor" << std::endl;
        } else if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT) {
            outputNames.push_back(name);
            std::cout << "  -> OUTPUT tensor" << std::endl;
        }
    }
    
    if (inputNames.empty() || outputNames.empty()) {
        std::cerr << "ERROR: No input or output tensors found" << std::endl;
        return false;
    }
    
    // Process input tensor
    const char* input_name = inputNames[0].c_str();
    printf("Input tensor: %s, dtype: %d\n", input_name, mEngine->getTensorDataType(input_name));
    assert(mEngine->getTensorDataType(input_name) == nvinfer1::DataType::kFLOAT);
    
    nvinfer1::Dims4 input_shape = {1, 3, 224, 224};
    if (!context->setInputShape(input_name, input_shape)) {
        std::cerr << "ERROR: Failed to set input shape" << std::endl;
        return false;
    }
    size_t input_size = getMemorySize(input_shape, sizeof(float));
    printf("Input size: %zu bytes\n", input_size);

    // Allocate memory for input
    void* input_mem{nullptr};
    if(cudaMalloc(&input_mem, input_size) != cudaSuccess) {
        fprintf(stderr, "ERROR: cudaMalloc for input_mem failed. Size=%zu bytes.\n", input_size);
        return false;  
    }

    // Allocate memory for ALL outputs
    std::vector<void*> output_mems;
    std::vector<size_t> output_sizes;
    
    for (const auto& output_name : outputNames) {
        printf("Output tensor: %s, dtype: %d\n", output_name.c_str(), 
               mEngine->getTensorDataType(output_name.c_str()));
        
        auto output_shape = context->getTensorShape(output_name.c_str());
        size_t output_size = getMemorySize(output_shape, sizeof(float));
        printf("  Output size: %zu bytes\n", output_size);
        
        void* output_mem{nullptr};
        if (cudaMalloc(&output_mem, output_size) != cudaSuccess) {
            fprintf(stderr, "ERROR: cudaMalloc for output_mem failed. Size=%zu bytes.\n", output_size);
            // Clean up previously allocated memory
            cudaFree(input_mem);
            for (auto mem : output_mems) {
                cudaFree(mem);
            }
            return false;  
        }
        output_mems.push_back(output_mem);
        output_sizes.push_back(output_size);
    }

    // Read and prepare input data
    std::vector<float> hostInput;
    if (!readImageToNCHWFloat(imagePath, hostInput, input_shape.d[1], 
                               input_shape.d[2], input_shape.d[3], true)) {
        std::cerr << "Failed to read image\n";
        cudaFree(input_mem);
        for (auto mem : output_mems) {
            cudaFree(mem);
        }
        return false;
    }
    printf("Image size: %zu\n", hostInput.size());

    // Create CUDA stream
    cudaStream_t stream;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::cerr << "ERROR: cuda stream creation failed." << std::endl;
        cudaFree(input_mem);
        for (auto mem : output_mems) {
            cudaFree(mem);
        }
        return false;
    }

    // CRITICAL: Set tensor addresses for ALL IO tensors
    if (!context->setTensorAddress(input_name, input_mem)) {
        std::cerr << "ERROR: Failed to set input tensor address" << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        for (auto mem : output_mems) {
            cudaFree(mem);
        }
        return false;
    }
    
    for (size_t i = 0; i < outputNames.size(); ++i) {
        if (!context->setTensorAddress(outputNames[i].c_str(), output_mems[i])) {
            std::cerr << "ERROR: Failed to set output tensor address for " 
                      << outputNames[i] << std::endl;
            cudaStreamDestroy(stream);
            cudaFree(input_mem);
            for (auto mem : output_mems) {
                cudaFree(mem);
            }
            return false;
        }
    }

    // Copy input data to device
    if(cudaMemcpyAsync(input_mem, hostInput.data(), input_size, 
                       cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        std::cerr << "ERROR: CUDA memory copy of input failed\n";
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        for (auto mem : output_mems) {
            cudaFree(mem);
        }
        return false;
    }

    cudaStreamSynchronize(stream);
    
    // IMPORTANT: Verify all input dimensions are specified
    if (!context->allInputDimensionsSpecified()) {
        std::cerr << "ERROR: Not all input dimensions are specified" << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        for (auto mem : output_mems) {
            cudaFree(mem);
        }
        return false;
    }

    // Run TensorRT inference
    bool status = context->enqueueV3(stream);
    printf("Inference status: %d\n", status);
    if (!status) {
        std::cerr << "ERROR: TensorRT inference failed" << std::endl;
        
        // Additional debugging: try inferShapes to get more info
        std::vector<const char*> tensorNames;
        for (int i = 0; i < nbBindings; ++i) {
            tensorNames.push_back(mEngine->getIOTensorName(i));
        }
        int32_t result = context->inferShapes(tensorNames.size(), tensorNames.data());
        if (result < 0) {
            std::cerr << "ERROR: inferShapes failed with code " << result << std::endl;
        }
        
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        for (auto mem : output_mems) {
            cudaFree(mem);
        }
        return false;
    }

    // Copy output data from device (use the last output tensor as the main result)
    size_t main_output_idx = outputNames.size() - 1;  // Usually the last one is the final output
    size_t output_num = output_sizes[main_output_idx] / sizeof(float);
    auto output_buffer = std::unique_ptr<float[]>(new float[output_num]);

    if (cudaMemcpyAsync(output_buffer.get(), output_mems[main_output_idx], 
                        output_sizes[main_output_idx], cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        std::cerr << "ERROR: CUDA memory copy of output failed, size = " 
                  << output_sizes[main_output_idx] << " bytes" << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        for (auto mem : output_mems) {
            cudaFree(mem);
        }
        return false;
    }

    cudaStreamSynchronize(stream);

    // Process results here...
    printf("Inference completed successfully!\n");

    // Free CUDA resources
    cudaStreamDestroy(stream);
    cudaFree(input_mem);
    for (auto mem : output_mems) {
        cudaFree(mem);
    }
    
    return true;
}
```

## Key Improvements:

1. **Handles all IO tensors**: Properly identifies and allocates memory for all input and output tensors
2. **Validates dimensions**: Checks `allInputDimensionsSpecified()` before calling `enqueueV3()`
3. **Better error handling**: Checks return values from `setTensorAddress()` and `setInputShape()`
4. **Proper cleanup**: Ensures all allocated memory is freed on error paths
5. **Enhanced debugging**: Calls `inferShapes()` on failure to get more diagnostic information
6. **Flexible output handling**: Works with models that have multiple output tensors

## Additional Debugging Tips:

1. **Check engine build**: Ensure the engine was built correctly with proper input/output specifications
2. **Verify optimization profile**: If using dynamic shapes, ensure the optimization profile is set correctly
3. **Enable TensorRT logging**: Set the logger to verbose mode to get more detailed error messages
4. **Check CUDA errors**: Use `cudaGetLastError()` after CUDA operations for more detailed error information

## Testing:

After applying these changes, you should see:
- All tensor names and types printed
- Successful tensor address binding
- `allInputDimensionsSpecified()` returning true
- `enqueueV3()` returning true (status: 1)
- Successful inference completion
