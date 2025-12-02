// Fixed version of MyTensorRT::infer() for GitHub Issue #4649
// This addresses the enqueueV3() returning false issue

bool MyTensorRT::infer(const std::string& imagePath)
{
    if (!mEngine) 
    {
        std::cerr << "ERROR: Engine is null" << std::endl;
        return false;
    }

    auto context = std::unique_ptr<nvinfer1::IExecutionContext>(mEngine->createExecutionContext());
    if(!context) 
    {
        std::cerr << "ERROR: Failed to create execution context" << std::endl;
        return false;
    }

    // ============================================================================
    // CRITICAL FIX #1: Set optimization profile before any other operations
    // ============================================================================
    int32_t numProfiles = mEngine->getNbOptimizationProfiles();
    std::cout << "Number of optimization profiles: " << numProfiles << std::endl;
    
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
            std::cerr << "ERROR: Failed to set optimization profile 0" << std::endl;
            cudaStreamDestroy(profileStream);
            return false;
        }
        
        // Wait for profile to be set
        if (cudaStreamSynchronize(profileStream) != cudaSuccess)
        {
            std::cerr << "ERROR: Failed to synchronize profile stream" << std::endl;
            cudaStreamDestroy(profileStream);
            return false;
        }
        
        cudaStreamDestroy(profileStream);
        std::cout << "Successfully set optimization profile 0" << std::endl;
    }

    // ============================================================================
    // Step 2: Identify input and output tensors
    // ============================================================================
    int nbBindings = mEngine->getNbIOTensors(); 
    std::cout << "Number of I/O tensors: " << nbBindings << std::endl;
    
    std::string inputName, outputName;

    for (int i = 0; i < nbBindings; ++i) 
    {
        auto name = mEngine->getIOTensorName(i);
        auto mode = mEngine->getTensorIOMode(name);
        
        std::cout << "Tensor " << i << ": " << name;
        
        if (mode == nvinfer1::TensorIOMode::kINPUT)
        {
            inputName = name;
            std::cout << " [INPUT]" << std::endl;
        }
        else if (mode == nvinfer1::TensorIOMode::kOUTPUT)
        {
            outputName = name;
            std::cout << " [OUTPUT]" << std::endl;
        }
        else
        {
            std::cout << " [OTHER]" << std::endl;
        }
    }
    
    if (inputName.empty())
    {
        std::cerr << "ERROR: Could not find input tensor" << std::endl;
        return false;
    }
    
    if (outputName.empty())
    {
        std::cerr << "ERROR: Could not find output tensor" << std::endl;
        return false;
    }

    // ============================================================================
    // Step 3: Set input shape and verify
    // ============================================================================
    const char* input_name = inputName.c_str();
    printf("Input tensor: %s, dtype: %d\n", input_name, 
           mEngine->getTensorDataType(input_name));
    
    assert(mEngine->getTensorDataType(input_name) == nvinfer1::DataType::kFLOAT);
    
    nvinfer1::Dims4 input_shape = {1, 3, 224, 224};
    
    // CRITICAL FIX #2: Check if setInputShape succeeds
    if (!context->setInputShape(input_name, input_shape))
    {
        std::cerr << "ERROR: Failed to set input shape for " << inputName << std::endl;
        
        // Print current shape to help debug
        auto currentShape = context->getTensorShape(input_name);
        std::cerr << "Current shape has " << currentShape.nbDims << " dimensions" << std::endl;
        
        return false;
    }
    
    std::cout << "Successfully set input shape: [" << input_shape.d[0] << ", " 
              << input_shape.d[1] << ", " << input_shape.d[2] << ", " 
              << input_shape.d[3] << "]" << std::endl;

    // ============================================================================
    // CRITICAL FIX #3: Verify all input dimensions are specified
    // ============================================================================
    if (!context->allInputDimensionsSpecified())
    {
        std::cerr << "ERROR: Not all input dimensions are specified for the execution context" << std::endl;
        std::cerr << "This usually means:" << std::endl;
        std::cerr << "  - Some input shapes were not set" << std::endl;
        std::cerr << "  - The engine has dynamic shapes that need to be specified" << std::endl;
        return false;
    }
    
    std::cout << "✓ All input dimensions specified successfully" << std::endl;

    // ============================================================================
    // Step 4: Get and validate output shape
    // ============================================================================
    const char* output_name = outputName.c_str();
    printf("Output tensor: %s, dtype: %d\n", output_name,
           mEngine->getTensorDataType(output_name));
    
    assert(mEngine->getTensorDataType(output_name) == nvinfer1::DataType::kFLOAT);
    
    auto output_shape = context->getTensorShape(output_name);
    
    std::cout << "Output shape: [";
    for (int i = 0; i < output_shape.nbDims; ++i)
    {
        std::cout << output_shape.d[i];
        if (i < output_shape.nbDims - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    
    // CRITICAL FIX #4: Check for unresolved dimensions
    bool hasUnresolvedDims = false;
    for (int i = 0; i < output_shape.nbDims; ++i)
    {
        if (output_shape.d[i] == -1)
        {
            std::cerr << "ERROR: Output shape has unresolved dimension at index " << i << std::endl;
            hasUnresolvedDims = true;
        }
    }
    
    if (hasUnresolvedDims)
    {
        std::cerr << "This usually means input shapes are not fully specified" << std::endl;
        return false;
    }

    // ============================================================================
    // Step 5: Calculate memory sizes
    // ============================================================================
    size_t input_size = getMemorySize(input_shape, sizeof(float));
    size_t output_size = getMemorySize(output_shape, sizeof(float));
    
    printf("Input buffer size: %zu bytes (%zu floats)\n", 
           input_size, input_size / sizeof(float));
    printf("Output buffer size: %zu bytes (%zu floats)\n", 
           output_size, output_size / sizeof(float));

    // ============================================================================
    // Step 6: Allocate device memory
    // ============================================================================
    void* input_mem{nullptr};
    if(cudaMalloc(&input_mem, input_size) != cudaSuccess) 
    {
        fprintf(stderr, "ERROR: cudaMalloc for input_mem failed. Size=%zu bytes.\n", 
                input_size);
        return false;  
    }
    std::cout << "✓ Allocated input device memory" << std::endl;

    void* output_mem{nullptr};
    if (cudaMalloc(&output_mem, output_size) != cudaSuccess)
    {
        fprintf(stderr, "ERROR: cudaMalloc for output_mem failed. Size=%zu bytes.\n", 
                output_size);
        cudaFree(input_mem);
        return false;  
    }
    std::cout << "✓ Allocated output device memory" << std::endl;

    // ============================================================================
    // Step 7: Read and prepare input data
    // ============================================================================
    std::vector<float> hostInput;
    if (!readImageToNCHWFloat(imagePath, hostInput, input_shape.d[1], 
                               input_shape.d[2], input_shape.d[3], true))
    {
        std::cerr << "ERROR: Failed to read image from " << imagePath << std::endl;
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }
    
    printf("✓ Image loaded successfully: %zu floats\n", hostInput.size());

    // Verify input size matches expected size
    size_t expectedElements = input_size / sizeof(float);
    if (hostInput.size() != expectedElements)
    {
        std::cerr << "ERROR: Input data size mismatch!" << std::endl;
        std::cerr << "  Expected: " << expectedElements << " floats (" << input_size << " bytes)" << std::endl;
        std::cerr << "  Got: " << hostInput.size() << " floats (" 
                  << (hostInput.size() * sizeof(float)) << " bytes)" << std::endl;
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }

    // ============================================================================
    // Step 8: Create CUDA stream
    // ============================================================================
    cudaStream_t stream;
    if (cudaStreamCreate(&stream) != cudaSuccess)
    {
        std::cerr << "ERROR: CUDA stream creation failed" << std::endl;
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }
    std::cout << "✓ Created CUDA stream" << std::endl;

    // ============================================================================
    // CRITICAL FIX #5: Set tensor addresses AFTER shapes are verified
    // ============================================================================
    if (!context->setTensorAddress(input_name, input_mem))
    {
        std::cerr << "ERROR: Failed to set input tensor address for " << inputName << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }
    std::cout << "✓ Set input tensor address" << std::endl;
    
    if (!context->setTensorAddress(output_name, output_mem))
    {
        std::cerr << "ERROR: Failed to set output tensor address for " << outputName << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }
    std::cout << "✓ Set output tensor address" << std::endl;

    // ============================================================================
    // Step 9: Copy input data to device
    // ============================================================================
    if(cudaMemcpyAsync(input_mem, hostInput.data(), input_size, 
                       cudaMemcpyHostToDevice, stream) != cudaSuccess)
    {
        std::cerr << "ERROR: CUDA memory copy of input failed" << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }
    std::cout << "✓ Copied input data to device" << std::endl;

    // Ensure input copy is complete before inference
    if (cudaStreamSynchronize(stream) != cudaSuccess)
    {
        std::cerr << "ERROR: Failed to synchronize stream after input copy" << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }

    // ============================================================================
    // Step 10: Run TensorRT inference
    // ============================================================================
    std::cout << "\n========================================" << std::endl;
    std::cout << "Starting inference..." << std::endl;
    std::cout << "========================================" << std::endl;
    
    bool status = context->enqueueV3(stream);
    
    printf("enqueueV3() returned: %s\n", status ? "TRUE (success)" : "FALSE (failed)");
    
    if (!status)
    {
        std::cerr << "\n========================================" << std::endl;
        std::cerr << "ERROR: TensorRT inference failed!" << std::endl;
        std::cerr << "========================================" << std::endl;
        std::cerr << "Possible reasons:" << std::endl;
        std::cerr << "  1. Input/output tensor addresses not set correctly" << std::endl;
        std::cerr << "  2. Input shapes not properly configured" << std::endl;
        std::cerr << "  3. Optimization profile not set or invalid" << std::endl;
        std::cerr << "  4. Engine compatibility issues with current TensorRT version" << std::endl;
        std::cerr << "  5. Insufficient GPU memory" << std::endl;
        std::cerr << "  6. CUDA errors in previous operations" << std::endl;
        
        // Check for CUDA errors
        cudaError_t cudaErr = cudaGetLastError();
        if (cudaErr != cudaSuccess)
        {
            std::cerr << "\nCUDA Error detected: " << cudaGetErrorString(cudaErr) << std::endl;
        }
        
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }
    
    std::cout << "✓ Inference enqueued successfully" << std::endl;

    // ============================================================================
    // Step 11: Copy output from device to host
    // ============================================================================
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
    if (cudaStreamSynchronize(stream) != cudaSuccess)
    {
        std::cerr << "ERROR: Failed to synchronize stream after inference" << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }
    
    std::cout << "✓ Copied output data to host" << std::endl;
    
    std::cout << "\n========================================" << std::endl;
    std::cout << "Inference completed successfully!" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Output contains " << output_num << " elements" << std::endl;
    
    // Optional: Print first few output values for debugging
    std::cout << "First 10 output values: ";
    for (size_t i = 0; i < std::min(size_t(10), output_num); ++i)
    {
        std::cout << output_buffer[i] << " ";
    }
    std::cout << std::endl;

    // ============================================================================
    // Step 12: Clean up CUDA resources
    // ============================================================================
    cudaStreamDestroy(stream);
    cudaFree(input_mem);
    cudaFree(output_mem);
    
    std::cout << "✓ Cleaned up CUDA resources" << std::endl;
    
    return true;
}
