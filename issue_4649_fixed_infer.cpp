/**
 * Fixed implementation for GitHub Issue #4649
 * 
 * This file contains the corrected infer() method that properly handles
 * TensorRT enqueueV3() execution with all necessary validation steps.
 * 
 * Key fixes:
 * 1. Added optimization profile setup
 * 2. Proper input shape validation
 * 3. Verification of all input dimensions
 * 4. Output shape validation
 * 5. Comprehensive error handling
 */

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
    // STEP 1: Set Optimization Profile (CRITICAL FIX)
    // ============================================================================
    // This is the most important fix - enqueueV3() will fail without this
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
        // This MUST be done before setting input shapes or calling enqueueV3()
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
        std::cout << "✓ Successfully set optimization profile 0" << std::endl;
    }

    // ============================================================================
    // STEP 2: Identify Input and Output Tensors
    // ============================================================================
    int nbBindings = mEngine->getNbIOTensors(); 
    std::cout << "Number of I/O tensors: " << nbBindings << std::endl;
    
    std::string inputName, outputName;

    for (int i = 0; i < nbBindings; ++i) 
    {
        auto name = mEngine->getIOTensorName(i);
        auto mode = mEngine->getTensorIOMode(name);
        auto dtype = mEngine->getTensorDataType(name);
        
        std::cout << "Tensor[" << i << "]: " << name 
                  << " (mode=" << static_cast<int>(mode) 
                  << ", dtype=" << static_cast<int>(dtype) << ")" << std::endl;
        
        if (mode == nvinfer1::TensorIOMode::kINPUT)
        {
            inputName = name;
            std::cout << "  -> Identified as INPUT tensor" << std::endl;
        }
        else if (mode == nvinfer1::TensorIOMode::kOUTPUT)
        {
            // Take the last output tensor (usually the final output)
            // If you have multiple outputs, you may need to handle them differently
            outputName = name;
            std::cout << "  -> Identified as OUTPUT tensor" << std::endl;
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
    // STEP 3: Set Input Shape and Validate (CRITICAL FIX)
    // ============================================================================
    std::cout << "\n--- Setting Input Shape ---" << std::endl;
    std::cout << "Input tensor name: " << inputName << std::endl;
    
    nvinfer1::DataType inputDtype = mEngine->getTensorDataType(inputName.c_str());
    std::cout << "Input data type: " << static_cast<int>(inputDtype) << std::endl;
    
    if (inputDtype != nvinfer1::DataType::kFLOAT)
    {
        std::cerr << "ERROR: Expected input dtype to be FLOAT (0), got " 
                  << static_cast<int>(inputDtype) << std::endl;
        return false;
    }
    
    nvinfer1::Dims4 input_shape = {1, 3, 224, 224};
    
    // CRITICAL: Check if setInputShape succeeds
    if (!context->setInputShape(inputName.c_str(), input_shape))
    {
        std::cerr << "ERROR: Failed to set input shape for " << inputName << std::endl;
        std::cerr << "This could mean:" << std::endl;
        std::cerr << "  - The shape doesn't match the optimization profile constraints" << std::endl;
        std::cerr << "  - The tensor name is incorrect" << std::endl;
        std::cerr << "  - The engine was not built with dynamic shapes" << std::endl;
        return false;
    }
    
    std::cout << "✓ Successfully set input shape: [" 
              << input_shape.d[0] << ", " 
              << input_shape.d[1] << ", " 
              << input_shape.d[2] << ", " 
              << input_shape.d[3] << "]" << std::endl;

    // ============================================================================
    // STEP 4: Verify All Input Dimensions Are Specified (CRITICAL FIX)
    // ============================================================================
    if (!context->allInputDimensionsSpecified())
    {
        std::cerr << "ERROR: Not all input dimensions are specified for the execution context" << std::endl;
        std::cerr << "This means some input tensors still have unresolved shapes." << std::endl;
        
        // Debug: Print all tensor shapes
        for (int i = 0; i < nbBindings; ++i)
        {
            auto name = mEngine->getIOTensorName(i);
            if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
            {
                auto dims = context->getTensorShape(name);
                std::cerr << "  Input tensor '" << name << "' shape: [";
                for (int j = 0; j < dims.nbDims; ++j)
                {
                    std::cerr << dims.d[j];
                    if (j < dims.nbDims - 1) std::cerr << ", ";
                }
                std::cerr << "]" << std::endl;
            }
        }
        return false;
    }
    
    std::cout << "✓ All input dimensions specified successfully" << std::endl;

    // ============================================================================
    // STEP 5: Get and Validate Output Shape
    // ============================================================================
    std::cout << "\n--- Validating Output Shape ---" << std::endl;
    std::cout << "Output tensor name: " << outputName << std::endl;
    
    nvinfer1::DataType outputDtype = mEngine->getTensorDataType(outputName.c_str());
    std::cout << "Output data type: " << static_cast<int>(outputDtype) << std::endl;
    
    if (outputDtype != nvinfer1::DataType::kFLOAT)
    {
        std::cerr << "ERROR: Expected output dtype to be FLOAT (0), got " 
                  << static_cast<int>(outputDtype) << std::endl;
        return false;
    }
    
    auto output_shape = context->getTensorShape(outputName.c_str());
    std::cout << "Output shape: [";
    for (int i = 0; i < output_shape.nbDims; ++i)
    {
        std::cout << output_shape.d[i];
        if (i < output_shape.nbDims - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
    
    // Check for unresolved dimensions (-1)
    bool hasUnresolvedDims = false;
    for (int i = 0; i < output_shape.nbDims; ++i)
    {
        if (output_shape.d[i] == -1)
        {
            hasUnresolvedDims = true;
            std::cerr << "ERROR: Output dimension " << i << " is unresolved (-1)" << std::endl;
        }
    }
    
    if (hasUnresolvedDims)
    {
        std::cerr << "ERROR: Output shape has unresolved dimensions" << std::endl;
        std::cerr << "This usually means input shapes were not set correctly." << std::endl;
        return false;
    }
    
    std::cout << "✓ Output shape is valid (no unresolved dimensions)" << std::endl;

    // ============================================================================
    // STEP 6: Calculate Memory Sizes
    // ============================================================================
    size_t input_size = getMemorySize(input_shape, sizeof(float));
    size_t output_size = getMemorySize(output_shape, sizeof(float));
    
    std::cout << "\n--- Memory Allocation ---" << std::endl;
    std::cout << "Input buffer size: " << input_size << " bytes" << std::endl;
    std::cout << "Output buffer size: " << output_size << " bytes" << std::endl;

    // ============================================================================
    // STEP 7: Allocate Device Memory
    // ============================================================================
    void* input_mem{nullptr};
    if(cudaMalloc(&input_mem, input_size) != cudaSuccess) 
    {
        fprintf(stderr, "ERROR: cudaMalloc for input_mem failed. Size=%zu bytes.\n", input_size);
        return false;  
    }
    std::cout << "✓ Allocated input device memory" << std::endl;

    void* output_mem{nullptr};
    if (cudaMalloc(&output_mem, output_size) != cudaSuccess)
    {
        fprintf(stderr, "ERROR: cudaMalloc for output_mem failed. Size=%zu bytes.\n", output_size);
        cudaFree(input_mem);
        return false;  
    }
    std::cout << "✓ Allocated output device memory" << std::endl;

    // ============================================================================
    // STEP 8: Read and Prepare Input Data
    // ============================================================================
    std::cout << "\n--- Loading Input Data ---" << std::endl;
    std::vector<float> hostInput;
    if (!readImageToNCHWFloat(imagePath, hostInput, input_shape.d[1], 
                               input_shape.d[2], input_shape.d[3], true))
    {
        std::cerr << "ERROR: Failed to read image from " << imagePath << std::endl;
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }
    
    std::cout << "Image data loaded: " << hostInput.size() << " floats" << std::endl;

    // Verify input size matches expected size
    size_t expectedFloats = input_size / sizeof(float);
    if (hostInput.size() != expectedFloats)
    {
        std::cerr << "ERROR: Input data size mismatch!" << std::endl;
        std::cerr << "  Expected: " << expectedFloats << " floats (" << input_size << " bytes)" << std::endl;
        std::cerr << "  Got: " << hostInput.size() << " floats (" 
                  << (hostInput.size() * sizeof(float)) << " bytes)" << std::endl;
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }
    std::cout << "✓ Input data size matches expected size" << std::endl;

    // ============================================================================
    // STEP 9: Create CUDA Stream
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
    // STEP 10: Set Tensor Addresses (After Shape Validation)
    // ============================================================================
    std::cout << "\n--- Setting Tensor Addresses ---" << std::endl;
    
    if (!context->setTensorAddress(inputName.c_str(), input_mem))
    {
        std::cerr << "ERROR: Failed to set input tensor address for " << inputName << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }
    std::cout << "✓ Set input tensor address" << std::endl;
    
    if (!context->setTensorAddress(outputName.c_str(), output_mem))
    {
        std::cerr << "ERROR: Failed to set output tensor address for " << outputName << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }
    std::cout << "✓ Set output tensor address" << std::endl;

    // ============================================================================
    // STEP 11: Copy Input Data to Device
    // ============================================================================
    std::cout << "\n--- Copying Data to Device ---" << std::endl;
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
    if (cudaStreamSynchronize(stream) != cudaSuccess)
    {
        std::cerr << "ERROR: Failed to synchronize stream after input copy" << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }
    std::cout << "✓ Input data copied to device" << std::endl;

    // ============================================================================
    // STEP 12: Run TensorRT Inference (enqueueV3)
    // ============================================================================
    std::cout << "\n--- Running Inference ---" << std::endl;
    std::cout << "Calling enqueueV3()..." << std::endl;
    
    bool status = context->enqueueV3(stream);
    
    std::cout << "enqueueV3() returned: " << (status ? "TRUE (success)" : "FALSE (failed)") << std::endl;
    
    if (!status)
    {
        std::cerr << "\n========================================" << std::endl;
        std::cerr << "ERROR: TensorRT inference failed!" << std::endl;
        std::cerr << "========================================" << std::endl;
        std::cerr << "enqueueV3() returned false." << std::endl;
        std::cerr << "\nPossible reasons:" << std::endl;
        std::cerr << "  1. Optimization profile not set correctly" << std::endl;
        std::cerr << "  2. Input/output tensor addresses not set" << std::endl;
        std::cerr << "  3. Input shapes don't match profile constraints" << std::endl;
        std::cerr << "  4. Engine/runtime version mismatch" << std::endl;
        std::cerr << "  5. Insufficient GPU memory" << std::endl;
        std::cerr << "  6. CUDA error occurred" << std::endl;
        std::cerr << "\nDebugging steps:" << std::endl;
        std::cerr << "  - Check CUDA error: cudaGetLastError()" << std::endl;
        std::cerr << "  - Enable TensorRT verbose logging: export TRT_LOGGER_VERBOSITY=VERBOSE" << std::endl;
        std::cerr << "  - Verify engine was built with same TensorRT version" << std::endl;
        std::cerr << "  - Check GPU memory: nvidia-smi" << std::endl;
        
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
    
    std::cout << "✓ Inference enqueued successfully!" << std::endl;

    // ============================================================================
    // STEP 13: Copy Output Back to Host
    // ============================================================================
    std::cout << "\n--- Copying Results from Device ---" << std::endl;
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
        std::cerr << "ERROR: Failed to synchronize stream after output copy" << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        cudaFree(output_mem);
        return false;
    }
    std::cout << "✓ Output data copied to host" << std::endl;

    // ============================================================================
    // STEP 14: Clean Up Resources
    // ============================================================================
    cudaStreamDestroy(stream);
    cudaFree(input_mem);
    cudaFree(output_mem);
    
    std::cout << "\n========================================" << std::endl;
    std::cout << "✓ INFERENCE COMPLETED SUCCESSFULLY!" << std::endl;
    std::cout << "========================================" << std::endl;
    
    // Optional: Print first few output values for verification
    std::cout << "\nFirst 10 output values: ";
    for (size_t i = 0; i < std::min(size_t(10), output_num); ++i)
    {
        std::cout << output_buffer[i];
        if (i < std::min(size_t(10), output_num) - 1) std::cout << ", ";
    }
    std::cout << std::endl;

    return true;
}
