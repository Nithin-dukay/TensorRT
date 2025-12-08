// Fixed TensorRT Inference Code for Issue #4649
// This demonstrates the correct way to handle multiple I/O tensors with enqueueV3()

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <iostream>
#include <memory>
#include <vector>
#include <string>
#include <cassert>

// Helper function to calculate memory size
size_t getMemorySize(const nvinfer1::Dims& dims, size_t elementSize)
{
    size_t size = elementSize;
    for (int i = 0; i < dims.nbDims; ++i)
    {
        size *= dims.d[i];
    }
    return size;
}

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

    // Get the number of I/O tensors
    int nbIOTensors = mEngine->getNbIOTensors(); 
    std::cout << "Total I/O Tensors: " << nbIOTensors << std::endl;

    // CRITICAL FIX #1: Store ALL tensor information, not just first input/output
    std::vector<std::string> inputNames;
    std::vector<std::string> outputNames;
    
    // Iterate through ALL tensors and categorize them
    for (int i = 0; i < nbIOTensors; ++i) 
    {
        const char* name = mEngine->getIOTensorName(i);
        nvinfer1::TensorIOMode mode = mEngine->getTensorIOMode(name);
        
        std::cout << "Tensor[" << i << "]: " << name 
                  << " | Mode: " << (mode == nvinfer1::TensorIOMode::kINPUT ? "INPUT" : "OUTPUT")
                  << " | DataType: " << static_cast<int>(mEngine->getTensorDataType(name))
                  << std::endl;
        
        if (mode == nvinfer1::TensorIOMode::kINPUT)
        {
            inputNames.push_back(name);
        }
        else if (mode == nvinfer1::TensorIOMode::kOUTPUT)
        {
            outputNames.push_back(name);
        }
    }

    if (inputNames.empty()) 
    {
        std::cerr << "ERROR: No input tensors found" << std::endl;
        return false;
    }
    
    if (outputNames.empty()) 
    {
        std::cerr << "ERROR: No output tensors found" << std::endl;
        return false;
    }

    std::cout << "Found " << inputNames.size() << " input(s) and " 
              << outputNames.size() << " output(s)" << std::endl;

    // CRITICAL FIX #2: Set input shape for the PRIMARY input tensor
    const char* input_name = inputNames[0].c_str();
    
    // Verify data type
    assert(mEngine->getTensorDataType(input_name) == nvinfer1::DataType::kFLOAT);
    
    nvinfer1::Dims4 input_shape = {1, 3, 224, 224};
    
    // Set the input shape
    if (!context->setInputShape(input_name, input_shape))
    {
        std::cerr << "ERROR: Failed to set input shape for " << input_name << std::endl;
        return false;
    }
    
    size_t input_size = getMemorySize(input_shape, sizeof(float));
    std::cout << "Input '" << input_name << "' size: " << input_size << " bytes" << std::endl;

    // CRITICAL FIX #3: Check if all input dimensions are specified BEFORE allocating memory
    if (!context->allInputDimensionsSpecified())
    {
        std::cerr << "ERROR: Not all input dimensions are specified!" << std::endl;
        std::cerr << "This usually means:" << std::endl;
        std::cerr << "  1. You have shape tensors that need values set" << std::endl;
        std::cerr << "  2. You have dynamic shapes that weren't configured" << std::endl;
        
        // Debug: Check each tensor
        for (int i = 0; i < nbIOTensors; ++i)
        {
            const char* name = mEngine->getIOTensorName(i);
            if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
            {
                auto shape = context->getTensorShape(name);
                std::cerr << "  Input '" << name << "' shape: ";
                for (int j = 0; j < shape.nbDims; ++j)
                {
                    std::cerr << shape.d[j] << " ";
                }
                std::cerr << std::endl;
            }
        }
        return false;
    }

    // Allocate memory for ALL tensors (inputs and outputs)
    std::vector<void*> deviceBuffers(nbIOTensors, nullptr);
    std::vector<size_t> bufferSizes(nbIOTensors, 0);

    // CRITICAL FIX #4: Allocate and set addresses for ALL I/O tensors
    for (int i = 0; i < nbIOTensors; ++i)
    {
        const char* name = mEngine->getIOTensorName(i);
        auto shape = context->getTensorShape(name);
        auto dataType = mEngine->getTensorDataType(name);
        
        // Calculate size based on data type
        size_t elementSize = sizeof(float); // Assuming float for this example
        if (dataType == nvinfer1::DataType::kHALF)
            elementSize = sizeof(uint16_t);
        else if (dataType == nvinfer1::DataType::kINT32)
            elementSize = sizeof(int32_t);
        else if (dataType == nvinfer1::DataType::kINT8)
            elementSize = sizeof(int8_t);
        
        size_t bufferSize = getMemorySize(shape, elementSize);
        bufferSizes[i] = bufferSize;
        
        if (cudaMalloc(&deviceBuffers[i], bufferSize) != cudaSuccess)
        {
            std::cerr << "ERROR: cudaMalloc failed for tensor '" << name 
                      << "', size=" << bufferSize << " bytes" << std::endl;
            
            // Cleanup already allocated buffers
            for (int j = 0; j < i; ++j)
            {
                if (deviceBuffers[j]) cudaFree(deviceBuffers[j]);
            }
            return false;
        }
        
        // CRITICAL: Set tensor address for EVERY tensor
        if (!context->setTensorAddress(name, deviceBuffers[i]))
        {
            std::cerr << "ERROR: Failed to set tensor address for '" << name << "'" << std::endl;
            
            // Cleanup
            for (int j = 0; j <= i; ++j)
            {
                if (deviceBuffers[j]) cudaFree(deviceBuffers[j]);
            }
            return false;
        }
        
        std::cout << "Allocated and set address for '" << name 
                  << "': " << bufferSize << " bytes" << std::endl;
    }

    // Read and prepare input data
    std::vector<float> hostInput;
    if (!readImageToNCHWFloat(imagePath, hostInput, input_shape.d[1], 
                              input_shape.d[2], input_shape.d[3], true)) 
    {
        std::cerr << "ERROR: Failed to read image from " << imagePath << std::endl;
        
        // Cleanup
        for (auto buf : deviceBuffers)
        {
            if (buf) cudaFree(buf);
        }
        return false;
    }
    
    std::cout << "Image loaded: " << hostInput.size() << " elements" << std::endl;

    // Create CUDA stream
    cudaStream_t stream;
    if (cudaStreamCreate(&stream) != cudaSuccess)
    {
        std::cerr << "ERROR: CUDA stream creation failed" << std::endl;
        
        // Cleanup
        for (auto buf : deviceBuffers)
        {
            if (buf) cudaFree(buf);
        }
        return false;
    }

    // Copy input data to device
    // Find the index of the input tensor
    int inputTensorIndex = -1;
    for (int i = 0; i < nbIOTensors; ++i)
    {
        if (mEngine->getIOTensorName(i) == inputNames[0])
        {
            inputTensorIndex = i;
            break;
        }
    }
    
    if (inputTensorIndex < 0)
    {
        std::cerr << "ERROR: Could not find input tensor index" << std::endl;
        cudaStreamDestroy(stream);
        for (auto buf : deviceBuffers)
        {
            if (buf) cudaFree(buf);
        }
        return false;
    }

    if (cudaMemcpyAsync(deviceBuffers[inputTensorIndex], hostInput.data(), 
                        input_size, cudaMemcpyHostToDevice, stream) != cudaSuccess)
    {
        std::cerr << "ERROR: CUDA memory copy of input failed" << std::endl;
        cudaStreamDestroy(stream);
        for (auto buf : deviceBuffers)
        {
            if (buf) cudaFree(buf);
        }
        return false;
    }

    // Synchronize before inference
    if (cudaStreamSynchronize(stream) != cudaSuccess)
    {
        std::cerr << "ERROR: CUDA stream synchronization failed before inference" << std::endl;
        cudaStreamDestroy(stream);
        for (auto buf : deviceBuffers)
        {
            if (buf) cudaFree(buf);
        }
        return false;
    }

    // CRITICAL FIX #5: Run TensorRT inference with proper error checking
    std::cout << "Running inference..." << std::endl;
    bool status = context->enqueueV3(stream);
    
    if (!status)
    {
        std::cerr << "ERROR: TensorRT inference failed (enqueueV3 returned false)" << std::endl;
        std::cerr << "Common causes:" << std::endl;
        std::cerr << "  1. Not all tensor addresses were set" << std::endl;
        std::cerr << "  2. Input shapes are invalid or incompatible" << std::endl;
        std::cerr << "  3. Memory alignment issues (buffers must be 256-byte aligned)" << std::endl;
        std::cerr << "  4. Insufficient GPU memory" << std::endl;
        std::cerr << "  5. CUDA errors from previous operations" << std::endl;
        
        // Check for CUDA errors
        cudaError_t cudaErr = cudaGetLastError();
        if (cudaErr != cudaSuccess)
        {
            std::cerr << "CUDA Error: " << cudaGetErrorString(cudaErr) << std::endl;
        }
        
        cudaStreamDestroy(stream);
        for (auto buf : deviceBuffers)
        {
            if (buf) cudaFree(buf);
        }
        return false;
    }
    
    std::cout << "Inference enqueued successfully!" << std::endl;

    // Synchronize after inference
    if (cudaStreamSynchronize(stream) != cudaSuccess)
    {
        std::cerr << "ERROR: CUDA stream synchronization failed after inference" << std::endl;
        cudaStreamDestroy(stream);
        for (auto buf : deviceBuffers)
        {
            if (buf) cudaFree(buf);
        }
        return false;
    }

    // Copy ALL output tensors back to host
    for (const auto& outputName : outputNames)
    {
        // Find the tensor index
        int outputIndex = -1;
        for (int i = 0; i < nbIOTensors; ++i)
        {
            if (mEngine->getIOTensorName(i) == outputName)
            {
                outputIndex = i;
                break;
            }
        }
        
        if (outputIndex < 0) continue;
        
        size_t output_size = bufferSizes[outputIndex];
        size_t output_num = output_size / sizeof(float);
        auto output_buffer = std::unique_ptr<float[]>(new float[output_num]);

        if (cudaMemcpyAsync(output_buffer.get(), deviceBuffers[outputIndex], 
                           output_size, cudaMemcpyDeviceToHost, stream) != cudaSuccess)
        {
            std::cerr << "ERROR: CUDA memory copy of output '" << outputName 
                      << "' failed, size = " << output_size << " bytes" << std::endl;
            continue;
        }
        
        cudaStreamSynchronize(stream);
        
        std::cout << "Output '" << outputName << "' retrieved: " 
                  << output_num << " elements" << std::endl;
        
        // Process output_buffer as needed
        // For example, print first few values:
        std::cout << "First 5 values: ";
        for (size_t i = 0; i < std::min(size_t(5), output_num); ++i)
        {
            std::cout << output_buffer[i] << " ";
        }
        std::cout << std::endl;
    }

    // Cleanup
    cudaStreamDestroy(stream);
    for (auto buf : deviceBuffers)
    {
        if (buf) cudaFree(buf);
    }

    std::cout << "Inference completed successfully!" << std::endl;
    return true;
}
