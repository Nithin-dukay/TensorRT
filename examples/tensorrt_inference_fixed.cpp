/*
 * Fixed TensorRT Inference Example
 * Solution for GitHub Issue #4649
 * 
 * This example demonstrates the correct way to perform inference with TensorRT
 * when dealing with models that have multiple output tensors.
 */

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <iostream>
#include <memory>
#include <vector>
#include <fstream>
#include <cassert>

// Helper function to calculate memory size from dimensions
size_t getMemorySize(const nvinfer1::Dims& dims, size_t elementSize)
{
    size_t size = elementSize;
    for (int i = 0; i < dims.nbDims; ++i) {
        size *= dims.d[i];
    }
    return size;
}

class TensorRTInference
{
public:
    TensorRTInference(const std::string& enginePath)
    {
        // Load engine from file
        std::ifstream engineFile(enginePath, std::ios::binary);
        if (!engineFile) {
            std::cerr << "ERROR: Could not open engine file: " << enginePath << std::endl;
            return;
        }

        engineFile.seekg(0, engineFile.end);
        size_t fileSize = engineFile.tellg();
        engineFile.seekg(0, engineFile.beg);

        std::vector<char> engineData(fileSize);
        engineFile.read(engineData.data(), fileSize);
        engineFile.close();

        // Create runtime and deserialize engine
        mRuntime.reset(nvinfer1::createInferRuntime(mLogger));
        if (!mRuntime) {
            std::cerr << "ERROR: Failed to create TensorRT runtime" << std::endl;
            return;
        }

        mEngine.reset(mRuntime->deserializeCudaEngine(engineData.data(), fileSize));
        if (!mEngine) {
            std::cerr << "ERROR: Failed to deserialize engine" << std::endl;
            return;
        }

        std::cout << "Engine loaded successfully" << std::endl;
    }

    bool infer(const std::vector<float>& inputData, const nvinfer1::Dims& inputShape)
    {
        if (!mEngine) {
            std::cerr << "ERROR: Engine not initialized" << std::endl;
            return false;
        }

        // Create execution context
        std::unique_ptr<nvinfer1::IExecutionContext> context(mEngine->createExecutionContext());
        if (!context) {
            std::cerr << "ERROR: Failed to create execution context" << std::endl;
            return false;
        }

        // Get number of IO tensors
        int nbBindings = mEngine->getNbIOTensors();
        std::cout << "Total IO Tensors: " << nbBindings << std::endl;

        // Separate input and output tensors
        std::vector<std::string> inputNames;
        std::vector<std::string> outputNames;

        for (int i = 0; i < nbBindings; ++i) {
            const char* name = mEngine->getIOTensorName(i);
            nvinfer1::TensorIOMode mode = mEngine->getTensorIOMode(name);
            
            std::cout << "Tensor " << i << ": " << name;
            
            if (mode == nvinfer1::TensorIOMode::kINPUT) {
                inputNames.push_back(name);
                std::cout << " [INPUT]" << std::endl;
            } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
                outputNames.push_back(name);
                std::cout << " [OUTPUT]" << std::endl;
            }
        }

        if (inputNames.empty()) {
            std::cerr << "ERROR: No input tensors found" << std::endl;
            return false;
        }

        if (outputNames.empty()) {
            std::cerr << "ERROR: No output tensors found" << std::endl;
            return false;
        }

        // Create CUDA stream
        cudaStream_t stream;
        if (cudaStreamCreate(&stream) != cudaSuccess) {
            std::cerr << "ERROR: Failed to create CUDA stream" << std::endl;
            return false;
        }

        // Setup input tensor
        const char* inputName = inputNames[0].c_str();
        
        // Set input shape (important for dynamic shape models)
        if (!context->setInputShape(inputName, inputShape)) {
            std::cerr << "ERROR: Failed to set input shape for " << inputName << std::endl;
            cudaStreamDestroy(stream);
            return false;
        }

        // Calculate input size and allocate device memory
        size_t inputSize = getMemorySize(inputShape, sizeof(float));
        std::cout << "Input size: " << inputSize << " bytes" << std::endl;

        void* inputDeviceMemory = nullptr;
        if (cudaMalloc(&inputDeviceMemory, inputSize) != cudaSuccess) {
            std::cerr << "ERROR: Failed to allocate input device memory" << std::endl;
            cudaStreamDestroy(stream);
            return false;
        }

        // Allocate device memory for all output tensors
        std::vector<void*> outputDeviceMemory;
        std::vector<size_t> outputSizes;

        for (const auto& outputName : outputNames) {
            // Get output shape (may depend on input shape)
            nvinfer1::Dims outputShape = context->getTensorShape(outputName.c_str());
            size_t outputSize = getMemorySize(outputShape, sizeof(float));
            
            std::cout << "Output '" << outputName << "' size: " << outputSize << " bytes" << std::endl;

            void* outputMem = nullptr;
            if (cudaMalloc(&outputMem, outputSize) != cudaSuccess) {
                std::cerr << "ERROR: Failed to allocate output device memory for " << outputName << std::endl;
                
                // Cleanup
                cudaFree(inputDeviceMemory);
                for (auto mem : outputDeviceMemory) {
                    cudaFree(mem);
                }
                cudaStreamDestroy(stream);
                return false;
            }

            outputDeviceMemory.push_back(outputMem);
            outputSizes.push_back(outputSize);
        }

        // CRITICAL STEP: Set tensor addresses for ALL IO tensors
        std::cout << "Setting tensor addresses..." << std::endl;
        
        if (!context->setTensorAddress(inputName, inputDeviceMemory)) {
            std::cerr << "ERROR: Failed to set tensor address for input: " << inputName << std::endl;
            
            // Cleanup
            cudaFree(inputDeviceMemory);
            for (auto mem : outputDeviceMemory) {
                cudaFree(mem);
            }
            cudaStreamDestroy(stream);
            return false;
        }
        std::cout << "  Set address for input: " << inputName << std::endl;

        for (size_t i = 0; i < outputNames.size(); ++i) {
            if (!context->setTensorAddress(outputNames[i].c_str(), outputDeviceMemory[i])) {
                std::cerr << "ERROR: Failed to set tensor address for output: " << outputNames[i] << std::endl;
                
                // Cleanup
                cudaFree(inputDeviceMemory);
                for (auto mem : outputDeviceMemory) {
                    cudaFree(mem);
                }
                cudaStreamDestroy(stream);
                return false;
            }
            std::cout << "  Set address for output: " << outputNames[i] << std::endl;
        }

        // Copy input data to device
        if (cudaMemcpyAsync(inputDeviceMemory, inputData.data(), inputSize,
                           cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            std::cerr << "ERROR: Failed to copy input data to device" << std::endl;
            
            // Cleanup
            cudaFree(inputDeviceMemory);
            for (auto mem : outputDeviceMemory) {
                cudaFree(mem);
            }
            cudaStreamDestroy(stream);
            return false;
        }

        // Wait for input copy to complete
        cudaStreamSynchronize(stream);

        // IMPORTANT: Verify all input dimensions are specified
        if (!context->allInputDimensionsSpecified()) {
            std::cerr << "ERROR: Not all input dimensions are specified!" << std::endl;
            std::cerr << "This usually means setInputShape() was not called for all dynamic inputs." << std::endl;
            
            // Cleanup
            cudaFree(inputDeviceMemory);
            for (auto mem : outputDeviceMemory) {
                cudaFree(mem);
            }
            cudaStreamDestroy(stream);
            return false;
        }

        std::cout << "All input dimensions specified: OK" << std::endl;

        // Execute inference
        std::cout << "Executing inference..." << std::endl;
        bool status = context->enqueueV3(stream);
        
        if (!status) {
            std::cerr << "ERROR: enqueueV3() failed!" << std::endl;
            
            // Try to get more diagnostic information
            std::vector<const char*> tensorNames;
            for (int i = 0; i < nbBindings; ++i) {
                tensorNames.push_back(mEngine->getIOTensorName(i));
            }
            
            int32_t inferResult = context->inferShapes(tensorNames.size(), tensorNames.data());
            if (inferResult < 0) {
                std::cerr << "inferShapes() also failed with code: " << inferResult << std::endl;
            }
            
            // Cleanup
            cudaFree(inputDeviceMemory);
            for (auto mem : outputDeviceMemory) {
                cudaFree(mem);
            }
            cudaStreamDestroy(stream);
            return false;
        }

        std::cout << "Inference enqueued successfully!" << std::endl;

        // Wait for inference to complete
        cudaStreamSynchronize(stream);
        std::cout << "Inference completed!" << std::endl;

        // Copy output data back to host
        for (size_t i = 0; i < outputNames.size(); ++i) {
            size_t outputNum = outputSizes[i] / sizeof(float);
            std::vector<float> outputData(outputNum);
            
            if (cudaMemcpyAsync(outputData.data(), outputDeviceMemory[i], outputSizes[i],
                               cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                std::cerr << "ERROR: Failed to copy output data from device for " << outputNames[i] << std::endl;
            } else {
                std::cout << "Output '" << outputNames[i] << "' retrieved successfully" << std::endl;
                
                // Print first few values for verification
                std::cout << "  First 5 values: ";
                for (size_t j = 0; j < std::min(size_t(5), outputNum); ++j) {
                    std::cout << outputData[j] << " ";
                }
                std::cout << std::endl;
            }
        }

        cudaStreamSynchronize(stream);

        // Cleanup
        cudaFree(inputDeviceMemory);
        for (auto mem : outputDeviceMemory) {
            cudaFree(mem);
        }
        cudaStreamDestroy(stream);

        return true;
    }

    ~TensorRTInference()
    {
        mEngine.reset();
        mRuntime.reset();
    }

private:
    class Logger : public nvinfer1::ILogger
    {
        void log(Severity severity, const char* msg) noexcept override
        {
            if (severity <= Severity::kWARNING) {
                std::cout << "[TRT] " << msg << std::endl;
            }
        }
    } mLogger;

    std::unique_ptr<nvinfer1::IRuntime> mRuntime;
    std::unique_ptr<nvinfer1::ICudaEngine> mEngine;
};

// Example usage
int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <engine_file>" << std::endl;
        return 1;
    }

    std::string enginePath = argv[1];
    
    TensorRTInference inference(enginePath);
    
    // Prepare input data (example: 1x3x224x224 image)
    nvinfer1::Dims4 inputShape{1, 3, 224, 224};
    size_t inputSize = 1 * 3 * 224 * 224;
    std::vector<float> inputData(inputSize, 1.0f); // Dummy data
    
    // Run inference
    bool success = inference.infer(inputData, inputShape);
    
    if (success) {
        std::cout << "Inference completed successfully!" << std::endl;
        return 0;
    } else {
        std::cerr << "Inference failed!" << std::endl;
        return 1;
    }
}
