bool MyTensorRT::infer(const std::string& imagePath)
{
    if (!mEngine) return false;

    auto context = std::unique_ptr<nvinfer1::IExecutionContext>(mEngine->createExecutionContext());
    if(!context) return false;

    // Set optimization profile if needed
    if (mEngine->hasImplicitBatchDimension() && mEngine->getNbOptimizationProfiles() > 0)
    {
        context->setOptimizationProfile(0);
    }

    int nbBindings = mEngine->getNbIOTensors();
    std::vector<void*> deviceBuffers(nbBindings, nullptr);
    std::vector<size_t> bufferSizes(nbBindings, 0);
    std::vector<std::unique_ptr<float[]>> hostBuffers(nbBindings);

    int inputIndex = -1;

    for (int i = 0; i < nbBindings; ++i) {
        auto name = mEngine->getIOTensorName(i);
        std::cout << "nbBindings name: " << name << std::endl;
        auto ioMode = mEngine->getTensorIOMode(name);
        auto dataType = mEngine->getTensorDataType(name);
        assert(dataType == nvinfer1::DataType::kFLOAT);

        if (ioMode == nvinfer1::TensorIOMode::kINPUT) {
            if (inputIndex >= 0) {
                std::cerr << "Multiple inputs not supported in this example" << std::endl;
                return false;
            }
            inputIndex = i;
            nvinfer1::Dims4 input_shape = {1, 3, 224, 224};
            context->setInputShape(name, input_shape);
            bufferSizes[i] = getMemorySize(input_shape, sizeof(float));
        } else if (ioMode == nvinfer1::TensorIOMode::kOUTPUT) {
            auto shape = context->getTensorShape(name);
            bufferSizes[i] = getMemorySize(shape, sizeof(float));
        }

        if (cudaMalloc(&deviceBuffers[i], bufferSizes[i]) != cudaSuccess) {
            fprintf(stderr, "ERROR: cudaMalloc failed for tensor %s, size=%zu bytes.\n", name, bufferSizes[i]);
            return false;
        }
        context->setTensorAddress(name, deviceBuffers[i]);
    }

    if (inputIndex < 0) return false;

    // Check if all input dimensions are specified
    if (!context->allInputDimensionsSpecified()) {
        std::cerr << "ERROR: Not all input dimensions are specified" << std::endl;
        return false;
    }

    std::vector<float> hostInput;
    if (!readImageToNCHWFloat(imagePath, hostInput, 3, 224, 224, true)) {
        std::cerr << "Failed to read image\n";
        return false;
    }
    printf("image size: %d\n", hostInput.size());

    cudaStream_t stream;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::cerr << "ERROR: cuda stream creation failed." << std::endl;
        return false;
    }

    // Copy input data
    if (cudaMemcpyAsync(deviceBuffers[inputIndex], hostInput.data(), bufferSizes[inputIndex], cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        std::cerr << "ERROR: CUDA memory copy of input failed\n";
        return false;
    }

    cudaStreamSynchronize(stream);

    // Run TensorRT inference
    bool status = context->enqueueV3(stream);
    printf("status: %d\n", status);
    if (!status) {
        std::cerr << "ERROR: TensorRT inference failed" << std::endl;
        return false;
    }

    // Synchronize after enqueue
    cudaStreamSynchronize(stream);

    // Copy output data
    for (int i = 0; i < nbBindings; ++i) {
        auto name = mEngine->getIOTensorName(i);
        if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT) {
            size_t numElements = bufferSizes[i] / sizeof(float);
            hostBuffers[i] = std::unique_ptr<float[]>(new float[numElements]);
            if (cudaMemcpyAsync(hostBuffers[i].get(), deviceBuffers[i], bufferSizes[i], cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                std::cerr << "ERROR: CUDA memory copy of output failed for " << name << ", size = " << bufferSizes[i] << " bytes" << std::endl;
                return false;
            }
        }
    }

    cudaStreamSynchronize(stream);

    // Free CUDA resources
    for (auto& buf : deviceBuffers) {
        if (buf) cudaFree(buf);
    }
    cudaStreamDestroy(stream);

    return true;
}