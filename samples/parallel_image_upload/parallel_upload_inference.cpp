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
//! \file parallel_upload_inference.cpp
//! \brief Demonstrates parallel image upload and inference using multiple CUDA streams
//!
//! This sample demonstrates how to achieve truly parallel image uploads from host to device
//! using multiple CUDA streams, and how to perform parallel inference using multiple
//! TensorRT execution contexts. This addresses the common issue where cudaMemcpyAsync
//! operations appear serial in profiling tools like Nsight Systems.
//!

#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <memory>
#include <chrono>
#include <cstring>

// Macro for checking CUDA errors
#define CHECK_CUDA(call)                                                      \
    do {                                                                      \
        cudaError_t status = call;                                           \
        if (status != cudaSuccess) {                                         \
            std::cerr << "CUDA Error at " << __FILE__ << ":" << __LINE__    \
                      << " - " << cudaGetErrorString(status) << std::endl;  \
            return false;                                                     \
        }                                                                     \
    } while (0)

#define CHECK_CUDA_VOID(call)                                                \
    do {                                                                      \
        cudaError_t status = call;                                           \
        if (status != cudaSuccess) {                                         \
            std::cerr << "CUDA Error at " << __FILE__ << ":" << __LINE__    \
                      << " - " << cudaGetErrorString(status) << std::endl;  \
        }                                                                     \
    } while (0)

// Simple logger for TensorRT
class Logger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cout << msg << std::endl;
        }
    }
} gLogger;

//!
//! \class ParallelImageUploader
//! \brief Manages parallel image uploads using multiple CUDA streams
//!
//! This class demonstrates the correct way to achieve parallel HtoD transfers:
//! 1. Separate pinned memory buffers for each stream
//! 2. Separate device memory buffers for each stream
//! 3. Independent CUDA streams for each upload operation
//! 4. Events for synchronization between upload and inference
//!
class ParallelImageUploader {
public:
    static constexpr int MAX_UPLOAD_STREAMS = 4;

    ParallelImageUploader() = default;
    ~ParallelImageUploader() { cleanup(); }

    //!
    //! \brief Initialize the uploader with specified parameters
    //!
    //! \param imageWidth Width of input images
    //! \param imageHeight Height of input images
    //! \param channels Number of channels (e.g., 3 for RGB)
    //! \param maxImagesPerStream Maximum images that can be uploaded per stream
    //!
    bool initialize(int imageWidth, int imageHeight, int channels, int maxImagesPerStream) {
        m_imageWidth = imageWidth;
        m_imageHeight = imageHeight;
        m_channels = channels;
        m_maxImagesPerStream = maxImagesPerStream;
        
        // Calculate buffer size per stream
        size_t imageBytes = imageWidth * imageHeight * channels;
        m_bufferSizePerStream = imageBytes * maxImagesPerStream;
        
        std::cout << "Initializing ParallelImageUploader:" << std::endl;
        std::cout << "  Image size: " << imageWidth << "x" << imageHeight << "x" << channels << std::endl;
        std::cout << "  Max images per stream: " << maxImagesPerStream << std::endl;
        std::cout << "  Buffer size per stream: " << m_bufferSizePerStream << " bytes" << std::endl;
        std::cout << "  Number of streams: " << MAX_UPLOAD_STREAMS << std::endl;
        
        // Allocate resources for each stream
        m_pinnedBuffers.resize(MAX_UPLOAD_STREAMS, nullptr);
        m_deviceBuffers.resize(MAX_UPLOAD_STREAMS, nullptr);
        m_uploadStreams.resize(MAX_UPLOAD_STREAMS, nullptr);
        m_transferEvents.resize(MAX_UPLOAD_STREAMS, nullptr);
        m_imageCounts.resize(MAX_UPLOAD_STREAMS, 0);
        
        for (int i = 0; i < MAX_UPLOAD_STREAMS; ++i) {
            // Allocate separate pinned buffer for each stream
            // This is CRITICAL for parallel transfers
            CHECK_CUDA(cudaHostAlloc(
                (void**)&m_pinnedBuffers[i],
                m_bufferSizePerStream,
                cudaHostAllocPortable | cudaHostAllocWriteCombined
            ));
            
            // Allocate separate device buffer for each stream
            // This is also CRITICAL for parallel transfers
            CHECK_CUDA(cudaMalloc((void**)&m_deviceBuffers[i], m_bufferSizePerStream));
            
            // Create independent CUDA stream
            CHECK_CUDA(cudaStreamCreate(&m_uploadStreams[i]));
            
            // Create event for synchronization
            CHECK_CUDA(cudaEventCreate(&m_transferEvents[i]));
            
            std::cout << "  Stream " << i << " initialized successfully" << std::endl;
        }
        
        return true;
    }

    //!
    //! \brief Upload images to GPU in parallel across multiple streams
    //!
    //! \param images Vector of image data pointers (host memory)
    //! \param imageSizes Vector of image sizes in bytes
    //!
    bool uploadImages(const std::vector<const uint8_t*>& images, 
                     const std::vector<size_t>& imageSizes) {
        if (images.size() != imageSizes.size()) {
            std::cerr << "Error: images and imageSizes vectors must have same size" << std::endl;
            return false;
        }
        
        const int totalImages = images.size();
        const int imagesPerStream = (totalImages + MAX_UPLOAD_STREAMS - 1) / MAX_UPLOAD_STREAMS;
        
        std::cout << "Uploading " << totalImages << " images across " 
                  << MAX_UPLOAD_STREAMS << " streams" << std::endl;
        
        // Distribute images across streams
        for (int streamIdx = 0; streamIdx < MAX_UPLOAD_STREAMS; ++streamIdx) {
            int startIdx = streamIdx * imagesPerStream;
            int endIdx = std::min(startIdx + imagesPerStream, totalImages);
            
            if (startIdx >= totalImages) {
                m_imageCounts[streamIdx] = 0;
                continue;
            }
            
            // Copy images to this stream's pinned buffer
            size_t offset = 0;
            int imageCount = 0;
            
            for (int i = startIdx; i < endIdx; ++i) {
                if (offset + imageSizes[i] > m_bufferSizePerStream) {
                    std::cerr << "Warning: Buffer overflow for stream " << streamIdx 
                              << ", skipping remaining images" << std::endl;
                    break;
                }
                
                // Copy to stream-specific pinned buffer
                std::memcpy(m_pinnedBuffers[streamIdx] + offset, images[i], imageSizes[i]);
                offset += imageSizes[i];
                imageCount++;
            }
            
            m_imageCounts[streamIdx] = imageCount;
            
            // Async copy from pinned buffer to GPU
            // Because each stream has its own pinned and device buffers,
            // these transfers can truly execute in parallel
            if (offset > 0) {
                CHECK_CUDA(cudaMemcpyAsync(
                    m_deviceBuffers[streamIdx],
                    m_pinnedBuffers[streamIdx],
                    offset,
                    cudaMemcpyHostToDevice,
                    m_uploadStreams[streamIdx]
                ));
                
                // Record event to mark completion of this transfer
                CHECK_CUDA(cudaEventRecord(m_transferEvents[streamIdx], m_uploadStreams[streamIdx]));
                
                std::cout << "  Stream " << streamIdx << ": uploaded " << imageCount 
                          << " images (" << offset << " bytes)" << std::endl;
            }
        }
        
        return true;
    }

    //!
    //! \brief Get the device buffer for a specific stream
    //!
    uint8_t* getDeviceBuffer(int streamIdx) const {
        if (streamIdx >= 0 && streamIdx < MAX_UPLOAD_STREAMS) {
            return m_deviceBuffers[streamIdx];
        }
        return nullptr;
    }

    //!
    //! \brief Get the upload stream for a specific stream index
    //!
    cudaStream_t getUploadStream(int streamIdx) const {
        if (streamIdx >= 0 && streamIdx < MAX_UPLOAD_STREAMS) {
            return m_uploadStreams[streamIdx];
        }
        return nullptr;
    }

    //!
    //! \brief Get the transfer event for a specific stream index
    //!
    cudaEvent_t getTransferEvent(int streamIdx) const {
        if (streamIdx >= 0 && streamIdx < MAX_UPLOAD_STREAMS) {
            return m_transferEvents[streamIdx];
        }
        return nullptr;
    }

    //!
    //! \brief Get the number of images uploaded in a specific stream
    //!
    int getImageCount(int streamIdx) const {
        if (streamIdx >= 0 && streamIdx < MAX_UPLOAD_STREAMS) {
            return m_imageCounts[streamIdx];
        }
        return 0;
    }

    //!
    //! \brief Wait for all uploads to complete
    //!
    void synchronize() {
        for (int i = 0; i < MAX_UPLOAD_STREAMS; ++i) {
            if (m_imageCounts[i] > 0) {
                CHECK_CUDA_VOID(cudaStreamSynchronize(m_uploadStreams[i]));
            }
        }
    }

private:
    void cleanup() {
        for (int i = 0; i < MAX_UPLOAD_STREAMS; ++i) {
            if (m_pinnedBuffers[i]) {
                CHECK_CUDA_VOID(cudaFreeHost(m_pinnedBuffers[i]));
                m_pinnedBuffers[i] = nullptr;
            }
            if (m_deviceBuffers[i]) {
                CHECK_CUDA_VOID(cudaFree(m_deviceBuffers[i]));
                m_deviceBuffers[i] = nullptr;
            }
            if (m_uploadStreams[i]) {
                CHECK_CUDA_VOID(cudaStreamDestroy(m_uploadStreams[i]));
                m_uploadStreams[i] = nullptr;
            }
            if (m_transferEvents[i]) {
                CHECK_CUDA_VOID(cudaEventDestroy(m_transferEvents[i]));
                m_transferEvents[i] = nullptr;
            }
        }
    }

    std::vector<uint8_t*> m_pinnedBuffers;
    std::vector<uint8_t*> m_deviceBuffers;
    std::vector<cudaStream_t> m_uploadStreams;
    std::vector<cudaEvent_t> m_transferEvents;
    std::vector<int> m_imageCounts;
    
    int m_imageWidth = 0;
    int m_imageHeight = 0;
    int m_channels = 0;
    int m_maxImagesPerStream = 0;
    size_t m_bufferSizePerStream = 0;
};

//!
//! \class ParallelInferenceEngine
//! \brief Manages parallel inference using multiple TensorRT execution contexts
//!
class ParallelInferenceEngine {
public:
    static constexpr int MAX_INFERENCE_STREAMS = 4;

    ParallelInferenceEngine() = default;
    ~ParallelInferenceEngine() { cleanup(); }

    //!
    //! \brief Initialize the inference engine
    //!
    //! \param enginePath Path to the serialized TensorRT engine file
    //!
    bool initialize(const std::string& enginePath) {
        // Load engine from file
        std::ifstream engineFile(enginePath, std::ios::binary);
        if (!engineFile) {
            std::cerr << "Error: Could not open engine file: " << enginePath << std::endl;
            return false;
        }

        engineFile.seekg(0, std::ios::end);
        size_t engineSize = engineFile.tellg();
        engineFile.seekg(0, std::ios::beg);

        std::vector<char> engineData(engineSize);
        engineFile.read(engineData.data(), engineSize);
        engineFile.close();

        // Create runtime and deserialize engine
        m_runtime.reset(nvinfer1::createInferRuntime(gLogger));
        if (!m_runtime) {
            std::cerr << "Error: Failed to create TensorRT runtime" << std::endl;
            return false;
        }

        m_engine.reset(m_runtime->deserializeCudaEngine(engineData.data(), engineSize));
        if (!m_engine) {
            std::cerr << "Error: Failed to deserialize engine" << std::endl;
            return false;
        }

        std::cout << "Engine loaded successfully" << std::endl;
        std::cout << "Creating " << MAX_INFERENCE_STREAMS << " execution contexts..." << std::endl;

        // Create multiple execution contexts for parallel inference
        m_contexts.resize(MAX_INFERENCE_STREAMS);
        m_inferenceStreams.resize(MAX_INFERENCE_STREAMS);
        m_inferenceEvents.resize(MAX_INFERENCE_STREAMS);

        for (int i = 0; i < MAX_INFERENCE_STREAMS; ++i) {
            m_contexts[i].reset(m_engine->createExecutionContext());
            if (!m_contexts[i]) {
                std::cerr << "Error: Failed to create execution context " << i << std::endl;
                return false;
            }

            CHECK_CUDA(cudaStreamCreate(&m_inferenceStreams[i]));
            CHECK_CUDA(cudaEventCreate(&m_inferenceEvents[i]));

            std::cout << "  Context " << i << " created successfully" << std::endl;
        }

        return true;
    }

    //!
    //! \brief Run parallel inference on uploaded images
    //!
    //! \param uploader Reference to the image uploader
    //! \param outputBuffers Vector of output buffer pointers (device memory)
    //!
    bool runParallelInference(ParallelImageUploader& uploader,
                             std::vector<void*>& outputBuffers) {
        std::cout << "Running parallel inference..." << std::endl;

        for (int streamIdx = 0; streamIdx < MAX_INFERENCE_STREAMS; ++streamIdx) {
            int imageCount = uploader.getImageCount(streamIdx);
            if (imageCount == 0) {
                continue;
            }

            // Make inference stream wait for upload to complete
            // This is CRITICAL for correctness
            CHECK_CUDA(cudaStreamWaitEvent(
                m_inferenceStreams[streamIdx],
                uploader.getTransferEvent(streamIdx),
                0
            ));

            // Set tensor addresses for this context
            // Note: This is a simplified example. In practice, you need to:
            // 1. Get the actual tensor names from your engine
            // 2. Set appropriate input/output shapes if using dynamic shapes
            // 3. Handle multiple inputs/outputs as needed
            
            // Example (adjust based on your model):
            // m_contexts[streamIdx]->setTensorAddress("input", uploader.getDeviceBuffer(streamIdx));
            // m_contexts[streamIdx]->setTensorAddress("output", outputBuffers[streamIdx]);

            // Execute inference asynchronously
            // bool success = m_contexts[streamIdx]->enqueueV3(m_inferenceStreams[streamIdx]);
            // if (!success) {
            //     std::cerr << "Error: Inference failed for stream " << streamIdx << std::endl;
            //     return false;
            // }

            // Record completion event
            CHECK_CUDA(cudaEventRecord(m_inferenceEvents[streamIdx], m_inferenceStreams[streamIdx]));

            std::cout << "  Stream " << streamIdx << ": inference enqueued for " 
                      << imageCount << " images" << std::endl;
        }

        // Wait for all inference to complete
        std::cout << "Waiting for all inference to complete..." << std::endl;
        for (int i = 0; i < MAX_INFERENCE_STREAMS; ++i) {
            if (uploader.getImageCount(i) > 0) {
                CHECK_CUDA(cudaEventSynchronize(m_inferenceEvents[i]));
            }
        }

        std::cout << "All inference completed successfully" << std::endl;
        return true;
    }

private:
    void cleanup() {
        for (int i = 0; i < MAX_INFERENCE_STREAMS; ++i) {
            if (m_inferenceStreams[i]) {
                CHECK_CUDA_VOID(cudaStreamDestroy(m_inferenceStreams[i]));
                m_inferenceStreams[i] = nullptr;
            }
            if (m_inferenceEvents[i]) {
                CHECK_CUDA_VOID(cudaEventDestroy(m_inferenceEvents[i]));
                m_inferenceEvents[i] = nullptr;
            }
        }
    }

    std::unique_ptr<nvinfer1::IRuntime> m_runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> m_engine;
    std::vector<std::unique_ptr<nvinfer1::IExecutionContext>> m_contexts;
    std::vector<cudaStream_t> m_inferenceStreams;
    std::vector<cudaEvent_t> m_inferenceEvents;
};

//!
//! \brief Main function demonstrating parallel upload and inference
//!
int main(int argc, char** argv) {
    std::cout << "=== TensorRT Parallel Image Upload and Inference Demo ===" << std::endl;
    std::cout << std::endl;

    // Configuration
    const int IMAGE_WIDTH = 640;
    const int IMAGE_HEIGHT = 640;
    const int CHANNELS = 3;
    const int TOTAL_IMAGES = 16;
    const int MAX_IMAGES_PER_STREAM = 8;

    // Initialize uploader
    ParallelImageUploader uploader;
    if (!uploader.initialize(IMAGE_WIDTH, IMAGE_HEIGHT, CHANNELS, MAX_IMAGES_PER_STREAM)) {
        std::cerr << "Failed to initialize uploader" << std::endl;
        return 1;
    }

    std::cout << std::endl;

    // Create dummy image data for demonstration
    std::cout << "Creating dummy image data..." << std::endl;
    std::vector<std::vector<uint8_t>> imageData(TOTAL_IMAGES);
    std::vector<const uint8_t*> imagePointers(TOTAL_IMAGES);
    std::vector<size_t> imageSizes(TOTAL_IMAGES);

    size_t imageBytes = IMAGE_WIDTH * IMAGE_HEIGHT * CHANNELS;
    for (int i = 0; i < TOTAL_IMAGES; ++i) {
        imageData[i].resize(imageBytes);
        // Fill with dummy data (in practice, load actual images)
        for (size_t j = 0; j < imageBytes; ++j) {
            imageData[i][j] = static_cast<uint8_t>((i * 10 + j) % 256);
        }
        imagePointers[i] = imageData[i].data();
        imageSizes[i] = imageBytes;
    }

    std::cout << "Created " << TOTAL_IMAGES << " dummy images" << std::endl;
    std::cout << std::endl;

    // Measure upload time
    auto uploadStart = std::chrono::high_resolution_clock::now();
    
    if (!uploader.uploadImages(imagePointers, imageSizes)) {
        std::cerr << "Failed to upload images" << std::endl;
        return 1;
    }

    uploader.synchronize();
    
    auto uploadEnd = std::chrono::high_resolution_clock::now();
    auto uploadDuration = std::chrono::duration_cast<std::chrono::microseconds>(uploadEnd - uploadStart);

    std::cout << std::endl;
    std::cout << "Upload completed in " << uploadDuration.count() / 1000.0 << " ms" << std::endl;
    std::cout << std::endl;

    // Note: For actual inference, you would:
    // 1. Load your TensorRT engine
    // 2. Allocate output buffers
    // 3. Run inference using ParallelInferenceEngine
    
    std::cout << "=== Demo completed successfully ===" << std::endl;
    std::cout << std::endl;
    std::cout << "To profile this application with Nsight Systems:" << std::endl;
    std::cout << "  nsys profile --trace=cuda,nvtx --output=profile ./parallel_upload_inference" << std::endl;
    std::cout << std::endl;
    std::cout << "In the Nsight Systems timeline, you should see:" << std::endl;
    std::cout << "  - Multiple overlapping HtoD (Host-to-Device) transfers" << std::endl;
    std::cout << "  - Transfers occurring in different CUDA streams simultaneously" << std::endl;
    std::cout << "  - Proper synchronization between upload and inference streams" << std::endl;

    return 0;
}
