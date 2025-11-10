# Solution for GitHub Issue #4584: Parallel Image Upload with TensorRT

## Problem Analysis

The user is experiencing **serial Host-to-Device (HtoD) transfers** despite using multiple CUDA streams with `cudaMemcpyAsync`. This is a common issue with several potential root causes:

### Root Causes of Serial Transfers

1. **Implicit Stream Synchronization**: Operations on the same memory region or overlapping regions can cause implicit synchronization
2. **Pinned Memory Allocation**: Using a single contiguous pinned buffer for all streams can serialize transfers
3. **PCIe Bandwidth Limitations**: Hardware may not support full concurrent transfers
4. **Missing Stream Independence**: Streams need independent resources (memory regions, events) to truly run in parallel
5. **Incorrect Event Usage**: Events must be properly used to coordinate between upload and inference streams

## Key Issues in the Original Code

### Issue 1: Single Contiguous Pinned Buffer
```cpp
// PROBLEM: All streams share the same pinned buffer
cudaHostAlloc((void**)&m_pinned_host_buffer, m_pinned_buffer_size, ...);
```
**Impact**: Even though different offsets are used, the memory controller may serialize access to the same memory region.

### Issue 2: Single Destination GPU Buffer
```cpp
// PROBLEM: All streams write to different offsets of the same GPU buffer
cudaMemcpyAsync(d_src_data + src_gpu_offset, ...);
```
**Impact**: Writing to the same GPU memory allocation can cause serialization.

### Issue 3: Insufficient Stream Synchronization
The code records events but doesn't properly synchronize them before inference, which can lead to race conditions.

## Solution

### Solution 1: Use Separate Pinned Buffers per Stream (Recommended)

```cpp
class MultiStreamGPUProcessor {
private:
    static constexpr int MAX_UPLOAD_STREAMS = 4;
    
    // Separate pinned buffers for each stream
    std::vector<uint8_t*> m_pinned_buffers;
    std::vector<uint8_t*> d_src_buffers;  // Separate GPU buffers per stream
    std::vector<cudaStream_t> m_upload_streams;
    std::vector<cudaEvent_t> m_transfer_events;
    
    size_t m_buffer_size_per_stream;
    int max_batch_size;

public:
    bool initialize(int batch_size) {
        max_batch_size = batch_size;
        m_buffer_size_per_stream = GPUPreprocessConfig::getMaxImageBytes() * 
                                   (batch_size / MAX_UPLOAD_STREAMS + 1);
        
        // Allocate separate pinned buffers for each stream
        m_pinned_buffers.resize(MAX_UPLOAD_STREAMS);
        d_src_buffers.resize(MAX_UPLOAD_STREAMS);
        m_upload_streams.resize(MAX_UPLOAD_STREAMS);
        m_transfer_events.resize(MAX_UPLOAD_STREAMS);
        
        for (int i = 0; i < MAX_UPLOAD_STREAMS; ++i) {
            // Separate pinned buffer per stream
            cudaError_t ret = cudaHostAlloc(
                (void**)&m_pinned_buffers[i],
                m_buffer_size_per_stream,
                cudaHostAllocPortable | cudaHostAllocWriteCombined
            );
            if (ret != cudaSuccess) {
                std::cerr << "Failed to allocate pinned buffer for stream " << i << std::endl;
                return false;
            }
            
            // Separate GPU buffer per stream
            cudaError_t err = cudaMalloc((void**)&d_src_buffers[i], m_buffer_size_per_stream);
            if (err != cudaSuccess) {
                std::cerr << "Failed to allocate GPU buffer for stream " << i << std::endl;
                return false;
            }
            
            // Create stream
            cudaStreamCreate(&m_upload_streams[i]);
            
            // Create event for synchronization
            cudaEventCreate(&m_transfer_events[i]);
        }
        
        return true;
    }
    
    bool uploadImagesToGPU(const std::vector<cv::Mat>& images) {
        const int total_batch_size = images.size();
        int images_per_stream = (total_batch_size + MAX_UPLOAD_STREAMS - 1) / MAX_UPLOAD_STREAMS;
        
        // Distribute images across streams
        for (int stream_idx = 0; stream_idx < MAX_UPLOAD_STREAMS; ++stream_idx) {
            int start_idx = stream_idx * images_per_stream;
            int end_idx = std::min(start_idx + images_per_stream, total_batch_size);
            
            if (start_idx >= total_batch_size) break;
            
            // Copy images to this stream's pinned buffer
            size_t offset = 0;
            for (int i = start_idx; i < end_idx; ++i) {
                if (images[i].rows > 0 && images[i].cols > 0) {
                    size_t img_bytes = images[i].rows * images[i].cols * 3;
                    
                    if (offset + img_bytes > m_buffer_size_per_stream) {
                        std::cerr << "Image too large for stream buffer " << stream_idx << std::endl;
                        return false;
                    }
                    
                    // Copy to stream-specific pinned buffer
                    memcpy(m_pinned_buffers[stream_idx] + offset, images[i].data, img_bytes);
                    offset += img_bytes;
                }
            }
            
            // Async copy from pinned buffer to GPU (truly parallel now)
            if (offset > 0) {
                cudaError_t err = cudaMemcpyAsync(
                    d_src_buffers[stream_idx],
                    m_pinned_buffers[stream_idx],
                    offset,
                    cudaMemcpyHostToDevice,
                    m_upload_streams[stream_idx]
                );
                
                if (err != cudaSuccess) {
                    std::cerr << "cudaMemcpyAsync failed for stream " << stream_idx << std::endl;
                    return false;
                }
                
                // Record event to mark completion of this transfer
                cudaEventRecord(m_transfer_events[stream_idx], m_upload_streams[stream_idx]);
            }
        }
        
        return true;
    }
    
    void cleanup() {
        for (int i = 0; i < MAX_UPLOAD_STREAMS; ++i) {
            if (m_pinned_buffers[i]) {
                cudaFreeHost(m_pinned_buffers[i]);
            }
            if (d_src_buffers[i]) {
                cudaFree(d_src_buffers[i]);
            }
            if (m_upload_streams[i]) {
                cudaStreamDestroy(m_upload_streams[i]);
            }
            if (m_transfer_events[i]) {
                cudaEventDestroy(m_transfer_events[i]);
            }
        }
    }
};
```

### Solution 2: Parallel Inference with TensorRT

To perform parallel inference on the uploaded images, you need to use multiple TensorRT execution contexts:

```cpp
class ParallelTensorRTInference {
private:
    nvinfer1::IRuntime* m_runtime;
    nvinfer1::ICudaEngine* m_engine;
    std::vector<nvinfer1::IExecutionContext*> m_contexts;
    std::vector<cudaStream_t> m_inference_streams;
    std::vector<cudaEvent_t> m_inference_events;
    
    static constexpr int MAX_INFERENCE_STREAMS = 4;
    
public:
    bool initialize(const std::string& engine_path) {
        // Load engine (standard TensorRT code)
        // ... engine loading code ...
        
        // Create multiple execution contexts for parallel inference
        m_contexts.resize(MAX_INFERENCE_STREAMS);
        m_inference_streams.resize(MAX_INFERENCE_STREAMS);
        m_inference_events.resize(MAX_INFERENCE_STREAMS);
        
        for (int i = 0; i < MAX_INFERENCE_STREAMS; ++i) {
            m_contexts[i] = m_engine->createExecutionContext();
            if (!m_contexts[i]) {
                std::cerr << "Failed to create execution context " << i << std::endl;
                return false;
            }
            
            cudaStreamCreate(&m_inference_streams[i]);
            cudaEventCreate(&m_inference_events[i]);
        }
        
        return true;
    }
    
    bool runParallelInference(
        MultiStreamGPUProcessor& uploader,
        const std::vector<cv::Mat>& images,
        std::vector<void*>& output_buffers
    ) {
        const int total_batch_size = images.size();
        int images_per_stream = (total_batch_size + MAX_INFERENCE_STREAMS - 1) / MAX_INFERENCE_STREAMS;
        
        // First, upload images in parallel
        if (!uploader.uploadImagesToGPU(images)) {
            return false;
        }
        
        // Run inference on each stream
        for (int stream_idx = 0; stream_idx < MAX_INFERENCE_STREAMS; ++stream_idx) {
            int start_idx = stream_idx * images_per_stream;
            if (start_idx >= total_batch_size) break;
            
            // Wait for upload to complete on this stream
            cudaStreamWaitEvent(
                m_inference_streams[stream_idx],
                uploader.m_transfer_events[stream_idx],
                0
            );
            
            // Set tensor addresses for this context
            // Assuming you have input/output buffers allocated per stream
            m_contexts[stream_idx]->setTensorAddress(
                "input",
                uploader.d_src_buffers[stream_idx]
            );
            m_contexts[stream_idx]->setTensorAddress(
                "output",
                output_buffers[stream_idx]
            );
            
            // Execute inference asynchronously
            bool success = m_contexts[stream_idx]->enqueueV3(m_inference_streams[stream_idx]);
            if (!success) {
                std::cerr << "Inference failed for stream " << stream_idx << std::endl;
                return false;
            }
            
            // Record completion event
            cudaEventRecord(m_inference_events[stream_idx], m_inference_streams[stream_idx]);
        }
        
        // Wait for all inference to complete
        for (int i = 0; i < MAX_INFERENCE_STREAMS; ++i) {
            cudaEventSynchronize(m_inference_events[i]);
        }
        
        return true;
    }
    
    void cleanup() {
        for (int i = 0; i < MAX_INFERENCE_STREAMS; ++i) {
            if (m_contexts[i]) {
                delete m_contexts[i];
            }
            if (m_inference_streams[i]) {
                cudaStreamDestroy(m_inference_streams[i]);
            }
            if (m_inference_events[i]) {
                cudaEventDestroy(m_inference_events[i]);
            }
        }
        if (m_engine) {
            delete m_engine;
        }
        if (m_runtime) {
            delete m_runtime;
        }
    }
};
```

## Hardware Considerations

### PCIe Bandwidth and Concurrent Transfers

1. **PCIe 3.0 x16**: Supports ~2 concurrent transfers
2. **PCIe 4.0 x16**: Supports ~4 concurrent transfers  
3. **PCIe 5.0 x16**: Supports ~8 concurrent transfers

Your RTX 4070 Ti Super uses PCIe 4.0 x16, so you should see benefits with 2-4 streams.

### Verifying Parallel Transfers with Nsight Systems

To verify parallel transfers are working:

```bash
nsys profile --trace=cuda,nvtx --output=profile ./your_application
```

Look for:
- **Overlapping HtoD transfers** in different streams
- **Concurrent kernel execution** (if using multiple contexts)
- **Proper event synchronization** between upload and inference

## Best Practices

### 1. Memory Allocation Strategy
```cpp
// ✓ GOOD: Separate buffers per stream
for (int i = 0; i < num_streams; ++i) {
    cudaHostAlloc(&pinned_buffers[i], size, cudaHostAllocPortable);
    cudaMalloc(&device_buffers[i], size);
}

// ✗ BAD: Single buffer with offsets
cudaHostAlloc(&single_buffer, total_size, cudaHostAllocPortable);
```

### 2. Stream Synchronization
```cpp
// Upload stream records event
cudaEventRecord(upload_event, upload_stream);

// Inference stream waits for upload
cudaStreamWaitEvent(inference_stream, upload_event, 0);

// Execute inference
context->enqueueV3(inference_stream);
```

### 3. Optimal Stream Count
```cpp
// Start with 2-4 streams and measure
const int OPTIMAL_STREAMS = 4;  // For PCIe 4.0

// Adjust based on profiling results
```

### 4. Batch Size Considerations
```cpp
// Distribute batch evenly across streams
int batch_per_stream = total_batch / num_streams;
int remainder = total_batch % num_streams;

// Handle remainder by giving extra images to first streams
for (int i = 0; i < num_streams; ++i) {
    int stream_batch = batch_per_stream + (i < remainder ? 1 : 0);
    // Process stream_batch images in stream i
}
```

## Complete Example Usage

```cpp
int main() {
    // Initialize
    MultiStreamGPUProcessor uploader;
    ParallelTensorRTInference inference;
    
    uploader.initialize(batch_size);
    inference.initialize("model.engine");
    
    // Load images
    std::vector<cv::Mat> images;
    for (int i = 0; i < batch_size; ++i) {
        images.push_back(cv::imread("image_" + std::to_string(i) + ".jpg"));
    }
    
    // Allocate output buffers
    std::vector<void*> output_buffers(4);
    for (int i = 0; i < 4; ++i) {
        cudaMalloc(&output_buffers[i], output_size);
    }
    
    // Run parallel inference
    inference.runParallelInference(uploader, images, output_buffers);
    
    // Cleanup
    for (auto buf : output_buffers) {
        cudaFree(buf);
    }
    uploader.cleanup();
    inference.cleanup();
    
    return 0;
}
```

## Expected Performance Improvements

With proper implementation:
- **2-4x speedup** in upload time (depending on PCIe generation)
- **Near-linear scaling** with number of streams (up to hardware limit)
- **Reduced latency** through overlapped upload and inference

## Troubleshooting

### Still Seeing Serial Transfers?

1. **Check with Nsight Systems**: Verify streams are truly independent
2. **Verify pinned memory**: Use `cudaHostAllocPortable` flag
3. **Check GPU utilization**: Ensure GPU isn't the bottleneck
4. **Reduce stream count**: Start with 2 streams and increase gradually
5. **Profile memory bandwidth**: Use `nvidia-smi dmon` to check PCIe utilization

### Common Pitfalls

1. **Reusing same memory**: Always use separate buffers per stream
2. **Missing synchronization**: Always use events to coordinate streams
3. **Too many streams**: More streams ≠ better performance
4. **Incorrect event usage**: Events must be recorded before waiting

## References

- [CUDA C Programming Guide - Streams](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#streams)
- [TensorRT Developer Guide - Execution Contexts](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#execution-contexts)
- [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/)
