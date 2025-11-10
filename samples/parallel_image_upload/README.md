# Parallel Image Upload and Inference with TensorRT

This sample demonstrates how to achieve truly parallel image uploads from host to device using multiple CUDA streams, and how to perform parallel inference using multiple TensorRT execution contexts.

## Problem Statement

When using `cudaMemcpyAsync` with multiple CUDA streams, developers often observe that Host-to-Device (HtoD) transfers appear **serial** in profiling tools like Nsight Systems, despite using separate streams. This sample addresses this common issue and shows the correct implementation pattern.

## Root Causes of Serial Transfers

1. **Single Contiguous Pinned Buffer**: Using one large pinned buffer with different offsets for each stream can cause serialization
2. **Single Destination GPU Buffer**: Writing to different offsets of the same GPU allocation can prevent parallel execution
3. **Insufficient Stream Independence**: Streams need completely independent resources to run in parallel
4. **Missing Synchronization**: Improper event usage between upload and inference streams

## Solution Overview

The key to achieving parallel transfers is:

### ✓ Correct Approach (Parallel)
```cpp
// Separate pinned buffer for EACH stream
for (int i = 0; i < num_streams; ++i) {
    cudaHostAlloc(&pinned_buffers[i], size, cudaHostAllocPortable);
    cudaMalloc(&device_buffers[i], size);
    cudaStreamCreate(&streams[i]);
}

// Each stream uses its own buffers
cudaMemcpyAsync(device_buffers[i], pinned_buffers[i], size, 
                cudaMemcpyHostToDevice, streams[i]);
```

### ✗ Incorrect Approach (Serial)
```cpp
// Single pinned buffer with offsets
cudaHostAlloc(&single_pinned_buffer, total_size, cudaHostAllocPortable);
cudaMalloc(&single_device_buffer, total_size);

// Different offsets but same buffer - may serialize!
cudaMemcpyAsync(single_device_buffer + offset_i, 
                single_pinned_buffer + offset_i, size,
                cudaMemcpyHostToDevice, streams[i]);
```

## Key Features Demonstrated

1. **Separate Memory Buffers**: Each stream has its own pinned and device memory
2. **Independent CUDA Streams**: Truly independent upload operations
3. **Event-Based Synchronization**: Proper coordination between upload and inference
4. **Multiple Execution Contexts**: Parallel inference using multiple TensorRT contexts
5. **Optimal Stream Count**: Guidance on choosing the right number of streams

## Files

- `parallel_upload_inference.cpp` - C++ implementation
- `parallel_upload_inference.py` - Python implementation
- `README.md` - This file

## Building (C++)

### Prerequisites
- CUDA Toolkit (12.1 or later)
- TensorRT (10.0 or later)
- CMake (3.13 or later)
- C++14 compatible compiler

### Build Instructions

```bash
# From the TensorRT root directory
cd samples/parallel_image_upload

# Create build directory
mkdir build && cd build

# Configure
cmake .. -DTRT_LIB_DIR=/path/to/tensorrt/lib

# Build
make -j$(nproc)

# Run
./parallel_upload_inference
```

## Running (Python)

### Prerequisites
```bash
pip install numpy tensorrt cuda-python
```

### Run
```bash
python parallel_upload_inference.py
```

## Profiling with Nsight Systems

To verify that parallel transfers are working:

```bash
# C++ version
nsys profile --trace=cuda,nvtx --output=profile_cpp ./parallel_upload_inference

# Python version
nsys profile --trace=cuda,nvtx --output=profile_py python parallel_upload_inference.py

# View results
nsys-ui profile_cpp.nsys-rep
```

### What to Look For

In the Nsight Systems timeline, you should see:

1. **Overlapping HtoD Transfers**: Multiple `cudaMemcpyAsync` operations executing simultaneously
2. **Different CUDA Streams**: Transfers in Stream 1, 2, 3, 4 running concurrently
3. **Event Synchronization**: Clear wait points where inference streams wait for upload completion
4. **Parallel Kernel Execution**: If using multiple contexts, inference kernels may also overlap

### Example Timeline

```
Stream 1: [====HtoD====]     [==Inference==]
Stream 2:   [====HtoD====]     [==Inference==]
Stream 3:     [====HtoD====]     [==Inference==]
Stream 4:       [====HtoD====]     [==Inference==]
          ↑                   ↑
    Parallel Uploads    Parallel Inference
```

## Hardware Considerations

### PCIe Bandwidth Limits

The number of concurrent transfers depends on your PCIe generation:

| PCIe Version | Bandwidth | Recommended Streams |
|--------------|-----------|---------------------|
| PCIe 3.0 x16 | ~16 GB/s  | 2-3 streams         |
| PCIe 4.0 x16 | ~32 GB/s  | 3-4 streams         |
| PCIe 5.0 x16 | ~64 GB/s  | 4-8 streams         |

**Note**: The RTX 4070 Ti Super (mentioned in the issue) uses PCIe 4.0 x16, so 3-4 streams should show good parallelism.

### GPU Architecture

- **Ampere and later** (RTX 30/40 series, A100, H100): Excellent support for concurrent operations
- **Turing** (RTX 20 series): Good support for concurrent operations
- **Pascal and earlier**: Limited concurrent transfer support

## Performance Tips

### 1. Optimal Stream Count
```cpp
// Start with 4 streams for PCIe 4.0
const int OPTIMAL_STREAMS = 4;

// Measure and adjust based on profiling
// More streams ≠ better performance
```

### 2. Memory Allocation Flags
```cpp
// Use both flags for best performance
cudaHostAlloc(&buffer, size, 
              cudaHostAllocPortable | cudaHostAllocWriteCombined);
```

### 3. Batch Distribution
```cpp
// Distribute batches evenly
int batch_per_stream = total_batch / num_streams;
int remainder = total_batch % num_streams;

// Give extra items to first streams
for (int i = 0; i < num_streams; ++i) {
    int stream_batch = batch_per_stream + (i < remainder ? 1 : 0);
}
```

### 4. Event Synchronization
```cpp
// Upload stream records completion
cudaEventRecord(upload_event, upload_stream);

// Inference stream waits for upload
cudaStreamWaitEvent(inference_stream, upload_event, 0);

// Now safe to use uploaded data
context->enqueueV3(inference_stream);
```

## Expected Performance

With proper implementation, you should see:

- **2-4x speedup** in upload time (depending on PCIe generation)
- **Near-linear scaling** with number of streams (up to hardware limit)
- **Reduced latency** through overlapped upload and inference
- **Better GPU utilization** with parallel inference contexts

## Troubleshooting

### Still Seeing Serial Transfers?

1. **Verify Separate Buffers**: Ensure each stream has its own pinned and device memory
2. **Check Nsight Systems**: Look for overlapping transfers in the timeline
3. **Reduce Stream Count**: Try with 2 streams first, then increase
4. **Check PCIe Bandwidth**: Use `nvidia-smi dmon -s pucvmet` to monitor PCIe utilization
5. **Verify CUDA Version**: Ensure CUDA 11.0 or later for best concurrent transfer support

### Common Mistakes

❌ **Using offsets in a single buffer**
```cpp
cudaMemcpyAsync(buffer + offset, ..., stream);  // May serialize!
```

✓ **Using separate buffers**
```cpp
cudaMemcpyAsync(buffers[i], ..., streams[i]);  // Truly parallel!
```

❌ **Missing event synchronization**
```cpp
// Upload and inference in different streams without sync
cudaMemcpyAsync(..., upload_stream);
context->enqueueV3(inference_stream);  // Race condition!
```

✓ **Proper event synchronization**
```cpp
cudaMemcpyAsync(..., upload_stream);
cudaEventRecord(event, upload_stream);
cudaStreamWaitEvent(inference_stream, event, 0);
context->enqueueV3(inference_stream);  // Safe!
```

## Integration with Your Code

To integrate this pattern into your existing code:

1. **Replace single buffer allocation** with per-stream buffers
2. **Create separate streams** for each parallel operation
3. **Add event synchronization** between dependent operations
4. **Create multiple execution contexts** for parallel inference
5. **Profile with Nsight Systems** to verify parallelism

### Before (Serial)
```cpp
uint8_t* pinned_buffer;
uint8_t* device_buffer;
cudaStream_t stream;

cudaHostAlloc(&pinned_buffer, total_size, ...);
cudaMalloc(&device_buffer, total_size);
cudaStreamCreate(&stream);

// All transfers use same buffers
for (int i = 0; i < n; ++i) {
    cudaMemcpyAsync(device_buffer + offset, 
                    pinned_buffer + offset, 
                    size, cudaMemcpyHostToDevice, stream);
}
```

### After (Parallel)
```cpp
std::vector<uint8_t*> pinned_buffers(4);
std::vector<uint8_t*> device_buffers(4);
std::vector<cudaStream_t> streams(4);

for (int i = 0; i < 4; ++i) {
    cudaHostAlloc(&pinned_buffers[i], size_per_stream, ...);
    cudaMalloc(&device_buffers[i], size_per_stream);
    cudaStreamCreate(&streams[i]);
}

// Each transfer uses independent buffers
for (int i = 0; i < 4; ++i) {
    cudaMemcpyAsync(device_buffers[i], 
                    pinned_buffers[i], 
                    size, cudaMemcpyHostToDevice, streams[i]);
}
```

## References

- [CUDA C Programming Guide - Streams](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#streams)
- [TensorRT Developer Guide - Execution Contexts](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#execution-contexts)
- [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/)
- [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)

## License

This sample is licensed under the Apache 2.0 license. See the LICENSE file in the TensorRT root directory.
