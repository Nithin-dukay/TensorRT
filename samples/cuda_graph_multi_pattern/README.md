# CUDA Graph Multi-Pattern Sample

## Description

This sample demonstrates the correct way to use CUDA graphs with TensorRT when handling multiple input patterns. It addresses the issue described in [GitHub Issue #4651](https://github.com/NVIDIA/TensorRT/issues/4651) where alternating request patterns can produce inconsistent outputs.

## Problem Statement

When serving TensorRT models with CUDA graphs enabled, sending requests in alternating patterns (e.g., `AAAAABBBBBAAAABBBB`) can result in incorrect outputs. The first few requests of each new pattern may return results from the previous pattern due to improper CUDA graph state management.

## Solution

This sample shows how to:
1. Maintain separate CUDA graphs for different input patterns
2. Properly manage tensor addresses during graph capture
3. Implement a graph cache for efficient reuse
4. Handle dynamic input shapes correctly

## Files

- `cuda_graph_manager.h` - C++ header for CUDA graph management
- `cuda_graph_manager.cpp` - C++ implementation
- `cuda_graph_manager.py` - Python implementation
- `test_alternating_patterns.py` - Test script demonstrating the fix
- `CMakeLists.txt` - Build configuration

## Building the Sample

### Prerequisites
- TensorRT 8.0 or later
- CUDA 11.0 or later
- CMake 3.13 or later

### Build Steps

```bash
cd samples/cuda_graph_multi_pattern
mkdir build && cd build
cmake ..
make -j$(nproc)
```

## Running the Sample

### C++ Version
```bash
./cuda_graph_multi_pattern <engine_file>
```

### Python Version
```bash
python3 test_alternating_patterns.py --engine <engine_file>
```

## Expected Output

The sample will:
1. Create a TensorRT engine (or load existing one)
2. Run inference with alternating patterns (AAAAABBBBBAAAABBBB)
3. Verify that outputs are consistent and correct for each pattern
4. Report performance metrics

Example output:
```
[INFO] Testing alternating patterns: AAAAABBBBBAAAABBBB
[INFO] Pattern A (batch=1, seq=128): Creating new CUDA graph
[INFO] Pattern A: Output verified ✓
[INFO] Pattern A: Output verified ✓
[INFO] Pattern A: Output verified ✓
[INFO] Pattern A: Output verified ✓
[INFO] Pattern B (batch=2, seq=256): Creating new CUDA graph
[INFO] Pattern B: Output verified ✓
[INFO] Pattern B: Output verified ✓
[INFO] Pattern B: Output verified ✓
[INFO] Pattern B: Output verified ✓
[INFO] Pattern A (batch=1, seq=128): Reusing cached CUDA graph
[INFO] Pattern A: Output verified ✓
[INFO] All tests passed! ✓
```

## Key Concepts

### 1. Pattern-Based Graph Caching

Each unique input pattern (shape combination) gets its own CUDA graph:

```cpp
std::string getPatternKey(int batchSize, int seqLength) {
    return "batch_" + std::to_string(batchSize) + 
           "_seq_" + std::to_string(seqLength);
}
```

### 2. Proper Graph Capture

Tensor addresses are set before capture and remain constant:

```cpp
// Set addresses
for (int i = 0; i < engine->getNbIOTensors(); i++) {
    context->setTensorAddress(name, buffers[i]);
}

// Warm up
context->enqueueV3(stream);
cudaStreamSynchronize(stream);

// Capture
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
context->enqueueV3(stream);
cudaStreamEndCapture(stream, &graph);
```

### 3. Graph Reuse

Cached graphs are reused for known patterns:

```cpp
auto it = graphCache.find(patternKey);
if (it != graphCache.end()) {
    // Reuse existing graph
    cudaGraphLaunch(it->second, stream);
} else {
    // Create new graph
    createAndCacheGraph(patternKey);
}
```

## Performance Considerations

- **First Request:** Slightly slower due to graph capture overhead
- **Subsequent Requests:** Significantly faster due to graph reuse
- **Memory Usage:** Each cached graph consumes additional memory
- **Cache Size:** Implement LRU eviction for production use

## Troubleshooting

### Issue: Still seeing incorrect outputs
- Verify tensor addresses are set before graph capture
- Check that the same buffers are used during graph replay
- Ensure warm-up is performed before capture

### Issue: Out of memory
- Reduce the number of cached graphs
- Implement graph eviction policy
- Use smaller batch sizes

### Issue: Performance degradation
- Check if graphs are being recreated unnecessarily
- Verify pattern keys are generated correctly
- Profile to identify bottlenecks

## References

- [CUDA Graph Best Practices](../../documents/cuda_graph_best_practices.md)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [CUDA Programming Guide - CUDA Graphs](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)
- [GitHub Issue #4651](https://github.com/NVIDIA/TensorRT/issues/4651)

## License

This sample is licensed under the Apache 2.0 license. See the LICENSE file in the repository root for details.
