# CUDA Graph Multi-Pattern Sample

## Description

This sample demonstrates the correct way to use CUDA graphs with TensorRT when handling multiple input patterns. It addresses the issue described in GitHub Issue #4651 where alternating request patterns can produce inconsistent outputs.

## Problem

When serving TensorRT models with CUDA graphs, alternating between different input patterns (e.g., `AAAAABBBBBAAAABBBB`) can cause the first few requests in each pattern to return results from the previous pattern. This occurs because CUDA graphs capture tensor addresses at creation time, and changing addresses after capture has no effect.

## Solution

This sample demonstrates three approaches to correctly handle multiple input patterns:

1. **Separate Graphs Per Pattern**: Create and cache a separate CUDA graph for each unique input pattern
2. **Separate Contexts Per Pattern**: Use separate execution contexts for better isolation
3. **Fixed Buffers with Data Copying**: Keep tensor addresses constant and copy data to/from fixed buffers

## Files

- `cuda_graph_inference.h` - C++ header with CUDA graph inference classes
- `cuda_graph_inference.cpp` - C++ implementation demonstrating all three approaches
- `test_alternating_patterns.py` - Python test script to verify correct behavior
- `cuda_graph_engine.py` - Python implementation of CUDA graph inference
- `CMakeLists.txt` - Build configuration

## Building

### Prerequisites

- CUDA Toolkit (11.0 or later)
- TensorRT (8.0 or later)
- CMake (3.13 or later)

### Build Instructions

```bash
cd samples/cuda_graph_multi_pattern
mkdir build && cd build
cmake ..
make -j$(nproc)
```

## Running

### C++ Example

```bash
# Run with a TensorRT engine
./cuda_graph_multi_pattern --engine=/path/to/model.engine --approach=separate_graphs

# Available approaches:
#   separate_graphs  - Use separate CUDA graphs for each pattern
#   separate_contexts - Use separate execution contexts
#   fixed_buffers    - Use fixed buffers with data copying
```

### Python Example

```bash
# Test alternating patterns
python test_alternating_patterns.py --engine=/path/to/model.engine

# This will test the AAAAABBBBBAAAABBBB pattern and verify outputs
```

## Expected Output

The sample will:
1. Load a TensorRT engine
2. Create CUDA graphs for two different input patterns (A and B)
3. Execute requests in the pattern: AAAAABBBBBAAAABBBB
4. Verify that each request produces the correct output for its pattern
5. Report success if all outputs are correct

## Key Concepts

### CUDA Graph Capture

```cpp
// Set tensor addresses BEFORE capture
context->setTensorAddress("input", d_input);
context->setTensorAddress("output", d_output);

// Warm up
context->enqueueV3(stream);
cudaStreamSynchronize(stream);

// Capture graph
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
context->enqueueV3(stream);
cudaStreamEndCapture(stream, &graph);
cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);
```

### Pattern Management

```cpp
// Cache graphs by pattern ID
std::map<std::string, GraphContext> graphCache;

// Get or create graph for pattern
if (graphCache.find(patternId) == graphCache.end()) {
    graphCache[patternId] = createGraphForPattern(patternId);
}

// Use the cached graph
cudaGraphLaunch(graphCache[patternId].graphExec, stream);
```

## Performance Notes

- **Graph Capture Overhead**: Capturing a graph has overhead (~1-10ms). Cache graphs for frequently used patterns.
- **Memory Usage**: Each graph stores execution state. Limit cached graphs based on available memory.
- **Batch Size**: CUDA graphs work best with fixed batch sizes. Create separate graphs for different batch sizes.

## Troubleshooting

### Issue: Outputs are incorrect for some patterns

**Cause**: Tensor addresses changed after graph capture

**Solution**: Ensure tensor addresses are set before capture and remain constant, or create separate graphs per pattern

### Issue: Out of memory errors

**Cause**: Too many cached graphs

**Solution**: Implement an LRU cache to limit the number of cached graphs

### Issue: Performance is worse with CUDA graphs

**Cause**: Too much overhead from graph capture or cache misses

**Solution**: Reduce the number of unique patterns or use regular enqueue for highly dynamic workloads

## References

- [CUDA Graph Best Practices Documentation](../../documents/cuda_graph_best_practices.md)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [CUDA Graphs Documentation](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)
