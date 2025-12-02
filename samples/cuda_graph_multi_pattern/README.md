# CUDA Graph Multi-Pattern Sample

## Description

This sample demonstrates the correct way to use CUDA graphs with TensorRT when handling multiple input patterns. It addresses the issue described in [GitHub Issue #4651](https://github.com/NVIDIA/TensorRT/issues/4651) where alternating request patterns can produce incorrect outputs.

## Problem

When serving TensorRT models with CUDA graphs, alternating between different input patterns (e.g., `AAAAABBBBBAAAABBBB`) can cause the first few requests in each pattern to return results from the previous pattern. This occurs because CUDA graphs capture tensor memory addresses at creation time, and reusing the same graph with different addresses leads to stale data.

## Solution

This sample demonstrates two approaches:

1. **Separate Graphs Per Pattern**: Maintain a cache of CUDA graphs, one for each unique input pattern
2. **Separate Execution Contexts**: Use different execution contexts for better isolation

## Files

- `cuda_graph_manager.h` - C++ header for managing multiple CUDA graphs
- `cuda_graph_manager.cpp` - C++ implementation
- `test_alternating_patterns.py` - Python test demonstrating the issue and solution
- `CMakeLists.txt` - Build configuration

## Building

```bash
cd samples/cuda_graph_multi_pattern
mkdir build && cd build
cmake ..
make -j$(nproc)
```

## Running

### C++ Example

```bash
./cuda_graph_multi_pattern <engine_file>
```

### Python Example

```bash
python3 test_alternating_patterns.py --engine <engine_file>
```

## Expected Output

The sample will:
1. Create a TensorRT engine with dynamic shapes
2. Run inference with alternating patterns (A and B)
3. Verify that outputs are correct for each pattern
4. Demonstrate both incorrect (single graph) and correct (multiple graphs) approaches

## Key Concepts

### Incorrect Approach (Causes Issue #4651)

```cpp
// WRONG: Reusing same graph with different addresses
cudaGraphExec_t graph = captureGraph(contextA);
for (auto pattern : patterns) {
    context->setTensorAddress("input", pattern.input);  // No effect!
    cudaGraphLaunch(graph, stream);  // Uses old addresses!
}
```

### Correct Approach

```cpp
// CORRECT: Separate graph per pattern
std::map<PatternID, cudaGraphExec_t> graphs;
for (auto pattern : patterns) {
    if (!graphs.count(pattern.id)) {
        context->setTensorAddress("input", pattern.input);
        graphs[pattern.id] = captureGraph(context);
    }
    cudaGraphLaunch(graphs[pattern.id], stream);
}
```

## Performance Notes

- Each CUDA graph requires fixed input/output buffers
- Memory usage scales with the number of unique patterns
- Consider implementing an LRU cache for production use
- Graph capture has one-time overhead but provides significant speedup for repeated patterns

## References

- [CUDA Graph Best Practices Documentation](../../documents/cuda_graph_best_practices.md)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [CUDA Programming Guide - CUDA Graphs](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)
