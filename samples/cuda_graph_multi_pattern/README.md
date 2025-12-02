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
- `test_alternating_patterns.py` - Python test demonstrating the issue and fix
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

### Incorrect Approach (Causes Bug)

```cpp
// BUG: Reusing same graph with different addresses
cudaGraph_t graph;
captureGraph(context, stream, &graph);

// Pattern A
setTensorAddress(context, "input", bufferA);
cudaGraphLaunch(graph, stream);  // OK

// Pattern B
setTensorAddress(context, "input", bufferB);  // Has no effect!
cudaGraphLaunch(graph, stream);  // BUG: Still uses bufferA!
```

### Correct Approach (Multiple Graphs)

```cpp
// CORRECT: Separate graph for each pattern
std::map<std::string, cudaGraphExec_t> graphs;

// Pattern A
if (graphs.find("A") == graphs.end()) {
    setTensorAddress(context, "input", bufferA);
    graphs["A"] = captureGraph(context, stream);
}
cudaGraphLaunch(graphs["A"], stream);  // Uses bufferA

// Pattern B
if (graphs.find("B") == graphs.end()) {
    setTensorAddress(context, "input", bufferB);
    graphs["B"] = captureGraph(context, stream);
}
cudaGraphLaunch(graphs["B"], stream);  // Uses bufferB
```

## Performance Considerations

- Each CUDA graph requires fixed input/output buffers
- Memory usage scales with the number of unique patterns
- Graph capture has a one-time overhead
- Graph execution is faster than regular enqueue

## Related Documentation

- [CUDA Graph Best Practices](../../documents/cuda_graph_best_practices.md)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [CUDA Programming Guide - CUDA Graphs](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)
