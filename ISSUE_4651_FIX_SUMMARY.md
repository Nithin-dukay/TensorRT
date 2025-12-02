# Fix Summary for GitHub Issue #4651

## Issue Description

**Title:** Tritonserver serving Tensorrt model with cuda graph results in weird unconsistent outputs

**Problem:** When sending requests sequentially to TritonServer in the `AAAAABBBBBAAAABBBB` pattern, the first few requests in each round (A or B) return results from the previous round (B or A), which is incorrect for the current input.

**Root Cause:** CUDA graphs capture tensor memory addresses at the time of graph creation. When the same execution context is reused with different tensor addresses without recapturing the graph, the graph continues to use the stale addresses from the original capture.

## Solution Overview

This fix provides:

1. **Comprehensive Documentation** - Best practices guide for CUDA graph usage with TensorRT
2. **Example Code** - Demonstrates both incorrect and correct implementations
3. **Validation Tools** - Runtime checks to detect improper CUDA graph usage
4. **Test Cases** - Reproduces and validates the fix for the issue

## Files Added/Modified

### 1. Documentation

**File:** `documents/cuda_graph_best_practices.md`

Comprehensive guide covering:
- Root cause analysis of Issue #4651
- Correct vs incorrect CUDA graph usage patterns
- Best practices for multiple input patterns
- Integration with Triton Inference Server
- Performance considerations
- Debugging tips

### 2. Sample Code

**Directory:** `samples/cuda_graph_multi_pattern/`

Files:
- `README.md` - Sample documentation
- `cuda_graph_manager.h` - Header for managing multiple CUDA graphs
- `cuda_graph_manager.cpp` - Implementation with correct pattern
- `example_main.cpp` - C++ example demonstrating the issue and fix
- `test_alternating_patterns.py` - Python test script
- `CMakeLists.txt` - Build configuration

**Key Classes:**

1. **`CudaGraphManager`** (Correct Implementation)
   - Maintains separate CUDA graphs for each unique input pattern
   - Implements LRU cache for graph management
   - Ensures fixed tensor addresses per graph

2. **`IncorrectCudaGraphUsage`** (Demonstrates the Bug)
   - Shows what NOT to do
   - Reuses same graph with different addresses
   - Helps users understand the problem

### 3. Validation Tools

**File:** `include/NvInferRuntimeChecks.h`

Provides:
- **`CudaGraphValidator`** - Validates tensor addresses haven't changed after graph capture
- **`CudaGraphCaptureGuard`** - RAII helper for safe graph capture with validation
- **Helper functions** - Validate context state before graph capture

**Usage Example:**

```cpp
#include "NvInferRuntimeChecks.h"

using namespace nvinfer1::utils;

// Create validator
CudaGraphValidator validator(context);

// Set tensor addresses
context->setTensorAddress("input", inputBuffer);
context->setTensorAddress("output", outputBuffer);

// Capture addresses before graph capture
validator.captureAddresses();

// Capture CUDA graph
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
context->enqueueV3(stream);
cudaStreamEndCapture(stream, &graph);

// Mark graph as captured
validator.markGraphCaptured();

// Later, before launching graph
if (!validator.validateAddresses()) {
    // ERROR: Addresses have changed! Need to recapture graph
    std::cerr << "Tensor addresses changed - graph needs recapture!" << std::endl;
}
```

## Key Concepts

### The Problem (Incorrect Usage)

```cpp
// INCORRECT: Reusing same graph with different addresses
IExecutionContext* context = engine->createExecutionContext();
cudaGraphExec_t graphExec;

// Capture graph with pattern A
context->setTensorAddress("input", bufferA);
captureGraph(&graphExec);

// Later, try to use with pattern B
context->setTensorAddress("input", bufferB);  // Has NO effect on captured graph!
cudaGraphLaunch(graphExec, stream);  // BUG: Still uses bufferA!
```

### The Solution (Correct Usage)

```cpp
// CORRECT: Separate graph for each pattern
std::map<std::string, cudaGraphExec_t> graphs;

// Pattern A
if (graphs.find("A") == graphs.end()) {
    context->setTensorAddress("input", bufferA);
    graphs["A"] = captureGraph();
}
cudaGraphLaunch(graphs["A"], stream);  // Uses bufferA

// Pattern B
if (graphs.find("B") == graphs.end()) {
    context->setTensorAddress("input", bufferB);
    graphs["B"] = captureGraph();
}
cudaGraphLaunch(graphs["B"], stream);  // Uses bufferB
```

## Testing

### Running the Tests

**C++ Example:**
```bash
cd samples/cuda_graph_multi_pattern
mkdir build && cd build
cmake .. -DTRT_LIB_DIR=/path/to/tensorrt
make -j$(nproc)
./cuda_graph_multi_pattern_example
```

**Python Test:**
```bash
cd samples/cuda_graph_multi_pattern
python3 test_alternating_patterns.py
```

### Expected Output

The tests demonstrate:
1. **Incorrect usage** - Shows how the bug manifests with alternating patterns
2. **Correct usage** - Shows all requests return correct results
3. **Validation** - Demonstrates runtime checks detecting the issue

## Integration with Triton Server

For Triton Server users experiencing this issue:

1. **Backend Implementation:** Modify your TensorRT backend to use `CudaGraphManager` or implement similar pattern-based graph caching

2. **Model Configuration:** Configure appropriate batch sizes and input shapes in your model config

3. **Instance Management:** Consider using separate model instances for different input patterns if memory allows

## Performance Impact

- **Memory:** Each cached graph requires fixed input/output buffers
- **Latency:** Graph capture has one-time overhead; execution is faster than regular enqueue
- **Throughput:** Proper graph management improves overall throughput by avoiding incorrect results

## Recommendations

1. ✅ **Use separate CUDA graphs for each unique input pattern**
2. ✅ **Set tensor addresses BEFORE graph capture and keep them fixed**
3. ✅ **Warm up the context before capturing the graph**
4. ✅ **Use validation tools during development to catch issues early**
5. ✅ **Implement LRU cache for graph management to control memory usage**

## Related Issues

- [GitHub Issue #4651](https://github.com/NVIDIA/TensorRT/issues/4651)
- [Triton Issue #8550](https://github.com/triton-inference-server/server/issues/8550)

## References

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [CUDA Programming Guide - CUDA Graphs](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)
- [TensorRT BERT Demo with CUDA Graphs](demo/BERT/README.md)

## Contact

For questions or issues related to this fix:
- File an issue on the [TensorRT GitHub repository](https://github.com/NVIDIA/TensorRT/issues)
- Refer to the [CUDA Graph Best Practices](documents/cuda_graph_best_practices.md) documentation
