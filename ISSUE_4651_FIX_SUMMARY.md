# Fix Summary for GitHub Issue #4651

## Issue Description

**Title:** Tritonserver serving Tensorrt model with cuda graph results in weird unconsistent outputs

**Problem:** When sending requests sequentially to TritonServer in the `AAAAABBBBBAAAABBBB` pattern, the first few requests in each round return results from the previous round, producing incorrect outputs.

**Root Cause:** CUDA graphs capture tensor memory addresses at creation time. When the same execution context is reused for different input patterns (A vs B) without proper state management, the CUDA graph continues using stale tensor addresses from the original capture, causing incorrect results.

## Solution Overview

The fix provides:

1. **Comprehensive Documentation** - Explains the root cause and best practices
2. **Example Code** - Demonstrates correct and incorrect implementations
3. **Validation Tools** - Runtime checks to detect improper usage
4. **Test Cases** - Verifies the solution works correctly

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

### 2. Example Code

**Directory:** `samples/cuda_graph_multi_pattern/`

Files:
- `README.md` - Sample documentation
- `cuda_graph_manager.h` - Header for managing multiple CUDA graphs
- `cuda_graph_manager.cpp` - Implementation with correct pattern
- `main.cpp` - C++ example demonstrating correct and incorrect usage
- `test_alternating_patterns.py` - Python test script
- `CMakeLists.txt` - Build configuration

**Key Classes:**

- `CudaGraphManager` - **CORRECT** implementation
  - Maintains separate CUDA graph per input pattern
  - Uses pattern-based caching
  - Implements LRU eviction
  
- `IncorrectCudaGraphUsage` - **INCORRECT** implementation (for comparison)
  - Demonstrates the bug that causes Issue #4651
  - Shows what NOT to do

### 3. Validation Tools

**File:** `include/NvInferRuntimeChecks.h`

Provides runtime validation:
- `CudaGraphValidator` - Detects tensor address changes after graph capture
- `CudaGraphCaptureGuard` - RAII wrapper with built-in validation
- Warns when graphs may produce incorrect results

### 4. Test Cases

**File:** `samples/cuda_graph_multi_pattern/test_alternating_patterns.py`

Python test that:
- Reproduces the Issue #4651 bug
- Demonstrates the correct solution
- Tests alternating patterns (AAAAABBBBBAAAABBBB)
- Validates outputs are correct

## Technical Solution

### Problem Pattern (Causes Bug)

```cpp
// INCORRECT: Reusing same graph with different addresses
cudaGraphExec_t graph = captureGraph(context);
for (auto pattern : patterns) {
    context->setTensorAddress("input", pattern.input);  // No effect!
    cudaGraphLaunch(graph, stream);  // Uses old addresses!
}
```

### Solution Pattern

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

## Key Principles

1. **One Graph Per Pattern** - Each unique input shape/pattern needs its own CUDA graph
2. **Fixed Tensor Addresses** - Addresses must remain constant after graph capture
3. **Warm-up Before Capture** - Execute once to initialize internal state (cuBLAS, cuDNN)
4. **Separate Contexts** - Use different execution contexts for better isolation
5. **Graph Invalidation** - Recapture graphs when input shapes change

## Integration with Triton Server

For Triton Server users:

1. **Configure per-batch graphs** in model configuration:
```json
{
  "optimization": {
    "cuda": {
      "graphs": true,
      "graph_spec": {
        "batch_size": [1, 2, 4, 8]
      }
    }
  }
}
```

2. **Implement pattern-based caching** in backend:
   - Maintain separate graphs for each batch size
   - Use fixed buffers per graph
   - Copy data to/from fixed buffers

3. **Monitor memory usage**:
   - Each graph requires fixed input/output buffers
   - Implement LRU cache if needed

## Testing

### Build and Run C++ Example

```bash
cd samples/cuda_graph_multi_pattern
mkdir build && cd build
cmake .. -DTRT_LIB_DIR=/path/to/tensorrt
make -j$(nproc)
./cuda_graph_example /path/to/engine.trt
```

### Run Python Test

```bash
cd samples/cuda_graph_multi_pattern
python3 test_alternating_patterns.py --engine /path/to/engine.trt
```

### Expected Output

The test will:
1. Demonstrate the INCORRECT implementation (shows the bug)
2. Demonstrate the CORRECT implementation (shows the fix)
3. Validate that outputs are correct for each pattern
4. Show performance benefits of CUDA graphs

## Performance Impact

**Benefits:**
- CUDA graphs reduce kernel launch overhead by ~10-50%
- Particularly beneficial for small batch sizes
- Consistent latency improvements

**Costs:**
- Memory: Each graph requires fixed buffers
- One-time graph capture overhead
- Cache management overhead

**Recommendations:**
- Use graphs for frequently-used patterns
- Implement LRU cache for production
- Monitor GPU memory usage

## Verification

To verify the fix works:

1. **Run the test script** with alternating patterns
2. **Check outputs** - All requests should return correct results
3. **Monitor memory** - Should see separate allocations per pattern
4. **Profile performance** - Should see reduced kernel launch overhead

## Related Issues

- [GitHub Issue #4651](https://github.com/NVIDIA/TensorRT/issues/4651)
- [Triton Issue #8550](https://github.com/triton-inference-server/server/issues/8550)

## References

- [TensorRT Developer Guide - CUDA Graphs](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [CUDA Programming Guide - CUDA Graphs](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)
- [TensorRT BERT Demo](demo/BERT/README.md) - Shows correct CUDA graph usage
- [documents/cuda_graph_best_practices.md](documents/cuda_graph_best_practices.md) - Complete guide

## Migration Guide

For existing code using CUDA graphs incorrectly:

### Step 1: Identify the Problem

Look for code that:
- Captures a graph once
- Reuses it with different tensor addresses
- Changes input shapes without recapturing

### Step 2: Implement Pattern-Based Caching

```cpp
// Before (incorrect)
cudaGraphExec_t mGraph;
bool mGraphCaptured = false;

// After (correct)
std::map<PatternKey, cudaGraphExec_t> mGraphs;
```

### Step 3: Update Execution Logic

```cpp
// Before (incorrect)
if (!mGraphCaptured) {
    captureGraph();
    mGraphCaptured = true;
}
cudaGraphLaunch(mGraph, stream);

// After (correct)
PatternKey key = getPatternKey(shapes);
if (!mGraphs.count(key)) {
    mGraphs[key] = captureGraph(key);
}
cudaGraphLaunch(mGraphs[key], stream);
```

### Step 4: Add Validation

```cpp
#include <NvInferRuntimeChecks.h>

utils::CudaGraphValidator validator(context, engine);
validator.recordTensorAddresses();
// ... capture graph ...
if (!validator.checkTensorAddresses()) {
    // Handle error
}
```

### Step 5: Test Thoroughly

- Test with alternating patterns
- Verify outputs are correct
- Monitor memory usage
- Profile performance

## Support

For questions or issues:

1. Review [documents/cuda_graph_best_practices.md](documents/cuda_graph_best_practices.md)
2. Check the example code in `samples/cuda_graph_multi_pattern/`
3. Run the validation tools to detect issues
4. File a GitHub issue with reproduction steps

## Conclusion

This fix addresses GitHub Issue #4651 by:

1. **Identifying the root cause** - CUDA graphs capture tensor addresses
2. **Providing a solution** - Separate graphs per input pattern
3. **Offering tools** - Validation and example code
4. **Documenting best practices** - Comprehensive guide

The solution ensures consistent, correct outputs when using CUDA graphs with TensorRT, particularly in inference server environments like Triton.
