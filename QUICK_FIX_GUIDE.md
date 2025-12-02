# Quick Fix Guide for Issue #4651

## TL;DR

**Problem:** CUDA graphs capture tensor addresses. Reusing the same graph with different addresses causes incorrect outputs.

**Solution:** Create separate CUDA graphs for each unique input pattern.

## Quick Fix for Triton Users

### Before (Incorrect - Causes Bug)

```cpp
// Single graph for all patterns - WRONG!
cudaGraphExec_t graph;
bool graphCaptured = false;

void infer(void* input, void* output) {
    context->setTensorAddress("input", input);
    context->setTensorAddress("output", output);
    
    if (!graphCaptured) {
        // Capture once
        captureGraph(&graph);
        graphCaptured = true;
    }
    
    // BUG: Uses addresses from first capture!
    cudaGraphLaunch(graph, stream);
}
```

### After (Correct - Fixes Bug)

```cpp
// Separate graph per pattern - CORRECT!
std::map<std::string, GraphContext> graphs;

void infer(const std::string& patternId, void* input, void* output) {
    if (graphs.find(patternId) == graphs.end()) {
        // Create new graph for this pattern
        GraphContext ctx;
        ctx.inputBuffer = allocateBuffer();
        ctx.outputBuffer = allocateBuffer();
        
        context->setTensorAddress("input", ctx.inputBuffer);
        context->setTensorAddress("output", ctx.outputBuffer);
        captureGraph(&ctx.graph);
        
        graphs[patternId] = ctx;
    }
    
    GraphContext& ctx = graphs[patternId];
    
    // Copy to fixed buffers
    cudaMemcpy(ctx.inputBuffer, input, size, cudaMemcpyHostToDevice);
    
    // Launch graph with correct addresses
    cudaGraphLaunch(ctx.graph, stream);
    
    // Copy from fixed buffers
    cudaMemcpy(output, ctx.outputBuffer, size, cudaMemcpyDeviceToHost);
}
```

## Pattern ID Examples

Choose pattern IDs based on what makes your inputs unique:

```cpp
// By batch size
std::string patternId = "batch_" + std::to_string(batchSize);

// By input shape
std::string patternId = "shape_" + shapeToString(inputShape);

// By request type
std::string patternId = requestType; // "A" or "B"

// Combined
std::string patternId = requestType + "_batch_" + std::to_string(batchSize);
```

## Using the Provided Tools

### Option 1: Use CudaGraphManager (Recommended)

```cpp
#include "samples/cuda_graph_multi_pattern/cuda_graph_manager.h"

CudaGraphManager manager(engine);

// Execute with pattern ID
manager.execute(patternId, inputShapes, inputData, outputData, stream);
```

### Option 2: Use Validation Tools

```cpp
#include "NvInferRuntimeChecks.h"

CudaGraphValidator validator(context);

// Before capture
validator.captureAddresses();
captureGraph();
validator.markGraphCaptured();

// Before launch
if (!validator.validateAddresses()) {
    // Addresses changed - need new graph!
}
```

## Checklist

- [ ] Identify what makes your input patterns unique (batch size, shape, type)
- [ ] Create a pattern ID for each unique combination
- [ ] Maintain separate CUDA graphs per pattern ID
- [ ] Allocate fixed buffers for each graph
- [ ] Copy data to/from fixed buffers before/after graph launch
- [ ] Test with alternating patterns (AAAAABBBBBAAAABBBB)

## Files to Review

1. **Documentation:** `documents/cuda_graph_best_practices.md`
2. **Example Code:** `samples/cuda_graph_multi_pattern/`
3. **Validation Tools:** `include/NvInferRuntimeChecks.h`
4. **Full Summary:** `ISSUE_4651_FIX_SUMMARY.md`

## Testing Your Fix

```bash
# Run the test
cd samples/cuda_graph_multi_pattern
python3 test_alternating_patterns.py

# Expected: All tests pass with correct outputs
```

## Common Mistakes to Avoid

❌ Calling `setTensorAddress()` after graph capture  
❌ Reusing same graph with different buffer addresses  
❌ Not warming up before graph capture  
❌ Changing input shapes without recapturing graph  

✅ Create separate graphs per pattern  
✅ Set addresses BEFORE capture  
✅ Keep addresses fixed per graph  
✅ Copy data to/from fixed buffers  

## Need Help?

- Read: `documents/cuda_graph_best_practices.md`
- Example: `samples/cuda_graph_multi_pattern/`
- Issues: https://github.com/NVIDIA/TensorRT/issues/4651
