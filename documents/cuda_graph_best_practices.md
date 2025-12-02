# CUDA Graph Best Practices with TensorRT

## Overview

This document provides best practices for using CUDA graphs with TensorRT, particularly when serving models through inference servers like NVIDIA Triton. Improper CUDA graph usage can lead to inconsistent outputs and hard-to-debug issues.

## Issue #4651: Inconsistent Outputs with CUDA Graphs

### Problem Description

When serving TensorRT models with CUDA graphs enabled in Triton Server, alternating request patterns (e.g., `AAAAABBBBBAAAABBBB`) can produce incorrect outputs. Specifically, the first few requests in each pattern may return results from the previous pattern.

### Root Cause

CUDA graphs capture the **complete state** of GPU operations at the time of graph creation, including:
- Kernel launch parameters
- **Tensor memory addresses**
- Stream dependencies
- Kernel arguments

When a CUDA graph is captured, it records the memory addresses of all input and output tensors. If you reuse the same execution context with different tensor addresses without recapturing the graph, the graph will continue using the **stale addresses** from the original capture.

### Example of Incorrect Usage

```cpp
// INCORRECT: Reusing the same graph with different tensor addresses
IExecutionContext* context = engine->createExecutionContext();
cudaStream_t stream;
cudaStreamCreate(&stream);

// Capture graph for pattern A
void* inputA = allocateInput(patternA);
void* outputA = allocateOutput(patternA);
context->setTensorAddress("input", inputA);
context->setTensorAddress("output", outputA);

cudaGraph_t graph;
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
context->enqueueV3(stream);
cudaStreamEndCapture(stream, &graph);
cudaGraphExec_t graphExec;
cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);

// Later, trying to use the same graph with pattern B
void* inputB = allocateInput(patternB);  // Different address!
void* outputB = allocateOutput(patternB); // Different address!
context->setTensorAddress("input", inputB);   // This has NO effect on captured graph!
context->setTensorAddress("output", outputB); // This has NO effect on captured graph!

// BUG: This will still use inputA and outputA addresses!
cudaGraphLaunch(graphExec, stream);
```

## Best Practices

### 1. Use Separate CUDA Graphs for Different Input Patterns

Each unique combination of input shapes and tensor addresses should have its own CUDA graph.

```cpp
// CORRECT: Separate graphs for each pattern
struct GraphContext {
    cudaGraphExec_t graphExec;
    void* inputBuffer;
    void* outputBuffer;
    Dims inputShape;
};

std::map<std::string, GraphContext> graphCache;

void inferWithPattern(const std::string& patternId, const Dims& shape, void* inputData) {
    if (graphCache.find(patternId) == graphCache.end()) {
        // Create new graph for this pattern
        GraphContext ctx;
        ctx.inputShape = shape;
        ctx.inputBuffer = allocateBuffer(shape);
        ctx.outputBuffer = allocateOutputBuffer(shape);
        
        // Set addresses BEFORE capture
        context->setInputShape("input", shape);
        context->setTensorAddress("input", ctx.inputBuffer);
        context->setTensorAddress("output", ctx.outputBuffer);
        
        // Capture graph
        cudaGraph_t graph;
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        context->enqueueV3(stream);
        cudaStreamEndCapture(stream, &graph);
        cudaGraphInstantiate(&ctx.graphExec, graph, NULL, NULL, 0);
        
        graphCache[patternId] = ctx;
    }
    
    GraphContext& ctx = graphCache[patternId];
    
    // Copy input data to the buffer used during graph capture
    cudaMemcpyAsync(ctx.inputBuffer, inputData, getSize(shape), 
                    cudaMemcpyHostToDevice, stream);
    
    // Launch the graph (uses captured addresses)
    cudaGraphLaunch(ctx.graphExec, stream);
    
    // Copy output from the buffer used during graph capture
    cudaMemcpyAsync(outputData, ctx.outputBuffer, getOutputSize(shape),
                    cudaMemcpyDeviceToHost, stream);
}
```

### 2. Use Separate Execution Contexts for Different Patterns

For better isolation, create separate execution contexts for each pattern:

```cpp
// CORRECT: Separate contexts for each pattern
struct PatternContext {
    IExecutionContext* context;
    cudaGraphExec_t graphExec;
    void* inputBuffer;
    void* outputBuffer;
};

std::map<std::string, PatternContext> patternContexts;

PatternContext& getOrCreateContext(const std::string& patternId, const Dims& shape) {
    if (patternContexts.find(patternId) == patternContexts.end()) {
        PatternContext ctx;
        ctx.context = engine->createExecutionContext();
        ctx.inputBuffer = allocateBuffer(shape);
        ctx.outputBuffer = allocateOutputBuffer(shape);
        
        // Configure context
        ctx.context->setInputShape("input", shape);
        ctx.context->setTensorAddress("input", ctx.inputBuffer);
        ctx.context->setTensorAddress("output", ctx.outputBuffer);
        
        // Capture graph
        cudaGraph_t graph;
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        ctx.context->enqueueV3(stream);
        cudaStreamEndCapture(stream, &graph);
        cudaGraphInstantiate(&ctx.graphExec, graph, NULL, NULL, 0);
        
        patternContexts[patternId] = ctx;
    }
    return patternContexts[patternId];
}
```

### 3. Warm-up Before Graph Capture

Always perform a warm-up inference before capturing the graph to ensure all internal state is properly initialized:

```cpp
// CORRECT: Warm-up before capture
context->setTensorAddress("input", inputBuffer);
context->setTensorAddress("output", outputBuffer);

// Warm-up: Initialize cuBLAS, cuDNN, and other internal state
context->enqueueV3(stream);
cudaStreamSynchronize(stream);

// Now capture the graph
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
context->enqueueV3(stream);
cudaStreamEndCapture(stream, &graph);
```

### 4. Fixed Tensor Addresses During Graph Lifetime

Once a graph is captured, the tensor addresses must remain constant for the lifetime of that graph:

```cpp
// CORRECT: Allocate buffers once, reuse for graph lifetime
void* inputBuffer = allocateBuffer(maxBatchSize * inputSize);
void* outputBuffer = allocateBuffer(maxBatchSize * outputSize);

context->setTensorAddress("input", inputBuffer);
context->setTensorAddress("output", outputBuffer);

// Capture graph
captureGraph();

// For each inference, copy data to/from the fixed buffers
for (int i = 0; i < numInferences; i++) {
    cudaMemcpyAsync(inputBuffer, hostInput[i], inputSize, 
                    cudaMemcpyHostToDevice, stream);
    cudaGraphLaunch(graphExec, stream);
    cudaMemcpyAsync(hostOutput[i], outputBuffer, outputSize,
                    cudaMemcpyDeviceToHost, stream);
}
```

### 5. Graph Invalidation on Shape Changes

When input shapes change, you must recapture the graph:

```cpp
void infer(const Dims& inputShape, void* inputData) {
    if (currentShape != inputShape) {
        // Shape changed - need to recapture graph
        if (graphExec != nullptr) {
            cudaGraphExecDestroy(graphExec);
            graphExec = nullptr;
        }
        
        // Update shape
        context->setInputShape("input", inputShape);
        currentShape = inputShape;
        
        // Reallocate buffers if needed
        reallocateBuffers(inputShape);
        
        // Recapture graph
        captureGraph();
    }
    
    // Use the graph
    cudaMemcpyAsync(inputBuffer, inputData, getSize(inputShape),
                    cudaMemcpyHostToDevice, stream);
    cudaGraphLaunch(graphExec, stream);
}
```

## Integration with Triton Inference Server

When using TensorRT with CUDA graphs in Triton Server, follow these guidelines:

### 1. Model Configuration

Configure your model to use instance groups with appropriate settings:

```json
{
  "name": "my_tensorrt_model",
  "platform": "tensorrt_plan",
  "max_batch_size": 8,
  "instance_group": [
    {
      "count": 2,
      "kind": "KIND_GPU",
      "gpus": [0]
    }
  ],
  "optimization": {
    "cuda": {
      "graphs": true,
      "graph_spec": {
        "batch_size": [1, 2, 4, 8],
        "input": {
          "input_tensor": {
            "dim": ["batch_size", 224, 224, 3]
          }
        }
      }
    }
  }
}
```

### 2. Backend Implementation

In your Triton backend, maintain separate graphs per batch size:

```cpp
class TensorRTModel {
private:
    struct BatchContext {
        IExecutionContext* context;
        cudaGraphExec_t graphExec;
        std::map<std::string, void*> buffers;
    };
    
    std::map<int, BatchContext> batchContexts;
    
public:
    void Execute(int batchSize, const std::vector<Tensor>& inputs,
                 std::vector<Tensor>& outputs) {
        // Get or create context for this batch size
        BatchContext& ctx = getOrCreateBatchContext(batchSize);
        
        // Copy inputs to fixed buffers
        for (const auto& input : inputs) {
            cudaMemcpyAsync(ctx.buffers[input.name], input.data,
                          input.size, cudaMemcpyHostToDevice, stream);
        }
        
        // Launch graph
        cudaGraphLaunch(ctx.graphExec, stream);
        
        // Copy outputs from fixed buffers
        for (auto& output : outputs) {
            cudaMemcpyAsync(output.data, ctx.buffers[output.name],
                          output.size, cudaMemcpyDeviceToHost, stream);
        }
    }
};
```

## Performance Considerations

### Memory Usage

Each CUDA graph requires:
- Fixed input/output buffers
- Graph metadata (typically small, <1MB)
- Execution context state

**Recommendation**: Limit the number of cached graphs based on available GPU memory.

### Graph Cache Management

Implement an LRU cache for graphs to balance memory usage and performance:

```cpp
class GraphCache {
private:
    struct CacheEntry {
        cudaGraphExec_t graphExec;
        void* buffers;
        std::chrono::time_point<std::chrono::steady_clock> lastUsed;
    };
    
    std::map<std::string, CacheEntry> cache;
    size_t maxCacheSize = 10;
    
public:
    void evictLRU() {
        if (cache.size() >= maxCacheSize) {
            auto oldest = std::min_element(cache.begin(), cache.end(),
                [](const auto& a, const auto& b) {
                    return a.second.lastUsed < b.second.lastUsed;
                });
            cudaGraphExecDestroy(oldest->second.graphExec);
            freeBuffers(oldest->second.buffers);
            cache.erase(oldest);
        }
    }
};
```

## Debugging Tips

### 1. Enable TensorRT Logging

```cpp
Logger logger(ILogger::Severity::kVERBOSE);
IRuntime* runtime = createInferRuntime(logger);
```

### 2. Verify Tensor Addresses

Before and after graph capture, log tensor addresses:

```cpp
void* addr = context->getTensorAddress("input");
std::cout << "Input tensor address: " << addr << std::endl;
```

### 3. Compare Graph vs Non-Graph Results

Run the same inference with and without CUDA graphs to verify correctness:

```cpp
// Without graph
context->enqueueV3(stream);
cudaStreamSynchronize(stream);
std::vector<float> outputNoGraph = copyOutput();

// With graph
cudaGraphLaunch(graphExec, stream);
cudaStreamSynchronize(stream);
std::vector<float> outputWithGraph = copyOutput();

// Compare
assert(outputNoGraph == outputWithGraph);
```

### 4. Use CUDA Graph Debugging Tools

```bash
# Enable CUDA graph debugging
export CUDA_LAUNCH_BLOCKING=1
export CUDA_DEVICE_MAX_CONNECTIONS=1

# Run with cuda-memcheck
cuda-memcheck --tool memcheck ./your_app
```

## Summary

**Key Takeaways:**

1. ✅ **One graph per input pattern** - Different shapes/addresses need different graphs
2. ✅ **Fixed tensor addresses** - Addresses must not change after graph capture
3. ✅ **Warm-up before capture** - Initialize internal state before capturing
4. ✅ **Separate contexts** - Use different execution contexts for better isolation
5. ✅ **Proper memory management** - Copy data to/from fixed buffers
6. ✅ **Graph invalidation** - Recapture when shapes change

**Common Pitfalls:**

1. ❌ Reusing the same graph with different tensor addresses
2. ❌ Calling `setTensorAddress()` after graph capture
3. ❌ Not warming up before graph capture
4. ❌ Changing input shapes without recapturing the graph
5. ❌ Using dynamic memory allocation within graph execution

## References

- [TensorRT Developer Guide - CUDA Graphs](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [CUDA Programming Guide - CUDA Graphs](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)
- [TensorRT BERT Demo with CUDA Graphs](../demo/BERT/README.md)
- [GitHub Issue #4651](https://github.com/NVIDIA/TensorRT/issues/4651)
- [Triton Issue #8550](https://github.com/triton-inference-server/server/issues/8550)
