# CUDA Graph Best Practices for TensorRT

## Overview

This document provides best practices for using CUDA graphs with TensorRT, particularly when serving models through inference servers like NVIDIA Triton. Improper CUDA graph usage can lead to inconsistent outputs and hard-to-debug issues.

## Issue #4651: Inconsistent Outputs with CUDA Graphs

### Problem Description

When serving TensorRT models with CUDA graphs enabled in Triton Server, sending requests in alternating patterns (e.g., `AAAAABBBBBAAAABBBB`) can result in the first few requests of each pattern returning results from the previous pattern. This occurs due to improper state management in CUDA graph capture and replay.

### Root Cause

CUDA graphs capture the **complete state** of GPU operations at the time of capture, including:
- Kernel launch parameters
- **Memory addresses** (tensor pointers)
- Stream dependencies
- Synchronization points

When a CUDA graph is captured:
1. All tensor addresses are recorded in the graph
2. The graph becomes a "frozen" sequence of operations
3. Replaying the graph uses the **captured addresses**, not current addresses

**The Problem:** If you reuse the same execution context for different input patterns without proper management:
- Pattern A captures a graph with tensor addresses pointing to A's buffers
- Pattern B tries to use the same context, but the graph still points to A's buffers
- Result: Pattern B gets Pattern A's outputs (stale data)

## Best Practices

### 1. Separate CUDA Graphs Per Input Pattern

**Rule:** Each unique input shape or pattern must have its own CUDA graph.

```cpp
// WRONG: Single graph for all patterns
cudaGraph_t graph;
cudaGraphExec_t graphExec;

// Capture once
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
context->enqueueV3(stream);
cudaStreamEndCapture(stream, &graph);
cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);

// Use for both patterns - WILL FAIL!
cudaGraphLaunch(graphExec, stream);  // Pattern A
cudaGraphLaunch(graphExec, stream);  // Pattern B - uses Pattern A's addresses!
```

```cpp
// CORRECT: Separate graphs per pattern
std::map<std::string, cudaGraphExec_t> graphCache;

cudaGraphExec_t getOrCreateGraph(const std::string& patternKey, 
                                  IExecutionContext* context,
                                  cudaStream_t stream) {
    if (graphCache.find(patternKey) == graphCache.end()) {
        // Set tensor addresses for this pattern
        for (int i = 0; i < engine->getNbIOTensors(); i++) {
            auto name = engine->getIOTensorName(i);
            context->setTensorAddress(name, buffers[patternKey][i]);
        }
        
        // Warm up
        context->enqueueV3(stream);
        cudaStreamSynchronize(stream);
        
        // Capture graph
        cudaGraph_t graph;
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        context->enqueueV3(stream);
        cudaStreamEndCapture(stream, &graph);
        
        cudaGraphExec_t graphExec;
        cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);
        graphCache[patternKey] = graphExec;
    }
    
    return graphCache[patternKey];
}
```

### 2. Set Tensor Addresses Before Graph Capture

**Rule:** Always set all tensor addresses before capturing a CUDA graph, and ensure they remain constant during graph execution.

```cpp
// Set addresses BEFORE capture
for (int i = 0; i < engine->getNbIOTensors(); i++) {
    auto name = engine->getIOTensorName(i);
    context->setTensorAddress(name, deviceBuffers[i]);
}

// Warm up (important for cuBLAS/cuDNN initialization)
context->enqueueV3(stream);
cudaStreamSynchronize(stream);

// Now capture
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
context->enqueueV3(stream);
cudaStreamEndCapture(stream, &graph);
```

### 3. Use Separate Execution Contexts for Different Patterns

**Alternative Approach:** Instead of managing multiple graphs, use separate execution contexts.

```cpp
// Create separate contexts for different patterns
std::map<std::string, IExecutionContext*> contextCache;

IExecutionContext* getContextForPattern(const std::string& patternKey) {
    if (contextCache.find(patternKey) == contextCache.end()) {
        contextCache[patternKey] = engine->createExecutionContext();
    }
    return contextCache[patternKey];
}

// Each context can have its own CUDA graph
auto context = getContextForPattern("pattern_A");
// ... capture and use graph for pattern A

auto context2 = getContextForPattern("pattern_B");
// ... capture and use graph for pattern B
```

### 4. Handle Dynamic Shapes Correctly

For models with dynamic shapes, the pattern key should include shape information:

```cpp
std::string getPatternKey(const std::vector<int>& inputShape) {
    std::stringstream ss;
    ss << "batch_" << inputShape[0] << "_seq_" << inputShape[1];
    return ss.str();
}

// Use shape-specific graphs
auto patternKey = getPatternKey({batchSize, seqLength});
auto graphExec = getOrCreateGraph(patternKey, context, stream);
cudaGraphLaunch(graphExec, stream);
```

### 5. Invalidate Graphs When Necessary

**Rule:** Invalidate and recapture graphs when:
- Input shapes change
- Tensor addresses change
- Optimization profile changes

```cpp
void invalidateGraph(const std::string& patternKey) {
    if (graphCache.find(patternKey) != graphCache.end()) {
        cudaGraphExecDestroy(graphCache[patternKey]);
        graphCache.erase(patternKey);
    }
}

// When input shape changes
if (currentShape != previousShape) {
    invalidateGraph(previousPatternKey);
}
```

## Python Implementation

```python
class CudaGraphManager:
    def __init__(self, engine, context):
        self.engine = engine
        self.context = context
        self.graph_cache = {}
        self.stream = cuda.Stream()
    
    def get_pattern_key(self, input_shapes):
        """Generate unique key for input pattern"""
        return "_".join([f"{k}_{tuple(v)}" for k, v in input_shapes.items()])
    
    def get_or_create_graph(self, pattern_key, feed_dict):
        """Get existing graph or create new one for pattern"""
        if pattern_key not in self.graph_cache:
            # Set tensor addresses
            for name, tensor in feed_dict.items():
                self.context.set_tensor_address(name, tensor.data_ptr())
            
            # Warm up
            self.context.execute_async_v3(self.stream.handle)
            self.stream.synchronize()
            
            # Capture graph
            cudart.cudaStreamBeginCapture(
                self.stream.handle, 
                cudart.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal
            )
            self.context.execute_async_v3(self.stream.handle)
            graph = cudart.cudaStreamEndCapture(self.stream.handle)
            graph_exec = cudart.cudaGraphInstantiate(graph, 0)
            
            self.graph_cache[pattern_key] = graph_exec
        
        return self.graph_cache[pattern_key]
    
    def infer(self, feed_dict):
        """Run inference with CUDA graph"""
        # Copy input data
        for name, tensor in feed_dict.items():
            # Assuming tensors are already on device
            pass
        
        # Get pattern-specific graph
        input_shapes = {name: tensor.shape for name, tensor in feed_dict.items()}
        pattern_key = self.get_pattern_key(input_shapes)
        graph_exec = self.get_or_create_graph(pattern_key, feed_dict)
        
        # Launch graph
        cudart.cudaGraphLaunch(graph_exec, self.stream.handle)
        self.stream.synchronize()
```

## Triton Server Integration

When integrating with Triton Server, ensure:

1. **Model Configuration:** Set appropriate instance groups and dynamic batching settings
2. **State Management:** Use Triton's model instance state to maintain separate graphs
3. **Memory Management:** Pre-allocate buffers for common input patterns

```python
# In Triton model.py
class TritonPythonModel:
    def initialize(self, args):
        self.graph_manager = CudaGraphManager(self.engine, self.context)
        self.buffer_pool = {}  # Pre-allocated buffers
    
    def execute(self, requests):
        responses = []
        for request in requests:
            # Get input tensors
            input_tensors = self.get_input_tensors(request)
            
            # Use graph manager for inference
            outputs = self.graph_manager.infer(input_tensors)
            
            responses.append(self.create_response(outputs))
        
        return responses
```

## Common Pitfalls

### ❌ Pitfall 1: Reusing Same Graph for Different Shapes
```cpp
// WRONG
cudaGraphLaunch(graphExec, stream);  // batch=1
cudaGraphLaunch(graphExec, stream);  // batch=4 - WRONG!
```

### ❌ Pitfall 2: Changing Tensor Addresses After Capture
```cpp
// WRONG
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
context->enqueueV3(stream);
cudaStreamEndCapture(stream, &graph);

// Later...
context->setTensorAddress("input", newBuffer);  // TOO LATE!
cudaGraphLaunch(graphExec, stream);  // Uses old address
```

### ❌ Pitfall 3: Not Warming Up Before Capture
```cpp
// WRONG - cuBLAS/cuDNN not initialized
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
context->enqueueV3(stream);  // First call initializes libraries
cudaStreamEndCapture(stream, &graph);  // Graph includes initialization
```

## Performance Considerations

1. **Graph Cache Size:** Limit the number of cached graphs to avoid memory issues
2. **Warm-up:** Always warm up before capturing to exclude initialization overhead
3. **Stream Synchronization:** Minimize synchronization points for better performance
4. **Memory Pooling:** Reuse buffers across requests with the same pattern

## Debugging Tips

1. **Enable Verbose Logging:** Set TensorRT logger to VERBOSE to see graph capture details
2. **Validate Outputs:** Compare graph outputs with non-graph execution
3. **Check Addresses:** Log tensor addresses before and after graph capture
4. **Use CUDA Error Checking:** Wrap all CUDA calls with error checking macros

```cpp
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                    __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)
```

## References

- [TensorRT Developer Guide - CUDA Graphs](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [CUDA Programming Guide - CUDA Graphs](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)
- [TensorRT BERT Demo with CUDA Graphs](../demo/BERT/README.md)
- [GitHub Issue #4651](https://github.com/NVIDIA/TensorRT/issues/4651)

## Summary

**Key Takeaways:**
1. ✅ Use separate CUDA graphs for each unique input pattern
2. ✅ Set tensor addresses before graph capture and keep them constant
3. ✅ Warm up the context before capturing graphs
4. ✅ Implement proper graph caching and invalidation
5. ✅ Consider using separate execution contexts for complex scenarios

Following these best practices will ensure consistent and correct outputs when using CUDA graphs with TensorRT in production environments.
