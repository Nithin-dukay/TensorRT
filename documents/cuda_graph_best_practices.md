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
        
        // Warm up (important for CUDA graph capture)
        ctx.context->enqueueV3(stream);
        cudaStreamSynchronize(stream);
        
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

### 3. Fixed Buffer Addresses with Data Copying

Keep tensor addresses constant and copy data to/from these fixed buffers:

```cpp
// CORRECT: Fixed addresses with data copying
class CudaGraphInference {
private:
    IExecutionContext* context;
    cudaGraphExec_t graphExec;
    void* d_input;   // Fixed device buffer
    void* d_output;  // Fixed device buffer
    cudaStream_t stream;
    
public:
    void initialize(ICudaEngine* engine, const Dims& shape) {
        context = engine->createExecutionContext();
        cudaStreamCreate(&stream);
        
        // Allocate fixed buffers
        size_t inputSize = getBufferSize(shape);
        size_t outputSize = getOutputBufferSize(shape);
        cudaMalloc(&d_input, inputSize);
        cudaMalloc(&d_output, outputSize);
        
        // Set fixed addresses
        context->setInputShape("input", shape);
        context->setTensorAddress("input", d_input);
        context->setTensorAddress("output", d_output);
        
        // Warm up
        context->enqueueV3(stream);
        cudaStreamSynchronize(stream);
        
        // Capture graph with these fixed addresses
        cudaGraph_t graph;
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        context->enqueueV3(stream);
        cudaStreamEndCapture(stream, &graph);
        cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);
    }
    
    void infer(void* h_input, void* h_output, size_t inputSize, size_t outputSize) {
        // Copy input to fixed buffer
        cudaMemcpyAsync(d_input, h_input, inputSize, 
                        cudaMemcpyHostToDevice, stream);
        
        // Launch graph (uses fixed addresses)
        cudaGraphLaunch(graphExec, stream);
        
        // Copy output from fixed buffer
        cudaMemcpyAsync(h_output, d_output, outputSize,
                        cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
    }
};
```

### 4. Graph Invalidation on Shape Changes

When input shapes change, you must recapture the graph:

```cpp
void inferWithDynamicShape(const Dims& shape, void* inputData) {
    // Check if shape has changed
    if (shape != currentShape) {
        // Invalidate old graph
        if (graphExec != nullptr) {
            cudaGraphExecDestroy(graphExec);
            graphExec = nullptr;
        }
        
        // Update shape
        context->setInputShape("input", shape);
        currentShape = shape;
        
        // Reallocate buffers if needed
        reallocateBuffersIfNeeded(shape);
        
        // Recapture graph
        cudaGraph_t graph;
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        context->enqueueV3(stream);
        cudaStreamEndCapture(stream, &graph);
        cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);
    }
    
    // Use the graph
    cudaMemcpyAsync(d_input, inputData, getSize(shape), 
                    cudaMemcpyHostToDevice, stream);
    cudaGraphLaunch(graphExec, stream);
}
```

## Python Best Practices

### Using CUDA Graphs with Python TensorRT

```python
import tensorrt as trt
import numpy as np
from cuda import cudart

class CudaGraphEngine:
    def __init__(self, engine_path, input_shape):
        # Load engine
        with open(engine_path, 'rb') as f:
            runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
            self.engine = runtime.deserialize_cuda_engine(f.read())
        
        self.context = self.engine.create_execution_context()
        self.stream = cudart.cudaStreamCreate()[1]
        
        # Allocate fixed buffers
        self.input_shape = input_shape
        self.d_input = cudart.cudaMalloc(self._get_input_size())[1]
        self.d_output = cudart.cudaMalloc(self._get_output_size())[1]
        
        # Set tensor addresses
        self.context.set_input_shape("input", input_shape)
        self.context.set_tensor_address("input", self.d_input)
        self.context.set_tensor_address("output", self.d_output)
        
        # Warm up
        self.context.execute_async_v3(self.stream)
        cudart.cudaStreamSynchronize(self.stream)
        
        # Capture CUDA graph
        cudart.cudaStreamBeginCapture(
            self.stream, 
            cudart.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal
        )
        self.context.execute_async_v3(self.stream)
        self.graph = cudart.cudaStreamEndCapture(self.stream)[1]
        self.graph_exec = cudart.cudaGraphInstantiate(self.graph, 0)[1]
    
    def infer(self, input_data):
        # Copy input to fixed buffer
        cudart.cudaMemcpyAsync(
            self.d_input, 
            input_data.ctypes.data, 
            input_data.nbytes,
            cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
            self.stream
        )
        
        # Launch graph
        cudart.cudaGraphLaunch(self.graph_exec, self.stream)
        
        # Copy output from fixed buffer
        output = np.empty(self._get_output_shape(), dtype=np.float32)
        cudart.cudaMemcpyAsync(
            output.ctypes.data,
            self.d_output,
            output.nbytes,
            cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
            self.stream
        )
        cudart.cudaStreamSynchronize(self.stream)
        
        return output
```

## Triton Server Integration

### Recommended Approach for Triton

When using TensorRT with CUDA graphs in Triton Server:

1. **Use instance groups**: Configure separate model instances for different batch sizes or input patterns
2. **Disable dynamic batching for CUDA graphs**: CUDA graphs work best with fixed batch sizes
3. **Use sequence batching carefully**: Ensure each sequence uses consistent input shapes

### Triton Model Configuration Example

```python
# config.pbtxt
name: "tensorrt_model"
platform: "tensorrt_plan"
max_batch_size: 8

instance_group [
  {
    count: 2
    kind: KIND_GPU
    gpus: [ 0 ]
  }
]

# Disable dynamic batching when using CUDA graphs
dynamic_batching {
  preferred_batch_size: [ 4, 8 ]
  max_queue_delay_microseconds: 100
}

# Enable CUDA graphs in TensorRT backend
optimization {
  cuda {
    graphs: true
  }
}
```

## Common Pitfalls

### ❌ Pitfall 1: Changing Tensor Addresses After Capture

```cpp
// WRONG
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
context->enqueueV3(stream);
cudaStreamEndCapture(stream, &graph);

// This won't affect the captured graph!
context->setTensorAddress("input", newInputBuffer);
cudaGraphLaunch(graphExec, stream);  // Still uses old address
```

### ❌ Pitfall 2: Reusing Graphs Across Different Shapes

```cpp
// WRONG
captureGraph(context, shape1);  // Captures with shape1
context->setInputShape("input", shape2);  // Change shape
cudaGraphLaunch(graphExec, stream);  // Still uses shape1!
```

### ❌ Pitfall 3: Not Warming Up Before Capture

```cpp
// WRONG - May capture initialization overhead
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
context->enqueueV3(stream);  // First call may do initialization
cudaStreamEndCapture(stream, &graph);

// CORRECT - Warm up first
context->enqueueV3(stream);
cudaStreamSynchronize(stream);
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
context->enqueueV3(stream);
cudaStreamEndCapture(stream, &graph);
```

## Performance Considerations

1. **Graph Capture Overhead**: Capturing a CUDA graph has overhead. Cache graphs for frequently used patterns.

2. **Memory Usage**: Each captured graph stores the complete execution state. Limit the number of cached graphs.

3. **Batch Size**: CUDA graphs work best with fixed batch sizes. Consider creating separate graphs for common batch sizes.

4. **Dynamic Shapes**: For models with highly dynamic shapes, CUDA graphs may not provide benefits. Consider using regular enqueue instead.

## Debugging Tips

1. **Enable TensorRT Logging**: Set logger verbosity to see warnings about tensor address changes
   ```cpp
   Logger logger(ILogger::Severity::kVERBOSE);
   ```

2. **Validate Outputs**: Compare outputs with and without CUDA graphs to detect issues
   ```cpp
   // Run without graph
   context->enqueueV3(stream);
   cudaMemcpy(output1, d_output, size, cudaMemcpyDeviceToHost);
   
   // Run with graph
   cudaGraphLaunch(graphExec, stream);
   cudaMemcpy(output2, d_output, size, cudaMemcpyDeviceToHost);
   
   // Compare
   assert(memcmp(output1, output2, size) == 0);
   ```

3. **Use CUDA Graph Debugging**: Enable CUDA graph debugging
   ```bash
   export CUDA_LAUNCH_BLOCKING=1
   export CUDA_DEVICE_MAX_CONNECTIONS=1
   ```

## References

- [CUDA Graphs Documentation](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [TensorRT Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/index.html)
- [Triton Inference Server Documentation](https://github.com/triton-inference-server/server)

## Summary

**Key Takeaways:**
- CUDA graphs capture tensor addresses at creation time
- Changing addresses after capture has no effect on the graph
- Use separate graphs for different input patterns or shapes
- Keep tensor addresses fixed and copy data to/from these buffers
- Warm up the context before capturing graphs
- Consider memory and performance trade-offs when caching multiple graphs

By following these best practices, you can avoid the inconsistent output issues described in GitHub Issue #4651 and achieve optimal performance with CUDA graphs in TensorRT.
