# CUDA Graph Quick Reference for TensorRT

## Quick Diagnosis: Do I Have Issue #4651?

**Symptoms:**
- ✗ Alternating request patterns return wrong results
- ✗ First few requests in each batch have incorrect outputs
- ✗ Results from previous pattern appear in current pattern
- ✗ Issue only occurs with CUDA graphs enabled

**If YES → You have Issue #4651. Follow the fix below.**

## Quick Fix

### ❌ WRONG (Causes Issue #4651)

```cpp
// DON'T DO THIS!
cudaGraphExec_t graph;
bool captured = false;

void infer(void* input, void* output) {
    if (!captured) {
        context->setTensorAddress("input", input);
        context->setTensorAddress("output", output);
        // Capture graph
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        context->enqueueV3(stream);
        cudaStreamEndCapture(stream, &graph);
        captured = true;
    }
    
    // BUG: These have NO effect on captured graph!
    context->setTensorAddress("input", input);
    context->setTensorAddress("output", output);
    
    cudaGraphLaunch(graph, stream);  // Uses OLD addresses!
}
```

### ✅ CORRECT (Fixes Issue #4651)

```cpp
// DO THIS!
struct Pattern {
    cudaGraphExec_t graph;
    void* inputBuffer;
    void* outputBuffer;
};
std::map<int, Pattern> patterns;  // One graph per batch size

void infer(void* input, void* output, int batchSize) {
    if (!patterns.count(batchSize)) {
        // Create new pattern
        Pattern p;
        cudaMalloc(&p.inputBuffer, inputSize * batchSize);
        cudaMalloc(&p.outputBuffer, outputSize * batchSize);
        
        context->setTensorAddress("input", p.inputBuffer);
        context->setTensorAddress("output", p.outputBuffer);
        
        // Warm-up
        context->enqueueV3(stream);
        cudaStreamSynchronize(stream);
        
        // Capture graph
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        context->enqueueV3(stream);
        cudaGraph_t g;
        cudaStreamEndCapture(stream, &g);
        cudaGraphInstantiate(&p.graph, g, NULL, NULL, 0);
        
        patterns[batchSize] = p;
    }
    
    Pattern& p = patterns[batchSize];
    
    // Copy to fixed buffers
    cudaMemcpyAsync(p.inputBuffer, input, inputSize * batchSize,
                    cudaMemcpyHostToDevice, stream);
    
    // Launch graph (uses correct addresses)
    cudaGraphLaunch(p.graph, stream);
    
    // Copy from fixed buffers
    cudaMemcpyAsync(output, p.outputBuffer, outputSize * batchSize,
                    cudaMemcpyDeviceToHost, stream);
}
```

## Python Quick Fix

### ❌ WRONG

```python
# DON'T DO THIS!
class WrongGraphManager:
    def __init__(self, engine):
        self.context = engine.create_execution_context()
        self.graph = None
        
    def infer(self, input_data):
        if self.graph is None:
            # Capture once
            self.context.set_tensor_address("input", input_data.ptr)
            cuda.cuStreamBeginCapture(stream, 0)
            self.context.execute_async_v3(stream)
            self.graph = cuda.cuStreamEndCapture(stream)
        
        # BUG: This doesn't update the graph!
        self.context.set_tensor_address("input", input_data.ptr)
        cuda.cuGraphLaunch(self.graph, stream)
```

### ✅ CORRECT

```python
# DO THIS!
class CorrectGraphManager:
    def __init__(self, engine):
        self.engine = engine
        self.graphs = {}  # One graph per pattern
        
    def infer(self, input_data, batch_size):
        if batch_size not in self.graphs:
            # Create new pattern
            context = self.engine.create_execution_context()
            buffer = cuda.mem_alloc(input_data.nbytes)
            
            context.set_tensor_address("input", int(buffer))
            
            # Warm-up
            context.execute_async_v3(stream)
            stream.synchronize()
            
            # Capture
            cuda.cuStreamBeginCapture(stream, 0)
            context.execute_async_v3(stream)
            graph = cuda.cuStreamEndCapture(stream)
            
            self.graphs[batch_size] = {
                'context': context,
                'buffer': buffer,
                'graph': graph
            }
        
        pattern = self.graphs[batch_size]
        
        # Copy to fixed buffer
        cuda.memcpy_htod_async(pattern['buffer'], input_data, stream)
        
        # Launch graph
        cuda.cuGraphLaunch(pattern['graph'], stream)
```

## Checklist for Correct CUDA Graph Usage

- [ ] **Separate graph per pattern** (batch size, shape, etc.)
- [ ] **Fixed buffers** allocated once per graph
- [ ] **Warm-up** before capturing graph
- [ ] **Copy data** to/from fixed buffers
- [ ] **Never change** tensor addresses after capture
- [ ] **Recapture** if input shapes change
- [ ] **Validate** using `CudaGraphValidator` (see below)

## Quick Validation

```cpp
#include <NvInferRuntimeChecks.h>

// Before capturing
utils::CudaGraphValidator validator(context, engine);
validator.recordTensorAddresses();

// ... capture graph ...

// Before launching
if (!validator.checkTensorAddresses()) {
    std::cerr << "ERROR: Tensor addresses changed!" << std::endl;
    // Fix: Recapture graph or use correct pattern
}
```

## Common Mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Reusing same graph with different addresses | Wrong outputs | Use separate graph per pattern |
| Changing addresses after capture | Wrong outputs | Use fixed buffers, copy data |
| No warm-up before capture | cuBLAS/cuDNN errors | Call `enqueueV3()` once before capture |
| Changing shapes without recapture | Wrong outputs or crash | Recapture graph when shapes change |
| Using dynamic memory in graph | Undefined behavior | Use fixed buffers |

## Performance Tips

1. **Cache graphs** for frequently-used patterns
2. **Limit cache size** to avoid OOM (use LRU)
3. **Batch similar requests** to reuse graphs
4. **Profile** to verify speedup (typically 10-50%)
5. **Monitor memory** - each graph needs fixed buffers

## Memory Calculation

```
Memory per graph = (input_size + output_size) * max_batch_size + graph_overhead
Graph overhead ≈ 1 MB (typically small)

Example:
- Input: 3x224x224 float32 = 602 KB
- Output: 1000 float32 = 4 KB
- Batch size: 8
- Total: (602 + 4) * 8 + 1 = ~4.9 MB per graph
```

## Triton Server Configuration

```json
{
  "optimization": {
    "cuda": {
      "graphs": true,
      "graph_spec": {
        "batch_size": [1, 2, 4, 8],
        "input": {
          "input_tensor": {
            "dim": ["batch_size", 3, 224, 224]
          }
        }
      }
    }
  }
}
```

## Debugging Commands

```bash
# Enable CUDA graph debugging
export CUDA_LAUNCH_BLOCKING=1

# Check for memory errors
cuda-memcheck --tool memcheck ./your_app

# Profile graph execution
nsys profile --cuda-graph-trace=node ./your_app
```

## When NOT to Use CUDA Graphs

- ❌ Input shapes change frequently
- ❌ Limited GPU memory
- ❌ Very large batch sizes (buffers too big)
- ❌ Debugging (harder to trace)
- ❌ Dynamic control flow

## When to Use CUDA Graphs

- ✅ Fixed or limited set of input shapes
- ✅ Small to medium batch sizes
- ✅ Latency-critical applications
- ✅ High throughput requirements
- ✅ Repeated inference patterns

## Quick Links

- **Full Guide:** [documents/cuda_graph_best_practices.md](cuda_graph_best_practices.md)
- **Example Code:** [samples/cuda_graph_multi_pattern/](../samples/cuda_graph_multi_pattern/)
- **Validation Tools:** [include/NvInferRuntimeChecks.h](../include/NvInferRuntimeChecks.h)
- **Issue #4651:** [GitHub](https://github.com/NVIDIA/TensorRT/issues/4651)

## Need Help?

1. Read the full guide: `documents/cuda_graph_best_practices.md`
2. Run the example: `samples/cuda_graph_multi_pattern/`
3. Use validation tools: `#include <NvInferRuntimeChecks.h>`
4. Check BERT demo: `demo/BERT/` (correct usage example)
5. File an issue with reproduction steps

---

**Remember:** One CUDA graph per input pattern. Fixed buffers. Copy data. Never change addresses after capture.
