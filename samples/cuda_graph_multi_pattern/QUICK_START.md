# CUDA Graph Multi-Pattern - Quick Start Guide

## Problem

Using CUDA graphs with TensorRT for alternating input patterns causes incorrect outputs.

## Solution

Use separate CUDA graphs for each unique input pattern.

## Quick Example (Python)

```python
from cuda_graph_manager import CudaGraphManager
import tensorrt as trt
import torch

# Load your TensorRT engine
engine = ...  # Your TensorRT engine

# Create graph manager
manager = CudaGraphManager(engine, max_cached_graphs=10, verbose=True)

# Pattern A: batch=1, seq=128
input_a = torch.randn(1, 128, 768, device='cuda')
outputs_a = manager.infer({'input': input_a})

# Pattern B: batch=2, seq=256  
input_b = torch.randn(2, 256, 768, device='cuda')
outputs_b = manager.infer({'input': input_b})

# Pattern A again - reuses cached graph (fast!)
outputs_a2 = manager.infer({'input': input_a})
```

## Quick Example (C++)

```cpp
#include "cuda_graph_manager.h"

// Create graph manager
sample::CudaGraphManager manager(engine, 10);  // max 10 cached graphs
manager.setVerbose(true);

// Define input shapes
std::map<std::string, nvinfer1::Dims> inputShapes;
inputShapes["input"] = nvinfer1::Dims3(1, 128, 768);

// Prepare input data
std::map<std::string, void*> inputData;
inputData["input"] = hostInputBuffer;

// Run inference
std::map<std::string, void*> outputData;
manager.infer(inputShapes, inputData, outputData);
```

## Key Points

1. ✅ **One graph per pattern** - Each unique input shape gets its own graph
2. ✅ **Automatic caching** - Graphs are cached and reused automatically
3. ✅ **LRU eviction** - Old graphs are evicted when cache is full
4. ✅ **Thread-safe** - Use separate manager instances per thread

## Testing

```bash
# Run the test
python3 test_alternating_patterns.py --verbose

# Expected output:
# ✓ All tests passed!
```

## Integration with Triton

```python
# In your Triton model.py
class TritonPythonModel:
    def initialize(self, args):
        # Load engine
        self.engine = self.load_engine(args)
        
        # Create graph manager
        self.graph_manager = CudaGraphManager(
            self.engine,
            max_cached_graphs=10
        )
    
    def execute(self, requests):
        responses = []
        for request in requests:
            # Get inputs
            inputs = {
                'input': self.get_input_tensor(request, 'input')
            }
            
            # Run inference with CUDA graph
            outputs = self.graph_manager.infer(inputs)
            
            # Create response
            responses.append(self.create_response(outputs))
        
        return responses
```

## Performance

- **First request:** +10-50ms (graph capture overhead)
- **Subsequent requests:** 10-30% faster (graph reuse benefit)
- **Memory:** ~1-10MB per cached graph

## Troubleshooting

### Still seeing incorrect outputs?
- Ensure you're using the `CudaGraphManager` class
- Check that tensor addresses aren't changing
- Verify warm-up is performed before capture

### Out of memory?
- Reduce `max_cached_graphs` parameter
- Implement custom eviction policy
- Use smaller batch sizes

### Performance not improving?
- Check if graphs are being recreated unnecessarily
- Verify pattern keys are generated correctly
- Profile to identify bottlenecks

## More Information

- [Full Documentation](README.md)
- [Best Practices Guide](../../documents/cuda_graph_best_practices.md)
- [GitHub Issue #4651](https://github.com/NVIDIA/TensorRT/issues/4651)

## License

Apache 2.0 - See LICENSE file in repository root
