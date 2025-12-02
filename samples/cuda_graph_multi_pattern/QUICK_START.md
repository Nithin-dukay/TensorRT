# Quick Start Guide - CUDA Graph Multi-Pattern

## TL;DR - The Problem

When using CUDA graphs with TensorRT, **tensor addresses are captured at graph creation time**. If you change addresses after capture, the graph will still use the old addresses, causing incorrect outputs.

## The Fix (Choose One Approach)

### Approach 1: Separate Graphs Per Pattern (Recommended)

```python
from cuda_graph_engine import SeparateGraphsEngine

engine = SeparateGraphsEngine("model.engine")

# Each pattern gets its own graph automatically
output_a = engine.infer("pattern_a", input_a)  # Creates graph for pattern A
output_b = engine.infer("pattern_b", input_b)  # Creates graph for pattern B
output_a2 = engine.infer("pattern_a", input_a) # Reuses cached graph for A
```

### Approach 2: Fixed Buffers

```python
from cuda_graph_engine import FixedBuffersEngine

# Initialize with fixed shape
engine = FixedBuffersEngine("model.engine", shape=(1, 3, 224, 224))

# All inputs must match this shape
output = engine.infer(input_data)

# To change shape, reinitialize
engine.reinitialize(new_shape=(1, 3, 256, 256))
```

## Quick Test

```bash
# Test your engine with alternating patterns
python test_alternating_patterns.py --engine=your_model.engine

# Expected output:
# ✓ All pattern A outputs are consistent
# ✓ All pattern B outputs are consistent
# TEST PASSED: All outputs are consistent!
```

## Common Mistakes

### ❌ WRONG: Changing addresses after capture

```python
# Capture graph
context.set_tensor_address("input", buffer1)
# ... capture graph ...

# This won't work!
context.set_tensor_address("input", buffer2)  # Graph still uses buffer1!
cudaGraphLaunch(graph, stream)
```

### ✓ RIGHT: Separate graphs or fixed buffers

```python
# Option 1: Separate graphs
graphs = {}
for pattern_id in ["A", "B"]:
    buffer = allocate_buffer(pattern_id)
    context.set_tensor_address("input", buffer)
    graphs[pattern_id] = capture_graph()

# Option 2: Fixed buffer with data copy
fixed_buffer = allocate_buffer()
context.set_tensor_address("input", fixed_buffer)
graph = capture_graph()

# Copy data to fixed buffer before launch
cudaMemcpy(fixed_buffer, input_data, size, ...)
cudaGraphLaunch(graph, stream)
```

## Validation (Debug Mode)

```cpp
#include "NvInferRuntimeChecks.h"

CudaGraphValidator validator;

// Before capture
validator.recordTensorAddresses(context, "my_graph");

// After capture
validator.markGraphCaptured("my_graph");

// Before launch
if (!validator.validateTensorAddresses(context, "my_graph")) {
    // Addresses changed - graph will use wrong buffers!
}
```

## Files in This Sample

- **`cuda_graph_engine.py`** - Python implementation (use this!)
- **`test_alternating_patterns.py`** - Test script
- **`validation_example.cpp`** - C++ examples
- **`README.md`** - Full documentation

## Need Help?

1. Read the full documentation: `README.md`
2. Check best practices: `../../documents/cuda_graph_best_practices.md`
3. Review the fix summary: `../../ISSUE_4651_FIX_SUMMARY.md`

## Key Takeaway

**CUDA graphs capture tensor addresses. Keep addresses fixed or use separate graphs per pattern.**
