# Quick Reference: Fix for Issue #3456

## The Error
```
[runner.cpp::executeMyelinGraph::715] Error Code 1: Myelin 
([myelinGraphExecute] Called without resolved dynamic shapes.)
```

## The Fix (3 Steps)

### Step 1: Use Modern API
```cpp
// ❌ OLD (Deprecated)
context->setBindingDimensions(index, dims);

// ✅ NEW
context->setInputShape(tensorName, dims);
```

### Step 2: Add Validation (CRITICAL!)
```cpp
// ✅ MUST CHECK THIS!
if (!context->allInputDimensionsSpecified()) {
    std::cerr << "Error: Not all input dimensions specified!" << std::endl;
    return false;
}
```

### Step 3: Execute
```cpp
// ✅ Now safe to execute
bool status = context->executeV2(buffers.data());
```

## Complete Minimal Example

```cpp
bool runInference(IExecutionContext* context, ICudaEngine* engine, 
                  void** buffers, int numKeypoints0, int numKeypoints1) {
    
    // 1. Set all input shapes
    if (!context->setInputShape("keypoints_0", Dims3(1, numKeypoints0, 2)) ||
        !context->setInputShape("keypoints_1", Dims3(1, numKeypoints1, 2)) ||
        !context->setInputShape("descriptors_0", Dims3(1, numKeypoints0, 256)) ||
        !context->setInputShape("descriptors_1", Dims3(1, numKeypoints1, 256))) {
        return false;
    }
    
    // 2. CRITICAL: Validate
    if (!context->allInputDimensionsSpecified()) {
        return false;
    }
    
    // 3. Execute
    return context->executeV2(buffers);
}
```

## API Reference

### Setting Input Shapes

```cpp
// For regular dynamic tensors
bool setInputShape(const char* tensorName, Dims dims);

// For shape tensors (isShapeInferenceIO() == true)
bool setTensorAddress(const char* tensorName, void* data);
```

### Validation

```cpp
// Check if all input dimensions are specified
bool allInputDimensionsSpecified() const;

// Get current shape of a tensor
Dims getTensorShape(const char* tensorName) const;

// Check if tensor is a shape tensor
bool isShapeInferenceIO(const char* tensorName) const;
```

### Tensor Information

```cpp
// Get number of I/O tensors
int getNbIOTensors() const;

// Get tensor name by index
const char* getIOTensorName(int index) const;

// Get tensor mode (INPUT/OUTPUT)
TensorIOMode getTensorIOMode(const char* tensorName) const;
```

## Debugging Snippet

```cpp
// Print all tensor information
for (int i = 0; i < engine->getNbIOTensors(); i++) {
    const char* name = engine->getIOTensorName(i);
    auto mode = engine->getTensorIOMode(name);
    auto dims = context->getTensorShape(name);
    bool isShapeTensor = engine->isShapeInferenceIO(name);
    
    std::cout << name << ": ";
    std::cout << (mode == TensorIOMode::kINPUT ? "INPUT" : "OUTPUT");
    std::cout << " shape=" << dims;
    std::cout << " shapeTensor=" << (isShapeTensor ? "YES" : "NO");
    std::cout << std::endl;
}

// Check validation
std::cout << "All dimensions specified: " 
          << (context->allInputDimensionsSpecified() ? "YES" : "NO") 
          << std::endl;
```

## Common Mistakes

| ❌ Wrong | ✅ Correct |
|---------|-----------|
| `setBindingDimensions(index, dims)` | `setInputShape(name, dims)` |
| Not checking return values | `if (!setInputShape(...)) return false;` |
| Skipping validation | `if (!allInputDimensionsSpecified()) return false;` |
| Using `setInputShape()` for shape tensors | `setTensorAddress()` for shape tensors |
| Setting shapes after copying data | Set shapes before copying data |

## Checklist

Before calling `executeV2()`:

- [ ] All input shapes set with `setInputShape()`
- [ ] All `setInputShape()` calls returned `true`
- [ ] Shape tensors handled with `setTensorAddress()`
- [ ] `allInputDimensionsSpecified()` returns `true`
- [ ] Output shapes verified (no `-1` or `0` values)
- [ ] Input data copied to device buffers

## Error Indicators

If you see these, shapes are not properly set:

- Output dimensions show `(0, 2)` or `(0)` or `(-1, ...)`
- `allInputDimensionsSpecified()` returns `false`
- Myelin error when calling `executeV2()`

## Quick Test

```cpp
// Add this before executeV2() to catch the error early
assert(context->allInputDimensionsSpecified() && 
       "Not all input dimensions specified!");
```

## Files in This Fix

- `ISSUE_3456_SOLUTION.md` - Detailed solution
- `dynamic_shapes_fix_example.cpp` - Code examples
- `test_dynamic_shapes_fix.cpp` - Test suite
- `ISSUE_3456_FLOWCHART.md` - Visual flowcharts
- `QUICK_REFERENCE_ISSUE_3456.md` - This file

## TensorRT Samples

Reference implementations in TensorRT:

1. `samples/sampleDynamicReshape/sampleDynamicReshape.cpp:429-434`
2. `demo/BERT/infer_c/bert_infer.h:180-184`

## Key Takeaway

**The single most important fix:**

```cpp
if (!context->allInputDimensionsSpecified()) {
    return false;  // Prevents Myelin error
}
```

This check must be added before every call to `executeV2()` or `enqueueV3()` when using dynamic shapes.
