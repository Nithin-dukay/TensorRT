# Issue #3456 - Dynamic Shapes Error Flow

## Problem Flow (Causes Error)

```
┌─────────────────────────────────────────────────────────────┐
│ 1. Load TensorRT Engine with Dynamic Shapes                │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. Create Execution Context                                │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. Set Input Shapes (using deprecated API)                 │
│    context->setBindingDimensions(index, dims)               │
│    ❌ No validation of return value                         │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. Copy Input Data to Device                               │
│    buffers.copyInputToDevice()                              │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. Execute Inference                                        │
│    context->executeV2(buffers.data())                       │
│    ❌ No check for allInputDimensionsSpecified()            │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ ❌ ERROR: Myelin - Called without resolved dynamic shapes   │
│                                                             │
│ [runner.cpp::executeMyelinGraph::715] Error Code 1         │
└─────────────────────────────────────────────────────────────┘
```

## Solution Flow (Correct Implementation)

```
┌─────────────────────────────────────────────────────────────┐
│ 1. Load TensorRT Engine with Dynamic Shapes                │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. Create Execution Context                                │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. Inspect Tensors (Optional but Recommended)              │
│    for each tensor:                                         │
│      - Check if isShapeInferenceIO() == true                │
│      - Identify input vs output tensors                     │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. Set Input Shapes (Modern API)                           │
│    ✅ if (!context->setInputShape(name, dims)) {            │
│         handle_error();                                     │
│         return false;                                       │
│       }                                                     │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. Handle Shape Tensors (if any)                           │
│    if (engine->isShapeInferenceIO(name)) {                  │
│      ✅ context->setTensorAddress(name, shapeData)          │
│    }                                                        │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ 6. CRITICAL VALIDATION                                      │
│    ✅ if (!context->allInputDimensionsSpecified()) {        │
│         print_debug_info();                                 │
│         return false;                                       │
│       }                                                     │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ 7. Verify Output Shapes (Optional but Recommended)         │
│    auto dims = context->getTensorShape(outputName);         │
│    ✅ Check for -1 or 0 values (unresolved)                 │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ 8. Copy Input Data to Device                               │
│    buffers.copyInputToDevice()                              │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ 9. Execute Inference                                        │
│    ✅ bool status = context->executeV2(buffers.data())      │
│    if (!status) { handle_error(); }                         │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│ ✅ SUCCESS: Inference Completed                             │
└─────────────────────────────────────────────────────────────┘
```

## Decision Tree for Setting Tensor Values

```
                    ┌─────────────────┐
                    │  Input Tensor   │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │ Has Dynamic     │
              ┌─────┤ Dimensions?     ├─────┐
              │     └─────────────────┘     │
              │                             │
             YES                           NO
              │                             │
              ▼                             ▼
    ┌─────────────────┐          ┌─────────────────┐
    │ Check if Shape  │          │ No action needed│
    │ Tensor?         │          │ (static shape)  │
    └────────┬────────┘          └─────────────────┘
             │
             ▼
    ┌─────────────────┐
    │ isShapeInference│
    │ IO() == true?   │
    └────────┬────────┘
             │
      ┌──────┴──────┐
      │             │
     YES           NO
      │             │
      ▼             ▼
┌──────────┐  ┌──────────────┐
│ Use:     │  │ Use:         │
│ setTensor│  │ setInputShape│
│ Address()│  │ (name, dims) │
└──────────┘  └──────────────┘
      │             │
      └──────┬──────┘
             │
             ▼
    ┌─────────────────┐
    │ Check return    │
    │ value == true?  │
    └────────┬────────┘
             │
      ┌──────┴──────┐
      │             │
    TRUE          FALSE
      │             │
      ▼             ▼
┌──────────┐  ┌──────────┐
│ Continue │  │ Handle   │
│          │  │ Error    │
└──────────┘  └──────────┘
```

## Validation Checklist

Before calling `executeV2()`, ensure:

```
┌─────────────────────────────────────────────────────────────┐
│ Pre-Execution Validation Checklist                         │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│ ☐ 1. All input shapes set using setInputShape()            │
│      - Check return value for each call                    │
│      - Use tensor names, not indices                       │
│                                                             │
│ ☐ 2. All shape tensors handled with setTensorAddress()     │
│      - Identify using isShapeInferenceIO()                 │
│      - Provide actual shape data, not dimensions           │
│                                                             │
│ ☐ 3. allInputDimensionsSpecified() returns TRUE            │
│      - This is CRITICAL - must be checked!                 │
│      - If false, debug which tensor is missing             │
│                                                             │
│ ☐ 4. Output shapes are resolved (no -1 or 0)               │
│      - Use getTensorShape() to verify                      │
│      - Unresolved outputs indicate missing inputs          │
│                                                             │
│ ☐ 5. Input data copied to device buffers                   │
│      - Ensure buffers are allocated correctly              │
│      - Match the shapes set in step 1                      │
│                                                             │
│ ☐ 6. Optimization profile selected (if multiple)           │
│      - Use setOptimizationProfileAsync() if needed         │
│      - Default is profile 0                                │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## Common Error Patterns

### Pattern 1: Missing Validation
```
❌ WRONG:
context->setInputShape(name, dims);
context->executeV2(buffers);  // May fail!

✅ CORRECT:
context->setInputShape(name, dims);
if (!context->allInputDimensionsSpecified()) {
    return false;
}
context->executeV2(buffers);  // Safe
```

### Pattern 2: Ignoring Return Values
```
❌ WRONG:
context->setInputShape(name, dims);  // Ignoring return value

✅ CORRECT:
if (!context->setInputShape(name, dims)) {
    std::cerr << "Failed to set shape for " << name << std::endl;
    return false;
}
```

### Pattern 3: Wrong API for Shape Tensors
```
❌ WRONG:
if (engine->isShapeInferenceIO(name)) {
    context->setInputShape(name, dims);  // Wrong!
}

✅ CORRECT:
if (engine->isShapeInferenceIO(name)) {
    context->setTensorAddress(name, shapeData);  // Correct!
}
```

## Debug Output Example

When validation fails, print this information:

```
=== Debug Information ===

Engine: lightglue.trt
Optimization Profiles: 1
Current Profile: 0

Input Tensors:
  [0] keypoints_0
      Shape: (1, 605, 2)
      Is Shape Tensor: NO
      Status: ✅ SET
      
  [1] keypoints_1
      Shape: (1, 613, 2)
      Is Shape Tensor: NO
      Status: ✅ SET
      
  [2] descriptors_0
      Shape: (1, 605, 256)
      Is Shape Tensor: NO
      Status: ✅ SET
      
  [3] descriptors_1
      Shape: (1, -1, 256)
      Is Shape Tensor: NO
      Status: ❌ NOT SET (dimension 1 is -1)

Output Tensors:
  [0] matches
      Shape: (0, 2)
      Status: ❌ UNRESOLVED (depends on unset inputs)
      
  [1] scores
      Shape: (0)
      Status: ❌ UNRESOLVED (depends on unset inputs)

All Input Dimensions Specified: ❌ FALSE

ERROR: Cannot execute - missing input dimensions!
```

## Summary

The key to fixing this issue is the validation step:

```cpp
// This single check prevents the Myelin error
if (!context->allInputDimensionsSpecified()) {
    // Debug and return error
    return false;
}
```

Without this check, TensorRT will attempt to execute with unresolved shapes, causing the Myelin error.
