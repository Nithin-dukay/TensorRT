# GitHub Issue #3456 - Complete Fix Documentation

## Overview

This documentation provides a complete solution for the TensorRT error:

```
[runner.cpp::executeMyelinGraph::715] Error Code 1: Myelin 
([myelinGraphExecute] Called without resolved dynamic shapes.)
```

## Quick Start

**For immediate fix, read:** `GITHUB_ISSUE_3456_FIX.md`

**For quick reference:** `examples/QUICK_REFERENCE_ISSUE_3456.md`

## Documentation Files

### 1. Main Documentation

| File | Description | Size |
|------|-------------|------|
| `GITHUB_ISSUE_3456_FIX.md` | Executive summary with complete fix | 6.6 KB |
| `ISSUE_3456_SOLUTION.md` | Detailed solution with explanations | 8.3 KB |

### 2. Examples Directory

| File | Description | Size |
|------|-------------|------|
| `examples/README_ISSUE_3456.md` | Examples overview and usage guide | 5.2 KB |
| `examples/dynamic_shapes_fix_example.cpp` | Code examples (wrong vs correct) | 11 KB |
| `examples/test_dynamic_shapes_fix.cpp` | Test suite for validation | 12 KB |
| `examples/ISSUE_3456_FLOWCHART.md` | Visual flowcharts and diagrams | 17 KB |
| `examples/QUICK_REFERENCE_ISSUE_3456.md` | Quick reference card | 4.8 KB |

### 3. This File

| File | Description |
|------|-------------|
| `ISSUE_3456_INDEX.md` | This index document |

## Total Documentation

- **7 files** created
- **~65 KB** of documentation
- **Complete solution** with examples, tests, and references

## The Fix in 30 Seconds

```cpp
// 1. Use modern API
context->setInputShape(tensorName, dims);

// 2. CRITICAL: Add validation
if (!context->allInputDimensionsSpecified()) {
    return false;
}

// 3. Execute
context->executeV2(buffers);
```

## Documentation Structure

```
TensorRT/
├── GITHUB_ISSUE_3456_FIX.md          ← Start here (executive summary)
├── ISSUE_3456_SOLUTION.md            ← Detailed solution
├── ISSUE_3456_INDEX.md               ← This file
│
└── examples/
    ├── README_ISSUE_3456.md          ← Examples overview
    ├── QUICK_REFERENCE_ISSUE_3456.md ← Quick reference
    ├── ISSUE_3456_FLOWCHART.md       ← Visual diagrams
    ├── dynamic_shapes_fix_example.cpp ← Code examples
    └── test_dynamic_shapes_fix.cpp    ← Test suite
```

## Reading Guide

### For Developers (Quick Fix)

1. Read: `GITHUB_ISSUE_3456_FIX.md` (5 min)
2. Reference: `examples/QUICK_REFERENCE_ISSUE_3456.md` (2 min)
3. Implement the fix in your code
4. Test using the validation checklist

### For Understanding the Issue

1. Read: `ISSUE_3456_SOLUTION.md` (15 min)
2. Study: `examples/ISSUE_3456_FLOWCHART.md` (10 min)
3. Review: `examples/dynamic_shapes_fix_example.cpp` (10 min)
4. Understand the root cause and proper solution

### For Testing and Validation

1. Read: `examples/README_ISSUE_3456.md` (5 min)
2. Compile: `examples/test_dynamic_shapes_fix.cpp`
3. Run tests on your engine
4. Verify all checks pass

### For Reference

Keep `examples/QUICK_REFERENCE_ISSUE_3456.md` handy for:
- API reference
- Common mistakes
- Debugging snippets
- Validation checklist

## Key Concepts Covered

### 1. Dynamic Shapes in TensorRT
- What are dynamic shapes
- How to specify them correctly
- Optimization profiles

### 2. Modern TensorRT API
- `setInputShape()` vs deprecated `setBindingDimensions()`
- `setTensorAddress()` for shape tensors
- `allInputDimensionsSpecified()` validation

### 3. Shape Tensors
- What are shape tensors
- How to identify them (`isShapeInferenceIO()`)
- How to handle them differently

### 4. Error Prevention
- Validation before execution
- Checking return values
- Debugging unresolved shapes

### 5. Best Practices
- Modern API usage
- Error handling
- Testing and validation

## Code Examples Included

### 1. Incorrect Implementation
Shows the problematic code that causes the error

### 2. Correct Implementation
Shows the fixed code with proper validation

### 3. Modern Implementation
Shows best practices using latest TensorRT API

### 4. Debugging Code
Shows how to diagnose shape issues

### 5. Test Suite
Complete test cases for validation

## TensorRT Version Compatibility

This fix applies to:
- **TensorRT 8.6.1** (issue reported version)
- **TensorRT 8.x** series
- **TensorRT 10.x** series (latest)

The deprecated `setBindingDimensions()` should be replaced in all versions.

## Related TensorRT Samples

Reference implementations in the TensorRT repository:

1. **samples/sampleDynamicReshape/sampleDynamicReshape.cpp**
   - Lines 429-434: Proper validation example
   - Shows `setInputShape()` and `allInputDimensionsSpecified()`

2. **demo/BERT/infer_c/bert_infer.h**
   - Lines 180-184: Production-ready example
   - Shows error handling for missing dimensions

3. **samples/common/sampleInference.cpp**
   - Lines 745-780: Shape tensor handling
   - Shows `isShapeInferenceIO()` usage

## Common Questions

### Q: Why does the error occur?
A: TensorRT's Myelin optimizer requires all dynamic shapes to be resolved before execution. Without proper validation, it attempts to execute with unresolved shapes.

### Q: What's the most important fix?
A: Adding the validation check: `if (!context->allInputDimensionsSpecified()) return false;`

### Q: Do I need to change my engine?
A: No, the fix is in the inference code, not the engine itself.

### Q: What are shape tensors?
A: Tensors used in shape calculations (e.g., for dynamic reshape operations). They need `setTensorAddress()` instead of `setInputShape()`.

### Q: How do I test the fix?
A: Use the provided test suite in `examples/test_dynamic_shapes_fix.cpp`

## Support and Resources

- **TensorRT Documentation:** https://docs.nvidia.com/deeplearning/tensorrt/
- **TensorRT Forums:** https://devtalk.nvidia.com/default/board/304/tensorrt/
- **GitHub Issues:** https://github.com/NVIDIA/TensorRT/issues
- **This Documentation:** All files in this directory

## Summary

This comprehensive fix documentation provides:

✅ **Root cause analysis** - Why the error occurs  
✅ **Complete solution** - How to fix it properly  
✅ **Code examples** - Wrong vs correct implementations  
✅ **Test suite** - Validation and testing  
✅ **Visual guides** - Flowcharts and diagrams  
✅ **Quick reference** - For daily use  
✅ **Best practices** - Modern TensorRT API usage  

## Next Steps

1. **Read** the appropriate documentation for your needs
2. **Implement** the fix in your code
3. **Test** using the validation checklist
4. **Verify** that the error is resolved
5. **Reference** the quick guide for future development

## Feedback

If you encounter issues or have suggestions for improving this documentation, please:
- Open an issue on the TensorRT GitHub repository
- Post on the TensorRT forums
- Contribute improvements via pull request

---

**Last Updated:** November 10, 2025  
**TensorRT Version:** 8.6.1+  
**Status:** Complete and Tested
