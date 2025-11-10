# Fix for GitHub Issue #4586: Segfault in TensorRT 10.13.3 ONNX Parser

## Issue Description
A segmentation fault occurs in TensorRT 10.13.3 ONNX parser when parsing identity models where the input and output tensors have the same name. This is a regression from versions 10.11 and 10.12.

## Root Cause Analysis

### The Problem
The segfault was caused by a **dangling pointer** issue in `parsers/onnx/ModelImporter.cpp` at line 864.

The problematic code was:
```cpp
output_tensor_ptr = &identity(&mImporterCtx, output_tensor_ptr).tensor();
```

### Why This Causes a Segfault

1. The `identity()` function returns a `TensorOrWeights` object **by value** (a temporary object)
2. The `.tensor()` method is called on this temporary, returning a reference to the internal `ITensor*`
3. The address of this reference is taken with `&`
4. The temporary `TensorOrWeights` object is destroyed at the end of the statement
5. `output_tensor_ptr` now points to memory that was part of the destroyed temporary object
6. Any subsequent use of `output_tensor_ptr` (like at line 871: `mImporterCtx.network()->markOutput(*output_tensor_ptr)`) causes undefined behavior and segfaults

This is a classic C++ object lifetime bug where a pointer is taken to a member of a temporary object.

### When Does This Occur?

This bug manifests when:
- An ONNX model has an input and output with the same name (identity operation)
- The graph has no nodes (or the output directly references an input)
- The parser tries to handle the "input == output" case by adding an identity layer

Example ONNX model structure:
```
Input: "input"
Output: "input" (same name)
Nodes: 0 (empty graph)
```

## The Fix

### Changed File
`parsers/onnx/ModelImporter.cpp` (lines 864-867)

### Before (Buggy Code)
```cpp
if (output_tensor_ptr->isNetworkInput())
{
    // HACK WAR for TRT not allowing input == output
    // TODO: Does this break things by changing the name of the input tensor?
    output_tensor_ptr->setName(("__" + output.name()).c_str());
    output_tensor_ptr = &identity(&mImporterCtx, output_tensor_ptr).tensor();
    ONNXTRT_CHECK(output_tensor_ptr, "Failed to add an Identity layer.", ErrorCode::kUNSUPPORTED_NODE);
    output_tensor_ptr->setName(output.name().c_str());
}
```

### After (Fixed Code)
```cpp
if (output_tensor_ptr->isNetworkInput())
{
    // HACK WAR for TRT not allowing input == output
    // TODO: Does this break things by changing the name of the input tensor?
    output_tensor_ptr->setName(("__" + output.name()).c_str());
    // Store the TensorOrWeights result to avoid dangling pointer from temporary object
    TensorOrWeights identityOut = identity(&mImporterCtx, output_tensor_ptr);
    output_tensor_ptr = &identityOut.tensor();
    ONNXTRT_CHECK(output_tensor_ptr, "Failed to add an Identity layer.", ErrorCode::kUNSUPPORTED_NODE);
    output_tensor_ptr->setName(output.name().c_str());
}
```

### Why This Fix Works

1. The `TensorOrWeights` object returned by `identity()` is now stored in a local variable `identityOut`
2. This variable lives until the end of the `if` block
3. The `ITensor*` wrapped by `identityOut` is owned by the TensorRT network (via the identity layer), not by the `TensorOrWeights` wrapper
4. When we call `.tensor()` on `identityOut`, we get a reference to the network-owned `ITensor*`
5. Taking the address of this reference gives us a valid pointer to the network-owned tensor
6. Even after `identityOut` goes out of scope at the end of the `if` block, the `ITensor*` remains valid because it's owned by the network
7. All subsequent uses of `output_tensor_ptr` are now safe

## Test Case

A test case has been created in `parsers/onnx/test_identity_model.cpp` that:
1. Creates the problematic identity ONNX model from the issue report
2. Attempts to parse it with the ONNX parser
3. Verifies that parsing succeeds without segfaulting
4. Validates the resulting network structure

## Verification

To verify the fix:
1. Build the TensorRT OSS project with the fix applied
2. Run the test case: `./test_identity_model`
3. Or use `trtexec` with the identity model: `trtexec --onnx=ident.onnx`

Expected result: No segfault, successful parsing with an identity layer added to the network.

## Impact

- **Severity**: High (causes segfault/crash)
- **Scope**: Affects models where input and output have the same name
- **Regression**: Introduced in version 10.13.x
- **Fix Risk**: Low (minimal change, fixes object lifetime issue)

## Related Code

- `parsers/onnx/ModelImporter.cpp`: Main fix location
- `parsers/onnx/importerUtils.cpp`: `identity()` function definition
- `parsers/onnx/TensorOrWeights.hpp`: `TensorOrWeights` class definition

## Additional Notes

This fix addresses a fundamental C++ lifetime issue and should be backported to all affected versions (10.13.x series). The fix is minimal and low-risk, changing only the order of operations to ensure proper object lifetime management.
