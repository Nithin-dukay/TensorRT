# TensorRT Known Issues and Workarounds

This directory contains documentation and examples for known TensorRT issues and their workarounds.

## Issue #4641: Cask Convolution isConsistent Check Failed with Dynamic Shapes

### Quick Summary

When building TensorRT engines with dynamic input shapes, you may encounter an error with convolution layers that have `stride == kernel_size` (e.g., `kernel_size=4, stride=4, padding=0`). This is a known issue in TensorRT's Cask convolution implementation.

**Error Message:**
```
[E] Error[2]: [convBaseBuilder.cpp::...::createConvolution::259] 
Error Code 2: Internal Error (Assertion isOpConsistent(convolution.get()) failed. 
Cask convolution isConsistent check failed.)
```

### Files

- **[issue_4641_cask_convolution_dynamic_shapes.md](issue_4641_cask_convolution_dynamic_shapes.md)** - Detailed documentation of the issue, root cause analysis, and comprehensive workarounds
- **[issue_4641_workaround_example.py](issue_4641_workaround_example.py)** - Python script demonstrating all workarounds with working code examples

### Quick Workarounds

1. **Use Multiple Static Engines** (Recommended)
   - Build separate engines for each input size you need
   - Most reliable solution with no model changes required

2. **Modify Network Architecture**
   - Replace `Conv2d(kernel=4, stride=4)` with `MaxPool2d(2,2) + Conv2d(kernel=2, stride=2)`
   - Or use two sequential `Conv2d(kernel=2, stride=2)` layers

3. **Limit Dynamic Range**
   - Use narrower min/max shape ranges
   - Avoid very large dynamic ranges (e.g., 32 to 480)

4. **Disable Cask Tactics**
   - Exclude `EDGE_MASK_CONVOLUTIONS` from tactic sources
   - May result in slower performance

### Testing the Workarounds

```bash
# Run the example script
cd docs/issues
python issue_4641_workaround_example.py

# This will:
# 1. Export ONNX models with different architectures
# 2. Build static TensorRT engines (always works)
# 3. Build dynamic engines with workaround models
# 4. Test excluding Cask tactics
```

### Affected Versions

- TensorRT 10.3
- TensorRT 10.13
- Likely affects other 10.x versions

### Status

This is a known issue in TensorRT's internal Cask convolution implementation. NVIDIA is aware of the issue and investigating a fix.

### Reporting Issues

If you encounter this or similar issues, please report to NVIDIA with:

1. Minimal ONNX model that reproduces the issue
2. TensorRT version and GPU information
3. Exact command or code used
4. Full error log with verbose output

### Additional Resources

- [TensorRT Dynamic Shapes Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#work_dynamic_shapes)
- [TensorRT Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/index.html)
- [Polygraphy Tool](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)

## Contributing

If you have encountered other TensorRT issues and found workarounds, please consider contributing documentation following the format used for Issue #4641.

### Documentation Template

Each issue should include:

1. **Problem Description** - Clear description of the error
2. **Affected Configuration** - Versions, hardware, layer types
3. **Symptoms** - How to identify the issue
4. **Root Cause** - Technical explanation (if known)
5. **Workarounds** - Multiple solutions with code examples
6. **Debugging Steps** - How to diagnose the issue
7. **Status** - Current state and expected resolution

### Code Example Template

Provide working Python code that:

1. Demonstrates the problem
2. Shows multiple workarounds
3. Can be run independently
4. Includes clear comments and documentation

## License

This documentation is provided under the same Apache 2.0 license as TensorRT OSS.
