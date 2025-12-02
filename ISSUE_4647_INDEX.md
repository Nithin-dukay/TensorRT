# Issue #4647: Complete Documentation Index

## Quick Navigation

- **Need a quick fix?** → [Quick Reference](ISSUE_4647_QUICK_REFERENCE.md)
- **Want to understand the issue?** → [Summary](ISSUE_4647_SUMMARY.md)
- **Need detailed guidance?** → [Accuracy Guide](documents/issue_4647_sdpa_accuracy_guide.md)
- **Want to use the tools?** → [Tools README](tools/README_ISSUE_4647.md)

## File Structure

```
TensorRT/
├── ISSUE_4647_INDEX.md                          # This file
├── ISSUE_4647_QUICK_REFERENCE.md                # Quick fix commands
├── ISSUE_4647_SUMMARY.md                        # Executive summary
├── PULL_REQUEST_TEMPLATE_4647.md                # PR template
│
├── documents/
│   └── issue_4647_sdpa_accuracy_guide.md        # Comprehensive guide (550 lines)
│
└── tools/
    ├── README_ISSUE_4647.md                     # Tool documentation (450 lines)
    ├── issue_4647_sdpa_reproduction.py          # Reproduction script (380 lines)
    ├── test_sdpa_accuracy.sh                    # Test suite (350 lines)
    └── sdpa_accuracy_validator.py               # Diagnostic tool (320 lines)
```

## Documentation by Purpose

### For End Users

1. **Quick Fix** (2 min read)
   - File: [ISSUE_4647_QUICK_REFERENCE.md](ISSUE_4647_QUICK_REFERENCE.md)
   - Content: Immediate workaround commands
   - Use when: You just need to fix the issue quickly

2. **Understanding the Issue** (10 min read)
   - File: [ISSUE_4647_SUMMARY.md](ISSUE_4647_SUMMARY.md)
   - Content: Problem overview, solutions, validation results
   - Use when: You want to understand what's happening

3. **Comprehensive Guide** (30 min read)
   - File: [documents/issue_4647_sdpa_accuracy_guide.md](documents/issue_4647_sdpa_accuracy_guide.md)
   - Content: Root causes, multiple workarounds, best practices
   - Use when: You need detailed information for production deployment

### For Developers

1. **Tool Documentation** (15 min read)
   - File: [tools/README_ISSUE_4647.md](tools/README_ISSUE_4647.md)
   - Content: How to use all provided tools
   - Use when: You want to reproduce, test, or analyze the issue

2. **Reproduction Script** (Python)
   - File: [tools/issue_4647_sdpa_reproduction.py](tools/issue_4647_sdpa_reproduction.py)
   - Content: Minimal reproduction of the issue
   - Use when: You want to export and validate ONNX models

3. **Test Suite** (Bash)
   - File: [tools/test_sdpa_accuracy.sh](tools/test_sdpa_accuracy.sh)
   - Content: Automated testing framework
   - Use when: You want comprehensive validation

4. **Diagnostic Tool** (Python)
   - File: [tools/sdpa_accuracy_validator.py](tools/sdpa_accuracy_validator.py)
   - Content: Advanced analysis and debugging
   - Use when: You need detailed statistical analysis

### For Maintainers

1. **Pull Request Template**
   - File: [PULL_REQUEST_TEMPLATE_4647.md](PULL_REQUEST_TEMPLATE_4647.md)
   - Content: PR description, testing, review notes
   - Use when: Submitting or reviewing the fix

## Common Use Cases

### Use Case 1: "My model has accuracy issues"

1. Read: [Quick Reference](ISSUE_4647_QUICK_REFERENCE.md)
2. Run: `polygraphy run model.onnx --onnxrt --trt --mark-debug /Reshape_6_output_0`
3. If issues persist: Read [Accuracy Guide](documents/issue_4647_sdpa_accuracy_guide.md)

### Use Case 2: "I want to reproduce the issue"

1. Read: [Tools README](tools/README_ISSUE_4647.md)
2. Run: `python tools/issue_4647_sdpa_reproduction.py --export --validate`
3. Run: `./tools/test_sdpa_accuracy.sh --full`

### Use Case 3: "I need to validate my model"

1. Export your model to ONNX
2. Run: `python tools/sdpa_accuracy_validator.py model.onnx --inspect`
3. Run: `./tools/test_sdpa_accuracy.sh --full`
4. Review: Generated reports in `sdpa_test_results/`

### Use Case 4: "I'm deploying to production"

1. Read: [Accuracy Guide - Best Practices](documents/issue_4647_sdpa_accuracy_guide.md#best-practices)
2. Run: Full validation with `./tools/test_sdpa_accuracy.sh --full`
3. Apply: Recommended workaround based on your requirements
4. Monitor: Implement end-to-end accuracy validation

### Use Case 5: "I'm debugging accuracy issues"

1. Run: `python tools/sdpa_accuracy_validator.py model.onnx --inspect`
2. Compare: `python tools/sdpa_accuracy_validator.py model.onnx --compare onnx.npz trt.npz`
3. Analyze: Review generated reports
4. Apply: Suggested workarounds from the tool

## Quick Command Reference

### Export and Validate
```bash
python tools/issue_4647_sdpa_reproduction.py --export --validate
```

### Run Full Test Suite
```bash
./tools/test_sdpa_accuracy.sh --full
```

### Apply Workaround (FP32)
```bash
polygraphy run model.onnx --onnxrt --trt --validate --atol 1e-3 --rtol 1e-3
```

### Apply Workaround (BF16)
```bash
polygraphy run model.onnx --onnxrt --trt --bf16 --mark-debug /Reshape_6_output_0 --validate
```

### Inspect Model
```bash
python tools/sdpa_accuracy_validator.py model.onnx --inspect
```

### Analyze Differences
```bash
python tools/sdpa_accuracy_validator.py model.onnx --compare onnx.npz trt.npz --report report.json
```

## Documentation Statistics

| File | Lines | Purpose | Audience |
|------|-------|---------|----------|
| Quick Reference | 100 | Quick fixes | End Users |
| Summary | 350 | Overview | All |
| Accuracy Guide | 550 | Comprehensive | All |
| Tools README | 450 | Tool docs | Developers |
| Reproduction Script | 380 | Reproduce issue | Developers |
| Test Suite | 350 | Automated testing | Developers |
| Validator | 320 | Diagnostics | Developers |
| **Total** | **2,500** | **Complete solution** | **All** |

## Key Concepts

### SDPA (Scaled Dot Product Attention)
- Core operation in transformer models
- Formula: `softmax(Q @ K^T / sqrt(d_k)) @ V`
- Implemented in PyTorch as `F.scaled_dot_product_attention`

### Layer Fusion
- TensorRT optimization technique
- Combines multiple operations into single kernel
- Can cause numerical differences in some cases

### Debug Tensors
- Marking tensors as outputs prevents fusion
- Improves accuracy at slight performance cost
- Primary workaround for this issue

### Tolerance Thresholds
- `atol`: Absolute tolerance (max absolute difference)
- `rtol`: Relative tolerance (max relative difference)
- Adjust based on precision and use case

## Severity Levels

| Level | Max Abs Diff | Max Rel Diff | Action |
|-------|--------------|--------------|--------|
| Negligible | < 1e-5 | < 1e-5 | None needed |
| Minor | < 1e-3 | < 1e-3 | Adjust tolerances |
| Moderate | < 1e-1 | < 1e-1 | Apply workarounds |
| Severe | > 1e-1 | > 1e-1 | Critical - use debug tensors |

## Workaround Comparison

| Method | Accuracy | Performance | Complexity | Recommended For |
|--------|----------|-------------|------------|-----------------|
| Debug Tensors | +++++ | ++++ | + | Production |
| Relaxed Tolerances | N/A | +++++ | + | Performance-critical |
| FP32 Attention | +++++ | +++ | ++ | Research |
| Builder Flags | ++++ | ++++ | +++ | Advanced users |

## Support Resources

### Documentation
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [Polygraphy Documentation](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)
- [PyTorch SDPA Docs](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

### Community
- [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
- [NVIDIA Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
- [TensorRT Discord](https://discord.gg/nvidia)

### Enterprise
- [NVIDIA AI Enterprise](https://www.nvidia.com/en-us/data-center/products/ai-enterprise/)
- [NVIDIA Support Portal](https://support.nvidia.com/)

## Version Information

- **Issue**: #4647
- **TensorRT Version**: 10.13.3.9
- **ONNX Opset**: 20
- **PyTorch Version**: 2.8.0+
- **Documentation Version**: 1.0
- **Last Updated**: December 2025

## Contributing

Found improvements or additional workarounds?

1. Test with provided tools
2. Document your findings
3. Submit PR with:
   - Description
   - Test results
   - Performance analysis

## License

All tools and documentation follow the TensorRT project license (Apache 2.0).

---

**Navigation**: [Quick Ref](ISSUE_4647_QUICK_REFERENCE.md) | [Summary](ISSUE_4647_SUMMARY.md) | [Guide](documents/issue_4647_sdpa_accuracy_guide.md) | [Tools](tools/README_ISSUE_4647.md)
