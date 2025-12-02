# SDPA Issue #4647 - Complete Solution Package

## 📋 Overview

This directory contains a complete solution package for GitHub Issue #4647: "ONNX and TensorRT output different for SDPA models". The package includes tools, documentation, and scripts to diagnose, fix, and validate the issue.

## 🚀 Quick Start

**New to this issue?** Start here:
1. Read [QUICKSTART.md](QUICKSTART.md) (5 minutes)
2. Run `python reproduce_issue.py` to see the problem
3. Run `python export_sdpa_model.py --explicit-ops` to fix it
4. Run `python validate_sdpa_accuracy.py --onnx-model sdpa_model.onnx` to validate

## 📁 File Structure

```
sdpa_issue_4647/
├── INDEX.md                          # This file - navigation guide
├── README.md                         # Main documentation and overview
├── QUICKSTART.md                     # 5-minute quick start guide
├── ISSUE_SUMMARY.md                  # Executive summary of the issue
├── TECHNICAL_ANALYSIS.md             # Deep technical analysis
├── requirements.txt                  # Python dependencies
│
├── reproduce_issue.py                # Reproduce the original issue
├── export_sdpa_model.py              # Export models with fixes
├── validate_sdpa_accuracy.py         # Validate accuracy
└── test_all_configurations.sh        # Comprehensive test suite
```

## 📚 Documentation Guide

### For Different Audiences

#### 🎯 I just want to fix my model (5 minutes)
→ Read [QUICKSTART.md](QUICKSTART.md)

#### 📊 I need to understand the issue
→ Read [ISSUE_SUMMARY.md](ISSUE_SUMMARY.md)

#### 🔬 I want deep technical details
→ Read [TECHNICAL_ANALYSIS.md](TECHNICAL_ANALYSIS.md)

#### 📖 I want comprehensive documentation
→ Read [README.md](README.md)

## 🛠️ Tools and Scripts

### 1. reproduce_issue.py
**Purpose:** Reproduce the exact issue from GitHub #4647

**Usage:**
```bash
python reproduce_issue.py
```

**Output:** `sdpa_visal.onnx` (model with the issue)

**When to use:** To understand the problem or verify the issue exists

---

### 2. export_sdpa_model.py
**Purpose:** Export SDPA models with improved TensorRT compatibility

**Usage:**
```bash
# Recommended: Export with explicit operations
python export_sdpa_model.py --explicit-ops --output my_model.onnx

# Alternative: Export with fused operations (problematic)
python export_sdpa_model.py --fused --output my_model.onnx
```

**Output:** ONNX model file

**When to use:** When converting your PyTorch SDPA model to ONNX

---

### 3. validate_sdpa_accuracy.py
**Purpose:** Validate accuracy between ONNX Runtime and TensorRT

**Usage:**
```bash
python validate_sdpa_accuracy.py \
    --onnx-model model.onnx \
    --input-shapes "query:[8,1,16,1008,72],key:[8,1,16,1008,72],value:[8,1,16,1008,72]" \
    --precision fp32 \
    --tolerance "abs=1e-3,rel=1e-3"
```

**Output:** Validation report with accuracy metrics

**When to use:** After exporting to verify accuracy

---

### 4. test_all_configurations.sh
**Purpose:** Run comprehensive tests across all configurations

**Usage:**
```bash
./test_all_configurations.sh
```

**Output:** Test results in `test_results/` directory

**When to use:** For thorough validation or debugging

## 🎯 Common Workflows

### Workflow 1: Fix an Existing Model

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Modify your export code to use explicit operations
# (See QUICKSTART.md for code examples)

# 3. Export your model
python export_sdpa_model.py --explicit-ops --output my_model.onnx

# 4. Validate
python validate_sdpa_accuracy.py --onnx-model my_model.onnx
```

### Workflow 2: Reproduce and Understand the Issue

```bash
# 1. Reproduce the issue
python reproduce_issue.py

# 2. Test with polygraphy (if available)
polygraphy run sdpa_visal.onnx --onnxrt --trt --validate

# 3. Apply workaround
polygraphy run sdpa_visal.onnx --onnxrt --trt --validate \
    --mark-debug /Reshape_6_output_0

# 4. Compare results
```

### Workflow 3: Comprehensive Testing

```bash
# Run all tests
./test_all_configurations.sh

# Review results
ls -la test_results/
cat test_results/*.log
```

## 📊 Solution Comparison

| Solution | Accuracy | Performance | Ease of Use | Recommendation |
|----------|----------|-------------|-------------|----------------|
| **Explicit Ops** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ✅ **Best Choice** |
| Debug Tensors | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ | ⚠️ For debugging |
| Strict Types | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ | ⚠️ Advanced users |
| FP32 Only | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐ | ⚠️ Validation only |

## 🔍 Troubleshooting Guide

### Issue: "Module not found" errors
**Solution:** `pip install -r requirements.txt`

### Issue: TensorRT not available
**Solution:** Install TensorRT or use NVIDIA's container
```bash
docker pull nvcr.io/nvidia/tensorrt:25.10-py3
```

### Issue: Large accuracy differences persist
**Solution:**
1. Verify you're using explicit operations
2. Check input shapes match your use case
3. Try marking debug tensors
4. Review TECHNICAL_ANALYSIS.md

### Issue: Performance is too slow
**Solution:**
1. Profile with `trtexec --dumpProfile`
2. Consider mixed precision (FP32 attention, FP16 elsewhere)
3. Optimize other parts of the model
4. Review performance vs accuracy tradeoffs

## 📈 Success Metrics

Your implementation is successful when:
- ✅ Max absolute difference < 1e-3
- ✅ Max relative difference < 1e-2
- ✅ Mismatch rate < 1%
- ✅ Performance meets your requirements
- ✅ Validated with real data

## 🔗 External Resources

- **TensorRT Documentation**: https://docs.nvidia.com/deeplearning/tensorrt/
- **ONNX-TensorRT**: https://github.com/onnx/onnx-tensorrt
- **TensorRT Forums**: https://forums.developer.nvidia.com/c/ai/tensorrt/
- **PyTorch SDPA**: https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html

## 🤝 Contributing

Found an improvement or additional solution? Please contribute:
1. Test your solution thoroughly
2. Document the approach
3. Submit a pull request
4. Reference issue #4647

## 📝 Version History

- **v1.0** (Dec 2025): Initial release
  - Reproduction script
  - Export tool with explicit operations
  - Validation script
  - Comprehensive documentation

## 📧 Support

Need help?
1. Check the documentation in this directory
2. Review TECHNICAL_ANALYSIS.md for details
3. Post on TensorRT forums
4. Reference GitHub Issue #4647

## ⚖️ License

This solution package is part of the TensorRT OSS project and follows the same Apache 2.0 license.

---

**Quick Links:**
- [Quick Start](QUICKSTART.md) - Get started in 5 minutes
- [Issue Summary](ISSUE_SUMMARY.md) - Executive overview
- [Technical Analysis](TECHNICAL_ANALYSIS.md) - Deep dive
- [Main README](README.md) - Complete documentation

**Status:** ✅ Resolved with workarounds
**Last Updated:** December 2, 2025
