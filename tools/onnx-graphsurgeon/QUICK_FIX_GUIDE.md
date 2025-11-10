# Quick Fix Guide for "ModuleNotFoundError: No module named 'onnx.mapping'"

## 🚨 Error You're Seeing

```
AttributeError: module 'onnx' has no attribute 'mapping'. Did you mean: '_mapping'?
```

## ✅ Quick Fix (Choose One)

### Fix 1: Update onnx-graphsurgeon (Recommended)

```bash
pip install --upgrade onnx-graphsurgeon --extra-index-url https://pypi.ngc.nvidia.com
```

### Fix 2: Install from TensorRT Repository

```bash
git clone https://github.com/NVIDIA/TensorRT.git
cd TensorRT/tools/onnx-graphsurgeon
pip install .
```

### Fix 3: Use Compatible ONNX Version

```bash
pip install "onnx>=1.12.0,<1.15.0"
```

## 🔍 Verify the Fix

```bash
python -c "import onnx_graphsurgeon as gs; import onnx; print(f'✅ onnx-graphsurgeon: {gs.__version__}'); print(f'✅ ONNX: {onnx.__version__}')"
```

## 📚 Need More Help?

- **Detailed Troubleshooting**: See [TROUBLESHOOTING.md](./TROUBLESHOOTING.md)
- **Version Compatibility**: See [docs/COMPATIBILITY.md](./docs/COMPATIBILITY.md)
- **Check Installation**: Run `python check_installation.py`

## 🎯 Why This Happens

You have an old version of `onnx-graphsurgeon` (< 0.4.0) with a new version of ONNX (>= 1.15.0). The old code uses `onnx.mapping` which was removed in newer ONNX versions.

## 📋 Required Versions

- **onnx-graphsurgeon**: >= 0.4.0 (current: 0.5.8)
- **ONNX**: >= 1.14.0, <= 1.16.1
- **Python**: >= 3.10 (recommended)

---

**Still having issues?** Open an issue at https://github.com/NVIDIA/TensorRT/issues
