# Quick Fix Guide for Issue #4611

## Problem

You're seeing this error:
```
AttributeError: module 'onnx' has no attribute 'mapping'. Did you mean: '_mapping'?
```

## Quick Solution

**Upgrade your onnx-graphsurgeon package:**

```bash
pip install --upgrade onnx-graphsurgeon
```

That's it! The issue is already fixed in version 0.4.0 and later.

## Why This Happens

You're using an **outdated version** of onnx-graphsurgeon with a **newer version** of ONNX.

- ONNX removed the `onnx.mapping` module in version 1.17.0+
- Old onnx-graphsurgeon versions (< 0.4.0) still tried to use it
- This causes the error you're seeing

## Verify the Fix

After upgrading, check your version:

```python
import onnx_graphsurgeon as gs
print(gs.__version__)  # Should be >= 0.4.0
```

## Alternative Solutions

### Option 1: Install from NVIDIA NGC
```bash
python3 -m pip install onnx_graphsurgeon --extra-index-url https://pypi.ngc.nvidia.com
```

### Option 2: Install from TensorRT OSS Source
```bash
git clone https://github.com/NVIDIA/TensorRT.git
cd TensorRT/tools/onnx-graphsurgeon
pip install -e .
```

### Option 3: Downgrade ONNX (Not Recommended)
```bash
pip install onnx==1.16.1
```
⚠️ **Not recommended** - Better to upgrade onnx-graphsurgeon instead.

## Still Having Issues?

1. **Check your versions:**
   ```bash
   pip show onnx onnx-graphsurgeon
   ```

2. **Ensure compatibility:**
   - onnx-graphsurgeon >= 0.4.0
   - onnx >= 1.14.0

3. **Clear pip cache:**
   ```bash
   pip cache purge
   pip install --upgrade --force-reinstall onnx-graphsurgeon
   ```

## For Super-Gradients Users

If you're using super-gradients (as shown in the original error), make sure to:

1. Upgrade onnx-graphsurgeon first:
   ```bash
   pip install --upgrade onnx-graphsurgeon
   ```

2. Then run your export code:
   ```python
   from super_gradients.training import models
   
   model = models.get('yolo_nas_l', 
                      num_classes=len(dataset_params['classes']),
                      checkpoint_path="path/to/checkpoint.pth")
   
   export_result = model.export("model.onnx")
   ```

## Technical Details

The fix replaced deprecated code:
```python
# OLD (Broken with ONNX >= 1.17)
onnx.mapping.TENSOR_TYPE_TO_NP_TYPE

# NEW (Works with all ONNX versions)
onnx.helper.tensor_dtype_to_np_dtype()
```

## Need More Help?

- See `ISSUE_4611_SUMMARY.md` for detailed technical information
- Run the test script: `python3 tools/onnx-graphsurgeon/test_onnx_mapping_fix.py`
- Check the CHANGELOG: `tools/onnx-graphsurgeon/CHANGELOG.md`
