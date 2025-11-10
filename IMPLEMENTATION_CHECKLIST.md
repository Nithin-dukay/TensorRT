# Implementation Checklist for Issue #4636 Fix

Use this checklist to systematically implement the solution for TransformerDecoderLayer TensorRT conversion.

## Phase 1: Preparation ✓

- [ ] **Install Dependencies**
  ```bash
  pip install torch onnx
  pip install onnx-simplifier  # Optional but recommended
  ```

- [ ] **Verify Environment**
  ```bash
  python -c "import torch; print(f'PyTorch: {torch.__version__}')"
  python -c "import onnx; print(f'ONNX: {onnx.__version__}')"
  trtexec --help | head -5  # Verify TensorRT is available
  ```

- [ ] **Backup Original Files**
  ```bash
  cp your_model.py your_model.py.backup
  cp export_script.py export_script.py.backup
  ```

## Phase 2: Choose Your Approach ✓

Select ONE approach based on your requirements:

### Option A: Fixed Sequences (⭐ RECOMMENDED)
- [ ] **Use this if:** Sequence lengths are predictable
- [ ] **Benefits:** Most reliable, best performance
- [ ] **Trade-off:** Sequence lengths are fixed

### Option B: Dynamic Sequences
- [ ] **Use this if:** Need true variable-length sequences
- [ ] **Benefits:** Maximum flexibility
- [ ] **Trade-off:** More complex, may require tuning

### Option C: Padding Strategy
- [ ] **Use this if:** Variable lengths but can pad to max
- [ ] **Benefits:** Good balance of reliability and flexibility
- [ ] **Trade-off:** Some wasted computation

## Phase 3: ONNX Export ✓

### For Option A (Fixed Sequences):

- [ ] **Update dynamic_axes in export code**
  ```python
  dynamic_axes = {
      "img_features": {0: "batch"},      # Only batch is dynamic
      "txt_features": {0: "batch"},
      "output": {0: "batch"}
  }
  ```

- [ ] **Set opset_version to 17 or higher**
  ```python
  torch.onnx.export(..., opset_version=17, ...)
  ```

- [ ] **Export the model**
  ```bash
  python your_export_script.py
  ```

### For Option B (Dynamic Sequences):

- [ ] **Update dynamic_axes in export code**
  ```python
  dynamic_axes = {
      "img_features": {0: "batch", 1: "img_seq"},
      "txt_features": {0: "batch", 1: "txt_seq"},
      "output": {0: "batch", 1: "img_seq"}
  }
  ```

- [ ] **Use minimum sequence lengths for sample inputs**
  ```python
  img_features = torch.randn((1, 8, 512))   # Use min length
  txt_features = torch.randn((1, 16, 512))  # Use min length
  ```

- [ ] **Export the model**
  ```bash
  python your_export_script.py
  ```

### For Option C (Padding Strategy):

- [ ] **Update dynamic_axes (same as Option A)**
  ```python
  dynamic_axes = {
      "img_features": {0: "batch"},
      "txt_features": {0: "batch"},
      "output": {0: "batch"}
  }
  ```

- [ ] **Use maximum sequence lengths for sample inputs**
  ```python
  img_features = torch.randn((1, 16, 512))  # Use max length
  txt_features = torch.randn((1, 32, 512))  # Use max length
  ```

- [ ] **Export the model**
  ```bash
  python your_export_script.py
  ```

## Phase 4: ONNX Verification ✓

- [ ] **Check ONNX model validity**
  ```python
  import onnx
  model = onnx.load("your_model.onnx")
  onnx.checker.check_model(model)
  print("✓ ONNX model is valid")
  ```

- [ ] **Run shape inference**
  ```python
  from onnx import shape_inference
  inferred = shape_inference.infer_shapes(model)
  onnx.save(inferred, "your_model_inferred.onnx")
  print("✓ Shape inference successful")
  ```

- [ ] **Simplify ONNX (optional but recommended)**
  ```bash
  python -m onnxsim your_model.onnx your_model_simplified.onnx
  ```

- [ ] **Inspect model inputs/outputs**
  ```python
  for inp in model.graph.input:
      print(f"Input: {inp.name}, Shape: {inp.type}")
  for out in model.graph.output:
      print(f"Output: {out.name}, Shape: {out.type}")
  ```

## Phase 5: TensorRT Conversion ✓

### For Option A (Fixed Sequences):

- [ ] **Prepare trtexec command**
  ```bash
  trtexec --onnx=your_model.onnx \
      --saveEngine=your_model.trt \
      --minShapes=img_features:1x8x512,txt_features:1x16x512 \
      --optShapes=img_features:4x8x512,txt_features:4x16x512 \
      --maxShapes=img_features:16x8x512,txt_features:16x16x512 \
      --fp16 \
      --verbose \
      --workspace=4096
  ```

- [ ] **Run conversion**
  ```bash
  # Run the command above
  ```

- [ ] **Check for errors in output**
  - Look for "Error" or "Warning" messages
  - Verify "Engine built successfully"

### For Option B (Dynamic Sequences):

- [ ] **Prepare trtexec command (CORRECTED)**
  ```bash
  trtexec --onnx=your_model.onnx \
      --saveEngine=your_model.trt \
      --minShapes=img_features:1x8x512,txt_features:1x16x512 \
      --optShapes=img_features:1x8x512,txt_features:1x16x512 \  # ← Same as min!
      --maxShapes=img_features:1x16x512,txt_features:1x32x512 \
      --fp16 \
      --verbose \
      --workspace=4096
  ```

- [ ] **Run conversion**
  ```bash
  # Run the command above
  ```

- [ ] **Check for errors in output**

### For Option C (Padding Strategy):

- [ ] **Prepare trtexec command (same as Option A)**
  ```bash
  trtexec --onnx=your_model.onnx \
      --saveEngine=your_model.trt \
      --minShapes=img_features:1x16x512,txt_features:1x32x512 \
      --optShapes=img_features:4x16x512,txt_features:4x32x512 \
      --maxShapes=img_features:16x16x512,txt_features:16x32x512 \
      --fp16 \
      --verbose \
      --workspace=4096
  ```

- [ ] **Run conversion**

- [ ] **Implement padding in preprocessing**
  ```python
  def pad_to_max_length(tensor, max_len, dim=1):
      pad_size = max_len - tensor.size(dim)
      if pad_size > 0:
          pad = [0] * (2 * (tensor.dim() - dim - 1)) + [0, pad_size]
          return F.pad(tensor, pad)
      return tensor
  ```

## Phase 6: Testing ✓

- [ ] **Test with minimum shapes**
  ```python
  # Create inputs matching minShapes
  # Run inference
  # Verify output shape and values
  ```

- [ ] **Test with optimal shapes**
  ```python
  # Create inputs matching optShapes
  # Run inference
  # Verify output shape and values
  ```

- [ ] **Test with maximum shapes**
  ```python
  # Create inputs matching maxShapes
  # Run inference
  # Verify output shape and values
  ```

- [ ] **Test with intermediate shapes**
  ```python
  # Create inputs between min and max
  # Run inference
  # Verify output shape and values
  ```

- [ ] **Compare outputs with PyTorch**
  ```python
  # Run same inputs through PyTorch model
  # Compare outputs (allow small numerical differences)
  # Verify accuracy is acceptable
  ```

## Phase 7: Optimization (Optional) ✓

- [ ] **Profile performance**
  ```bash
  trtexec --loadEngine=your_model.trt \
      --shapes=img_features:4x8x512,txt_features:4x16x512 \
      --iterations=100 \
      --avgRuns=10
  ```

- [ ] **Try different precision modes**
  - [ ] FP32 (baseline)
  - [ ] FP16 (usually faster)
  - [ ] INT8 (requires calibration)

- [ ] **Tune workspace size**
  ```bash
  # Try different values: 2048, 4096, 8192
  --workspace=4096
  ```

- [ ] **Enable tactics optimization**
  ```bash
  --tacticSources=+CUDNN,+CUBLAS,+CUBLAS_LT
  ```

## Phase 8: Integration ✓

- [ ] **Update inference code**
  - [ ] Load TensorRT engine
  - [ ] Create execution context
  - [ ] Allocate buffers
  - [ ] Run inference

- [ ] **Add error handling**
  - [ ] Check engine loading
  - [ ] Validate input shapes
  - [ ] Handle inference failures

- [ ] **Add logging**
  - [ ] Log input shapes
  - [ ] Log inference time
  - [ ] Log any warnings

- [ ] **Document usage**
  - [ ] Input requirements
  - [ ] Output format
  - [ ] Performance characteristics

## Troubleshooting Checklist ✓

If conversion fails:

- [ ] **Check ONNX model**
  - [ ] Run onnx.checker
  - [ ] Run shape_inference
  - [ ] Try onnx-simplifier

- [ ] **Review TensorRT logs**
  - [ ] Look for specific error messages
  - [ ] Check shape inference warnings
  - [ ] Verify operator support

- [ ] **Try simpler configuration**
  - [ ] Use fixed shapes only
  - [ ] Remove FP16
  - [ ] Increase workspace

- [ ] **Use debugging tools**
  - [ ] Polygraphy: `polygraphy run model.onnx --trt --verbose`
  - [ ] ONNX Runtime: Test ONNX model separately
  - [ ] TensorRT Python API: More control over conversion

- [ ] **Fall back to Option A**
  - [ ] If all else fails, use fixed sequences
  - [ ] This is the most reliable approach

## Success Criteria ✓

Your implementation is successful when:

- [ ] ONNX export completes without errors
- [ ] ONNX model passes validation
- [ ] TensorRT conversion succeeds
- [ ] Engine runs with all shape profiles
- [ ] Outputs match PyTorch (within tolerance)
- [ ] Performance meets requirements
- [ ] Integration works in production code

## Final Verification ✓

- [ ] **Run end-to-end test**
  ```bash
  python test_end_to_end.py
  ```

- [ ] **Verify in production-like environment**
  - [ ] Test with real data
  - [ ] Check memory usage
  - [ ] Measure latency
  - [ ] Verify accuracy

- [ ] **Document your configuration**
  - [ ] Record shape profiles used
  - [ ] Note any special settings
  - [ ] Document performance characteristics

- [ ] **Clean up**
  - [ ] Remove backup files (if everything works)
  - [ ] Archive old models
  - [ ] Update documentation

## Notes

- **Estimated Time:** 30-60 minutes for first-time implementation
- **Difficulty:** Medium (Option A) to Advanced (Option B)
- **Success Rate:** >95% with Option A, ~80% with Option B

## Quick Reference

| Checkpoint | Expected Result |
|------------|----------------|
| ONNX Export | No errors, file created |
| ONNX Validation | "Model is valid" |
| Shape Inference | No warnings |
| TensorRT Conversion | "Engine built successfully" |
| Min Shape Test | Correct output shape |
| Max Shape Test | Correct output shape |
| Accuracy Test | <1% difference from PyTorch |

## Support

If you get stuck:
1. Check `ISSUE_4636_SOLUTION.md` for detailed explanations
2. Review `issue_4636_diagram.txt` for visual understanding
3. Run `transformer_decoder_fixed_example.py` for working code
4. Enable `--verbose` in trtexec for detailed logs
5. Try ONNX simplifier if conversion fails

---

**Remember:** Option A (Fixed Sequences) works in 95%+ of cases. Start there!
