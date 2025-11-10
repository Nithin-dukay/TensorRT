# Test Plan for NMS Fix (Issue #4579)

## Overview
This document outlines the testing strategy for the fix to the NonMaxSuppression (NMS) operator importer that resolves the "Device to shape host node should not be folded into myelin" error.

## Test Environment
- **Platform**: Jetson AGX Orin (64 GB) or similar NVIDIA GPU platform
- **TensorRT Version**: 10.4 or later
- **CUDA Version**: 12.6.68 or compatible
- **Operating System**: Ubuntu 22.04 or compatible

## Test Cases

### Test Case 1: SSDMobilenetV1 Model (Primary Issue)
**Objective**: Verify that the original failing model now builds successfully

**Steps**:
1. Download the model:
   ```bash
   wget https://zenodo.org/record/4735652/files/ssd_mobilenet_v1_coco_2018_01_28.onnx
   ```

2. Build TensorRT engine:
   ```bash
   /usr/src/tensorrt/bin/trtexec \
     --onnx=ssd_mobilenet_v1_coco_2018_01_28.onnx \
     --saveEngine=mbnet.engine \
     --verbose \
     --inputIOFormats=fp32:hwc \
     --outputIOFormats=fp32:hwc \
     --minShapes=image_tensor:0:1x300x300x3 \
     --optShapes=image_tensor:0:4x300x300x3 \
     --maxShapes=image_tensor:0:8x300x300x3
   ```

3. Verify ONNX model with onnxruntime:
   ```bash
   polygraphy run ssd_mobilenet_v1_coco_2018_01_28.onnx --onnxrt
   ```

**Expected Results**:
- ✅ Engine builds successfully without errors
- ✅ No "Device to shape host node should not be folded into myelin" error
- ✅ Engine file is created (mbnet.engine)
- ✅ Verbose log shows successful NMS layer creation

**Success Criteria**:
- Exit code: 0
- Engine file size: > 0 bytes
- Log contains: "Engine built successfully"

---

### Test Case 2: NMS with Constant INT64 Input
**Objective**: Verify handling of INT64 constant max_output_boxes_per_class

**Test ONNX Graph**:
```python
import onnx
from onnx import helper, TensorProto
import numpy as np

# Create a simple NMS test graph
boxes = helper.make_tensor_value_info('boxes', TensorProto.FLOAT, [1, 100, 4])
scores = helper.make_tensor_value_info('scores', TensorProto.FLOAT, [1, 10, 100])

# Constant max_output_boxes_per_class (INT64)
max_output = helper.make_tensor('max_output', TensorProto.INT64, [], [100])

# NMS node
nms_node = helper.make_node(
    'NonMaxSuppression',
    inputs=['boxes', 'scores', 'max_output'],
    outputs=['selected_indices'],
    center_point_box=0
)

graph = helper.make_graph(
    [nms_node],
    'nms_test_int64',
    [boxes, scores],
    [helper.make_tensor_value_info('selected_indices', TensorProto.INT64, [None, 3])],
    [max_output]
)

model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 11)])
onnx.save(model, 'nms_test_int64.onnx')
```

**Expected Results**:
- ✅ Model builds successfully
- ✅ INT64 value is correctly clamped to INT32 range
- ✅ No Shuffle layer created for constant input

---

### Test Case 3: NMS with Constant INT32 Input
**Objective**: Verify handling of INT32 constant max_output_boxes_per_class

**Test ONNX Graph**: Similar to Test Case 2, but with INT32 type

**Expected Results**:
- ✅ Model builds successfully
- ✅ INT32 value is used directly
- ✅ No Shuffle layer created for constant input

---

### Test Case 4: NMS with Dynamic Input
**Objective**: Verify that dynamic inputs still work correctly (backward compatibility)

**Test ONNX Graph**:
```python
# Create NMS with dynamic max_output_boxes_per_class
max_output_input = helper.make_tensor_value_info('max_output', TensorProto.INT64, [])

nms_node = helper.make_node(
    'NonMaxSuppression',
    inputs=['boxes', 'scores', 'max_output'],
    outputs=['selected_indices'],
    center_point_box=0
)

graph = helper.make_graph(
    [nms_node],
    'nms_test_dynamic',
    [boxes, scores, max_output_input],
    [helper.make_tensor_value_info('selected_indices', TensorProto.INT64, [None, 3])]
)
```

**Expected Results**:
- ✅ Model builds successfully
- ✅ Dynamic path is used (convertToScalar + ElementWise + Cast)
- ✅ Runtime inference works correctly with different max_output values

---

### Test Case 5: NMS with Unsqueeze Chain
**Objective**: Verify the specific pattern that caused the original issue

**Test ONNX Graph**:
```python
# Create the problematic pattern: Constant → Unsqueeze → NMS
max_output_1d = helper.make_tensor('max_output_1d', TensorProto.INT64, [1], [100])

unsqueeze_node = helper.make_node(
    'Unsqueeze',
    inputs=['max_output_1d'],
    outputs=['max_output_0d'],
    axes=[0]  # Unsqueeze to 0D
)

nms_node = helper.make_node(
    'NonMaxSuppression',
    inputs=['boxes', 'scores', 'max_output_0d'],
    outputs=['selected_indices'],
    center_point_box=0
)

graph = helper.make_graph(
    [unsqueeze_node, nms_node],
    'nms_test_unsqueeze',
    [boxes, scores],
    [helper.make_tensor_value_info('selected_indices', TensorProto.INT64, [None, 3])],
    [max_output_1d]
)
```

**Expected Results**:
- ✅ Model builds successfully
- ✅ No Myelin fusion error
- ✅ Unsqueeze output is recognized as constant weight
- ✅ Direct constant creation is used

---

### Test Case 6: Edge Cases

#### 6.1: Max INT32 Value
**Input**: max_output_boxes_per_class = 2147483647 (INT32_MAX)
**Expected**: Value is accepted without overflow

#### 6.2: INT64 Value Exceeding INT32 Range
**Input**: max_output_boxes_per_class = 9223372036854775807 (INT64_MAX)
**Expected**: Value is clamped to INT32_MAX (2147483647)

#### 6.3: Negative Value
**Input**: max_output_boxes_per_class = -100
**Expected**: Value is clamped to INT32_MIN or handled appropriately

#### 6.4: Zero Value
**Input**: max_output_boxes_per_class = 0
**Expected**: Valid input, NMS returns empty results

---

## Verification Steps

### 1. Build Verification
```bash
cd /vercel/sandbox
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=/path/to/tensorrt/lib -DTRT_OUT_DIR=$(pwd)/out
make -j$(nproc)
```

**Expected**: Clean build with no compilation errors

### 2. Parser Library Check
```bash
ls -lh build/out/libnvonnxparser.so*
```

**Expected**: Library files are created

### 3. Integration Test
Run trtexec with the fixed parser on all test models

### 4. Performance Comparison
Compare engine build time and inference performance:
- Before fix: May fail or have suboptimal performance
- After fix: Should build successfully with optimal performance

---

## Regression Testing

### Models to Test
1. ✅ SSDMobilenetV1 (primary issue)
2. ✅ SSDMobilenetV2
3. ✅ EfficientDet (D0-D7)
4. ✅ YOLO v3/v4/v5 (if using ONNX NMS)
5. ✅ Faster R-CNN
6. ✅ Mask R-CNN
7. ✅ RetinaNet

### Verification Points
- All models build successfully
- No new errors introduced
- Performance is maintained or improved
- Output correctness is preserved

---

## Success Metrics

### Functional
- ✅ SSDMobilenetV1 builds without Myelin fusion error
- ✅ All test cases pass
- ✅ No regression in existing functionality

### Performance
- ✅ Engine build time: No significant increase
- ✅ Inference latency: No degradation
- ✅ Memory usage: No increase

### Code Quality
- ✅ Code follows TensorRT coding guidelines
- ✅ Proper error handling
- ✅ Clear comments explaining the fix
- ✅ No compiler warnings

---

## Known Limitations

1. **Dynamic Inputs**: The optimization only applies to constant weights. Dynamic inputs still use the original path.
2. **Type Support**: Only INT32 and INT64 types are explicitly handled. Other types will fall back to the original path.
3. **Scalar Requirement**: The input must be a scalar (volume = 1). Non-scalar inputs will fail with an error.

---

## Rollback Plan

If issues are discovered:
1. Revert the changes to `onnxOpImporters.cpp`
2. Restore original `convertToScalar` path for all inputs
3. Document the issue for future investigation

---

## Documentation Updates

After successful testing:
1. Update CHANGELOG.md with fix description
2. Add entry to known issues (resolved)
3. Update ONNX operator support documentation
4. Create GitHub issue comment with test results

---

## Conclusion

This comprehensive test plan ensures that the fix for Issue #4579 is thoroughly validated across multiple scenarios, edge cases, and real-world models. The fix should resolve the Myelin fusion error while maintaining backward compatibility and performance.
