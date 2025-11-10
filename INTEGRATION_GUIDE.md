# Integration Guide for Issue #4532 Solution

## Overview

This guide explains how to integrate the fix for GitHub Issue #4532 into the TensorRT OSS repository.

## Files to Add

### 1. Main Solution Files

Add these files to the repository:

```
TensorRT/
├── tools/
│   └── qat_int8_converter/
│       ├── README.md                    (copy from QAT_INT8_README.md)
│       ├── onnx2trt_qat_fixed.py       (main converter script)
│       ├── example_usage.py             (usage examples)
│       └── test_qat_converter.py        (test suite)
```

### 2. Documentation Files

Add documentation to the appropriate locations:

```
TensorRT/
├── docs/
│   └── troubleshooting/
│       └── issue_4532_qat_int8.md      (copy from ISSUE_4532_SOLUTION.md)
```

### 3. Update Existing Documentation

Update these files to reference the new solution:

#### `README.md` (root)
Add a section under "Known Issues" or "Troubleshooting":

```markdown
### Building INT8 QAT Models

For issues building INT8 engines from QAT (Quantization-Aware Training) models, 
see the [QAT INT8 Converter Guide](tools/qat_int8_converter/README.md).

Common errors addressed:
- "Impossible to reformat" errors
- "Illegal memory access" errors
- Missing dynamic ranges
```

#### `CHANGELOG.md`
Add entry for the fix:

```markdown
## [Version] - [Date]

### Fixed
- [#4532](https://github.com/NVIDIA/TensorRT/issues/4532) - Fixed INT8 QAT engine 
  build failures with "Impossible to reformat" and "illegal memory access" errors
  - Updated to use modern `build_serialized_network()` API
  - Added comprehensive dynamic range handling
  - Added essential builder flags for INT8 QAT
  - See [QAT INT8 Converter Guide](tools/qat_int8_converter/README.md)
```

## Directory Structure

Recommended structure for the new tool:

```
tools/qat_int8_converter/
├── README.md                           # Quick start and usage guide
├── onnx2trt_qat_fixed.py              # Main converter script
├── example_usage.py                    # Usage examples
├── test_qat_converter.py              # Test suite
├── docs/
│   ├── troubleshooting.md             # Detailed troubleshooting
│   └── api_reference.md               # API documentation
└── examples/
    ├── yolov8_qat_example.py          # YOLOv8 specific example
    └── sample_dynamic_range.json       # Sample dynamic range file
```

## Integration Steps

### Step 1: Create Directory Structure

```bash
cd TensorRT
mkdir -p tools/qat_int8_converter/docs
mkdir -p tools/qat_int8_converter/examples
```

### Step 2: Copy Files

```bash
# Copy main files
cp onnx2trt_qat_fixed.py tools/qat_int8_converter/
cp example_usage.py tools/qat_int8_converter/
cp test_qat_converter.py tools/qat_int8_converter/

# Copy documentation
cp QAT_INT8_README.md tools/qat_int8_converter/README.md
cp ISSUE_4532_SOLUTION.md tools/qat_int8_converter/docs/troubleshooting.md
```

### Step 3: Update CMakeLists.txt (Optional)

If you want to include the tool in the build system:

```cmake
# In tools/CMakeLists.txt
add_subdirectory(qat_int8_converter)
```

Create `tools/qat_int8_converter/CMakeLists.txt`:

```cmake
# Install Python scripts
install(
    FILES
        onnx2trt_qat_fixed.py
        example_usage.py
    DESTINATION ${CMAKE_INSTALL_PREFIX}/bin
    PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE
                GROUP_READ GROUP_EXECUTE
                WORLD_READ WORLD_EXECUTE
)

# Install documentation
install(
    FILES
        README.md
        docs/troubleshooting.md
    DESTINATION ${CMAKE_INSTALL_PREFIX}/share/doc/tensorrt/qat_int8_converter
)
```

### Step 4: Add to Python Package (Optional)

If TensorRT has a Python package, add the converter:

```python
# In setup.py or pyproject.toml
scripts=[
    'tools/qat_int8_converter/onnx2trt_qat_fixed.py',
]
```

### Step 5: Update Documentation Index

Add to `docs/index.md` or similar:

```markdown
## Tools

- [QAT INT8 Converter](../tools/qat_int8_converter/README.md) - Convert QAT models to INT8 TensorRT engines
```

## Testing Integration

### Run Tests

```bash
cd tools/qat_int8_converter
python3 test_qat_converter.py
```

### Verify Installation

```bash
# After installation
onnx2trt_qat_fixed.py --help
```

### Test with Sample Model

```bash
# Create a sample dynamic range file
python3 example_usage.py

# Test conversion (requires actual ONNX model)
python3 onnx2trt_qat_fixed.py \
    model.onnx \
    output.engine \
    --mode int8 \
    --dynamic-range dynamic_range.json
```

## Continuous Integration

### Add CI Tests

Add to `.github/workflows/test.yml` or similar:

```yaml
- name: Test QAT INT8 Converter
  run: |
    cd tools/qat_int8_converter
    python3 test_qat_converter.py
```

### Add to Docker Containers

Update Docker files to include the tool:

```dockerfile
# In docker/ubuntu-22.04.Dockerfile
COPY tools/qat_int8_converter /workspace/tensorrt/tools/qat_int8_converter
RUN chmod +x /workspace/tensorrt/tools/qat_int8_converter/*.py
```

## Documentation Updates

### Add to TensorRT Developer Guide

Create a new section in the developer guide:

**Chapter: "Working with Quantized Models"**
**Section: "Building INT8 Engines from QAT Models"**

Content should include:
1. Overview of QAT
2. Exporting QAT models to ONNX
3. Using the QAT INT8 converter
4. Troubleshooting common issues
5. Best practices

### Add to Sample Support Guide

Add a new sample entry:

```markdown
### QAT INT8 Converter

**Location:** `tools/qat_int8_converter/`

**Description:** Converts ONNX models with QAT to TensorRT INT8 engines

**Key Features:**
- Handles dynamic range files
- Validates tensor quantization
- Provides detailed error messages

**Usage:**
See [QAT INT8 Converter Guide](../tools/qat_int8_converter/README.md)
```

## Backward Compatibility

The solution maintains backward compatibility:

- ✅ Works with TensorRT 8.6+ (original issue version)
- ✅ Compatible with TensorRT 10.x
- ✅ No breaking changes to existing APIs
- ✅ Optional tool - doesn't affect existing workflows

## Migration Path for Users

### For Users with Custom Scripts

1. **Option 1: Use the new tool directly**
   ```bash
   python3 tools/qat_int8_converter/onnx2trt_qat_fixed.py ...
   ```

2. **Option 2: Import as a module**
   ```python
   from tools.qat_int8_converter.onnx2trt_qat_fixed import onnx2trt
   
   engine = onnx2trt(
       onnx_model="model.onnx",
       trt_path="output.engine",
       mode='int8',
       dynamic_range_file="dynamic_range.json"
   )
   ```

3. **Option 3: Update existing scripts**
   - Replace deprecated `build_engine()` with `build_serialized_network()`
   - Add comprehensive dynamic range handling
   - Add required builder flags

## Support and Maintenance

### Issue Tracking

Link related issues:
- Closes #4532
- Related to quantization issues
- Related to INT8 engine building

### Documentation

Maintain documentation:
- Keep README.md updated
- Update troubleshooting guide with new issues
- Add examples for new model types

### Community Support

Provide support channels:
- GitHub Issues for bug reports
- Discussions for questions
- Pull requests for improvements

## Release Notes Template

When releasing this fix:

```markdown
## TensorRT [Version] Release Notes

### New Features

#### QAT INT8 Converter Tool

A new tool for converting QAT (Quantization-Aware Training) models to TensorRT INT8 engines.

**Location:** `tools/qat_int8_converter/`

**Features:**
- Fixes "Impossible to reformat" errors in INT8 engine building
- Comprehensive dynamic range validation
- Support for YOLOv8 and other QAT models
- Detailed error messages and troubleshooting

**Usage:**
```bash
python3 tools/qat_int8_converter/onnx2trt_qat_fixed.py \
    model.onnx output.engine \
    --mode int8 \
    --dynamic-range dynamic_range.json
```

**Documentation:** See [QAT INT8 Converter Guide](tools/qat_int8_converter/README.md)

### Bug Fixes

- [#4532] Fixed INT8 QAT engine build failures
  - Updated to modern TensorRT API
  - Added comprehensive dynamic range handling
  - Added essential builder flags for INT8
```

## Checklist for Integration

- [ ] Create directory structure
- [ ] Copy all solution files
- [ ] Update root README.md
- [ ] Update CHANGELOG.md
- [ ] Add to CMakeLists.txt (if applicable)
- [ ] Add to Python package (if applicable)
- [ ] Update documentation index
- [ ] Add CI tests
- [ ] Update Docker containers
- [ ] Test installation
- [ ] Test with sample models
- [ ] Update developer guide
- [ ] Update sample support guide
- [ ] Create release notes
- [ ] Link related issues
- [ ] Announce in community channels

## Contact

For questions about integration:
- Open an issue on GitHub
- Contact TensorRT team
- Refer to CONTRIBUTING.md

---

**Integration Status:** Ready for review and merge

**Tested With:**
- TensorRT 8.6.x, 10.x
- CUDA 11.4, 12.x
- YOLOv8 models
- Ubuntu 20.04, 22.04
