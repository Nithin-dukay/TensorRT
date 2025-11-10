# Changelog Entry for Issue #4502 Fix

## Version: [Next Release]

### Added

#### Documentation
- **New How-To Guide**: `tools/Polygraphy/how-to/debug_fp16_nan_issues.md`
  - Comprehensive guide for debugging FP16 NaN/Inf issues in TensorRT
  - Explains why `--trt-outputs mark all` can cause Myelin optimizer errors
  - Provides 4 alternative debugging approaches:
    1. Using `debug precision` to automatically identify layers needing FP32
    2. Using `debug reduce` to create minimal failing test cases
    3. Selective output marking to avoid Myelin errors
    4. Verifying if issues are TensorRT-specific vs. FP16 limitations
  - Includes common issues, solutions, and best practices
  - Complete example workflows and command references

- **New Example**: `tools/Polygraphy/examples/cli/debug/03_debugging_fp16_nan_issues/`
  - Detailed example demonstrating FP16 NaN debugging techniques
  - Includes sample data loader script (`loader.py`)
  - Includes check script for use with `debug reduce` (`check_nan.sh`)
  - Includes complete automated workflow script (`debug_workflow.sh`)
  - Step-by-step instructions for each debugging approach

- **Quick Reference Card**: `tools/Polygraphy/how-to/QUICK_REFERENCE_FP16_NAN.md`
  - One-page quick reference for common FP16 NaN debugging scenarios
  - Command cheat sheet
  - Decision matrix for choosing the right approach

### Updated

#### Documentation
- **`tools/Polygraphy/how-to/debug_accuracy.md`**
  - Added reference to new FP16 NaN debugging guide
  - Directs users encountering Myelin errors to specialized documentation

- **`tools/Polygraphy/how-to/work_with_reduced_precision.md`**
  - Added section on debugging NaN/Inf issues in FP16
  - Cross-references comprehensive FP16 NaN debugging guide
  - Lists key approaches for quick reference

- **`tools/Polygraphy/how-to/README.md`**
  - Updated with complete list of available how-to guides
  - Improved discoverability of documentation

### Fixed

- **Issue #4502**: Provided solution for debugging FP16 NaN issues when `--trt-outputs mark all` fails with Myelin optimizer errors
  - Users can now use `debug precision` to automatically identify layers requiring FP32
  - Users can use `debug reduce` to create minimal failing test cases
  - Users can selectively mark outputs to avoid Myelin errors while still getting layerwise insight
  - Comprehensive documentation guides users through all available approaches

### Notes

This update addresses a common pain point where users encounter NaN/Inf values in FP16 models and cannot use the standard `--trt-outputs mark all` approach due to Myelin optimizer limitations. The new documentation and tools provide multiple alternative approaches that work around these limitations while still enabling effective debugging.

**Key Benefits:**
- Reduces support burden for FP16 NaN issues
- Provides automated tools for layer precision identification
- Enables users to self-service debug complex FP16 issues
- Documents known limitations and workarounds
- Improves overall user experience with FP16 debugging

**Migration Notes:**
- No breaking changes
- All new functionality is additive
- Existing workflows continue to work as before
- Users are encouraged to try `debug precision` for FP16 NaN issues instead of `--trt-outputs mark all`

**Related Issues:**
- Fixes #4502
- Related to general FP16 debugging and reduced precision workflows

**Documentation Links:**
- [Debugging FP16 NaN Issues](tools/Polygraphy/how-to/debug_fp16_nan_issues.md)
- [Quick Reference](tools/Polygraphy/how-to/QUICK_REFERENCE_FP16_NAN.md)
- [Example](tools/Polygraphy/examples/cli/debug/03_debugging_fp16_nan_issues/)
