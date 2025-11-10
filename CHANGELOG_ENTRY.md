# Changelog Entry for Issue #4502 Fix

## Added

### Documentation
- **New How-To Guide**: `tools/Polygraphy/how-to/debug_fp16_nan_issues.md`
  - Comprehensive guide for debugging FP16 NaN issues in TensorRT
  - Provides alternative debugging strategies when `--trt-outputs mark all` fails with Myelin errors
  - Includes three alternative approaches: binary search with selective output marking, automated model reduction, and manual subgraph extraction
  - Covers common patterns, solutions, and advanced techniques
  - Includes troubleshooting section for Myelin optimizer errors

- **Quick Reference**: `tools/Polygraphy/how-to/QUICK_REFERENCE_FP16_NAN.md`
  - Quick command reference for debugging FP16 NaN issues
  - Summarizes the three solution paths with example commands

### Examples
- **New Example**: `tools/Polygraphy/examples/cli/run/09_debugging_fp16_nan_outputs/`
  - Complete tutorial demonstrating FP16 NaN debugging workflow
  - Includes `generate_model.py` to create a model exhibiting FP16 numerical issues
  - Includes `precision_constraints.py` showing how to apply precision constraints
  - Demonstrates all three alternative debugging approaches
  - Shows how to fix NaN issues with precision constraints

## Updated

### Documentation
- **Updated**: `tools/Polygraphy/how-to/debug_accuracy.md`
  - Added new section "Are You Using Reduced Precision?" to the debugging workflow
  - Added new section "Is It A NaN Issue?" with validation commands
  - Integrated FP16 NaN debugging into the main accuracy debugging flowchart
  - Added reference to the comprehensive FP16 NaN debugging guide

- **Updated**: `tools/Polygraphy/how-to/work_with_reduced_precision.md`
  - Added dedicated section "NaN/Inf Issues in FP16" under "Debugging accuracy failures"
  - Explained why FP16 is more susceptible to NaN/Inf values
  - Added validation command examples
  - Added reference to the comprehensive FP16 NaN debugging guide

## Fixed

- **Issue #4502**: Addressed the problem where `--trt-outputs mark all` fails with Myelin optimizer error when debugging FP16 NaN outputs
  - Documented why the error occurs (layer fusion disabling, Myelin incompatibilities)
  - Provided three alternative debugging strategies that work around the limitation
  - Added comprehensive documentation and practical examples
  - Users can now successfully debug FP16 NaN issues without relying on `--trt-outputs mark all`

## Notes

This fix addresses a common pain point when debugging FP16 models in TensorRT. The Myelin optimizer error (`[myelinBuilderUtils.cpp::operator()::751] Error Code 2`) occurs because marking all outputs can prevent certain optimizations. The new documentation provides robust alternatives that allow users to:

1. Identify problematic layers causing NaN values
2. Work around Myelin optimizer limitations
3. Apply targeted precision constraints to fix NaN issues
4. Maintain good performance by only constraining necessary layers to FP32

The solution is backward compatible and doesn't require any code changes to Polygraphy itself - it's purely documentation and examples that leverage existing Polygraphy functionality in new ways.
