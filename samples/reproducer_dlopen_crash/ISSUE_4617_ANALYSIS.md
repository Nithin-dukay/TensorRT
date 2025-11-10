# GitHub Issue #4617: Technical Analysis and Solution

## Issue Summary

**Title**: Crash if TensorRT 10.1x is used from a dynamic library

**Affected Versions**: TensorRT 10.13, 10.14 (and likely all 10.1x versions)

**Platform**: Linux (Ubuntu 24.04.3 LTS tested, but affects all Linux distributions)

**Severity**: High - Causes application crashes on exit

## Problem Description

When TensorRT is used by a dynamic library that is loaded using `dlopen()`, the application crashes when it finishes execution. The crash occurs during program termination, specifically when TensorRT's static C++ object destructor calls `dlclose()` on `libnvinfer_builder_resource.so.10.x`.

## Root Cause Analysis

### The Destructor Ordering Problem

The issue stems from the interaction between:
1. Dynamic library loading/unloading (`dlopen`/`dlclose`)
2. Static C++ object destructors
3. glibc's implementation of destructor ordering

### Sequence of Events Leading to Crash

```
1. Application loads user library via dlopen()
   └─> User library uses TensorRT
       └─> TensorRT loads libnvinfer_builder_resource.so.10.x

2. Application calls dlclose() on user library
   └─> glibc begins unloading user library
       └─> User library's destructors run
           └─> TensorRT's static destructors run
               └─> TensorRT calls dlclose() on libnvinfer_builder_resource.so.10.x
                   └─> CRASH: Invalid memory access or double-free
```

### Why This Happens

The problem occurs because:

1. **Static Destructor Timing**: When a library is unloaded via `dlclose()`, glibc runs destructors in a specific order. Static C++ object destructors run during this phase.

2. **Nested dlclose()**: TensorRT's static destructor calls `dlclose()` on another shared library (`libnvinfer_builder_resource.so.10.x`) while the parent library is being unloaded.

3. **glibc Limitations**: glibc's dynamic linker is not designed to handle `dlclose()` calls from within destructors of libraries being unloaded. This can lead to:
   - Corrupted internal data structures
   - Double-free errors
   - Segmentation faults
   - Undefined behavior

### Code Pattern That Triggers the Bug

```cpp
// In TensorRT's internal code (simplified):
class BuilderResourceManager {
    void* resourceHandle;
    
    BuilderResourceManager() {
        resourceHandle = dlopen("libnvinfer_builder_resource.so.10.x", RTLD_LAZY);
    }
    
    ~BuilderResourceManager() {
        if (resourceHandle) {
            dlclose(resourceHandle);  // ← PROBLEM: Called from static destructor
        }
    }
};

// Static instance - destructor runs during library unload
static BuilderResourceManager gBuilderResource;
```

## Solution Approaches

### Immediate Workaround (User-Side)

Use `RTLD_NODELETE` flag when loading libraries that use TensorRT:

```cpp
// Instead of:
void* handle = dlopen("libtensorrt_user.so", RTLD_LAZY);

// Use:
void* handle = dlopen("libtensorrt_user.so", RTLD_LAZY | RTLD_NODELETE);
```

**Pros**:
- Simple one-line change
- Works immediately
- No TensorRT changes required

**Cons**:
- Library remains in memory until process exit
- Doesn't fix the root cause
- Must be applied by all users

### Recommended Fix (NVIDIA-Side)

NVIDIA should fix this in the core TensorRT library by moving the `dlclose()` call out of the static destructor. Three approaches:

#### Option 1: IBuilder Destructor (Recommended)

Move resource cleanup to the `IBuilder` destructor:

```cpp
class IBuilder {
public:
    ~IBuilder() {
        // Clean up builder resources here
        if (builderResourceHandle) {
            dlclose(builderResourceHandle);
            builderResourceHandle = nullptr;
        }
    }
};
```

**Advantages**:
- Deterministic cleanup
- Tied to object lifetime
- No static destructor issues
- Clean API design

#### Option 2: Destructor Function with Priority

Use `__attribute__((destructor))` with appropriate priority:

```cpp
__attribute__((destructor(101)))
static void cleanup_builder_resource() {
    if (builderResourceHandle) {
        dlclose(builderResourceHandle);
        builderResourceHandle = nullptr;
    }
}
```

**Advantages**:
- More control over destructor ordering
- Runs before static C++ destructors
- Explicit priority management

**Disadvantages**:
- GCC/Clang specific
- Still relies on destructor ordering

#### Option 3: Use RTLD_NODELETE When Loading

Load the resource library with `RTLD_NODELETE`:

```cpp
void* handle = dlopen("libnvinfer_builder_resource.so.10.x", 
                      RTLD_LAZY | RTLD_NODELETE);
// Never call dlclose() on this handle
```

**Advantages**:
- Simplest fix
- No destructor issues
- Minimal code changes

**Disadvantages**:
- Resource library stays in memory
- Doesn't address the design issue

## Testing Strategy

### Reproducer Test

The `reproducer_dlopen_crash` sample provides:

1. **Crash Demonstration**: Shows the bug in action
2. **Workaround Validation**: Proves `RTLD_NODELETE` fixes the issue
3. **Regression Testing**: Can verify when NVIDIA fixes the bug

### Test Execution

```bash
# Build the reproducer
cd samples/reproducer_dlopen_crash
make

# Demonstrate the crash (may crash on exit)
make run

# Demonstrate the workaround (should not crash)
make run-workaround

# Run unit tests (safe tests only)
make test

# Run all tests including crash tests
make test-all
```

### Expected Behavior After Fix

Once NVIDIA implements the fix:
- `make run` should complete without crashing
- `RTLD_NODELETE` workaround should no longer be necessary
- All unit tests should pass

## Impact Assessment

### Who Is Affected?

1. **Plugin Developers**: Creating TensorRT plugins as dynamic libraries
2. **Application Developers**: Loading TensorRT functionality dynamically
3. **Framework Integrators**: Integrating TensorRT into larger systems
4. **Service Architectures**: Microservices loading/unloading TensorRT

### Severity Justification

- **High Severity**: Causes application crashes
- **Predictable**: Occurs consistently with dlopen/dlclose pattern
- **Workaround Available**: `RTLD_NODELETE` provides temporary solution
- **Affects Production**: Impacts real-world deployments

## Related Issues and References

### Similar Issues in Other Projects

This is a common pattern in C++ libraries that use dynamic loading:

1. **CUDA Libraries**: Similar issues with cuBLAS, cuDNN when loaded dynamically
2. **OpenCV**: Had similar destructor ordering issues in older versions
3. **Boost**: Documented issues with static destructors and dlclose

### Best Practices

From the C++ community and glibc documentation:

1. **Avoid dlclose() in Destructors**: Never call `dlclose()` from static destructors
2. **Use RTLD_NODELETE**: For libraries with complex cleanup requirements
3. **Explicit Cleanup**: Provide explicit cleanup functions instead of relying on destructors
4. **Reference Counting**: Use reference counting for shared resources

### Documentation References

- [glibc Dynamic Linker](https://www.gnu.org/software/libc/manual/html_node/Dynamic-Linker.html)
- [dlopen man page](https://man7.org/linux/man-pages/man3/dlopen.3.html)
- [C++ Static Initialization Order Fiasco](https://en.cppreference.com/w/cpp/language/siof)
- [RTLD_NODELETE flag](https://man7.org/linux/man-pages/man3/dlopen.3.html)

## Recommendations

### For NVIDIA TensorRT Team

1. **Immediate**: Document the issue and workaround in release notes
2. **Short-term**: Implement Option 1 (IBuilder destructor cleanup)
3. **Long-term**: Review all static destructors for similar issues
4. **Testing**: Add automated tests for dlopen/dlclose scenarios

### For TensorRT Users

1. **Immediate**: Apply `RTLD_NODELETE` workaround
2. **Testing**: Use the reproducer to validate your environment
3. **Monitoring**: Watch for TensorRT updates that fix the issue
4. **Reporting**: Report any related issues to NVIDIA

## Conclusion

This issue represents a fundamental problem with how TensorRT manages its internal resources when used from dynamically loaded libraries. While a workaround exists, a proper fix from NVIDIA is needed to ensure robust operation in all deployment scenarios.

The recommended fix (Option 1: IBuilder destructor cleanup) aligns with C++ best practices and provides the most maintainable solution. This approach ensures deterministic cleanup tied to object lifetime rather than relying on static destructor ordering.

## Version History

- **2025-11-10**: Initial analysis and reproducer created
- **TBD**: NVIDIA fix implementation
- **TBD**: Verification and validation

## Contact

For questions or additional information:
- GitHub Issue: [#4617](https://github.com/NVIDIA/TensorRT/issues/4617)
- TensorRT Forums: [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/accelerated-computing/deep-learning/tensorrt/)
