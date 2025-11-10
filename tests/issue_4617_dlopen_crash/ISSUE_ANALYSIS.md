# Issue #4617: TensorRT 10.1x dlopen() Crash - Technical Analysis

## Problem Statement

When TensorRT 10.1x is used from a dynamic library loaded via `dlopen()`, the program crashes during exit. This crash occurs in the destructor phase when TensorRT attempts to unload `libnvinfer_builder_resource.so.10.x`.

## Root Cause Analysis

### The Destructor Ordering Problem

The crash is caused by a fundamental issue with how glibc handles destructor ordering when libraries are dynamically loaded and unloaded:

1. **Main program** calls `dlopen("libtrt_wrapper.so", RTLD_LAZY)`
2. **libtrt_wrapper.so** links against TensorRT and uses `IBuilder`
3. **TensorRT** internally loads `libnvinfer_builder_resource.so.10.x` via `dlopen()`
4. **TensorRT** registers a static C++ destructor to clean up and `dlclose()` the builder resource
5. **Main program** calls `dlclose()` on `libtrt_wrapper.so`
6. **glibc** begins unloading `libtrt_wrapper.so` and running its destructors
7. **TensorRT's static destructor** runs and calls `dlclose()` on `libnvinfer_builder_resource.so`
8. **CRASH**: The destructor ordering causes a segmentation fault

### Why This Happens

The issue stems from the interaction between:
- **Static C++ destructors**: Run in reverse order of construction, but timing is unpredictable with `dlclose()`
- **dlclose() behavior**: Immediately begins unloading the library and running destructors
- **Nested library dependencies**: TensorRT's internal library management conflicts with the parent library's unloading

### Technical Details

From the glibc perspective:
```
dlclose(libtrt_wrapper.so)
  → Run destructors for libtrt_wrapper.so
    → TensorRT static destructor runs
      → dlclose(libnvinfer_builder_resource.so)
        → Attempts to unload while parent is unloading
        → SEGFAULT due to invalid memory access
```

## Affected Versions

- TensorRT 10.13
- TensorRT 10.14
- Likely all TensorRT 10.1x versions

## Workarounds

### Workaround 1: RTLD_NODELETE (Recommended)

Use the `RTLD_NODELETE` flag when calling `dlopen()`:

```cpp
void* handle = dlopen("./libtrt_wrapper.so", RTLD_LAZY | RTLD_NODELETE);
```

**How it works**: The `RTLD_NODELETE` flag tells the dynamic linker not to unload the library when `dlclose()` is called. The library remains in memory until process exit, at which point the OS handles cleanup in the correct order.

**Pros**:
- Simple one-line change
- Completely prevents the crash
- No performance impact

**Cons**:
- Library remains in memory until process exit
- Cannot truly unload and reload the library

### Workaround 2: Skip dlclose()

Simply don't call `dlclose()` on libraries that use TensorRT:

```cpp
void* handle = dlopen("./libtrt_wrapper.so", RTLD_LAZY);
// Use the library...
// Don't call dlclose(handle)
```

**How it works**: By not calling `dlclose()`, we avoid triggering the destructor ordering issue. The OS will clean up all libraries when the process exits.

**Pros**:
- Even simpler than RTLD_NODELETE
- Guaranteed to work

**Cons**:
- Less explicit about intent
- May trigger memory leak detectors
- Cannot reload the library

### Workaround 3: RTLD_GLOBAL

Use `RTLD_GLOBAL` in combination with `RTLD_NODELETE`:

```cpp
void* handle = dlopen("./libtrt_wrapper.so", RTLD_LAZY | RTLD_GLOBAL | RTLD_NODELETE);
```

**How it works**: `RTLD_GLOBAL` makes symbols available to subsequently loaded libraries, which can help with symbol resolution in complex scenarios.

**Pros**:
- Useful when multiple libraries need to share TensorRT symbols
- Prevents the crash

**Cons**:
- Can cause symbol conflicts
- Library remains in memory

## Proposed Fix for TensorRT

The issue should be fixed in TensorRT itself. Here are the recommended approaches:

### Option 1: Move Cleanup to IBuilder Destructor

Instead of using a static C++ destructor, unload `libnvinfer_builder_resource.so` from the `IBuilder` destructor:

```cpp
class IBuilder {
public:
    virtual ~IBuilder() noexcept {
        // Unload builder resource here
        if (builderResourceHandle) {
            dlclose(builderResourceHandle);
            builderResourceHandle = nullptr;
        }
    }
};
```

**Benefits**:
- Cleanup happens at a predictable time
- No static destructor ordering issues
- Works correctly with dlopen/dlclose

### Option 2: Use __attribute__((destructor))

Use a function marked with `__attribute__((destructor))` instead of a C++ static destructor:

```cpp
__attribute__((destructor))
static void cleanup_builder_resource() {
    if (builderResourceHandle) {
        dlclose(builderResourceHandle);
        builderResourceHandle = nullptr;
    }
}
```

**Benefits**:
- More predictable execution order than C++ static destructors
- Better interaction with dlclose()
- Standard GCC/Clang attribute

### Option 3: Reference Counting

Implement proper reference counting for the builder resource library:

```cpp
class BuilderResourceManager {
    static int refCount;
    static void* handle;
    
public:
    static void addRef() {
        if (refCount++ == 0) {
            handle = dlopen("libnvinfer_builder_resource.so", RTLD_LAZY);
        }
    }
    
    static void release() {
        if (--refCount == 0 && handle) {
            dlclose(handle);
            handle = nullptr;
        }
    }
};
```

**Benefits**:
- Handles multiple IBuilder instances correctly
- Clean separation of concerns
- Thread-safe with proper locking

## Testing

This test suite includes:

1. **test.cpp**: Basic reproducer that demonstrates the crash
2. **test_with_workaround.cpp**: Demonstrates the RTLD_NODELETE workaround
3. **test_dlopen_scenarios.cpp**: Comprehensive unit tests for various scenarios
4. **trt_wrapper.cpp/h**: Minimal TensorRT wrapper library

### Running Tests

```bash
# Build all tests
make

# Run basic test (will crash)
make run

# Run with workaround (no crash)
make run-with-workaround

# Run comprehensive unit tests
make test
```

## Impact Assessment

### Severity: High

- Affects all applications that dynamically load TensorRT-using libraries
- Causes program crashes on exit
- No clean workaround without code changes

### Affected Use Cases

1. **Plugin systems**: Applications that load TensorRT-using plugins via dlopen()
2. **Dynamic model loading**: Systems that load/unload inference engines dynamically
3. **Testing frameworks**: Test harnesses that load libraries for testing
4. **Hot-reloading**: Development environments with hot-reload functionality

## Recommendations

### For TensorRT Users (Short-term)

1. Use `RTLD_NODELETE` flag when loading TensorRT-using libraries
2. Avoid calling `dlclose()` on TensorRT-using libraries
3. Document this limitation in your application

### For NVIDIA TensorRT Team (Long-term)

1. Implement one of the proposed fixes (preferably Option 1 or 2)
2. Add regression tests for dlopen/dlclose scenarios
3. Document the issue and workarounds in release notes
4. Consider backporting the fix to TensorRT 10.x releases

## References

- [dlopen man page](https://man7.org/linux/man-pages/man3/dlopen.3.html)
- [glibc Destructor Ordering](https://sourceware.org/glibc/wiki/Destructor_Ordering)
- [GCC Function Attributes](https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html)
- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)

## Conclusion

This is a serious issue that affects real-world use cases. While workarounds exist, the proper fix should be implemented in TensorRT itself to ensure robust behavior in all scenarios. The recommended fix is to move the cleanup logic from static destructors to either the `IBuilder` destructor or a function marked with `__attribute__((destructor))`.
