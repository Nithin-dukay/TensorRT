# Response to GitHub Issue #4620: Meaning of Virtual Class Implementation

## Question Summary

> Why do classes like IRuntime use VRuntime as implementation instead of directly using a non-abstract class like RuntimeImpl? What is the meaning of using this abstract class as implementation class?

## Answer

The `VRuntime` abstract class is **not meaningless**—it serves as a **critical ABI (Application Binary Interface) stability layer** that is essential for TensorRT's architecture. This design pattern enables TensorRT to maintain binary compatibility across different versions while allowing the API to evolve.

## The Three-Layer Architecture

TensorRT uses a three-layer design pattern:

```
User Code
    ↓
IRuntime (Public Interface)
    ↓ (inline delegation via mImpl pointer)
VRuntime (Virtual Interface - ABI Boundary)
    ↓ (virtual dispatch)
RuntimeImpl (Concrete Implementation - Hidden)
```

### Layer 1: Public Interface (`IRuntime`)
- **Location**: `include/NvInferRuntime.h`
- **Purpose**: User-facing API
- **Key Feature**: No virtual methods, only inline wrappers
- **Example**:
```cpp
class IRuntime : public INoCopy {
public:
    void setDLACore(int32_t dlaCore) noexcept {
        mImpl->setDLACore(dlaCore);  // Inline delegation
    }
protected:
    apiv::VRuntime* mImpl;
};
```

### Layer 2: Virtual Interface (`VRuntime`)
- **Location**: `include/NvInferImpl.h` (namespace `apiv`)
- **Purpose**: ABI stability boundary
- **Key Feature**: Pure virtual methods that can be extended
- **Example**:
```cpp
class VRuntime : public VRoot {
public:
    virtual void setDLACore(int32_t dlaCore) noexcept = 0;
    virtual int32_t getDLACore() const noexcept = 0;
    // New methods can be added here safely
};
```

### Layer 3: Concrete Implementation (`RuntimeImpl`)
- **Location**: Internal to TensorRT library (not in public headers)
- **Purpose**: Actual implementation
- **Key Feature**: Can change freely between versions

## Why This Design?

### 1. **ABI Compatibility** (Primary Reason)

**Problem without VRuntime:**
```cpp
// If IRuntime had virtual methods directly:
class IRuntime {
    virtual void method1() = 0;
    virtual void method2() = 0;
    // Adding a new method breaks ABI! ❌
    virtual void method3() = 0;  // Vtable layout changes
};
```

When you add, remove, or reorder virtual methods, the vtable (virtual function table) layout changes, breaking binary compatibility with code compiled against the old version.

**Solution with VRuntime:**
```cpp
// IRuntime has no vtable (no virtual methods)
class IRuntime {
    void method1() { mImpl->method1(); }  // Inline
    void method2() { mImpl->method2(); }  // Inline
    void method3() { mImpl->method3(); }  // Can add safely! ✅
protected:
    VRuntime* mImpl;
};

// VRuntime can be extended at the end
class VRuntime {
    virtual void method1() = 0;
    virtual void method2() = 0;
    virtual void method3() = 0;  // Added at end, safe! ✅
};
```

### 2. **Forward and Backward Compatibility**

This pattern enables:
- **Old applications** to work with **new TensorRT libraries**
- **New applications** to potentially work with **older libraries** (within limits)
- **Plugins** compiled against one version to work with other versions

### 3. **Implementation Flexibility**

The hidden `RuntimeImpl` class can:
- Change internal data structures without affecting users
- Add private helper methods
- Optimize implementations
- Use platform-specific code

### 4. **API Stability**

The public `IRuntime` interface remains stable because:
- It has no vtable (no virtual methods)
- All methods are inline and delegate to `mImpl`
- The class layout doesn't change when new functionality is added
- Users are explicitly warned not to inherit from it

## Real-World Impact

### Without This Pattern:
```
TensorRT 10.0: User compiles app
TensorRT 10.1: Adds new virtual method
Result: User's app crashes or behaves incorrectly ❌
```

### With This Pattern:
```
TensorRT 10.0: User compiles app
TensorRT 10.1: Adds new method to VRuntime (at end)
Result: User's app continues to work perfectly ✅
```

## Comparison with Direct Implementation

| Aspect | Direct Implementation | V* Pattern (TensorRT) |
|--------|----------------------|----------------------|
| ABI Stability | ❌ Breaks on changes | ✅ Maintained |
| API Evolution | ❌ Limited | ✅ Flexible |
| Binary Compatibility | ❌ Fragile | ✅ Robust |
| Implementation Hiding | ❌ Exposed | ✅ Hidden |
| Version Compatibility | ❌ Poor | ✅ Excellent |

## Code Example

See the complete working example in `documents/design_pattern_example.cpp` which demonstrates:
1. Why direct implementation is problematic
2. How the V* pattern solves the problem
3. How to add new methods safely

## Related Design Patterns

This pattern is similar to:
- **Pimpl (Pointer to Implementation)**: Hides implementation details
- **Bridge Pattern**: Separates interface from implementation
- **Handle/Body Pattern**: Public handle, private body

However, TensorRT's pattern is specifically optimized for shared library ABI stability in a plugin ecosystem.

## Conclusion

The `VRuntime` abstract class is **essential** for TensorRT's architecture. It:

1. ✅ Provides ABI stability across versions
2. ✅ Enables API evolution without breaking existing code
3. ✅ Hides implementation details
4. ✅ Supports a robust plugin ecosystem
5. ✅ Allows internal optimizations without affecting users

**The meaning of VRuntime**: It's the **ABI stability boundary** that allows TensorRT to evolve while maintaining compatibility with existing applications and plugins.

## Documentation

For more details, see:
- `documents/DESIGN_PATTERN_EXPLANATION.md` - Comprehensive explanation
- `documents/design_pattern_example.cpp` - Working code example
- `include/NvInferRuntime.h` - Public API with warning: "Do not inherit from this class, as doing so will break forward-compatibility of the API and ABI."

## References

- [C++ ABI Compatibility Issues](https://community.kde.org/Policies/Binary_Compatibility_Issues_With_C%2B%2B)
- [Pimpl Idiom](https://en.cppreference.com/w/cpp/language/pimpl)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
