# TensorRT API Design Pattern: Virtual Implementation Classes

## Overview

This document explains the design pattern used in TensorRT's public API, specifically addressing the question raised in GitHub Issue #4620 about why classes like `IRuntime` use `VRuntime` as an abstract implementation class instead of directly using a concrete non-abstract class.

## The Pattern

TensorRT uses a three-layer architecture for its public API:

1. **Public Interface Layer** (`IRuntime`, `IRefitter`, `ICudaEngine`, etc.)
   - Defined in `include/NvInferRuntime.h` and `include/NvInfer.h`
   - Non-virtual inline methods that delegate to `mImpl`
   - User-facing API

2. **Virtual Interface Layer** (`VRuntime`, `VRefitter`, `VCudaEngine`, etc.)
   - Defined in `include/NvInferImpl.h` under `namespace apiv`
   - Pure virtual abstract classes
   - Provides ABI stability boundary

3. **Concrete Implementation Layer** (internal to TensorRT library)
   - Not exposed in public headers
   - Actual implementation classes that inherit from V* classes
   - Can change freely between versions

## Why This Design?

### 1. **ABI (Application Binary Interface) Compatibility**

The primary reason for this pattern is to maintain **forward and backward compatibility** of the TensorRT API and ABI across different versions.

**Problem without this pattern:**
```cpp
// If IRuntime had virtual methods directly:
class IRuntime {
public:
    virtual void setDLACore(int32_t dlaCore) = 0;
    virtual int32_t getDLACore() const = 0;
    // Adding a new method here breaks ABI!
    virtual void newMethod() = 0;  // ❌ Breaks existing compiled code
};
```

When you add, remove, or reorder virtual methods in a class, the vtable (virtual function table) layout changes, breaking binary compatibility with code compiled against the old version.

**Solution with the V* pattern:**
```cpp
// Public interface (IRuntime) - inline methods, no vtable
class IRuntime {
public:
    void setDLACore(int32_t dlaCore) noexcept {
        mImpl->setDLACore(dlaCore);  // Inline delegation
    }
protected:
    apiv::VRuntime* mImpl;  // Pointer to abstract interface
};

// Virtual interface (VRuntime) - can be extended
class VRuntime : public VRoot {
public:
    virtual void setDLACore(int32_t dlaCore) noexcept = 0;
    virtual int32_t getDLACore() const noexcept = 0;
    // New methods can be added at the end without breaking ABI
    virtual void newMethod() noexcept = 0;  // ✅ Safe to add
};
```

### 2. **API Stability**

The public interface (`IRuntime`) remains stable because:
- It has no virtual methods (no vtable)
- All methods are inline and delegate to `mImpl`
- The class layout doesn't change when new functionality is added
- Users cannot inherit from it (explicitly warned in documentation)

### 3. **Implementation Flexibility**

The concrete implementation class (hidden in the TensorRT library) can:
- Change internal data structures freely
- Optimize implementations without affecting users
- Add private helper methods
- Refactor code without breaking compatibility

### 4. **Version Compatibility**

This pattern enables:
- **Forward compatibility**: Old applications can use newer TensorRT libraries
- **Backward compatibility**: Newer applications can potentially use older libraries (within limits)
- **Plugin compatibility**: Plugins compiled against one version work with other versions

### 5. **Separation of Concerns**

- **Public API** (`IRuntime`): User-facing interface, documentation, ease of use
- **Virtual Interface** (`VRuntime`): ABI boundary, versioning control
- **Implementation**: Internal details, optimizations, platform-specific code

## Example: How It Works

```cpp
// User code
ILogger logger;
IRuntime* runtime = createInferRuntime(logger);
runtime->setDLACore(0);  // Calls inline method

// What happens internally:
// 1. createInferRuntime creates a concrete RuntimeImpl object
// 2. RuntimeImpl inherits from VRuntime
// 3. IRuntime::mImpl points to this RuntimeImpl instance
// 4. runtime->setDLACore(0) becomes mImpl->setDLACore(0)
// 5. Virtual dispatch calls RuntimeImpl::setDLACore(0)
```

## Comparison with Direct Implementation

### Without V* Pattern (Direct Implementation):
```cpp
class RuntimeImpl : public IRuntime {
    // Problem: IRuntime must have virtual methods
    // Adding methods breaks ABI
    // Changing method signatures breaks ABI
    // Reordering methods breaks ABI
};
```

### With V* Pattern (Current Design):
```cpp
// Public interface - stable, no vtable
class IRuntime {
    void method() { mImpl->method(); }
protected:
    VRuntime* mImpl;
};

// Virtual interface - extensible
class VRuntime : public VRoot {
    virtual void method() = 0;
};

// Hidden implementation - flexible
class RuntimeImpl : public VRuntime {
    void method() override { /* actual implementation */ }
};
```

## Benefits Summary

1. **ABI Stability**: Binary compatibility across versions
2. **API Stability**: Public interface doesn't change
3. **Extensibility**: New methods can be added safely
4. **Encapsulation**: Implementation details are hidden
5. **Flexibility**: Internal changes don't affect users
6. **Versioning**: Multiple versions can coexist
7. **Plugin System**: Enables stable plugin interfaces

## Related Design Patterns

This pattern is similar to:
- **Pimpl (Pointer to Implementation)**: Hides implementation details
- **Bridge Pattern**: Separates interface from implementation
- **Handle/Body Pattern**: Public handle, private body

However, TensorRT's pattern is specifically optimized for:
- Shared library ABI stability
- High-performance inline delegation
- Version compatibility in a plugin ecosystem

## Conclusion

The `VRuntime` abstract class is not meaningless—it serves as a **critical ABI stability layer** that allows TensorRT to:
- Evolve the API without breaking existing applications
- Maintain binary compatibility across versions
- Support a robust plugin ecosystem
- Hide implementation details while providing a stable interface

This design pattern is a deliberate architectural choice that prioritizes long-term API/ABI stability over simplicity, which is essential for a widely-deployed library like TensorRT that must maintain compatibility across many versions and use cases.

## References

- `include/NvInferRuntime.h`: Public API definitions
- `include/NvInferImpl.h`: Virtual interface definitions (apiv namespace)
- Warning in API: "Do not inherit from this class, as doing so will break forward-compatibility of the API and ABI."

## See Also

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [C++ ABI Compatibility](https://community.kde.org/Policies/Binary_Compatibility_Issues_With_C%2B%2B)
- [Pimpl Idiom](https://en.cppreference.com/w/cpp/language/pimpl)
