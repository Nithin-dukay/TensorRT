# TensorRT API Design Pattern: VRuntime and the Pimpl Idiom

## Overview

This document explains the design pattern used in TensorRT's public API, specifically addressing why classes like `IRuntime` use an abstract implementation class `VRuntime` instead of a concrete implementation class like `RuntimeImpl`.

## The Design Pattern

TensorRT uses a combination of two well-established design patterns:

1. **Pimpl (Pointer to Implementation) Idiom**
2. **Abstract Factory Pattern with Virtual Interface**

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Public API (NvInferRuntime.h)                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  class IRuntime : public INoCopy                     │   │
│  │  {                                                    │   │
│  │      // Public inline methods that delegate to mImpl │   │
│  │      ICudaEngine* deserializeCudaEngine(...) {       │   │
│  │          return mImpl->deserializeCudaEngine(...);   │   │
│  │      }                                                │   │
│  │  protected:                                           │   │
│  │      apiv::VRuntime* mImpl;  // Pointer to abstract  │   │
│  │  };                                                   │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                            │
                            │ delegates to
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  Abstract Interface (NvInferImpl.h)                          │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  namespace apiv {                                    │   │
│  │      class VRoot {                                   │   │
│  │          virtual ~VRoot() noexcept = default;        │   │
│  │      };                                               │   │
│  │                                                       │   │
│  │      class VRuntime : public VRoot {                 │   │
│  │          // Pure virtual methods                     │   │
│  │          virtual ICudaEngine* deserializeCudaEngine( │   │
│  │              void const*, std::size_t) noexcept = 0; │   │
│  │          virtual void setDLACore(int32_t) = 0;       │   │
│  │          // ... more virtual methods                 │   │
│  │      };                                               │   │
│  │  }                                                    │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                            │
                            │ implemented by
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  Concrete Implementation (Internal to TensorRT library)      │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  class RuntimeImpl : public apiv::VRuntime {         │   │
│  │      // Actual implementation of all virtual methods │   │
│  │      ICudaEngine* deserializeCudaEngine(             │   │
│  │          void const* blob, std::size_t size) {       │   │
│  │          // Real implementation here                 │   │
│  │      }                                                │   │
│  │      // Private member variables                     │   │
│  │      // Internal state, data structures, etc.        │   │
│  │  };                                                   │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

## Why Use VRuntime Instead of RuntimeImpl?

### 1. **API/ABI Stability Across Shared Library Boundaries**

The primary reason for this design is to maintain **binary compatibility** across different versions of TensorRT.

**Problem without VRuntime:**
```cpp
// If IRuntime directly used RuntimeImpl*
class IRuntime {
    RuntimeImpl* mImpl;  // ❌ BAD: Exposes concrete implementation
};
```

If `RuntimeImpl` changes (adding new member variables, reordering members, etc.), the **size and layout** of the class changes. This breaks **ABI compatibility**, meaning:
- Applications compiled against TensorRT v10.0 won't work with TensorRT v10.1
- Users must recompile their applications for every TensorRT update
- Different compiler versions might produce incompatible binaries

**Solution with VRuntime:**
```cpp
// IRuntime uses abstract VRuntime*
class IRuntime {
    apiv::VRuntime* mImpl;  // ✅ GOOD: Only pointer to abstract interface
};
```

Since `VRuntime` is an abstract interface with only pure virtual methods:
- Its size never changes (just a vtable pointer)
- The concrete implementation can change freely
- Binary compatibility is maintained across versions

### 2. **Separation of Interface and Implementation**

The abstract `VRuntime` class serves as a **stable contract** between:
- The public API (what users see and link against)
- The internal implementation (what TensorRT actually does)

This allows TensorRT to:
- Change internal implementation details without affecting users
- Optimize internal data structures
- Add new features without breaking existing code
- Support multiple implementations (e.g., different backends, platforms)

### 3. **Version Compatibility**

As noted in the code comments:
```cpp
//! This file contains definitions for API methods that cross the 
//! shared library boundary.
```

The `VRuntime` interface defines the **versioned API boundary**. New methods can be added to the end of the vtable without breaking compatibility:

```cpp
class VRuntime : public VRoot {
    // Original methods (TensorRT 10.0)
    virtual void setDLACore(int32_t) = 0;
    virtual int32_t getDLACore() const = 0;
    
    // New method added in TensorRT 10.7
    virtual ICudaEngine* deserializeCudaEngineV2(
        IStreamReaderV2& streamReader) noexcept = 0;
};
```

Old applications continue to work because:
- They only call methods they know about
- The vtable layout for old methods remains unchanged
- New methods are appended at the end

### 4. **Compiler Independence**

Different compilers may implement C++ features differently:
- Name mangling
- Virtual table layout
- Exception handling
- Memory alignment

By using an abstract interface with pure virtual functions, TensorRT ensures:
- Consistent vtable layout across compilers
- Predictable ABI across different toolchains
- Users can compile with different compilers than TensorRT itself

### 5. **Memory Ownership and Lifetime Management**

The pattern enforces clear ownership rules:
```cpp
// Memory allocated inside TensorRT must be freed inside TensorRT
IRuntime* runtime = createInferRuntime(logger);
// ... use runtime ...
delete runtime;  // Calls virtual destructor, properly cleans up internal state
```

The abstract interface ensures:
- Proper cleanup through virtual destructors
- No memory leaks across library boundaries
- Clear ownership semantics

## Why Not Use RuntimeImpl Directly?

If TensorRT exposed `RuntimeImpl` directly:

```cpp
// ❌ BAD DESIGN
class RuntimeImpl {
    // Internal member variables
    std::unique_ptr<InternalState> mState;
    std::vector<Plugin*> mPlugins;
    std::map<std::string, Engine*> mEngines;
    // ... many more internal details
    
public:
    ICudaEngine* deserializeCudaEngine(...);
    // ... methods
};

// Users would link against this directly
RuntimeImpl* runtime = createInferRuntime(logger);
```

**Problems:**
1. **ABI Breaks**: Any change to member variables breaks binary compatibility
2. **Size Changes**: Adding/removing members changes class size
3. **Recompilation Required**: Users must recompile for every TensorRT update
4. **Implementation Exposure**: Internal details leak into public API
5. **Compiler Dependency**: Different compilers might layout the class differently
6. **No Flexibility**: Can't swap implementations at runtime

## Benefits of the VRuntime Pattern

### ✅ **Binary Stability**
- Applications compiled once work across TensorRT updates
- No recompilation needed for minor/patch versions

### ✅ **Implementation Hiding**
- Internal details completely hidden from users
- TensorRT can refactor internals freely

### ✅ **Extensibility**
- New methods can be added without breaking old code
- Multiple implementations possible (different platforms, backends)

### ✅ **Compiler Independence**
- Works across different compilers and versions
- Consistent ABI regardless of toolchain

### ✅ **Clear Boundaries**
- Explicit separation between public API and internal implementation
- Enforces proper memory management across library boundaries

## Real-World Example

```cpp
// User code (compiled once)
#include <NvInferRuntime.h>

void loadEngine() {
    // Create runtime through factory function
    IRuntime* runtime = createInferRuntime(logger);
    
    // Call public API methods
    runtime->setDLACore(0);
    ICudaEngine* engine = runtime->deserializeCudaEngine(blob, size);
    
    // These calls go through:
    // IRuntime::method() -> mImpl->method() -> RuntimeImpl::method()
    
    delete runtime;  // Proper cleanup through virtual destructor
}
```

**What happens internally:**
1. `createInferRuntime()` creates a `RuntimeImpl` object
2. Returns it as `IRuntime*` (public interface)
3. `IRuntime` methods delegate to `mImpl` (VRuntime*)
4. `mImpl` actually points to `RuntimeImpl` (concrete implementation)
5. Virtual dispatch calls the actual implementation

## Comparison with Alternative Designs

| Design | ABI Stable | Implementation Hidden | Extensible | Overhead |
|--------|------------|----------------------|------------|----------|
| **VRuntime (Current)** | ✅ Yes | ✅ Yes | ✅ Yes | Minimal (1 virtual call) |
| Direct RuntimeImpl | ❌ No | ❌ No | ❌ No | None |
| Opaque Pointer (void*) | ✅ Yes | ✅ Yes | ❌ Limited | Requires casting |
| C API | ✅ Yes | ✅ Yes | ⚠️ Difficult | More complex |

## Conclusion

The `VRuntime` abstract class is **not meaningless** – it's a critical design element that:

1. **Maintains ABI stability** across TensorRT versions
2. **Hides implementation details** from the public API
3. **Enables version compatibility** by allowing new methods to be added
4. **Ensures compiler independence** for cross-platform compatibility
5. **Enforces proper memory management** across library boundaries

This pattern is a **best practice** for C++ library design, especially for:
- Shared libraries (DLLs/SOs)
- Long-term API stability
- Cross-compiler compatibility
- Commercial software with binary distribution

The slight overhead of one additional virtual function call is negligible compared to the benefits of binary stability and implementation flexibility.

## References

- **Pimpl Idiom**: https://en.cppreference.com/w/cpp/language/pimpl
- **API/ABI Stability**: https://community.kde.org/Policies/Binary_Compatibility_Issues_With_C%2B%2B
- **TensorRT Coding Guidelines**: See `CODING-GUIDELINES.md` in this repository
- **Shared Library Design**: "API Design for C++" by Martin Reddy

## Related Files

- `include/NvInferRuntime.h` - Public API with `IRuntime` class
- `include/NvInferImpl.h` - Abstract interface with `VRuntime` class
- `CODING-GUIDELINES.md` - TensorRT coding standards
- `CONTRIBUTING.md` - Contribution guidelines
