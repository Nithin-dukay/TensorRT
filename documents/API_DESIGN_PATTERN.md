# TensorRT API Design Pattern: Understanding the VRuntime Implementation Layer

## Overview

This document explains the design pattern used in TensorRT's public API, specifically addressing why classes like `IRuntime` use `VRuntime` as an abstract implementation layer instead of directly using a concrete implementation class like `RuntimeImpl`.

## The Problem Being Solved

TensorRT is distributed as a **shared library** (.so on Linux, .dll on Windows) that must maintain:

1. **Binary Compatibility (ABI Stability)**: Applications compiled against one version of TensorRT should work with newer versions without recompilation
2. **API Stability**: The public interface should remain stable across versions
3. **Implementation Flexibility**: Internal implementation details should be changeable without breaking existing applications
4. **Cross-Compiler Compatibility**: The library must work with different compilers and standard library versions

## The Three-Layer Architecture

TensorRT uses a sophisticated three-layer architecture:

```
┌─────────────────────────────────────────────────────────┐
│  Layer 1: Public API (IRuntime)                         │
│  - Pure virtual interface                               │
│  - Defined in NvInferRuntime.h                          │
│  - Used by application developers                       │
│  - Contains inline methods that delegate to mImpl       │
└─────────────────────────────────────────────────────────┘
                          │
                          │ mImpl pointer
                          ▼
┌─────────────────────────────────────────────────────────┐
│  Layer 2: Virtual Implementation (VRuntime)             │
│  - Abstract interface for shared library boundary       │
│  - Defined in NvInferImpl.h                             │
│  - Crosses the shared library boundary safely           │
│  - Pure virtual methods (no inline implementations)     │
└─────────────────────────────────────────────────────────┘
                          │
                          │ Implemented by
                          ▼
┌─────────────────────────────────────────────────────────┐
│  Layer 3: Concrete Implementation (RuntimeImpl)         │
│  - Actual implementation inside TensorRT library        │
│  - Not exposed in public headers                        │
│  - Can change freely between versions                   │
│  - Contains all the actual logic and data members       │
└─────────────────────────────────────────────────────────┘
```

## Why VRuntime Exists: The Key Reasons

### 1. **ABI Stability Across Shared Library Boundaries**

When a function call crosses a shared library boundary, the calling convention, vtable layout, and object layout must be stable. The `VRuntime` layer provides this stability:

```cpp
// In NvInferRuntime.h (Public API)
class IRuntime : public INoCopy
{
public:
    void setDLACore(int32_t dlaCore) noexcept
    {
        mImpl->setDLACore(dlaCore);  // Inline delegation
    }
    
protected:
    apiv::VRuntime* mImpl;  // Pointer to implementation
};

// In NvInferImpl.h (Implementation Interface)
class VRuntime : public VRoot
{
public:
    virtual void setDLACore(int32_t dlaCore) noexcept = 0;
    // ... other virtual methods
};
```

**Why this matters:**
- The `IRuntime` object layout is simple and stable (just a pointer)
- Adding new methods to `IRuntime` doesn't change the object size
- The vtable of `VRuntime` is inside the shared library
- Applications only see the stable `IRuntime` interface

### 2. **Version Compatibility**

The `VRuntime` layer allows TensorRT to add new functionality while maintaining backward compatibility:

```cpp
// TensorRT 10.7 adds a new method
class VRuntime : public VRoot
{
    // ... existing methods ...
    
    // Added in TensorRT version 10.7
    virtual nvinfer1::ICudaEngine* deserializeCudaEngineV2(
        IStreamReaderV2& streamReader) noexcept = 0;
};
```

**How it works:**
- New methods are added at the end of the vtable
- Old applications don't call the new methods
- The version number is checked at runtime via `createInferRuntime_INTERNAL`
- The library can provide appropriate implementations based on the version

### 3. **Avoiding C++ ABI Issues**

Direct use of a concrete `RuntimeImpl` class would expose several ABI hazards:

**Problem with direct implementation:**
```cpp
// BAD: This would break ABI stability
class RuntimeImpl : public IRuntime
{
private:
    std::string mTempDirectory;        // std::string layout varies by compiler
    std::vector<Plugin*> mPlugins;     // std::vector layout varies by STL version
    int32_t mDlaCore;
    ILogger* mLogger;
    // ... many more data members
};
```

**Issues:**
- Different compilers implement `std::string` and `std::vector` differently
- Adding/removing/reordering data members changes object size
- Inline methods would be compiled into the application
- Virtual method order in vtable could change

**Solution with VRuntime:**
```cpp
// GOOD: VRuntime is pure virtual, no data members
class VRuntime : public VRoot
{
public:
    virtual void setDLACore(int32_t dlaCore) noexcept = 0;
    // All methods are pure virtual
};

// RuntimeImpl is hidden inside the library
// (not in public headers)
class RuntimeImpl : public VRuntime
{
private:
    // Can use any data structures
    // Can change freely between versions
    std::string mTempDirectory;
    std::vector<Plugin*> mPlugins;
    int32_t mDlaCore;
    ILogger* mLogger;
    // ...
};
```

### 4. **Separation of Interface from Implementation**

This is a sophisticated application of the **Bridge Pattern** and **PImpl Idiom**:

- **IRuntime**: The abstraction (what users see)
- **VRuntime**: The implementor interface (how it crosses the boundary)
- **RuntimeImpl**: The concrete implementor (actual implementation)

### 5. **Factory Function with Version Checking**

The creation process ensures version compatibility:

```cpp
// Public inline function (compiled into application)
inline IRuntime* createInferRuntime(ILogger& logger) noexcept
{
    return static_cast<IRuntime*>(
        createInferRuntime_INTERNAL(&logger, NV_TENSORRT_VERSION)
    );
}

// Internal C function (inside shared library)
extern "C" TENSORRTAPI void* createInferRuntime_INTERNAL(
    void* logger, int32_t version) noexcept;
```

**Benefits:**
- Version number is passed to the library
- Library can check compatibility
- Returns a pointer to the implementation
- Uses C linkage to avoid C++ name mangling issues

## Comparison: With vs Without VRuntime

### Without VRuntime (Hypothetical - Would Not Work Well)

```cpp
// BAD DESIGN: Direct implementation
class RuntimeImpl : public IRuntime
{
public:
    void setDLACore(int32_t dlaCore) noexcept override;
    // ... all methods implemented here
    
private:
    // All data members exposed in header
    std::string mTempDirectory;
    std::vector<Plugin*> mPlugins;
    // ...
};

// Factory
IRuntime* createInferRuntime(ILogger& logger)
{
    return new RuntimeImpl(logger);  // Exposes implementation details
}
```

**Problems:**
- ❌ Object size changes when data members are added/removed
- ❌ Vtable layout changes when methods are reordered
- ❌ STL types have different layouts across compilers
- ❌ Cannot add new methods without breaking ABI
- ❌ Implementation details are exposed in public headers

### With VRuntime (Actual Design - Correct)

```cpp
// GOOD DESIGN: Three-layer architecture

// Layer 1: Public API (in header)
class IRuntime : public INoCopy
{
public:
    void setDLACore(int32_t dlaCore) noexcept
    {
        mImpl->setDLACore(dlaCore);  // Inline delegation
    }
protected:
    apiv::VRuntime* mImpl;  // Stable pointer
};

// Layer 2: Virtual interface (in header)
class VRuntime : public VRoot
{
public:
    virtual void setDLACore(int32_t dlaCore) noexcept = 0;
};

// Layer 3: Concrete implementation (NOT in header, inside library)
class RuntimeImpl : public VRuntime
{
public:
    void setDLACore(int32_t dlaCore) noexcept override
    {
        mDlaCore = dlaCore;  // Actual implementation
    }
private:
    // Hidden from users
    std::string mTempDirectory;
    std::vector<Plugin*> mPlugins;
    int32_t mDlaCore;
    // ...
};
```

**Benefits:**
- ✅ Stable ABI: Only pointer size matters
- ✅ Can add methods to VRuntime at the end
- ✅ Implementation can use any data structures
- ✅ Works across different compilers
- ✅ Implementation details are hidden
- ✅ Can change implementation without recompiling applications

## Real-World Example

Here's how it works in practice:

```cpp
// Application code (compiled with TensorRT 10.5 headers)
#include "NvInferRuntime.h"

void myFunction()
{
    ILogger logger;
    
    // Create runtime - calls into shared library
    IRuntime* runtime = createInferRuntime(logger);
    
    // Call method - inline delegation to mImpl
    runtime->setDLACore(0);  // Becomes: runtime->mImpl->setDLACore(0)
    
    // The actual implementation is inside the TensorRT library
    // Application only sees the stable interface
}
```

**What happens:**
1. `createInferRuntime` calls `createInferRuntime_INTERNAL` in the library
2. Library creates a `RuntimeImpl` object (concrete implementation)
3. Returns it as `IRuntime*` (public interface)
4. `IRuntime::setDLACore` is inline, delegates to `mImpl->setDLACore`
5. Virtual dispatch calls `RuntimeImpl::setDLACore` inside the library

## Additional Benefits

### 1. **Encapsulation**
- Implementation details are completely hidden
- Users cannot accidentally depend on internal structures
- Reduces compilation dependencies

### 2. **Testing**
- Can create mock implementations of `VRuntime` for testing
- Can swap implementations at runtime

### 3. **Plugin Architecture**
- Different implementations can be loaded dynamically
- `loadRuntime()` method can load alternative implementations

### 4. **Memory Management**
- Objects are allocated and freed within the same library
- Avoids heap corruption from different allocators

## Conclusion

The `VRuntime` layer is **not redundant** - it's a critical architectural component that:

1. **Enables ABI stability** across TensorRT versions
2. **Allows safe crossing** of shared library boundaries
3. **Prevents C++ ABI issues** with different compilers and STL versions
4. **Supports version compatibility** and feature additions
5. **Hides implementation details** completely from users
6. **Follows best practices** for shared library design

This pattern is commonly used in professional C++ libraries that need to maintain binary compatibility, including:
- Qt (QPrivate pattern)
- LLVM/Clang
- Many commercial SDKs

While it adds a layer of indirection, the benefits for a production library like TensorRT far outweigh the minimal performance cost of one extra virtual function call.

## References

- **PImpl Idiom**: https://en.cppreference.com/w/cpp/language/pimpl
- **Bridge Pattern**: Design Patterns: Elements of Reusable Object-Oriented Software
- **C++ ABI Stability**: https://community.kde.org/Policies/Binary_Compatibility_Issues_With_C%2B%2B
- TensorRT Coding Guidelines: See `CODING-GUIDELINES.md` in this repository

## Related Files

- `include/NvInferRuntime.h` - Public API definitions (IRuntime)
- `include/NvInferImpl.h` - Implementation interface definitions (VRuntime)
- `CODING-GUIDELINES.md` - TensorRT coding standards
