# TensorRT API Design Pattern: Understanding the IRuntime/VRuntime Architecture

## Overview

This document explains the design pattern used in TensorRT's public API, specifically addressing why classes like `IRuntime` use abstract classes like `VRuntime` as their implementation instead of directly using concrete implementation classes.

## The Pattern: Three-Layer Architecture

TensorRT uses a three-layer architecture for its public API:

```
┌─────────────────────────────────────────────────────────────┐
│  Layer 1: Public API Interface (IRuntime)                   │
│  - Defined in: include/NvInferRuntime.h                     │
│  - What users interact with                                 │
│  - Contains inline methods that delegate to mImpl           │
└─────────────────────────────────────────────────────────────┘
                            │
                            │ mImpl pointer
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  Layer 2: Virtual Interface (VRuntime)                      │
│  - Defined in: include/NvInferImpl.h (namespace apiv)       │
│  - Pure virtual interface                                   │
│  - Defines the contract across library boundaries           │
└─────────────────────────────────────────────────────────────┘
                            │
                            │ implements
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  Layer 3: Concrete Implementation (RuntimeImpl)             │
│  - Defined in: Closed-source TensorRT library               │
│  - Actual implementation of functionality                   │
│  - Can change between versions without breaking ABI         │
└─────────────────────────────────────────────────────────────┘
```

## Why This Pattern?

### 1. **ABI (Application Binary Interface) Stability**

The primary reason for this pattern is to maintain **ABI compatibility** across different versions of TensorRT.

**Problem without this pattern:**
```cpp
// BAD: Direct implementation
class IRuntime {
private:
    std::vector<int> mDevices;      // Size changes with std library version
    std::string mTempDir;            // Layout changes with compiler
    SomeNewFeature* mNewFeature;    // Adding this breaks ABI!
};
```

If the implementation class layout changes (new members, reordering, etc.), all client code must be recompiled. This breaks binary compatibility.

**Solution with VRuntime pattern:**
```cpp
// GOOD: Stable ABI
class IRuntime {
protected:
    apiv::VRuntime* mImpl;  // Single pointer - size never changes!
};
```

The size and layout of `IRuntime` never changes because it only contains a single pointer to `VRuntime`. The actual implementation can change freely without affecting the ABI.

### 2. **Forward Compatibility**

The warning in the code states:
```cpp
//! \warning Do not inherit from this class, as doing so will 
//! break forward-compatibility of the API and ABI.
```

This pattern ensures that:
- New methods can be added to `VRuntime` without breaking existing code
- The implementation can evolve independently
- Client code compiled against one version works with newer library versions

### 3. **Shared Library Boundary**

From `NvInferImpl.h`:
```cpp
//! This file contains definitions for API methods that cross the 
//! shared library boundary. These methods must not be called 
//! directly by applications; they should only be called through 
//! the API classes.
```

The `VRuntime` interface defines a stable contract for crossing the shared library boundary between:
- User application (compiled separately)
- TensorRT shared library (libnvinfer.so / nvinfer.dll)

### 4. **Version Independence**

The pattern allows TensorRT to:
- Change internal implementation details
- Add new features to the concrete implementation
- Optimize internal data structures
- Fix bugs in the implementation

All without requiring users to recompile their applications.

## Code Example

### Public API (IRuntime)
```cpp
// include/NvInferRuntime.h
class IRuntime : public INoCopy
{
public:
    virtual ~IRuntime() noexcept = default;

    void setDLACore(int32_t dlaCore) noexcept
    {
        mImpl->setDLACore(dlaCore);  // Delegates to VRuntime
    }

    int32_t getDLACore() const noexcept
    {
        return mImpl->getDLACore();  // Delegates to VRuntime
    }

protected:
    apiv::VRuntime* mImpl;  // Pointer to implementation
};
```

### Virtual Interface (VRuntime)
```cpp
// include/NvInferImpl.h
namespace apiv
{
    class VRoot
    {
    public:
        virtual ~VRoot() noexcept = default;
    };

    class VRuntime : public VRoot
    {
    public:
        virtual IRuntime* getPImpl() noexcept = 0;
        virtual void setDLACore(int32_t dlaCore) noexcept = 0;
        virtual int32_t getDLACore() const noexcept = 0;
        virtual int32_t getNbDLACores() const noexcept = 0;
        // ... more virtual methods
        
        // New methods can be added here in future versions
        virtual nvinfer1::ICudaEngine* deserializeCudaEngineV2(
            IStreamReaderV2& streamReader) noexcept = 0;  // Added in v10.7
    };
}
```

### Concrete Implementation (Hidden)
```cpp
// In closed-source TensorRT library
class RuntimeImpl : public apiv::VRuntime
{
public:
    IRuntime* getPImpl() noexcept override { return mPublicInterface; }
    
    void setDLACore(int32_t dlaCore) noexcept override 
    {
        mDlaCore = dlaCore;
        // ... actual implementation
    }
    
    int32_t getDLACore() const noexcept override 
    {
        return mDlaCore;
    }
    
private:
    IRuntime* mPublicInterface;
    int32_t mDlaCore;
    std::vector<Device> mDevices;  // Can change without breaking ABI
    std::unique_ptr<PluginRegistry> mRegistry;  // Can add new members
    // ... implementation details
};
```

## Factory Function

The runtime is created through a factory function that crosses the library boundary:

```cpp
// Public API
inline IRuntime* createInferRuntime(ILogger& logger) noexcept
{
    return static_cast<IRuntime*>(
        createInferRuntime_INTERNAL(&logger, NV_TENSORRT_VERSION)
    );
}

// Internal C entry point (crosses library boundary)
extern "C" TENSORRTAPI void* createInferRuntime_INTERNAL(
    void* logger, int32_t version) noexcept;
```

The factory function in the TensorRT library:
1. Creates a `RuntimeImpl` instance
2. Returns it as an `IRuntime*`
3. The `IRuntime::mImpl` points to the `RuntimeImpl` (as `VRuntime*`)

## Benefits Summary

| Benefit | Description |
|---------|-------------|
| **ABI Stability** | Client code doesn't need recompilation when TensorRT updates |
| **Binary Compatibility** | Same compiled application works with different TensorRT versions |
| **Implementation Hiding** | Internal details remain proprietary and can change freely |
| **Extensibility** | New methods can be added to VRuntime without breaking existing code |
| **Version Safety** | Version checking at runtime prevents incompatibilities |

## Why Not Use RuntimeImpl Directly?

If TensorRT used a concrete `RuntimeImpl` class directly:

```cpp
// BAD APPROACH
class RuntimeImpl : public IRuntime
{
private:
    int32_t mDlaCore;
    std::vector<Device> mDevices;
    // ... many implementation details
};
```

**Problems:**
1. **ABI Breaks**: Any change to member variables breaks ABI
2. **No Hiding**: Implementation details would be exposed in headers
3. **Recompilation Required**: Users must recompile for every TensorRT update
4. **Version Lock-in**: Application tied to specific TensorRT version
5. **No Flexibility**: Can't optimize or refactor internal structures

## Related Patterns

This pattern is similar to:
- **Pimpl (Pointer to Implementation)**: Hides implementation details
- **Bridge Pattern**: Separates interface from implementation
- **Abstract Factory**: Creates objects through interfaces

But with an additional layer (`VRuntime`) specifically for ABI stability across shared library boundaries.

## Conclusion

The `IRuntime` → `VRuntime` → `RuntimeImpl` pattern is a sophisticated design that:
- Maintains ABI stability across TensorRT versions
- Enables forward compatibility
- Hides proprietary implementation details
- Allows independent evolution of the library

This is **not** unnecessary abstraction—it's a critical design pattern for maintaining a stable, professional API in a shared library that evolves over time while supporting millions of deployed applications.

## References

- `include/NvInferRuntime.h` - Public API definitions
- `include/NvInferImpl.h` - Virtual interface definitions (apiv namespace)
- TensorRT Developer Guide - API compatibility section
