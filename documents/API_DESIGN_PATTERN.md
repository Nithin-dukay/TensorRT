# TensorRT API Design Pattern: Understanding the IRuntime/VRuntime Architecture

## Overview

This document explains the design pattern used in TensorRT's public API, specifically addressing the question: **"Why do classes like IRuntime use VRuntime as implementation instead of directly using a non-abstract class like RuntimeImpl?"**

## The Design Pattern

TensorRT uses a **three-layer architecture** for its public API:

```
┌─────────────────────────────────────────────────────────────┐
│  Layer 1: Public API Interface (IRuntime)                   │
│  - Pure virtual interface exposed to users                  │
│  - Inline methods that delegate to mImpl                    │
│  - Stable ABI across TensorRT versions                      │
└──────────────────────┬──────────────────────────────────────┘
                       │ mImpl pointer
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  Layer 2: Abstract Implementation Interface (VRuntime)      │
│  - Pure virtual interface for implementation                │
│  - Inherits from VRoot                                      │
│  - Allows version-specific implementations                  │
│  - Enables ABI compatibility                                │
└──────────────────────┬──────────────────────────────────────┘
                       │ implements
                       ▼
┌─────────────────────────────────────────────────────────────┐
│  Layer 3: Concrete Implementation (RuntimeImpl)             │
│  - Actual implementation in TensorRT library                │
│  - Not exposed in public headers                            │
│  - Can change between versions without breaking ABI         │
└─────────────────────────────────────────────────────────────┘
```

## Why This Design?

### 1. **ABI (Application Binary Interface) Stability**

The primary reason for using VRuntime as an intermediate abstract layer is to maintain **ABI compatibility** across different versions of TensorRT.

**Problem without VRuntime:**
```cpp
// If IRuntime directly used RuntimeImpl*
class IRuntime {
    RuntimeImpl* mImpl;  // ❌ Problem: RuntimeImpl is a concrete class
    // If RuntimeImpl changes (new members, methods), ABI breaks
};
```

**Solution with VRuntime:**
```cpp
// Current design
class IRuntime {
    apiv::VRuntime* mImpl;  // ✅ VRuntime is abstract interface
    // VRuntime can point to different RuntimeImpl versions
};
```

### 2. **Forward and Backward Compatibility**

The abstract VRuntime layer allows TensorRT to:

- **Add new functionality** without breaking existing applications
- **Support multiple implementation versions** simultaneously
- **Load different runtime versions** dynamically (see `IRuntime::loadRuntime()`)

Example from the API:
```cpp
// From NvInferRuntime.h
IRuntime* loadRuntime(char const* path) noexcept
{
    return mImpl->loadRuntime(path);
}
```

This allows loading a different TensorRT runtime library at runtime, which would be impossible if the implementation was concrete.

### 3. **Version Compatibility**

The VRuntime interface can be extended over time by adding new virtual methods at the end:

```cpp
class VRuntime : public VRoot
{
public:
    // Original methods (TensorRT 10.0)
    virtual void setDLACore(int32_t dlaCore) noexcept = 0;
    virtual int32_t getDLACore() const noexcept = 0;
    // ... more methods ...
    
    // Added in TensorRT 10.7
    virtual nvinfer1::ICudaEngine* deserializeCudaEngineV2(
        IStreamReaderV2& streamReader) noexcept = 0;
};
```

Applications compiled against TensorRT 10.0 can still work with TensorRT 10.7 libraries because:
- The v-table layout is preserved (new methods added at the end)
- The abstract interface allows different implementations
- No changes to the public IRuntime interface

### 4. **Separation of Interface and Implementation**

This is an enhanced version of the **Pimpl (Pointer to Implementation) idiom**:

**Traditional Pimpl:**
```cpp
class Widget {
    class Impl;      // Forward declaration
    Impl* pImpl;     // Pointer to concrete implementation
};
```

**TensorRT's Enhanced Pimpl:**
```cpp
class IRuntime {
    VRuntime* mImpl;  // Pointer to abstract implementation interface
};
```

The key difference: **VRuntime is abstract**, allowing multiple concrete implementations.

## Benefits of This Architecture

### 1. **Binary Compatibility**
- Applications don't need to be recompiled when TensorRT is updated
- The public API (IRuntime) remains stable
- Implementation details can change freely

### 2. **Plugin Architecture**
- Different implementations can be loaded dynamically
- Supports version-compatible runtime loading
- Enables lean runtime builds (see `BuilderFlag::kVERSION_COMPATIBLE`)

### 3. **Encapsulation**
- Implementation details are completely hidden
- Users cannot accidentally depend on internal structures
- Reduces compilation dependencies

### 4. **Flexibility**
- TensorRT can optimize implementations without affecting users
- Different platforms can have different implementations
- Testing and mocking are easier

## Code Example

Here's how the layers work together:

```cpp
// Layer 1: Public API (NvInferRuntime.h)
class IRuntime : public INoCopy
{
public:
    void setDLACore(int32_t dlaCore) noexcept
    {
        mImpl->setDLACore(dlaCore);  // Delegates to abstract interface
    }
    
    int32_t getDLACore() const noexcept
    {
        return mImpl->getDLACore();  // Delegates to abstract interface
    }
    
protected:
    apiv::VRuntime* mImpl;  // Pointer to abstract implementation
};

// Layer 2: Abstract Implementation Interface (NvInferImpl.h)
class VRuntime : public VRoot
{
public:
    virtual IRuntime* getPImpl() noexcept = 0;
    virtual void setDLACore(int32_t dlaCore) noexcept = 0;
    virtual int32_t getDLACore() const noexcept = 0;
    // ... more virtual methods ...
};

// Layer 3: Concrete Implementation (not in public headers)
// This is inside the TensorRT library (.so/.dll)
class RuntimeImpl : public VRuntime
{
public:
    void setDLACore(int32_t dlaCore) noexcept override
    {
        mDlaCore = dlaCore;  // Actual implementation
    }
    
    int32_t getDLACore() const noexcept override
    {
        return mDlaCore;  // Actual implementation
    }
    
private:
    int32_t mDlaCore;
    // ... other implementation details ...
};
```

## Factory Pattern Integration

The runtime is created through a factory function:

```cpp
// Public API
inline IRuntime* createInferRuntime(ILogger& logger) noexcept
{
    return static_cast<IRuntime*>(
        createInferRuntime_INTERNAL(&logger, NV_TENSORRT_VERSION)
    );
}

// Internal C entry point
extern "C" TENSORRTAPI void* createInferRuntime_INTERNAL(
    void* logger, int32_t version) noexcept;
```

The factory function:
1. Creates a concrete RuntimeImpl instance
2. Returns it as an IRuntime* (which contains VRuntime* mImpl)
3. The version parameter allows version-specific implementations

## Comparison with Direct Implementation

### Without VRuntime (Direct Implementation):
```cpp
class IRuntime {
    RuntimeImpl* mImpl;  // ❌ Concrete class
};
```

**Problems:**
- ❌ Cannot load different runtime versions
- ❌ ABI breaks when RuntimeImpl changes
- ❌ Cannot support version-compatible engines
- ❌ Less flexible for future extensions

### With VRuntime (Current Design):
```cpp
class IRuntime {
    VRuntime* mImpl;  // ✅ Abstract interface
};
```

**Advantages:**
- ✅ Can load different runtime versions dynamically
- ✅ ABI remains stable across versions
- ✅ Supports version-compatible engines
- ✅ Flexible for future extensions
- ✅ Better encapsulation

## Similar Patterns in TensorRT

This pattern is used consistently throughout TensorRT's API:

| Public Interface | Abstract Implementation | Purpose |
|-----------------|------------------------|---------|
| IRuntime | VRuntime | Runtime engine deserialization |
| IRefitter | VRefitter | Engine weight refitting |
| ICudaEngine | VCudaEngine | Inference engine |
| IExecutionContext | VExecutionContext | Execution context |
| IBuilder | VBuilder | Engine building |
| INetworkDefinition | VNetworkDefinition | Network definition |

All follow the same three-layer architecture for consistency and ABI stability.

## Conclusion

The use of **VRuntime as an abstract implementation interface** instead of a direct concrete implementation is a deliberate design choice that provides:

1. **ABI Stability**: Applications work across TensorRT versions without recompilation
2. **Version Compatibility**: Different runtime versions can coexist
3. **Flexibility**: Implementation can evolve without breaking the API
4. **Encapsulation**: Implementation details are completely hidden
5. **Dynamic Loading**: Different implementations can be loaded at runtime

This architecture is essential for a production library like TensorRT that needs to maintain compatibility across versions while continuing to evolve and optimize its implementation.

## References

- **TensorRT Public API**: `include/NvInferRuntime.h`
- **Implementation Interfaces**: `include/NvInferImpl.h`
- **API Design Guidelines**: See warnings in public headers about not inheriting from API classes
- **Version Compatibility**: `BuilderFlag::kVERSION_COMPATIBLE` and `IRuntime::loadRuntime()`

---

**Note**: This design pattern is a sophisticated application of:
- **Pimpl Idiom** (Pointer to Implementation)
- **Abstract Factory Pattern**
- **Strategy Pattern** (different implementations of VRuntime)
- **Bridge Pattern** (separating interface from implementation)

The combination of these patterns creates a robust, maintainable, and forward-compatible API architecture.
