# TensorRT API Design Pattern: VRuntime and the Virtual Implementation Layer

## Overview

This document explains the design pattern used in TensorRT's public API, specifically addressing why classes like `IRuntime` use `VRuntime` as an abstract implementation layer instead of directly using a concrete implementation class like `RuntimeImpl`.

## The Pattern: Three-Layer Architecture

TensorRT uses a three-layer architecture for its public API:

```
┌─────────────────────────────────────────────────────────────┐
│  Layer 1: Public API (IRuntime)                             │
│  - Header: NvInferRuntime.h                                 │
│  - Pure virtual interface exposed to users                  │
│  - Contains inline methods that delegate to mImpl           │
└─────────────────────────────────────────────────────────────┘
                            │
                            │ mImpl pointer
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  Layer 2: Virtual Implementation Interface (VRuntime)       │
│  - Header: NvInferImpl.h                                    │
│  - Abstract class in apiv namespace                         │
│  - Crosses the shared library boundary                      │
│  - Provides ABI stability                                   │
└─────────────────────────────────────────────────────────────┘
                            │
                            │ inheritance
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  Layer 3: Concrete Implementation (RuntimeImpl)             │
│  - Internal to TensorRT shared library                      │
│  - Contains actual implementation logic                     │
│  - Not exposed in public headers                            │
└─────────────────────────────────────────────────────────────┘
```

## Why This Pattern?

### 1. **ABI (Application Binary Interface) Stability**

The most critical reason for this pattern is to maintain **binary compatibility** across different versions of TensorRT.

**Problem without VRuntime:**
```cpp
// If IRuntime directly pointed to RuntimeImpl
class IRuntime {
    RuntimeImpl* mImpl;  // ❌ Problem!
    // ...
};
```

If `RuntimeImpl` changes (new member variables, reordered members, etc.), the memory layout changes, breaking binary compatibility. Applications compiled against an older version would crash when using a newer library.

**Solution with VRuntime:**
```cpp
// Current design
class IRuntime {
    apiv::VRuntime* mImpl;  // ✅ Stable!
    // ...
};
```

The `VRuntime` interface acts as a **stable contract**. The concrete implementation can change freely without affecting the ABI, as long as the virtual function table layout remains compatible.

### 2. **Shared Library Boundary Safety**

As documented in `NvInferImpl.h`:
> "This file contains definitions for API methods that cross the shared library boundary. These methods must not be called directly by applications; they should only be called through the API classes."

**Key considerations:**
- Virtual functions provide a stable calling convention across the library boundary
- No C++ standard library types (like `std::string`, `std::vector`) cross the boundary
- Memory allocated in the library is freed in the library
- Exceptions don't cross the boundary (all methods are `noexcept`)

### 3. **Forward Compatibility**

New methods can be added to `VRuntime` at the end without breaking existing code:

```cpp
class VRuntime : public VRoot {
public:
    // Existing methods...
    virtual void setDLACore(int32_t dlaCore) noexcept = 0;
    virtual int32_t getDLACore() const noexcept = 0;
    
    // New method added in TensorRT 10.7 - added at the end
    virtual nvinfer1::ICudaEngine* deserializeCudaEngineV2(
        IStreamReaderV2& streamReader) noexcept = 0;
};
```

The v-table layout is preserved, maintaining compatibility with older compiled code.

### 4. **Implementation Hiding**

The concrete `RuntimeImpl` class:
- Contains private implementation details
- Can use any C++ features internally
- Can depend on internal libraries
- Never appears in public headers
- Can be optimized or refactored without affecting users

### 5. **Version Management**

The factory function uses version checking:

```cpp
inline IRuntime* createInferRuntime(ILogger& logger) noexcept {
    return static_cast<IRuntime*>(
        createInferRuntime_INTERNAL(&logger, NV_TENSORRT_VERSION)
    );
}
```

The internal implementation can verify version compatibility and handle different versions appropriately.

## How It Works

### Step 1: User Creates Runtime

```cpp
ILogger& logger = ...;
IRuntime* runtime = createInferRuntime(logger);
```

### Step 2: Factory Creates Implementation

Inside the TensorRT library:
```cpp
extern "C" void* createInferRuntime_INTERNAL(void* logger, int32_t version) {
    // Create concrete RuntimeImpl (inherits from VRuntime)
    RuntimeImpl* impl = new RuntimeImpl(static_cast<ILogger*>(logger));
    
    // Create IRuntime wrapper
    IRuntime* runtime = new IRuntime();
    runtime->mImpl = impl;
    
    return runtime;
}
```

### Step 3: User Calls Method

```cpp
runtime->setDLACore(0);
```

This translates to:
```cpp
// In IRuntime (inline in header)
void setDLACore(int32_t dlaCore) noexcept {
    mImpl->setDLACore(dlaCore);  // Virtual call through VRuntime
}
```

### Step 4: Virtual Dispatch to Implementation

```cpp
// In RuntimeImpl (inside library)
class RuntimeImpl : public VRuntime {
    void setDLACore(int32_t dlaCore) noexcept override {
        // Actual implementation
        mDlaCore = dlaCore;
    }
};
```

## Comparison with Direct Implementation

### Without VRuntime (Problematic):

```cpp
class IRuntime {
    RuntimeImpl* mImpl;  // ❌ Exposes concrete type
};

class RuntimeImpl {
    // If we add/remove/reorder members, ABI breaks!
    int32_t mDlaCore;
    std::vector<Plugin*> mPlugins;  // Adding this breaks ABI
};
```

### With VRuntime (Current Design):

```cpp
class IRuntime {
    apiv::VRuntime* mImpl;  // ✅ Stable interface
};

class VRuntime {
    virtual void setDLACore(int32_t) = 0;  // Stable v-table
};

class RuntimeImpl : public VRuntime {
    // Can change freely without breaking ABI
    int32_t mDlaCore;
    std::vector<Plugin*> mPlugins;  // Safe to add
    std::map<std::string, Config> mConfigs;  // Safe to add
};
```

## Benefits Summary

1. **ABI Stability**: Binary compatibility across versions
2. **API Stability**: Public interface remains unchanged
3. **Implementation Freedom**: Internal changes don't affect users
4. **Version Compatibility**: Can support multiple versions
5. **Library Boundary Safety**: Proper isolation between user code and library
6. **Forward Compatibility**: New features can be added safely
7. **Backward Compatibility**: Old code works with new libraries

## Trade-offs

### Advantages:
- ✅ Excellent ABI stability
- ✅ Clean separation of concerns
- ✅ Implementation hiding
- ✅ Version management

### Disadvantages:
- ❌ Additional indirection (one extra virtual call)
- ❌ More complex architecture
- ❌ Requires careful v-table management
- ❌ More boilerplate code

## Conclusion

The `VRuntime` abstract implementation layer is **not meaningless** – it's a sophisticated design pattern that provides:

1. **ABI stability** for shared library compatibility
2. **Safe boundary crossing** between user code and library code
3. **Implementation hiding** for internal flexibility
4. **Version management** for backward/forward compatibility

This pattern is essential for a production library like TensorRT that must maintain compatibility across versions while allowing internal evolution. The small performance cost of an extra virtual call is far outweighed by the benefits of stability and maintainability.

## Related Patterns

- **PImpl (Pointer to Implementation)**: Similar concept, but VRuntime adds virtual dispatch
- **Bridge Pattern**: Separates interface from implementation
- **Abstract Factory**: Used in `createInferRuntime()` to create implementations

## References

- `include/NvInferRuntime.h` - Public API definitions
- `include/NvInferImpl.h` - Virtual implementation interfaces
- `CODING-GUIDELINES.md` - Section on "Special Considerations for API"
