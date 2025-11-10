# Response to Issue #4620: Meaning of Virtual Class Implementation of IRuntime

## Summary

The `VRuntime` abstract class is **not meaningless** – it's a critical design pattern that provides **ABI (Application Binary Interface) stability** for TensorRT as a shared library. This pattern enables binary compatibility across different versions of TensorRT without requiring users to recompile their applications.

## The Problem VRuntime Solves

### Without VRuntime (Problematic):

```cpp
class IRuntime {
    RuntimeImpl* mImpl;  // ❌ Direct pointer to concrete class
};

class RuntimeImpl {
    int32_t mDlaCore;
    std::vector<Plugin*> mPlugins;
};
```

**Problem**: If NVIDIA adds a new member variable to `RuntimeImpl` in a new TensorRT version:

```cpp
class RuntimeImpl {
    int32_t mDlaCore;
    std::vector<Plugin*> mPlugins;
    std::string mNewFeature;  // ❌ Memory layout changed!
};
```

The memory layout changes, breaking binary compatibility. Applications compiled against the old version would **crash** when using the new library.

### With VRuntime (TensorRT's Solution):

```cpp
class IRuntime {
    apiv::VRuntime* mImpl;  // ✅ Pointer to abstract interface
};

class VRuntime {
    virtual void setDLACore(int32_t) = 0;  // Stable v-table
    virtual int32_t getDLACore() const = 0;
    // ... other virtual methods
};

class RuntimeImpl : public VRuntime {
    // Can change freely without breaking ABI!
    int32_t mDlaCore;
    std::vector<Plugin*> mPlugins;
    std::string mNewFeature;  // ✅ Safe to add!
};
```

**Solution**: The `VRuntime` interface provides a **stable contract**. The concrete implementation can change freely as long as the virtual function table layout remains compatible.

## Three-Layer Architecture

TensorRT uses a sophisticated three-layer design:

```
User Application
      ↓
┌─────────────────────────────────┐
│ Layer 1: IRuntime               │  Public API (NvInferRuntime.h)
│ - Pure virtual interface        │  Inline methods delegate to mImpl
│ - Exposed to users              │
└─────────────────────────────────┘
      ↓ mImpl (VRuntime*)
┌─────────────────────────────────┐
│ Layer 2: VRuntime               │  Virtual Implementation (NvInferImpl.h)
│ - Abstract interface            │  Crosses shared library boundary
│ - Provides ABI stability        │  Stable v-table layout
└─────────────────────────────────┘
      ↓ inheritance
┌─────────────────────────────────┐
│ Layer 3: RuntimeImpl            │  Concrete Implementation (internal)
│ - Actual implementation         │  Not in public headers
│ - Can change freely             │  Implementation details hidden
└─────────────────────────────────┘
```

## Key Benefits

### 1. **ABI Stability**
- Binary compatibility across TensorRT versions
- Users don't need to recompile when upgrading TensorRT
- Memory layout changes in `RuntimeImpl` don't affect users

### 2. **Shared Library Boundary Safety**
As documented in `NvInferImpl.h`:
> "This file contains definitions for API methods that cross the shared library boundary."

- Virtual functions provide stable calling convention
- No C++ standard library types cross the boundary directly
- Memory allocated in library is freed in library
- Exceptions don't cross boundary (all methods are `noexcept`)

### 3. **Forward Compatibility**
New methods can be added to `VRuntime` at the end:

```cpp
class VRuntime : public VRoot {
    // Existing methods...
    virtual void setDLACore(int32_t) noexcept = 0;
    
    // New method added in TensorRT 10.7 - added at end
    virtual ICudaEngine* deserializeCudaEngineV2(
        IStreamReaderV2& streamReader) noexcept = 0;
};
```

The v-table layout is preserved, maintaining compatibility.

### 4. **Implementation Hiding**
- `RuntimeImpl` never appears in public headers
- Can use any internal C++ features
- Can depend on internal libraries
- Can be optimized without affecting users

### 5. **Version Management**
```cpp
inline IRuntime* createInferRuntime(ILogger& logger) noexcept {
    return static_cast<IRuntime*>(
        createInferRuntime_INTERNAL(&logger, NV_TENSORRT_VERSION)
    );
}
```

The factory can verify version compatibility and handle different versions.

## How It Works

### User Code:
```cpp
IRuntime* runtime = createInferRuntime(logger);
runtime->setDLACore(0);  // User calls public API
```

### Inside IRuntime (inline in header):
```cpp
void setDLACore(int32_t dlaCore) noexcept {
    mImpl->setDLACore(dlaCore);  // Delegates to VRuntime
}
```

### Virtual Dispatch Through VRuntime:
```cpp
// VRuntime is abstract - provides stable interface
class VRuntime {
    virtual void setDLACore(int32_t) noexcept = 0;
};
```

### Concrete Implementation (inside library):
```cpp
class RuntimeImpl : public VRuntime {
    void setDLACore(int32_t dlaCore) noexcept override {
        mDlaCore = dlaCore;  // Actual implementation
    }
private:
    int32_t mDlaCore;
    // Can add/remove members without breaking ABI
};
```

## Why Not Use RuntimeImpl Directly?

If `IRuntime` pointed directly to `RuntimeImpl`:

❌ **ABI breaks** when `RuntimeImpl` changes  
❌ **Users must recompile** with every TensorRT update  
❌ **Binary incompatibility** between versions  
❌ **Implementation details exposed** in public headers  
❌ **No version management** capability  

With `VRuntime` as intermediate layer:

✅ **ABI remains stable** across versions  
✅ **Users don't recompile** when upgrading  
✅ **Binary compatibility** maintained  
✅ **Implementation hidden** from users  
✅ **Version management** possible  

## Trade-offs

### Cost:
- One extra level of indirection (virtual call overhead)
- More complex architecture
- More boilerplate code

### Benefit:
- Binary compatibility across versions
- Implementation flexibility
- Professional library design
- Reduced user friction when upgrading

For a production library like TensorRT, the benefits far outweigh the minimal performance cost.

## Related Design Patterns

- **PImpl (Pointer to Implementation)**: VRuntime is a variant with virtual dispatch
- **Bridge Pattern**: Separates interface from implementation
- **Abstract Factory**: Used in `createInferRuntime()`

## Conclusion

`VRuntime` is **essential** for TensorRT's design as a professional, production-grade library. It provides:

1. ✅ **ABI stability** for binary compatibility
2. ✅ **Safe boundary crossing** between user code and library
3. ✅ **Implementation hiding** for internal flexibility
4. ✅ **Version management** for compatibility
5. ✅ **Forward/backward compatibility** across releases

This is a standard pattern used by many professional C++ libraries (Qt, Boost, etc.) that need to maintain binary compatibility while allowing internal evolution.

## References

- `include/NvInferRuntime.h` - Public API definitions
- `include/NvInferImpl.h` - Virtual implementation interfaces  
- `CODING-GUIDELINES.md` - Section on "Special Considerations for API"
- See also: `documents/API_DESIGN_PATTERN.md` (detailed documentation)
- See also: `documents/API_DESIGN_PATTERN_EXAMPLE.cpp` (code example)
