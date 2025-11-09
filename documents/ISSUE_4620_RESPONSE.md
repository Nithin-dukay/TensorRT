# Response to GitHub Issue #4620: Meaning of Virtual Class Implementation

## Question Summary

**Issue**: Why does `IRuntime` use `VRuntime` as an abstract implementation class instead of directly using a non-abstract class like `RuntimeImpl`?

## Short Answer

The `VRuntime` abstract class is used as an **intermediate layer** to provide:
1. **ABI (Application Binary Interface) stability** across TensorRT versions
2. **Version compatibility** - allowing different runtime implementations to coexist
3. **Dynamic runtime loading** - enabling `IRuntime::loadRuntime()` functionality
4. **Forward compatibility** - new features can be added without breaking existing applications

## Detailed Explanation

### The Three-Layer Architecture

TensorRT uses a three-layer design pattern:

```
User Code
    ↓
IRuntime (Public API - inline methods)
    ↓ (mImpl pointer)
VRuntime (Abstract Implementation Interface)
    ↓ (implements)
RuntimeImpl (Concrete Implementation - not in public headers)
```

### Why Not Use RuntimeImpl Directly?

**If TensorRT used a concrete class directly:**

```cpp
class IRuntime {
    RuntimeImpl* mImpl;  // ❌ Problem!
};
```

**Issues:**
- When `RuntimeImpl` changes (new members, methods, layout), the **ABI breaks**
- Applications would need to be **recompiled** for each TensorRT update
- Cannot **dynamically load** different runtime versions
- Cannot support **version-compatible engines**

### Why Use VRuntime (Abstract Interface)?

**Current design:**

```cpp
class IRuntime {
    apiv::VRuntime* mImpl;  // ✅ Abstract interface
};

class VRuntime : public VRoot {
    virtual void setDLACore(int32_t dlaCore) noexcept = 0;
    virtual int32_t getDLACore() const noexcept = 0;
    // ... all methods are pure virtual
};
```

**Benefits:**
- ✅ **ABI Stability**: The abstract interface doesn't change, only implementations do
- ✅ **Version Compatibility**: Different `RuntimeImpl` versions can implement the same `VRuntime` interface
- ✅ **Dynamic Loading**: `IRuntime::loadRuntime(path)` can load different implementations at runtime
- ✅ **Flexibility**: Implementation can be optimized without affecting users
- ✅ **Encapsulation**: Users cannot depend on internal implementation details

### Real-World Example

This design enables features like:

```cpp
// Load a different TensorRT runtime version at runtime
IRuntime* runtime = createInferRuntime(logger);
IRuntime* leanRuntime = runtime->loadRuntime("/path/to/lean_runtime.so");
```

This would be **impossible** if `IRuntime` directly used a concrete `RuntimeImpl` class.

### Version Evolution Example

When TensorRT adds new features:

```cpp
class VRuntime : public VRoot {
    // Original methods (TensorRT 10.0)
    virtual void setDLACore(int32_t dlaCore) noexcept = 0;
    
    // Added in TensorRT 10.7 - added at the END
    virtual ICudaEngine* deserializeCudaEngineV2(
        IStreamReaderV2& streamReader) noexcept = 0;
};
```

Applications compiled with TensorRT 10.0 still work with TensorRT 10.7 libraries because:
- The v-table layout is preserved (new methods at the end)
- The abstract interface allows different implementations
- No recompilation needed

## Design Pattern Classification

This is an **enhanced Pimpl (Pointer to Implementation) idiom** that combines:
- **Pimpl Idiom**: Hiding implementation details behind a pointer
- **Abstract Factory Pattern**: Creating implementations through factory functions
- **Strategy Pattern**: Different implementations of the same interface
- **Bridge Pattern**: Separating interface from implementation

The key innovation: Using an **abstract interface** (VRuntime) instead of a **concrete class** (RuntimeImpl) as the implementation pointer.

## Consistency Across TensorRT API

This pattern is used throughout TensorRT:

| Public API | Abstract Implementation |
|-----------|------------------------|
| `IRuntime` | `VRuntime` |
| `IRefitter` | `VRefitter` |
| `ICudaEngine` | `VCudaEngine` |
| `IExecutionContext` | `VExecutionContext` |
| `IBuilder` | `VBuilder` |

All inherit from `VRoot` and follow the same architecture.

## Conclusion

The `VRuntime` abstract class is **not meaningless** - it's a critical architectural component that:

1. **Maintains ABI stability** across TensorRT versions
2. **Enables version compatibility** for engines and runtimes
3. **Supports dynamic loading** of different implementations
4. **Provides flexibility** for future enhancements
5. **Ensures encapsulation** of implementation details

Without this layer, TensorRT would break compatibility with every update, requiring users to recompile their applications constantly.

## Documentation

For a comprehensive explanation, see: [`documents/API_DESIGN_PATTERN.md`](./API_DESIGN_PATTERN.md)

## References

- **Public API**: `include/NvInferRuntime.h` - Line 1864 (IRuntime class)
- **Implementation Interface**: `include/NvInferImpl.h` - Line 276 (VRuntime class)
- **API Warnings**: See "Do not inherit from this class, as doing so will break forward-compatibility of the API and ABI" throughout public headers
- **Version Compatibility**: `IRuntime::loadRuntime()` method and `BuilderFlag::kVERSION_COMPATIBLE`

---

**Summary**: The `VRuntime` abstract class is essential for maintaining binary compatibility and enabling advanced features like dynamic runtime loading. It's a sophisticated design pattern that makes TensorRT a production-ready library that can evolve without breaking existing applications.
