# Response to Issue #4620: Meaning of Virtual Class Implementation

## Question
> Why do classes like IRuntime use VRuntime as implementation instead of directly using a non-abstract class like RuntimeImpl? I do not see any meaning of using this abstract class as implementation class?

## Answer

The `VRuntime` abstract class is **not meaningless** - it's a critical architectural component that provides **ABI (Application Binary Interface) stability** and **version compatibility** across TensorRT releases.

## The Three-Layer Architecture

TensorRT uses a sophisticated three-layer design:

```
IRuntime (Public API - inline methods)
    ↓ mImpl pointer
VRuntime (Abstract Implementation Interface)
    ↓ implements
RuntimeImpl (Concrete Implementation - inside library)
```

## Why Not Use RuntimeImpl Directly?

### ❌ Without VRuntime (Direct Implementation):
```cpp
class IRuntime {
    RuntimeImpl* mImpl;  // Concrete class
};
```

**Problems:**
- When `RuntimeImpl` changes, the **ABI breaks**
- Applications must be **recompiled** for each TensorRT update
- Cannot **dynamically load** different runtime versions
- Cannot support **version-compatible engines**

### ✅ With VRuntime (Current Design):
```cpp
class IRuntime {
    apiv::VRuntime* mImpl;  // Abstract interface
};
```

**Benefits:**
- **ABI Stability**: Applications work across TensorRT versions without recompilation
- **Version Compatibility**: Different implementations can coexist
- **Dynamic Loading**: `IRuntime::loadRuntime()` can load different runtime versions
- **Flexibility**: Implementation can evolve without breaking user code

## Real-World Example

This design enables features like:

```cpp
// Load a different TensorRT runtime version at runtime
IRuntime* runtime = createInferRuntime(logger);
IRuntime* leanRuntime = runtime->loadRuntime("/path/to/lean_runtime.so");
```

This would be **impossible** with a direct concrete implementation.

## Version Evolution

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

Applications compiled with TensorRT 10.0 **still work** with TensorRT 10.7 libraries because:
- The v-table layout is preserved (new methods added at the end)
- The abstract interface allows different implementations
- **No recompilation needed**

## Design Pattern

This is an **enhanced Pimpl (Pointer to Implementation) idiom** that combines:
- **Pimpl Idiom**: Hiding implementation details
- **Abstract Factory Pattern**: Creating implementations through factories
- **Strategy Pattern**: Multiple implementations of the same interface
- **Bridge Pattern**: Separating interface from implementation

The key innovation: Using an **abstract interface** (VRuntime) instead of a **concrete class** as the implementation pointer.

## Consistency Across TensorRT

This pattern is used throughout TensorRT's API:

| Public Interface | Abstract Implementation |
|-----------------|------------------------|
| `IRuntime` | `VRuntime` |
| `IRefitter` | `VRefitter` |
| `ICudaEngine` | `VCudaEngine` |
| `IExecutionContext` | `VExecutionContext` |
| `IBuilder` | `VBuilder` |

All follow the same architecture for consistency and ABI stability.

## Source Code References

1. **Public API**: [`include/NvInferRuntime.h`](https://github.com/NVIDIA/TensorRT/blob/main/include/NvInferRuntime.h#L1864) - `IRuntime` class
2. **Abstract Implementation**: [`include/NvInferImpl.h`](https://github.com/NVIDIA/TensorRT/blob/main/include/NvInferImpl.h#L276) - `VRuntime` class
3. **Concrete Implementation**: Not in public headers (inside TensorRT library)

## Comprehensive Documentation

I've created detailed documentation explaining this architecture:

1. **[documents/ISSUE_4620_RESPONSE.md](documents/ISSUE_4620_RESPONSE.md)** - Quick summary and explanation
2. **[documents/API_DESIGN_PATTERN.md](documents/API_DESIGN_PATTERN.md)** - Comprehensive technical documentation
3. **[documents/API_ARCHITECTURE_DIAGRAM.md](documents/API_ARCHITECTURE_DIAGRAM.md)** - Visual diagrams and illustrations
4. **[documents/README_ISSUE_4620.md](documents/README_ISSUE_4620.md)** - Overview and guide to all documentation

## Conclusion

The `VRuntime` abstract class is essential for:

1. ✅ **Maintaining ABI stability** across TensorRT versions
2. ✅ **Enabling version compatibility** for engines and runtimes
3. ✅ **Supporting dynamic loading** of different implementations
4. ✅ **Providing flexibility** for future enhancements
5. ✅ **Ensuring encapsulation** of implementation details

Without this layer, TensorRT would break compatibility with every update, requiring users to recompile their applications constantly. This sophisticated design pattern makes TensorRT a production-ready library that can evolve without breaking existing applications.

---

**Note**: This is a well-established design pattern in C++ library development for maintaining binary compatibility. Similar patterns are used in other major libraries like Qt, KDE, and various system libraries.
