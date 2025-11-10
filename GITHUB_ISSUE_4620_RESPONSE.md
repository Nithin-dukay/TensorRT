# Response to GitHub Issue #4620

## Issue: Meaning of virtual class of implementation of IRuntime

Thank you for this excellent question! The `VRuntime` pattern is indeed intentional and serves a critical purpose in TensorRT's architecture.

## TL;DR

**VRuntime provides ABI (Application Binary Interface) stability**, allowing TensorRT to evolve internally while maintaining binary compatibility with applications compiled against older versions. This means users can upgrade TensorRT without recompiling their applications.

## The Problem VRuntime Solves

### Without VRuntime (Problematic Design)

```cpp
class IRuntime {
    RuntimeImpl* mImpl;  // ❌ Direct pointer to concrete class
};

class RuntimeImpl {
    int32_t mDlaCore;
    std::vector<Plugin*> mPlugins;
};
```

**Problem**: If NVIDIA adds a new member variable to `RuntimeImpl` in TensorRT 10.2:

```cpp
class RuntimeImpl {
    int32_t mDlaCore;
    std::vector<Plugin*> mPlugins;
    std::string mNewFeature;  // ❌ Memory layout changed!
};
```

The memory layout changes from 28 bytes to 56 bytes. Applications compiled against TensorRT 10.1 would **crash** when using the TensorRT 10.2 library.

### With VRuntime (TensorRT's Solution)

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

**Solution**: The `VRuntime` interface provides a **stable contract**. The concrete implementation can change freely as long as the virtual function table layout remains compatible. Applications compiled against TensorRT 10.1 **work perfectly** with TensorRT 10.2 library.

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

### 1. **ABI Stability** 🎯
- Binary compatibility across TensorRT versions
- Users don't need to recompile when upgrading TensorRT
- Memory layout changes in `RuntimeImpl` don't affect users

### 2. **Shared Library Boundary Safety** 🔒
As documented in `NvInferImpl.h`:
> "This file contains definitions for API methods that cross the shared library boundary."

- Virtual functions provide stable calling convention
- No C++ standard library types cross the boundary directly
- Memory allocated in library is freed in library
- Exceptions don't cross boundary (all methods are `noexcept`)

### 3. **Forward Compatibility** ⏭️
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

The v-table layout is preserved, maintaining compatibility with older compiled code.

### 4. **Implementation Hiding** 🔐
- `RuntimeImpl` never appears in public headers
- Can use any internal C++ features
- Can depend on internal libraries
- Can be optimized without affecting users

### 5. **Version Management** 📦
```cpp
inline IRuntime* createInferRuntime(ILogger& logger) noexcept {
    return static_cast<IRuntime*>(
        createInferRuntime_INTERNAL(&logger, NV_TENSORRT_VERSION)
    );
}
```

The factory can verify version compatibility and handle different versions appropriately.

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

## Real-World Impact

### Scenario: TensorRT Update

**Without VRuntime**:
1. NVIDIA releases TensorRT 10.1 → 10.2
2. Internal implementation changes
3. ❌ All users must recompile their applications
4. ❌ Deployment nightmare for production systems

**With VRuntime**:
1. NVIDIA releases TensorRT 10.1 → 10.2
2. Internal implementation changes
3. ✅ Users just replace the library file
4. ✅ Applications continue working without recompilation
5. ✅ Smooth upgrade path for production systems

## Performance Impact

**Cost**: One extra virtual function call per API method

**Overhead**: Typically 1-2 nanoseconds on modern CPUs

**Benefit**: Binary compatibility across versions

**Verdict**: Negligible cost for massive user benefit!

## Industry Examples

This pattern is used by many professional C++ libraries:

- **Qt Framework**: Uses d-pointers for ABI stability
- **Boost Libraries**: Uses PImpl idiom extensively
- **Microsoft COM**: V-table based binary compatibility
- **LLVM/Clang**: Abstract interfaces for plugin systems
- **OpenCV**: Similar patterns for library stability

## Documentation

We've added comprehensive documentation explaining this pattern:

- **`documents/README_API_DESIGN.md`** - Overview and learning path
- **`documents/API_DESIGN_PATTERN.md`** - Detailed explanation
- **`documents/API_DESIGN_PATTERN_EXAMPLE.cpp`** - Working code examples
- **`documents/API_DESIGN_PATTERN_DIAGRAM.txt`** - Visual diagrams
- **`documents/ISSUE_4620_SOLUTION_SUMMARY.md`** - Concise summary

## Conclusion

The `VRuntime` abstract class is **not meaningless** – it's a sophisticated and essential design pattern that:

1. ✅ Maintains **ABI stability** across TensorRT versions
2. ✅ Enables **safe boundary crossing** between user code and library
3. ✅ Provides **implementation hiding** for internal flexibility
4. ✅ Supports **version management** and compatibility
5. ✅ Follows **industry best practices** for shared library design

This pattern is a hallmark of professional, production-grade C++ library design and is critical to TensorRT's success as a widely-deployed inference library.

The small cost of one extra virtual call is far outweighed by the benefit of not requiring users to recompile their applications with every TensorRT update!

## References

- `include/NvInferRuntime.h` - Public API definitions (line ~1864)
- `include/NvInferImpl.h` - Virtual implementation interfaces (line ~276)
- `CODING-GUIDELINES.md` - Section on "Special Considerations for API"

---

**Issue Status**: This is not a bug - it's an intentional design pattern for ABI stability.

**Recommendation**: Close this issue with the explanation above and reference the new documentation.
