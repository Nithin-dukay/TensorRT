# Response to GitHub Issue #4620: Meaning of VRuntime Abstract Class

## Question
Why does `IRuntime` use `VRuntime` as an abstract implementation class instead of directly using a non-abstract class like `RuntimeImpl`?

## Answer

The `VRuntime` abstract class is **essential** for maintaining **API/ABI stability** across TensorRT versions. This is a deliberate design pattern, not a meaningless abstraction.

### Key Reasons

#### 1. **Binary Compatibility Across Versions**

Without `VRuntime`, if `IRuntime` directly used a concrete `RuntimeImpl*`:
```cpp
// ❌ BAD: Direct concrete implementation
class IRuntime {
    RuntimeImpl* mImpl;  // Exposes concrete class
};

class RuntimeImpl {
    std::vector<Plugin*> mPlugins;      // If this changes...
    std::map<std::string, Engine*> mEngines;  // ...or this is added...
    // ... the class size/layout changes, breaking ABI!
};
```

**Problem**: Any change to `RuntimeImpl` (adding members, reordering fields) changes its size and memory layout, **breaking binary compatibility**. Users would need to recompile their applications for every TensorRT update.

With `VRuntime` abstract interface:
```cpp
// ✅ GOOD: Abstract interface
class IRuntime {
    apiv::VRuntime* mImpl;  // Points to abstract interface
};

class VRuntime : public VRoot {
    // Only pure virtual methods - size never changes!
    virtual ICudaEngine* deserializeCudaEngine(...) = 0;
    virtual void setDLACore(int32_t) = 0;
    // ...
};

// Concrete implementation (internal to TensorRT)
class RuntimeImpl : public VRuntime {
    // Can change freely without breaking ABI!
    std::vector<Plugin*> mPlugins;
    std::map<std::string, Engine*> mEngines;
    // Implementation details...
};
```

**Benefit**: `VRuntime` only contains a vtable pointer. Its size never changes, so the concrete `RuntimeImpl` can evolve freely without breaking binary compatibility.

#### 2. **Shared Library Boundary**

As documented in `NvInferImpl.h`:
```cpp
//! This file contains definitions for API methods that cross the 
//! shared library boundary. These methods must not be called directly 
//! by applications.
```

TensorRT is distributed as a **shared library** (.so/.dll). The abstract `VRuntime` interface defines a **stable contract** between:
- User applications (compiled once)
- TensorRT library (can be updated independently)

#### 3. **Version Compatibility**

New methods can be added to `VRuntime` without breaking old applications:

```cpp
class VRuntime : public VRoot {
    // Original methods (TensorRT 10.0)
    virtual void setDLACore(int32_t) = 0;
    
    // New method added in TensorRT 10.7 - appended at end
    virtual ICudaEngine* deserializeCudaEngineV2(
        IStreamReaderV2& streamReader) noexcept = 0;
};
```

Old applications continue to work because:
- They only call methods they know about
- Vtable layout for existing methods remains unchanged
- New methods are appended, not inserted

#### 4. **Compiler Independence**

Different compilers may implement C++ features differently. The abstract interface ensures:
- Consistent vtable layout across compilers
- Users can compile with different compilers than TensorRT
- Predictable ABI across toolchains

#### 5. **Implementation Hiding**

The pattern completely hides internal implementation details:
- TensorRT can refactor internals without affecting users
- Internal data structures can be optimized
- Multiple implementations possible (different platforms, backends)

### How It Works

```
User Application                TensorRT Library
─────────────────              ──────────────────

IRuntime* runtime = createInferRuntime(logger);
      │                              │
      │                              ├─ Creates RuntimeImpl
      │                              └─ Returns as IRuntime*
      │
runtime->deserializeCudaEngine(blob, size);
      │
      └─ IRuntime::deserializeCudaEngine()
              │
              └─ mImpl->deserializeCudaEngine()  // VRuntime* (abstract)
                      │
                      └─ RuntimeImpl::deserializeCudaEngine()  // Actual implementation
```

### Performance Impact

The overhead is **minimal**: one additional virtual function call per API method. This is negligible compared to the actual work performed (deserializing engines, running inference, etc.).

### Industry Standard Pattern

This design pattern is a **best practice** for C++ library design, used by:
- Qt Framework (d-pointer pattern)
- Boost libraries
- Many commercial C++ libraries
- Any library requiring long-term ABI stability

### Conclusion

`VRuntime` is **not meaningless** – it's a critical design element that enables:

✅ **Binary stability** - Applications work across TensorRT updates without recompilation  
✅ **Implementation hiding** - Internal details completely hidden from users  
✅ **Version compatibility** - New features can be added without breaking old code  
✅ **Compiler independence** - Works across different compilers and versions  
✅ **Flexibility** - TensorRT can refactor internals freely  

Without `VRuntime`, TensorRT would break binary compatibility with every update, forcing all users to recompile their applications. This would be unacceptable for a production library.

## Additional Resources

For a more detailed explanation, see:
- `documents/API_DESIGN_PATTERN.md` - Comprehensive design pattern documentation
- `include/NvInferImpl.h` - Abstract interface definitions
- `include/NvInferRuntime.h` - Public API definitions
- `CODING-GUIDELINES.md` - Section on "Special Considerations for API"

## References

- **Pimpl Idiom**: https://en.cppreference.com/w/cpp/language/pimpl
- **API/ABI Compatibility**: https://community.kde.org/Policies/Binary_Compatibility_Issues_With_C%2B%2B
- **"API Design for C++"** by Martin Reddy - Chapter on Binary Compatibility
