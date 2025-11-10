# Resolution for GitHub Issue #4620: Meaning of Virtual Class Implementation

## Issue Summary

**Question**: Why does `IRuntime` use `VRuntime` as an abstract implementation class instead of directly using a non-abstract class like `RuntimeImpl`? What is the meaning/purpose of this design?

## Answer

The `VRuntime` abstract class is **not redundant** - it's a critical architectural component that enables TensorRT to maintain **binary compatibility (ABI stability)** across versions while being distributed as a shared library.

## The Design Pattern: Three-Layer Architecture

TensorRT uses a sophisticated three-layer architecture:

```
Application Code
      ↓
┌─────────────────────────────────┐
│  IRuntime (Public API)          │  ← What users see
│  - Pure virtual interface       │
│  - Inline methods delegate      │
│  - Only contains mImpl pointer  │
└─────────────────────────────────┘
      ↓ mImpl->method()
┌─────────────────────────────────┐
│  VRuntime (Virtual Interface)   │  ← Crosses library boundary
│  - Pure virtual methods         │
│  - Stable vtable layout         │
│  - No data members              │
└─────────────────────────────────┘
      ↓ Virtual dispatch
┌─────────────────────────────────┐
│  RuntimeImpl (Concrete)         │  ← Hidden implementation
│  - Actual implementation        │
│  - Contains all data members    │
│  - Can change freely            │
└─────────────────────────────────┘
```

## Why VRuntime is Essential

### 1. **ABI Stability**
Without VRuntime, adding/removing data members in `RuntimeImpl` would change the object size, breaking binary compatibility. With VRuntime, `IRuntime` only contains a pointer, so its size never changes.

**Bad (without VRuntime):**
```cpp
class RuntimeImpl : public IRuntime {
    std::string mTempDir;  // Adding this breaks ABI!
    std::vector<Plugin*> mPlugins;  // Size changes break compatibility!
};
```

**Good (with VRuntime):**
```cpp
class IRuntime {
    apiv::VRuntime* mImpl;  // Always pointer-sized, stable!
};
```

### 2. **Version Compatibility**
New methods can be added to `VRuntime` at the end of the vtable. Old applications that don't call new methods continue to work with newer library versions.

```cpp
class VRuntime : public VRoot {
    // Existing methods...
    
    // Added in TensorRT 10.7 - doesn't break old apps!
    virtual ICudaEngine* deserializeCudaEngineV2(...) noexcept = 0;
};
```

### 3. **Cross-Compiler Compatibility**
Different compilers implement STL types (`std::string`, `std::vector`) differently. VRuntime avoids exposing these types in the vtable, preventing ABI mismatches.

### 4. **Implementation Hiding**
`RuntimeImpl` is not in public headers, so TensorRT can:
- Change internal data structures
- Optimize implementations
- Fix bugs
- Add features

All without requiring users to recompile their applications!

### 5. **Shared Library Boundary Safety**
Virtual function calls through `VRuntime` safely cross the shared library boundary with stable calling conventions.

## How It Works in Practice

```cpp
// User code (compiled with TensorRT headers)
IRuntime* runtime = createInferRuntime(logger);
runtime->setDLACore(0);

// What actually happens:
// 1. createInferRuntime() calls into TensorRT library
// 2. Library creates RuntimeImpl object
// 3. Returns it as IRuntime* pointer
// 4. runtime->setDLACore(0) is inline: becomes runtime->mImpl->setDLACore(0)
// 5. Virtual dispatch calls RuntimeImpl::setDLACore() inside library
```

## Comparison: With vs Without VRuntime

| Aspect | Without VRuntime | With VRuntime |
|--------|------------------|---------------|
| **ABI Stability** | ❌ Breaks when data members change | ✅ Stable, only pointer size matters |
| **Version Compatibility** | ❌ Cannot add methods | ✅ Can add methods at vtable end |
| **Compiler Independence** | ❌ STL types cause issues | ✅ No STL in interface |
| **Implementation Hiding** | ❌ Details exposed in headers | ✅ Completely hidden |
| **Binary Compatibility** | ❌ Requires recompilation | ✅ Works across versions |

## Real-World Benefits

This pattern allows TensorRT to:

1. **Release updates** without breaking existing applications
2. **Add new features** while maintaining backward compatibility
3. **Support multiple compilers** (GCC, Clang, MSVC) with one binary
4. **Optimize internals** without affecting users
5. **Maintain long-term support** for enterprise customers

## Similar Patterns in Industry

This pattern is used by many professional C++ libraries:

- **Qt Framework**: QPrivate/d-pointer pattern
- **LLVM/Clang**: Similar layered architecture
- **COM (Component Object Model)**: Interface-based design
- **Many commercial SDKs**: For ABI stability

## Documentation Added

To address this issue, comprehensive documentation has been added:

1. **`documents/API_DESIGN_PATTERN.md`** - Detailed explanation with examples
2. **`include/NvInferImpl.h`** - In-code documentation explaining the pattern
3. **This document** - Summary for the GitHub issue

## Conclusion

The `VRuntime` layer is **essential** for TensorRT's architecture. It's not redundant - it's what enables TensorRT to be a professional, production-ready library that can evolve over time while maintaining compatibility with existing applications.

Without `VRuntime`, every TensorRT update would require users to recompile their applications, which is unacceptable for a widely-deployed library used in production systems.

## References

- **PImpl Idiom**: https://en.cppreference.com/w/cpp/language/pimpl
- **C++ ABI Stability**: https://community.kde.org/Policies/Binary_Compatibility_Issues_With_C%2B%2B
- **TensorRT Coding Guidelines**: `CODING-GUIDELINES.md`
- **Detailed Documentation**: `documents/API_DESIGN_PATTERN.md`

## Files Modified

1. **Created**: `documents/API_DESIGN_PATTERN.md` - Comprehensive design pattern documentation
2. **Modified**: `include/NvInferImpl.h` - Added inline documentation explaining the pattern
3. **Created**: `documents/ISSUE_4620_RESOLUTION.md` - This summary document

---

**Issue Status**: ✅ Resolved with documentation

The design is intentional and correct. The `VRuntime` layer is a critical component for maintaining ABI stability and should not be removed or changed to a direct `RuntimeImpl` approach.
