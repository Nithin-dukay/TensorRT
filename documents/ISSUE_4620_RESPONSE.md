# Response to GitHub Issue #4620

## Issue: Meaning of virtual class of implementation of IRuntime

### Question
> Why classes like IRuntime use VRuntime as implementation instead of directly use a non-abstract class like RuntimeImpl and implement it? I do not see any meaning of using this abstract class as implementation class?

## Answer

The use of `VRuntime` as an abstract implementation layer instead of a direct concrete implementation like `RuntimeImpl` is a deliberate architectural design pattern that provides **ABI (Application Binary Interface) stability** and **forward compatibility**. This is not just a stylistic choice—it's essential for a production library like TensorRT.

## The Three-Layer Architecture

TensorRT uses a three-layer architecture:

```
User Code
    ↓
IRuntime (Public API)
    ↓ mImpl pointer
VRuntime (Abstract Implementation - ABI Boundary)
    ↓ implements
RuntimeImpl (Concrete Implementation - Internal)
```

### Layer Breakdown

1. **IRuntime** (Public API in `NvInferRuntime.h`)
   - User-facing interface
   - Contains only inline methods
   - Delegates all calls to `mImpl`
   - Stable across versions

2. **VRuntime** (Abstract Implementation in `NvInferImpl.h`)
   - Pure virtual interface
   - **ABI versioning boundary**
   - Allows adding new methods at the end
   - Part of `apiv` namespace (API versioning)

3. **RuntimeImpl** (Concrete Implementation - Internal)
   - Actual implementation
   - Not in public headers
   - Can change freely between versions

## Why Not Use RuntimeImpl Directly?

### Problem: Direct Implementation Breaks ABI

If TensorRT used `RuntimeImpl` directly:

```cpp
// Version 1.0
class RuntimeImpl : public IRuntime {
    virtual void method1();
    virtual void method2();
    // vtable: [method1, method2]
};

// Version 2.0 - BREAKS COMPATIBILITY!
class RuntimeImpl : public IRuntime {
    virtual void method1();
    virtual void method2();
    virtual void newMethod();  // Adding this changes vtable layout!
    // vtable: [method1, method2, newMethod]
};
```

**Result:** Applications compiled against v1.0 would **crash** when using v2.0 library because:
- Vtable layout changed
- Function pointers point to wrong addresses
- Binary incompatibility

### Solution: VRuntime Provides Stable ABI

With the VRuntime pattern:

```cpp
// Version 1.0
class VRuntime {
    virtual void method1() = 0;
    virtual void method2() = 0;
};

// Version 2.0 - COMPATIBLE!
class VRuntime {
    virtual void method1() = 0;
    virtual void method2() = 0;
    virtual void newMethod() = 0;  // Added at end - safe!
};
```

**Result:** Applications compiled against v1.0 **continue to work** with v2.0 library because:
- Old methods remain at same vtable positions
- New methods added at end don't affect existing code
- Binary compatibility maintained

## Key Benefits

### 1. **ABI Stability**
- New features can be added without breaking existing binaries
- Users don't need to recompile their applications
- Drop-in library replacement works

### 2. **Implementation Hiding**
- `RuntimeImpl` is completely hidden from users
- Internal data structures can change freely
- Reduces compilation dependencies

### 3. **Forward Compatibility**
- Applications compiled with older headers work with newer libraries
- Gradual migration path for users
- Plugin ecosystem remains stable

### 4. **Version Management**
- Multiple API versions can coexist
- Deprecation can be managed gracefully
- Backward compatibility is preserved

## Real-World Example

### User Code (Compiled Once)
```cpp
// Compiled against TensorRT 10.0
IRuntime* runtime = createInferRuntime(logger);
runtime->setDLACore(0);  // Calls through mImpl
```

### What Happens
```
1. User calls: runtime->setDLACore(0)
2. IRuntime::setDLACore(0) [inline - in user's binary]
3. mImpl->setDLACore(0) [virtual call through VRuntime]
4. RuntimeImpl::setDLACore(0) [actual implementation in library]
```

### When Library Updates to 10.1
- User's compiled binary still works
- No recompilation needed
- New features available if user updates headers and recompiles
- Old features continue to work exactly as before

## Why VRuntime is Abstract

### Q: Why not make VRuntime concrete?

**A:** VRuntime must be abstract because:

1. **Multiple Implementations**: Different backends or versions can implement VRuntime differently
2. **Runtime Selection**: The actual implementation is selected at runtime via factory functions
3. **Testing**: Mock implementations can be created for testing
4. **Flexibility**: Implementation can vary by platform, configuration, or version

## Comparison with Alternative Approaches

### Alternative 1: Direct Virtual Methods in IRuntime
```cpp
class IRuntime {
    virtual void setDLACore(int32_t core) = 0;
};
```
**Problem:** Adding new virtual methods breaks ABI ❌

### Alternative 2: Concrete RuntimeImpl
```cpp
class RuntimeImpl : public IRuntime {
    void setDLACore(int32_t core) override;
};
```
**Problem:** Implementation details exposed, ABI breaks on changes ❌

### Current Approach: VRuntime Abstraction
```cpp
class IRuntime {
    void setDLACore(int32_t core) { mImpl->setDLACore(core); }
    VRuntime* mImpl;
};
```
**Benefit:** ABI stable, implementation hidden, forward compatible ✅

## Performance Impact

The extra indirection has **minimal performance impact**:
- One pointer dereference: ~1-2 CPU cycles
- Virtual function call: Same as direct virtual methods
- Modern CPUs handle this efficiently with branch prediction
- The benefits far outweigh the negligible cost

## Related Design Patterns

This pattern combines several well-known design patterns:

1. **Pimpl (Pointer to Implementation)**: Hides implementation details
2. **Bridge Pattern**: Separates abstraction from implementation
3. **Strategy Pattern**: Different implementations can be swapped
4. **Interface Segregation**: Clean separation of concerns

## Conclusion

The VRuntime pattern is **not meaningless**—it's a sophisticated solution to a real problem:

**Problem:** How to evolve a C++ library over time while maintaining binary compatibility?

**Solution:** Use an abstract implementation layer (VRuntime) as a versioning boundary between the public API (IRuntime) and internal implementation (RuntimeImpl).

This pattern is essential for:
- ✅ Large-scale production libraries
- ✅ Binary distributions
- ✅ Plugin ecosystems
- ✅ Long-term maintenance
- ✅ Backward compatibility

While it adds complexity, it's a necessary trade-off for a mature, widely-used library like TensorRT that must balance innovation with stability.

## Additional Resources

For a comprehensive explanation with more examples and details, see:
- **[ARCHITECTURE_DESIGN_PATTERNS.md](./ARCHITECTURE_DESIGN_PATTERNS.md)** - Full documentation of this pattern
- **[CODING-GUIDELINES.md](../CODING-GUIDELINES.md)** - TensorRT coding standards
- **include/NvInferRuntime.h** - Public API implementation
- **include/NvInferImpl.h** - Abstract implementation interfaces

---

**Issue Status:** ✅ Resolved with documentation

This is a **design pattern question**, not a bug. The architecture is working as intended to provide ABI stability and forward compatibility.
