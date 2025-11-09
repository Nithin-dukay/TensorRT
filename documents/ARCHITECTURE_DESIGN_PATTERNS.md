# TensorRT Architecture Design Patterns

## Table of Contents
1. [Overview](#overview)
2. [The VRuntime Pattern](#the-vruntime-pattern)
3. [Why Use This Pattern?](#why-use-this-pattern)
4. [Architecture Layers](#architecture-layers)
5. [Benefits](#benefits)
6. [Example Usage](#example-usage)
7. [Related Patterns](#related-patterns)

## Overview

TensorRT uses a sophisticated multi-layered architecture pattern for its public API interfaces. This document explains the design rationale behind using abstract implementation classes like `VRuntime` instead of concrete implementation classes.

## The VRuntime Pattern

### Architecture

The TensorRT API uses a three-layer architecture:

```
┌─────────────────────────────────────────┐
│  Public API Layer (IRuntime)            │  ← User-facing interface
│  - Inline methods only                  │
│  - No virtual methods (except dtor)     │
│  - Delegates to mImpl                   │
└──────────────┬──────────────────────────┘
               │ mImpl pointer
               ▼
┌─────────────────────────────────────────┐
│  Abstract Implementation (VRuntime)     │  ← ABI stability layer
│  - Pure virtual methods                 │
│  - Versioning boundary                  │
│  - Defined in NvInferImpl.h             │
└──────────────┬──────────────────────────┘
               │ implements
               ▼
┌─────────────────────────────────────────┐
│  Concrete Implementation (RuntimeImpl)  │  ← Internal implementation
│  - Actual business logic                │
│  - Can change between versions          │
│  - Not exposed in public headers        │
└─────────────────────────────────────────┘
```

### Code Example

**Public API (NvInferRuntime.h):**
```cpp
class IRuntime : public INoCopy
{
public:
    virtual ~IRuntime() noexcept = default;
    
    // Inline methods that delegate to mImpl
    void setDLACore(int32_t dlaCore) noexcept
    {
        mImpl->setDLACore(dlaCore);
    }
    
    int32_t getDLACore() const noexcept
    {
        return mImpl->getDLACore();
    }
    
protected:
    apiv::VRuntime* mImpl;  // Pointer to abstract implementation
};
```

**Abstract Implementation Layer (NvInferImpl.h):**
```cpp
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
};
}
```

## Why Use This Pattern?

### 1. **ABI (Application Binary Interface) Stability**

The primary reason for this pattern is to maintain ABI compatibility across different versions of TensorRT.

**Problem without VRuntime:**
```cpp
// Version 1.0
class RuntimeImpl {
    void setDLACore(int32_t core);
    int32_t getDLACore();
    // vtable has 2 entries
};

// Version 2.0 - BREAKS ABI!
class RuntimeImpl {
    void setDLACore(int32_t core);
    int32_t getDLACore();
    void setNewFeature(bool enable);  // New method changes vtable layout!
    // vtable now has 3 entries - incompatible with v1.0
};
```

**Solution with VRuntime:**
```cpp
// Version 1.0
class VRuntime {
    virtual void setDLACore(int32_t core) = 0;
    virtual int32_t getDLACore() = 0;
};

// Version 2.0 - ABI COMPATIBLE!
class VRuntime {
    virtual void setDLACore(int32_t core) = 0;
    virtual int32_t getDLACore() = 0;
    virtual void setNewFeature(bool enable) = 0;  // Added at end
};
```

New methods are always added at the **end** of the virtual function table, preserving compatibility with older compiled code.

### 2. **API/ABI Separation**

- **Public API (IRuntime)**: Stable, user-facing interface
- **Implementation ABI (VRuntime)**: Versioning boundary that can evolve
- **Internal Implementation**: Can change freely without affecting users

### 3. **Forward Compatibility**

Users compile against the public headers (`IRuntime`), but link against the shared library at runtime. The library can be updated with new features without requiring user code recompilation.

### 4. **Implementation Hiding**

The actual implementation class (e.g., `RuntimeImpl`) is completely hidden from users:
- Not in public headers
- Can use any internal data structures
- Can change implementation details freely
- Reduces compilation dependencies

### 5. **Version Management**

The `apiv` namespace (API versioning) allows TensorRT to:
- Support multiple API versions simultaneously
- Provide backward compatibility
- Manage deprecation gracefully

## Architecture Layers

### Layer 1: Public API (IRuntime)

**Location:** `include/NvInferRuntime.h`

**Characteristics:**
- User-facing interface
- Contains only inline methods (no vtable in IRuntime itself)
- Delegates all calls to `mImpl`
- Documented with Doxygen
- Stable across minor versions

**Warning in headers:**
```cpp
//! \\warning Do not inherit from this class, as doing so will break 
//! forward-compatibility of the API and ABI.
```

### Layer 2: Abstract Implementation (VRuntime)

**Location:** `include/NvInferImpl.h`

**Characteristics:**
- Pure virtual interface
- Hidden from Doxygen (`@cond SuppressDoxyWarnings`)
- Defines the ABI boundary
- New methods added at end for compatibility
- Part of `apiv` namespace

### Layer 3: Concrete Implementation (RuntimeImpl)

**Location:** Internal source files (not in public headers)

**Characteristics:**
- Actual implementation of functionality
- Can use any internal data structures
- Can change between versions
- Implements VRuntime interface

## Benefits

### For Library Developers

1. **Freedom to evolve**: Internal implementation can change without breaking users
2. **Add features safely**: New virtual methods can be added to VRuntime
3. **Maintain compatibility**: Old binaries work with new libraries
4. **Reduce recompilation**: Users don't need to recompile when library updates

### For Library Users

1. **Stable API**: Public interface remains consistent
2. **Binary compatibility**: Compiled code works with newer library versions
3. **Easy upgrades**: Drop-in replacement of shared libraries
4. **No recompilation**: Update library without rebuilding applications

### For the Ecosystem

1. **Plugin compatibility**: Plugins compiled against older versions still work
2. **Deployment flexibility**: Different applications can use different library versions
3. **Gradual migration**: Users can upgrade at their own pace

## Example Usage

### Creating a Runtime

```cpp
// User code
#include "NvInferRuntime.h"

// Create runtime through factory function
IRuntime* runtime = createInferRuntime(logger);

// Use the runtime - calls go through mImpl to actual implementation
runtime->setDLACore(0);
int32_t core = runtime->getDLACore();

// Cleanup
delete runtime;
```

### Internal Flow

```
User calls: runtime->setDLACore(0)
     ↓
IRuntime::setDLACore(0) [inline method]
     ↓
mImpl->setDLACore(0) [virtual call through VRuntime]
     ↓
RuntimeImpl::setDLACore(0) [actual implementation]
```

## Related Patterns

### 1. **Pimpl (Pointer to Implementation)**

The VRuntime pattern is an advanced form of Pimpl that adds an abstract interface layer.

**Traditional Pimpl:**
```cpp
class Widget {
    class Impl;
    Impl* pImpl;  // Pointer to concrete implementation
};
```

**TensorRT Pattern:**
```cpp
class IRuntime {
    VRuntime* mImpl;  // Pointer to abstract implementation
};
```

### 2. **Bridge Pattern**

Separates abstraction from implementation, allowing both to vary independently.

### 3. **Strategy Pattern**

Different concrete implementations of VRuntime can provide different strategies.

## Comparison: Direct Implementation vs VRuntime Pattern

### Without VRuntime (Direct Implementation)

```cpp
class IRuntime {
public:
    virtual void setDLACore(int32_t core) = 0;
    virtual int32_t getDLACore() = 0;
};

class RuntimeImpl : public IRuntime {
public:
    void setDLACore(int32_t core) override { /* impl */ }
    int32_t getDLACore() override { /* impl */ }
private:
    int32_t mDlaCore;
};
```

**Problems:**
- ❌ Adding new virtual methods breaks ABI
- ❌ Vtable layout changes affect all users
- ❌ Implementation details leak into public headers
- ❌ Requires recompilation for any changes

### With VRuntime (Current Pattern)

```cpp
// Public API
class IRuntime {
public:
    void setDLACore(int32_t core) { mImpl->setDLACore(core); }
    int32_t getDLACore() { return mImpl->getDLACore(); }
protected:
    VRuntime* mImpl;
};

// Abstract implementation
class VRuntime {
public:
    virtual void setDLACore(int32_t core) = 0;
    virtual int32_t getDLACore() = 0;
};

// Concrete implementation (not in headers)
class RuntimeImpl : public VRuntime {
    // Actual implementation
};
```

**Advantages:**
- ✅ New methods can be added to VRuntime safely
- ✅ Vtable changes don't affect compiled user code
- ✅ Implementation completely hidden
- ✅ No recompilation needed for library updates

## Frequently Asked Questions

### Q: Why not just use RuntimeImpl directly?

**A:** Using RuntimeImpl directly would expose implementation details and break ABI compatibility when the class changes. The VRuntime abstraction layer provides a stable versioning boundary.

### Q: Why is VRuntime abstract instead of concrete?

**A:** VRuntime being abstract allows:
1. Multiple implementations (e.g., different backends, versions)
2. Runtime selection of implementation
3. Better separation of interface from implementation
4. Easier testing with mock implementations

### Q: What does the 'V' in VRuntime stand for?

**A:** Most likely "Virtual" or "Versioned", indicating it's the virtual interface layer for versioning and ABI stability.

### Q: Why is VRuntime in the `apiv` namespace?

**A:** The `apiv` namespace indicates "API versioning" - this is the versioning boundary between the public API and internal implementation.

### Q: Can I inherit from IRuntime?

**A:** No. The documentation explicitly warns against this as it would break forward compatibility. IRuntime is designed to be used as-is, not extended.

### Q: How does this affect performance?

**A:** The performance impact is minimal:
- One extra level of indirection (pointer dereference)
- Virtual function call (same as direct virtual methods)
- Modern CPUs handle this efficiently
- The benefits far outweigh the negligible performance cost

## Conclusion

The VRuntime pattern is a sophisticated design choice that prioritizes:
- **ABI stability** over simplicity
- **Forward compatibility** over direct implementation
- **Flexibility** over performance (minimal impact)
- **User experience** over developer convenience

This pattern is essential for a library like TensorRT that:
- Has a large user base
- Needs to evolve over time
- Must maintain backward compatibility
- Provides binary distributions
- Supports plugins and extensions

While it adds complexity to the codebase, it provides significant value in terms of stability, compatibility, and maintainability for both library developers and users.

## References

- TensorRT Public API: `include/NvInferRuntime.h`
- Implementation Interfaces: `include/NvInferImpl.h`
- Coding Guidelines: `CODING-GUIDELINES.md`
- Factory Functions: `createInferRuntime_INTERNAL()`

---

*This document addresses GitHub Issue #4620: "Meaning of virtual class of implementation of IRuntime"*
