# TensorRT Architecture Documentation

This directory contains documentation about TensorRT's internal architecture and design patterns.

## Documentation Files

### 1. [ARCHITECTURE_DESIGN_PATTERNS.md](./ARCHITECTURE_DESIGN_PATTERNS.md)
**Comprehensive guide to the VRuntime pattern**

A detailed explanation of TensorRT's multi-layered architecture pattern, covering:
- The three-layer architecture (IRuntime → VRuntime → RuntimeImpl)
- Why abstract implementation classes are used
- ABI stability and forward compatibility
- Benefits for developers and users
- Comparison with alternative approaches
- Performance considerations
- Related design patterns

**Read this if you want to understand:**
- Why TensorRT uses VRuntime instead of direct implementation
- How the architecture enables version compatibility
- The trade-offs and benefits of this design

### 2. [ISSUE_4620_RESPONSE.md](./ISSUE_4620_RESPONSE.md)
**Direct answer to GitHub Issue #4620**

A concise response explaining why `IRuntime` uses `VRuntime` as an abstract implementation layer instead of a concrete `RuntimeImpl` class.

**Read this if you want:**
- A quick answer to the specific question
- Real-world examples of ABI compatibility issues
- A summary of the key benefits

### 3. [VRUNTIME_PATTERN_DIAGRAM.md](./VRUNTIME_PATTERN_DIAGRAM.md)
**Visual diagrams and illustrations**

ASCII diagrams showing:
- Architecture overview
- Call flow diagrams
- Memory layout
- ABI compatibility comparison
- Version evolution timeline
- Class hierarchy
- Namespace organization

**Read this if you:**
- Prefer visual explanations
- Want to see the architecture at a glance
- Need diagrams for presentations or documentation

## Quick Start

### For Users Asking "Why VRuntime?"

1. Start with [ISSUE_4620_RESPONSE.md](./ISSUE_4620_RESPONSE.md) for a direct answer
2. Look at [VRUNTIME_PATTERN_DIAGRAM.md](./VRUNTIME_PATTERN_DIAGRAM.md) for visual understanding
3. Read [ARCHITECTURE_DESIGN_PATTERNS.md](./ARCHITECTURE_DESIGN_PATTERNS.md) for comprehensive details

### For Developers Working on TensorRT

1. Read [ARCHITECTURE_DESIGN_PATTERNS.md](./ARCHITECTURE_DESIGN_PATTERNS.md) thoroughly
2. Reference [VRUNTIME_PATTERN_DIAGRAM.md](./VRUNTIME_PATTERN_DIAGRAM.md) when explaining to others
3. Follow the patterns described when adding new APIs

## Key Concepts

### The VRuntime Pattern

TensorRT uses a three-layer architecture:

```
IRuntime (Public API)
    ↓ mImpl
VRuntime (Abstract Implementation - ABI Boundary)
    ↓ implements
RuntimeImpl (Concrete Implementation - Internal)
```

### Why This Matters

1. **ABI Stability**: New methods can be added without breaking existing binaries
2. **Forward Compatibility**: Applications work with newer library versions
3. **Implementation Hiding**: Internal details are completely hidden
4. **Version Management**: Multiple versions can coexist

### The Problem It Solves

**Without VRuntime:**
- Adding new methods breaks binary compatibility
- Users must recompile their applications
- Library updates are risky and disruptive

**With VRuntime:**
- New methods can be added safely
- No recompilation needed
- Drop-in library replacement works

## Related Files in Repository

### Public API Headers
- `include/NvInferRuntime.h` - Public API (IRuntime, IRefitter, etc.)
- `include/NvInfer.h` - Builder API
- `include/NvInferRuntimeCommon.h` - Common runtime types

### Implementation Headers
- `include/NvInferImpl.h` - Abstract implementation interfaces (VRuntime, VRefitter, etc.)

### Guidelines
- `CODING-GUIDELINES.md` - TensorRT coding standards
- `CONTRIBUTING.md` - Contribution guidelines

## Frequently Asked Questions

### Q: Why is this pattern necessary?

**A:** TensorRT is a production library with a large user base. Binary compatibility is essential for:
- Seamless library updates
- Plugin ecosystem stability
- Enterprise deployment scenarios
- Gradual migration paths

### Q: What's the performance cost?

**A:** Minimal - one extra pointer dereference and a virtual function call (which would exist anyway). Modern CPUs handle this efficiently.

### Q: Can I inherit from IRuntime?

**A:** No. The documentation explicitly warns against this as it would break forward compatibility.

### Q: What does 'V' in VRuntime mean?

**A:** Most likely "Virtual" or "Versioned" - it's the virtual interface layer for versioning and ABI stability.

### Q: Why is VRuntime in the `apiv` namespace?

**A:** `apiv` stands for "API versioning" - this is the versioning boundary between public API and internal implementation.

## Design Principles

This architecture follows several key principles:

1. **Stability over Simplicity**: Prioritizes ABI stability even if it adds complexity
2. **User Experience First**: Users shouldn't need to recompile for library updates
3. **Implementation Freedom**: Internal code can evolve without affecting users
4. **Forward Compatibility**: New features don't break old code
5. **Clear Boundaries**: Separation between API, ABI, and implementation

## Contributing

When adding new features to TensorRT:

1. **Public API** (IRuntime): Add inline methods that delegate to mImpl
2. **Abstract Implementation** (VRuntime): Add pure virtual methods at the END
3. **Concrete Implementation** (RuntimeImpl): Implement the actual functionality

**Important:** Always add new virtual methods at the end of VRuntime to maintain ABI compatibility!

## Additional Resources

### External References
- [C++ ABI Stability](https://community.kde.org/Policies/Binary_Compatibility_Issues_With_C%2B%2B)
- [Pimpl Idiom](https://en.cppreference.com/w/cpp/language/pimpl)
- [Bridge Pattern](https://refactoring.guru/design-patterns/bridge)

### TensorRT Documentation
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [TensorRT API Reference](https://docs.nvidia.com/deeplearning/tensorrt/api/index.html)

## Issue Resolution

This documentation was created to address:
- **GitHub Issue #4620**: "Meaning of virtual class of implementation of IRuntime"

The issue questioned why TensorRT uses an abstract class (VRuntime) as an implementation layer instead of a concrete class (RuntimeImpl). This documentation explains that it's a deliberate architectural choice for ABI stability and forward compatibility.

**Status**: ✅ Resolved with comprehensive documentation

## Feedback

If you have questions or suggestions about this documentation:
1. Open an issue on GitHub
2. Reference these documentation files
3. Suggest improvements or clarifications

---

**Last Updated**: November 2025  
**Applies to**: TensorRT 10.x and later  
**Maintained by**: TensorRT Team
