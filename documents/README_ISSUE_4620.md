# Documentation for GitHub Issue #4620

## Issue: Meaning of Virtual Class Implementation of IRuntime

**Original Question**: Why do classes like IRuntime use VRuntime as implementation instead of directly using a non-abstract class like RuntimeImpl?

## Documentation Files

This directory contains comprehensive documentation explaining the TensorRT API design pattern:

### 1. [ISSUE_4620_RESPONSE.md](./ISSUE_4620_RESPONSE.md)
**Quick answer and summary** - Start here for a concise explanation of why VRuntime exists and what problems it solves.

**Contents:**
- Short answer to the question
- Three-layer architecture explanation
- Comparison: with vs without VRuntime
- Real-world examples
- Design pattern classification

### 2. [API_DESIGN_PATTERN.md](./API_DESIGN_PATTERN.md)
**Comprehensive technical documentation** - Deep dive into the architecture and design decisions.

**Contents:**
- Detailed architecture overview
- ABI stability explanation
- Version compatibility mechanisms
- Code examples with all three layers
- Factory pattern integration
- Comparison with traditional Pimpl idiom
- Benefits and trade-offs
- References to source code

### 3. [API_ARCHITECTURE_DIAGRAM.md](./API_ARCHITECTURE_DIAGRAM.md)
**Visual diagrams and illustrations** - ASCII diagrams showing the architecture from multiple perspectives.

**Contents:**
- High-level architecture diagram
- Method call flow
- Comparison diagrams (with/without VRuntime)
- Version compatibility illustration
- Dynamic runtime loading diagram
- Class hierarchy
- Memory layout
- ABI stability visualization

## Quick Summary

### The Answer

TensorRT uses **VRuntime** (an abstract interface) instead of a concrete **RuntimeImpl** class to achieve:

1. **ABI Stability** - Applications don't break when TensorRT is updated
2. **Version Compatibility** - Different runtime versions can coexist
3. **Dynamic Loading** - Different implementations can be loaded at runtime
4. **Forward Compatibility** - New features can be added without breaking existing code

### The Architecture

```
IRuntime (Public API)
    ↓ mImpl pointer
VRuntime (Abstract Implementation Interface)
    ↓ implements
RuntimeImpl (Concrete Implementation - not exposed)
```

### Why It Matters

Without this design:
- ❌ Every TensorRT update would break existing applications
- ❌ Users would need to recompile for each version
- ❌ No dynamic runtime loading
- ❌ No version-compatible engines

With this design:
- ✅ Applications work across TensorRT versions
- ✅ No recompilation needed
- ✅ Dynamic runtime loading works
- ✅ Version-compatible engines supported

## Key Source Files

The design is implemented across these files:

1. **`include/NvInferRuntime.h`** (Line 1864)
   - Public API: `IRuntime` class definition
   - Contains inline methods that delegate to `mImpl`

2. **`include/NvInferImpl.h`** (Line 276)
   - Abstract implementation: `VRuntime` class definition
   - Pure virtual interface for implementations

3. **TensorRT Library** (not in public headers)
   - Concrete implementation: `RuntimeImpl` class
   - Actual implementation details

## Design Pattern

This is an **enhanced Pimpl (Pointer to Implementation) idiom** that combines:

- **Pimpl Idiom**: Hiding implementation behind a pointer
- **Abstract Factory**: Creating implementations through factories
- **Strategy Pattern**: Multiple implementations of same interface
- **Bridge Pattern**: Separating interface from implementation

The key innovation: Using an **abstract interface** (VRuntime) instead of a **concrete class** as the implementation pointer.

## Consistency Across TensorRT

This pattern is used throughout the TensorRT API:

| Public Interface | Abstract Implementation | Purpose |
|-----------------|------------------------|---------|
| `IRuntime` | `VRuntime` | Runtime engine deserialization |
| `IRefitter` | `VRefitter` | Engine weight refitting |
| `ICudaEngine` | `VCudaEngine` | Inference engine |
| `IExecutionContext` | `VExecutionContext` | Execution context |
| `IBuilder` | `VBuilder` | Engine building |
| `INetworkDefinition` | `VNetworkDefinition` | Network definition |

All follow the same three-layer architecture.

## Real-World Impact

This design enables critical TensorRT features:

### 1. Version-Compatible Engines
```cpp
// Build with kVERSION_COMPATIBLE flag
config->setFlag(BuilderFlag::kVERSION_COMPATIBLE);
```

### 2. Dynamic Runtime Loading
```cpp
// Load a different runtime version
IRuntime* leanRuntime = runtime->loadRuntime("/path/to/lean_runtime.so");
```

### 3. Backward Compatibility
```cpp
// Application compiled with TensorRT 10.0
// Works with TensorRT 10.7 library without recompilation
```

## For Developers

### If You're Using TensorRT:
- You interact with `IRuntime` (public API)
- You never see `VRuntime` or `RuntimeImpl` directly
- Your code remains compatible across TensorRT versions
- No need to understand the internal architecture

### If You're Contributing to TensorRT:
- Follow the three-layer pattern for new APIs
- Add new virtual methods at the END of V* classes
- Never change the order of existing virtual methods
- Maintain ABI compatibility

### If You're Designing Similar APIs:
- Consider this pattern for library APIs that need version stability
- Use abstract interfaces for implementation pointers
- Separate public API from implementation details
- Plan for future extensibility

## Conclusion

The **VRuntime abstract class is not meaningless** - it's a critical architectural component that enables TensorRT to:

- Maintain binary compatibility across versions
- Support advanced features like dynamic runtime loading
- Evolve and optimize without breaking user code
- Provide a stable, production-ready API

This is a sophisticated design pattern that makes TensorRT a professional-grade library suitable for production deployment.

## Additional Resources

- **TensorRT Documentation**: https://docs.nvidia.com/deeplearning/tensorrt/
- **TensorRT Developer Guide**: https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/
- **Source Code**: https://github.com/NVIDIA/TensorRT
- **API Reference**: See public headers in `include/` directory

## Questions?

If you have questions about this design pattern or TensorRT's architecture:

1. Review the documentation files in this directory
2. Check the source code references provided
3. Look for "forward-compatibility" warnings in public headers
4. Examine how other TensorRT classes follow the same pattern

---

**Created in response to**: GitHub Issue #4620  
**Date**: November 2025  
**TensorRT Version**: 10.13.3.9
