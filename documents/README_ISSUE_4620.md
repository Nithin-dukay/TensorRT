# GitHub Issue #4620 Resolution

## Issue: Meaning of Virtual Class Implementation of IRuntime

**Status**: Resolved - Documentation Added  
**Type**: Question / Architecture Clarification  
**Module**: Runtime

## Summary

This issue asked why TensorRT uses `VRuntime` as an abstract implementation class instead of directly using a concrete non-abstract class like `RuntimeImpl`.

## Resolution

The `VRuntime` abstract class is **essential** for TensorRT's ABI (Application Binary Interface) stability. It's not meaningless—it serves as a critical compatibility layer that allows TensorRT to evolve while maintaining binary compatibility with existing applications and plugins.

## Documentation Added

Three new documentation files have been created to explain this design pattern:

### 1. `DESIGN_PATTERN_EXPLANATION.md`
**Purpose**: Comprehensive explanation of the three-layer architecture  
**Contents**:
- Overview of the pattern
- Detailed explanation of each layer (IRuntime, VRuntime, RuntimeImpl)
- Why this design is necessary
- Benefits for ABI stability
- Comparison with direct implementation
- Related design patterns

### 2. `design_pattern_example.cpp`
**Purpose**: Working code example demonstrating the pattern  
**Contents**:
- Approach 1: Direct implementation (problematic)
- Approach 2: TensorRT's V* pattern (correct)
- Demonstration of why VRuntime is necessary
- Compilation and execution instructions
- Expected output

**To compile and run**:
```bash
g++ -std=c++14 -o design_pattern_example design_pattern_example.cpp
./design_pattern_example
```

### 3. `ISSUE_4620_RESPONSE.md`
**Purpose**: Concise response suitable for GitHub issue comment  
**Contents**:
- Direct answer to the question
- Three-layer architecture explanation
- Why this design is used
- Real-world impact
- Comparison table
- Conclusion

## Key Takeaways

### The Three-Layer Architecture

```
┌─────────────────────────────────────┐
│  User Code                          │
└─────────────────┬───────────────────┘
                  │
┌─────────────────▼───────────────────┐
│  IRuntime (Public Interface)        │
│  - No virtual methods               │
│  - Inline delegation                │
│  - Stable API                       │
└─────────────────┬───────────────────┘
                  │ mImpl pointer
┌─────────────────▼───────────────────┐
│  VRuntime (Virtual Interface)       │
│  - Pure virtual methods             │
│  - ABI boundary                     │
│  - Extensible                       │
└─────────────────┬───────────────────┘
                  │ virtual dispatch
┌─────────────────▼───────────────────┐
│  RuntimeImpl (Concrete)             │
│  - Hidden in library                │
│  - Actual implementation            │
│  - Can change freely                │
└─────────────────────────────────────┘
```

### Why VRuntime Exists

1. **ABI Stability**: Maintains binary compatibility across versions
2. **API Evolution**: New methods can be added without breaking existing code
3. **Implementation Hiding**: Internal details are encapsulated
4. **Version Compatibility**: Old apps work with new libraries
5. **Plugin Ecosystem**: Plugins remain compatible across versions

### Without VRuntime (Problematic)

```cpp
class IRuntime {
    virtual void method1() = 0;
    virtual void method2() = 0;
    // Adding method3 breaks ABI! ❌
};
```

### With VRuntime (Correct)

```cpp
// Public interface - no vtable
class IRuntime {
    void method1() { mImpl->method1(); }
    void method2() { mImpl->method2(); }
    void method3() { mImpl->method3(); }  // Safe to add! ✅
protected:
    VRuntime* mImpl;
};

// Virtual interface - extensible
class VRuntime {
    virtual void method1() = 0;
    virtual void method2() = 0;
    virtual void method3() = 0;  // Safe to add at end! ✅
};
```

## Impact

This design pattern is used throughout TensorRT for all major interfaces:
- `IRuntime` → `VRuntime`
- `IRefitter` → `VRefitter`
- `ICudaEngine` → `VCudaEngine`
- `IExecutionContext` → `VExecutionContext`
- `IBuilder` → `VBuilder`
- And many more...

It's a fundamental architectural decision that enables TensorRT's stability and longevity.

## Related Files

- `include/NvInferRuntime.h` - Public API definitions
- `include/NvInferImpl.h` - Virtual interface definitions (apiv namespace)
- `include/NvInfer.h` - Builder and other public APIs

## Warning in API

All public interface classes include this warning:

> ⚠️ **Warning**: Do not inherit from this class, as doing so will break forward-compatibility of the API and ABI.

This warning exists because user inheritance would bypass the ABI stability layer provided by the V* classes.

## Conclusion

The `VRuntime` abstract class is **not meaningless**. It's a sophisticated design pattern that:
- Solves real ABI compatibility problems
- Enables TensorRT to evolve safely
- Supports a robust plugin ecosystem
- Maintains backward and forward compatibility

This is a deliberate architectural choice that prioritizes long-term stability over simplicity, which is essential for a widely-deployed library like TensorRT.

## For More Information

- Read `DESIGN_PATTERN_EXPLANATION.md` for comprehensive details
- Run `design_pattern_example.cpp` to see the pattern in action
- See `ISSUE_4620_RESPONSE.md` for a concise summary
- Refer to the [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
