# Quick Reference: VRuntime Design Pattern

## TL;DR

**Q**: Why does TensorRT use `VRuntime` instead of a direct concrete implementation?

**A**: `VRuntime` provides **ABI stability** - it allows TensorRT to add new features without breaking existing compiled applications.

## The Pattern in 30 Seconds

```cpp
// ❌ WRONG: Direct virtual methods break ABI when changed
class IRuntime {
    virtual void method() = 0;  // Adding methods breaks compatibility
};

// ✅ RIGHT: Three-layer pattern maintains ABI stability
class IRuntime {
    void method() { mImpl->method(); }  // Inline, no vtable
protected:
    VRuntime* mImpl;  // Pointer to virtual interface
};

class VRuntime {
    virtual void method() = 0;  // Can be extended safely
};

class RuntimeImpl : public VRuntime {
    void method() override { /* implementation */ }
};
```

## Three Layers

| Layer | Class | Purpose | Location |
|-------|-------|---------|----------|
| 1 | `IRuntime` | Public API | `include/NvInferRuntime.h` |
| 2 | `VRuntime` | ABI Boundary | `include/NvInferImpl.h` |
| 3 | `RuntimeImpl` | Implementation | Internal (hidden) |

## Why It Matters

### Without VRuntime
```
TensorRT 10.0 → User compiles app
TensorRT 10.1 → Adds virtual method
Result: App crashes ❌
```

### With VRuntime
```
TensorRT 10.0 → User compiles app
TensorRT 10.1 → Adds method to VRuntime
Result: App works perfectly ✅
```

## Key Benefits

1. **ABI Stability** - Binary compatibility across versions
2. **API Evolution** - Add features without breaking code
3. **Plugin Compatibility** - Plugins work across versions
4. **Implementation Hiding** - Internal changes don't affect users
5. **Version Flexibility** - Old apps work with new libraries

## The Problem It Solves

### Vtable Layout Changes

**Direct Implementation**:
```
Version 1 vtable:        Version 2 vtable:
┌──────────┐            ┌──────────┐
│ method1  │ offset 0   │ method1  │ offset 0
│ method2  │ offset 8   │ method2  │ offset 8
└──────────┘            │ method3  │ offset 16  ← BREAKS v1 code!
                        └──────────┘
```

**VRuntime Pattern**:
```
IRuntime (v1 & v2):     VRuntime v1:           VRuntime v2:
┌──────────┐            ┌──────────┐            ┌──────────┐
│ mImpl    │ ← stable   │ method1  │ offset 0   │ method1  │ offset 0
└──────────┘            │ method2  │ offset 8   │ method2  │ offset 8
                        └──────────┘            │ method3  │ offset 16 ✅
                                                └──────────┘
```

## Real-World Example

```cpp
// User code (compiled with TensorRT 10.0)
IRuntime* runtime = createInferRuntime(logger);
runtime->setDLACore(0);  // Works with TensorRT 10.0, 10.1, 10.2, etc.

// What happens:
// 1. runtime->setDLACore(0) is inline (no vtable)
// 2. Calls mImpl->setDLACore(0)
// 3. Virtual dispatch to RuntimeImpl::setDLACore(0)
// 4. Works regardless of TensorRT version!
```

## Pattern Usage

This pattern is used for ALL major TensorRT interfaces:

- `IRuntime` → `VRuntime`
- `IRefitter` → `VRefitter`
- `ICudaEngine` → `VCudaEngine`
- `IExecutionContext` → `VExecutionContext`
- `IBuilder` → `VBuilder`
- `IBuilderConfig` → `VBuilderConfig`

## Warning

> ⚠️ **Do not inherit from IRuntime** (or any I* class)
> 
> This breaks forward-compatibility of the API and ABI!

## Comparison

| Aspect | Direct Implementation | VRuntime Pattern |
|--------|----------------------|------------------|
| ABI Stability | ❌ Breaks on changes | ✅ Maintained |
| Add Methods | ❌ Breaks compatibility | ✅ Safe |
| Binary Compatibility | ❌ Fragile | ✅ Robust |
| Version Compatibility | ❌ Poor | ✅ Excellent |
| Implementation Hiding | ❌ Exposed | ✅ Hidden |

## Related Patterns

- **Pimpl** (Pointer to Implementation)
- **Bridge Pattern**
- **Handle/Body Pattern**

TensorRT's pattern is optimized for shared library ABI stability.

## Documentation

For detailed information, see:

1. **`DESIGN_PATTERN_EXPLANATION.md`** - Comprehensive explanation
2. **`design_pattern_example.cpp`** - Working code example
3. **`architecture_diagram.txt`** - Visual diagrams
4. **`ISSUE_4620_RESPONSE.md`** - Concise summary
5. **`README_ISSUE_4620.md`** - Full documentation index

## Compile Example

```bash
cd documents/
g++ -std=c++14 -o design_pattern_example design_pattern_example.cpp
./design_pattern_example
```

## Key Takeaway

**VRuntime is NOT meaningless!**

It's a critical ABI stability layer that allows TensorRT to:
- Evolve without breaking existing applications
- Support a robust plugin ecosystem
- Maintain compatibility across versions
- Hide implementation details

This is a deliberate architectural choice that prioritizes **long-term stability** over simplicity.

## References

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [C++ ABI Compatibility](https://community.kde.org/Policies/Binary_Compatibility_Issues_With_C%2B%2B)
- [Pimpl Idiom](https://en.cppreference.com/w/cpp/language/pimpl)

---

**GitHub Issue**: #4620  
**Status**: Resolved - Documentation Added  
**Module**: Runtime
