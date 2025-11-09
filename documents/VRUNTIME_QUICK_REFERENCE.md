# VRuntime Pattern - Quick Reference Card

## One-Sentence Summary
VRuntime is an abstract implementation layer that enables ABI stability and forward compatibility by providing a versioning boundary between the public API and internal implementation.

## The Pattern in 30 Seconds

```
User Code → IRuntime (inline) → VRuntime (virtual) → RuntimeImpl (concrete)
```

- **IRuntime**: What users see and use
- **VRuntime**: Where versions can evolve safely
- **RuntimeImpl**: Where the actual work happens

## Why It Exists

**Problem**: Adding methods to a C++ class breaks binary compatibility  
**Solution**: Add methods to VRuntime instead, which maintains ABI stability

## Key Insight

```cpp
// Without VRuntime - BREAKS
class Runtime {
    virtual void old();
    virtual void new();  // ← Breaks ABI!
};

// With VRuntime - WORKS
class VRuntime {
    virtual void old() = 0;
    virtual void new() = 0;  // ← Safe at end!
};
```

## Benefits at a Glance

| Benefit | Description |
|---------|-------------|
| 🔒 ABI Stable | New methods don't break old binaries |
| 🚀 No Recompile | Users update library without rebuilding |
| 🔐 Hidden Impl | Internal code completely private |
| ⏭️ Forward Compatible | Old apps work with new libraries |
| 🔄 Drop-in Replace | Seamless library updates |

## Code Flow

```cpp
// User writes:
runtime->setDLACore(0);

// Expands to:
IRuntime::setDLACore(0)           // Inline in user's binary
  → mImpl->setDLACore(0)          // Virtual call through VRuntime
    → RuntimeImpl::setDLACore(0)  // Actual implementation in library
```

## When to Use This Pattern

✅ **Use when:**
- Building a library with binary distribution
- Need to maintain backward compatibility
- Want to hide implementation details
- Support plugin ecosystems
- Long-term maintenance expected

❌ **Don't use when:**
- Building an application (not a library)
- No binary compatibility requirements
- Simplicity is more important than stability
- No version evolution expected

## Common Misconceptions

| Myth | Reality |
|------|---------|
| "It's just extra complexity" | It's essential for ABI stability |
| "RuntimeImpl would be simpler" | Would break on every update |
| "Performance overhead is high" | Negligible (one pointer dereference) |
| "It's unnecessary abstraction" | Enables forward compatibility |

## Real-World Scenario

```
Timeline:
├─ Day 1: User compiles app with TensorRT 10.0
├─ Day 30: TensorRT 10.1 released (new features)
├─ Day 31: User updates library (no recompile)
└─ Result: ✅ App works + bug fixes + performance

Without VRuntime:
└─ Result: ❌ App crashes or requires recompilation
```

## Architecture Layers

```
┌─────────────────────────────────┐
│ Public API (NvInferRuntime.h)  │ ← Users compile against this
│ - IRuntime                      │
│ - Inline methods only           │
└────────────┬────────────────────┘
             │ mImpl
┌────────────▼────────────────────┐
│ ABI Layer (NvInferImpl.h)      │ ← Versioning boundary
│ - VRuntime                      │
│ - Pure virtual methods          │
└────────────┬────────────────────┘
             │ implements
┌────────────▼────────────────────┐
│ Implementation (Internal)       │ ← Hidden from users
│ - RuntimeImpl                   │
│ - Actual logic                  │
└─────────────────────────────────┘
```

## Key Classes

| Class | Location | Purpose | Visibility |
|-------|----------|---------|------------|
| IRuntime | NvInferRuntime.h | Public API | User-facing |
| VRuntime | NvInferImpl.h | ABI boundary | Hidden (Doxygen suppressed) |
| RuntimeImpl | Internal .cpp | Implementation | Not in headers |

## Version Evolution

```
v1.0: VRuntime { method1(), method2() }
v1.1: VRuntime { method1(), method2(), method3() }  ← Added at end
v1.2: VRuntime { method1(), method2(), method3(), method4() }  ← Added at end

Apps compiled with v1.0 work with all versions ✅
```

## Performance

```
Cost: 1 pointer dereference + 1 virtual call
Time: ~1-2 CPU cycles
Impact: Negligible (<0.01% in typical workloads)
Benefit: Massive (ABI stability, no recompilation)
```

## Related Patterns

- **Pimpl**: Pointer to Implementation (VRuntime is advanced Pimpl)
- **Bridge**: Separates abstraction from implementation
- **Strategy**: Different implementations can be swapped
- **Facade**: Simplified interface to complex subsystem

## Quick Comparison

### Traditional Approach
```cpp
class IRuntime {
    virtual void method() = 0;  // ← Changing this breaks ABI
};
```

### VRuntime Approach
```cpp
class IRuntime {
    void method() { mImpl->method(); }  // ← Inline, stable
    VRuntime* mImpl;  // ← Points to versioned implementation
};
```

## FAQ Speed Round

**Q: Why abstract?**  
A: Allows multiple implementations and version flexibility

**Q: Performance cost?**  
A: Negligible (~1-2 CPU cycles)

**Q: Can I inherit IRuntime?**  
A: No, breaks forward compatibility

**Q: What's 'V' mean?**  
A: Virtual or Versioned

**Q: Why not just RuntimeImpl?**  
A: Would break ABI on every change

## Documentation Links

- 📖 Full Guide: `ARCHITECTURE_DESIGN_PATTERNS.md`
- 💬 Issue Response: `ISSUE_4620_RESPONSE.md`
- 📊 Diagrams: `VRUNTIME_PATTERN_DIAGRAM.md`
- 🗺️ Navigation: `README_ARCHITECTURE.md`

## Remember

> "The VRuntime pattern trades a small amount of complexity for massive gains in stability, compatibility, and maintainability."

## Cheat Sheet

```cpp
// Public API (what users see)
class IRuntime {
    void foo() { mImpl->foo(); }  // Inline delegation
protected:
    VRuntime* mImpl;  // Abstract implementation pointer
};

// ABI Boundary (versioning layer)
class VRuntime {
    virtual void foo() = 0;  // Pure virtual
    // New methods added at end
};

// Implementation (hidden)
class RuntimeImpl : public VRuntime {
    void foo() override { /* actual work */ }
};
```

## Bottom Line

**VRuntime exists to solve one critical problem:**

> How do you evolve a C++ library over time without breaking applications that were compiled against older versions?

**Answer:** Use an abstract implementation layer as a stable versioning boundary.

---

**Quick Reference Version**: 1.0  
**Last Updated**: November 2025  
**For**: TensorRT 10.x+
