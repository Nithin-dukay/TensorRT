# VRuntime Pattern - Quick Reference Card

## One-Sentence Answer

**VRuntime provides ABI stability, allowing TensorRT to evolve internally while maintaining binary compatibility with applications compiled against older versions.**

## The Problem

```cpp
// WITHOUT VRuntime
class IRuntime {
    RuntimeImpl* mImpl;  // ❌ Direct pointer
};
```

**Issue**: Changing `RuntimeImpl` breaks ABI → Users must recompile

## The Solution

```cpp
// WITH VRuntime
class IRuntime {
    apiv::VRuntime* mImpl;  // ✅ Abstract interface
};
```

**Benefit**: `VRuntime` is stable → `RuntimeImpl` can change freely

## Three Layers

```
IRuntime      → Public API (user sees this)
    ↓
VRuntime      → Stable contract (ABI boundary)
    ↓
RuntimeImpl   → Implementation (can change)
```

## Key Benefits

| Benefit | Description |
|---------|-------------|
| 🎯 **ABI Stability** | Binary compatibility across versions |
| 🔒 **Library Safety** | Safe boundary crossing |
| 🔐 **Hiding** | Implementation details hidden |
| ⏭️ **Forward Compat** | New features added safely |
| 📦 **Versioning** | Multiple versions supported |

## Real Impact

### Without VRuntime
- TensorRT 10.1 → 10.2 update
- ❌ All users must recompile
- ❌ Production deployment nightmare

### With VRuntime
- TensorRT 10.1 → 10.2 update
- ✅ Just replace library file
- ✅ Apps work without recompiling

## Performance

- **Cost**: 1 extra virtual call (~1-2ns)
- **Benefit**: Binary compatibility
- **Verdict**: Worth it!

## Industry Use

- Qt Framework (d-pointers)
- Boost Libraries (PImpl)
- Microsoft COM (v-tables)
- LLVM/Clang (abstract interfaces)

## Code Example

```cpp
// User code
runtime->setDLACore(0);

// IRuntime (inline)
void setDLACore(int32_t dlaCore) {
    mImpl->setDLACore(dlaCore);  // Delegate
}

// VRuntime (abstract)
virtual void setDLACore(int32_t) = 0;

// RuntimeImpl (concrete)
void setDLACore(int32_t dlaCore) override {
    mDlaCore = dlaCore;  // Actual work
}
```

## Why Not Direct Implementation?

| Aspect | Direct | With VRuntime |
|--------|--------|---------------|
| ABI Stability | ❌ Breaks | ✅ Stable |
| Recompile Needed | ❌ Yes | ✅ No |
| Implementation Hiding | ❌ Exposed | ✅ Hidden |
| Version Management | ❌ Hard | ✅ Easy |

## Conclusion

**VRuntime is NOT meaningless** – it's essential for professional C++ library design!

## Learn More

- `README_API_DESIGN.md` - Start here
- `API_DESIGN_PATTERN.md` - Detailed explanation
- `API_DESIGN_PATTERN_EXAMPLE.cpp` - Code examples
- `API_DESIGN_PATTERN_DIAGRAM.txt` - Visual diagrams

---

**TL;DR**: VRuntime = ABI stability = Users don't recompile = Happy users! 🎉
