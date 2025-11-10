# TensorRT API Design Pattern Documentation

This directory contains comprehensive documentation explaining TensorRT's API design pattern, specifically addressing **GitHub Issue #4620** about the purpose of the `VRuntime` abstract implementation class.

## Quick Answer

**Q**: Why does `IRuntime` use `VRuntime` as an abstract implementation instead of directly using a concrete class like `RuntimeImpl`?

**A**: `VRuntime` provides **ABI (Application Binary Interface) stability**, enabling binary compatibility across TensorRT versions without requiring users to recompile their applications.

## Documentation Files

### 1. **ISSUE_4620_SOLUTION_SUMMARY.md** 📋
**Start here!** A concise summary of the issue and solution.

- Quick explanation of the problem and solution
- Side-by-side comparison of designs with/without VRuntime
- Key benefits and trade-offs
- Suggested GitHub issue response

### 2. **API_DESIGN_PATTERN.md** 📚
**Comprehensive guide** to the three-layer architecture pattern.

- Detailed explanation of the pattern
- Why it's necessary for shared libraries
- How it provides ABI stability
- Forward/backward compatibility mechanisms
- Comparison with direct implementation
- Benefits, trade-offs, and related patterns

### 3. **API_DESIGN_PATTERN_EXAMPLE.cpp** 💻
**Working code example** demonstrating the pattern.

- Complete C++ code showing both approaches
- Bad design (without VRuntime) with problems highlighted
- Good design (with VRuntime) with benefits highlighted
- Demonstrates ABI stability in action
- Includes detailed comments explaining each part

### 4. **API_DESIGN_PATTERN_DIAGRAM.txt** 📊
**Visual diagrams** and architecture overview.

- ASCII art diagrams of the three-layer architecture
- Call flow diagrams showing method dispatch
- Memory layout comparisons
- V-table layout explanation
- ABI stability comparison (with/without VRuntime)
- Factory pattern illustration

### 5. **ISSUE_4620_RESPONSE.md** 💬
**Detailed response** suitable for posting to the GitHub issue.

- Comprehensive explanation for the issue reporter
- Three-layer architecture breakdown
- Key benefits with examples
- How it works (step-by-step)
- Why not use RuntimeImpl directly
- Trade-offs and conclusion

## The Pattern in a Nutshell

### Three-Layer Architecture

```
User Application
      ↓
┌─────────────────────────────────┐
│ IRuntime (Public API)           │  ← User-facing interface
│ - Inline methods                │
│ - Delegates to mImpl            │
└─────────────────────────────────┘
      ↓ mImpl (VRuntime*)
┌─────────────────────────────────┐
│ VRuntime (Abstract Interface)   │  ← Stable ABI contract
│ - Pure virtual methods          │
│ - Crosses library boundary      │
└─────────────────────────────────┘
      ↓ inheritance
┌─────────────────────────────────┐
│ RuntimeImpl (Concrete)          │  ← Hidden implementation
│ - Actual implementation         │
│ - Can change freely             │
└─────────────────────────────────┘
```

### Key Insight

The `VRuntime` interface acts as a **stable contract** between user code and the TensorRT library. As long as the v-table layout remains compatible, the concrete implementation can evolve freely without breaking binary compatibility.

## Why This Matters

### Without VRuntime ❌
```cpp
class IRuntime {
    RuntimeImpl* mImpl;  // Direct pointer to concrete class
};
```

**Problem**: Any change to `RuntimeImpl` (adding members, reordering, etc.) breaks ABI.
**Impact**: Users must recompile with every TensorRT update.

### With VRuntime ✅
```cpp
class IRuntime {
    apiv::VRuntime* mImpl;  // Pointer to abstract interface
};
```

**Solution**: `VRuntime` provides stable interface; `RuntimeImpl` can change freely.
**Impact**: Users can upgrade TensorRT without recompiling!

## Key Benefits

1. **🎯 ABI Stability**: Binary compatibility across versions
2. **🔒 Library Safety**: Safe boundary crossing with virtual dispatch
3. **🔐 Implementation Hiding**: Internal details never exposed
4. **⏭️ Forward Compatibility**: New features added safely
5. **📦 Version Management**: Multiple versions supported

## Real-World Impact

### Scenario: TensorRT Update

**Without VRuntime**:
1. NVIDIA releases TensorRT 10.1 → 10.2
2. Internal implementation changes
3. ❌ All users must recompile their applications
4. ❌ Deployment nightmare for production systems

**With VRuntime**:
1. NVIDIA releases TensorRT 10.1 → 10.2
2. Internal implementation changes
3. ✅ Users just replace the library file
4. ✅ Applications continue working without recompilation
5. ✅ Smooth upgrade path for production systems

## Performance Impact

**Cost**: One extra virtual function call per API method

**Overhead**: Typically 1-2 nanoseconds on modern CPUs

**Benefit**: Binary compatibility across versions

**Verdict**: Negligible cost for massive user benefit!

## Related Patterns

- **PImpl (Pointer to Implementation)**: Similar concept, VRuntime adds virtual dispatch
- **Bridge Pattern**: Separates interface from implementation
- **Abstract Factory**: Used in `createInferRuntime()`
- **COM (Component Object Model)**: Microsoft's v-table based ABI stability

## Industry Examples

This pattern is used by many professional C++ libraries:

- **Qt Framework**: Uses d-pointers for ABI stability
- **Boost Libraries**: Uses PImpl idiom extensively
- **Microsoft COM**: V-table based binary compatibility
- **LLVM/Clang**: Abstract interfaces for plugin systems
- **OpenCV**: Similar patterns for library stability

## Code References

### Key Files in TensorRT

- **`include/NvInferRuntime.h`**: Public API definitions (IRuntime)
- **`include/NvInferImpl.h`**: Virtual implementation interfaces (VRuntime)
- **`CODING-GUIDELINES.md`**: Section on "Special Considerations for API"

### Key Code Locations

```cpp
// Public API (NvInferRuntime.h, line ~1864)
class IRuntime : public INoCopy {
    void setDLACore(int32_t dlaCore) noexcept {
        mImpl->setDLACore(dlaCore);  // Delegates to VRuntime
    }
protected:
    apiv::VRuntime* mImpl;
};

// Abstract interface (NvInferImpl.h, line ~276)
class VRuntime : public VRoot {
public:
    virtual void setDLACore(int32_t) noexcept = 0;
    // ... pure virtual methods
};

// Factory function (NvInferRuntime.h, line ~5340)
inline IRuntime* createInferRuntime(ILogger& logger) noexcept {
    return static_cast<IRuntime*>(
        createInferRuntime_INTERNAL(&logger, NV_TENSORRT_VERSION)
    );
}
```

## Learning Path

### For Quick Understanding:
1. Read **ISSUE_4620_SOLUTION_SUMMARY.md** (5 minutes)
2. Look at diagrams in **API_DESIGN_PATTERN_DIAGRAM.txt** (5 minutes)

### For Detailed Understanding:
1. Read **API_DESIGN_PATTERN.md** (15 minutes)
2. Study **API_DESIGN_PATTERN_EXAMPLE.cpp** (15 minutes)
3. Review **API_DESIGN_PATTERN_DIAGRAM.txt** (10 minutes)

### For Implementation:
1. Study the example code in **API_DESIGN_PATTERN_EXAMPLE.cpp**
2. Review TensorRT source files mentioned above
3. Read **CODING-GUIDELINES.md** section on API design

## FAQ

### Q: Is this just the PImpl idiom?
**A**: Similar, but VRuntime adds virtual dispatch for ABI stability across a shared library boundary. It's PImpl + virtual dispatch + version management.

### Q: Why not just use a concrete class?
**A**: Concrete classes expose their memory layout. Any change breaks ABI, requiring user recompilation.

### Q: What's the performance cost?
**A**: One extra virtual call per method (~1-2ns). Negligible compared to the benefit of binary compatibility.

### Q: Can't we just use versioned symbols?
**A**: Versioned symbols help but don't solve the fundamental problem of memory layout changes. VRuntime provides a cleaner, more maintainable solution.

### Q: Is this pattern common?
**A**: Yes! It's used by Qt, Boost, COM, LLVM, and many other professional C++ libraries.

### Q: Why not just make everything header-only?
**A**: Header-only libraries force recompilation and expose all implementation details. For a large library like TensorRT, this is impractical.

## Conclusion

The `VRuntime` pattern is **not meaningless** – it's a sophisticated and essential design pattern that enables TensorRT to:

1. ✅ Maintain binary compatibility across versions
2. ✅ Evolve internally without breaking user code
3. ✅ Provide a professional, production-grade API
4. ✅ Follow industry best practices
5. ✅ Minimize user friction during upgrades

This pattern is a hallmark of mature, professional C++ library design and is critical to TensorRT's success as a widely-deployed inference library.

## Contributing

If you have questions or suggestions about this documentation:

1. Open an issue on the TensorRT GitHub repository
2. Reference this documentation in your issue
3. Provide specific questions or suggestions for improvement

## License

This documentation is part of the TensorRT Open Source Software project and is licensed under the Apache License 2.0.

---

**Last Updated**: November 2025  
**Related Issue**: GitHub Issue #4620  
**TensorRT Version**: 10.13.3.9
