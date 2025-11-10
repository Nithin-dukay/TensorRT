# VRuntime Architecture: Visual Explanation

## The Three-Layer Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        APPLICATION CODE                              │
│                     (Compiled by User)                               │
│                                                                       │
│  IRuntime* runtime = createInferRuntime(logger);                    │
│  runtime->setDLACore(0);                                            │
│  ICudaEngine* engine = runtime->deserializeCudaEngine(blob, size);  │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    │ Uses public API
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    LAYER 1: PUBLIC API                               │
│                  (NvInferRuntime.h - Public Header)                  │
│                                                                       │
│  class IRuntime : public INoCopy                                     │
│  {                                                                    │
│  public:                                                              │
│      void setDLACore(int32_t dlaCore) noexcept                       │
│      {                                                                │
│          mImpl->setDLACore(dlaCore);  // ← Inline delegation        │
│      }                                                                │
│                                                                       │
│      ICudaEngine* deserializeCudaEngine(void const* blob, size_t sz) │
│      {                                                                │
│          return mImpl->deserializeCudaEngine(blob, sz);              │
│      }                                                                │
│                                                                       │
│  protected:                                                           │
│      apiv::VRuntime* mImpl;  // ← Only a pointer!                   │
│  };                                                                   │
│                                                                       │
│  Size: sizeof(void*) = 8 bytes (64-bit)                             │
│  Layout: STABLE - never changes!                                     │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    │ mImpl pointer
                                    │ Crosses shared library boundary
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│              LAYER 2: VIRTUAL IMPLEMENTATION INTERFACE               │
│                  (NvInferImpl.h - Public Header)                     │
│                                                                       │
│  namespace apiv {                                                     │
│                                                                       │
│  class VRuntime : public VRoot                                       │
│  {                                                                    │
│  public:                                                              │
│      virtual void setDLACore(int32_t dlaCore) noexcept = 0;         │
│      virtual ICudaEngine* deserializeCudaEngine(                     │
│          void const* blob, std::size_t size) noexcept = 0;          │
│      virtual void setGpuAllocator(IGpuAllocator*) noexcept = 0;     │
│      virtual ILogger* getLogger() const noexcept = 0;               │
│      // ... all other methods as pure virtual                        │
│                                                                       │
│      // New methods added at the end for version compatibility       │
│      virtual ICudaEngine* deserializeCudaEngineV2(                   │
│          IStreamReaderV2&) noexcept = 0;  // Added in v10.7         │
│  };                                                                   │
│                                                                       │
│  }  // namespace apiv                                                │
│                                                                       │
│  Characteristics:                                                     │
│  - Pure virtual (abstract)                                           │
│  - No data members                                                   │
│  - Stable vtable layout                                              │
│  - Can add methods at end                                            │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    │ Virtual dispatch
                                    │ Inside TensorRT library
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│              LAYER 3: CONCRETE IMPLEMENTATION                        │
│                  (NOT in public headers!)                            │
│                  (Inside libnvinfer.so / nvinfer.dll)                │
│                                                                       │
│  class RuntimeImpl : public apiv::VRuntime                           │
│  {                                                                    │
│  public:                                                              │
│      void setDLACore(int32_t dlaCore) noexcept override              │
│      {                                                                │
│          mDlaCore = dlaCore;  // ← Actual implementation            │
│      }                                                                │
│                                                                       │
│      ICudaEngine* deserializeCudaEngine(                             │
│          void const* blob, std::size_t size) noexcept override       │
│      {                                                                │
│          // Complex deserialization logic here...                    │
│          return new CudaEngineImpl(...);                             │
│      }                                                                │
│                                                                       │
│  private:                                                             │
│      // All the actual data members                                  │
│      std::string mTempDirectory;                                     │
│      std::vector<IPlugin*> mPlugins;                                 │
│      std::unique_ptr<PluginRegistry> mRegistry;                      │
│      ILogger* mLogger;                                               │
│      int32_t mDlaCore;                                               │
│      int32_t mMaxThreads;                                            │
│      IGpuAllocator* mAllocator;                                      │
│      IErrorRecorder* mErrorRecorder;                                 │
│      TempfileControlFlags mTempfileFlags;                            │
│      // ... many more implementation details                         │
│  };                                                                   │
│                                                                       │
│  Characteristics:                                                     │
│  - Concrete implementation                                           │
│  - Contains all data members                                         │
│  - Can change freely between versions                                │
│  - Never exposed to users                                            │
└─────────────────────────────────────────────────────────────────────┘
```

## Call Flow Example

```
User Code:                  runtime->setDLACore(0)
                                    │
                                    ▼
IRuntime (inline):          mImpl->setDLACore(0)
                                    │
                                    ▼ (crosses library boundary)
VRuntime (virtual):         [vtable lookup]
                                    │
                                    ▼ (virtual dispatch)
RuntimeImpl:                mDlaCore = 0;  // Actual work done here
```

## Memory Layout Comparison

### Without VRuntime (Hypothetical - BAD)

```
┌─────────────────────────────────────┐
│ RuntimeImpl Object in User Memory   │
├─────────────────────────────────────┤
│ vtable pointer          (8 bytes)   │
│ mTempDirectory          (32 bytes)  │  ← std::string size varies!
│ mPlugins                (24 bytes)  │  ← std::vector size varies!
│ mLogger                 (8 bytes)   │
│ mDlaCore                (4 bytes)   │
│ mMaxThreads             (4 bytes)   │
│ ... more members ...                │
├─────────────────────────────────────┤
│ Total: ~100+ bytes                  │
│ PROBLEM: Size changes break ABI!    │
└─────────────────────────────────────┘
```

### With VRuntime (Actual - GOOD)

```
┌─────────────────────────────────────┐
│ IRuntime Object in User Memory      │
├─────────────────────────────────────┤
│ mImpl pointer           (8 bytes)   │  ← Always 8 bytes!
├─────────────────────────────────────┤
│ Total: 8 bytes                      │
│ STABLE: Never changes!              │
└─────────────────────────────────────┘
                │
                │ Points to
                ▼
┌─────────────────────────────────────┐
│ RuntimeImpl in Library Memory       │
├─────────────────────────────────────┤
│ vtable pointer          (8 bytes)   │
│ mTempDirectory          (32 bytes)  │
│ mPlugins                (24 bytes)  │
│ mLogger                 (8 bytes)   │
│ mDlaCore                (4 bytes)   │
│ mMaxThreads             (4 bytes)   │
│ ... more members ...                │
├─────────────────────────────────────┤
│ Total: ~100+ bytes                  │
│ Can change freely!                  │
└─────────────────────────────────────┘
```

## Version Compatibility Example

### TensorRT 10.5 Application with TensorRT 10.7 Library

```
┌──────────────────────────────────────────────────────────────┐
│ Application compiled with TensorRT 10.5 headers              │
├──────────────────────────────────────────────────────────────┤
│                                                               │
│  IRuntime* runtime = createInferRuntime(logger);             │
│  runtime->setDLACore(0);        // ✅ Works!                 │
│  runtime->deserializeCudaEngine(blob, size);  // ✅ Works!   │
│                                                               │
│  // Application doesn't know about new v10.7 methods         │
│  // That's OK - it doesn't call them!                        │
└──────────────────────────────────────────────────────────────┘
                            │
                            │ Uses
                            ▼
┌──────────────────────────────────────────────────────────────┐
│ TensorRT 10.7 Library (libnvinfer.so)                        │
├──────────────────────────────────────────────────────────────┤
│                                                               │
│  VRuntime vtable:                                            │
│  [0] setDLACore                    ← Old method              │
│  [1] getDLACore                    ← Old method              │
│  [2] deserializeCudaEngine         ← Old method              │
│  [3] setGpuAllocator               ← Old method              │
│  ...                                                          │
│  [20] deserializeCudaEngineV2      ← NEW in v10.7!           │
│                                                               │
│  Old app only calls methods [0-19]                           │
│  New app can call method [20]                                │
│  Both work with same library! ✅                             │
└──────────────────────────────────────────────────────────────┘
```

## Cross-Compiler Compatibility

### Problem Without VRuntime

```
┌─────────────────────────────────────────────────────────────┐
│ GCC std::string Layout                                       │
├─────────────────────────────────────────────────────────────┤
│ char* data    (8 bytes)                                      │
│ size_t length (8 bytes)                                      │
│ size_t capacity (8 bytes)                                    │
│ Total: 24 bytes                                              │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ MSVC std::string Layout (Small String Optimization)         │
├─────────────────────────────────────────────────────────────┤
│ union {                                                      │
│   char buffer[16]  (16 bytes)  // For small strings         │
│   char* data       (8 bytes)   // For large strings         │
│ }                                                            │
│ size_t length      (8 bytes)                                 │
│ size_t capacity    (8 bytes)                                 │
│ Total: 32 bytes                                              │
└─────────────────────────────────────────────────────────────┘

❌ INCOMPATIBLE! Same code, different sizes!
```

### Solution With VRuntime

```
┌─────────────────────────────────────────────────────────────┐
│ VRuntime Interface (No STL types exposed!)                  │
├─────────────────────────────────────────────────────────────┤
│ virtual void setTemporaryDirectory(char const*) = 0;        │
│ virtual char const* getTemporaryDirectory() const = 0;      │
│                                                              │
│ Uses: C-style strings (char const*)                         │
│ Size: Always pointer-sized                                  │
│ Works with: Any compiler! ✅                                │
└─────────────────────────────────────────────────────────────┘
```

## Factory Function Flow

```
Application:
    IRuntime* runtime = createInferRuntime(logger);
                              │
                              ▼
Inline Function (in app):
    return static_cast<IRuntime*>(
        createInferRuntime_INTERNAL(&logger, NV_TENSORRT_VERSION)
    );
                              │
                              ▼ (crosses into library)
Library Function:
    extern "C" void* createInferRuntime_INTERNAL(
        void* logger, int32_t version)
    {
        // Check version compatibility
        if (version < MIN_SUPPORTED_VERSION) return nullptr;
        
        // Create concrete implementation
        RuntimeImpl* impl = new RuntimeImpl(
            *static_cast<ILogger*>(logger)
        );
        
        // Return as IRuntime*
        return static_cast<IRuntime*>(impl);
    }
                              │
                              ▼
Result:
    IRuntime* ──────────────────────────┐
         │                               │
         │ mImpl points to               │
         ▼                               │
    VRuntime* ─────────────────────┐    │
         │                          │    │
         │ Actually is              │    │
         ▼                          │    │
    RuntimeImpl (in library)       │    │
         │                          │    │
         └──────────────────────────┘    │
                                         │
    All three are the same object! ─────┘
```

## Key Takeaways

1. **IRuntime** = User-facing API (stable, simple)
2. **VRuntime** = Library boundary interface (stable vtable)
3. **RuntimeImpl** = Actual implementation (can change freely)

4. **User sees**: Only IRuntime
5. **User gets**: Pointer to RuntimeImpl (as IRuntime*)
6. **User calls**: IRuntime methods (inline → VRuntime → RuntimeImpl)

7. **Library can**: Change RuntimeImpl freely
8. **Library can**: Add methods to VRuntime (at end)
9. **Library can**: Support multiple versions simultaneously

10. **Result**: Binary compatibility across versions! ✅

## Why This Matters

Without this architecture:
- ❌ Every TensorRT update breaks existing applications
- ❌ Users must recompile for every version
- ❌ Different compilers need different binaries
- ❌ Cannot fix bugs without breaking compatibility

With this architecture:
- ✅ Applications work across TensorRT versions
- ✅ No recompilation needed for updates
- ✅ One binary works with all compilers
- ✅ Can fix bugs and add features safely

## Conclusion

The VRuntime layer is the **key enabler** of TensorRT's success as a production library. It's not redundant - it's essential!
