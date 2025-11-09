# TensorRT API Architecture Diagrams

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         User Application                         │
│                    (Compiled against TensorRT)                   │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             │ Uses
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Public API (NvInferRuntime.h)                 │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │ class IRuntime : public INoCopy                            │ │
│  │ {                                                          │ │
│  │ public:                                                    │ │
│  │     void setDLACore(int32_t dlaCore) noexcept             │ │
│  │     {                                                      │ │
│  │         mImpl->setDLACore(dlaCore); // Inline delegation  │ │
│  │     }                                                      │ │
│  │                                                            │ │
│  │ protected:                                                 │ │
│  │     apiv::VRuntime* mImpl; // Pointer to abstract impl    │ │
│  │ };                                                         │ │
│  └────────────────────────────────────────────────────────────┘ │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             │ mImpl points to
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│            Abstract Implementation (NvInferImpl.h)               │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │ class VRoot                                                │ │
│  │ {                                                          │ │
│  │ public:                                                    │ │
│  │     virtual ~VRoot() noexcept = default;                  │ │
│  │ };                                                         │ │
│  │                                                            │ │
│  │ class VRuntime : public VRoot                             │ │
│  │ {                                                          │ │
│  │ public:                                                    │ │
│  │     virtual void setDLACore(int32_t) noexcept = 0;        │ │
│  │     virtual int32_t getDLACore() const noexcept = 0;      │ │
│  │     // ... all methods are pure virtual                   │ │
│  │ };                                                         │ │
│  └────────────────────────────────────────────────────────────┘ │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             │ Implemented by
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│         Concrete Implementation (Inside TensorRT Library)        │
│                      (Not in public headers)                     │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │ class RuntimeImpl : public VRuntime                        │ │
│  │ {                                                          │ │
│  │ public:                                                    │ │
│  │     void setDLACore(int32_t dlaCore) noexcept override    │ │
│  │     {                                                      │ │
│  │         mDlaCore = dlaCore; // Actual implementation      │ │
│  │     }                                                      │ │
│  │                                                            │ │
│  │     int32_t getDLACore() const noexcept override          │ │
│  │     {                                                      │ │
│  │         return mDlaCore;                                   │ │
│  │     }                                                      │ │
│  │                                                            │ │
│  │ private:                                                   │ │
│  │     int32_t mDlaCore;                                      │ │
│  │     // ... actual implementation details                  │ │
│  │ };                                                         │ │
│  └────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

## Method Call Flow

```
User calls:
    runtime->setDLACore(0)
        ↓
IRuntime::setDLACore(0)  [Inline method in header]
        ↓
    mImpl->setDLACore(0)  [Virtual call through VRuntime*]
        ↓
VRuntime::setDLACore(0)  [Pure virtual - resolved at runtime]
        ↓
RuntimeImpl::setDLACore(0)  [Actual implementation in library]
        ↓
    mDlaCore = 0  [Implementation detail]
```

## Comparison: With vs Without VRuntime

### Without VRuntime (Direct Implementation) ❌

```
┌──────────────┐
│  IRuntime    │
│              │
│  mImpl ──────┼──→ RuntimeImpl (Concrete class)
│              │    - If RuntimeImpl changes, ABI breaks
└──────────────┘    - Cannot load different versions
                    - No version compatibility
```

### With VRuntime (Current Design) ✅

```
┌──────────────┐
│  IRuntime    │
│              │
│  mImpl ──────┼──→ VRuntime (Abstract interface)
│              │         ↓
└──────────────┘         ↓ implements
                         ↓
                    ┌────────────────┐
                    │ RuntimeImpl v1 │
                    │ RuntimeImpl v2 │
                    │ RuntimeImpl v3 │
                    └────────────────┘
                    Different implementations
                    can coexist!
```

## Version Compatibility Example

```
Application compiled with TensorRT 10.0
    ↓
Uses: IRuntime (stable interface)
    ↓
Points to: VRuntime* (abstract interface)
    ↓
    ├──→ RuntimeImpl 10.0 (original)
    ├──→ RuntimeImpl 10.7 (with new features)
    └──→ RuntimeImpl 11.0 (future version)
    
All work without recompiling the application!
```

## Factory Pattern Integration

```
User Code:
    IRuntime* runtime = createInferRuntime(logger);
        ↓
createInferRuntime(logger)  [Inline wrapper]
        ↓
createInferRuntime_INTERNAL(&logger, NV_TENSORRT_VERSION)
        ↓
    [Inside TensorRT Library]
        ↓
    new RuntimeImpl(logger, version)
        ↓
    return as IRuntime*
        ↓
User receives: IRuntime* (with mImpl pointing to VRuntime*)
```

## Dynamic Runtime Loading

```
┌─────────────────────────────────────────────────────────┐
│ Main TensorRT Library (libnvinfer.so)                   │
│                                                          │
│  IRuntime* mainRuntime = createInferRuntime(logger);    │
│      ↓                                                   │
│  VRuntime* ──→ RuntimeImpl (main)                       │
└──────────────────────┬───────────────────────────────────┘
                       │
                       │ loadRuntime("/path/to/lean.so")
                       ▼
┌─────────────────────────────────────────────────────────┐
│ Lean Runtime Library (libnvinfer_lean.so)               │
│                                                          │
│  IRuntime* leanRuntime = mainRuntime->loadRuntime(...); │
│      ↓                                                   │
│  VRuntime* ──→ RuntimeImpl (lean version)               │
└─────────────────────────────────────────────────────────┘

Both runtimes coexist because they implement the same VRuntime interface!
```

## Class Hierarchy

```
VRoot (Base for all V* classes)
  │
  ├── VRuntime
  │     └── RuntimeImpl (concrete)
  │
  ├── VRefitter
  │     └── RefitterImpl (concrete)
  │
  ├── VCudaEngine
  │     └── CudaEngineImpl (concrete)
  │
  ├── VExecutionContext
  │     └── ExecutionContextImpl (concrete)
  │
  └── ... (other V* classes)

All follow the same pattern!
```

## Memory Layout

```
IRuntime object in user code:
┌─────────────────────────┐
│ IRuntime                │
│  - vtable ptr           │  (for IRuntime virtual destructor)
│  - mImpl ───────────────┼──→ Points to VRuntime implementation
└─────────────────────────┘

VRuntime implementation in library:
┌─────────────────────────┐
│ RuntimeImpl             │
│  - vtable ptr           │  (for VRuntime virtual methods)
│  - mDlaCore             │
│  - mLogger              │
│  - mAllocator           │
│  - ... other members    │
└─────────────────────────┘

Key: User code only sees IRuntime and VRuntime interfaces,
     never the actual RuntimeImpl layout!
```

## ABI Stability Illustration

```
TensorRT 10.0:
    VRuntime vtable: [method1, method2, method3]
    RuntimeImpl: [member1, member2]

TensorRT 10.7:
    VRuntime vtable: [method1, method2, method3, method4]  ← Added at end
    RuntimeImpl: [member1, member2, member3]  ← Can change freely

Application compiled with 10.0:
    - Only knows about [method1, method2, method3]
    - Works fine with 10.7 library!
    - mImpl pointer still points to valid VRuntime interface
    - ABI is preserved!
```

## Summary Diagram

```
┌────────────────────────────────────────────────────────────┐
│                    Design Benefits                          │
├────────────────────────────────────────────────────────────┤
│                                                             │
│  IRuntime ──→ VRuntime ──→ RuntimeImpl                     │
│   (API)      (Abstract)    (Concrete)                      │
│                                                             │
│  ✅ ABI Stability        ✅ Version Compatibility          │
│  ✅ Dynamic Loading      ✅ Encapsulation                  │
│  ✅ Flexibility          ✅ Forward Compatibility          │
│                                                             │
└────────────────────────────────────────────────────────────┘
```

## Key Takeaway

```
Without VRuntime:
    IRuntime → RuntimeImpl
    ❌ Tight coupling
    ❌ ABI breaks on changes
    ❌ No version flexibility

With VRuntime:
    IRuntime → VRuntime → RuntimeImpl
    ✅ Loose coupling
    ✅ ABI stable
    ✅ Version flexible
    ✅ Dynamic loading
```

The extra layer of abstraction (VRuntime) is the key to TensorRT's ability to maintain compatibility across versions while continuing to evolve!
