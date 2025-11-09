# VRuntime Pattern Visual Diagrams

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                        User Application                      │
│                                                              │
│  #include "NvInferRuntime.h"                                │
│                                                              │
│  IRuntime* runtime = createInferRuntime(logger);            │
│  runtime->setDLACore(0);                                    │
│  ICudaEngine* engine = runtime->deserializeCudaEngine(...); │
└────────────────────────┬────────────────────────────────────┘
                         │
                         │ Links against libnvinfer.so
                         │
┌────────────────────────▼────────────────────────────────────┐
│                   TensorRT Library                          │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  Public API Layer (NvInferRuntime.h)                 │  │
│  │                                                       │  │
│  │  class IRuntime : public INoCopy {                   │  │
│  │    void setDLACore(int32_t core) {                   │  │
│  │      mImpl->setDLACore(core);  // Delegate           │  │
│  │    }                                                  │  │
│  │  protected:                                           │  │
│  │    apiv::VRuntime* mImpl;                            │  │
│  │  };                                                   │  │
│  └─────────────────────┬────────────────────────────────┘  │
│                        │                                     │
│                        │ mImpl pointer                       │
│                        │                                     │
│  ┌─────────────────────▼────────────────────────────────┐  │
│  │  Abstract Implementation (NvInferImpl.h)             │  │
│  │                                                       │  │
│  │  namespace apiv {                                    │  │
│  │    class VRuntime : public VRoot {                   │  │
│  │      virtual void setDLACore(int32_t) = 0;          │  │
│  │      virtual int32_t getDLACore() const = 0;        │  │
│  │      virtual ICudaEngine* deserialize...() = 0;     │  │
│  │      // ... more virtual methods                     │  │
│  │    };                                                 │  │
│  │  }                                                    │  │
│  └─────────────────────┬────────────────────────────────┘  │
│                        │                                     │
│                        │ implements                          │
│                        │                                     │
│  ┌─────────────────────▼────────────────────────────────┐  │
│  │  Concrete Implementation (Internal)                   │  │
│  │                                                       │  │
│  │  class RuntimeImpl : public VRuntime {               │  │
│  │    void setDLACore(int32_t core) override {         │  │
│  │      mDlaCore = core;  // Actual implementation      │  │
│  │    }                                                  │  │
│  │    int32_t getDLACore() const override {            │  │
│  │      return mDlaCore;                                │  │
│  │    }                                                  │  │
│  │  private:                                             │  │
│  │    int32_t mDlaCore;                                 │  │
│  │    // ... internal data structures                   │  │
│  │  };                                                   │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

## Call Flow Diagram

```
User Code                IRuntime              VRuntime            RuntimeImpl
    │                       │                     │                     │
    │ setDLACore(0)        │                     │                     │
    ├──────────────────────>│                     │                     │
    │                       │                     │                     │
    │                       │ mImpl->setDLACore(0)│                     │
    │                       ├─────────────────────>│                     │
    │                       │                     │                     │
    │                       │                     │ virtual call        │
    │                       │                     ├─────────────────────>│
    │                       │                     │                     │
    │                       │                     │                     │ Actual
    │                       │                     │                     │ Implementation
    │                       │                     │                     │
    │                       │                     │      return         │
    │                       │                     │<────────────────────┤
    │                       │      return         │                     │
    │                       │<────────────────────┤                     │
    │        return         │                     │                     │
    │<──────────────────────┤                     │                     │
    │                       │                     │                     │
```

## ABI Compatibility Comparison

### Without VRuntime (Breaks ABI)

```
Version 1.0                          Version 2.0
┌─────────────────────┐             ┌─────────────────────┐
│   RuntimeImpl       │             │   RuntimeImpl       │
├─────────────────────┤             ├─────────────────────┤
│ vtable:             │             │ vtable:             │
│  [0] method1()      │             │  [0] method1()      │
│  [1] method2()      │             │  [1] method2()      │
│                     │             │  [2] newMethod()    │ ← BREAKS!
└─────────────────────┘             └─────────────────────┘
                                    
App compiled with v1.0 expects method2() at vtable[1]
but v2.0 might have shifted it → CRASH!
```

### With VRuntime (Maintains ABI)

```
Version 1.0                          Version 2.0
┌─────────────────────┐             ┌─────────────────────┐
│   IRuntime          │             │   IRuntime          │
│   (inline methods)  │             │   (inline methods)  │
└──────────┬──────────┘             └──────────┬──────────┘
           │                                   │
           │ mImpl                             │ mImpl
           ▼                                   ▼
┌─────────────────────┐             ┌─────────────────────┐
│   VRuntime          │             │   VRuntime          │
├─────────────────────┤             ├─────────────────────┤
│ vtable:             │             │ vtable:             │
│  [0] method1()      │             │  [0] method1()      │ ← Same!
│  [1] method2()      │             │  [1] method2()      │ ← Same!
│                     │             │  [2] newMethod()    │ ← Added at end
└─────────────────────┘             └─────────────────────┘
           │                                   │
           │ implements                        │ implements
           ▼                                   ▼
┌─────────────────────┐             ┌─────────────────────┐
│   RuntimeImpl       │             │   RuntimeImpl       │
│   (internal)        │             │   (internal)        │
└─────────────────────┘             └─────────────────────┘

App compiled with v1.0 still finds method1() at vtable[0]
and method2() at vtable[1] → WORKS!
```

## Memory Layout

```
User's Compiled Binary:
┌──────────────────────────────────┐
│  IRuntime* runtime               │
│  ┌────────────────────────────┐  │
│  │  vtable ptr (to ~IRuntime) │  │
│  │  mImpl ───────────────────┐│  │
│  └────────────────────────────┘│  │
└────────────────────────────────┼──┘
                                 │
                                 │ Points to library memory
                                 │
Library Memory:                  │
┌────────────────────────────────▼──┐
│  RuntimeImpl object               │
│  ┌────────────────────────────┐   │
│  │  vtable ptr (to VRuntime)  │   │
│  │  mDlaCore: int32_t         │   │
│  │  mLogger: ILogger*         │   │
│  │  ... other internal data   │   │
│  └────────────────────────────┘   │
└───────────────────────────────────┘
```

## Version Evolution Timeline

```
TensorRT 10.0                TensorRT 10.1                TensorRT 10.2
┌──────────────┐            ┌──────────────┐            ┌──────────────┐
│  VRuntime    │            │  VRuntime    │            │  VRuntime    │
├──────────────┤            ├──────────────┤            ├──────────────┤
│ method1()    │            │ method1()    │            │ method1()    │
│ method2()    │            │ method2()    │            │ method2()    │
│ method3()    │            │ method3()    │            │ method3()    │
│              │            │ method4()    │ ← New      │ method4()    │
│              │            │              │            │ method5()    │ ← New
└──────────────┘            └──────────────┘            └──────────────┘

App compiled with 10.0 works with all versions →
App compiled with 10.1 works with 10.1 and 10.2 →
App compiled with 10.2 works with 10.2 only →
```

## Factory Function Flow

```
User Code:
    createInferRuntime(logger)
           │
           ▼
    createInferRuntime_INTERNAL(&logger, NV_TENSORRT_VERSION)
           │
           ▼
    ┌─────────────────────────────────────┐
    │  Library Internal Factory           │
    │                                     │
    │  RuntimeImpl* impl = new RuntimeImpl│
    │  impl->mLogger = logger             │
    │  return static_cast<IRuntime*>(impl)│
    └─────────────────────────────────────┘
           │
           ▼
    IRuntime* (with mImpl pointing to RuntimeImpl)
           │
           ▼
    User receives IRuntime* pointer
```

## Class Hierarchy

```
                    ┌──────────┐
                    │  INoCopy │
                    └────┬─────┘
                         │
                    ┌────▼─────┐
                    │ IRuntime │ (Public API)
                    └──────────┘
                         │ has-a (mImpl)
                         │
                    ┌────▼─────┐
                    │  VRoot   │
                    └────┬─────┘
                         │
                    ┌────▼─────┐
                    │ VRuntime │ (Abstract Implementation)
                    └────┬─────┘
                         │
                         │ implements
                         │
                  ┌──────▼────────┐
                  │  RuntimeImpl  │ (Concrete Implementation)
                  └───────────────┘
```

## Namespace Organization

```
Global Namespace
│
├── nvinfer1::
│   │
│   ├── IRuntime          (Public API)
│   ├── IRefitter         (Public API)
│   ├── ICudaEngine       (Public API)
│   │
│   └── apiv::            (API Versioning)
│       │
│       ├── VRoot         (Base for all V* classes)
│       ├── VRuntime      (Abstract implementation)
│       ├── VRefitter     (Abstract implementation)
│       └── VCudaEngine   (Abstract implementation)
│
└── (anonymous)::         (Internal implementations)
    │
    ├── RuntimeImpl
    ├── RefitterImpl
    └── CudaEngineImpl
```

## Benefits Visualization

```
┌─────────────────────────────────────────────────────────────┐
│                    Without VRuntime                          │
├─────────────────────────────────────────────────────────────┤
│  ❌ ABI breaks on any change                                │
│  ❌ Users must recompile                                    │
│  ❌ Implementation exposed                                  │
│  ❌ No version flexibility                                  │
│  ❌ Plugin ecosystem fragile                                │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                     With VRuntime                            │
├─────────────────────────────────────────────────────────────┤
│  ✅ ABI stable across versions                              │
│  ✅ No recompilation needed                                 │
│  ✅ Implementation hidden                                   │
│  ✅ Version flexibility                                     │
│  ✅ Plugin ecosystem stable                                 │
│  ✅ Drop-in library replacement                             │
│  ✅ Forward compatible                                      │
└─────────────────────────────────────────────────────────────┘
```

## Real-World Scenario

```
Day 1: Developer compiles application
┌──────────────────────────────────┐
│  App.exe                         │
│  Compiled with TensorRT 10.0     │
│  Links: libnvinfer.so.10.0       │
└──────────────────────────────────┘

Day 30: TensorRT 10.1 released with new features
┌──────────────────────────────────┐
│  libnvinfer.so.10.1              │
│  + New methods in VRuntime       │
│  + Bug fixes                     │
│  + Performance improvements      │
└──────────────────────────────────┘

Day 31: User updates library (no recompile)
┌──────────────────────────────────┐
│  App.exe (unchanged)             │
│  Links: libnvinfer.so.10.1       │
│  ✅ Still works!                 │
│  ✅ Gets bug fixes               │
│  ✅ Gets performance improvements│
└──────────────────────────────────┘

Day 60: User updates code for new features
┌──────────────────────────────────┐
│  App.exe (recompiled)            │
│  Compiled with TensorRT 10.1     │
│  Links: libnvinfer.so.10.1       │
│  ✅ Can use new features         │
└──────────────────────────────────┘
```

---

These diagrams illustrate why the VRuntime pattern is essential for TensorRT's architecture and how it enables ABI stability and forward compatibility.
