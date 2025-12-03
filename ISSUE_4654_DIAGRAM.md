# Issue #4654 - Visual Diagrams

## Problem Visualization

### ❌ INCORRECT: Graph Rebuilt Every Inference

```
┌─────────────────────────────────────────────────────────────────┐
│                        ENGINE BUILD TIME                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  IBuilder                                                        │
│    │                                                             │
│    ├──► configurePlugin() [Profile 1]                           │
│    │      └─► ❌ Build graph (100ms)                            │
│    │                                                             │
│    ├──► configurePlugin() [Profile 2]                           │
│    │      └─► ❌ Build graph (100ms)                            │
│    │                                                             │
│    └──► Engine created                                          │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                         RUNTIME (INFERENCE)                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Inference #1                                                    │
│    ├──► configurePlugin() called (shape change detected)        │
│    │      └─► ❌ Build graph AGAIN (100ms) ← UNNECESSARY!       │
│    └──► enqueue() → Execute (5ms)                               │
│                                                                  │
│  Inference #2                                                    │
│    ├──► configurePlugin() called (TRT thinks shape changed)     │
│    │      └─► ❌ Build graph AGAIN (100ms) ← UNNECESSARY!       │
│    └──► enqueue() → Execute (5ms)                               │
│                                                                  │
│  Inference #3                                                    │
│    ├──► configurePlugin() called                                │
│    │      └─► ❌ Build graph AGAIN (100ms) ← UNNECESSARY!       │
│    └──► enqueue() → Execute (5ms)                               │
│                                                                  │
│  Total time: 315ms per inference (100ms + 5ms)                  │
│  Throughput: ~3 inferences/second                               │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Solution Visualization

### ✅ CORRECT: Graph Built Once, Reused

```
┌─────────────────────────────────────────────────────────────────┐
│                        ENGINE BUILD TIME                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  IBuilder                                                        │
│    │                                                             │
│    ├──► configurePlugin() [Profile 1]                           │
│    │      └─► ✅ Validate formats only (0.1ms)                  │
│    │                                                             │
│    ├──► configurePlugin() [Profile 2]                           │
│    │      └─► ✅ Validate formats only (0.1ms)                  │
│    │                                                             │
│    ├──► onShapeChange() [kOPT dimensions]                       │
│    │      └─► ✅ Build graph once (100ms)                       │
│    │                                                             │
│    └──► Engine created                                          │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                         RUNTIME (INFERENCE)                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Inference #1                                                    │
│    ├──► onShapeChange() called                                  │
│    │      ├─► Check cache: Shape differs from build time        │
│    │      └─► ✅ Build graph for runtime shape (100ms)          │
│    └──► enqueue() → Execute (5ms)                               │
│                                                                  │
│  Inference #2                                                    │
│    ├──► onShapeChange() NOT called (shape unchanged)            │
│    └──► enqueue() → Execute (5ms) ← FAST!                       │
│                                                                  │
│  Inference #3                                                    │
│    ├──► onShapeChange() NOT called (shape unchanged)            │
│    └──► enqueue() → Execute (5ms) ← FAST!                       │
│                                                                  │
│  Inference #4-100                                                │
│    └──► enqueue() → Execute (5ms each) ← FAST!                  │
│                                                                  │
│  Total time: 5ms per inference (after first)                    │
│  Throughput: ~200 inferences/second (66x improvement!)          │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Plugin Lifecycle State Machine

```
                    ┌─────────────────────┐
                    │   Plugin Created    │
                    │   (Constructor)     │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   BUILD PHASE       │
                    │                     │
    ┌───────────────┤ configurePlugin()   │◄──────────────┐
    │               │ (multiple times)    │               │
    │               │                     │               │
    │               │ ✅ Validate formats │               │
    │               │ ✅ Choose algorithm │               │
    │               │ ❌ NO resources!    │               │
    │               └──────────┬──────────┘               │
    │                          │                          │
    │                          ▼                          │
    │               ┌─────────────────────┐               │
    │               │  onShapeChange()    │               │
    │               │  (once per profile) │               │
    │               │                     │               │
    │               │ ✅ Build graph      │               │
    │               │ ✅ Create handle    │               │
    │               │ ✅ Allocate buffers │               │
    │               └──────────┬──────────┘               │
    │                          │                          │
    │                          ▼                          │
    │               ┌─────────────────────┐               │
    │               │   Engine Saved      │               │
    │               └──────────┬──────────┘               │
    │                          │                          │
    │                          ▼                          │
    │               ┌─────────────────────┐               │
    │               │  RUNTIME PHASE      │               │
    │               │                     │               │
    │               │  Context Created    │               │
    │               └──────────┬──────────┘               │
    │                          │                          │
    │                          ▼                          │
    │               ┌─────────────────────┐               │
    │               │ attachToContext()   │               │
    │               │                     │               │
    │               │ ✅ Clone plugin     │               │
    │               └──────────┬──────────┘               │
    │                          │                          │
    │                          ▼                          │
    │               ┌─────────────────────┐               │
    │      ┌────────┤  onShapeChange()    │               │
    │      │        │  (on shape change)  │               │
    │      │        │                     │               │
    │      │        │ ✅ Check cache      │               │
    │      │        │ ✅ Rebuild if needed│               │
    │      │        └──────────┬──────────┘               │
    │      │                   │                          │
    │      │                   ▼                          │
    │      │        ┌─────────────────────┐               │
    │      └────────┤    enqueue()        │───────────────┘
    │               │  (every inference)  │
    │               │                     │
    │               │ ✅ Execute graph    │
    │               │ ✅ Use cached graph │
    │               └─────────────────────┘
    │
    │  Shape changes (setInputShape, setOptimizationProfile)
    └──────────────────────────────────────────────────────┘
```

---

## Memory and Resource Timeline

### ❌ INCORRECT Implementation

```
Time ──────────────────────────────────────────────────────────►

Build:
  configurePlugin()  ┌─────┐
  Create handle      │█████│ ← Leaked!
  Build graph        │█████│ ← Leaked!
                     └─────┘
  configurePlugin()  ┌─────┐
  Create handle      │█████│ ← Leaked!
  Build graph        │█████│ ← Leaked!
                     └─────┘

Runtime:
  Inference 1
  configurePlugin()  ┌─────┐
  Create handle      │█████│ ← Leaked!
  Build graph        │█████│ ← Leaked!
  enqueue()          │█████│
                     └─────┘
  
  Inference 2
  configurePlugin()  ┌─────┐
  Create handle      │█████│ ← Leaked!
  Build graph        │█████│ ← Leaked!
  enqueue()          │█████│
                     └─────┘

Memory Usage: ████████████████████ (constantly growing!)
```

### ✅ CORRECT Implementation

```
Time ──────────────────────────────────────────────────────────►

Build:
  configurePlugin()  ┌┐ ← Fast validation only
                     └┘
  configurePlugin()  ┌┐ ← Fast validation only
                     └┘
  onShapeChange()    ┌─────┐
  Create handle      │█████│ ← Kept!
  Build graph        │█████│ ← Kept!
                     └─────┘

Runtime:
  Inference 1
  onShapeChange()    ┌─────┐
  Check cache        │     │ ← Shape differs, rebuild
  Build graph        │█████│ ← Kept!
  enqueue()          │█████│
                     └─────┘
  
  Inference 2
  enqueue()          │█████│ ← Reuse!
                     
  Inference 3
  enqueue()          │█████│ ← Reuse!
                     
  Inference 4-100
  enqueue()          │█████│ ← Reuse!

Memory Usage: ████ (constant, no leaks!)
```

---

## Shape Change Detection Flow

```
┌──────────────────────────────────────────────────────────────┐
│                    onShapeChange() Called                     │
└────────────────────────────┬─────────────────────────────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │ Extract ShapeInfo    │
                  │ from input tensors   │
                  └──────────┬───────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │ Is graph initialized?│
                  └──────────┬───────────┘
                             │
                    ┌────────┴────────┐
                    │                 │
                   NO                YES
                    │                 │
                    │                 ▼
                    │      ┌──────────────────────┐
                    │      │ Compare newShape     │
                    │      │ with mCurrentShape   │
                    │      └──────────┬───────────┘
                    │                 │
                    │        ┌────────┴────────┐
                    │        │                 │
                    │      SAME            DIFFERENT
                    │        │                 │
                    │        ▼                 │
                    │   ┌─────────┐            │
                    │   │ RETURN  │            │
                    │   │ (reuse) │            │
                    │   └─────────┘            │
                    │                          │
                    └──────────┬───────────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ initializeGraph()    │
                    │                      │
                    │ • Create handle      │
                    │ • Build graph        │
                    │ • Allocate buffers   │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Update mCurrentShape │
                    │ Set mGraphInitialized│
                    └──────────┬───────────┘
                               │
                               ▼
                         ┌─────────┐
                         │ RETURN  │
                         │ SUCCESS │
                         └─────────┘
```

---

## Performance Comparison Chart

```
Latency per Inference (ms)
│
│  ❌ INCORRECT (configurePlugin)
│  
300│  ████████████████████████████████████████████████████
│  ████████████████████████████████████████████████████
│  ████████████████████████████████████████████████████
│  ████████████████████████████████████████████████████
│  ████████████████████████████████████████████████████
200│  ████████████████████████████████████████████████████
│  ████████████████████████████████████████████████████
│  ████████████████████████████████████████████████████
│  ████████████████████████████████████████████████████
│  ████████████████████████████████████████████████████
100│  ████████████████████████████████████████████████████
│  ████████████████████████████████████████████████████
│  ████████████████████████████████████████████████████
│  ████████████████████████████████████████████████████
│  ████████████████████████████████████████████████████
  │  ████████████████████████████████████████████████████
  │  ████████████████████████████████████████████████████
  │  ████████████████████████████████████████████████████
  │  ████████████████████████████████████████████████████
  │  ████████████████████████████████████████████████████
  0└──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──
     1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20
                        Inference Number

Latency per Inference (ms)
│
│  ✅ CORRECT (onShapeChange + caching)
│  
300│
│
│
│
│
│
200│
│
│
│
│
│
100│  ████
│  ████
│  ████
│  ████
│  ████
  │  ████
  │  ████
  │  ████
  │  ████
  │  ████
  0└──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──
     1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20
                        Inference Number
     │  └──────────────────────────────────────────────────►
     │                    ~5ms each
     └─► First inference: 105ms (build + execute)
```

---

## Summary

The diagrams clearly show:

1. **Problem**: `configurePlugin()` is called repeatedly, rebuilding the graph unnecessarily
2. **Solution**: Use `onShapeChange()` with caching to build once and reuse
3. **Result**: 17-66x performance improvement depending on workload

The key insight is understanding **when** TensorRT calls each method and using the right method for the right purpose.
