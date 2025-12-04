# TensorRT Plugin Lifecycle - Visual Guide for Issue #4654

## Complete Plugin Lifecycle Flow

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         PLUGIN LIFECYCLE                                 │
└─────────────────────────────────────────────────────────────────────────┘

┌──────────────┐
│ Constructor  │  ← Plugin object created
└──────┬───────┘
       │
       ▼
┌──────────────────────────────────────────────────────────────────────┐
│                        BUILD PHASE (IBuilder)                         │
├──────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  ┌─────────────────────┐                                            │
│  │ configurePlugin()   │  ← Called once per optimization profile    │
│  │                     │    (e.g., 3 times if 3 profiles)           │
│  │ Purpose:            │                                             │
│  │ - Store config      │  ⚠️  CALLED MULTIPLE TIMES                 │
│  │ - Validate inputs   │  ⚠️  DO NOT BUILD GRAPHS HERE              │
│  │ - Calculate sizes   │                                             │
│  └─────────────────────┘                                            │
│           │                                                           │
│           ▼                                                           │
│  ┌─────────────────────┐                                            │
│  │ getWorkspaceSize()  │  ← Query workspace requirements            │
│  └─────────────────────┘                                            │
│           │                                                           │
│           ▼                                                           │
│  ┌─────────────────────┐                                            │
│  │ Profile/Time        │  ← TensorRT profiles different tactics     │
│  └─────────────────────┘                                            │
│                                                                       │
└───────────────────────────────────┬───────────────────────────────────┘
                                    │
                                    ▼
                        ┌───────────────────────┐
                        │   Engine Serialized   │
                        └───────────┬───────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────┐
│                    RUNTIME PHASE (IExecutionContext)                  │
├──────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  ┌─────────────────────┐                                            │
│  │ initialize()        │  ← Called ONCE after deserialization       │
│  │                     │                                             │
│  │ Purpose:            │  ✅ BUILD GRAPHS HERE                      │
│  │ - Build graphs      │  ✅ ALLOCATE RESOURCES                     │
│  │ - Allocate memory   │  ✅ CREATE HANDLES                         │
│  │ - Create handles    │  ✅ ONE-TIME EXPENSIVE OPERATIONS          │
│  └─────────────────────┘                                            │
│           │                                                           │
│           ▼                                                           │
│  ┌─────────────────────┐                                            │
│  │ configurePlugin()   │  ← May be called again if:                 │
│  │                     │    • Batch size changes                    │
│  │ (Runtime calls)     │    • Profile changes                       │
│  │                     │    • Input shape changes                   │
│  └─────────────────────┘                                            │
│           │                                                           │
│           ▼                                                           │
│  ┌─────────────────────┐                                            │
│  │ initialize()        │  ← May be called again after config change │
│  └─────────────────────┘                                            │
│           │                                                           │
│           ▼                                                           │
│  ╔═════════════════════╗                                            │
│  ║ enqueue()           ║  ← Called for EVERY inference              │
│  ║                     ║                                             │
│  ║ Purpose:            ║  🚀 MUST BE FAST                           │
│  ║ - Execute graph     ║  🚀 USE PRE-BUILT RESOURCES                │
│  ║ - Fast inference    ║  🚀 NO ALLOCATION/BUILDING                 │
│  ╚═════════════════════╝                                            │
│           │                                                           │
│           ▼                                                           │
│  ┌─────────────────────┐                                            │
│  │ enqueue()           │  ← Called again                            │
│  └─────────────────────┘                                            │
│           │                                                           │
│           ▼                                                           │
│  ┌─────────────────────┐                                            │
│  │ enqueue()           │  ← Called again                            │
│  └─────────────────────┘                                            │
│           │                                                           │
│          ...  (many more enqueue calls)                              │
│           │                                                           │
│           ▼                                                           │
│  ┌─────────────────────┐                                            │
│  │ terminate()         │  ← Called ONCE during cleanup              │
│  │                     │                                             │
│  │ Purpose:            │  🧹 FREE RESOURCES                         │
│  │ - Free GPU memory   │  🧹 DESTROY HANDLES                        │
│  │ - Cleanup           │  🧹 RESET STATE                            │
│  └─────────────────────┘                                            │
│                                                                       │
└───────────────────────────────────┬───────────────────────────────────┘
                                    │
                                    ▼
                            ┌──────────────┐
                            │ Destructor   │  ← Plugin object destroyed
                            └──────────────┘
```

---

## Timing Diagram: Incorrect vs Correct Implementation

### ❌ INCORRECT (Original Code)

```
Time →

Build Phase:
├─ configurePlugin() [50ms] ← Graph built (unnecessary)
├─ configurePlugin() [50ms] ← Graph built again (unnecessary)
└─ configurePlugin() [50ms] ← Graph built again (unnecessary)

Runtime Phase:
├─ initialize() [0ms]       ← Nothing done here
├─ enqueue() [50ms]         ← Execute
├─ configurePlugin() [50ms] ← Graph rebuilt (EXPENSIVE!)
├─ enqueue() [50ms]         ← Execute
├─ configurePlugin() [50ms] ← Graph rebuilt (EXPENSIVE!)
└─ enqueue() [50ms]         ← Execute

Total time for 3 inferences: 350ms
Average per inference: 116ms
```

### ✅ CORRECT (Fixed Code)

```
Time →

Build Phase:
├─ configurePlugin() [1ms]  ← Store config only
├─ configurePlugin() [1ms]  ← Store config only
└─ configurePlugin() [1ms]  ← Store config only

Runtime Phase:
├─ initialize() [50ms]      ← Graph built ONCE
├─ enqueue() [50ms]         ← Execute
├─ configurePlugin() [1ms]  ← Store config only
├─ enqueue() [50ms]         ← Execute
├─ configurePlugin() [1ms]  ← Store config only
└─ enqueue() [50ms]         ← Execute

Total time for 3 inferences: 204ms
Average per inference: 68ms

🎉 42% FASTER!
```

---

## Method Call Frequency Comparison

```
┌─────────────────────┬──────────────┬─────────────────────────────┐
│ Method              │ Call Count   │ When Called                 │
├─────────────────────┼──────────────┼─────────────────────────────┤
│ Constructor         │ 1            │ Plugin creation             │
│ configurePlugin()   │ 1-N (many)   │ Build + Runtime changes     │
│ initialize()        │ 1            │ After config, before exec   │
│ enqueue()           │ N (thousands)│ Every inference             │
│ terminate()         │ 1            │ Cleanup                     │
│ Destructor          │ 1            │ Plugin destruction          │
└─────────────────────┴──────────────┴─────────────────────────────┘
```

---

## State Machine View

```
                    ┌─────────────┐
                    │ CONSTRUCTED │
                    └──────┬──────┘
                           │
                           ▼
                    ┌─────────────┐
                    │ CONFIGURED  │ ◄──┐
                    └──────┬──────┘    │
                           │           │
                           ▼           │
                    ┌─────────────┐   │
                    │ INITIALIZED │   │
                    └──────┬──────┘   │
                           │           │
                           ▼           │
                    ┌─────────────┐   │
                    │   RUNNING   │   │
                    │  (enqueue)  │   │
                    └──────┬──────┘   │
                           │           │
                           ├───────────┘ (shape change)
                           │
                           ▼
                    ┌─────────────┐
                    │ TERMINATED  │
                    └──────┬──────┘
                           │
                           ▼
                    ┌─────────────┐
                    │  DESTROYED  │
                    └─────────────┘
```

---

## Memory Allocation Timeline

### ❌ INCORRECT

```
configurePlugin() #1:  [Allocate Graph] [Allocate Memory]  ← Memory leak!
configurePlugin() #2:  [Allocate Graph] [Allocate Memory]  ← Memory leak!
configurePlugin() #3:  [Allocate Graph] [Allocate Memory]  ← Memory leak!
initialize():          (nothing)
enqueue() #1:          (use leaked resources)
configurePlugin() #4:  [Allocate Graph] [Allocate Memory]  ← Memory leak!
enqueue() #2:          (use leaked resources)
terminate():           [Free last allocation only]         ← Leaks remain!
```

### ✅ CORRECT

```
configurePlugin() #1:  (store config)
configurePlugin() #2:  (store config)
configurePlugin() #3:  (store config)
initialize():          [Allocate Graph] [Allocate Memory]  ← Once!
enqueue() #1:          (use allocated resources)
configurePlugin() #4:  (store config)
enqueue() #2:          (use allocated resources)
terminate():           [Free all resources]                ← Clean!
```

---

## Decision Tree: Where Should My Code Go?

```
                    ┌─────────────────────────┐
                    │ What does your code do? │
                    └───────────┬─────────────┘
                                │
                ┌───────────────┼───────────────┐
                │               │               │
                ▼               ▼               ▼
        ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
        │ Store config │ │ Build graph  │ │ Execute      │
        │ Validate     │ │ Allocate GPU │ │ inference    │
        │ Calculate    │ │ Create handle│ │              │
        └──────┬───────┘ └──────┬───────┘ └──────┬───────┘
               │                │                │
               ▼                ▼                ▼
        ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
        │configurePlugin│ │ initialize() │ │  enqueue()   │
        └──────────────┘ └──────────────┘ └──────────────┘
```

---

## Performance Characteristics

```
Method              │ Time Complexity │ Should Be
────────────────────┼─────────────────┼──────────────────
configurePlugin()   │ O(1)            │ Fast (< 1ms)
initialize()        │ O(n)            │ Can be slow (acceptable)
enqueue()           │ O(n)            │ Fast (optimized)
terminate()         │ O(1)            │ Fast (< 1ms)
```

---

## Common Patterns

### Pattern 1: Static Shape (Simple)
```cpp
configurePlugin() → Store shape
initialize()      → Build graph once
enqueue()         → Execute graph
terminate()       → Free resources
```

### Pattern 2: Dynamic Shape (With Caching)
```cpp
configurePlugin() → Store new shape
initialize()      → Check if shape changed
                    If changed: rebuild graph
                    If same: reuse graph
enqueue()         → Execute graph
terminate()       → Free resources
```

### Pattern 3: Multiple Configurations (Advanced)
```cpp
configurePlugin() → Store new shape
initialize()      → Check cache for this shape
                    If cached: reuse graph
                    If new: build and cache
enqueue()         → Execute cached graph
terminate()       → Free all cached resources
```

---

## Summary

**The Golden Rule:**
```
┌─────────────────────────────────────────────────────────┐
│                                                          │
│  configurePlugin() = CONFIGURATION (fast, many times)   │
│  initialize()      = INITIALIZATION (slow, once)        │
│  enqueue()         = EXECUTION (fast, many times)       │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

**Remember:** 
- ⚠️  `configurePlugin()` is NOT a one-time initialization method
- ✅ `initialize()` IS the one-time initialization method
- 🚀 Keep `enqueue()` fast - no allocation or building!
