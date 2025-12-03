# Issue #4654 Visual Explanation

## Plugin Lifecycle Flow

### ❌ INCORRECT Implementation (Original Code)

```
Engine Build Phase:
┌─────────────────────────────────────────────────────────────┐
│ IBuilder                                                     │
│  ├─> configurePlugin()                                      │
│  │    └─> Build cuDNN graph ⚠️ (unnecessary at build time) │
│  ├─> getWorkspaceSize()                                     │
│  └─> Profile/Time plugin                                    │
└─────────────────────────────────────────────────────────────┘

Runtime Execution Phase:
┌─────────────────────────────────────────────────────────────┐
│ IExecutionContext                                            │
│                                                              │
│ Inference 1:                                                 │
│  ├─> setInputShape() [shape changes]                        │
│  ├─> configurePlugin()                                      │
│  │    └─> Build cuDNN graph ⚠️ (100ms overhead!)           │
│  └─> enqueue()                                              │
│       └─> Execute graph (5ms)                               │
│                                                              │
│ Inference 2:                                                 │
│  ├─> setInputShape() [same shape, but triggers call]        │
│  ├─> configurePlugin()                                      │
│  │    └─> Build cuDNN graph ⚠️ (100ms overhead!)           │
│  └─> enqueue()                                              │
│       └─> Execute graph (5ms)                               │
│                                                              │
│ Inference 3:                                                 │
│  ├─> configurePlugin()                                      │
│  │    └─> Build cuDNN graph ⚠️ (100ms overhead!)           │
│  └─> enqueue()                                              │
│       └─> Execute graph (5ms)                               │
└─────────────────────────────────────────────────────────────┘

Total time for 3 inferences: 315ms
Problem: Graph rebuilt unnecessarily every time!
```

### ✅ CORRECT Implementation (Fixed Code)

```
Engine Build Phase:
┌─────────────────────────────────────────────────────────────┐
│ IBuilder                                                     │
│  ├─> configurePlugin()                                      │
│  │    └─> Validate formats only ✓                          │
│  ├─> getWorkspaceSize()                                     │
│  └─> Profile/Time plugin                                    │
└─────────────────────────────────────────────────────────────┘

Runtime Execution Phase:
┌─────────────────────────────────────────────────────────────┐
│ IExecutionContext                                            │
│                                                              │
│ Inference 1:                                                 │
│  ├─> setInputShape() [shape: 1x8x512x64]                   │
│  ├─> onShapeChange()                                        │
│  │    ├─> Check cache: empty                               │
│  │    ├─> Build cuDNN graph ✓ (100ms, first time only)    │
│  │    └─> Cache shape: 1x8x512x64                          │
│  └─> enqueue()                                              │
│       └─> Execute cached graph (5ms)                        │
│                                                              │
│ Inference 2:                                                 │
│  ├─> setInputShape() [shape: 1x8x512x64]                   │
│  ├─> onShapeChange()                                        │
│  │    ├─> Check cache: match! ✓                            │
│  │    └─> Reuse cached graph (0ms)                         │
│  └─> enqueue()                                              │
│       └─> Execute cached graph (5ms)                        │
│                                                              │
│ Inference 3:                                                 │
│  ├─> onShapeChange()                                        │
│  │    ├─> Check cache: match! ✓                            │
│  │    └─> Reuse cached graph (0ms)                         │
│  └─> enqueue()                                              │
│       └─> Execute cached graph (5ms)                        │
│                                                              │
│ Inference 4: [Different shape!]                              │
│  ├─> setInputShape() [shape: 1x8x1024x64]                  │
│  ├─> onShapeChange()                                        │
│  │    ├─> Check cache: mismatch!                           │
│  │    ├─> Build cuDNN graph ✓ (100ms, shape changed)      │
│  │    └─> Cache shape: 1x8x1024x64                         │
│  └─> enqueue()                                              │
│       └─> Execute cached graph (5ms)                        │
└─────────────────────────────────────────────────────────────┘

Total time for 4 inferences: 220ms (vs 420ms with old code)
Benefit: Graph built only when shape actually changes!
```

## Method Comparison

### configurePlugin() vs onShapeChange()

```
┌─────────────────────────────────────────────────────────────────────┐
│                        configurePlugin()                             │
├─────────────────────────────────────────────────────────────────────┤
│ When Called:                                                         │
│  • During engine building (IBuilder)                                │
│  • During profiling (multiple times)                                │
│  • At runtime when shapes change (IExecutionContext)                │
│                                                                      │
│ Purpose:                                                             │
│  • Make format/datatype decisions                                   │
│  • Validate I/O compatibility                                       │
│  • Choose algorithms based on formats                               │
│                                                                      │
│ What NOT to do:                                                      │
│  ❌ Build expensive compute graphs                                  │
│  ❌ Allocate large buffers                                          │
│  ❌ Perform heavy initialization                                    │
│                                                                      │
│ Example:                                                             │
│  ✓ Check if input is BF16                                          │
│  ✓ Validate tensor formats                                         │
│  ✓ Return success/failure                                          │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                         onShapeChange()                              │
├─────────────────────────────────────────────────────────────────────┤
│ When Called:                                                         │
│  • Once per profile during engine building (with kOPT dims)         │
│  • At runtime when optimization profile changes                     │
│  • At runtime when input shapes change                              │
│                                                                      │
│ Purpose:                                                             │
│  • Shape-specific initialization                                    │
│  • Build compute graphs for specific dimensions                     │
│  • Allocate shape-dependent buffers                                 │
│                                                                      │
│ What TO do:                                                          │
│  ✓ Build cuDNN/cuBLAS graphs                                       │
│  ✓ Allocate output buffers                                         │
│  ✓ Cache shape information                                         │
│  ✓ Only rebuild when shape changes                                 │
│                                                                      │
│ Example:                                                             │
│  ✓ if (shape != cached_shape) { build_graph(); }                  │
│  ✓ Allocate workspace based on actual dimensions                   │
│  ✓ Prepare shape-specific kernels                                  │
└─────────────────────────────────────────────────────────────────────┘
```

## Shape Caching Logic

```
┌──────────────────────────────────────────────────────────────┐
│                    onShapeChange() Flow                       │
└──────────────────────────────────────────────────────────────┘
                            │
                            ▼
                  ┌─────────────────┐
                  │ Extract current │
                  │ shape from      │
                  │ input tensors   │
                  └────────┬────────┘
                           │
                           ▼
                  ┌─────────────────┐
                  │ Compare with    │
                  │ cached shape    │
                  └────────┬────────┘
                           │
                ┌──────────┴──────────┐
                │                     │
                ▼                     ▼
        ┌──────────────┐      ┌──────────────┐
        │ Shape        │      │ Shape        │
        │ CHANGED      │      │ UNCHANGED    │
        └──────┬───────┘      └──────┬───────┘
               │                     │
               ▼                     ▼
        ┌──────────────┐      ┌──────────────┐
        │ Build new    │      │ Reuse cached │
        │ cuDNN graph  │      │ graph        │
        │ (100ms)      │      │ (0ms)        │
        └──────┬───────┘      └──────┬───────┘
               │                     │
               ▼                     │
        ┌──────────────┐             │
        │ Update cache │             │
        │ with new     │             │
        │ shape        │             │
        └──────┬───────┘             │
               │                     │
               └──────────┬──────────┘
                          │
                          ▼
                  ┌──────────────┐
                  │ Return       │
                  │ success      │
                  └──────────────┘
```

## Performance Comparison

```
Scenario: 100 inferences with same shape

❌ INCORRECT (Graph built every time):
┌────────────────────────────────────────────────────────────┐
│ Inference │ Build Graph │ Execute │ Total                  │
├───────────┼─────────────┼─────────┼────────────────────────┤
│     1     │   100ms     │   5ms   │  105ms                 │
│     2     │   100ms     │   5ms   │  105ms                 │
│     3     │   100ms     │   5ms   │  105ms                 │
│    ...    │    ...      │  ...    │  ...                   │
│    100    │   100ms     │   5ms   │  105ms                 │
├───────────┴─────────────┴─────────┴────────────────────────┤
│ TOTAL:                              10,500ms (10.5 seconds)│
└────────────────────────────────────────────────────────────┘

✅ CORRECT (Graph cached):
┌────────────────────────────────────────────────────────────┐
│ Inference │ Build Graph │ Execute │ Total                  │
├───────────┼─────────────┼─────────┼────────────────────────┤
│     1     │   100ms     │   5ms   │  105ms (build once)    │
│     2     │    0ms      │   5ms   │    5ms (cached)        │
│     3     │    0ms      │   5ms   │    5ms (cached)        │
│    ...    │    ...      │  ...    │  ...                   │
│    100    │    0ms      │   5ms   │    5ms (cached)        │
├───────────┴─────────────┴─────────┴────────────────────────┤
│ TOTAL:                                 600ms (0.6 seconds) │
└────────────────────────────────────────────────────────────┘

SPEEDUP: 17.5x faster! 🚀
```

## Key Takeaway

```
┌─────────────────────────────────────────────────────────────┐
│                                                              │
│  configurePlugin()  →  Format/Datatype decisions            │
│                                                              │
│  onShapeChange()    →  Shape-specific initialization        │
│                        (with caching!)                       │
│                                                              │
│  enqueue()          →  Execute pre-built graph              │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```
