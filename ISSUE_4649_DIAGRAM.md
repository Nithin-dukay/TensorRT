# Visual Explanation of Issue #4649

## The Problem: Missing Tensor Address

### Model Structure
```
┌─────────────────────────────────────────────────────────┐
│                    TensorRT Engine                       │
│                                                          │
│  INPUT:                                                  │
│  ┌──────────────────────────────────────────┐          │
│  │  input (1x3x224x224)                     │          │
│  └──────────────────────────────────────────┘          │
│                      │                                   │
│                      ▼                                   │
│              [Neural Network]                            │
│                      │                                   │
│                      ├─────────────────┐                │
│                      ▼                 ▼                │
│  OUTPUTS:                                                │
│  ┌──────────────────────┐  ┌──────────────────────┐   │
│  │ onnx::Softmax_504    │  │  output              │   │
│  │ (intermediate)       │  │  (final)             │   │
│  └──────────────────────┘  └──────────────────────┘   │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

### Original Code (BROKEN)
```
Memory Allocation:
┌─────────────────┐
│  input_mem      │ ✅ Allocated
└─────────────────┘

┌─────────────────┐
│ output_mem      │ ✅ Allocated (but for which output?)
└─────────────────┘

Problem: Only ONE output memory allocated!
```

```cpp
// Original buggy code
int inputIndex = -1, outputIndex = -1;

for (int i = 0; i < nbBindings; ++i) {
    auto name = mEngine->getIOTensorName(i);
    if (mode == INPUT)
        inputIndex = i;      // i = 0: inputIndex = 0
    else if (mode == OUTPUT)
        outputIndex = i;     // i = 1: outputIndex = 1
                             // i = 2: outputIndex = 2 (OVERWRITES!)
}

// Result: Only allocates memory for:
// - input (index 0)
// - output (index 2)
// Missing: onnx::Softmax_504 (index 1)
```

### Tensor Address Binding (BROKEN)
```
┌──────────────────────────────────────────────────────────┐
│              Execution Context                            │
│                                                           │
│  Tensor Name          │  Address Set?  │  Memory         │
│  ────────────────────────────────────────────────────    │
│  input                │      ✅        │  input_mem      │
│  onnx::Softmax_504    │      ❌        │  nullptr        │
│  output               │      ✅        │  output_mem     │
│                                                           │
└──────────────────────────────────────────────────────────┘

When enqueueV3() is called:
  ❌ FAIL: Not all tensor addresses are set!
  Returns: false (status: 0)
```

---

## The Solution: Handle ALL Tensors

### Fixed Code
```
Memory Allocation:
┌─────────────────┐
│  input_mem      │ ✅ Allocated
└─────────────────┘

┌─────────────────┐
│ output_mem[0]   │ ✅ Allocated (onnx::Softmax_504)
└─────────────────┘

┌─────────────────┐
│ output_mem[1]   │ ✅ Allocated (output)
└─────────────────┘

All tensors have memory!
```

```cpp
// Fixed code
std::vector<std::string> inputNames;
std::vector<std::string> outputNames;

for (int i = 0; i < nbBindings; ++i) {
    auto name = mEngine->getIOTensorName(i);
    if (mode == INPUT)
        inputNames.push_back(name);    // Collects: ["input"]
    else if (mode == OUTPUT)
        outputNames.push_back(name);   // Collects: ["onnx::Softmax_504", "output"]
}

// Allocate memory for ALL outputs
std::vector<void*> output_mems;
for (const auto& name : outputNames) {
    void* mem;
    cudaMalloc(&mem, size);
    output_mems.push_back(mem);
}
```

### Tensor Address Binding (FIXED)
```
┌──────────────────────────────────────────────────────────┐
│              Execution Context                            │
│                                                           │
│  Tensor Name          │  Address Set?  │  Memory         │
│  ────────────────────────────────────────────────────    │
│  input                │      ✅        │  input_mem      │
│  onnx::Softmax_504    │      ✅        │  output_mem[0]  │
│  output               │      ✅        │  output_mem[1]  │
│                                                           │
└──────────────────────────────────────────────────────────┘

When enqueueV3() is called:
  ✅ SUCCESS: All tensor addresses are set!
  Returns: true (status: 1)
```

---

## Execution Flow Comparison

### BROKEN Flow
```
┌─────────────────────────────────────────────────────────────┐
│ 1. Create execution context                                 │
│    context = engine->createExecutionContext()               │
│    ✅ OK                                                     │
└─────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. Allocate memory (INCOMPLETE)                             │
│    cudaMalloc(&input_mem, ...)        ✅                    │
│    cudaMalloc(&output_mem, ...)       ✅                    │
│    Missing: onnx::Softmax_504         ❌                    │
└─────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. Set tensor addresses (INCOMPLETE)                        │
│    setTensorAddress("input", input_mem)        ✅           │
│    setTensorAddress("output", output_mem)      ✅           │
│    Missing: setTensorAddress("onnx::Softmax_504", ...)  ❌ │
└─────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. Call enqueueV3()                                         │
│    status = context->enqueueV3(stream)                      │
│    ❌ Returns FALSE                                         │
│    Reason: Missing tensor address for onnx::Softmax_504     │
└─────────────────────────────────────────────────────────────┘
```

### FIXED Flow
```
┌─────────────────────────────────────────────────────────────┐
│ 1. Create execution context                                 │
│    context = engine->createExecutionContext()               │
│    ✅ OK                                                     │
└─────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. Enumerate ALL tensors                                    │
│    inputNames = ["input"]                                   │
│    outputNames = ["onnx::Softmax_504", "output"]            │
│    ✅ All tensors identified                                │
└─────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│ 3. Allocate memory for ALL tensors                          │
│    cudaMalloc(&input_mem, ...)                    ✅        │
│    cudaMalloc(&output_mems[0], ...)  (Softmax)    ✅        │
│    cudaMalloc(&output_mems[1], ...)  (output)     ✅        │
└─────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│ 4. Set ALL tensor addresses                                 │
│    setTensorAddress("input", input_mem)           ✅        │
│    setTensorAddress("onnx::Softmax_504", ...)     ✅        │
│    setTensorAddress("output", ...)                ✅        │
└─────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. Validate configuration                                   │
│    allInputDimensionsSpecified() == true          ✅        │
└─────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│ 6. Call enqueueV3()                                         │
│    status = context->enqueueV3(stream)                      │
│    ✅ Returns TRUE                                          │
│    Inference executes successfully!                         │
└─────────────────────────────────────────────────────────────┘
```

---

## Memory Layout Visualization

### Before Fix (BROKEN)
```
GPU Memory:
┌────────────────────────────────────────────────────────┐
│                                                        │
│  ┌──────────────┐                                     │
│  │  input_mem   │  ← Bound to "input"                 │
│  │  (602112 B)  │                                     │
│  └──────────────┘                                     │
│                                                        │
│  ┌──────────────┐                                     │
│  │ output_mem   │  ← Bound to "output"                │
│  │  (??? B)     │                                     │
│  └──────────────┘                                     │
│                                                        │
│  ❌ NO MEMORY for "onnx::Softmax_504"                 │
│                                                        │
│  Result: enqueueV3() fails because TensorRT           │
│          doesn't know where to write intermediate     │
│          output "onnx::Softmax_504"                   │
│                                                        │
└────────────────────────────────────────────────────────┘
```

### After Fix (WORKING)
```
GPU Memory:
┌────────────────────────────────────────────────────────┐
│                                                        │
│  ┌──────────────┐                                     │
│  │  input_mem   │  ← Bound to "input"                 │
│  │  (602112 B)  │                                     │
│  └──────────────┘                                     │
│                                                        │
│  ┌──────────────┐                                     │
│  │output_mems[0]│  ← Bound to "onnx::Softmax_504"     │
│  │  (??? B)     │                                     │
│  └──────────────┘                                     │
│                                                        │
│  ┌──────────────┐                                     │
│  │output_mems[1]│  ← Bound to "output"                │
│  │  (??? B)     │                                     │
│  └──────────────┘                                     │
│                                                        │
│  ✅ ALL tensors have memory allocated                 │
│                                                        │
│  Result: enqueueV3() succeeds because TensorRT        │
│          knows where to write all outputs             │
│                                                        │
└────────────────────────────────────────────────────────┘
```

---

## Key Insight

```
╔═══════════════════════════════════════════════════════════╗
║                                                           ║
║  TensorRT Requirement:                                    ║
║                                                           ║
║  EVERY IO tensor (input AND output) must have a           ║
║  device memory address set via setTensorAddress()         ║
║  BEFORE calling enqueueV3()                               ║
║                                                           ║
║  This includes:                                           ║
║  • All input tensors                                      ║
║  • All output tensors                                     ║
║  • Intermediate/named output tensors                      ║
║                                                           ║
║  Missing even ONE tensor address → enqueueV3() fails      ║
║                                                           ║
╚═══════════════════════════════════════════════════════════╝
```

---

## Debugging Visualization

### How to Identify the Problem

```
Step 1: Print all IO tensors
┌─────────────────────────────────────────┐
│ for (int i = 0; i < nbBindings; ++i) {  │
│     auto name = getIOTensorName(i);     │
│     auto mode = getTensorIOMode(name);  │
│     printf("%s: %s\n", name, mode);     │
│ }                                       │
└─────────────────────────────────────────┘
         │
         ▼
Output:
  input: INPUT
  onnx::Softmax_504: OUTPUT  ← Don't forget this!
  output: OUTPUT

Step 2: Verify memory allocation
┌─────────────────────────────────────────┐
│ Count outputs: 2                        │
│ Allocated memories: 1  ❌ MISMATCH!     │
└─────────────────────────────────────────┘

Step 3: Check tensor addresses
┌─────────────────────────────────────────┐
│ for each tensor:                        │
│   if (address not set)                  │
│     ERROR: Missing address for tensor   │
└─────────────────────────────────────────┘
```

---

## Summary

```
┌──────────────────────────────────────────────────────────┐
│                                                          │
│  Problem:  Only handling ONE output tensor              │
│            when model has MULTIPLE outputs               │
│                                                          │
│  Solution: Use vector to collect ALL output names       │
│            Allocate memory for ALL outputs               │
│            Set addresses for ALL outputs                 │
│                                                          │
│  Result:   enqueueV3() succeeds ✅                       │
│                                                          │
└──────────────────────────────────────────────────────────┘
```
