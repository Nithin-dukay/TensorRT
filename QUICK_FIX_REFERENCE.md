# Quick Fix Reference Card - Issue #4649

## 🚨 Problem
`enqueueV3()` returns `false` (status: 0)

## ✅ Solution in 5 Steps

### Step 1: Collect ALL Tensor Names
```cpp
std::vector<std::string> inputNames;
std::vector<std::string> outputNames;

for (int i = 0; i < mEngine->getNbIOTensors(); ++i) {
    const char* name = mEngine->getIOTensorName(i);
    if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
        inputNames.push_back(name);
    } else {
        outputNames.push_back(name);
    }
}
```

### Step 2: Allocate Memory for ALL Tensors
```cpp
// Input
void* input_mem;
cudaMalloc(&input_mem, input_size);

// ALL Outputs
std::vector<void*> output_mems;
for (const auto& name : outputNames) {
    auto shape = context->getTensorShape(name.c_str());
    size_t size = getMemorySize(shape, sizeof(float));
    void* mem;
    cudaMalloc(&mem, size);
    output_mems.push_back(mem);
}
```

### Step 3: Set ALL Tensor Addresses
```cpp
// Input
context->setTensorAddress(inputNames[0].c_str(), input_mem);

// ALL Outputs
for (size_t i = 0; i < outputNames.size(); ++i) {
    context->setTensorAddress(outputNames[i].c_str(), output_mems[i]);
}
```

### Step 4: Validate Configuration
```cpp
if (!context->allInputDimensionsSpecified()) {
    std::cerr << "ERROR: Not all input dimensions specified" << std::endl;
    return false;
}
```

### Step 5: Execute Inference
```cpp
bool status = context->enqueueV3(stream);
if (!status) {
    std::cerr << "ERROR: enqueueV3() failed" << std::endl;
    return false;
}
```

---

## 🔍 Quick Diagnostic

### Check 1: How many IO tensors?
```cpp
int nbBindings = mEngine->getNbIOTensors();
printf("Total IO tensors: %d\n", nbBindings);
```
**Expected**: Should match your model (e.g., 3 for input + 2 outputs)

### Check 2: Print all tensor names
```cpp
for (int i = 0; i < nbBindings; ++i) {
    printf("Tensor %d: %s\n", i, mEngine->getIOTensorName(i));
}
```
**Expected**: Should see ALL inputs and outputs listed

### Check 3: Verify dimensions specified
```cpp
bool allSet = context->allInputDimensionsSpecified();
printf("All dimensions specified: %s\n", allSet ? "YES" : "NO");
```
**Expected**: Should print "YES"

### Check 4: Test inference
```cpp
bool status = context->enqueueV3(stream);
printf("enqueueV3 status: %d\n", status);
```
**Expected**: Should print "1" (true)

---

## ⚠️ Common Mistakes

| Mistake | Code | Fix |
|---------|------|-----|
| Only one output | `int outputIndex = -1;` | `std::vector<std::string> outputNames;` |
| Overwriting index | `outputIndex = i;` in loop | `outputNames.push_back(name);` |
| Missing memory | Only 1 output allocated | Allocate for ALL outputs |
| Missing address | Only 1 setTensorAddress | Call for ALL tensors |
| No validation | Skip dimension check | Call `allInputDimensionsSpecified()` |

---

## 📋 Pre-Flight Checklist

Before calling `enqueueV3()`:

- [ ] Enumerated ALL IO tensors
- [ ] Allocated memory for ALL tensors
- [ ] Called `setTensorAddress()` for ALL tensors
- [ ] Set input shapes (if dynamic)
- [ ] Verified `allInputDimensionsSpecified()` returns true
- [ ] Created valid CUDA stream
- [ ] Copied input data to device

---

## 🎯 Expected Output (Success)

```
Total IO Tensors: 3
Tensor 0: input [INPUT]
Tensor 1: onnx::Softmax_504 [OUTPUT]
Tensor 2: output [OUTPUT]
Input size: 602112 bytes
Output 'onnx::Softmax_504' size: XXXX bytes
Output 'output' size: XXXX bytes
Setting tensor addresses...
  ✓ Set address for input: input
  ✓ Set address for output: onnx::Softmax_504
  ✓ Set address for output: output
All input dimensions specified: YES
Executing inference...
enqueueV3 status: 1
✓ Inference completed successfully!
```

---

## 🔧 Copy-Paste Template

```cpp
bool infer() {
    // 1. Enumerate tensors
    std::vector<std::string> inputNames, outputNames;
    for (int i = 0; i < mEngine->getNbIOTensors(); ++i) {
        const char* name = mEngine->getIOTensorName(i);
        if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
            inputNames.push_back(name);
        else
            outputNames.push_back(name);
    }
    
    // 2. Allocate memory
    void* input_mem;
    cudaMalloc(&input_mem, input_size);
    
    std::vector<void*> output_mems;
    for (const auto& name : outputNames) {
        void* mem;
        size_t size = getMemorySize(context->getTensorShape(name.c_str()), sizeof(float));
        cudaMalloc(&mem, size);
        output_mems.push_back(mem);
    }
    
    // 3. Set addresses
    context->setTensorAddress(inputNames[0].c_str(), input_mem);
    for (size_t i = 0; i < outputNames.size(); ++i)
        context->setTensorAddress(outputNames[i].c_str(), output_mems[i]);
    
    // 4. Validate
    if (!context->allInputDimensionsSpecified()) return false;
    
    // 5. Execute
    return context->enqueueV3(stream);
}
```

---

## 📞 Still Not Working?

1. **Enable verbose logging**
   ```cpp
   class Logger : public nvinfer1::ILogger {
       void log(Severity s, const char* msg) noexcept override {
           std::cout << "[TRT] " << msg << std::endl;
       }
   };
   ```

2. **Check CUDA errors**
   ```cpp
   cudaError_t err = cudaGetLastError();
   if (err != cudaSuccess)
       printf("CUDA Error: %s\n", cudaGetErrorString(err));
   ```

3. **Try inferShapes()**
   ```cpp
   std::vector<const char*> names;
   for (int i = 0; i < nbBindings; ++i)
       names.push_back(mEngine->getIOTensorName(i));
   int32_t result = context->inferShapes(names.size(), names.data());
   printf("inferShapes result: %d\n", result);
   ```

4. **Read the full documentation**
   - ISSUE_4649_SUMMARY.md
   - ISSUE_4649_SOLUTION.md
   - TENSORRT_DEBUGGING_GUIDE.md

---

## 💡 Key Insight

```
╔════════════════════════════════════════════╗
║  TensorRT needs memory addresses for      ║
║  EVERY tensor (input AND output)          ║
║  before it can execute inference.         ║
║                                           ║
║  Missing even ONE → enqueueV3() fails     ║
╚════════════════════════════════════════════╝
```

---

**Quick Links:**
- Full Solution: `ISSUE_4649_SOLUTION.md`
- Complete Example: `examples/tensorrt_inference_fixed.cpp`
- Debugging Guide: `TENSORRT_DEBUGGING_GUIDE.md`
- Visual Explanation: `ISSUE_4649_DIAGRAM.md`
