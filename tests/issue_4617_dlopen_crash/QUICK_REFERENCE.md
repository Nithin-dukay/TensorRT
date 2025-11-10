# Issue #4617 - Quick Reference Card

## 🚨 The Problem

**TensorRT 10.1x crashes when used from a library loaded with `dlopen()`**

```cpp
// This pattern causes a crash on program exit:
void* handle = dlopen("libtrt_wrapper.so", RTLD_LAZY);
// ... use TensorRT ...
dlclose(handle);  // ⚠️ CRASH during exit
```

## ✅ The Solution (Quick Fix)

```cpp
// Add RTLD_NODELETE flag:
void* handle = dlopen("libtrt_wrapper.so", RTLD_LAZY | RTLD_NODELETE);
// ... use TensorRT ...
dlclose(handle);  // ✓ No crash
```

## 📋 Quick Commands

```bash
# Build everything
make

# Reproduce the crash
make run

# Test the workaround
make run-with-workaround

# Run all unit tests
make test

# Clean up
make clean

# Verify setup
./verify_setup.sh
```

## 🔧 Custom TensorRT Path

```bash
make TRT_LIB_DIR=/path/to/TensorRT/lib
```

## 📚 Documentation

| File | What It Contains |
|------|------------------|
| README.md | Getting started guide |
| ISSUE_ANALYSIS.md | Technical deep-dive |
| SUMMARY.md | Test suite overview |
| INDEX.md | Complete file index |

## 🎯 Three Workarounds

### 1. RTLD_NODELETE (Recommended) ⭐

```cpp
void* h = dlopen("lib.so", RTLD_LAZY | RTLD_NODELETE);
dlclose(h);  // Library stays in memory
```

**Pros**: Simple, effective  
**Cons**: Library not truly unloaded

### 2. Skip dlclose()

```cpp
void* h = dlopen("lib.so", RTLD_LAZY);
// Don't call dlclose(h)
```

**Pros**: Very simple  
**Cons**: Less explicit

### 3. RTLD_GLOBAL

```cpp
void* h = dlopen("lib.so", RTLD_LAZY | RTLD_GLOBAL | RTLD_NODELETE);
dlclose(h);
```

**Pros**: Good for plugins  
**Cons**: Possible symbol conflicts

## 🔍 Root Cause

TensorRT calls `dlclose()` on `libnvinfer_builder_resource.so` from a **static C++ destructor**, which conflicts with glibc's destructor ordering when the parent library is being unloaded.

## 🎓 Affected Versions

- TensorRT 10.13 ✗
- TensorRT 10.14 ✗
- All 10.1x versions (likely) ✗

## 💡 When Does This Happen?

✗ Plugin systems loading TensorRT-using plugins  
✗ Dynamic model loading/unloading  
✗ Test frameworks with dynamic library loading  
✗ Hot-reload development environments  

## 🛠️ Proposed Fix (For NVIDIA)

Move cleanup from static destructor to:
- `IBuilder` destructor, OR
- Function with `__attribute__((destructor))`

## 📞 Get Help

- GitHub Issue: #4617
- TensorRT Forums: https://devtalk.nvidia.com/default/board/304/tensorrt/
- Documentation: See README.md

## ⚡ TL;DR

**Problem**: dlopen + TensorRT = crash on exit  
**Solution**: Add `RTLD_NODELETE` flag  
**Command**: `make run-with-workaround`  

---

**Print this card and keep it handy! 📄**
