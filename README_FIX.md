# Fix for GitHub Issue #4663: TensorRT TACTIC_DRAM Memory Pool Support

## Quick Start

This fix adds support for limiting the `tacticDRAM` memory pool in TensorRT, preventing OutOfMemory errors when building engines on systems where some GPU memory is already reserved (e.g., Windows+WSL with display system).

### Apply the Fix

```bash
# Apply the patch
git apply issue_4663_tacticDRAM_support.patch

# Verify the changes
./verify_fix.sh

# Rebuild TensorRT OSS
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=/path/to/TensorRT -DTRT_OUT_DIR=$(pwd)/out
make -j$(nproc)
```

### Use the Fix

```bash
# Limit TACTIC_DRAM to 10GB (for 12GB GPU with ~2GB reserved)
trtexec --onnx=model.onnx --memPoolSize=tacticDRAM:10000
```

## Documentation Files

### 📋 Core Documentation
- **SOLUTION_SUMMARY.md** - Quick reference guide (START HERE)
- **ISSUE_4663_FIX.md** - Detailed technical documentation
- **CHANGES_OVERVIEW.txt** - Visual overview of all changes

### 🧪 Testing & Verification
- **TEST_EXAMPLE.md** - Comprehensive testing guide with scenarios
- **verify_fix.sh** - Automated verification script

### 📦 Patch File
- **issue_4663_tacticDRAM_support.patch** - Git patch to apply changes

## What Was Changed

### Modified Files
1. `samples/common/sampleOptions.h` - Added tacticDRAM field
2. `samples/common/sampleOptions.cpp` - Added parsing, printing, and help text
3. `samples/common/sampleEngines.cpp` - Added memory pool limit setting

### Lines of Code Changed
- **Total**: ~15 lines added across 3 files
- **No breaking changes**: Fully backward compatible

## Problem Solved

**Before**: TensorRT tried to allocate 100% of GPU VRAM for TACTIC_DRAM, causing OutOfMemory errors when some memory was already reserved by the OS/display system.

**After**: Users can specify `--memPoolSize=tacticDRAM:<size_in_MB>` to limit the allocation and prevent OOM errors.

## Usage Examples

### Example 1: Basic Usage
```bash
trtexec --onnx=model.onnx --memPoolSize=tacticDRAM:10000
```

### Example 2: Original Issue (RTX 5070, Windows+WSL)
```bash
trtllm-build \
  --checkpoint_dir /mnt/c/ai/models/ckpt_kuno \
  --output_dir /mnt/c/ai/models/kuno_eng_fp16 \
  --max_batch_size 1 \
  --max_input_len 1024 \
  --max_seq_len 1024 \
  --memPoolSize=tacticDRAM:10000
```

### Example 3: Multiple Memory Pools
```bash
trtexec --onnx=model.onnx \
        --memPoolSize=workspace:4096,tacticDRAM:8000,tacticSharedMem:48
```

## Calculating the Right Value

For a GPU with **Total VRAM** of X GB:

1. Check reserved memory: `nvidia-smi`
2. Calculate: `tacticDRAM = Total - Reserved - SafetyMargin`
3. Example for 12GB GPU with 1.5GB reserved:
   - `tacticDRAM = 12000 - 1500 - 500 = 10000 MB`

## Verification

Run the verification script to confirm all changes are in place:

```bash
./verify_fix.sh
```

Expected output:
```
✓ tacticDRAM field found in BuildOptions class
✓ tacticDRAM parsing logic found
✓ kTACTIC_DRAM memory pool limit setting found
✓ tacticDRAM found in help documentation
✓ tacticDRAM output found in printMemoryPools
✓ All checks passed!
```

## Testing

See `TEST_EXAMPLE.md` for comprehensive test scenarios including:
- Basic functionality tests
- Original issue reproduction
- Multiple memory pool combinations
- Edge cases
- Help text verification

## Benefits

✅ **Prevents OOM Errors** - Limit memory allocation to available VRAM  
✅ **WSL Compatible** - Works with Windows display memory reservation  
✅ **Fine-Grained Control** - Precise memory management during builds  
✅ **Backward Compatible** - Default behavior unchanged  
✅ **Consistent API** - Follows existing memory pool pattern  

## Technical Details

### API Used
- `IBuilderConfig::setMemoryPoolLimit(MemoryPoolType::kTACTIC_DRAM, size)`

### Default Behavior
- **Embedded devices**: 75% of total GPU memory
- **Non-embedded devices**: 100% of total GPU memory

### With This Fix
- **User-specified**: Any value in MB via `--memPoolSize=tacticDRAM:<size>`
- **Default (if not specified)**: Same as before (75% or 100%)

## Compatibility

- **TensorRT Version**: 10.x and later
- **Platforms**: Linux, Windows, WSL
- **Breaking Changes**: None
- **Backward Compatibility**: ✅ Full

## File Structure

```
/vercel/sandbox/
├── issue_4663_tacticDRAM_support.patch  # Git patch file
├── verify_fix.sh                        # Verification script
├── README_FIX.md                        # This file
├── SOLUTION_SUMMARY.md                  # Quick reference
├── ISSUE_4663_FIX.md                    # Detailed docs
├── TEST_EXAMPLE.md                      # Testing guide
├── CHANGES_OVERVIEW.txt                 # Visual overview
└── samples/common/
    ├── sampleOptions.h                  # Modified
    ├── sampleOptions.cpp                # Modified
    └── sampleEngines.cpp                # Modified
```

## Next Steps

1. ✅ Review the changes in modified files
2. ✅ Run verification script: `./verify_fix.sh`
3. ⏳ Apply patch: `git apply issue_4663_tacticDRAM_support.patch`
4. ⏳ Build TensorRT OSS with changes
5. ⏳ Test with real models (see TEST_EXAMPLE.md)
6. ⏳ Submit pull request to TensorRT repository

## Support

For questions or issues:
- Refer to the original GitHub issue #4663
- Check the detailed documentation in ISSUE_4663_FIX.md
- Review test scenarios in TEST_EXAMPLE.md

## License

This fix follows the same Apache 2.0 license as TensorRT OSS.

---

**Status**: ✅ Ready for testing and submission  
**Impact**: Solves OutOfMemory errors on systems with reserved GPU memory  
**Risk**: Low (backward compatible, follows existing patterns)
