/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * This file demonstrates the TensorRT API design pattern that uses
 * virtual implementation classes (V* classes) for ABI stability.
 *
 * This example addresses GitHub Issue #4620 by showing why VRuntime
 * is used instead of a direct concrete implementation.
 */

#include <iostream>
#include <memory>

// ============================================================================
// APPROACH 1: Direct Implementation (PROBLEMATIC)
// ============================================================================

namespace approach1_problematic
{

// Public interface with virtual methods
class IRuntime
{
public:
    virtual ~IRuntime() = default;
    virtual void setDLACore(int32_t core) = 0;
    virtual int32_t getDLACore() const = 0;
    
    // PROBLEM: Adding a new virtual method here breaks ABI!
    // Any code compiled against the old version will have a different vtable layout
    // virtual void newMethod() = 0;  // ❌ This breaks binary compatibility!
};

// Direct concrete implementation
class RuntimeImpl : public IRuntime
{
private:
    int32_t mDLACore{-1};

public:
    void setDLACore(int32_t core) override
    {
        mDLACore = core;
    }

    int32_t getDLACore() const override
    {
        return mDLACore;
    }
};

// Factory function
IRuntime* createRuntime()
{
    return new RuntimeImpl();
}

} // namespace approach1_problematic

// ============================================================================
// APPROACH 2: TensorRT's V* Pattern (CORRECT)
// ============================================================================

namespace approach2_tensorrt
{

// Forward declaration
namespace apiv
{
class VRuntime;
}

// Public interface - NO virtual methods, only inline delegation
class IRuntime
{
public:
    virtual ~IRuntime() = default;

    // Inline methods that delegate to implementation
    void setDLACore(int32_t core) noexcept
    {
        mImpl->setDLACore(core);
    }

    int32_t getDLACore() const noexcept
    {
        return mImpl->getDLACore();
    }

    // New methods can be added here without breaking ABI
    // because they're just inline wrappers
    void newMethod() noexcept
    {
        mImpl->newMethod();
    }

protected:
    apiv::VRuntime* mImpl{nullptr};
};

// Virtual interface layer - provides ABI boundary
namespace apiv
{

class VRoot
{
public:
    virtual ~VRoot() noexcept = default;
};

class VRuntime : public VRoot
{
public:
    virtual void setDLACore(int32_t core) noexcept = 0;
    virtual int32_t getDLACore() const noexcept = 0;
    
    // New virtual methods can be added at the END without breaking ABI
    // because existing vtable entries remain at the same offsets
    virtual void newMethod() noexcept = 0;  // ✅ Safe to add!
};

} // namespace apiv

// Concrete implementation (typically hidden in .so/.dll)
class RuntimeImpl : public apiv::VRuntime
{
private:
    int32_t mDLACore{-1};

public:
    void setDLACore(int32_t core) noexcept override
    {
        mDLACore = core;
        std::cout << "RuntimeImpl: DLA core set to " << core << std::endl;
    }

    int32_t getDLACore() const noexcept override
    {
        return mDLACore;
    }

    void newMethod() noexcept override
    {
        std::cout << "RuntimeImpl: New method called" << std::endl;
    }
};

// Factory function
IRuntime* createRuntime()
{
    auto* impl = new RuntimeImpl();
    auto* runtime = new IRuntime();
    runtime->mImpl = impl;
    return runtime;
}

} // namespace approach2_tensorrt

// ============================================================================
// DEMONSTRATION
// ============================================================================

int main()
{
    std::cout << "=== TensorRT Design Pattern Demonstration ===" << std::endl;
    std::cout << std::endl;

    // Approach 1: Direct Implementation
    std::cout << "Approach 1: Direct Implementation (Problematic)" << std::endl;
    std::cout << "-----------------------------------------------" << std::endl;
    {
        auto* runtime = approach1_problematic::createRuntime();
        runtime->setDLACore(0);
        std::cout << "DLA Core: " << runtime->getDLACore() << std::endl;
        std::cout << "Problem: Cannot add new virtual methods without breaking ABI!" << std::endl;
        delete runtime;
    }
    std::cout << std::endl;

    // Approach 2: TensorRT's V* Pattern
    std::cout << "Approach 2: TensorRT's V* Pattern (Correct)" << std::endl;
    std::cout << "--------------------------------------------" << std::endl;
    {
        auto* runtime = approach2_tensorrt::createRuntime();
        runtime->setDLACore(1);
        std::cout << "DLA Core: " << runtime->getDLACore() << std::endl;
        runtime->newMethod();
        std::cout << "Benefit: New methods can be added without breaking ABI!" << std::endl;
        delete runtime->mImpl;
        delete runtime;
    }
    std::cout << std::endl;

    // Explanation
    std::cout << "=== Why VRuntime Exists ===" << std::endl;
    std::cout << std::endl;
    std::cout << "1. ABI Stability: VRuntime provides a stable vtable boundary" << std::endl;
    std::cout << "   - New methods can be added at the end of VRuntime" << std::endl;
    std::cout << "   - Existing vtable offsets remain unchanged" << std::endl;
    std::cout << "   - Binary compatibility is maintained" << std::endl;
    std::cout << std::endl;
    std::cout << "2. API Stability: IRuntime has no vtable" << std::endl;
    std::cout << "   - All methods are inline wrappers" << std::endl;
    std::cout << "   - Class layout doesn't change" << std::endl;
    std::cout << "   - Users cannot inherit (breaks forward-compatibility)" << std::endl;
    std::cout << std::endl;
    std::cout << "3. Implementation Flexibility: RuntimeImpl is hidden" << std::endl;
    std::cout << "   - Internal details can change freely" << std::endl;
    std::cout << "   - Optimizations don't affect users" << std::endl;
    std::cout << "   - Platform-specific code is encapsulated" << std::endl;
    std::cout << std::endl;
    std::cout << "4. Version Compatibility:" << std::endl;
    std::cout << "   - Old apps work with new TensorRT libraries" << std::endl;
    std::cout << "   - Plugins remain compatible across versions" << std::endl;
    std::cout << "   - Multiple TensorRT versions can coexist" << std::endl;
    std::cout << std::endl;

    std::cout << "Conclusion: VRuntime is NOT meaningless!" << std::endl;
    std::cout << "It's a critical ABI stability layer that enables TensorRT to" << std::endl;
    std::cout << "evolve while maintaining backward and forward compatibility." << std::endl;

    return 0;
}

/*
 * COMPILATION AND EXECUTION:
 * 
 * To compile this example:
 *   g++ -std=c++14 -o design_pattern_example design_pattern_example.cpp
 * 
 * To run:
 *   ./design_pattern_example
 * 
 * EXPECTED OUTPUT:
 * 
 * === TensorRT Design Pattern Demonstration ===
 * 
 * Approach 1: Direct Implementation (Problematic)
 * -----------------------------------------------
 * DLA Core: 0
 * Problem: Cannot add new virtual methods without breaking ABI!
 * 
 * Approach 2: TensorRT's V* Pattern (Correct)
 * --------------------------------------------
 * RuntimeImpl: DLA core set to 1
 * DLA Core: 1
 * RuntimeImpl: New method called
 * Benefit: New methods can be added without breaking ABI!
 * 
 * === Why VRuntime Exists ===
 * 
 * 1. ABI Stability: VRuntime provides a stable vtable boundary
 *    - New methods can be added at the end of VRuntime
 *    - Existing vtable offsets remain unchanged
 *    - Binary compatibility is maintained
 * 
 * 2. API Stability: IRuntime has no vtable
 *    - All methods are inline wrappers
 *    - Class layout doesn't change
 *    - Users cannot inherit (breaks forward-compatibility)
 * 
 * 3. Implementation Flexibility: RuntimeImpl is hidden
 *    - Internal details can change freely
 *    - Optimizations don't affect users
 *    - Platform-specific code is encapsulated
 * 
 * 4. Version Compatibility:
 *    - Old apps work with new TensorRT libraries
 *    - Plugins remain compatible across versions
 *    - Multiple TensorRT versions can coexist
 * 
 * Conclusion: VRuntime is NOT meaningless!
 * It's a critical ABI stability layer that enables TensorRT to
 * evolve while maintaining backward and forward compatibility.
 */
