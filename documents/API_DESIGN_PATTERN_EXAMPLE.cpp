/**
 * Example demonstrating the TensorRT API design pattern
 * 
 * This simplified example shows why VRuntime exists as an intermediate
 * abstract layer between IRuntime and the concrete implementation.
 */

#include <iostream>
#include <memory>
#include <string>

// ============================================================================
// SCENARIO 1: WITHOUT VRuntime (Problematic Design)
// ============================================================================

namespace bad_design {

// Forward declaration
class RuntimeImplV1;

// Public API
class IRuntime {
public:
    virtual ~IRuntime() = default;
    
    void setName(const char* name) {
        // Direct call to concrete implementation
        mImpl->setName(name);
    }
    
    const char* getName() const {
        return mImpl->getName();
    }

protected:
    RuntimeImplV1* mImpl;  // ❌ PROBLEM: Points to concrete class
};

// Concrete implementation - Version 1
class RuntimeImplV1 {
public:
    void setName(const char* name) {
        mName = name;
    }
    
    const char* getName() const {
        return mName.c_str();
    }

private:
    std::string mName;
    // Memory layout: sizeof(std::string) bytes
};

// Later, we want to add a feature...
class RuntimeImplV2 {
public:
    void setName(const char* name) {
        mName = name;
    }
    
    const char* getName() const {
        return mName.c_str();
    }
    
    void setVersion(int version) {
        mVersion = version;  // New feature!
    }

private:
    std::string mName;
    int mVersion;  // ❌ PROBLEM: Memory layout changed!
    // Memory layout: sizeof(std::string) + sizeof(int) bytes
    // This breaks ABI compatibility!
};

// ❌ PROBLEM: If user code compiled against V1 tries to use library with V2,
// the memory layout mismatch causes crashes!

} // namespace bad_design

// ============================================================================
// SCENARIO 2: WITH VRuntime (TensorRT's Design)
// ============================================================================

namespace good_design {

// Layer 1: Public API (in public header)
class IRuntime {
public:
    virtual ~IRuntime() = default;
    
    // Inline methods delegate to abstract interface
    void setName(const char* name) noexcept {
        mImpl->setName(name);
    }
    
    const char* getName() const noexcept {
        return mImpl->getName();
    }
    
    // New method added in later version
    void setVersion(int version) noexcept {
        mImpl->setVersion(version);
    }

protected:
    class VRuntime* mImpl;  // ✅ Points to abstract interface
};

// Layer 2: Virtual Implementation Interface (in public header)
// This provides ABI stability
class VRuntime {
public:
    virtual ~VRuntime() noexcept = default;
    
    // Pure virtual methods - stable v-table
    virtual void setName(const char* name) noexcept = 0;
    virtual const char* getName() const noexcept = 0;
    
    // New method added at the end - maintains v-table compatibility
    virtual void setVersion(int version) noexcept = 0;
};

// Layer 3: Concrete Implementation (internal, not in public headers)
class RuntimeImplV1 : public VRuntime {
public:
    void setName(const char* name) noexcept override {
        mName = name;
    }
    
    const char* getName() const noexcept override {
        return mName.c_str();
    }
    
    void setVersion(int version) noexcept override {
        mVersion = version;
    }

private:
    std::string mName;
    int mVersion = 0;
    // ✅ Can add/remove/reorder members freely!
    // The v-table layout in VRuntime is what matters for ABI
};

// Later version with more features
class RuntimeImplV2 : public VRuntime {
public:
    void setName(const char* name) noexcept override {
        mName = name;
    }
    
    const char* getName() const noexcept override {
        return mName.c_str();
    }
    
    void setVersion(int version) noexcept override {
        mVersion = version;
    }

private:
    std::string mName;
    int mVersion = 0;
    std::string mDescription;  // ✅ New member - no ABI break!
    bool mEnabled = true;      // ✅ Another new member - still safe!
    // The VRuntime interface shields users from these changes
};

// Factory function (crosses library boundary)
extern "C" IRuntime* createRuntime() {
    // Create concrete implementation
    RuntimeImplV2* impl = new RuntimeImplV2();
    
    // Create public API wrapper
    IRuntime* runtime = new IRuntime();
    runtime->mImpl = impl;
    
    return runtime;
}

} // namespace good_design

// ============================================================================
// DEMONSTRATION
// ============================================================================

int main() {
    std::cout << "=== TensorRT API Design Pattern Demo ===\n\n";
    
    // Bad design problems:
    std::cout << "BAD DESIGN (without VRuntime):\n";
    std::cout << "- Concrete class pointer in public API\n";
    std::cout << "- Changing implementation breaks ABI\n";
    std::cout << "- Users must recompile when library updates\n";
    std::cout << "- Memory layout changes cause crashes\n\n";
    
    // Good design benefits:
    std::cout << "GOOD DESIGN (with VRuntime):\n";
    std::cout << "- Abstract interface pointer in public API\n";
    std::cout << "- Implementation can change freely\n";
    std::cout << "- ABI remains stable across versions\n";
    std::cout << "- Binary compatibility maintained\n\n";
    
    // Example usage
    good_design::IRuntime* runtime = good_design::createRuntime();
    runtime->setName("TensorRT");
    runtime->setVersion(10);
    
    std::cout << "Runtime name: " << runtime->getName() << "\n";
    std::cout << "✅ Works correctly with stable ABI!\n";
    
    delete runtime;
    
    return 0;
}

// ============================================================================
// KEY INSIGHTS
// ============================================================================

/*
 * WHY VRuntime EXISTS:
 * 
 * 1. ABI STABILITY
 *    - VRuntime's v-table layout is the ABI contract
 *    - Concrete implementation can change without breaking ABI
 *    - New virtual methods added at end maintain compatibility
 * 
 * 2. SHARED LIBRARY BOUNDARY
 *    - Virtual functions provide stable calling convention
 *    - No C++ standard library types cross boundary directly
 *    - Memory management stays within library
 * 
 * 3. IMPLEMENTATION HIDING
 *    - Concrete RuntimeImpl never appears in public headers
 *    - Can use any internal types/libraries
 *    - Can be optimized without affecting users
 * 
 * 4. VERSION MANAGEMENT
 *    - Different implementations for different versions
 *    - Factory can choose implementation based on version
 *    - Backward compatibility maintained
 * 
 * 5. FORWARD COMPATIBILITY
 *    - New methods added to VRuntime at end
 *    - Old code works with new library
 *    - V-table layout preserved
 * 
 * TRADE-OFFS:
 * 
 * Cost:
 *   - One extra level of indirection (virtual call)
 *   - More complex architecture
 *   - More boilerplate code
 * 
 * Benefit:
 *   - Binary compatibility across versions
 *   - Implementation flexibility
 *   - Professional library design
 *   - Reduced user recompilation
 * 
 * CONCLUSION:
 * 
 * VRuntime is NOT meaningless - it's essential for:
 *   ✅ Maintaining ABI stability
 *   ✅ Safe library boundary crossing
 *   ✅ Implementation hiding
 *   ✅ Version compatibility
 * 
 * This is a standard pattern for production C++ libraries that
 * need to maintain binary compatibility across versions.
 */
