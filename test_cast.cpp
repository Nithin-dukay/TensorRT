#include <iostream>
#include <cstdint>

int main() {
    // Test case 1: Positive value (FP16 = 1.0 = 0x3C00 = 15360)
    int32_t val1 = 15360;
    uint16_t result1 = static_cast<uint16_t>(val1);
    std::cout << "val1=" << val1 << " -> uint16=" << result1 << " (0x" << std::hex << result1 << std::dec << ")" << std::endl;
    
    // Test case 2: Negative FP16 value stored as positive int32 (FP16 = -1.0 = 0xBC00 = 48128)
    int32_t val2 = 48128;
    uint16_t result2 = static_cast<uint16_t>(val2);
    std::cout << "val2=" << val2 << " -> uint16=" << result2 << " (0x" << std::hex << result2 << std::dec << ")" << std::endl;
    
    // Test case 3: What if it's stored as negative int32?
    int32_t val3 = -17408;  // This would be wrong encoding
    uint16_t result3 = static_cast<uint16_t>(val3);
    std::cout << "val3=" << val3 << " -> uint16=" << result3 << " (0x" << std::hex << result3 << std::dec << ")" << std::endl;
    
    return 0;
}
