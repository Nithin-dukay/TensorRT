#include <iostream>

int main() {
    int32_t driver1 = 13000;
    int32_t runtime1 = 12040;
    std::cout << "Test 4: " << driver1 << " - " << runtime1 << " = " << (driver1 - runtime1) << std::endl;
    std::cout << "Should warn? " << ((driver1 - runtime1) > 1000 ? "YES" : "NO") << std::endl;
    
    int32_t driver2 = 13050;
    int32_t runtime2 = 12040;
    std::cout << "Test with 13.5: " << driver2 << " - " << runtime2 << " = " << (driver2 - runtime2) << std::endl;
    std::cout << "Should warn? " << ((driver2 - runtime2) > 1000 ? "YES" : "NO") << std::endl;
    
    return 0;
}
