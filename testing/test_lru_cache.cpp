//
// Created by xuyifei on 25-7-15.
//
#include "common_utils.h"
#include <iostream>
#include <cassert>

void test_LRUContainer() {
    std::cout << "===== Testing LRUContainer =====" << std::endl;

    // Test 1: Basic functionality
    {
        std::cout << "Test 1: Basic functionality..." << std::endl;
        LRUContainer lru(3);
        lru.push_back(0);
        lru.push_back(1);
        lru.push_back(2);

        int ans;
        assert(lru.pop_front(ans) && ans == 0); // 0 is LRU
        assert(lru.pop_front(ans) && ans == 1);
        assert(lru.pop_front(ans) && ans == 2);
        assert(!lru.pop_front(ans)); // Cache should be empty
        std::cout << "Test 1 passed!" << std::endl;
    }

    // Test 2: Duplicate elements
    {
        std::cout << "Test 2: Duplicate elements..." << std::endl;
        LRUContainer lru(3);
        lru.push_back(0);
        lru.push_back(1);
        lru.push_back(0); // Move 0 to MRU position

        int ans;
        assert(lru.pop_front(ans) && ans == 1); // 1 is LRU
        assert(lru.pop_front(ans) && ans == 0);
        lru.push_back(2);
        assert(lru.pop_front(ans) && ans == 2);
        assert(!lru.pop_front(ans));
        lru.push_back(1);
        lru.push_back(1);
        lru.push_back(1);
        lru.push_back(1);
        assert(lru.pop_front(ans) && ans == 1);
        assert(!lru.pop_front(ans));
        std::cout << "Test 2 passed!" << std::endl;
    }

    // Test 3: Boundary case (capacity = 1)
    {
        std::cout << "Test 3: Boundary case (capacity=1)..." << std::endl;
        LRUContainer lru(1);
        lru.push_back(0);

        int ans;
        assert(lru.pop_front(ans) && ans == 0);
        assert(!lru.pop_front(ans)); // Cache should be empty
        std::cout << "Test 3 passed!" << std::endl;
    }

    std::cout << "===== All tests passed! =====" << std::endl;
}

int main() {
    test_LRUContainer();
    return 0;
}