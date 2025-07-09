//
// Created by xuyifei on 25-5-11.
//
#include <cstdint>
#include <fstream>
#include <thread>
#include "common_utils.h"

namespace biindex {
    void stringToLower(std::string &str) {
        std::transform(str.begin(), str.end(), str.begin(), ::tolower);
    }

    void checkPathPrefix(std::string &str) {
        if (!str.ends_with('/')) {
            str += '/';
        }
        if (!std::filesystem::exists(str)) {
            std::filesystem::create_directory(str);
            std::cout << "build directory: " << str << std::endl;
        }
    }
}

std::string getUniqueTmpFile(const std::string &path) {
    namespace fs = std::filesystem;
    static int counter = 1;
    std::string filename;
    fs::path filepath;
    do {
        filename = "_tmp" + std::to_string(counter) + ".bin";
        filepath = fs::path(path) / filename;
        counter++;
    } while (fs::exists(filepath));

    return filepath.string();
}

uint32_t alignToPowerOfTwo(uint32_t x) {
    if (x == 0) return 1;  // 处理0的特殊情况
    x--;                   // 处理已经是2的幂的情况
    x |= x >> 1;  // 填充低位1
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    return x + 1;
}

uint32_t getNCPUs() noexcept{
    return std::thread::hardware_concurrency();
}