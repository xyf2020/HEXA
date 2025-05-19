//
// Created by xuyifei on 25-5-11.
//

#ifndef BI_INDEX_COMMON_UTILS_H
#define BI_INDEX_COMMON_UTILS_H
#include <iostream>
#include <vector>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <filesystem>
#include <fstream>

#define NUM_ITER(_size, _blockSize)  (((_size)+(_blockSize)-1)/(_blockSize))

#define FOREACH_BLOCK(_start, _end, _size, _blockSize) \
    for(size_t _start=0,_end=std::min((size_t)_size,(size_t)_blockSize);_start<_size;_start=_end,_end=std::min(_start+(size_t)_blockSize,(size_t)_size))

namespace biindex {
    template<typename T_OUT, typename T_IN>
    void typeTransfer(T_OUT *out, const T_IN *in, int n) {
        if constexpr (std::is_same_v<T_IN, T_OUT> && std::is_trivially_copyable_v<T_IN>) {
            memcpy(out, in, n * sizeof(T_OUT));
        } else {
            for (int i = 0; i < n; ++i) {
                out[i] = static_cast<T_OUT>(in[i]);
            }
        }
    }

    template<typename T>
    void readFullBinFile(const char *filename, uint32_t &n, uint32_t &dim, std::vector<T> &data) {
        std::ifstream in(filename, std::ios::binary);
        in.read((char *) &n, sizeof(int));
        in.read((char *) &dim, sizeof(int));
        data.clear();
        data.resize(n * dim);
        in.read((char *) data.data(), sizeof(T) * n * dim);
    }

    void stringToLower(std::string &str);

    void checkPathPrefix(std::string &str);
}

#endif //BI_INDEX_COMMON_UTILS_H
