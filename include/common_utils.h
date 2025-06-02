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
    // n为元素个数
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

std::string getUniqueTmpFile(const std::string path);

class VisitedTable {
public:
    VisitedTable(int n) : data(n, 0) {}

    inline void set(int x) {
        data[x] = flag;
        modified = true;
    }

    inline bool isSet(int x) const {
        return data[x] == flag;
    }

    inline void reset() {
        if (modified) {
            if (flag == std::numeric_limits<uint8_t>::max()) {
                flag = 1;
                std::fill(data.begin(), data.end(), 0);
            } else {
                ++flag;
            }
            modified = false;
        }
    }

    int getN() const {
        return data.size();
    }

protected:
    bool modified = false;
    uint8_t flag = 1;
    std::vector<uint8_t> data;
};

#endif //BI_INDEX_COMMON_UTILS_H
