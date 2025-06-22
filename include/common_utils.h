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
#include <queue>
#include <type_traits>
#include <vector>
#include <sys/resource.h>
#include <mutex>

#define NUM_ITER(_size, _blockSize)  (((_size)+(_blockSize)-1)/(_blockSize))

#define FOREACH_BLOCK(_start, _end, _size, _blockSize) \
    for(size_t _start=0,_end=std::min((size_t)_size,(size_t)_blockSize);_start<_size;_start=_end,_end=std::min(_start+(size_t)_blockSize,(size_t)_size))

// 遍历优先队列中的所有元素，遍历后原始优先队列元素清空。但是要注意这里并非一边遍历一边删除，所以在遍历过程中查看队列的size是不变的
#define PRIORITY_QUEUE_TRAVERSE_AND_DELETE(__q, __ele, __action) \
    do{                                                        \
        static_assert(is_priority_queue<std::remove_cvref_t<decltype(__q)>>::value, "Must be a std::priority_queue!"); \
        __PriorityQueue __pq(std::move(__q));       \
        auto &__c=__pq.getContainer();            \
        for(auto &__ele:__c){                       \
            {__action;}                            \
        }                                         \
    }while(0);

// 维度topk，x为待插入元素，k为队列长度限制。如果是大顶堆，那么久维护最小的k个；如果是小顶堆，就维护最大的k个
#define PRIORITY_QUEUE_MAINTAIN_TOP_K(__q, __x, __k) \
    do{                                            \
        static_assert(is_priority_queue<std::remove_cvref_t<decltype(__q)>>::value, "Must be a std::priority_queue!"); \
        if(__k==0){break;}                            \
        if ((__q).size()<(__k)){                       \
            (__q).emplace(__x);                                           \
        }else{                                     \
            typename std::remove_reference<decltype(__q)>::type::value_compare cmp;                                                      \
            if(cmp((__x),(__q).top())){              \
                (__q).pop();                       \
                (__q).emplace(__x);\
            }\
        }\
    }while(0);

#define CLEAR_PRIORITY_QUEUE(__q) \
    {                             \
        while(!(__q).empty()){    \
            (__q).pop();                          \
        }                              \
    }

template<typename T>
struct is_priority_queue : std::false_type {
};

template<typename T, typename Container, typename Compare>
struct is_priority_queue<std::priority_queue<T, Container, Compare>> : std::true_type {
};

template<typename _Tp, typename _Sequence = std::vector<_Tp>,
        typename _Compare  = std::less<typename _Sequence::value_type> >
class __PriorityQueue : public std::priority_queue<_Tp, _Sequence, _Compare> {
public:
    __PriorityQueue(std::priority_queue<_Tp, _Sequence, _Compare> &&_q) : std::priority_queue<_Tp, _Sequence, _Compare>(
            std::move(_q)) {
    }

    _Sequence &getContainer() {
        return std::priority_queue<_Tp, _Sequence, _Compare>::c;
    }
};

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

std::string getUniqueTmpFile(const std::string &path);

uint32_t alignToPowerOfTwo(uint32_t x);

class VisitedTable {
public:
    VisitedTable(int n) : data(n, 0) {}

    VisitedTable(const VisitedTable &v) {
        data.reserve(v.data.size());
        data.assign(v.data.begin(), v.data.end());
        modified = v.modified;
        flag = v.flag;
    }

    inline void set(int x) {
        data[x] = flag;
        modified = true;
    }

    inline bool isSet(int x) const {
        return data[x] == flag;
    }

    inline bool checkAndSet(int x){
        if(data[x]==flag){
            return true;
        }else{
            data[x]=flag;
            return false;
        }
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
    inline void forceReset(){
        flag = 1;
        std::fill(data.begin(), data.end(), 0);
        modified = false;
    }

    int getN() const {
        return data.size();
    }

protected:
    bool modified = false;
    uint8_t flag = 1;
    std::vector<uint8_t> data;
};

class PhysicalMemoryMonitor {
public:
    // 限制单位mb
    PhysicalMemoryMonitor(int memConstraint) : memConstraint(memConstraint), memStart(_checkMem()) {
    }

    // 单位mb
    int checkRemainingMem() {
        return memConstraint - (_checkMem() - memStart);
    }

protected:
    int memConstraint;
    int memStart;

    // 单位mb
    size_t _checkMem() {
        struct rusage usage;
        getrusage(RUSAGE_SELF, &usage);
        return usage.ru_maxrss / 1024;
    }
};

#endif //BI_INDEX_COMMON_UTILS_H
