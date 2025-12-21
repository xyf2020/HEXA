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
#include <optional>
#include <type_traits>
#include <numeric>
#include <vector>
#include <sys/resource.h>
#include <mutex>
#include <numa.h>
#include <boost/lockfree/queue.hpp>
#include <boost/lockfree/spsc_queue.hpp>
#include <boost/thread/sync_bounded_queue.hpp>
#include <malloc.h>

#ifdef  _DEBUG
#define COLOR_WARNING "\033[33m"
#define COLOR_RESET "\033[0m"
#define WARNING(msg) std::cerr<<COLOR_WARNING <<"[WARNING]: "<<msg<<COLOR_RESET<<std::endl;
#else
#define WARNING(msg) (void(0))
#endif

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
        }                                                        \
        __c.clear();                                             \
        __q = std::move(static_cast<decltype(__q)>(__pq));       \
    assert(__q.size()==0);                                                    \
    }while(0);

#define PRIORITY_QUEUE_REVERSED_TRAVERSE_AND_DELETE(__q, __ele, __action) \
    do{                                                        \
        static_assert(is_priority_queue<std::remove_cvref_t<decltype(__q)>>::value, "Must be a std::priority_queue!"); \
        __PriorityQueue __pq(std::move(__q));       \
        auto &__c=__pq.getContainer();            \
        for(auto __it=__c.rbegin();__it!=__c.rend();++__it){              \
            auto &__ele = *(__it);                                                              \
            {__action;}                            \
        }                                                        \
        __c.clear();                                             \
        __q = std::move(static_cast<decltype(__q)>(__pq));       \
    assert(__q.size()==0);                                                    \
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
    do{                             \
        static_assert(is_priority_queue<std::remove_cvref_t<decltype(__q)>>::value, "Must be a std::priority_queue!"); \
        if(!__q.empty()){                          \
        __PriorityQueue __pq(std::move(__q));                                                                          \
        __pq.getContainer().clear();\
        __q=std::move(__pq);      \
        assert(__pq.empty());     \
        }\
    }while(0)

#define PRIORITY_QUEUE_RESERVE(__q, __n) \
    do{                                  \
       static_assert(is_priority_queue<std::remove_cvref_t<decltype(__q)>>::value, "Must be a std::priority_queue!"); \
       __PriorityQueue __pq(std::move(__q));                                                                          \
       auto &c = __pq.getContainer();    \
       if(c.capacity()<__n){               \
            c.reserve(__n);                                  \
       }                                 \
        __q = std::move(__pq);                                     \
    }while(0)
#define PRIORITY_QUEUE_GET_CONTENT_AND_DELETE(__q, __vec) \
    do{                                                   \
        static_assert(is_priority_queue<std::remove_cvref_t<decltype(__q)>>::value, "Must be a std::priority_queue!"); \
        static_assert(std::is_same_v<std::remove_reference_t<decltype(__q)>::container_type, decltype(__vec)>);                                                 \
       __PriorityQueue __pq(std::move(__q));              \
       if(__vec.capacity()){__vec.clear();__q = std::move(__vec);}                                                   \
       __vec = std::move(__pq.getContainer());\
    }while(0);


struct PairFirstLessCmp { // 根据pair的第一个元素的大顶堆
    template<typename T1, typename T2>
    bool operator()(const std::pair<T1, T2> &x, const std::pair<T1, T2> &y) {
        return x.first < y.first;
    }
};

struct PairFirstGreaterCmp { // 根据pair的第一个元素的小顶堆
    template<typename T1, typename T2>
    bool operator()(const std::pair<T1, T2> &x, const std::pair<T1, T2> &y) {
        return x.first > y.first;
    }
};

uint32_t getNCPUs() noexcept;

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
    VisitedTable(unsigned n) : n(n) {}

    VisitedTable(const VisitedTable &v) : n(v.n) {}

    virtual inline void set(unsigned x) = 0;

    virtual inline bool isSet(unsigned x) const = 0;

    virtual inline bool checkAndSet(unsigned x) = 0;

    virtual inline void reset() = 0;

    virtual inline void forceReset() = 0;

    inline int getN() const {
        return n;
    }

protected:
    unsigned n;
};

class VisitedTableUM : public VisitedTable {
public:
    VisitedTableUM(unsigned n) : VisitedTable(n), data(n, 0) {}

    VisitedTableUM(const VisitedTableUM &v) : VisitedTable(v) {
        data.assign(v.data.begin(), v.data.end());
        assert(data.size() == v.data.size());
        flag = v.flag;
    }

    inline void set(unsigned x) override {
        data[x] = flag;
    }

    inline bool isSet(unsigned x) const override {
        return data[x] == flag;
    }

    inline bool checkAndSet(unsigned x) override {
        if (data[x] == flag) {
            return true;
        } else {
            data[x] = flag;
            return false;
        }
    }

    inline void reset() override {
        if (flag == std::numeric_limits<uint8_t>::max()) {
            flag = 1;
            std::fill(data.begin(), data.end(), 0);
        } else {
            ++flag;
        }

    }

    inline void forceReset() override {
        flag = 1;
        std::fill(data.begin(), data.end(), 0);
    }

protected:
    uint8_t flag = 1;
    std::vector<uint8_t> data;
};

class VisitedTableNUM : public VisitedTable {
    static constexpr bool USE_HASH_CACHE = false;
    static constexpr unsigned CACHE_BIT = 11;
    static constexpr unsigned CACHE_MASK = (1 << CACHE_BIT) - 1;
public:
    VisitedTableNUM(unsigned n, int socket) : VisitedTable(n), socket(socket) {
        assert(numa_available() >= 0);
        assert(socket <= numa_max_node());
        data = (uint8_t *) numa_alloc_onnode(n, socket);
        memset(data, 0, n);
        if constexpr (USE_HASH_CACHE) {
            cache = (unsigned *) numa_alloc_onnode((1 << CACHE_BIT) * 4, socket);
            memset(cache, 0, (1 << CACHE_BIT) * 4);
        }
    }

    VisitedTableNUM(const VisitedTableNUM &v) : VisitedTable(v), socket(v.socket) {
        data = (uint8_t *) numa_alloc_onnode(n, socket);
        memcpy(data, v.data, n);
        if constexpr (USE_HASH_CACHE) {
            cache = (unsigned *) numa_alloc_onnode((1 << CACHE_BIT) * 4, socket);
            memcpy(cache, v.cache, (1 << CACHE_BIT) * 4);
        }
    }

    ~VisitedTableNUM() {
        numa_free(data, n);
        if constexpr (USE_HASH_CACHE) {
            numa_free(cache, (1 << CACHE_BIT) * 4);
        }
    }

    inline void set(unsigned x) override {
        data[x] = flag;
//        if constexpr (USE_HASH_CACHE) {
//            if (!(cache[x & CACHE_MASK] & (1 << 31))) {
//                cache[x & CACHE_MASK] = x | (1 << 31);
//            } else if (!(cache[(x + 1) & CACHE_MASK] & (1 << 31))) {
//                cache[(x + 1) & CACHE_MASK] = x | (1 << 31);
//            }
//        }
    }

    inline bool isSet(unsigned x) const override {
        if constexpr (USE_HASH_CACHE) {
            if (cache[x & CACHE_MASK] == (x | (1 << 31)) || cache[(x + 1) & CACHE_MASK] == (x | (1 << 31))) {
                return true;
            }
        }
        return data[x] == flag;
    }

    inline bool checkAndSet(unsigned x) override {
        if constexpr (USE_HASH_CACHE) {
            if (cache[x & CACHE_MASK] == (x | (1 << 31)) || cache[(x + 1) & CACHE_MASK] == (x | (1 << 31))) {
                return true;
            }
        }
        if (data[x] == flag) {
            return true;
        } else {
            if constexpr (USE_HASH_CACHE) {
                if (!(cache[x & CACHE_MASK] & (1 << 31))) {
                    cache[x & CACHE_MASK] = x | (1 << 31);
                } else if (!(cache[(x + 1) & CACHE_MASK] & (1 << 31))) {
                    cache[(x + 1) & CACHE_MASK] = x | (1 << 31);
                }else{
                    data[x] = flag;
                }
            }else{
                data[x] = flag;
            }
            return false;
        }
    }

    inline void reset() override {
        {
            if (flag == std::numeric_limits<uint8_t>::max()) {
                flag = 1;
                memset(data, 0, n);
            } else {
                ++flag;
            }
            if constexpr (USE_HASH_CACHE) {
                memset(cache, 0, (1 << CACHE_BIT) * 4);
            }
        }
    }

    inline void forceReset() override {
        flag = 1;
        memset(data, 0, n);
        if constexpr (USE_HASH_CACHE) {
            memset(cache, 0, (1 << CACHE_BIT) * 4);
        }
    }

    inline void prefetch(unsigned x) const {
        __builtin_prefetch(data + x, 1, 3);
    }

protected:
    uint8_t flag = 1;
    int socket;
    uint8_t *data;
    unsigned *cache = nullptr;
};

class VisitedTablePool;

template<typename CleanFunc>
class VisitedTableWrapper : public VisitedTable {
public:
    friend class VisitedTablePool;

protected:
    VisitedTableWrapper(VisitedTable *table, VisitedTablePool *pool, CleanFunc cleanFunc) : VisitedTable(table->getN()),
                                                                                            table(table),
                                                                                            cleanFunc(cleanFunc),
                                                                                            pool(pool) {}

public:
    VisitedTableWrapper(const VisitedTableWrapper &) = delete;

    VisitedTableWrapper(VisitedTableWrapper &&) = delete;

    ~VisitedTableWrapper() {
        if (cleanFunc) {
            cleanFunc(table, pool);
        }
    }

    inline void set(unsigned x) override {
        table->set(x);
    }

    inline bool isSet(unsigned x) const override {
        return table->isSet(x);
    }

    inline bool checkAndSet(unsigned x) override {
        return table->checkAndSet(x);
    }

    inline void reset() override {
        table->reset();
    }

    inline void forceReset() override {
        table->forceReset();
    }

    inline int getN() const {
        return table->getN();
    }

protected:
    VisitedTable *table;
    VisitedTablePool *pool;
    CleanFunc cleanFunc;
};

// 策略是每个numa节点尽可能均分
// 要求线程安全!
class VisitedTablePool {
public:
    VisitedTablePool(int nTable, int nItem) : nTable(nTable), nItem(nItem) {
        assert(nTable > 0);
        assert(nItem > 0);
    }

    VisitedTablePool(const VisitedTablePool &) = delete;

    VisitedTablePool(VisitedTablePool &&) = delete;

    // 返回空表示现在没有空闲
    virtual VisitedTable *getNoWait() = 0;

    virtual void release(VisitedTable *) = 0;

    virtual void forceResetAll() = 0;

    // 好处是无需手动释放
    VisitedTableWrapper<std::function<void(VisitedTable *, VisitedTablePool *)>> getWrapperNoWait() {
        auto table = getNoWait();
        if (table) {
            return {table, this, [](VisitedTable *t, VisitedTablePool *pool) {
                pool->release(t);
            }};
        } else {
            throw std::runtime_error("No free visited table!");
        }
    }

protected:
    int nTable;
    int nItem;
};

// 统一内存
class VisitedTablePoolUM : public VisitedTablePool {
public:
    VisitedTablePoolUM(int nTable, int nItem) : VisitedTablePool(nTable, nItem), freeQueue(nTable),
                                                tables(nTable, nItem) {
        for (int i = 0; i < nTable; ++i) {
            freeQueue.push(i);
        }
    }

    VisitedTablePoolUM(const VisitedTablePoolUM &) = delete;

    VisitedTablePoolUM(VisitedTablePoolUM &&) = delete;

    VisitedTable *getNoWait() override {
        int id;
        if (freeQueue.pop(id)) {// 成功
            return tables.data() + id;
        } else {
            return nullptr;
        }
    }

    void release(VisitedTable *table) override {
        int id = dynamic_cast<VisitedTableUM *>(table) - tables.data();
        assert(id < nTable);
        bool r = freeQueue.push(id);
        assert(r);
    }

    void forceResetAll() override {
        for (auto &x: tables) {
            x.forceReset();
        }
    }

protected:
    std::vector<VisitedTableUM> tables; // nTable
    boost::lockfree::queue<int> freeQueue;
};

// 非统一内存 numa
class VisitedTablePoolNUM : public VisitedTablePool {
public:
    VisitedTablePoolNUM(int nTable, int nItem) : VisitedTablePool(nTable, nItem) {
        assert(numa_available() >= 0);
        nNuma = numa_max_node() + 1;
        tables.resize(nNuma);
        for (int i = 0; i < nTable; ++i) {
            int socket = i % nNuma;
            tables[socket].emplace_back(nItem, socket);
        }
        int socket = numa_node_of_cpu(sched_getcpu());
        for (int i = 0; i < nNuma; ++i) {
            if (numa_run_on_node(i)) {
                WARNING("failed to change numa node");
            }
            freeQueues.emplace_back(std::make_unique<boost::sync_bounded_queue<int>>(tables[i].size()));
            for (int j = 0; j < tables[i].size(); ++j) {
                bool r = freeQueues[i]->try_push(j);
                assert(r);
            }
        }
        numa_run_on_node(socket);
    }

    VisitedTablePoolNUM(const VisitedTablePoolNUM &) = delete;

    VisitedTablePoolNUM(VisitedTablePoolNUM &&) = delete;

    VisitedTable *getNoWait() override {
        int socket = numa_node_of_cpu(sched_getcpu());
        int id;
        if (freeQueues[socket]->try_pull(id)) {
            return tables[socket].data() + id;
        }
        for (int i = 0; i < nNuma; ++i) {
            if (freeQueues[i]->try_pull(id)) {
                return tables[i].data() + id;
            }
        }
        return nullptr;
    }

    void release(VisitedTable *table) override {
        for (int socket = 0; socket < nNuma; ++socket) {
            int id = dynamic_cast<VisitedTableNUM *>(table) - tables[socket].data();
            if (id >= 0 && id < tables[socket].size()) {
                bool r = freeQueues[socket]->try_push(id);
                assert(r);
                return;
            }
        }
        assert(false);
    }

    void forceResetAll() override {
        for (auto &x: tables) {
            for (auto &y: x) {
                y.forceReset();
            }
        }
    }

protected:
    int nNuma;
    std::vector<std::vector<VisitedTableNUM>> tables;
    std::vector<std::unique_ptr<boost::sync_bounded_queue<int>>> freeQueues;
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
//        struct rusage usage;
//        getrusage(RUSAGE_SELF, &usage);
//        return usage.ru_maxrss / 1024;
        struct mallinfo2 mi = mallinfo2();
        return (mi.uordblks + mi.hblkhd) / (1024 * 1024);
    }
};

template<typename T, typename... Args>
class NumaAwarePool {
public:
    static constexpr int maxN = 128;
    typedef T value_type;

    class Wrapper {
    public:

        Wrapper(T *obj, NumaAwarePool<T, Args...> &pool) : obj(obj), pool(pool) {
        }

        Wrapper() = delete;

        Wrapper(const Wrapper &) = delete;

        Wrapper(Wrapper &&other) {
            obj = other.obj;
            other.obj = nullptr;
        }

        ~Wrapper() {
            if (obj) {
                pool.release(obj);
            }
        }

        T *get() {
            return obj;
        }

    private:
        T *obj;
        NumaAwarePool<T, Args...> &pool;
    };

    // 第一个参数是一共构造多少个对象，后边传入对象构造函数的参数
    NumaAwarePool(int n, Args &&... args) {
        int socket = numa_node_of_cpu(sched_getcpu());
        assert(numa_available() >= 0);
        nNuma = numa_max_node() + 1;
        pools.resize(nNuma);
        assert(n % nNuma == 0);
        elePerNuma = n / nNuma;
        for (int s = 0; s < nNuma; ++s) {
            numa_run_on_node(s);
            pools[s] = (T *) numa_alloc_onnode(elePerNuma * sizeof(T), s);
            for (int i = 0; i < elePerNuma; ++i) {
                pools[s][i] = T(std::forward<Args>(args)...);
            }
        }
        numa_run_on_node(socket);
        freeObjs.resize(nNuma);
        for (int s = 0; s < nNuma; ++s) {
            freeObjs[s] = std::make_unique<boost::lockfree::queue<int>>(maxN);
            for (int i = 0; i < elePerNuma; ++i) {
                bool r = freeObjs[s]->push(i);
                assert(r);
            }
        }
    }

    NumaAwarePool(const NumaAwarePool &) = delete;

    NumaAwarePool(NumaAwarePool &&) = delete;

    ~NumaAwarePool() {
        for (int s = 0; s < nNuma; ++s) {
            if (pools[s]) {
                for (int i = 0; i < elePerNuma; ++i) {
                    pools[s][i].~T();  // 显式调用析构函数
                }
                numa_free(pools[s], elePerNuma * sizeof(T));
            }
        }
    }

    T *getNoWait() {
        int socket = numa_node_of_cpu(sched_getcpu());
        int id;
        if (freeObjs[socket]->pop(id)) {
            return pools[socket] + id;
        }
        for (int s = 0; s < nNuma; ++s) {
            if (freeObjs[s]->pop(id)) {
                return pools[s] + id;
            }
        }
        return nullptr;
    }

    Wrapper getWrapperNoWait() {
        auto obj = getNoWait();
        if (obj) {
            return {obj, *this};
        } else {
            throw std::runtime_error("No free object!");
        }
    }

    void release(T *obj) {
        for (int s = 0; s < nNuma; ++s) {
            int id = obj - pools[s];
            if (id >= 0 && id < elePerNuma) {
                bool r = freeObjs[s]->push(id);
                assert(r);
                return;
            }
        }
    }

    template<typename Func>
    void foreach(Func &&func) {
        for (int s = 0; s < nNuma; ++s) {
            auto &p = pools[s];
            for (int i = 0; i < elePerNuma; ++i) {
                std::forward<Func>(func)(p[i]);
            }
        }
    }

protected:
    int nNuma;
    int elePerNuma;
    std::vector<std::unique_ptr<boost::lockfree::queue<int>>> freeObjs;
    std::vector<T *> pools;
};

// 没有顺序保证，既不是fifo也不是lifo
// 如果总的资源数远大于CACHE_SIZE，可以开启激进优化，否则不要开启
template<typename T, int CACHE_SIZE = 256, bool AGGRESSIVE_OPTIMIZATION = false>
class ConcurrentContainer {
public:
    ConcurrentContainer() : cache(CACHE_SIZE) {
        data.reserve(CACHE_SIZE);
    }

    ConcurrentContainer(ConcurrentContainer &&other) : cache(CACHE_SIZE) {
        T t;
        while (!other.cache.empty()) {
            bool r = other.cache.pop(t);
            assert(r);
            if (!cache.push(t)) {
                assert(false);
            }
        }
        std::lock_guard lother(other.mutex);
        if (!other.data.empty()) {
            while (!other.data.empty()) {
                if (!cache.push(other.data.back())) {
                    break;
                }
                other.data.pop_back();
            }
            data.reserve(std::max((int) other.data.size(), CACHE_SIZE));
            data.insert(data.end(), other.data.begin(), other.data.end());
        }
    }

    void push(const T &x) {
        if (!cache.push(x)) {
            std::lock_guard<std::mutex> lock(mutex);
            data.push_back(x);
            if constexpr (AGGRESSIVE_OPTIMIZATION) {
                T t;
                if (cache.pop(t)) {
                    data.emplace_back(std::move(t));
                    if (cache.pop(t)) {
                        data.emplace_back(std::move(t));
                    }
                }
            }
        }
    }

    bool pop(T &ans) {
        if (!cache.pop(ans)) {
            std::lock_guard<std::mutex> lock(mutex);
            if (data.empty()) {
                return false;
            }
            ans = data.back();
            data.pop_back();
            if constexpr (AGGRESSIVE_OPTIMIZATION) {
                if (!data.empty()) {
                    if (cache.push(data.back())) {
                        data.pop_back();
                    }
                }
            }
        }
        return true;
    }

protected:
    boost::lockfree::queue<T> cache;
    std::vector<T> data;
    std::mutex mutex;
};

// distbook按照512字节对齐
template<int N_WAY = 2>
class DistTablePool {
public:
    DistTablePool(int n, int bytePerVec) : n(n), bytePerVec(bytePerVec) {
        sizePerTable = sizeof(float) * bytePerVec * 256;
        assert(numa_available() >= 0);
        nNuma = numa_max_node() + 1;
        assert(n % nNuma == 0);
        data.reserve(nNuma);
        elePerSocket = (size_t) n / nNuma * bytePerVec * 256;
        for (int s = 0; s < nNuma; ++s) {
            rawData.emplace_back(numa_alloc_onnode(sizeof(float) * elePerSocket + 512, s));
            data.emplace_back((float *) ((uintptr_t(rawData.back()) + 511) & ~511));
            assert(data.back());
            for (int i = 0; i < N_WAY; ++i) {
                ptrs.emplace_back();
            }
            for (int i = 0; i < n / nNuma; ++i) {
                auto ptr = data[s] + (size_t) i * (bytePerVec * 256);
                int way = i % N_WAY + s * N_WAY;
                ptrs[way].push(ptr);
            }
        }
    }

    DistTablePool(const DistTablePool &) = delete;

    DistTablePool(DistTablePool &&) = delete;

    ~DistTablePool() {
        for (int s = 0; s < nNuma; ++s) {
            if (rawData[s]) {
                numa_free(rawData[s], (size_t) n / nNuma * sizePerTable + 512);
                rawData[s] = nullptr;
                data[s] = nullptr;
            }
        }
    }

    float *getNoWait() {
        int cpu = sched_getcpu();
        int socket = numa_node_of_cpu(cpu);
        int way = (cpu / nNuma) % N_WAY;
        way += socket * N_WAY;
        float *ans;
        if (ptrs[way].pop(ans)) {
            return ans;
        }
        for (int i = socket * N_WAY; i < socket * N_WAY + N_WAY; ++i) {
            if (i != way && ptrs[i].pop(ans)) {
                return ans;
            }
        }
        for (int i = 0; i < ptrs.size(); ++i) {
            if (ptrs[i].pop(ans)) {
                return ans;
            }
        }
        return nullptr;
    }

    bool release(float *p) {
        int socket;
        int cpu = sched_getcpu();
        for (socket = 0; socket < nNuma; ++socket) {
            if (p >= data[socket] && p < data[socket] + elePerSocket) {
                int way = (cpu / nNuma) % N_WAY;
                ptrs[socket * N_WAY + way].push(p);
                return true;
            }
        }
        return false;
    }

protected:
    int nNuma;
    int n;
    int bytePerVec;
    int sizePerTable;
    size_t elePerSocket;
    std::vector<float *> data;
    std::vector<void *> rawData;
    std::vector<ConcurrentContainer<float *>> ptrs;//(nNuma,N_WAY)
};

// todo 元素T的构造函数发生异常时，因为没有捕获，会导致id没有被添加会freeId，进而导致id丢失
template<typename T, int CAPACITY = 256, int ALIGNAS = 64> requires std::move_constructible<T>
class NontrivialConcurrentQueue {
public:
    NontrivialConcurrentQueue() : usedId(CAPACITY), freeId(CAPACITY) {
        data = (T *) std::aligned_alloc(ALIGNAS, sizeof(T) * CAPACITY);
        assert(data);
        for (int i = 0; i < CAPACITY; ++i) {
            if (!freeId.push(i)) {
                assert(false);
            }
        }
    }

    NontrivialConcurrentQueue(const NontrivialConcurrentQueue &) = delete;

    NontrivialConcurrentQueue(NontrivialConcurrentQueue &&) = delete;

    ~NontrivialConcurrentQueue() {
        if (data) {
            while (!usedId.empty()) {
                int id;
                if (!usedId.pop(id)) { assert(false); }
                data[id].~T();
            }
            std::free(data);
            data = 0;
        }
    }

    bool push(const T &x) requires std::copy_constructible<T> {
        int id;
        if (!freeId.pop(id)) { return false; }
        new(&data[id]) T(x);
        if (!usedId.push(id)) { assert(false); }
        return true;
    }

    bool push(T &&x) {
        int id;
        if (!freeId.pop(id)) {
            return false;
        }
        new(&data[id]) T(std::move(x));
        if (!usedId.push(id)) { assert(false); }
        return true;
    }

    bool pop(T &x) {
        int id;
        if (!usedId.pop(id)) { return false; }
        x = std::move(data[id]);
        data[id].~T();
        if (!freeId.push(id)) { assert(false); }
        return true;
    }

    [[nodiscard]] bool empty() const {
        return usedId.empty();
    }

protected:
    T *data = 0;
    boost::lockfree::queue<int> usedId;
    boost::lockfree::queue<int> freeId;
};

// todo 构造如果发生异常，会造成数据丢失
template<typename T, int CAPACITY = 256, int ALIGNAS = 64> requires std::move_constructible<T> && (CAPACITY > 0)
class NontrivialSPSCQueue {
public:
    NontrivialSPSCQueue() : usedId(CAPACITY), freeId(CAPACITY) {
        data = (T *) std::aligned_alloc(ALIGNAS, sizeof(T) * CAPACITY);
        assert(data);
        for (int i = 0; i < CAPACITY; ++i) {
            if (!freeId.push(i)) {
                assert(false);
            }
        }
    }

    ~NontrivialSPSCQueue() {
        if (data) {
            while (!usedId.empty()) {
                int id;
                if (!usedId.pop(id)) { assert(false); }
                data[id].~T();
            }
            std::free(data);
            data = 0;
        }
    }

    bool push(T &&x) {
        int id;
        if (!freeId.pop(id)) { return false; }
        new(&data[id]) T(std::move(x));
        if (!usedId.push(id)) { assert(false); }
        return true;
    }

    bool push(const T &x) requires std::copy_constructible<T> {
        int id;
        if (!freeId.pop(id)) { return false; }
        new(&data[id]) T(x);
        if (!usedId.push(id)) { assert(false); }
        return true;
    }

    bool pop(T &x) {
        int id;
        if (!usedId.pop(id)) { return false; }
        x = std::move(data[id]);
        data[id].~T();
        if (!freeId.push(id)) { assert(false); }
        return true;
    }

    int getSizeFromConsumer() {
        return usedId.read_available();
    }

    int getSizeFromProducer() {
        return CAPACITY - usedId.write_available();
    }


protected:
    T *data = 0;
    boost::lockfree::spsc_queue<int> freeId;
    boost::lockfree::spsc_queue<int> usedId;
};

inline size_t getProcessPeakRSS() {
    struct rusage rusage;
    getrusage(RUSAGE_SELF, &rusage);
    return (size_t) rusage.ru_maxrss / 1024L;
}

inline size_t getCurrentRSS() {
    long rss = 0L;
    FILE *fp = NULL;
    if ((fp = fopen("/proc/self/statm", "r")) == NULL)
        return (size_t) 0L;      /* Can't open? */
    if (fscanf(fp, "%*s%ld", &rss) != 1) {
        fclose(fp);
        return (size_t) 0L;      /* Can't read? */
    }
    fclose(fp);
    return (size_t) (rss * (size_t) sysconf(_SC_PAGESIZE)) / 1024 / 1024L;
}

// last recent use
template<bool threadSafe = true>
class LRUIndex {
public:
    LRUIndex(int n) : n(n), nodes(n + 2), inCache(n, false), cnt(0) {
        assert(n > 0);
        nodes[n] = {-1, n + 1};// tail
        nodes[n + 1] = {n, -1};
    }

    inline void resize(int n) {
        assert(cnt == 0);
        assert(n > 0);
        this->n = n;
        nodes.resize(n + 2);
        nodes[n] = {-1, n + 1};// tail
        nodes[n + 1] = {n, -1};
        inCache.resize(n);
    }

    inline void push_back(int x) {
        assert(x >= 0 && x < n);
        if constexpr (threadSafe) {
            mtx.lock();
        }
        if (inCache[x]) {
            auto &t = nodes[x];
            nodes[t.next].prev = t.prev;
            nodes[t.prev].next = t.next;
        } else {
            inCache[x] = true;
            ++cnt;
        }
        // 从 tail一侧插入
        auto &tail = nodes[n];
        nodes[x].prev = n;
        nodes[x].next = tail.next;
        nodes[tail.next].prev = x;
        tail.next = x;
        if constexpr (!threadSafe) {
            mtx.unlock();
        }
    }

    inline bool pop_front(int &ans) {
        auto &head = nodes[n + 1];
        if constexpr (threadSafe) {
            mtx.lock();
        }
        if (head.prev == n) {
            if constexpr (!threadSafe) {
                mtx.unlock();
            }
            return false;
        }
        ans = head.prev;
        inCache[ans] = false;
        --cnt;
        head.prev = nodes[ans].prev;
        nodes[head.prev].next = n + 1;
        if constexpr (!threadSafe) {
            mtx.unlock();
        }
        return true;
    }

    // pop指定的一个元素
    inline bool pop(int x) {
        assert(0 <= x && x < n);
        if constexpr (threadSafe) {
            mtx.lock();
        }
        if (!inCache[x]) {
            if constexpr (!threadSafe) {
                mtx.unlock();
            }
            return false;
        }
        inCache[x] = false;
        --cnt;
        auto &t = nodes[x];
        nodes[t.prev].next = t.next;
        nodes[t.next].prev = t.prev;
        if constexpr (!threadSafe) {
            mtx.unlock();
        }
        return true;
    }

    [[nodiscard]] inline bool check(int x) const {
        return inCache[x];
    }

    [[nodiscard]] inline int size() const {
        return cnt;
    }

    [[nodiscard]] inline int getN() const {
        return n;
    }


protected:
    int n;
    int cnt;
    struct Node {
        int prev;
        int next;
    };
    std::vector<bool> inCache;
    std::vector<Node> nodes; // 位置n是tail，位置n+1是head
private:
    struct DynamicMutex {
        void lock() {}    // 空实现
        void unlock() {}  // 空实现
    };

    typename std::conditional<threadSafe, std::mutex, struct DynamicMutex>::type mtx;

};

template<typename T>
class LRUContainer {
public:
    LRUContainer(int n) : lruIndex(n) {
        data = (T *) aligned_alloc(sizeof(T), sizeof(T) * n);
        assert(data);
    }

    ~LRUContainer() {
        if (data) {
            free(data);
        }
    }

    void resize(int n) {
        if (n != lruIndex.getN()) {
            lruIndex.resize(n);
            if (data) {
                free(data);
            }
            data = (T *) aligned_alloc(sizeof(T), sizeof(T) * n);
            assert(data);
        }
    }

    void push_back(int key, const T &val) {
        assert(key >= 0 && key < lruIndex.getN());
        std::lock_guard l(mtx);
        lruIndex.push_back(key);
        data[key] = val;
    }

    void push_back(int key, T &&val) {
        assert(key >= 0 && key < lruIndex.getN());
        std::lock_guard l(mtx);
        lruIndex.push_back(key);
        data[key] = std::move(val);
    }

    template<typename... Args>
    void emplace_back(int key, Args &... args) {
        assert(key >= 0 && key < lruIndex.getN());
        std::lock_guard l(mtx);
        lruIndex.push_back(key);
        new(&data[key]) T(args...);
    }

    bool pop_front(int &key, T &val) {
        std::lock_guard l(mtx);
        if (!lruIndex.pop_front(key)) {
            return false;
        }
        val = std::move(data[key]);
        data[key].~T();
        return true;
    }

    bool pop(int key, T &val) {
        std::lock_guard l(mtx);
        if (!lruIndex.pop(key)) {
            return false;
        }
        val = std::move(data[key]);
        data[key].~T();
        return true;
    }

    [[nodiscard]] bool check(int key) const {
        return lruIndex.check(key);
    }

protected:
    T *data = nullptr;
    std::mutex mtx;
    LRUIndex<false> lruIndex;
};

template<typename _Tp, typename _Sequence = std::vector<_Tp>,
        typename _Compare  = std::less<typename _Sequence::value_type> >
class updatable_priority_queue : public std::priority_queue<_Tp, _Sequence, _Compare> {
protected:
//    using comp = std::priority_queue<_Tp, _Sequence, _Compare>::comp;
public:
    using std::priority_queue<_Tp, _Sequence, _Compare>::comp;
    using value_type = std::priority_queue<_Tp, _Sequence, _Compare>::value_type;
    using container_type = std::priority_queue<_Tp, _Sequence, _Compare>::container_type;

    const container_type &getContainer() const {
        return this->c;
    }

    container_type &_getContainer() {
        return this->c;
    }

    void reserve(uint32_t x) {
        if constexpr (std::is_same_v<_Sequence, std::vector<_Tp>>) {
            if (this->c.size() < x) {
                this->c.reserve(x);
            }
        }
    }

    template<typename _other_sequence, typename _other_compare>
    void assign(const std::priority_queue<_Tp, _other_sequence, _other_compare> &other) {
        auto &uOther = (const updatable_priority_queue<_Tp, _other_sequence, _other_compare> &) other; // todo unsafe
        assert(this->c.empty());
        this->c.assign(uOther.getContainer().begin(), uOther.getContainer().end());
        std::make_heap(this->c.begin(), this->c.end(), this->comp);
    }

    template<typename _other_sequence, typename _other_compare>
    void assign(const updatable_priority_queue<_Tp, _other_sequence, _other_compare> &other) {
        assert(this->c.empty());
        this->c.assign(other.getContainer().begin(), other.getContainer().end());
        std::make_heap(this->c.begin(), this->c.end(), this->comp);
    }

    // 删除尾部元素，如果是大顶堆就删除最小的，如果是小顶堆就删除最大的。删除元素个数由threshold决定。注意这并不绝对，无法保证删除干净
    void deleteTail(const value_type &threshold) {
        auto &c = this->c;
        while (!c.empty() && this->comp(c.back(), threshold)) {
            c.pop_back();
        }
    }

    //  作用是，如果是大顶堆，就通过更新让元素逐渐变小；小顶堆元素变大
    void update(const value_type &_x, int k) {
        if (k <= 0) {
            return;
        }
        if (this->c.size() < k) {
            this->push(_x);
        } else if (this->comp(_x, this->c[0])) {
            int i = 0;
            k = this->size();
            while (i < k) {
                int child = 2 * i + 1;
                if (child + 1 < k && this->comp(this->c[child], this->c[child + 1])) {
                    ++child;
                }
                if (child < k && this->comp(_x, this->c[child])) {
                    this->c[i] = std::move(this->c[child]);
                    i = child;
                    continue;
                }
                this->c[i] = std::move(_x);
                break;
            }
        }
    }

    void update(value_type &&_x, int k) {
        if (k <= 0) {
            return;
        }
        if (this->c.size() < k) {
            this->push(_x);
        } else if (this->comp(_x, this->c[0])) {
            int i = 0;
            k = this->size();
            while (i < k) {
                int child = 2 * i + 1;
                if (child + 1 < k && this->comp(this->c[child], this->c[child + 1])) {
                    ++child;
                }
                if (child < k && this->comp(_x, this->c[child])) {
                    this->c[i] = std::move(this->c[child]);
                    i = child;
                    continue;
                }
                this->c[i] = std::move(_x);
                break;
            }
        }
    }
};

// 按照第一个数组的值升序排列，并同步交换其余元素
template<typename T, typename... Args>
void sortWithOthers(unsigned n, T *first, Args *... rest) {
    unsigned *indices = (unsigned *) malloc(n * sizeof(unsigned));
    if (!indices) {
        throw std::bad_alloc();
    }
    size_t max_size = sizeof(T);  // 基准数组元素大小
    size_t max_align = alignof(T);  // 基准数组元素对齐要求
    // 折叠表达式计算其他数组的最大尺寸和对齐（C++17）
    ((max_size = std::max(max_size, sizeof(Args))), ...);
    ((max_align = std::max(max_align, alignof(Args))), ...);
    size_t buffer_size = max_size * n;
    void *buffer = std::aligned_alloc(max_align, buffer_size);
    if (!buffer) {
        free(indices);
        throw std::bad_alloc();  // 分配失败
    }
    std::iota(indices, indices + n, 0);
    std::sort(indices, indices + n, [&first](auto x, auto y) {
        return first[x] < first[y];
    });
    auto rearrange = [&](auto *arr) {
        using ElemType = std::decay_t<decltype(*arr)>;
        // 将共享缓冲区转换为当前元素类型的指针（类型安全，因已保证对齐）
        ElemType *temp = static_cast<ElemType *>(buffer);
        // 先按索引将数据存入临时缓冲区
        for (int i = 0; i < n; ++i) {
            temp[i] = arr[indices[i]];
        }
        memcpy(arr, temp, n * sizeof(ElemType));
    };
    rearrange(first);
    (rearrange(rest), ...);

    std::free(buffer);
    free(indices);
}

#endif //BI_INDEX_COMMON_UTILS_H
