//
// Created by xuyifei on 25-5-9.
//

#ifndef BI_INDEX_ABSTRACT_VECTOR_READER_H
#define BI_INDEX_ABSTRACT_VECTOR_READER_H

#include <cstdint>
#include <liburing.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <string.h>
#include <mutex>
#include <cassert>
#include<vector>
#include <thread>
#include <list>
#include <string>
#include <unordered_map>
#include "logger.h"
#include "defaults.h"

#define URING_QUEUE_DEPTH 4

using std::vector, std::list, std::unordered_map;

template<typename T>
class FileVectorReader {
public:
    FileVectorReader(const std::string &filename) : rings(MAX_NUM_THREAD), filename(filename), batch(-1) ,batchRings(MAX_NUM_THREAD){
        fd = open(filename.c_str(), O_RDONLY);
        if (fd == -1) {
            biindex::cerr << "error when open file: " << filename<<": " <<strerror(errno)<< std::endl;
            std::terminate();
        }
        fileSize = lseek(fd, 0, SEEK_END);
        lseek(fd, 0, SEEK_SET);
        uint32_t l[2];
        int t = read(fd, l, sizeof(int) * 2);
        if (t != 8) {
            biindex::cerr << "error when reading file: " << filename << std::endl;
            std::terminate();
        }
        n = l[0];
        dim = l[1];
        for (int i = 0; i < MAX_NUM_THREAD; ++i) {
            freeRing.emplace_back(i);
        }
    }

    ~FileVectorReader() {
        for (auto it: ringIndices) {
            io_uring_queue_exit(&(rings[it.second]));
        }
        close(fd);
    }

    // 获取到的ctx取值就是0到batch-1
    bool batchRegister(int batch) {
        assert(batch > 0);
        assert(batch<=MAX_NUM_THREAD);
        assert(this->batch == -1);
        this->batch=batch;
        for (int i = 0; i < batch; ++i) {
            if (io_uring_queue_init(URING_QUEUE_DEPTH, &(batchRings[i]), 0)) {
                for (int j = 0; j < i; ++j) {
                    io_uring_queue_exit(&(batchRings[j]));
                }
                batch = -1;
                batchRings.clear();
                return false;
            }
        }
        return true;
    }

    void batchDeregister() {
        assert(batch > 0);
        for (int j = 0; j < batch; ++j) {
            io_uring_queue_exit(&(batchRings[j]));
        }
        batch = -1;
    };

    // return the ctx -1 for failed
    int registerThread() {
        auto threadId = std::this_thread::get_id();
        std::unique_lock lock(mtx);
        auto it = ringIndices.find(threadId);
        if (it != ringIndices.end()) {
            return it->second;
        }
        if (freeRing.empty()) {
            return -1;
        }
        int ctx = freeRing.front();
        freeRing.pop_front();
        ringIndices.insert(std::make_pair(threadId, ctx));
        io_uring_queue_init(URING_QUEUE_DEPTH, &(rings[ctx]), 0); // flag?
        return -1-ctx;
    }

    void deregisterThread() {
        auto threadId = std::this_thread::get_id();
        std::unique_lock lock(mtx);
        auto it = ringIndices.find(threadId);
        if (it == ringIndices.end()) {
            return;
        }
        int ctx = it->second;
        io_uring_queue_exit(&(rings[ctx]));
        freeRing.emplace_back(ctx);
        ringIndices.erase(it);
    }

    void readVectors(int ctx, const vector<uint32_t> &indices, T *data) {
        readVectors(ctx, indices.size(), indices.data(), data);
    }

    void readVectors(int ctx, uint32_t n, const uint32_t *indices, T *data) {
        decltype(&(rings[0])) pring;
        if(ctx<=-1){
            ctx = -1-ctx;
            pring = &(rings[ctx]);
        }else if(ctx<batch){
            pring = &(batchRings[ctx]);
        }else{
            assert(false && "wrong ctx");
        }
        struct io_uring_sqe *sqe;
        struct io_uring_cqe *cqe;
        int start = 0, complete = 0, expect = n;
        int unsubmit = 0;
        size_t vecSize = dim * sizeof(T);
        while (start < expect) {
            sqe = io_uring_get_sqe(pring);
            if (sqe) {
                io_uring_prep_read(sqe, fd, data + (size_t) dim * start, vecSize,
                                   metaOffset + vecSize * indices[start]);
                unsubmit++;
                ++start;
                if (io_uring_peek_cqe(pring, &cqe) == 0) {
                    io_uring_cqe_seen(pring, cqe);
                    ++complete;
                }
            } else if (unsubmit) {
                io_uring_submit(pring);
                unsubmit = 0;
            } else {
                int ret = io_uring_wait_cqe(pring, &cqe);
                if (ret < 0) {
                    biindex::cerr << "error here" << std::endl;
                    std::terminate();
                }
                ++complete;
                io_uring_cqe_seen(pring, cqe);
            }
        }
        if (unsubmit) {
            io_uring_submit(pring);
            unsubmit = 0;
        }
        while (complete < expect) {
            io_uring_wait_cqe(pring, &cqe);
            io_uring_cqe_seen(pring, cqe);
            ++complete;
        }
    }

    // indices 为原始向量的索引
//     offset为要读取的子向量的起始位置在vector中的偏移量，偏移的元素个数，非字节数
// len为子向量的长度，元素个数
// data 长度: n*len
    void readSubVectors(int ctx, uint32_t n, const uint32_t *indices, int offset, int len, T *data) {
        decltype(&(rings[0])) pring;
        if(ctx<=-1){
            ctx = -1-ctx;
            pring = &(rings[ctx]);
        }else if(ctx<batch){
            pring = &(batchRings[ctx]);
        }else{
            assert(false && "wrong ctx");
        }
        struct io_uring_sqe *sqe;
        struct io_uring_cqe *cqe;
        int start = 0, complete = 0, expect = n;
        int unsubmit = 0;
        size_t subVecSize = len * sizeof(T);
        size_t vecSize = dim * sizeof(T);
        size_t offsetSize = offset * sizeof(T);
        while (start < expect) {
            sqe = io_uring_get_sqe(pring);
            if (sqe) {
                io_uring_prep_read(sqe, fd, data + (size_t) len * start, subVecSize,
                                   metaOffset + vecSize * indices[start] + offsetSize);
                unsubmit++;
                ++start;
                if (io_uring_peek_cqe(pring, &cqe) == 0) {
                    io_uring_cqe_seen(pring, cqe);
                    ++complete;
                }
            } else if (unsubmit) {
                io_uring_submit(pring);
                unsubmit = 0;
            } else {
                int ret = io_uring_wait_cqe(pring, &cqe);
                if (ret < 0) {
                    biindex::cerr << "error here" << std::endl;
                    std::terminate();
                }
                ++complete;
                io_uring_cqe_seen(pring, cqe);
            }
        }
        if (unsubmit) {
            io_uring_submit(pring);
            unsubmit = 0;
        }
        while (complete < expect) {
            io_uring_wait_cqe(pring, &cqe);
            io_uring_cqe_seen(pring, cqe);
            ++complete;
        }
    }

    uint32_t getN() const {
        return n;
    }

    uint32_t getDim() const {
        return dim;
    }

    std::string getFilename() const {
        return filename;
    }

private:
    int fd;
    uint32_t dim;
    uint32_t n;
    const int metaOffset = 8;
    size_t fileSize;
    std::mutex mtx;
    vector<struct io_uring> rings;
    list<int> freeRing;
    unordered_map<std::thread::id, int> ringIndices;
    std::string filename;
    int batch;
    vector<struct io_uring> batchRings;

};

#endif //BI_INDEX_ABSTRACT_VECTOR_READER_H
