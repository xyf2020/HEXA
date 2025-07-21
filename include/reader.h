//
// Created by xuyifei on 25-6-6.
//

#ifndef BI_INDEX_READER_H
#define BI_INDEX_READER_H

#include <sstream>
#include <string>
#include <vector>
#include<fstream>
#include <cstdlib>
#include <mutex>
#include <numeric>
#include <ranges>
#include <fcntl.h>
#include <thread>
#include <condition_variable>
#include "defaults.h"
#include "random_utils.h"
#include "evaluator.h"
#include "common_utils.h"
#include "math_utils.h"
#include "elias_fano_compressor.h"
#include "random_utils.h"

using std::string, std::vector;
namespace reader_ns {
    template<bool transpose = false>
    class RPQPivotReader {
    public:
        RPQPivotReader(const string &pivotsFilename) {
            {
                std::ifstream in(pivotsFilename, std::ios::binary);
                auto read = [&in](auto &x) { in.read((char *) &x, sizeof(x)); };
                read(nCls);
                read(bytePerVec);
                read(subDim);
                read(dim);
                assert(dim == subDim * bytePerVec);
                size_t topCentroidsOffset, pivotsOffset, topCentroidsSize, pivotsSize;
                read(topCentroidsSize);
                read(topCentroidsOffset);
                read(pivotsSize);
                read(pivotsOffset);
                assert(topCentroidsSize == sizeof(float) * nCls * dim);
                in.seekg(topCentroidsOffset, in.beg);
                topCentroids.resize((size_t) nCls * dim);
                in.read(reinterpret_cast<char *>(topCentroids.data()), topCentroidsSize);
                auto x = in.tellg();
                in.seekg(pivotsOffset, in.beg);
                assert(in.tellg() >= x);
                pivots.resize(nCls);
                assert(pivotsSize == sizeof(float) * nCls * bytePerVec * 256 * subDim);
                vector<float> tmp;
                if constexpr (transpose) {
                    tmp.resize(256 * subDim);
                }
                for (int c = 0; c < nCls; ++c) {
                    pivots[c] = (float *) std::aligned_alloc(512, sizeof(float) * bytePerVec * 256 * subDim);
                    assert(pivots[c]);
                    in.read(reinterpret_cast<char *>(pivots[c]),
                            sizeof(float) * bytePerVec * 256 * subDim); // （bytePerVec,256,subDim)
                    if constexpr (transpose) { //(bytePerVec,256,subDim)->(bytePerVec,subDim,256)
                        for (int b = 0; b < bytePerVec; ++b) {
                            for (int i = 0; i < 256; ++i) {
                                for (int j = 0; j < subDim; ++j) { // (i*subDim+j) -> (j*256+i)
                                    tmp[j * 256 + i] = pivots[c][b * 256 * subDim + i * subDim + j];
                                }
                            }
                            memcpy(pivots[c] + b * subDim * 256, tmp.data(), sizeof(float) * 256 * subDim);
                        }
                    }
                }
            }
        }

        ~RPQPivotReader() {
            for (auto p: pivots) {
                std::free(p);
            }
        }

    protected:
        int nCls;
        int bytePerVec;
        int subDim;
        int dim;
        vector<float> topCentroids; // (nCls,dim)
        vector<float *> pivots; // 一共包括nCls个pivot，每个pivot尺寸为(bytePerVec,256,subDim)
    };

    class PostListReader {
    public:
        PostListReader(const string &filename) {
            {
                std::ifstream in(filename, std::ios::binary);
                auto read = [&in](auto &x) { in.read(reinterpret_cast<char *>(&x), sizeof(x)); };
                auto skip = [&in](size_t size) { in.seekg(size, in.cur); };
                read(n);
                read(bytePerVec);
                skip(sizeof(size_t));
                read(groupOfs);
                read(codesOfs);
                read(subGroupOfs);
                in.seekg(groupOfs, in.beg);
                read(nCls);
                {
                    vector<int> cls2IndicesLen;
                    cls2IndicesLen.resize(nCls);
                    in.read((char *) cls2IndicesLen.data(), sizeof(int) * nCls);
                    maxClsSize = *std::max_element(cls2IndicesLen.begin(), cls2IndicesLen.end());
                    cls2IndicesOffset.resize(nCls + 1);
                    std::exclusive_scan(cls2IndicesLen.begin(), cls2IndicesLen.end(), cls2IndicesOffset.begin(), 0);
                    cls2IndicesOffset.back() = n;
                    assert(cls2IndicesOffset[nCls - 1] + cls2IndicesLen[nCls - 1] == n);
                }
                allIndices.resize(n);
                in.read((char *) allIndices.data(), n * sizeof(int));
                in.seekg(codesOfs, in.beg);
                codes.resize((size_t) n * bytePerVec);
                in.read(reinterpret_cast<char *>(codes.data()), sizeof(uint8_t) * codes.size());
                in.seekg(subGroupOfs, in.beg);
                read(nPostList);
                read(dim);
                {
                    vector<int> cls2postLen;
                    cls2postLen.resize(nCls);
                    in.read((char *) cls2postLen.data(), sizeof(int) * nCls);
                    cls2postOffset.resize(nCls + 1);
                    std::exclusive_scan(cls2postLen.begin(), cls2postLen.end(), cls2postOffset.begin(), 0);
                    cls2postOffset.back() = nPostList;
                    assert(cls2postOffset[nCls - 1] + cls2postLen[nCls - 1] == nPostList);
                    post2cls.clear();
                    post2cls.reserve(nPostList);
                    for (int c = 0; c < nCls; ++c) {
                        post2cls.resize(cls2postOffset[c + 1], c);
                    }
                }
                {
                    vector<int> post2indicesLen;
                    post2indicesLen.resize(nPostList);
                    in.read((char *) post2indicesLen.data(), sizeof(int) * nPostList);
                    post2IndicesOffset.resize(nPostList + 1);
                    std::exclusive_scan(post2indicesLen.begin(), post2indicesLen.end(), post2IndicesOffset.begin(), 0);
                    post2IndicesOffset.back() = n;
                    assert(post2IndicesOffset[nPostList - 1] + post2indicesLen[nPostList - 1] == n);
                }
                postListCentroids = (float *) std::aligned_alloc(512, sizeof(float) * nPostList * dim);
                in.read((char *) postListCentroids, sizeof(float) * nPostList * dim);
                read(m);
                read(postGraphOfs);
                in.seekg(postGraphOfs, in.beg);
                postGraphAdj.resize(nPostList * m);
                in.read((char *) postGraphAdj.data(), sizeof(int) * postGraphAdj.size());
                assert(post2cls.size() == nPostList);
                // 读取postlist  graph 推荐的entry points
                postGraphEntries.resize(nCls);
                in.read((char *) postGraphEntries.data(), sizeof(int) * nCls);
                for (int i = 0; i < nPostList; ++i) {
                    int c = post2cls[i];
                    int j = post2IndicesOffset[i] - cls2IndicesOffset[c];
                    assert(j >= 0);
                    assert(j < getClsSize(c));
                    post2clsLocalIndices.emplace_back(j);
                }
            }
        }

        ~PostListReader() {
            std::free(postListCentroids);
        }

        inline int getPostListSize(int p) const {
            return post2IndicesOffset[p + 1] - post2IndicesOffset[p];
        }

        inline int getClsSize(int c) const {
            return cls2IndicesOffset[c + 1] - cls2IndicesOffset[c];
        }

    protected:
        int n; // 总节点数
        int m; // postlist centroid graph的degree
        int nCls;
        int bytePerVec;
        int nPostList; // 总postlist数
        int dim;
        int maxClsSize;
        vector<int> allIndices;
        vector<int> cls2IndicesOffset;
        vector<int> cls2postOffset;
        vector<int> post2IndicesOffset;
        vector<int> post2clsLocalIndices; // global postlist编号映射到所属的cls内的postlist中心最近的向量的编号，向量编号为cls内的编号，所以其最大值为cls的size-1
        vector<uint16_t> post2cls;
        float *postListCentroids;
        vector<uint8_t> codes;
        vector<int> postGraphAdj;
        vector<int> postGraphEntries;
    private:
        size_t groupOfs;
        size_t codesOfs;
        size_t subGroupOfs;
        size_t postGraphOfs;
    };

    class ClsGraphReader {
    public:
        ClsGraphReader(const string &filename, size_t memReserved = -1) : memReserved(memReserved),
                                                                          checkMem(memReserved > 0) {
            {
                std::ifstream in(filename, std::ios::binary);
                auto read = [&in](auto &x) { in.read(reinterpret_cast<char *>(&x), sizeof(x)); };
                auto skip = [&in](size_t size) { in.seekg(size, in.cur); };
                read(nCls);
                read(m);
                skip(sizeof(int));
                clsSize.resize(nCls);
                in.read((char *) clsSize.data(), sizeof(int) * nCls);
                graphPos.resize(nCls);
                in.read((char *) graphPos.data(), sizeof(size_t) * nCls);
                nValues.resize(nCls);
                for (int c = 0; c < nCls; ++c) {
                    mtxes.emplace_back(std::make_unique<std::mutex>());
                }
                for (int c = 0; c < nCls; ++c) {
                    auto pos = graphPos[c] + sizeof(uint32_t) * clsSize[c];
                    in.seekg(pos);
                    read(nValues[c]);
                    assert(checkMem &&
                                   nValues[c] * sizeof(int) + (clsSize[c] + 1) * sizeof(uint32_t) + SSD_BLOCK_SIZE <=
                                   memReserved);
                }
                graphPtrs.resize(nCls, nullptr);
            }
            fd = open(filename.c_str(), O_RDONLY | O_DIRECT);
            if (fd < 0) {
                std::cerr << "open file failed: " << filename << std::endl;
                assert(false);
                return;
            }
        }

        ~ClsGraphReader() {
            close(fd);
        }

        std::pair<uint32_t *, int *> getGraph(int c) {
            assert(c >= 0 && c < nCls);
            {
                std::lock_guard<std::mutex> lock(*(mtxes[c]));
                if (graphPtrs[c] == nullptr) {
#ifdef READER_CUH_DEBUG
                    Timer t1;
                    t1.start();
#endif
                    size_t s = nValues[c] * sizeof(int) + (clsSize[c] + 1) * sizeof(uint32_t);
                    s = NUM_ITER(s, SSD_BLOCK_SIZE) * SSD_BLOCK_SIZE;
                    assert(checkMem && s <= memReserved - memUsed);
                    memUsed += s;
                    graphPtrs[c] = (char *) std::aligned_alloc(512, s);
#ifdef READER_CUH_DEBUG
                    t1.stop();
                    std::cout << "malloc time: " << t1.elapsed_milliseconds() << std::endl;
#endif
                    assert(graphPtrs[c]);
                    {
#ifdef READER_CUH_DEBUG
                        Timer t2;
                        std::stringstream ss;
                        ss << std::fixed << std::setprecision(2) << "load graph from ssd. size: "
                           << static_cast<double>(s) / (1024 * 1024) << " MB";
#endif
                        std::lock_guard _l(readMtx);
#ifdef READER_CUH_DEBUG
                        Timer::ScopedTimer ts2(ss.str(), t2);
#endif
                        lseek(fd, graphPos[c], SEEK_SET);
                        ssize_t byteRead = read(fd, graphPtrs[c], s);
                        assert(byteRead != -1);
                        assert(NUM_ITER(byteRead, SSD_BLOCK_SIZE) * SSD_BLOCK_SIZE == s);
                    }
                }
            }
            return {(uint32_t *) graphPtrs[c], ((int *) graphPtrs[c]) + clsSize[c] + 1};
        }

        void releaseGraph(int c) {
            assert(c >= 0 && c < nCls);
            {
                std::lock_guard<std::mutex> lock(*(mtxes[c]));
                if (graphPtrs[c]) {
                    std::free(graphPtrs[c]);
                    graphPtrs[c] = nullptr;
                    size_t s = nValues[c] * sizeof(int) + (clsSize[c] + 1) * sizeof(uint32_t);
                    s = NUM_ITER(s, SSD_BLOCK_SIZE) * SSD_BLOCK_SIZE;
                    memUsed -= s;
                }
            }
        }

        void prepareForEstimate(int nSample) {
            // time = a * memSize + b
#ifdef READER_CUH_DEBUG
            auto [a, b] = testLoadingTime(nSample, true);
#else
            auto [a, b] = testLoadingTime(nSample, false);
#endif
            estLoadTime.resize(nCls);
            for (int c = 0; c < nCls; ++c) {
                int64_t s = nValues[c] * sizeof(int) + (clsSize[c] + 1) * sizeof(uint32_t);
                s /= 1024 * 1024;
                estLoadTime[c] = (int) std::round(a * static_cast<double>(s) + b);
            }
#ifdef READER_CUH_DEBUG
            std::cout << "estimate time (ms) for loading each graph: " << std::endl;
            for (int c = 0; c < nCls; ++c) {
                std::cout << estLoadTime[c] << " ";
            }
            std::cout << std::endl;
#endif
        }

        void setTotalMemory(size_t totalMemory) {
            checkMem = true;
            assert(memUsed <= totalMemory);
            memReserved = totalMemory;
        }

    private:
        int fd;

    protected:
        bool checkMem;
        int nCls;
        int m;
        size_t memReserved;
        size_t memUsed = 0;
        vector<int> clsSize;
        vector<size_t> graphPos; // 在文件中的偏移量
        vector<uint32_t> nValues; // 每个graph的总边数
        vector<char *> graphPtrs;
        vector<int> estLoadTime; // 读取每个graph的预计用时，单位ms
        std::mutex readMtx;
        vector<std::unique_ptr<std::mutex>> mtxes;

        // time = a * cls_graph_memory_size+b 单位mb, ms
        // return [a,b]
        std::pair<double, double> testLoadingTime(int nSample, bool verbose) {
            nSample = std::min(nSample, nCls);
            vector<uint32_t> clsSamples(nSample);
            RandomUtils::sampleInteger(clsSamples, nCls, nSample);
//            std::sort(clsSamples.begin(), clsSamples.end());
            RandomUtils::shuffle(clsSamples.data(), clsSamples.size());
            vector<pair<double, double>> clsSizeTime;
            for (auto c: clsSamples) {
                int64_t s = nValues[c] * sizeof(int) + (clsSize[c] + 1) * sizeof(uint32_t);
                s /= 1024 * 1024;
                if (graphPtrs[c]) { releaseGraph(c); }
                Timer t1;
                t1.start();
                getGraph(c);
                t1.stop();
                releaseGraph(c);
                clsSizeTime.emplace_back(s, t1.elapsed_milliseconds());
            }
            clsSizeTime.erase(clsSizeTime.begin());
            return std::make_pair(regression_ns::linearFitNoIntercept(clsSizeTime, verbose), 0);
//            return regression_ns::linearFit(clsSizeTime, verbose);
        }
    };

    template<bool LaunchReaderThread = false>
    class CompressedClsGraphReader {
    public:
        // memReserved单位byte
        CompressedClsGraphReader(const string &filename, size_t memReserved = -1) : memReserved(memReserved),
                                                                                    lruContainer(10) {
            std::ifstream in(filename, std::ios::binary);
            auto read = [&in](auto &x) { in.read(reinterpret_cast<char *>(&x), sizeof(x)); };
            read(nCls);
            clsSize.resize(nCls);
            in.read((char *) clsSize.data(), sizeof(int) * nCls);
            vector<size_t> graphPos;
            graphPos.resize(nCls);
            in.read((char *) graphPos.data(), sizeof(size_t) * nCls);
            efValuesPos.resize(nCls);
            minCodeLens.resize(nCls);
            huffmanTrees.resize(nCls);
            directMaps.resize(nCls);
            efOffsets.resize(nCls);
            lruContainer.resize(nCls);
            for (int c = 0; c < nCls; ++c) {
                in.seekg(graphPos[c]);
                uint32_t t;
                read(t);
                minCodeLens[c] = static_cast<uint8_t>(t);
                read(t);
                huffmanTrees[c].resize(t);
                in.read((char *) huffmanTrees[c].data(), t * sizeof(HuffmanNode));
                read(t);
                directMaps[c].resize(t);
                in.read((char *) directMaps[c].data(), t * sizeof(DirectMapHuffmanNode));
                efOffsets[c].resize(clsSize[c] + 1);
                in.read((char *) efOffsets[c].data(), sizeof(uint32_t) * (clsSize[c] + 1));
                read(efValuesPos[c]);
                assert(efValuesPos[c] % SSD_BLOCK_SIZE == 0);
                efValueSize.emplace_back(efOffsets[c][clsSize[c]]);
            }
            efValues.resize(nCls);
            fd = open(filename.c_str(), O_RDONLY | O_DIRECT);
            if (fd < 0) {
                std::cerr << "open file failed: " << filename << std::endl;
                assert(false);
            }
            for (int c = 0; c < nCls; ++c) {
                mtxes.emplace_back(std::make_unique<std::mutex>());
            }
            auto range = std::views::iota(0, nCls) | std::views::transform([this](int c) {
                return this->getLoadSize(c);
            });
            std::cout << "total graph size: " << std::accumulate(range.begin(), range.end(), 0) / (1024 * 1024) << "mb"
                      << std::endl;
            efDecoders.resize(nCls, nullptr);
            if constexpr (LaunchReaderThread) {
                awake.forceStopSignal = false;
                readerThread = std::thread(&CompressedClsGraphReader::readerThreadFunc, this);
            }
        }

        ~CompressedClsGraphReader() {
            if constexpr (LaunchReaderThread) {
                awake.forceStopSignal = true;
                {
                    std::lock_guard<std::mutex> l(awake.mtx);
                    awake.cv.notify_one();
                }
                readerThread.join();
                std::cout << "readerThread exited" << std::endl;
            }
            close(fd);
            for (int c = 0; c < nCls; ++c) {
                if (efDecoders[c]) {
                    delete efDecoders[c];
                    efDecoders[c] = nullptr;
                    assert(efValues[c]);
                    std::free(efValues[c]);
                    efValues[c] = nullptr;
                }
            }
        }

        // 专门处理异步的读取请求
        void readerThreadFunc() {
            std::pair<uint8_t *, EliasFanoDecoder *> p;
            while (true) {
                if (tasks.empty() && !awake.forceStopSignal) {
                    std::unique_lock l1(awake.mtx);
                    if (this->tasks.empty() && !this->awake.forceStopSignal) {
                        awake.cv.wait(l1, [this]() -> bool {
                            return !this->tasks.empty() || this->awake.forceStopSignal;
                        });
                    }
                }
                if (awake.forceStopSignal) { return; }
                assert(!tasks.empty());
                typename decltype(tasks)::value_type task;
                {
                    std::lock_guard l2(tasksMtx);
                    task = std::move(tasks.front());
                    tasks.pop_front();
                }
                auto &[c, m, cv] = task;
                if (!efDecoders[c]) {
                    std::unique_lock<std::mutex> l3(*(mtxes[c])); // 对c的访问安全
                    if (!efDecoders[c]) {
                        if (lruContainer.pop(c, p)) {
                            efValues[c] = p.first;
                            efDecoders[c] = p.second;
                        } else {
                            assert(!efValues[c]);
                            size_t s = getLoadSize(c);
                            l3.unlock();
                            if (memUsed + s > memReserved) {
                                int rc;
                                while (lruContainer.pop_front(rc, p)) {
                                    delete p.second;
                                    std::free(p.first);
                                    memUsed -= getLoadSize(rc);
                                    if (memUsed + s <= memReserved) {
                                        break;
                                    }
                                }
                                if (memUsed + s > memReserved) { // 如果空间不够
                                    std::unique_lock l1(awake.mtx); // 等待直到空间够用
                                    needMoreMemoryFlag.store(true);
                                    if (memUsed + s > memReserved) {
//                                        std::cout<<"wait for memory!"<<std::endl;
                                        awake.cv.wait(l1, [this, s]() -> bool {
                                            return memUsed + s <= memReserved;
                                        });
//                                        std::cout<<"wait for memory done!"<<std::endl;
                                    }
                                    needMoreMemoryFlag.store(false);
                                }
                            }
                            l3.lock();
                            if (!efDecoders[c]) {
                                assert(efValues[c] == nullptr);
                                assert(memUsed + s <= memReserved);
                                efValues[c] = (uint8_t *) std::aligned_alloc(SSD_BLOCK_SIZE, s);
                                assert(efValues[c]);
                                memUsed += s;
                                {
                                    std::lock_guard l4(readMtx); // read ssd 安全
                                    lseek(fd, efValuesPos[c], SEEK_SET);
                                    ssize_t byteRead = read(fd, efValues[c], s);
                                    assert(byteRead != -1);
                                    assert(NUM_ITER(byteRead, SSD_BLOCK_SIZE) * SSD_BLOCK_SIZE == s);
                                }
                                efValues[c][efValueSize[c]] = 0;
                                efValues[c][efValueSize[c] + 1] = 0;
                                efValues[c][efValueSize[c] + 2] = 0;
                                efDecoders[c] = new EliasFanoDecoder(clsSize[c], minCodeLens[c], huffmanTrees[c],
                                                                     efOffsets[c].data(), efValues[c], directMaps[c]);
                            }
                        }
                    }
                }
                // 现在load完了，通知外边
                if (m && cv) {
                    std::unique_lock l(*m);
                    cv->notify_one();
                }
            }
        }

        // 尽可能用尽所有内存
        void randomLoadFully() {
            vector<int> indices;
            indices.resize(nCls);
            std::iota(indices.begin(), indices.end(), 0);
            RandomUtils::shuffle(indices.data(), nCls);
            for (int i = 0; i < nCls; ++i) {
                int c = indices[i];
                size_t s = getLoadSize(c);
                if (memUsed + s <= memReserved) {
                    getGraph(c);
                }
            }

        }

        // 单位byte
        inline size_t getLoadSize(int c) const {
            return NUM_ITER((size_t) efValueSize[c] + 4, SSD_BLOCK_SIZE) * SSD_BLOCK_SIZE;
        }

        inline EliasFanoDecoder *getGraph(int c) {
            assert(c >= 0 && c < nCls);
            std::unique_lock l1(*(mtxes[c]));
            if (efValues[c]) {
                assert(efDecoders[c]);
                return efDecoders[c];
            }
            std::pair<uint8_t *, EliasFanoDecoder *> p;
            if (lruContainer.pop(c, p)) {
                efValues[c] = p.first;
                efDecoders[c] = p.second;
                return p.second;
            }
            size_t s = getLoadSize(c);
            assert(memUsed + s <= memReserved);
            efValues[c] = (uint8_t *) std::aligned_alloc(SSD_BLOCK_SIZE, s);
            if (!efValues[c]) {
                throw std::runtime_error("mempry alloc failed");
            }
            memUsed += s;
            {
                std::lock_guard l2(readMtx);
                lseek(fd, efValuesPos[c], SEEK_SET);
                ssize_t byteRead = read(fd, efValues[c], s);
                assert(byteRead != -1);
                assert(NUM_ITER(byteRead, SSD_BLOCK_SIZE) * SSD_BLOCK_SIZE == s);
            }
            efValues[c][efValueSize[c]] = 0;
            efValues[c][efValueSize[c] + 1] = 0;
            efValues[c][efValueSize[c] + 2] = 0;
            efDecoders[c] = new EliasFanoDecoder(clsSize[c], minCodeLens[c], huffmanTrees[c],
                                                 efOffsets[c].data(), efValues[c], directMaps[c]);
            return efDecoders[c];
        }

        void releaseGraph(int c) {
            assert(c >= 0 && c < nCls);
            {
                if (!efValues[c]) { return; }
                std::lock_guard l1(*(mtxes[c]));
                if (efValues[c]) {
                    delete efDecoders[c];
                    efDecoders[c] = nullptr;
                    std::free(efValues[c]);
                    efValues[c] = nullptr;
                    memUsed -= NUM_ITER(efValueSize[c] + 4, SSD_BLOCK_SIZE) * SSD_BLOCK_SIZE;
                } else {
                    return;
                }
            }
            {
//                std::unique_lock l2(awake.mtx);
                if (needMoreMemoryFlag.load()) {
                    awake.cv.notify_one();
                }
            }
        }

        void fakeReleaseGraph(int c) {
            if (!efDecoders[c]) { return; }
//            std::cout<<"fake delete graph: "<<c<<std::endl;
                std::unique_lock l(awake.mtx);
            if (needMoreMemoryFlag) {
                {
                    std::lock_guard l1(*(mtxes[c]));
                    delete efDecoders[c];
                    free(efValues[c]);
                    efValues[c] = nullptr;
                    efDecoders[c] = nullptr;
                    memUsed -= getLoadSize(c);
                }
                awake.cv.notify_one();
            } else {
                uint8_t *v;
                EliasFanoDecoder *d;
                {
                    std::lock_guard l1(*(mtxes[c]));
                    v = efValues[c];
                    efValues[c] = nullptr;
                    d = efDecoders[c];
                    efDecoders[c] = nullptr;
                }
                assert(v);
                assert(d);
                lruContainer.emplace_back(c, v, d);
            }
        }

        // 如果数据本身就在，那么立刻返回
        EliasFanoDecoder *loadAsync(int c, std::mutex *m, std::condition_variable *cv) {
            if constexpr (LaunchReaderThread) {
                {
                    if (efValues[c]) { return efDecoders[c]; }
                    std::lock_guard l(*(mtxes[c]));
                    if (efValues[c]) { return efDecoders[c]; } // 如果数据本身就在
                    std::pair<uint8_t *, EliasFanoDecoder *> p;
                    if (lruContainer.pop(c, p)) {
                        efValues[c] = p.first;
                        efDecoders[c] = p.second;
                        return p.second;
                    }
                }
                {
                    std::lock_guard l(tasksMtx);
                    tasks.emplace_back(c, m, cv);
                }
                if (tasks.size() <= 2) {
                    awake.cv.notify_one();
                }
            } else {
                WARNING("load async is not supported because the value template argument is false");
            }
            return nullptr;
        }

        inline bool isLoaded(int c) const {
            return efDecoders[c];
        }

        inline bool isLoadOrCached(int c) {
            return efDecoders[c] || lruContainer.check(c);
        }

        // 单位byte
        void setTotalMemory(size_t totalMemory) {
            assert(memUsed <= totalMemory);
            memReserved = totalMemory;
        }

        void prepareForEstimate(int nSample) {
            nSample = std::min(nSample, nCls);
            vector<uint32_t> clsSamples(nSample);
            RandomUtils::sampleInteger(clsSamples, nCls, nSample);
            RandomUtils::shuffle(clsSamples.data(), clsSamples.size());
            vector<pair<double, double>> clsSizeTime;
            std::cout << "test load time: ";
            for (auto c: clsSamples) {
                size_t s = NUM_ITER((size_t) efValueSize[c] + 4, SSD_BLOCK_SIZE) * SSD_BLOCK_SIZE;
                Timer timer;
                timer.start();
                getGraph(c);
                timer.stop();
                clsSizeTime.emplace_back((double) s / 1024 / 1024, timer.elapsed_milliseconds());
                releaseGraph(c);
                std::cout << "( " << c << ": " << s / 1024 / 1024 << "MB, " << timer.elapsed_milliseconds() << "ms ), ";
            }
            std::cout << std::endl;
            clsSizeTime.erase(clsSizeTime.begin());
            double a = regression_ns::linearFitNoIntercept(clsSizeTime, true);
            std::cout << "estimate load time: " << a << "MB/ms" << std::endl << std::endl;
            for (int c = 0; c < nCls; ++c) {
                size_t s = NUM_ITER((size_t) efValueSize[c] + 4, SSD_BLOCK_SIZE) * SSD_BLOCK_SIZE;
                estLoadTime.emplace_back((int) std::round(a * (double) s / 1024 / 1024));
//                std::cout<<"cluster: "<<c<<"size: "<<s/1024/1024<<"MB, time: "<<estLoadTime.back()<<"ms"<<std::endl;
            }

        }

    private:
        int fd;

    protected:
        std::atomic<bool> needMoreMemoryFlag{false};
        int nCls;
        vector<uint32_t> efValueSize;
        vector<size_t> efValuesPos;
        vector<uint8_t> minCodeLens;
        vector<vector<HuffmanNode>> huffmanTrees;
        vector<vector<DirectMapHuffmanNode>> directMaps;
        vector<vector<uint32_t>> efOffsets;

        size_t memReserved;
        size_t memUsed = 0;
        vector<uint8_t *> efValues;
        vector<EliasFanoDecoder *> efDecoders;
        std::mutex readMtx;
        vector<std::unique_ptr<std::mutex>> mtxes; // 确保对graph修改的并发安全
        vector<int> estLoadTime; // 单位ms
        std::mutex tasksMtx; // 用于确保对tasks队列的访问的并发安全
        std::deque<std::tuple<int, std::mutex *, std::condition_variable *>> tasks;
        struct {
            bool forceStopSignal = false;
            std::mutex mtx;
            std::condition_variable cv;
        } awake; // 用于唤醒readerThread。唤醒的条件包括，1. tasks中加入了新的任务，需要处理。 2. 需要从外部中断
        std::thread readerThread;
        LRUContainer<std::pair<uint8_t *, EliasFanoDecoder *>> lruContainer;

    private:
        vector<int> clsSize;
    };

    class ClsGraphEPReader {
    public:
        ClsGraphEPReader(const std::string &filename) {
            std::ifstream in(filename, std::ios::binary);
            auto read = [&in](auto &x) {
                in.read((char *) &x, sizeof(x));
            };
            read(nCls);
            int t;
            eps.resize(nCls);
            for (int c = 0; c < nCls; ++c) {
                read(t);
                eps[c].resize(t);
            }
            for (int c = 0; c < nCls; ++c) {
                in.read((char *) eps[c].data(), eps[c].size() * sizeof(int));
            }
        }

    protected:
        int nCls;
        vector<vector<int>> eps; // 这里是points的cls-local id
    };
}
#endif //BI_INDEX_READER_H
