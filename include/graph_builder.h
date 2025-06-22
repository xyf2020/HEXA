//
// Created by xuyifei on 25-5-29.
//

#ifndef BI_INDEX_GRAPH_BUILDER_H
#define BI_INDEX_GRAPH_BUILDER_H

#include <vector>
#include <string>
#include <omp.h>
#include <atomic>
#include <mutex>
#include <numa.h>
#include <thread>
#include <condition_variable>
#include <numa.h>
#include "hnswlib.h"
#include "distance_utils.h"
#include "common_utils.h"
#include "file_vector_reader.h"
#include "hnsw_extractor.h"
#include "defaults.h"

using std::vector, std::string, std::pair;

template<typename vec_t, typename res_t, DistanceType disType>
class SingleGraphBuilder {
public:
    SingleGraphBuilder(int m, int efConstruction, const vector<int> &_indices, FileVectorReader<vec_t> &reader,
                       const string &tmpFilename,int nThread=32) : n(_indices.size()), dim(reader.getDim()), tmpFilename(tmpFilename) {
        assert(m % 2 == 0);
        efConstruction = std::max(efConstruction, m);
        indices.assign(_indices.begin(), _indices.end());
        vector<vec_t> vecs(n *dim);
        {// read vecs
            constexpr int blockSize = 100;
            int nb = NUM_ITER(n, blockSize);
#pragma omp parallel num_threads(nThread) proc_bind(master)
            {
                auto ctx = reader.registerThread();
                for (int i = omp_get_thread_num(); i < nb; i += omp_get_num_threads()) {
                    int start = i * blockSize;
                    int end = std::min(start + blockSize, n);
                    int bs = end - start;
                    if (bs == 0) { continue; }
                    reader.readVectors(ctx, bs, (uint32_t *) indices.data() + start,
                                       vecs.data() + (size_t) start * dim);
                }
                reader.deregisterThread();
            };
        }  // read data done
        {

            auto distFunc = [](const vec_t *px, const vec_t *py, int dim) -> res_t {
                res_t ans = 0;
                for (int d = 0; d < dim; ++d) {
                    if constexpr (std::is_same_v<vec_t, res_t>) {
                        ans += (px[d] - py[d]) * (px[d] - py[d]);
                    } else {
                        auto t = static_cast<res_t>(px[d]) - static_cast<res_t>(py[d]);
                        ans += t * t;
                    }
                }
                return ans;
            };
            auto f = [&](auto space) {
                {
                    hnswlib::HierarchicalNSW<vec_t> alg(&space, n, m / 2, efConstruction);
#pragma omp parallel for num_threads(nThread) schedule(dynamic) proc_bind(master)
                    for (int i = 0; i < n; ++i) {
                        alg.addPoint(vecs.data() + (size_t) i * dim, i);
                    }
                    alg.saveIndex(tmpFilename);
                }
                AdjacencyExtractor extractor(tmpFilename);
                assert(extractor.getN() == n);
                assert(extractor.getM() == m);
                adj.resize(n * m);
                int _n, _m;
                extractor.extractLevel0(adj.data());
                // todo refine??
            };
            if constexpr (disType == DistanceType::l2) {
                if constexpr (std::is_same_v<vec_t, float> && std::is_same_v<res_t, float>) {
                    f(hnswlib::L2Space(dim));
                } else if constexpr (std::is_same_v<vec_t, uint8_t> && std::is_same_v<res_t, int>) {
                    f(hnswlib::L2SpaceI(dim));
                } else {
                    assert(false);
                }
            } else if constexpr (disType == DistanceType::cosine) {
                if constexpr (std::is_same_v<vec_t, float> && std::is_same_v<res_t, float>) {
                    f(hnswlib::InnerProductSpace(dim));
                } else {
                    assert(false);
                }
            } else {
                assert(false);
            }
        }
    }

    [[nodiscard]] const vector<int> &getAdj() const {
        return adj;
    }

protected:
    int n;
    int dim;
    vector<int> indices;
    string tmpFilename;
    vector<int> adj;
};

template<typename vec_t, typename res_t, DistanceType disType>
class GraphBuilder {
public:
    GraphBuilder(int m, int efConstruction, const string &codeFilename, FileVectorReader<vec_t> &reader,
                 const string &tmpFilename1, const string &tmpFilename2, const string &storeFilename) {
        readBaseCodes(codeFilename);// 意在获取其中的分组信息
        std::ofstream out(storeFilename, std::ios::binary);
        auto write = [&out](const auto &value) { out.write((const char *) &value, sizeof(value)); };
        write(nCls);
        write(m);
        write(efConstruction);
        vector<size_t> adjOffset(nCls);
        adjOffset[0] = NUM_ITER(nCls * sizeof(size_t) + 32 * sizeof(int), PQ_META_DATA_SIZE) * PQ_META_DATA_SIZE;
        for (int c = 1; c < nCls; ++c) {
            adjOffset[c] = adjOffset[c - 1] + sizeof(int) * groups[c - 1].size() * m +
                           sizeof(int) * (groups[c - 1].size() + 1);
            adjOffset[c] = NUM_ITER(adjOffset[c], SSD_BLOCK_SIZE) * SSD_BLOCK_SIZE;
        }
        for (const auto &x: groups) {
            write((int) x.size());
        }
        for (size_t ofs: adjOffset) {
            write(ofs);
        }
        omp_set_nested(1);
        std::mutex mtx;
        vector<pair<int, int>> gs;
        for (int c = 0; c < nCls; ++c) {
            gs.emplace_back((int) groups[c].size(), c);
        }
        std::sort(gs.begin(), gs.end(), std::greater<pair<int, int>>());
        std::atomic<int> counter(0);
        // todo spread可能失效
#pragma omp parallel for num_threads(2) schedule(dynamic) proc_bind(spread)
        for (int _c = 0; _c < nCls; _c++) {
            int c = counter.fetch_add(1, std::memory_order_acquire);
            c = gs[c].second;
            std::cout << "start to build graph: " << c << ", cpu: " << sched_getcpu() << ", numa node: "
                      << numa_node_of_cpu(sched_getcpu()) << " points: " << groups[c].size() << std::endl;
            std::cout.flush();
            string tf = omp_get_thread_num() == 0 ? tmpFilename1 : tmpFilename2;
            SingleGraphBuilder<vec_t, res_t, disType> builder(m, efConstruction, groups[c], reader, tf,16);
            auto &adj = builder.getAdj();
            assert(adj.size() == groups[c].size() * m);
            // 转csr
            assert(sizeof(int) * groups[c].size() * m <= std::numeric_limits<uint32_t>::max());
            vector<int> csrValues;
            vector<uint32_t> csrOffset(groups[c].size() + 1); // 邻接矩阵每一样元素在values的起始位置。大小为n+1
            csrOffset[0] = 0;
            csrValues.reserve(adj.size() / 2);
            for (int i = 0; i < groups[c].size(); ++i) {
                const int *st = adj.data() + (size_t) i * m;
                auto ed = st + m;
                auto it = std::find(st, ed, -1);
                uint32_t l = (it == ed) ? m : (it - st);
                csrOffset[i + 1] = csrOffset[i] + l;
                csrValues.insert(csrValues.end(), st, it);
            }
            assert(((uint32_t)csrValues.size())==csrOffset[groups[c].size()]);
            {
                std::lock_guard<std::mutex> lock(mtx);
                out.seekp(adjOffset[c], out.beg);
//                out.write(reinterpret_cast<const char *>(adj.data()), adj.size() * sizeof(int));
                out.write((const char*)csrOffset.data(),sizeof(uint32_t)*csrOffset.size());
                out.write((const char*)csrValues.data(),sizeof(int)*csrValues.size());
                if(c!=nCls-1) {
                    assert(sizeof(uint32_t) * csrOffset.size() + sizeof(int) * csrValues.size() <=
                           adjOffset[c + 1] - adjOffset[c]);
                }
            }
            std::cout << "build graph: " << c << " done!" << std::endl;
            if (std::filesystem::exists(tf)) {
                std::filesystem::remove(tf);
            }
        }
    }

protected:
    int n;
    int nCls;
    vector<vector<int>> groups;

    void readBaseCodes(const string &codeFilename) {
        groups.clear();
        std::ifstream in(codeFilename, std::ios::binary);
        auto read = [&in](auto &x) { in.read((char *) &x, sizeof(x)); };
        size_t groupOffset, codesOffset;
        read(n);
        in.seekg(sizeof(int), in.cur); // bytePerVec
        in.seekg(sizeof(size_t), in.cur); // 跳过groupSize
        read(groupOffset);
        read(codesOffset);
        in.seekg(groupOffset, in.beg);
        vector<int> groupSize;
        read(nCls);
        groups.resize(nCls);
        // read group size
        for (int c = 0; c < nCls; ++c) {
            int s;
            read(s);
            groupSize.push_back(s);
        }
        assert(std::accumulate(groupSize.begin(), groupSize.end(), 0) == n);
        // read group id
        for (int c = 0; c < nCls; ++c) {
            groups[c].resize(groupSize[c]);
            in.read(reinterpret_cast<char *>(groups[c].data()), sizeof(int) * groupSize[c]);
        }
    }
};

#endif //BI_INDEX_GRAPH_BUILDER_H
