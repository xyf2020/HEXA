//
// Created by xuyifei on 25-5-29.
//

#ifndef BI_INDEX_GRAPH_BUILDER_H
#define BI_INDEX_GRAPH_BUILDER_H

#include <vector>
#include <string>
#include <omp.h>
#include <mutex>
#include <thread>
#include <condition_variable>
#include "hnswlib.h"
#include "distance_utils.h"
#include "common_utils.h"
#include "file_vector_reader.h"
#include "hnsw_extractor.h"
#include "defaults.h"

using std::vector, std::string;

template<typename vec_t, typename res_t, DistanceType disType>
class SingleGraphBuilder {
public:
    SingleGraphBuilder(int m, int efConstruction, const vector<int> &_indices, FileVectorReader<vec_t> &reader,
                       const string &tmpFilename) : n(_indices.size()), dim(reader.getDim()), tmpFilename(tmpFilename) {
        assert(m % 2 == 0);
        efConstruction = std::max(efConstruction, m);
        indices.assign(_indices.begin(), _indices.end());
        vector<vec_t> vecs(n *dim);
        {// read vecs
            constexpr int blockSize = 100;
            int nb = NUM_ITER(n, blockSize);
#pragma omp parallel num_threads(16)
            {
                auto ctx = reader.registerThread();
                for (int i = omp_get_thread_num(); i < nb; i += omp_get_num_threads()) {
                    int start = i * blockSize;
                    int end = std::min(start + blockSize, n);
                    if (end >= start) { continue; }
                    int bs = end - start;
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
#pragma omp parallel for num_threads(16)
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
                }else {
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
                 const string &tmpFilename1,const string &tmpFilename2, const string &storeFilename) {
        readBaseCodes(codeFilename);// 意在获取其中的分组信息
        std::ofstream out(storeFilename, std::ios::binary);
        auto write = [&out](const auto &value) { out.write((const char *) &value, sizeof(value)); };
        write(nCls);
        write(m);
        write(efConstruction);
        vector<size_t> adjOffset(nCls);
        adjOffset[0] = NUM_ITER(nCls * sizeof(size_t) + 32 * sizeof(int), PQ_META_DATA_SIZE) * PQ_META_DATA_SIZE;
        for (int c = 1; c < nCls; ++c) {
            adjOffset[c] = adjOffset[c - 1] + groups[c - 1].size() * m;
            adjOffset[c] = NUM_ITER(adjOffset[c], SSD_BLOCK_SIZE) * SSD_BLOCK_SIZE;
        }
        for (size_t ofs: adjOffset) {
            write(ofs);
        }
        for (int _c = 0; _c < nCls; _c+=2) {
            std::mutex mtx;
            auto task1=[&] {
                auto c=_c;
                SingleGraphBuilder<vec_t, res_t, disType> builder(m, efConstruction, groups[c], reader, tmpFilename1);
                auto &adj = builder.getAdj();
                assert(adj.size() == groups[c].size() * m);
                {
                    std::lock_guard<std::mutex> lock(mtx);
                    out.seekp(adjOffset[c], out.beg);
                    out.write(reinterpret_cast<const char *>(adj.data()), adj.size() * sizeof(int));
                    std::cout << "build graph: " << c << "done!" << std::endl;
                }

            };
            auto task2=[&]{
                auto c=_c+1;
                if(c>=nCls){return;}
                SingleGraphBuilder<vec_t, res_t, disType> builder(m, efConstruction, groups[c], reader, tmpFilename2);
                auto &adj = builder.getAdj();
                assert(adj.size() == groups[c].size() * m);
                {
                    std::lock_guard<std::mutex> lock(mtx);
                    out.seekp(adjOffset[c], out.beg);
                    out.write(reinterpret_cast<const char *>(adj.data()), adj.size() * sizeof(int));
                    std::cout << "build graph: " << c << "done!" << std::endl;
                }
            };
            std::thread t1(task1);
            std::thread t2(task2);
            t1.join();
            t2.join();
            if (std::filesystem::exists(tmpFilename1)) {
                std::filesystem::remove(tmpFilename1);
            }
            if (std::filesystem::exists(tmpFilename2)) {
                std::filesystem::remove(tmpFilename2);
            }
        }
        // delete tmp file
    }

protected:
    int n;
    int nCls;
    vector<vector<int>> groups;

    void readBaseCodes(const string &codeFilename) {
        groups.clear();
        groups.resize(nCls);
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
