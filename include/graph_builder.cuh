//
// Created by xuyifei on 25-5-29.
//

#ifndef BI_INDEX_GRAPH_BUILDER_CUH
#define BI_INDEX_GRAPH_BUILDER_CUH

#include <cuda.h>
#include <vector>
#include <string>
#include <omp.h>
#include <atomic>
#include <mutex>
#include <numa.h>
#include <thread>
#include <condition_variable>
#include <numa.h>
#include "random_utils.h"
#include "hnswlib.h"
#include "distance_utils.h"
#include "common_utils.h"
#include "file_vector_reader.h"
#include "hnsw_extractor.h"
#include "defaults.h"
#include "gpu_distance_utils.cuh"
#include "cuda_utils.cuh"

using std::vector, std::string, std::pair;

template<typename vec_t, typename res_t, DistanceType disType>
class SingleGraphBuilder {
public:
    SingleGraphBuilder(int m, int efConstruction, const vector<int> &_indices, FileVectorReader<vec_t> &reader,
                       const string &tmpFilename, int nThread = 32, const int *orders = nullptr, bool isPruning = false)
            : n(_indices.size()), m(m), dim(reader.getDim()), tmpFilename(tmpFilename), nThread(nThread) {
        int ngpu;
        CUDA_GET_DEVICE_COUNT(ngpu);
        const int igpu = omp_get_thread_num() / ngpu;
        CHECK_CUDA_RETURN_CODE(cudaSetDevice(igpu));
        CHECK_CUDA_RETURN_CODE(cudaStreamCreate(&stream));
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
                    if (orders) {
#pragma omp parallel for num_threads(nThread) schedule(dynamic) proc_bind(master)
                        for (int i = 0; i < n; ++i) {
                            int j = orders[i];
                            assert(j < n);
                            assert(0 <= j);
                            alg.addPoint(vecs.data() + (size_t) j * dim, j);
                        }
                    } else {
#pragma omp parallel for num_threads(nThread) schedule(dynamic) proc_bind(master)
                        for (int i = 0; i < n; ++i) {
                            alg.addPoint(vecs.data() + (size_t) i * dim, i);
                        }
                    }
                    alg.saveIndex(tmpFilename);
                }
                AdjacencyExtractor extractor(tmpFilename);
                assert(extractor.getN() == n);
                assert(extractor.getM() == m);
                adj.resize(n * m);
                int _n, _m;
                extractor.extractLevel0(adj.data());
                if (!isPruning) {
                    return;
                }
                // todo refine
                CHECK_CUDA_RETURN_CODE(cudaSetDevice(igpu));
                pruningReduceLargeInDegree(0.5,vecs.data());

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

    ~SingleGraphBuilder() {
        CUDA_DESTROY_STREAM(stream);
    }

    [[nodiscard]] const vector<int> &getAdj() const {
        return adj;
    }

protected:
    int n;
    int m;
    int nThread;
    int dim;
    vector<int> indices;
    string tmpFilename;
    vector<int> adj;
    cudaStream_t stream;

    void pruningReduceLargeInDegree(float pruningRatio, const vec_t *vecs) {
        vector<int> outDegree(n);
        vector<int> inDegree(n);
        vector<std::pair<res_t, int>> adjDist((size_t) n * m);
        gpu_distance_utils::makeDistForAdjacency<vec_t, res_t, DistanceType::l2>(n, m, dim, adj.data(),
                                                                                 vecs, adjDist.data(), stream);
        vector<std::mutex> mtxs(n);
        vector<vector<pair<float, int>>> revAdj(n);
#pragma omp parallel for num_threads(nThread)
        for (int i = 0; i < n; ++i) {
            auto ad = adjDist.data() + (size_t) i * m;
            int j = 0;
            for (; j < m; ++j) {
                int t = adjDist[i * m + j].second;
                if (t < 0) {
                    break;
                }
                std::lock_guard l(mtxs[t]);
                revAdj[t].emplace_back(ad[j]);
            }
            outDegree[i] = j;
        }
#ifdef GRAPH_BUILDER_CUH_DEBUG
        size_t nEdgeBefore=std::accumulate(outDegree.begin(),outDegree.end(),0ll);
#endif
        std::fill(adj.begin(), adj.end(), -1);
#pragma omp parallel for
        for (int i = 0; i < n; ++i) {
            inDegree[i] = revAdj[i].size();
            std::sort(revAdj[i].begin(), revAdj[i].end());
        }
        const int startPos = std::max(1, m / 4);
        const int lower = std::max(1, m / 8);

#ifdef GRAPH_BUILDER_CUH_DEBUG
        vector<int> outDegreePruned(n);
#endif
#pragma omp parallel for num_threads(nThread)
        for (int i = 0; i < n; ++i) {
            auto ad = adjDist.data() + (size_t) i * m;
            std::sort(ad, ad + outDegree[i]);
            auto a = adj.data() + (size_t) i * m;
            int j = 0;
            for (; j < startPos && j < outDegree[i]; ++j) {
                a[j] = ad[j].second;
            }
//            vector<int> discard;
            for (int k=j; k < outDegree[i]; ++k) {
                auto v = ad[k].second;
                std::lock_guard l(mtxs[v]);
                if (inDegree[v] < m) {
                    a[j++] = v;
                } else if (RandomUtils::nextInt(0, inDegree[v]) >= m && RandomUtils::nextFloat(0, 1) < pruningRatio) {
                    --inDegree[v];
//                    discard.emplace_back(v);
                } else {
                    a[j++] = v;
                }
            }
            for (const auto &e: revAdj[i]) {
                if (j == m) { break; }
                if (inDegree[e.second] < lower) {
                    bool find = false;
                    for (int k = 0; k < j; ++k) {
                        if (a[k] == e.second) {
                            find = true;
                            break;
                        }
                    }
                    if (!find && RandomUtils::nextFloat(0, 1) > pruningRatio) {
                        std::lock_guard l(mtxs[e.second]);
                        if (inDegree[e.second] < lower && RandomUtils::nextInt(0, std::min(m,2*lower)) > inDegree[e.second]) {
                            a[j++]=e.second;
                            inDegree[e.second]++;
                        }
                    }
                }
            }
            std::sort(a,a+j);
#ifdef GRAPH_BUILDER_CUH_DEBUG
            outDegreePruned[i]=j;
#endif
        }
#ifdef GRAPH_BUILDER_CUH_DEBUG
        size_t nEdgeAfter=std::accumulate(outDegreePruned.begin(),outDegreePruned.end(),0ll);
        std::cout<<"nEdgeBefore: "<<nEdgeBefore<<", nEdgeAfter: "<<nEdgeAfter<<std::endl;
        std::cout<<"pruning ratio: "<<1-(double)nEdgeAfter/nEdgeBefore<<std::endl;
#endif
    }
};

// 为每个cls构建postlist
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
            vector<int> orders;
            {// 指明插入顺序
                int np = indices[c].size();
                orders.reserve(groups[c].size());
                vector<int> starts(np); // cls中每个postlist的起始位置
                vector<int> toInsert(np);
                vector<int> psSize(np);
                for (int i = 0; i < np; ++i) {
                    toInsert[i] = indices[c][i].size();
                    psSize[i] = toInsert[i];
                }
                starts[0] = 0;
                for (int i = 1; i < np; ++i) {
                    starts[i] = starts[i - 1] + psSize[i - 1];
                }
                for (int ip = 0; orders.size() < groups[c].size(); ip = (ip + 1) % np) {
                    if (toInsert[ip]) {
                        orders.push_back(starts[ip] + psSize[ip] - toInsert[ip]);
                        --toInsert[ip];
                    }
                }
                assert(std::accumulate(orders.begin(), orders.end(), 0ll) ==
                       (size_t) groups[c].size() * (groups[c].size() - 1) / 2);
            }
            string tf = omp_get_thread_num() == 0 ? tmpFilename1 : tmpFilename2;
            SingleGraphBuilder<vec_t, res_t, disType> builder(m, efConstruction, groups[c], reader, tf, 16,
                                                              orders.data(), true);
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
            assert(((uint32_t) csrValues.size()) == csrOffset[groups[c].size()]);
            {
                std::lock_guard<std::mutex> lock(mtx);
                out.seekp(adjOffset[c], out.beg);
//                out.write(reinterpret_cast<const char *>(adj.data()), adj.size() * sizeof(int));
                out.write((const char *) csrOffset.data(), sizeof(uint32_t) * csrOffset.size());
                out.write((const char *) csrValues.data(), sizeof(int) * csrValues.size());
                if (c != nCls - 1) {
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

    ~GraphBuilder() {
    }

protected:
    int n;
    int nCls;
    vector<vector<int>> groups;
    vector<vector<vector<int>>> indices; // (cls, subgroup,index)

    void readBaseCodes(const string &codeFilename) {
        groups.clear();
        std::ifstream in(codeFilename, std::ios::binary);
        auto read = [&in](auto &x) { in.read((char *) &x, sizeof(x)); };
        size_t groupOffset, codesOffset, subGroupOffset;
        read(n);
        in.seekg(sizeof(int), in.cur); // bytePerVec
        in.seekg(sizeof(size_t), in.cur); // 跳过groupSize
        read(groupOffset);
        read(codesOffset);
        read(subGroupOffset);
        in.seekg(groupOffset, in.beg);
        vector<int> clsSize;
        read(nCls);
        groups.resize(nCls);
        // read group size
        for (int c = 0; c < nCls; ++c) {
            int s;
            read(s);
            clsSize.push_back(s);
        }
        assert(std::accumulate(clsSize.begin(), clsSize.end(), 0) == n);
        // read group id
        for (int c = 0; c < nCls; ++c) {
            groups[c].resize(clsSize[c]);
            in.read(reinterpret_cast<char *>(groups[c].data()), sizeof(int) * clsSize[c]);
        }
        in.seekg(subGroupOffset, in.beg);
        int nPostlist;
        read(nPostlist);
        in.seekg(4, in.cur);//dim
        vector<int> nPostlistPerCls(nCls);
        in.read(reinterpret_cast<char *>(nPostlistPerCls.data()), sizeof(int) * nCls);
        assert(std::accumulate(nPostlistPerCls.begin(), nPostlistPerCls.end(), 0) == nPostlist);
        vector<int> postlistSize(nPostlist);
        in.read(reinterpret_cast<char *>(postlistSize.data()), sizeof(int) * nPostlist);
        assert(std::accumulate(postlistSize.begin(), postlistSize.end(), 0) == n);
        indices.resize(nCls);
        for (int c = 0; c < nCls; ++c) {
            auto &ind = indices[c];
            ind.resize(nPostlistPerCls[c]);
            int pstStart = 0;
            if (c) {
                pstStart = std::accumulate(nPostlistPerCls.data(), nPostlistPerCls.data() + c, 0);
            }
            int t = 0;
            for (int i = pstStart; i < pstStart + nPostlistPerCls[c]; ++i) {
                int s = postlistSize[i];
                ind[i - pstStart].assign(groups[c].data() + t, groups[c].data() + t + s);
                t += s;
            }
        }
        // check
        int t = 0;
        for (int c = 0; c < nCls; ++c) {
            auto &ind = indices[c];
            for (int i = 0; i < ind.size(); ++i) {
                assert(ind[i].size() == postlistSize[t]);
                ++t;
            }
        }
    }
};

#endif //BI_INDEX_GRAPH_BUILDER_CUH
