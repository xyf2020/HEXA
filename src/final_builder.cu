//
// Created by xuyifei on 25-9-24.
//
#include <omp.h>
#include <queue>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <string>
#include <fstream>
#include "final.h"
#include "file_vector_reader.h"
#include "random_utils.h"
#include "kmeans.cuh"
#include "kernels.cuh"
#include "evaluator.h"
#include "gnn_descent.cuh"
#include "common_utils.h"

namespace final_ns {
    template<typename vec_t>
    IndexBuilder<vec_t>::IndexBuilder(const string &dataFilename, unsigned nGraph, unsigned elePerPostList,
                                      unsigned out_degree, const vector<unsigned> &dev_list, float maxAlpha,
                                      unsigned ext_degree): dataFilename(dataFilename), nGraph(nGraph),
                                                            elePerPostList(elePerPostList), dev_list(dev_list),
                                                            out_degree(out_degree), ext_degree(ext_degree) {
        FileVectorReader<vec_t> reader(dataFilename);
        dim = reader.getDim();
        n = reader.getN();
        vector<unsigned> secNearGraph(n);
        // 使用kmeans为graph分组，下面首先采样
        {
            vector<float> kData;
            if (n <= 1'000'000) {
                kData.resize(n * dim);
                std::ifstream in(dataFilename, std::ios::binary);
                in.seekg(8, std::ifstream::beg);
                vector<vec_t> tmp;
                tmp.resize(n * dim);
                in.read((char *) tmp.data(), sizeof(vec_t) * n * dim);
#pragma omp parallel for
                for (unsigned i = 0; i < n; ++i) {
                    const vec_t *p1 = tmp.data() + i * dim;
                    float *p2 = kData.data() + i * dim;
                    for (unsigned d = 0; d < dim; ++d) {
                        p2[d] = static_cast<float>(p1[d]);
                    }
                }
            } else {
                constexpr unsigned m = 1'000'000;
                vector<unsigned> index(m);
                RandomUtils::sampleInteger(index, n, m);
                std::sort(index.begin(), index.end());
                assert(index.size() == m);
                kData.resize(m * dim);
                std::cout << "start to load vec" << std::endl;
                Timer timer;
                timer.start();
                reader.batchRegister(omp_get_max_threads());
#pragma omp parallel
                {
                    vector<unsigned> thrIndices;
                    thrIndices.reserve(32);
                    vector<vec_t> tmp;
                    vector<unsigned> tmp2;
                    tmp.resize(32 * dim);
                    for (unsigned i = omp_get_thread_num(); i < m; i += omp_get_num_threads()) {
                        thrIndices.push_back(index[i]);
                        tmp2.push_back(i);
                        if (thrIndices.size() == 32 || i + omp_get_num_threads() >= m) {
                            reader.readVectors(omp_get_thread_num(), thrIndices, tmp.data());
                            for (unsigned j = 0; j < thrIndices.size(); ++j) {
                                const vec_t *p1 = tmp.data() + j * dim;
                                float *p2 = kData.data() + tmp2[j] * dim;
                                if constexpr (std::is_same_v<vec_t, float>) {
                                    memcpy(p2, p1, sizeof(float) * dim);
                                } else {
                                    for (unsigned d = 0; d < dim; ++d) {
                                        p2[d] = static_cast<float>(p1[d]);
                                    }
                                }
                            }
                            thrIndices.clear();
                            tmp2.clear();
                        }
                    }
                }
                reader.batchDeregister();
                timer.stop();
                std::cout << "random sample " << m << " points, done. timer cost: " << timer.formatted_time()
                          << std::endl;
            }
            Timer timer;
            timer.start();
            FastKmeans kmeans(kData.size() / dim, dim, nGraph, kData.data(), 0, 0);
            kmeans.iterate(25);
            topCentroids.resize(nGraph * dim);
            kmeans.getCentroids(topCentroids.data());
            vector<unsigned> node_to_graph(n);
            if (n == kData.size() / dim) {
                kmeans.getAssign((int *) node_to_graph.data(), nullptr, nullptr);
            } else {
                unsigned perThreadSize = NUM_ITER(n, dev_list.size());
#pragma omp parallel num_threads(dev_list.size())
                {
                    std::ifstream in(dataFilename, std::ios::binary);
                    in.seekg(8, std::ifstream::beg);
                    unsigned tid = omp_get_thread_num();
                    CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_list[tid]));
                    unsigned tStart = perThreadSize * tid;
                    unsigned tEnd = std::min(tStart + perThreadSize, n);
                    cublasLtHandle_t handle1;
                    CHECK_CUBLAS_STATUS(cublasLtCreate(&handle1));
                    cudaStream_t stream;
                    CHECK_CUDA_RETURN_CODE(cudaStreamCreate(&stream));
                    float *devCentroidsRow, *devCentroidsCol, *devDataRow;
                    unsigned *devIndices;
                    unsigned *devSecIndices;
                    constexpr size_t blockSize = 100'000;
                    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devIndices, blockSize * sizeof(unsigned)));
                    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devSecIndices, blockSize * sizeof(unsigned)));
                    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCentroidsRow, nGraph * dim * sizeof(float)));
                    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCentroidsCol, nGraph * dim * sizeof(float)));
                    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devDataRow, blockSize * dim * sizeof(float)));
                    CHECK_CUDA_RETURN_CODE(
                            cudaMemcpyAsync(devCentroidsRow, topCentroids.data(), sizeof(float) * nGraph * dim,
                                            cudaMemcpyHostToDevice, stream));
                    devTranspose(nGraph, dim, devCentroidsRow, devCentroidsCol, handle1, stream);
                    vector<vec_t> tmp(blockSize * dim);
                    vector<float> fVec(blockSize * dim);
                    FOREACH_BLOCK(bStart, bEnd, tEnd - tStart, blockSize) {
                        int bs = bEnd - bStart;
                        in.seekg(sizeof(vec_t) * (bStart + tStart) * dim + 8, in.beg);
                        if constexpr (std::is_same_v<vec_t, float>) {
                            in.read((char *) fVec.data(), sizeof(float) * bs * dim);
                        } else {
                            in.read((char *) tmp.data(), sizeof(vec_t) * bs * dim);
                            for (size_t i = 0; i < bs * dim; ++i) {
                                fVec[i] = static_cast<float>(tmp[i]);
                            }
                        }
                        CHECK_CUDA_RETURN_CODE(
                                cudaMemcpyAsync(devDataRow, fVec.data(), sizeof(float) * bs * dim,
                                                cudaMemcpyHostToDevice, stream));
                        kernel_ns::distance_computing::getNearestTwo<unsigned><<<NUM_ITER(bs, 2), dim3(32, 2),
                                sizeof(float) * dim *
                                2, stream>>>(dim, nGraph, bs, devDataRow, devCentroidsCol, devIndices, nullptr, devSecIndices, nullptr);
                        CHECK_CUDA_RETURN_CODE(
                                cudaMemcpyAsync(node_to_graph.data() + tStart + bStart, devIndices,
                                                bs * sizeof(unsigned),
                                                cudaMemcpyDeviceToHost, stream));
                        CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(secNearGraph.data() + tStart + bStart, devSecIndices,
                                                               bs * sizeof(unsigned), cudaMemcpyDeviceToHost, stream));
                        CUDA_SYNC_STREAM(stream);
                    }
                    CUDA_FREE_ALL(devCentroidsRow, devCentroidsCol, devDataRow, devIndices, devSecIndices);
                    CHECK_CUDA_RETURN_CODE(cudaStreamDestroy(stream));
                    CHECK_CUBLAS_STATUS(cublasLtDestroy(handle1));
                }
            }
            node_of_graph.resize(nGraph);
            for (unsigned i = 0; i < n; ++i) {
                node_of_graph[node_to_graph[i]].push_back(i);
            }
            std::cout << "size of each sub graph: ";
            for (unsigned i = 0; i < nGraph; ++i) {
                assert(node_of_graph[i].size() <= 4'000'000);
                assert(node_of_graph[i].size() >= 100'000);
                std::cout << node_of_graph[i].size() << " ";
            }
            std::cout << std::endl;
            timer.stop();
            std::cout << "assign nodes for sub-graph done, time cost: " << timer.formatted_time() << std::endl;
        }
        // 下面对每个graph的节点聚类并构建graph
        Timer timer;
        timer.start();
        adjValues.resize(nGraph);
        adjOffsets.resize(nGraph);
        if (ext_degree) {
            extAdj.resize(nGraph);
        }
        eps_by_sec_graph.resize(nGraph);
        n_postlist_per_graph.resize(nGraph);
#pragma omp parallel for
        for (unsigned i = 0; i < nGraph; ++i) {
            std::sort(node_of_graph[i].begin(), node_of_graph[i].end());
        }
        unsigned nInnerThread = omp_get_max_threads() / dev_list.size();
        assert(nInnerThread >= 1);
        omp_set_nested(1);
        reader.batchRegister(omp_get_max_threads());
        vector<cudaStream_t> streams(dev_list.size());
        for (unsigned i = 0; i < dev_list.size(); ++i) {
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_list[i]));
            CHECK_CUDA_RETURN_CODE(cudaStreamCreate(&(streams[i])));
        }
        vector<vector<unsigned >> eps_by_sec_graph_pst(nGraph);
#pragma omp parallel for num_threads(dev_list.size())
        for (unsigned g = 0; g < nGraph; ++g) {
            auto &nodes = node_of_graph[g];
            unsigned outer_tid = omp_get_thread_num();
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_list[omp_get_thread_num()]));
            // load data
            vector<float> gData(nodes.size() * dim);
#pragma omp parallel num_threads(nInnerThread)
            {
                unsigned inner_tid = omp_get_thread_num();
                unsigned global_tid = inner_tid + outer_tid * nInnerThread;
                int ctx = global_tid;
                vector<vec_t> tmp1(16 * dim);
                vector<unsigned> tmp2; // global id
                vector<unsigned> tmp3; // in graph id
                tmp2.reserve(16);
                tmp3.reserve(16);
                for (unsigned i = inner_tid; i < nodes.size(); i += nInnerThread) {
                    tmp2.push_back(nodes[i]);
                    tmp3.push_back(i);
                    if (tmp2.size() == 16 || i + nInnerThread >= nodes.size()) {
                        reader.readVectors(ctx, tmp2, tmp1.data());
                        for (unsigned j = 0; j < tmp3.size(); ++j) {
                            const vec_t *p1 = tmp1.data() + j * dim;
                            float *p2 = gData.data() + tmp3[j] * dim;
                            if constexpr (std::is_same_v<vec_t, float>) {
                                memcpy(p2, p1, sizeof(float) * dim);
                            } else {
                                for (unsigned d = 0; d < dim; ++d) {
                                    p2[d] = static_cast<float>(p1[d]);
                                }
                            }
                        }
                        tmp2.clear();
                        tmp3.clear();
                    }
                }
            } // 加载向量到gData
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_list[omp_get_thread_num()]));
            unsigned n_postlist = nodes.size() / elePerPostList;
            n_postlist = std::min(std::max((int) dim - (int) nGraph + 2, (int) n_postlist), (int) (n_postlist * 1.5));
            n_postlist_per_graph[g] = n_postlist;
            vector<unsigned> node_to_post(nodes.size()); // graph 内node到最近的postlist的映射，元素是postlist id
            vector<float> node_to_post_dist(nodes.size()); // graph 内node到postlist距离
            vector<unsigned> post_sizes(n_postlist);
            vector<vector<std::pair<float, unsigned>>> node_dist_of_post(n_postlist);
            {
                FastKmeans kmeans(nodes.size(), dim, n_postlist, gData.data(), streams[outer_tid], dev_list[outer_tid]);
                kmeans.iterate(20);
                kmeans.getAssign((int *) node_to_post.data(), node_to_post_dist.data(), (int *) post_sizes.data());
                for (unsigned i = 0; i < n_postlist; ++i) {
                    node_dist_of_post[i].reserve(post_sizes[i]);
                }
                for (unsigned i = 0; i < nodes.size(); ++i) {
                    node_dist_of_post[node_to_post[i]].emplace_back(node_to_post_dist[i], i);
                }
#pragma omp parallel for num_threads(nInnerThread)
                for (unsigned i = 0; i < n_postlist; ++i) {
                    std::sort(node_dist_of_post[i].begin(), node_dist_of_post[i].end());
                }
            }
            auto mm = std::minmax_element(post_sizes.begin(), post_sizes.end());
            std::cout << "post of graph " << g << ", min: " << *(mm.first) << ", max: " << *(mm.second) << std::endl;
            vector<unsigned> new_local_node_order; // 记录了reorder的local node id。索引下标是新的id，元素是旧的id
            vector<unsigned> new_postlist_to_local_node_offset(1,
                                                               n_postlist); // 在新的节点序列中，前n_postlist对应每个list的中心节点。接下来一次把每个list的节点依次写入。所以说，offset的第0个元素位置是n_postlist
            new_postlist_to_local_node_offset.reserve(n_postlist + 1);
            new_local_node_order.reserve(nodes.size());
            vector<unsigned> node_to_pst(n_postlist);
            node_to_pst.reserve(nodes.size());
            std::iota(node_to_pst.data(), node_to_pst.data() + n_postlist, 0);
            for (unsigned i = 0; i < n_postlist; ++i) {
                new_local_node_order.emplace_back(node_dist_of_post[i].front().second);
            }
            for (unsigned i = 0; i < n_postlist; ++i) {
                for (unsigned j = 1; j < node_dist_of_post[i].size(); ++j) {
                    new_local_node_order.emplace_back(node_dist_of_post[i][j].second);
                }
                node_to_pst.resize(node_to_pst.size() + node_dist_of_post[i].size() - 1, i);
                new_postlist_to_local_node_offset.emplace_back(new_local_node_order.size());
            }
            assert(new_postlist_to_local_node_offset.back() == nodes.size());
            {
                vector<unsigned> new_global_node(nodes.size()); // 这里边装的是新的顺序的全局 node id
                for (unsigned i = 0; i < nodes.size(); ++i) {
                    new_global_node[i] = nodes[new_local_node_order[i]];
                }
                nodes = std::move(new_global_node);
            }
            std::cout << "starting to build graph: " << g << std::endl;
            // 重新排列向量数据
            vector<float> gData_reordered(nodes.size() * dim);
#pragma omp parallel for num_threads(nInnerThread) schedule(static, 100)
            for (unsigned i = 0; i < nodes.size(); ++i) {
                memcpy(gData_reordered.data() + i * dim, gData.data() + new_local_node_order[i] * dim,
                       dim * sizeof(float));
            }
            {
                gnn_descent::GNNDescent gnnDescent(out_degree, nodes.size(), dim, dev_list[omp_get_thread_num()],
                                                   gData_reordered.data(),
                                                   ((maxAlpha >= 1.1f && maxAlpha < 5.0f) ? topCentroids.data()
                                                                                          : nullptr), nGraph, g,
                                                   maxAlpha, nInnerThread);
                gnnDescent.buildGraph(10);
                vector<unsigned> eps(n_postlist);
                std::iota(eps.data(), eps.data() + n_postlist, 0);
                for (unsigned i = 0; i < n_postlist; ++i) {
                    eps.resize(new_postlist_to_local_node_offset[i + 1], i);
                }
                gnnDescent.nsgPruning(eps.data(), 2, true, ext_degree > 0 && ext_degree < out_degree / 2);
                {
                    // 之前计算得到的secNearGraph数组按照原始顺序，下面将其中的元素提取出来，按照当前graph的local顺序排列，得到当前local中的secNearGraph
                    vector<vector<unsigned>> sec_near_of_graph_local(nGraph);
                    for (auto &x: sec_near_of_graph_local) {
                        x.reserve(nodes.size() / nGraph);
                    }
                    for (unsigned i = 0; i < nodes.size(); ++i) {
                        sec_near_of_graph_local[secNearGraph[nodes[i]]].push_back(i);
                    }
                    eps_by_sec_graph[g].resize(nGraph);
                    vector<bool> needProcessLater(nGraph, false);
#pragma omp parallel for num_threads(nInnerThread) schedule(dynamic)
                    for (unsigned i = 0; i < nGraph; ++i) {
                        if (i == g) {
                            eps_by_sec_graph[g][i] = ~0u;
                        } else if (sec_near_of_graph_local[i].empty()) {
                            eps_by_sec_graph[g][i] = ~0u;
                        } else if (sec_near_of_graph_local[i].size() <= 2) {
                            eps_by_sec_graph[g][i] = sec_near_of_graph_local[i].front();
                        } else if (sec_near_of_graph_local[i].size() <=
                                   std::max((unsigned) nodes.size() / n_postlist, (unsigned) (nodes.size() / nGraph))) {
                            vector<float> ctr(dim, 0.0f);
                            for (auto j: sec_near_of_graph_local[i]) {
                                for (unsigned d = 0; d < dim; ++d) {
                                    ctr[d] += gData_reordered[j * dim + d];
                                }
                            }
                            for (unsigned d = 0; d < dim; ++d) {
                                ctr[d] /= sec_near_of_graph_local[i].size();
                            }
                            distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier querier(dim,
                                                                                                                   ctr.data());
                            unsigned nearId;
                            float nearDist = FLT_MAX;
                            for (auto j: sec_near_of_graph_local[i]) {
                                float dst = querier(gData_reordered.data() + j * dim);
                                if (dst < nearDist) {
                                    nearDist = dst;
                                    nearId = j;
                                }
                            }
                            eps_by_sec_graph[g][i] = nearId;
                        } else {
                            needProcessLater[i] = true;
                        }
                    }
                    vector<unsigned> idProcessLater;
                    idProcessLater.reserve(nGraph);
                    for (unsigned i = 0; i < nGraph; ++i) {
                        if (needProcessLater[i]) {
                            idProcessLater.emplace_back(i);
                        }
                    }
                    eps_by_sec_graph_pst[g].resize(idProcessLater.size() * n_postlist, ~0u);
#pragma omp parallel for num_threads(nInnerThread)
                    for (unsigned i = 0; i < idProcessLater.size(); ++i) {
                        auto j = idProcessLater[i];
                        eps_by_sec_graph[g][j] = 0x8000'0000 + i * n_postlist;
                        vector<vector<float>> ctrs(n_postlist);
                        for (auto &x: ctrs) {
                            x.resize(dim, 0.0f);
                        }
                        vector<vector<unsigned >> local_pst_to_node(n_postlist);
                        for (auto &x: sec_near_of_graph_local[j]) {
                            auto p = node_to_pst[x];
                            local_pst_to_node[p].emplace_back(x);
                            for (unsigned d = 0; d < dim; ++d) {
                                ctrs[p][d] += gData_reordered[x * dim + d];
                            }
                        }
                        for (unsigned p = 0; p < n_postlist; ++p) {
                            if (local_pst_to_node[p].empty()) {
//                                eps_by_sec_graph_pst[g][i * n_postlist + p] = ~0u;
                            } else if (local_pst_to_node[p].size() <= 3) {
                                eps_by_sec_graph_pst[g][i * n_postlist + p] = local_pst_to_node[p].front();
                            } else {
                                for (unsigned d = 0; d < dim; ++d) {
                                    ctrs[p][d] /= local_pst_to_node[p].size();
                                }
                                distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier qur(dim,
                                                                                                                   ctrs[p].data());
                                float nearDist = FLT_MAX;
                                unsigned nearIdLocal;
                                for (auto x: local_pst_to_node[p]) {
                                    float dst = qur(gData_reordered.data() + x * dim);
                                    if (dst < nearDist) {
                                        nearDist = dst;
                                        nearIdLocal = x;
                                    }
                                }
                                eps_by_sec_graph_pst[g][i * n_postlist + p] = nearIdLocal;
                            }
                        }
                    }
                }
                adjOffsets[g].resize(nodes.size() + 1);
                gnnDescent.nsgPruningSync();
                gnnDescent.getOffsetIndexedGraph(adjValues[g], adjOffsets[g].data(), n_postlist);
                if (ext_degree) {
                    extAdj[g].resize(ext_degree * nodes.size());
                    gnnDescent.getExtGraph(ext_degree, extAdj[g].data());
                }
                vector<unsigned> new_to_old(nodes.size(), ~0u), old_to_new(nodes.size(), ~0u);
                unsigned p1 = 0, p2 = n_postlist;
                std::iota(new_to_old.data(), new_to_old.data() + n_postlist, 0);
                std::iota(old_to_new.data(), old_to_new.data() + n_postlist, 0);
                unsigned t = n_postlist;
                while (p2 < nodes.size()) {
                    auto x = new_to_old[p1++];
                    for (unsigned i = adjOffsets[g][x]; i < adjOffsets[g][x + 1]; ++i) {
                        auto y = adjValues[g][i];
                        if (old_to_new[y] == ~0u) {
                            new_to_old[p2] = y;
                            old_to_new[y] = p2;
                            ++p2;
                        }
                    }
                    if (p1 == p2 && p1 < nodes.size()) {
                        for (; t < nodes.size(); ++t) {
                            if (old_to_new[t] == ~0u) {
                                new_to_old[p2] = t;
                                old_to_new[t] = p2;
                                ++p2;
                                break;
                            }
                        }
                    }
                }
                t = nodes.size();
#pragma omp parallel sections num_threads(nInnerThread)
                {
#pragma omp section
                    {
                        for (auto &x: eps_by_sec_graph[g]) {
                            if (x < t) {
                                x = old_to_new[x];
                            }
                        }
                        for (auto &x: eps_by_sec_graph_pst[g]) {
                            if (x < t) { x = old_to_new[x]; }
                        }
                    }
#pragma omp section
                    {
                        vector<unsigned> nodes1;
                        nodes1.reserve(nodes.size());
                        for (unsigned i = 0; i < nodes.size(); ++i) {
                            nodes1.emplace_back(nodes[new_to_old[i]]);
                        }
                        nodes = std::move(nodes1);
                    }
#pragma omp section
                    {
                        gnnDescent.reorder(old_to_new.data());
                        gnnDescent.getOffsetIndexedGraph(adjValues[g], adjOffsets[g].data(), n_postlist);
                    }
                }
            }

            std::cout << "build graph: " << g << " done!" << std::endl;
        }
        for (unsigned g = 0; g < nGraph; ++g) {
            unsigned t = eps_by_sec_graph_pst_linear.size();
            unsigned t1 = 0;
            for (unsigned i = 0; i < nGraph; ++i) {
                if (eps_by_sec_graph[g][i] >= 0x8000'0000 && eps_by_sec_graph[g][i] != ~0u) {
                    eps_by_sec_graph[g][i] += t;
                    ++t1;
                }
            }
            if (t1 * n_postlist_per_graph[g] != eps_by_sec_graph_pst[g].size()) {
                std::cout << "EEE";
            }
            eps_by_sec_graph_pst_linear.insert(eps_by_sec_graph_pst_linear.end(), eps_by_sec_graph_pst[g].begin(),
                                               eps_by_sec_graph_pst[g].end());
        }
        std::cout << *std::max_element((int *) eps_by_sec_graph_pst_linear.data(),
                                       (int *) eps_by_sec_graph_pst_linear.data() + eps_by_sec_graph_pst_linear.size())
                  << std::endl;
        std::cout << "#eps by graph & pst: " << eps_by_sec_graph_pst_linear.size() << std::endl;
        timer.stop();
        std::cout << "build postlist done!, time cost: " << timer.formatted_time() << std::endl;
        for (unsigned i = 0; i < dev_list.size(); ++i) {
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_list[i]));
            CHECK_CUDA_RETURN_CODE(cudaStreamDestroy((streams[i])));
        }
        streams.clear();
        reader.batchDeregister();
        n_total_postlist = std::accumulate(n_postlist_per_graph.begin(), n_postlist_per_graph.end(), 0);
        std::cout << "total " << n_total_postlist << " postlists" <<
                  std::endl;
    }

    template<typename vec_t>
    void IndexBuilder<vec_t>::saveIndex(const std::string &indexFilename) {
        std::ofstream out(indexFilename, std::ios::binary);
        auto write = [&out](const auto &x) {
            out.write((const char *) (&x), sizeof(x));
        };
        write(nGraph);
        write(n);
        write(dim);
        write(out_degree);
        write(n_total_postlist);
        write(ext_degree);
        auto p1 = out.tellp();
        // 下面写入nGraph个数字，表示每个图有多少个node
        for (unsigned i = 0; i < nGraph; ++i) {
            write((unsigned) node_of_graph[i].size());
        }
        // 下面写入nGraph个整数，表示每个graph中postlist的数目
        out.write((const char *) n_postlist_per_graph.data(), n_postlist_per_graph.size() * sizeof(unsigned));
        // 下面写入n个数字,表示node id
        for (unsigned i = 0; i < nGraph; ++i) {
            out.write((const char *) node_of_graph[i].data(), node_of_graph[i].size() * sizeof(unsigned));
        }
        auto p2 = out.tellp();
        if (p2 - p1 != nGraph * sizeof(unsigned) * 2 + n * sizeof(unsigned)) {
            std::cout << "Error! p2-p1" << std::endl;
            assert(false);
        }
        // 下面写如每个graph的中心的向量
        out.write((const char *) topCentroids.data(), sizeof(float) * topCentroids.size());
        // 下面写入每个graph的adjOffset和adjValues.先写offset再写value
        for (unsigned i = 0; i < nGraph; ++i) {
            out.write((const char *) adjOffsets[i].data(), adjOffsets[i].size() * sizeof(unsigned));
            out.write((const char *) adjValues[i].data(), adjValues[i].size() * sizeof(unsigned));
        }
        auto p3 = out.tellp();
        size_t n_edge = std::accumulate(adjOffsets.begin(), adjOffsets.end(), 0ul,
                                        [](size_t acc, const vector<unsigned> &x) {
                                            return acc + x.back();
                                        });
        std::cout << "total average out_degree: " << (double) n_edge / n << std::endl;
        if (p3 - p2 != sizeof(unsigned) * (n + nGraph) + sizeof(unsigned) *
                                                         n_edge + sizeof(float) * nGraph * dim) {
            std::cout << "Error! p3-p2" << std::endl;
            assert(false);
        }
        for (unsigned i = 0; i < nGraph; ++i) {
            assert(eps_by_sec_graph[i].size() == nGraph);
            out.write((const char *) eps_by_sec_graph[i].data(), nGraph * sizeof(unsigned));
        }
        auto p4 = out.tellp();
        if (p4 - p3 != sizeof(unsigned) * nGraph * nGraph) {
            std::cout << "Error! p3-p2" << std::endl;
            assert(false);
        }
        write((unsigned) eps_by_sec_graph_pst_linear.size());
        out.write((const char *) eps_by_sec_graph_pst_linear.data(),
                  sizeof(unsigned) * eps_by_sec_graph_pst_linear.size());
        if (ext_degree) {
            for (const auto &x: extAdj) {
                out.write((const char *) x.data(), sizeof(unsigned) * x.size());
            }
        }
        out.flush();
        out.seekp(0, out.end);
        std::cout << "save index done, file size: " << (double) (out.tellp() / 1024) / 1024 / 1024 << "GB" << std::endl;
    }

}

template class final_ns::IndexBuilder<float>;
template class final_ns::IndexBuilder<uint8_t>;
template class final_ns::IndexBuilder<int8_t>;