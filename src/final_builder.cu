//
// Created by xuyifei on 25-9-24.
//
#include <omp.h>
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

namespace final_ns {
    template<typename vec_t>
    IndexBuilder<vec_t>::IndexBuilder(const string &dataFilename, unsigned nGraph, unsigned elePerPostList,
                                      unsigned out_degree, const vector<unsigned> &dev_list)
            : dataFilename(dataFilename), nGraph(nGraph), elePerPostList(elePerPostList), dev_list(dev_list),
              out_degree(out_degree) {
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
            FastKmeans kmeans(kData.size() / dim, dim, nGraph, kData.data(), 0);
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
        node_of_postlist.resize(nGraph);
        postlist_centroids.resize(nGraph);
        adj_of_graph.resize(nGraph);
        eps_by_sec_graph.resize(nGraph);
//        vector<unsigned> adj_of_graph(nGraph);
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
            }
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_list[omp_get_thread_num()]));
            unsigned n_postlist_of_graph = nodes.size() / elePerPostList;
            vector<unsigned> node_to_post_local(nodes.size());
            vector<unsigned> post_sizes(n_postlist_of_graph);
            vector<vector<std::pair<float, unsigned>>> node_dist_of_post(n_postlist_of_graph);
            postlist_centroids[g].resize(n_postlist_of_graph * dim);
            {
                vector<float> tmpCtr(n_postlist_of_graph * dim);
                FastKmeans kmeans(nodes.size(), dim, n_postlist_of_graph, gData.data(), streams[outer_tid]);
                kmeans.iterate(20);
                kmeans.getCentroids(tmpCtr.data());
                vector<std::pair<float, unsigned>> tmp(n_postlist_of_graph);
                distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier querier(dim,
                                                                                                       topCentroids.data() +
                                                                                                       g * dim);
#pragma omp parallel for num_threads(nInnerThread)
                for (unsigned i = 0; i < n_postlist_of_graph; ++i) {
                    tmp[i].second = i;
                    tmp[i].first = querier(tmpCtr.data() + i * dim);
                }
                std::sort(tmp.begin(), tmp.end());
                for (unsigned i = 0; i < n_postlist_of_graph; ++i) {
                    memcpy(postlist_centroids[g].data() + i * dim, tmpCtr.data() + tmp[i].second * dim,
                           dim * sizeof(float));
                }
                kmeans.setCentroids(postlist_centroids[g].data());
//                kmeans.getCentroids(postlist_centroids[g].data());
                vector<float> node_to_post_local_dist(nodes.size());
                kmeans.getAssign((int *) node_to_post_local.data(), node_to_post_local_dist.data(),
                                 (int *) post_sizes.data());
                for (unsigned i = 0; i < n_postlist_of_graph; ++i) {
                    node_dist_of_post[i].reserve(post_sizes[i]);
                }
                for (unsigned i = 0; i < nodes.size(); ++i) {
                    node_dist_of_post[node_to_post_local[i]].emplace_back(node_to_post_local_dist[i], i);
                }
#pragma omp parallel for num_threads(nInnerThread)
                for (unsigned i = 0; i < n_postlist_of_graph; ++i) {
                    std::sort(node_dist_of_post[i].begin(), node_dist_of_post[i].end());
                }
            }
            auto &node_of_postlist_local = node_of_postlist[g];
            node_of_postlist_local.resize(n_postlist_of_graph);
#pragma omp parallel for num_threads(nInnerThread)
            for (unsigned i = 0; i < n_postlist_of_graph; ++i) {
                auto &l = node_of_postlist_local[i];
                l.reserve(post_sizes[i]);
                for (auto &e: node_dist_of_post[i]) {
                    l.emplace_back(nodes[e.second]);
                }
            }
            auto mm = std::minmax_element(post_sizes.begin(), post_sizes.end());
            std::cout << "post of graph " << g << ", min: " << *(mm.first) << ", max: " << *(mm.second) << std::endl;
            // 下面整理node_of_graph,使之顺序与node_of_postlist相同.
            for (unsigned i = 0, t = 0; i < n_postlist_of_graph; t += node_of_postlist_local[i++].size()) {
                memcpy(nodes.data() + t, node_of_postlist_local[i].data(),
                       sizeof(int) * node_of_postlist_local[i].size());
            }
            std::cout << "starting to build graph: " << g << std::endl;
            // 重新排列数据
            vector<float> gData_reordered(nodes.size() * dim);
            vector<unsigned> offset(1, 0);
            offset.reserve(n_postlist_of_graph);
            for (auto &x: node_dist_of_post) {
                offset.push_back(offset.back() + x.size());
            }
            assert(offset.back() == nodes.size());
#pragma omp parallel for num_threads(nInnerThread)
            for (unsigned i = 0; i < n_postlist_of_graph; ++i) {
                for (unsigned j = 0; j < node_dist_of_post[i].size(); ++j) {
                    assert((offset[i] + j) < nodes.size());
                    memcpy(gData_reordered.data() + dim * (offset[i] + j),
                           gData.data() + (size_t) node_dist_of_post[i][j].second * dim, sizeof(float) * dim);
                }
            }
            {
                adj_of_graph[g].resize(nodes.size() * out_degree);
                gnn_descent::GNNDescent gnnDescent(out_degree, nodes.size(), dim, dev_list[omp_get_thread_num()],
                                                   gData_reordered.data());
                gnnDescent.buildGraph(10);
                vector<unsigned> eps;
                eps.reserve(nodes.size() + 1);
                for (unsigned i = 0; i < n_postlist_of_graph; ++i) {
                    eps.resize(eps.size() + node_dist_of_post[i].size(), i);
                }
                gnnDescent.nsgPruning(eps.data(), 2, true);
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
#pragma omp parallel for num_threads(nInnerThread) schedule(dynamic)
                    for (unsigned i = 0; i < nGraph; ++i) {
                        if (i == g) {
                            eps_by_sec_graph[g][i] = ~0u;
                        } else if (sec_near_of_graph_local[i].empty()) {
                            eps_by_sec_graph[g][i] = ~0u;
                        } else if (sec_near_of_graph_local[i].size() <= 2) {
                            eps_by_sec_graph[g][i] = sec_near_of_graph_local[i].front();
                        } else {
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
                        }
                    }
                }
                gnnDescent.nsgPruningSync();
                gnnDescent.getGraph(adj_of_graph[g].data());
            }
            std::cout << "build graph: " << g << " done!" << std::endl;
        }
        for (unsigned i = 0; i < dev_list.size(); ++i) {
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_list[i]));
            CHECK_CUDA_RETURN_CODE(cudaStreamDestroy((streams[i])));
        }
        streams.clear();
        reader.batchDeregister();
        timer.stop();
        std::cout << "build postlist done!, time cost: " << timer.formatted_time() << std::endl;
        std::cout << "start to build top graph" << std::endl;
        n_total_postlist = 0;
        for (const auto &x: postlist_centroids) {
            n_total_postlist += x.size() / dim;
        }
        std::cout << "total " << n_total_postlist << " postlists" << std::endl;
        vector<float> all_postlist_centroids(n_total_postlist * dim);
        for (unsigned i = 0, j = 0; i < nGraph; j += postlist_centroids[i++].size() / dim) {
            memcpy(all_postlist_centroids.data() + j * dim, postlist_centroids[i].data(),
                   sizeof(float) * postlist_centroids.size());
        }
        {
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_list[0]));
            gnn_descent::GNNDescent gnnDescent(out_degree, n_total_postlist, dim, dev_list[0],
                                               all_postlist_centroids.data());
            gnnDescent.buildGraph(10);
            gnnDescent.reversePruning(1.0f);
            topAdj.resize(n_total_postlist * out_degree);
            gnnDescent.getGraph(topAdj.data());
        }
        std::cout << "build top adj done" << std::endl;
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
        // 下面写入nGraph个数字，表示每个图有多少个postlist
        auto p1 = out.tellp();
        for (unsigned i = 0; i < nGraph; ++i) {
            write((unsigned) node_of_postlist[i].size());
        }
        // 下面写入n_total_postlist个数字，表示每个postlist有多少个node
        for (unsigned i = 0; i < nGraph; ++i) {
            for (unsigned j = 0; j < node_of_postlist[i].size(); ++j) {
                write((unsigned) node_of_postlist[i][j].size());
            }
        }
        // 下面写入n个数字，表示node的id
        for (const auto &x: node_of_graph) {
            out.write((const char *) x.data(), sizeof(int) * x.size());
        }
        // 下面写入n_total_postlist个向量
        for (const auto &x: postlist_centroids) {
            out.write((const char *) x.data(), sizeof(float) * x.size());
        }
        // 写入topAdj
        out.write((const char *) topAdj.data(), sizeof(unsigned) * topAdj.size());
        auto p2 = out.tellp();
        if (p2 - p1 != sizeof(unsigned) * nGraph + sizeof(unsigned) * n_total_postlist + sizeof(unsigned) * n +
                       sizeof(float) * n_total_postlist * dim + sizeof(unsigned) * n_total_postlist * out_degree) {
            std::cout << "Error! p2-p1" << std::endl;
            assert(false);
        }
        // 下面写如每个graph的中心的向量
        out.write((const char *) topCentroids.data(), sizeof(float) * topCentroids.size());
        // 下面写入每个graph的adj
        for (unsigned i = 0; i < nGraph; ++i) {
            out.write((const char *) adj_of_graph[i].data(), adj_of_graph[i].size() * sizeof(unsigned));
        }
        auto p3 = out.tellp();
        if (p3 - p2 != sizeof(unsigned) * n * out_degree + sizeof(float) * nGraph * dim) {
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
        std::cout << "save index done" << std::endl;
    }
}

template
class final_ns::IndexBuilder<float>;