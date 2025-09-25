//
// Created by xuyifei on 25-9-24.
//
#include <omp.h>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <fstream>
#include "final.h"
#include "file_vector_reader.h"
#include "random_utils.h"
#include "kmeans.cuh"
#include "kernels.cuh"
#include "evaluator.h"

namespace final_ns {
    template<typename vec_t>
    IndexBuilder<vec_t>::IndexBuilder(const string &dataFilename, unsigned nGraph, unsigned elePerPostList,
                                      const vector<unsigned> &dev_list)
            : dataFilename(dataFilename), nGraph(nGraph), elePerPostList(elePerPostList), dev_list(dev_list) {
        FileVectorReader<vec_t> reader(dataFilename);
        dim = reader.getDim();
        n = reader.getN();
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
            cublasLtHandle_t handle;
            CHECK_CUBLAS_STATUS(cublasLtCreate(&handle));
            Kmeans kmeans(kData.size() / dim, dim, nGraph, kData.data(), handle, 0);
            kmeans.iterate(25);
            topCentroids = (float *) malloc(sizeof(float) * nGraph * dim);
            kmeans.getCentroids(topCentroids);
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
                    constexpr size_t blockSize = 100'000;
                    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devIndices, blockSize * sizeof(unsigned)));
                    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCentroidsRow, nGraph * dim * sizeof(float)));
                    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCentroidsCol, nGraph * dim * sizeof(float)));
                    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devDataRow, blockSize * dim * sizeof(float)));
                    CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(devCentroidsRow, topCentroids, sizeof(float) * nGraph * dim,
                                                           cudaMemcpyHostToDevice, stream));
                    devTranspose(nGraph, dim, devCentroidsRow, devCentroidsCol, handle1, stream);
                    vector<vec_t> tmp(blockSize * dim);
                    vector<float> fVec(blockSize * dim);
                    FOREACH_BLOCK(bStart, bEnd, tEnd - tStart, blockSize) {
                        int bs = bEnd - bStart;
                        in.seekg(sizeof(vec_t) * (bStart + tStart) * dim, in.cur);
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
                        kernel_ns::distance_computing::getNearest<unsigned><<<bs, dim3(32, 2), sizeof(float) *
                                                                                               dim, stream>>>(
                                dim, nGraph, devDataRow, devCentroidsCol, devIndices, nullptr);
                        CHECK_CUDA_RETURN_CODE(
                                cudaMemcpyAsync(node_to_graph.data() + tStart + bStart, devIndices,
                                                bs * sizeof(unsigned),
                                                cudaMemcpyDeviceToHost, stream));
                        CUDA_SYNC_STREAM(stream);
                    }
                    CUDA_FREE_ALL(devCentroidsRow, devCentroidsCol, devDataRow, devIndices);
                    CHECK_CUDA_RETURN_CODE(cudaStreamDestroy(stream));
                    CHECK_CUBLAS_STATUS(cublasLtDestroy(handle1));
                }
            }
            CHECK_CUBLAS_STATUS(cublasLtDestroy(handle));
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
        // 下面对每个graph的节点聚类
        Timer timer;
        timer.start();
#pragma omp parallel for
        for (unsigned i = 0; i < nGraph; ++i) {
            std::sort(node_of_graph[i].begin(), node_of_graph[i].end());
        }
        unsigned nInnerThread = omp_get_max_threads() / dev_list.size();
        assert(nInnerThread >= 1);
        omp_set_nested(1);
        reader.batchRegister(omp_get_max_threads());
        vector<cublasLtHandle_t> handles(dev_list.size());
        vector<cudaStream_t> streams(dev_list.size());
        for (unsigned i = 0; i < dev_list.size(); ++i) {
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_list[i]));
            CHECK_CUBLAS_STATUS(cublasLtCreate(&(handles[i])));
            CHECK_CUDA_RETURN_CODE(cudaStreamCreate(&(streams[i])));
        }
#pragma omp parallel for num_threads(dev_list.size())
        for (unsigned g = 0; g < nGraph; ++g) {
            const auto &nodes = node_of_graph[g];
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
            Kmeans kmeans(nodes.size(), dim, n_postlist_of_graph, gData.data(), handles[outer_tid], streams[outer_tid]);
            kmeans.iterate(20);
            vector<unsigned> node_to_post_local(nodes.size());
            vector<unsigned> post_sizes(n_postlist_of_graph);
            kmeans.getAssign((int *) node_to_post_local.data(), nullptr, (int *) post_sizes.data());
            auto mm = std::minmax_element(post_sizes.begin(), post_sizes.end());
            std::cout << "post of graph " << g << ", min: " << *(mm.first) << ", max: " << *(mm.second) << std::endl;
        }
        for (unsigned i = 0; i < dev_list.size(); ++i) {
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_list[i]));
            CHECK_CUBLAS_STATUS(cublasLtDestroy((handles[i])));
            CHECK_CUDA_RETURN_CODE(cudaStreamDestroy((streams[i])));
        }
        streams.clear();
        handles.clear();
        reader.batchDeregister();
        timer.stop();
        std::cout << "build postlist done!, time cost: " << timer.formatted_time() << std::endl;
    }
}

template
class final_ns::IndexBuilder<float>;