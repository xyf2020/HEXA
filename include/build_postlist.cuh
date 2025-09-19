//
// Created by xuyifei on 25-6-3.
//

#ifndef BI_INDEX_BUILD_POSTLIST_CUH
#define BI_INDEX_BUILD_POSTLIST_CUH

#include <omp.h>
#include <cublasLt.h>
#include <cuda.h>
#include <string>
#include <vector>
#include <list>
#include "hnswlib.h"
#include "hnsw_extractor.h"
#include "kernels.cuh"
#include "common_utils.h"
#include "file_vector_reader.h"
#include "kmeans.cuh"
#include "distance_utils.h"

using std::vector, std::string;

template<typename vec_t, typename res_t, DistanceType distType>
class BuildPostList {
public:
    BuildPostList(int expectPostListLength, int nThread, int iter, int efConstruction, int m,
                  const string &codeFilename, const string &storeFilename, FileVectorReader<vec_t> &reader,
                  const string &tmpFilename) : reader(reader), dim(reader.getDim()), ltHandlers(nThread),
                                               streams(nThread) {
        CHECK_CUDA_RETURN_CODE(cudaGetDeviceCount(&ngpu));
        for (int t = 0; t < nThread; ++t) {
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(t % ngpu));
            CHECK_CUDA_RETURN_CODE(cudaStreamCreate(&streams[t]));
            CHECK_CUBLAS_STATUS(cublasLtCreate(&ltHandlers[t]));
        }
        auto l2 = [](const float *px, const float *py, int dim) -> float {
            float ans = 0;
            for (int d = 0; d < dim; ++d) {
                float tmp = px[d] - py[d];
                ans += tmp * tmp;
            }
            return ans;
        };
        std::ifstream in(codeFilename, std::ios::binary);
        std::ofstream out(storeFilename, std::ios::binary);
        auto read = [&in](auto &x) { in.read((char *) &x, sizeof(x)); };
        auto write = [&out](const auto &x) { out.write((const char *) &x, sizeof(x)); };
        in.seekg(0, in.beg);
        size_t groupOffset, codesOffset, subGroupOffset;
        vector<int> groupSize;
        {// read file header and group
            read(n);
            read(bytePerVec);
            in.seekg(sizeof(size_t), in.cur); // groupSize
            read(groupOffset);
            read(codesOffset);
            auto headerEndPos = in.tellg();
            in.seekg(groupOffset, in.beg);
            read(nCls);
            groupSize.resize(nCls);
            for (int c = 0; c < nCls; ++c) {
                read(groupSize[c]);
            }
            assert(std::accumulate(groupSize.begin(), groupSize.end(), 0) == n);
            groups.resize(nCls);
            for (int c = 0; c < nCls; ++c) {
                groups[c].resize(groupSize[c]);
                in.read(reinterpret_cast<char *>(groups[c].data()), sizeof(int) * groupSize[c]);
            }
        }
        {// write file header
            out.seekp(0, out.beg);
            write(n);
            write(bytePerVec);
            write((int64_t) -1ll);
            write(groupOffset);
            write(codesOffset);
            subGroupOffset = codesOffset + (size_t) n * bytePerVec;
            subGroupOffset = NUM_ITER(subGroupOffset, SSD_BLOCK_SIZE) * SSD_BLOCK_SIZE;
            write(subGroupOffset);
//             写入groupSize
            out.seekp(groupOffset, out.beg);
            write(nCls);
            std::cout << "nCls: " << nCls << std::endl;
            for (int c = 0; c < nCls; ++c) {
                write(groupSize[c]);
            }
        }
        vector<size_t> groupCodesPos(nCls); // 在code文件中的偏移量,也就是每个group的code的起始地址
        vector<size_t> groupIndicesPos(nCls); // 同理
        {
            groupCodesPos[0] = codesOffset;
            groupIndicesPos[0] = groupOffset + sizeof(int) * (nCls + 1);
            for (int c = 1; c < nCls; ++c) {
                groupCodesPos[c] = groupCodesPos[c - 1] + sizeof(uint8_t) * groupSize[c - 1] * bytePerVec;
                groupIndicesPos[c] = groupIndicesPos[c - 1] + sizeof(int) * groupSize[c - 1];
            }
        }
        vector<vector<float>> subCentroidsList(nCls);
        vector<vector<int>> postlistSizeList(nCls);
        std::mutex readMtx, writeMtx;
        // 现在读取完全部信息，要开始构建postlist
        omp_set_nested(1);
#pragma omp parallel for num_threads(nThread), schedule(dynamic, 1)
        for (int c = 0; c < nCls; ++c) {
            const auto &grp = groups[c];
            const int nSub = grp.size(); // group中的元素个数
            int tid = c % nThread;
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(tid % ngpu));
            const auto &stream = streams[tid];
            const auto &ltHandler = ltHandlers[tid];
            vector<float> data((size_t) dim * nSub);
            { // 从磁盘加载data 这里是全部的data
                auto ctx = reader.registerThread();
                constexpr int blockSize = 1000;
                vector<vec_t> blockOriVecs((size_t) blockSize * dim);
                FOREACH_BLOCK(start, end, nSub, blockSize) {
                    auto bs = end - start;
                    reader.readVectors(ctx, bs, (uint32_t *) grp.data() + start, blockOriVecs.data());
                    biindex::typeTransfer<float, vec_t>(data.data() + (size_t) dim * start, blockOriVecs.data(),
                                                        dim * bs);
                }
                reader.deregisterThread();
            }
            int nSubCls;
            vector<float> &subCentroids = subCentroidsList[c]; // 需要resize
            vector<int> subAssign(nSub);
            vector<float> subDistances(nSub);
            if (nSub < 2 * expectPostListLength) {
                nSubCls = 1;
                subCentroids.resize(dim);
                std::fill(subAssign.begin(), subAssign.end(), 0);
                vector<double> dCentroid(dim);
                // data (nSub,dim)
                for (int i = 0; i < nSub; ++i) {
                    for (int d = 0; d < dim; ++d) {
                        dCentroid[d] += data[i * dim + d];
                    }
                }
                for (int d = 0; d < dim; ++d) {
                    subCentroids[d] = dCentroid[d] / nSub;
                }
#pragma omp parallel for num_threads(std::max(1, omp_get_max_threads()/nThread))
                for (int i = 0; i < nSub; ++i) {
                    float s = 0;
                    auto *p = data.data() + i * dim;
                    for (int d = 0; d < dim; ++d) {
                        float tmp = subCentroids[d] - p[d];
                        s += tmp * tmp;
                    }
                    subDistances[i] = s;
                }
            } else {
                nSubCls = nSub / expectPostListLength;
                subCentroids.resize(nSubCls * dim);
                { // 通过kmeans获取virtual Centroids
                    int nSample = std::min(nSub, (int) Kmeans::estimateNSample(dim, nSubCls));
                    nSample = std::min(1024 * nSubCls, nSample);
                    if (nSample == nSub) {
                        // Kmeans(int n, int dim, int k, const float *data, cublasLtHandle_t ltHandler, cudaStream_t stream)
                        Kmeans kmeans(nSub, dim, nSubCls, data.data(), ltHandler, stream);
                        kmeans.iterate(iter);
                        kmeans.getCentroids(subCentroids.data());
                    } else {
                        vector<float> sampledData((size_t) nSample * dim);
                        {
                            vector<uint32_t> indices(nSample);
                            RandomUtils::sampleInteger(indices, nSub, nSample);
                            for (int i = 0; i < nSample; ++i) {
                                memcpy(sampledData.data() + (size_t) i * dim, data.data() + (size_t) indices[i] * dim,
                                       dim * sizeof(float));
                            }
                        }
                        Kmeans kmeans(nSample, dim, nSubCls, sampledData.data(), ltHandler, stream);
                        kmeans.iterate(iter);
                        kmeans.getCentroids(subCentroids.data());

                        // todo 解决不均衡的问题

                    }
                    //这里对cls内不同postlist之间的顺序进行调整，可以增加压缩编码的压缩率。
                    // 每个cls中，距离cls 中心最近的postlist centroids放在第一个，然后下一个postlist是还没有被添加的当中距离最后被添加的最近的那一个
                    {
                        auto fl2 = [](const float *x, const float *y, int dim) -> float {
                            float ans = 0;
                            for (int d = 0; d < dim; ++d) {
                                float tmp = x[d] - y[d];
                                ans += tmp * tmp;
                            }
                            return ans;
                        };
                        vector<double> dClsCentroid(dim, 0);
#pragma omp parallel num_threads(std::max(1, omp_get_max_threads()/nThread))
                        {
                            vector<double> tmp(dim, 0);
                            for (int i = omp_get_thread_num(); i < nSample; i += omp_get_num_threads()) {
                                const auto p = data.data() + (size_t) i * dim;
                                for (int d = 0; d < dim; ++d) {
                                    tmp[d] += p[d];
                                }
                            }
                            for (int d = 0; d < dim; ++d) {
#pragma omp atomic
                                dClsCentroid[d] += tmp[d];
                            }
                        }
                        vector<float> clsCentroid(dim);
                        for (int d = 0; d < dim; ++d) {
                            clsCentroid[d] = static_cast<float>(dClsCentroid[d] / nSample);
                        }
                        vector<float> disToClsCent(nSubCls);
#pragma omp parallel for num_threads(std::max(1, omp_get_max_threads()/nThread))
                        for (int i = 0; i < nSubCls; ++i) {
                            const auto *p = subCentroids.data() + i * dim;
                            disToClsCent[i] = fl2(p, clsCentroid.data(), dim);
                        }
                        int minDisCls = std::distance(disToClsCent.begin(),
                                                      std::min_element(disToClsCent.begin(), disToClsCent.end()));
                        vector<int> newClsIdx;
                        newClsIdx.emplace_back(minDisCls);
                        vector<bool> isVisited(nSubCls, false);
                        isVisited[minDisCls] = true;
                        while (newClsIdx.size() < nSubCls) {
                            vector<float> tmp(nSubCls);
                            for (int i = 0; i < nSubCls; ++i) {
                                if (isVisited[i]) {
                                    tmp[i] = std::numeric_limits<float>::max();
                                } else {
                                    tmp[i] = fl2(subCentroids.data() + i * dim,
                                                 subCentroids.data() + newClsIdx.back() * dim, dim);
                                };
                            }
                            int nextId = std::distance(tmp.begin(), std::min_element(tmp.begin(), tmp.end()));
                            isVisited[nextId] = true;
                            newClsIdx.emplace_back(nextId);
                        }
                        vector<float> newSubCentroids(nSubCls * dim);
                        for (int i = 0; i < nSubCls; ++i) {
                            memcpy(newSubCentroids.data() + i * dim, subCentroids.data() + newClsIdx[i] * dim,
                                   dim * sizeof(float));
                        }
                        std::swap(subCentroids, newSubCentroids);
                    }
                }
                float *devDataRow; // (nSub,dim)
                CHECK_CUDA_RETURN_CODE(cudaMalloc(&devDataRow, sizeof(float) * nSub * dim));
                CHECK_CUDA_RETURN_CODE(
                        cudaMemcpyAsync(devDataRow, data.data(), sizeof(float) * nSub * dim, cudaMemcpyHostToDevice,
                                        stream));
                {// 根据centroidsIdx中获取完成centroids，然后分配节点。结果写在subAssign中
                    // todo 可能要考虑显存不足
                    int *devAssign; // (nSub,)
                    float *devDistances; // (nSub,)
                    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devAssign, sizeof(int) * nSub));
                    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devDistances, sizeof(float) * nSub));
                    float *devCentroidsCol; //(dim,nSubCls)
                    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCentroidsCol, sizeof(float) * nSubCls * dim));
                    { // 填充GPU上的列布局centroids
                        float *devCentroidsRow; //(nSubCls,dim)
                        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCentroidsRow, sizeof(float) * nSubCls * dim));
                        CHECK_CUDA_RETURN_CODE(
                                cudaMemcpyAsync(devCentroidsRow, subCentroids.data(), sizeof(float) * nSubCls * dim,
                                                cudaMemcpyHostToDevice, stream));
                        devTranspose<float>(nSubCls, dim, devCentroidsRow, devCentroidsCol, ltHandler, stream);
                        CUDA_FREE_ALL(devCentroidsRow);
                    }
                    // 用data去centroids中查找最近的
                    kernel_ns::distance_computing::getNearest<<<nSub, dim3(32,2), dim *
                                                                          sizeof(float), stream>>>(dim, nSubCls, devDataRow, devCentroidsCol, devAssign, devDistances);
                    subAssign.resize(nSub);
                    CHECK_CUDA_RETURN_CODE(
                            cudaMemcpyAsync(subAssign.data(), devAssign, sizeof(int) * nSub, cudaMemcpyDeviceToHost,
                                            stream));
                    CHECK_CUDA_RETURN_CODE(
                            cudaMemcpyAsync(subDistances.data(), devDistances, sizeof(float) * nSub,
                                            cudaMemcpyDeviceToHost, stream));
                    CUDA_SYNC_STREAM(stream);
                    CUDA_FREE_ALL(devAssign, devCentroidsCol, devDistances);
                }
                CUDA_FREE_ALL(devDataRow);
            }
            vector<vector<int>> subLocalGroups(nSubCls); // 装的是localId
            {
                vector<vector<std::pair<float, int>>> subLocalGroupsWithDistance(nSubCls); // 装的是localId
                for (auto &x: subLocalGroups) {
                    x.reserve(nSub / nSubCls);
                }
                for (auto &x: subLocalGroupsWithDistance) {
                    x.reserve(nSub / nSubCls);
                }
                for (int i = 0; i < nSub; ++i) {
                    subLocalGroupsWithDistance[subAssign[i]].emplace_back(subDistances[i], i);
                }
#pragma omp parallel for num_threads(std::max(1, omp_get_max_threads()/nThread))
                for (int i = 0; i < nSubCls; ++i) {
                    std::sort(subLocalGroupsWithDistance[i].begin(), subLocalGroupsWithDistance[i].end());
                    for (const auto &x: subLocalGroupsWithDistance[i]) {
                        subLocalGroups[i].emplace_back(x.second);
                    }
                }
            }
            vector<int> &subGroupSize = postlistSizeList[c];
            subGroupSize.clear();
            subGroupSize.reserve(nSubCls);
            for (const auto &x: subLocalGroups) {
                subGroupSize.emplace_back(x.size());
            }
#ifdef BI_INDEX_BUILD_POSTLIST_CUH_DEBUG
            {// 输出相关信息
                auto [minIt, maxIt] = std::minmax_element(subGroupSize.begin(), subGroupSize.end());
                std::cout << "expect length of each postlist: " << expectPostListLength << ", expect #postlist: "
                          << nSub / expectPostListLength << ", actual #postlist: " << nSubCls << ", actual min length: "
                          << *minIt << ", actual max length: " << *maxIt << std::endl;
            };
#endif
            {// 下面开始重排列
                vector<uint8_t> oldCodes((size_t) nSub * bytePerVec), newCodes((size_t) nSub * bytePerVec);
                vector<int> newGrp(nSub); // 装的是global id
                {
                    std::lock_guard readLock(readMtx);
                    in.seekg(groupCodesPos[c], in.beg);
                    in.read(reinterpret_cast<char *>(oldCodes.data()), sizeof(uint8_t) * nSub * bytePerVec);
                }
                for (int i = 0, t = 0; i < nSubCls; ++i) {
                    for (const auto &x: subLocalGroups[i]) {// 这里是需要被填充到位置j的原始grp中的位置
                        newGrp[t] = grp[x];
                        memcpy(newCodes.data() + (size_t) t * bytePerVec, oldCodes.data() + (size_t) x * bytePerVec,
                               bytePerVec * sizeof(uint8_t));
                        ++t;
                    }
                }
                {// 写回
                    std::lock_guard writeLock(writeMtx);
                    out.seekp(groupIndicesPos[c], out.beg);
                    out.write(reinterpret_cast<const char *>(newGrp.data()), sizeof(int) * nSub);
                    out.seekp(groupCodesPos[c], out.beg);
                    out.write(reinterpret_cast<const char *>(newCodes.data()), sizeof(uint8_t) * nSub * bytePerVec);
                }
            }
        }
        out.seekp(subGroupOffset + sizeof(int), out.beg);
        write(dim);
        int totalPostlist = 0;
        assert(postlistSizeList.size() == nCls);
        for (const auto &x: postlistSizeList) {
            totalPostlist += x.size();
            write((int) x.size());
        }
        out.seekp(subGroupOffset, out.beg);
        write(totalPostlist);
        out.seekp(subGroupOffset + sizeof(int) * (nCls + 2), out.beg);
        for (const auto &x: postlistSizeList) {
            for (const auto &y: x) {
                write((int) y);
            }
        }
        for (int c = 0; c < nCls; ++c) {
            const auto &ce = subCentroidsList[c];
            assert(ce.size() == (size_t) dim * postlistSizeList[c].size());
            out.write(reinterpret_cast<const char *>(ce.data()), sizeof(float) * ce.size());
        }
        {// build graph
            vector<float> allCentroids(totalPostlist * dim);
            for (int t = 0, c = 0; c < nCls; ++c) {
                memcpy(allCentroids.data() + (size_t) t * dim, subCentroidsList[c].data(),
                       subCentroidsList[c].size() * sizeof(float));
                assert(postlistSizeList[c].size() * dim == subCentroidsList[c].size());
                t += postlistSizeList[c].size();
            }
            auto f = [&](auto space) {
                {
                    hnswlib::HierarchicalNSW<vec_t> alg(&space, totalPostlist, m / 2, efConstruction);
                    vector<int> order;
                    order.reserve(totalPostlist);
                    {// 设置插入顺序，避免一个postlist接着一个postlist的插入，因为这会产生分布漂移
                        std::list<vector<int>> tmpList;
                        int t = 0;
                        for (int c = 0; c < nCls; ++c) {
                            tmpList.emplace_back();
                            int s = postlistSizeList[c].size();
                            for (int i = 0; i < s; ++i) {
                                tmpList.back().emplace_back(t++);
                            }
                            std::reverse(tmpList.back().begin(), tmpList.back().end());
                        }
                        assert(t == totalPostlist);
                        while (!tmpList.empty()) {
                            for (auto it = tmpList.begin(); it != tmpList.end();) {
                                if (it->empty()) {
                                    it = tmpList.erase(it);
                                } else {
                                    order.emplace_back(it->back());
                                    it->pop_back();
                                    ++it;
                                }
                            }
                        }
                        assert(order.size() == totalPostlist);
                    }
#pragma omp parallel for schedule(dynamic, 1)
                    for (int i = 0; i < totalPostlist; ++i) {
                        alg.addPoint(allCentroids.data() + (size_t) dim * order[i], order[i]);
                    }
                    alg.saveIndex(tmpFilename);
                }
            };
            if constexpr (distType == DistanceType::l2) {
                if constexpr (std::is_same_v<vec_t, float> && std::is_same_v<res_t, float>) {
                    f(hnswlib::L2Space(dim));
                } else if constexpr (std::is_same_v<vec_t, uint8_t> && std::is_same_v<res_t, int>) {
                    f(hnswlib::L2SpaceI(dim));
                } else {
                    assert(false);
                }
            } else if constexpr (distType == DistanceType::cosine) {
                if constexpr (std::is_same_v<vec_t, float> && std::is_same_v<res_t, float>) {
                    f(hnswlib::InnerProductSpace(dim));
                } else {
                    assert(false);
                }
            } else {
                assert(false);
            }
            AdjacencyExtractor extractor(tmpFilename);
            assert(extractor.getN() == totalPostlist);
            vector<int> adj((size_t) totalPostlist * m);
            extractor.extractLevel0(adj.data());
            // 寻找合适的entrypoints
            vector<int> entries;
            entries.reserve(nCls);
            {
                vector<int> candidates(1, 0);
                candidates.reserve(nCls);
                for (int i = 0; i < nCls - 1; ++i) {
                    candidates.emplace_back(candidates.back() + postlistSizeList[i].size());
                }
                assert(candidates.back() + postlistSizeList[nCls - 1].size() == totalPostlist);
                vector<float> cddVecs;
                cddVecs.reserve(nCls * dim);
                vector<float> ctr(dim);
                {
                    vector<double> dctr(dim, 0);
                    for (int c = 0; c < nCls; ++c) {
                        auto p = allCentroids.data() + (size_t) dim * candidates[c];
                        cddVecs.insert(cddVecs.end(), p, p + dim);
                        for (int d = 0; d < dim; ++d) {
                            dctr[d] += static_cast<double>(p[d]);
                        }
                    }
                    for (int d = 0; d < dim; ++d) {
                        ctr[d] = dctr[d] / nCls;
                    }
                }
                vector<bool> visited(nCls, false);
                vector<float> minDistToEps(nCls);
                {// 找到第一个ep
                    vector<float> tmp(nCls);
                    for (int i = 0; i < nCls; ++i) {
                        tmp[i] = l2(ctr.data(), cddVecs.data() + (size_t) i * dim,dim);
                    }
                    int firstEp = std::distance(tmp.begin(), std::min_element(tmp.begin(), tmp.end()));
                    entries.emplace_back(firstEp);
                    visited[firstEp] = true;
                    for (int i = 0; i < nCls; ++i) {
                        if (visited[i]) {
                            minDistToEps[i] = std::numeric_limits<float>::min();
                        } else {
                            minDistToEps[i] = l2(cddVecs.data() + dim * firstEp, cddVecs.data() + dim * i, dim);
                        }
                    }
                }
                while (entries.size() < nCls) {
                    auto it = std::max_element(minDistToEps.begin(), minDistToEps.end());
                    assert(*it >= 0);
                    int ep = std::distance(minDistToEps.begin(), it);
                    assert(!visited[ep]);
                    entries.emplace_back(ep);
                    visited[ep] = true;
                    for (int i = 0; i < nCls; ++i) {
                        if (visited[i]) {
                            minDistToEps[i] = std::numeric_limits<float>::min();
                        } else {
                            minDistToEps[i] = std::min(minDistToEps[i],
                                                       l2(cddVecs.data() + dim * ep, cddVecs.data() + dim * i, dim));
                        }
                    }
                }
                // 现在entries中装的是cls的编号，需要转化为postlist的编号
                for (int c = 0; c < nCls; ++c) {
                    entries[c] = candidates[entries[c]];
                }
            }

            // 写入文件
            std::cout << "m pos: " << out.tellp() << std::endl;
            write(m);
            size_t graphOffset = out.tellp();
            graphOffset = NUM_ITER((graphOffset + sizeof(size_t) * 10), SSD_BLOCK_SIZE) * SSD_BLOCK_SIZE;
            write(graphOffset);
            out.seekp(graphOffset, out.beg);
            out.write((const char *) adj.data(), sizeof(int) * totalPostlist * m);
            out.write((const char *) entries.data(), sizeof(int) * nCls);
        }
    }

    ~BuildPostList() {
        int ngpu;
        CHECK_CUDA_RETURN_CODE(cudaGetDeviceCount(&ngpu));
        for (int t = 0; t < streams.size(); ++t) {
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(t % ngpu));
            CUDA_DESTROY_STREAM(streams[t]);
            CHECK_CUBLAS_STATUS(cublasLtDestroy(ltHandlers[t]));
        }
    }

protected:
    int n;
    int nCls;
    int dim;
    int bytePerVec;
    int ngpu;
    vector<vector<int>> groups;
    vector<cublasLtHandle_t> ltHandlers;
    vector<cudaStream_t> streams;
    FileVectorReader<vec_t> &reader;
};

#endif //BI_INDEX_BUILD_POSTLIST_CUH
