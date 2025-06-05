//
// Created by xuyifei on 25-6-3.
//

#ifndef BI_INDEX_BUILD_POSTLIST_CUH
#define BI_INDEX_BUILD_POSTLIST_CUH

#include <cublasLt.h>
#include <cuda.h>
#include <string>
#include <vector>
#include "kernels.cuh"
#include "common_utils.h"
#include "file_vector_reader.h"
#include "kmeans.cuh"

using std::vector, std::string;

template<typename vec_t>
class BuildPostList {
public:
    BuildPostList(int expectPostListLength, int nThread, int iter, const string &codeFilename,
                  const string &storeFilename, FileVectorReader<vec_t> &reader) : reader(reader), dim(reader.getDim()),
                                                                                  ltHandlers(nThread),
                                                                                  streams(nThread) {
        for (auto &x: ltHandlers) { CHECK_CUBLAS_STATUS(cublasLtCreate(&x)); }
        for (auto &x: streams) { CHECK_CUDA_RETURN_CODE(cudaStreamCreate(&x)); }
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
        // 现在读取完全部信息，要开始构建postlist
        for (int c = 0; c < nCls; ++c) {
            const auto &grp = groups[c];
            const int nSub = grp.size();
            vector<float> data((size_t) dim * nSub);
            {
                auto ctx = reader.registerThread();
                constexpr int blockSize = 1000;
                vector<vec_t> blockOriVecs((size_t) blockSize * dim);
                FOREACH_BLOCK(start, end, nSub, blockSize) {
                    auto bs = end - start;
                    reader.readVectors(ctx, bs, (uint32_t*) grp.data() + start, blockOriVecs.data());
                    biindex::typeTransfer<float, vec_t>(data.data() + (size_t) dim * start, blockOriVecs.data(),
                                                        dim * bs);
                }
                reader.deregisterThread();
            }
            int nSubCls;
            vector<int> centroidsIdx; // centroids 为真实向量，这里记录的是向量的原始local id
            vector<int> subAssign(grp.size());
            if (grp.size() < 2 * expectPostListLength) {
                nSubCls = 1;
                std::fill(subAssign.begin(), subAssign.end(), 0);
                vector<float> virtCentroid(dim);
                {
                    vector<double> dVirtCentroid(dim);
                    // data (nSub,dim)
                    for (int i = 0; i < nSub; ++i) {
                        for (int d = 0; d < dim; ++d) {
                            dVirtCentroid[d] += data[i * dim + d];
                        }
                    }
                    for (int d = 0; d < dim; ++d) {
                        virtCentroid[d] = dVirtCentroid[d] / nSub;
                    }
                }
                float minD = l2(data.data(), virtCentroid.data(), dim);
                int minId = 0;
                for (int i = 1; i < nSub; ++i) {
                    float d = l2(data.data() + i * dim, virtCentroid.data(), dim);
                    if (d < minD) {
                        minD = d;
                        minId = i;
                    }
                }
                centroidsIdx.resize(1);
                centroidsIdx[0] = minId;
            } else {
                nSubCls = grp.size() / expectPostListLength;
                vector<float> virtCentroids((size_t) dim * nSubCls);
                { // 通过kmeans获取virtual Centroids
                    int nSample = std::min(nSub, (int) Kmeans::estimateNSample(dim, nSubCls));
                    nSample = std::min(1024 * nSubCls, nSample);
                    if (nSample == nSub) {
                        Kmeans kmeans(nSub, dim, nSubCls, data.data(), ltHandlers[0], streams[0]);
                        kmeans.iterate(iter);
                        kmeans.getCentroids(virtCentroids.data());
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
                        Kmeans kmeans(nSample, dim, nSubCls, sampledData.data(), ltHandlers[0], streams[0]);
                        kmeans.iterate(iter);
                        kmeans.getCentroids(virtCentroids.data());
                    }
                }
                float *devDataRow; // (nSub,dim)
                CHECK_CUDA_RETURN_CODE(cudaMalloc(&devDataRow, sizeof(float) * nSub * dim));
                CHECK_CUDA_RETURN_CODE(
                        cudaMemcpyAsync(devDataRow, data.data(), sizeof(float) * nSub * dim, cudaMemcpyHostToDevice,
                                        streams[0]));
                { // 将virtCentroid作为query，去data中查找距离最近的。结果记录在centroidsIdx中。注意centroidsIdx中要去重，所以会更新nSubCls,聚类总数可能降低
                    float *devDataCol;// (dim,nSub)
                    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devDataCol, sizeof(float) * nSub * dim));
                    devTranspose<float>(nSub, dim, devDataRow, devDataCol, ltHandlers[0], streams[0]);
                    float *devVirtCentroidsRow; // (nSubCls,dim)
                    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devVirtCentroidsRow, sizeof(float) * nSubCls * dim));
                    CHECK_CUDA_RETURN_CODE(cudaMemcpy(devVirtCentroidsRow, virtCentroids.data(),
                                                      sizeof(float) * nSubCls * dim, cudaMemcpyHostToDevice));
                    int *devIndices;//(nSubCls, )
                    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devIndices, sizeof(int) * nSubCls));
                    kernel_ns::distance_computing::getNearest<<<nSubCls, 32, sizeof(float) *
                                                                             dim, streams[0]>>>(dim, nSub, devVirtCentroidsRow, devDataCol, devIndices, nullptr);
                    int *hstIndices; // (nSubCls,)
                    CHECK_CUDA_RETURN_CODE(cudaMallocHost(&hstIndices, sizeof(int) * nSubCls));
                    CHECK_CUDA_RETURN_CODE(
                            cudaMemcpyAsync(hstIndices, devIndices, sizeof(int) * nSubCls, cudaMemcpyDeviceToHost,
                                            streams[0]));
                    CUDA_SYNC_STREAM(streams[0]);
                    // 下面要去重，防止两个virtualCentroids都把同一个vector作为最近的。应当只保留一个
                    std::set<int> s;
                    for (int i = 0; i < nSubCls; ++i) {
                        s.emplace(hstIndices[i]);
                    }
                    nSubCls = s.size();
                    centroidsIdx.resize(nSubCls);
                    std::copy(s.begin(), s.end(), centroidsIdx.begin());
                    assert(centroidsIdx.size() == s.size());
                    std::sort(centroidsIdx.begin(), centroidsIdx.end());
                    CUDA_FREE_HOST_ALL(hstIndices);
                    CUDA_FREE_ALL(devDataCol, devVirtCentroidsRow, devIndices);
                }
                {// 根据centroidsIdx中获取完成centroids，然后分配节点。结果写在subAssign中
                    int *devAssign; // (nSub,)
                    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devAssign, sizeof(int) * nSub));
                    float *devCentroidsCol; //(dim,nSubCls)
                    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCentroidsCol, sizeof(float) * nSubCls * dim));
                    { // 填充GPU上的列布局centroids
                        vector<float> centroids((size_t) nSubCls * dim);
                        for (int i = 0; i < nSubCls; ++i) {
                            memcpy(centroids.data() + (size_t) i * dim, data.data() + (size_t) centroidsIdx[i] * dim,
                                   sizeof(float) * dim);
                        }
                        float *devCentroidsRow; //(nSubCls,dim)
                        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCentroidsRow, sizeof(float) * nSubCls * dim));
                        CHECK_CUDA_RETURN_CODE(
                                cudaMemcpyAsync(devCentroidsRow, centroids.data(), sizeof(float) * nSubCls * dim,
                                                cudaMemcpyHostToDevice, streams[0]));
                        devTranspose<float>(nSubCls, dim, devCentroidsRow, devCentroidsCol, ltHandlers[0], streams[0]);
                        CUDA_FREE_ALL(devCentroidsRow);
                    }
                    // 用data去centroids中查找最近的
                    kernel_ns::distance_computing::getNearest<<<nSub, 32, dim *
                                                                          sizeof(float), streams[0]>>>(dim, nSubCls, devDataRow, devCentroidsCol, devAssign, nullptr);
                    subAssign.resize(nSub);
                    CHECK_CUDA_RETURN_CODE(
                            cudaMemcpyAsync(subAssign.data(), devAssign, sizeof(int) * nSub, cudaMemcpyDeviceToHost,
                                            streams[0]));
                    CUDA_SYNC_STREAM(streams[0]);
                    CUDA_FREE_ALL(devAssign, devCentroidsCol);
                }
                CUDA_FREE_ALL(devDataRow);
            }
            {// 检查，确保中心向量一定属于自己的subGroup
                for (int i = 0; i < nSubCls; ++i) {
                    int cid = centroidsIdx[i];
                    assert(subAssign[cid] == i);
                }
            }
            vector<vector<int>> subLocalGroups(nSubCls); // 装的是localId
            for (int i = 0; i < nSub; ++i) {
                subLocalGroups[subAssign[i]].emplace_back(i);
            }
            vector<int> subGroupSize;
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
            // 下面开始重新排列code和group并写回文件
            // 要求subGroup在group中的排列方式为：首先nSubCls个向量，对应每个subGroup的中心向量。然后每个subgroup（欠中心）依次排列
        }
    }

    ~BuildPostList() {
        for (auto x: ltHandlers) { CHECK_CUBLAS_STATUS(cublasLtDestroy(x)); }
        for (auto x: streams) { CUDA_DESTROY_STREAM(x); }
    }

protected:
    int n;
    int nCls;
    int dim;
    int bytePerVec;
    vector<vector<int>> groups;
    vector<cublasLtHandle_t> ltHandlers;
    vector<cudaStream_t> streams;
    FileVectorReader<vec_t> &reader;
};

#endif //BI_INDEX_BUILD_POSTLIST_CUH
