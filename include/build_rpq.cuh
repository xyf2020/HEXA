//
// Created by xuyifei on 25-5-23.
//

#ifndef BI_INDEX_BUILD_RPQ_H
#define BI_INDEX_BUILD_RPQ_H

#include <vector>
#include <cublasLt.h>
#include <thrust/device_vector.h>
#include <thrust/transform.h>
#include <omp.h>
#include "kmeans.cuh"
#include "kernels.cuh"
#include "cuda_utils.cuh"
#include "random_utils.h"
#include "defaults.h"
#include "file_vector_reader.h"

using std::vector;
using std::string;

/*
 * 虽然是残差PQ，但实际上并没有减去中心向量，而是直接在每个类内构建索引
 * */
template<typename T>
class BuildRPQ {
public:
    BuildRPQ(int nCls, int bytePerVec, int samplePerCls, int iter, int nThread, FileVectorReader<T> &reader)
            : bytePerVec(bytePerVec), samplePerCls(samplePerCls), iter(iter), nThread(nThread), reader(reader),
              nCls(nCls), dim(reader.getDim()), topCentroids(nCls * dim), topAssignments(reader.getN()),
              topGroups(nCls), streamsDeviceZero(nThread), streamsEachDevice(nThread), ltHandlersEachDevice(nThread),
              pivots(nCls), subDim(dim / bytePerVec), n(reader.getN()) {
        assert(dim >= bytePerVec);
        assert(dim % bytePerVec == 0);
        assert(samplePerCls > 0);
        assert(bytePerVec * nCls * 10 <= n);
        int nDevice;
        CHECK_CUDA_RETURN_CODE(cudaGetDeviceCount(&nDevice));
        for (int i = 0; i < nThread; ++i) {
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(i % nDevice));
            CHECK_CUDA_RETURN_CODE(cudaStreamCreate(&streamsEachDevice[i]));
            CHECK_CUBLAS_STATUS(cublasLtCreate(&ltHandlersEachDevice[i]));
        }
        CHECK_CUDA_RETURN_CODE(cudaSetDevice(0));
        streamsDeviceZero.resize(nThread);
        for (auto &x: streamsDeviceZero) {
            CHECK_CUDA_RETURN_CODE(cudaStreamCreate(&x));
        }
        buildTopCls();
        for (const auto &x: topGroups) {
            std::cout << x.size() << " ";
        }
        std::cout << std::endl << "build top cls done" << std::endl;
        for (int c = 0; c < nCls; ++c) {
            buildClsPQ(c);
            std::cout << "build cls pq done: " << c << std::endl;
        }
    }

    ~BuildRPQ() {
        int nDevice;
        CHECK_CUDA_RETURN_CODE(cudaGetDeviceCount(&nDevice));
        for (int i = 0; i < nThread; ++i) {
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(i % nDevice));
            CHECK_CUDA_RETURN_CODE(cudaStreamDestroy(streamsEachDevice[i]));
            CHECK_CUBLAS_STATUS(cublasLtDestroy(ltHandlersEachDevice[i]));
        }
        CHECK_CUDA_RETURN_CODE(cudaSetDevice(0));
        for (auto x: streamsDeviceZero) {
            CHECK_CUDA_RETURN_CODE(cudaStreamDestroy(x));
        }
    }

    void saveCodebook(const string &storeFilename) {
        size_t topCentroidsSize = topCentroids.size() * sizeof(float);
        assert(topCentroidsSize == nCls * dim * sizeof(float));
        size_t pivotsSize = std::accumulate(pivots.begin(), pivots.end(), 0ul,
                                            [](size_t acc, const auto &inc) { return acc + inc.size(); }) *
                            sizeof(float);
        assert(pivotsSize == sizeof(float) * nCls * bytePerVec * 256 * subDim);
        size_t topCentroidsOffset = PQ_META_DATA_SIZE;
        size_t pivotsOffset = topCentroidsOffset + topCentroidsSize;
        std::ofstream out(storeFilename, std::ios::binary);
        out.seekp(0, out.beg);
        auto write = [&out](const auto &value) {
            writeBinary(out, value);
        };
        write(nCls);
        write(bytePerVec);
        write(subDim);
        write(dim);
        write(topCentroidsSize);
        write(topCentroidsOffset);
        write(pivotsSize);
        write(pivotsOffset);
        assert(out.tellp() <= PQ_META_DATA_SIZE);
        out.seekp(topCentroidsOffset, out.beg);
        out.write((const char *) topCentroids.data(), topCentroidsSize);
        out.seekp(pivotsOffset, out.beg);
        for (const auto &p: pivots) {
            assert(p.size() == bytePerVec * 256 * subDim);
            out.write((const char *) p.data(), p.size() * sizeof(float));
        }
    }

    void encodeVectors(const string &storeFilename) {
        std::ofstream out(storeFilename, std::ios::binary);
        auto write = [&out](const auto &value) {
            writeBinary(out, value);
        };
        size_t groupSize = 0;
        groupSize += sizeof(int); // write n
        groupSize += sizeof(int) * nCls; // size of each group
        groupSize += sizeof(int) * n;
        auto writeGroup = [&]() {
            write(nCls);
            for (int i = 0; i < nCls; ++i) {
                write((int) topGroups[i].size());
            }
            for (const auto &x: topGroups) {
                out.write((const char *) x.data(), sizeof(int) * x.size());
            }
        };
        size_t groupOffset = PQ_META_DATA_SIZE;
        size_t codesOffset = groupOffset + groupSize;
        write(n);
        write(bytePerVec);
        write(groupSize);
        write(groupOffset);
        write(codesOffset);
        out.seekp(groupOffset, std::ofstream::beg);
        writeGroup();
        out.seekp(codesOffset, std::ofstream::beg);

        // start calculating
        // coda排列的顺序并非0到n-1，而是按照上边group中指定的顺序
        int blockSize = 10000;
        float *devPivot0, *devPivot;
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devPivot, sizeof(float) * bytePerVec * 256 * subDim));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devPivot0, sizeof(float) * bytePerVec * 256 * subDim));
        T *devOriginBlock;
        float *devFBlock;
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devOriginBlock, sizeof(T) * blockSize * dim)); // (bs,bytePerVec, subDim)
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devFBlock, sizeof(float) * blockSize * dim));
        uint8_t *devBlockCodes, *devBlockCodes1;
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devBlockCodes, sizeof(uint8_t) * blockSize * bytePerVec));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devBlockCodes1, sizeof(uint8_t) * blockSize * bytePerVec));
//        float *devTopCentroids;
//        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devTopCentroids, sizeof(float) * nCls * dim));
//        CHECK_CUDA_RETURN_CODE(cudaMemcpy(devTopCentroids, topCentroids.data(), sizeof(float) * nCls * dim,
//                                          cudaMemcpyHostToDevice)); // (nCls,dim)
        for (int c = 0; c < nCls; ++c) {
            const auto &pivot = pivots[c];
            CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(devPivot0, pivot.data(), sizeof(float) * bytePerVec * 256 * subDim,
                                                   cudaMemcpyHostToDevice,
                                                   streamsDeviceZero[0])); // (bytePerVec,256,subDim)
            devPermutation<float, float, 3>(std::array<int64_t, 3>({bytePerVec, 256, subDim}),
                                            std::array<int, 3>({0, 2, 1}), devPivot0, devPivot,
                                            streamsDeviceZero[0]); // (bytePerVec,subDim,256);
            const auto &group = topGroups[c];
            int ng = group.size();
            vector<uint8_t> codes(ng * bytePerVec);
            vector<T> originBlock(blockSize * dim);
            CUDA_SYNC_STREAM(streamsDeviceZero[0]);
            FOREACH_BLOCK(start, end, ng, blockSize) {
                int bs = end - start;
                // read block data
#pragma omp parallel num_threads(nThread)
                {
                    int threadId = omp_get_thread_num();
                    int ctx = reader.registerThread();
                    for (int blockPos = threadId; blockPos < bs; blockPos += nThread) {
                        int groupPos = start + blockPos;
                        uint32_t glbIdx = group[groupPos];
                        reader.readVectors(ctx, 1, &glbIdx, originBlock.data() + (size_t) blockPos * dim);
                    }
                    reader.deregisterThread();
                }
                CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(devOriginBlock, originBlock.data(), sizeof(T) * bs * dim,
                                                       cudaMemcpyHostToDevice,
                                                       streamsDeviceZero[0])); // (bs, bytePerVec,subDim)
                devPermutation<T, float, 3>(std::array<int64_t, 3>({bs, bytePerVec, subDim}),
                                            std::array<int, 3>({1, 0, 2}), devOriginBlock, devFBlock,
                                            streamsDeviceZero[0]); // devFBlock(bytePerVec,bs,subDim)
                CUDA_SYNC_STREAM(streamsDeviceZero[0]);
                // devBlockCodes (bytePerVec, bs)
#pragma omp parallel for num_threads(nThread)
                for (int b = 0; b < bytePerVec; ++b) {
                    int tid = omp_get_thread_num();
                    // devFBlock(bytePerVec, bs, subDim) devPivot (bytePerVec, subDim, 256)
                    kernel_ns::distance_computing::getNearest<uint8_t><<<bs, 32, subDim *
                                                                                 sizeof(float), streamsDeviceZero[tid]>>>(
                            subDim, 256, devFBlock + (size_t) b * bs * subDim, devPivot + (size_t) b * 256 * subDim,
                                    devBlockCodes + (size_t) b * bs, nullptr);
                }
                for (const auto s: streamsDeviceZero) {
                    CUDA_SYNC_STREAM(s);
                }
                devPermutation<uint8_t, uint8_t, 2>(std::array<int64_t, 2>({bytePerVec, bs}),
                                                    std::array<int, 2>({1, 0}), devBlockCodes, devBlockCodes1,
                                                    streamsDeviceZero[0]);
                CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(codes.data() + (size_t) start * bytePerVec, devBlockCodes1,
                                                       sizeof(uint8_t) * bs * bytePerVec, cudaMemcpyDeviceToHost,
                                                       streamsDeviceZero[0]));
                // codes (bs,bytePerVec)
                CUDA_SYNC_STREAM(streamsDeviceZero[0]);
            }
            // write code to file
            out.write((const char *) codes.data(), sizeof(uint8_t) * ng * bytePerVec);
        }
        CUDA_FREE_ALL(devPivot, devPivot0, devOriginBlock, devFBlock, devBlockCodes1, devBlockCodes);
    }

    struct DevToFloatFunc {
        __device__ float operator()(T x) const {
            return static_cast<float>(x);
        }
    };

protected:
    int nCls;
    int n;
    int bytePerVec;
    int samplePerCls;
    int dim;
    int subDim;
    int iter;
    int nThread;
    FileVectorReader<T> &reader;
    vector<cudaStream_t> streamsEachDevice;
    vector<cudaStream_t> streamsDeviceZero;
    vector<cublasLtHandle_t> ltHandlersEachDevice;

    vector<float> topCentroids; // 行布局 (nCls, dim)
    vector<int> topAssignments; // 每个vector属于哪个top聚类
    vector<vector<int>> topGroups; // 每个top聚类的所有vector的索引
    vector<vector<float>> pivots; // 一共包括nCls个pivot，每个pivot尺寸为(bytePerVec,256,subDim)

    void buildTopCls() {
        size_t nSample = (size_t) nCls * samplePerCls * 256;
        nSample = std::min(nSample, (size_t) n);
        nSample = std::min(nSample, Kmeans::estimateNSample(dim, nCls));
        {
            constexpr size_t blockSize = 1000;
            vector<uint32_t> indices(nSample);
            RandomUtils::sampleInteger(indices, n, nSample);
            std::sort(indices.begin(), indices.end());
            vector<T> originData(blockSize * dim);
            vector<float> kmeansData(nSample * dim);
            int readerCtx = reader.registerThread();
            FOREACH_BLOCK(start, end, nSample, blockSize) {
                reader.readVectors(readerCtx, end - start, indices.data() + start, originData.data());
                biindex::typeTransfer<float, T>(kmeansData.data() + (size_t) start * dim, originData.data(),
                                                (end - start) * dim);
            }
            reader.deregisterThread();
            Kmeans kmeans(nSample, dim, nCls, kmeansData.data(), ltHandlersEachDevice[0], streamsDeviceZero[0]);
            kmeans.iterate(iter);
            CUDA_SYNC_STREAM(streamsDeviceZero[0]);
            kmeans.getCentroids(topCentroids.data());
        }
        {// 下一步是把n个点assign到所有的top聚类中
            float *devCentroidsRow; // (nCls,dim)
            float *devCentroidsCol; // (dim,nCls)
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCentroidsRow, nCls * dim * sizeof(float)));
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCentroidsCol, dim * nCls * sizeof(float)));
            CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(devCentroidsRow, topCentroids.data(), nCls * dim * sizeof(float),
                                                   cudaMemcpyHostToDevice, streamsDeviceZero[0]));
            devTranspose(nCls, dim, devCentroidsRow, devCentroidsCol, ltHandlersEachDevice[0], streamsDeviceZero[0]);
            constexpr int blockSize = 100000;
            std::ifstream in(reader.getFilename(), std::ios::binary);
            in.seekg(8, in.beg);
            vector<T> originBlock(blockSize * dim);
            thrust::device_vector<T> tdBlock(blockSize * dim);
            thrust::device_vector<float> tdFBlock(blockSize * dim);
            thrust::device_vector<int> tdAssign(n);
            FOREACH_BLOCK(start, end, n, blockSize) {
                int bs = end - start;
                in.read((char *) originBlock.data(), sizeof(T) * bs * dim);
                CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(thrust::raw_pointer_cast(tdBlock.data()), originBlock.data(),
                                                       sizeof(T) * bs * dim, cudaMemcpyHostToDevice,
                                                       streamsDeviceZero[0]));
                thrust::transform(thrust::cuda::par.on(streamsDeviceZero[0]), tdBlock.begin(), tdBlock.end(),
                                  tdFBlock.begin(),
                                  DevToFloatFunc());
                kernel_ns::distance_computing::getNearest<<<bs, dim3(32,2), dim *
                                                                    sizeof(float), streamsDeviceZero[0]>>>(dim, nCls, thrust::raw_pointer_cast(
                        tdFBlock.data()), devCentroidsCol, thrust::raw_pointer_cast(tdAssign.data()) + start, nullptr);
            }
            topAssignments.resize(n);
            CHECK_CUDA_RETURN_CODE(
                    cudaMemcpyAsync(topAssignments.data(), thrust::raw_pointer_cast(tdAssign.data()), sizeof(int) * n,
                                    cudaMemcpyDeviceToHost, streamsDeviceZero[0]));
            CUDA_SYNC_STREAM(streamsDeviceZero[0]);
            CHECK_CUDA_LAST_ERROR();
            CUDA_FREE_ALL(devCentroidsRow, devCentroidsCol);
        }
        for (int i = 0; i < n; ++i) {
            auto c = topAssignments[i];
            topGroups[c].push_back(i);
        }
    }

    void buildClsPQ(int c) {
        constexpr int blockSize = 1000;
        const auto &clsMembers = topGroups[c];
        size_t clsSize = clsMembers.size();
        size_t nSample = samplePerCls * 256;
        nSample = std::min(nSample, clsSize);
        pivots[c].resize(bytePerVec * 256 * subDim);
        int nDevice;
        CHECK_CUDA_RETURN_CODE(cudaGetDeviceCount(&nDevice));
#pragma omp parallel num_threads(nThread)
        {
            assert(omp_get_thread_num() < nThread);
            for (int b = omp_get_thread_num(); b < bytePerVec; b += nThread) {
                CHECK_CUDA_RETURN_CODE(cudaSetDevice(b % nDevice));
                const float *subCent = topCentroids.data() + c * dim + b * subDim;
                int startDim = b * subDim;
                vector<float> fvecs(nSample * subDim);
                {
                    int readerCtx = reader.registerThread();
                    vector<uint32_t> indices(nSample);
                    RandomUtils::sampleInteger(indices, clsSize, nSample);
                    for (int i = 0; i < nSample; ++i) {
                        indices[i] = clsMembers[indices[i]];
                    } // 转global id
                    std::sort(indices.begin(), indices.end());
                    vector<T> originBlock(blockSize * subDim);
                    FOREACH_BLOCK(start, end, nSample, blockSize) {
                        reader.readSubVectors(readerCtx, end - start, indices.data() + start, startDim, subDim,
                                              originBlock.data());
                        biindex::typeTransfer<float, T>(fvecs.data() + (size_t) start * subDim, originBlock.data(),
                                                        (size_t) (end - start) * subDim);

                    }
//                for (int i = 0; i < nSample; ++i) {
//                    for (int j = 0; j < subDim; ++j) {
//                        fvecs[(size_t) i * subDim + j] -= subCent[j];
//                    }
//                }
                    reader.deregisterThread();
                }
                Kmeans kmeans(nSample, subDim, 256, fvecs.data(), ltHandlersEachDevice[b % nThread],
                              streamsEachDevice[b % nThread]);
                kmeans.iterate(iter);
                // save pivot and distance
                kmeans.getCentroids(pivots[c].data() + (size_t) b * 256 * subDim);
//                std::cout << "build kmeans " << c << "/" << b << " done" << std::endl;
            }
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(0));
        }
        CHECK_CUDA_RETURN_CODE(cudaSetDevice(0));
    }

    template<typename Tx>
    static inline void writeBinary(std::ofstream &out, const Tx &val) {
        out.write(reinterpret_cast<const char *>(&val), sizeof(Tx));
    }
};

#endif //BI_INDEX_BUILD_RPQ_H
