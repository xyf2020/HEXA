//
// Created by xuyifei on 25-5-15.
//

#ifndef BI_INDEX_SCAN_PQ_H
#define BI_INDEX_SCAN_PQ_H

#include <string>
#include <fstream>
#include <bit>
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <thrust/pair.h>
#include "cuda_utils.cuh"
#include "defaults.h"
#include "kernels.cuh"

using std::string;

template<typename T>
class GpuPQScanner;

template<typename T>
class GpuPivotsDistance {
private:
    friend class GpuPQScanner<T>;

public:
    GpuPivotsDistance(const std::string &pivotsFilename, cudaStream_t stream) {
        std::ifstream in(pivotsFilename, std::ios::binary);
        if (!in.is_open()) {
            std::cerr << "open pivots file error" << std::endl;
            std::terminate();
        }
        size_t pivotsOffset, distanceOffset, pivotSize, distanceSize;
        readBinary(in, bytePerVec);
        readBinary(in, dim);
        readBinary(in, subDim);
        readBinary(in, pivotsOffset);
        readBinary(in, distanceOffset);
        readBinary(in, pivotSize);
        readBinary(in, distanceSize);
        assert(dim == subDim * bytePerVec);
        assert(pivotSize == dim * sizeof(float) * 256);
        assert(distanceSize == bytePerVec * sizeof(float) * 256 * 256);
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devPivots, pivotSize));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devDistances, distanceSize));
        CHECK_CUDA_RETURN_CODE(cudaMallocHost(&hstPivots, pivotSize));
        CHECK_CUDA_RETURN_CODE(cudaMallocHost(&hstDistance, distanceSize));
        in.seekg(pivotsOffset);
        in.read(reinterpret_cast<char *>(hstPivots), pivotSize);
//        for(int i=0;i<dim*256;++i){
//            assert(!std::isnan(hstPivots[i]));
//        }
        assert(subDim <= 256);
        CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(devDistances, hstPivots, pivotSize, cudaMemcpyHostToDevice,
                                               stream));
        // (bytePerVec,256,subDim) -> (bytePerVec,subDim,256)
        devPermutation<float, float, 3>(std::array<int64_t, 3>({bytePerVec, 256, subDim}),
                                        std::array<int, 3>({0, 2, 1}), devDistances, devPivots, stream);
        in.seekg(distanceOffset);
        in.read(reinterpret_cast<char *>(hstDistance), distanceSize);
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpyAsync(devDistances, hstDistance, distanceSize, cudaMemcpyHostToDevice,
                                stream));// (bytePerVec,256,256)
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devPermutedQuery, bytePerVec * queryBatchSize * subDim * sizeof(float)));
        CUDA_SYNC_STREAM(stream);
    }

    ~GpuPivotsDistance() {
        CUDA_FREE_ALL(devPivots, devDistances, devPermutedQuery);
        CUDA_FREE_HOST_ALL(hstDistance, hstPivots);
    }

    GpuPivotsDistance(const GpuPivotsDistance &) = delete;

    // devCodesCol (bytePerVec, nq)
    void encode(int nq, const T *devQuery, uint8_t *devCodesCol, cudaStream_t stream) {
        // devQuery (nq,bytePerVec,subDim) -> permute (bytePerVec,nq,subDim), mode {1,0,2}
        // devCodes (bytePerVec,nq)
        FOREACH_BLOCK(start, end, nq, queryBatchSize) {
            int qbs = end - start;
            auto q = devQuery + (size_t) start * dim;
            devPermutation<T, float, 3>(std::array<int64_t, 3>({qbs, bytePerVec, subDim}),
                                        std::array<int, 3>({1, 0, 2}), q, devPermutedQuery, stream);
            // (bpv, qbs, subDim)
            for (int i = 0; i < bytePerVec; ++i) {
                kernel_ns::distance_computing::getNearest<uint8_t>
                <<<qbs, 32, subDim * sizeof(float), stream>>>(subDim, 256,
                        devPermutedQuery + (size_t) i * qbs * subDim,
                        devPivots + (size_t) i * 256 * subDim,
                        devCodesCol + (size_t) i * nq + start,
                        nullptr);
                CUDA_SYNC_STREAM(stream);
            }
        }
        CUDA_SYNC_STREAM(stream);
    }

    int getDim() const {
        return dim;
    }

    int getBytePerVec() const {
        return bytePerVec;
    }

    int getSubDim() const {
        return subDim;
    }

    //(bytePerVec,256,subDim)
    const float *getHstPivots() const {
        return hstPivots;
    }

    const float *getHstDistances() const {
        return hstDistance;
    }

protected:
    int bytePerVec;
    int subDim;
    int dim;
    int n = -1;
    const int queryBatchSize = 1024;
    float *devPivots; //(bytePerVec,subDim,256)
    float *devDistances;
    float *devPermutedQuery = nullptr; // (bytePerVec , queryBatchSize , subDim)
    float *hstPivots;//(bytePerVec,256,subDim)
    float *hstDistance; // (bytePerVec 256,256)

    template<typename T1>
    static void readBinary(std::ifstream &in, T1 &x) {
        in.read(reinterpret_cast<char *>(&x), sizeof(T1));
    }
};

struct DevSortedQueryCode {
    int nq;
    int queryBatchSize;
    int bytePerVec;
    int *devQId = nullptr;// (bytePerVec,nq);
    int *devQSize = nullptr;// (bytePerVec,256)
    int *devQOffset = nullptr; //(bytePerVec,256)
    DevSortedQueryCode(int queryBatchSize, int bytePerVec) : queryBatchSize(queryBatchSize), bytePerVec(bytePerVec) {
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devQId, bytePerVec * queryBatchSize * sizeof(int)));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devQSize, bytePerVec * 256 * sizeof(int)));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devQOffset, bytePerVec * 256 * sizeof(int)));
    }

    ~DevSortedQueryCode() {
        CUDA_FREE_ALL(devQId, devQSize, devQOffset);
    }

    void setData(int nq, uint8_t *devCodesCol, cudaStream_t stream) {
        this->nq = nq;
        assert(nq <= queryBatchSize);
        kernel_ns::distance_computing::sortQueryCode<<<bytePerVec, 256, 0, stream>>>(nq, devCodesCol, devQId, devQSize, devQOffset);
        CUDA_SYNC_STREAM(stream);
    }
};

template<typename T>
class GpuPQScanner {
public:
    GpuPQScanner(int queryBatchSize, int maxK, const GpuPivotsDistance<T> &gpuPivotsDistance,
                 cudaStream_t stream) : stream(stream),
                                        gpuPivots(gpuPivotsDistance),
                                        devBaseCodes(gpuPivotsDistance.bytePerVec, blockSize, 0),
                                        midResult(maxK, queryBatchSize, gpuPivotsDistance.bytePerVec, gpuPivotsDistance.subDim,
                                                  blockSize) {
        assert(maxK <= 1024);
        assert(std::has_single_bit(static_cast<uint32_t>(maxK)));
        assert(maxK >= 32);
    }

    ~GpuPQScanner() {
    }

    void loadData(int n, uint8_t *codes) {
        assert(n > 0);
        bool flag = !isPinned((void *) codes);
        if (flag) {

            CHECK_CUDA_CURRENT_LAST_ERROR();
            flag = cudaHostRegister((void *) codes, (size_t)n * gpuPivots.bytePerVec * sizeof(uint8_t),
                                    cudaHostRegisterDefault) == cudaSuccess;
            cudaGetLastError();
//            CHECK_CUDA_RETURN_CODE(cudaHostRegister((void *) codes, n * gpuPivots.bytePerVec * sizeof(uint8_t),
//                                                    cudaHostRegisterDefault));
        }
        devBaseCodes.setData(n, codes, stream);
        if (flag) {
            CUDA_HOST_UNREGISTER_ALL(codes);
        }
    }

    // devResult (nq,K)
    // 如果此时devResult为空，initResultFlag=true，则第一次输入可以化简为直接写入，无需合并操作
    void search(bool initResultFlag, int K, const DevSortedQueryCode &devSortedQueryCode, int *devResIndices,
                float *devResDist) {
        assert(std::has_single_bit(static_cast<uint32_t>(K)));
        assert(devSortedQueryCode.nq <= midResult.queryBatchSize);
        dim3 gridDim(256, devBaseCodes.bytePerVec);
        int alignedK = static_cast<int>(std::bit_ceil(static_cast<uint32_t>(K)));
        int m = std::max(alignedK, blockSize);
        auto f = [&](auto BLOCK_THREADS, auto TOPK_THREADS) {
            constexpr int blockThreads = BLOCK_THREADS.value;
            FOREACH_BLOCK(start, end, devBaseCodes.n, blockSize) {
                int bs = end - start;
                // devBaseCodes.getData() (nbs,bytePerVec, bs)
                kernel_ns::distance_computing::pqCodeToDistance<<<gridDim, 32, 0, stream>>>(devSortedQueryCode.nq,
                        bs,
                        devSortedQueryCode.devQId,
                        devSortedQueryCode.devQSize,
                        devSortedQueryCode.devQOffset,
                        gpuPivots.devDistances,
                        devBaseCodes.getData() + (size_t) start * devBaseCodes.bytePerVec,
                        midResult.devDist
                );
//                CUDA_SYNC_STREAM(stream);
//                CHECK_CUDA_CURRENT_LAST_ERROR();
                using kernel_ns::distance_computing::matrixSumRowInplace;
                // midResult.devDist: (bytePerVec,nq,bs)
                matrixSumRowInplace<float><<<NUM_ITER((size_t) devSortedQueryCode.nq * bs, 32), 32, 0, stream>>>(
                        devBaseCodes.bytePerVec, devSortedQueryCode.nq * bs, midResult.devDist);
//                CUDA_SYNC_STREAM(stream);
//                CHECK_CUDA_CURRENT_LAST_ERROR();
                // midResult.devDist: (nq,bs)

                {
                    static std::once_flag flag;
                    std::call_once(flag, [&]() {
                        cudaFuncAttributes attr;
                        cudaFuncGetAttributes(&attr, kernel_ns::topk::updateTopk<BLOCK_THREADS, TOPK_THREADS>);
                        printf("Shared memory used by function: %d bytes\n", attr.sharedSizeBytes);
                        printf("Register count used by function: %d\n", attr.numRegs);
                        printf("Max threads per block for function: %d\n", attr.maxThreadsPerBlock);
                        printf("Constant memory used by function: %d bytes\n", attr.constSizeBytes);
                        printf("Local memory used by function: %d bytes\n", attr.localSizeBytes);
                    });
                }

                if (initResultFlag && start == 0) {
                    using BlockMergeSortT = cub::BlockMergeSort<float, blockThreads, 1, int>;
                    constexpr int sharedSize = sizeof(typename BlockMergeSortT::TempStorage);
                    kernel_ns::topk::fillTopK<BLOCK_THREADS, 1><<<devSortedQueryCode.nq, blockThreads, sharedSize, stream>>>(K,
                            bs, start, midResult.devDist, devResIndices, devResDist);
                } else {
                    using BlockMergeSortT = cub::BlockMergeSort<float, blockThreads, 1, int>;
                    constexpr int sharedSize = sizeof(typename BlockMergeSortT::TempStorage);
                    kernel_ns::topk::updateTopk<BLOCK_THREADS, TOPK_THREADS><<<devSortedQueryCode.nq, blockThreads, sharedSize, stream>>>(K,
                            bs, start, midResult.devDist, devResIndices, devResDist);
                }
//                CUDA_SYNC_STREAM(stream);
//                CHECK_CUDA_CURRENT_LAST_ERROR();
            }
        };
        if (m == 1024) {
            assert(false);
        } else if (m == 512) {
            if (alignedK == 512) {
                f(std::integral_constant<int, 512>{}, std::integral_constant<int, 512>{});
            } else if (alignedK == 256) {
                f(std::integral_constant<int, 512>{}, std::integral_constant<int, 256>{});
            } else if (alignedK == 128) {
                f(std::integral_constant<int, 512>{}, std::integral_constant<int, 128>{});
            } else {
                f(std::integral_constant<int, 512>{}, std::integral_constant<int, 64>{});
            }
        } else if (m == 256) {
            if (alignedK == 256) {
                f(std::integral_constant<int, 256>{}, std::integral_constant<int, 256>{});
            } else if (alignedK == 128) {
                f(std::integral_constant<int, 256>{}, std::integral_constant<int, 128>{});
            } else if (alignedK == 64) {
                f(std::integral_constant<int, 256>{}, std::integral_constant<int, 64>{});
            } else {
                f(std::integral_constant<int, 256>{}, std::integral_constant<int, 32>{});
            }
        } else if (m == 128) {
            if (alignedK == 128) {
                f(std::integral_constant<int, 128>{}, std::integral_constant<int, 128>{});
            } else if (alignedK == 64) {
                f(std::integral_constant<int, 128>{}, std::integral_constant<int, 64>{});
            } else {
                f(std::integral_constant<int, 128>{}, std::integral_constant<int, 32>{});
            }
        } else if (m == 64) {
            if (alignedK == 64) {
                f(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{});
            } else {
                f(std::integral_constant<int, 64>{}, std::integral_constant<int, 32>{});
            }
        } else {
            assert(false);
        }
        CUDA_SYNC_STREAM(stream);
        // midResult devRes (nq, K)
    }

private:
    static constexpr int blockSize = 512;
    static_assert(std::has_single_bit(static_cast<uint32_t>(blockSize)));

    struct MidResult {
        int maxK;
        int queryBatchSize = 0;
        int blockSize;
        int bytePerVec;
        int subDim;
        float *devDist = nullptr; // (bytePerVec,queryBatchSize,blockSize)

        MidResult(int maxK, int queryBatchSize, int bytePerVec, int subDim, int blockSize) : maxK(maxK),
                                                                                             blockSize(blockSize),
                                                                                             queryBatchSize(
                                                                                                     queryBatchSize),
                                                                                             bytePerVec(bytePerVec),
                                                                                             subDim(subDim) {
            assert(std::has_single_bit(static_cast<uint32_t>(maxK)));
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&devDist, (size_t)bytePerVec * queryBatchSize * blockSize * sizeof(float)));
        }

        ~MidResult() {
            CUDA_FREE_ALL(devDist);
        }
    } midResult;

    struct DevBaseCodes {
        uint8_t *devData = nullptr;
        uint8_t *devData0 = nullptr;
        size_t space = 0;
        int n = 0;
        int bytePerVec = 0;
        int blockSize;

        DevBaseCodes(int bytePerVec, int blockSize, size_t preAlloc) : bytePerVec(bytePerVec), blockSize(blockSize) {
            assert(bytePerVec > 0);
            if (preAlloc > 0) {
                CHECK_CUDA_RETURN_CODE(cudaMalloc(&devData, preAlloc));
                CHECK_CUDA_RETURN_CODE(cudaMalloc(&devData0, preAlloc));
            }
            space = preAlloc;
        }

        ~DevBaseCodes() {
            if (devData) {
                CUDA_FREE_ALL(devData, devData0);
                space = 0;
            }
        }

        void setData(int _n, const uint8_t *codes, cudaStream_t stream) {
            this->n = _n;
            int nbs = NUM_ITER(n, blockSize);
            int alignedN = nbs * blockSize;
            // 申请空间，_n要对blockSize对齐
            size_t needSpace = sizeof(uint8_t) * alignedN * bytePerVec;
            CHECK_CUDA_CURRENT_LAST_ERROR();
            if (space && needSpace > space) {
                CUDA_FREE_ALL(devData, devData0);
                space = needSpace;
                CHECK_CUDA_RETURN_CODE(cudaMalloc(&devData, space));
                CHECK_CUDA_RETURN_CODE(cudaMalloc(&devData0, space));
            } else if (space == 0) {
                space = needSpace;
                CHECK_CUDA_RETURN_CODE(cudaMalloc(&devData, space));
                CHECK_CUDA_RETURN_CODE(cudaMalloc(&devData0, space));
            }
            CHECK_CUDA_CURRENT_LAST_ERROR();
            CHECK_CUDA_RETURN_CODE(
                    cudaMemcpyAsync(devData0, codes, (size_t)sizeof(uint8_t) * n * bytePerVec, cudaMemcpyHostToDevice, stream));
            // codes : (n,bytePerVec) 首先我们希望将n补全到bs的整数倍，(nbs,bs,bytePerVec), 然后交换后两个维度，变成(nbs,bytePerVec, bs)
            // 将第一个维度看作为索引，后边两个维度看作矩阵，那么最后一个矩阵(bytePerVec, bs)，如果数据没有填充满bs，其中的padding补充在了每一行的末尾。这不方便后续计算
            // 在最后一个矩阵有padding的情况下，对他进行专门处理，把padding从每行的末尾移动到整体的末尾。bs1为实际上有数据尺寸，那么将其变为[(bytePerVec,bs1),(bytePerVec * (bs-bs1))padding]
//            devPermutation<uint8_t, uint8_t, 3>(std::array<int64_t, 3>({nbs, blockSize, bytePerVec}),
//                                                std::array<int, 3>({0, 2, 1}), devData0, devData, stream);
//            if (n != alignedN) {
//                auto p = devData + bytePerVec * blockSize * (nbs - 1) * sizeof(uint8_t);
//                auto p0 = devData0 + bytePerVec * blockSize * (nbs - 1) * sizeof(uint8_t); // (restN, bytePerVec)
//                devPermutation<uint8_t, uint8_t, 2>(std::array<int64_t, 2>({alignedN - n, bytePerVec}),
//                                                    std::array<int, 2>({0, 1}), p0, p, stream);
//            }
            FOREACH_BLOCK(start, end, n, blockSize) {
                int bs = end - start;
                auto p = devData + (size_t) start * bytePerVec;
                auto p0 = devData0 + (size_t) start * bytePerVec;
                devPermutation<uint8_t, uint8_t, 2>(std::array<int64_t, 2>({bs, bytePerVec}),
                                                    std::array<int, 2>({1, 0}), p0, p, stream);
            }
            CUDA_SYNC_STREAM(stream);
        }

        inline const uint8_t *getData() const {
            return devData;
        }
    } devBaseCodes;

    cudaStream_t stream;
    const GpuPivotsDistance<T> &gpuPivots;
};

#endif //BI_INDEX_SCAN_PQ_H
