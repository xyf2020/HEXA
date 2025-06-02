//
// Created by xuyifei on 25-5-26.
//

#ifndef BI_INDEX_SCAN_APQ_CUH_CUH
#define BI_INDEX_SCAN_APQ_CUH_CUH

#include <thrust/device_vector.h>
#include <thrust/transform.h>
#include <bit>
#include <cub/cub.cuh>
#include "kernels.cuh"
#include "cuda_utils.cuh"

template<typename T>
class GpuPivots {
public:
    GpuPivots(const std::string &pivotsFilename, cudaStream_t stream) {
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
        assert(pivotSize == sizeof(float) * dim * 256);
        assert(distanceSize == sizeof(float) * bytePerVec * 256 * 256);
        assert(subDim <= 256);
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devPivots, pivotSize));
        CHECK_CUDA_RETURN_CODE(cudaMallocHost(&hstPivots, pivotSize));
        in.seekg(pivotsOffset);
        in.read(reinterpret_cast<char *>(hstPivots), pivotSize);
        float *tmpPivots;
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&tmpPivots, pivotSize));
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpyAsync(tmpPivots, hstPivots, pivotSize, cudaMemcpyHostToDevice, stream));
        devPermutation<float, float, 3>(std::array<int64_t, 3>({bytePerVec, 256, subDim}),
                                        std::array<int, 3>({0, 2, 1}), tmpPivots, devPivots, stream);
        CUDA_SYNC_STREAM(stream);
        CUDA_FREE_ALL(tmpPivots);
    }

    ~GpuPivots() {
        CUDA_FREE_ALL(devPivots);
        CUDA_FREE_HOST_ALL(hstPivots);
    }

    GpuPivots(const GpuPivots &) = delete;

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
    [[nodiscard]] const float *getHstPivots() const {
        return hstPivots;
    }

    //(bytePerVec,subDim,256)
    [[nodiscard]] const float *getDevPivots() const {
        return devPivots;
    }

private:
    int bytePerVec;
    int subDim;
    int dim;
    int n = -1;
    float *devPivots; //(bytePerVec,subDim,256)
    float *hstPivots;//(bytePerVec,256,subDim)

    template<typename T1>
    static void readBinary(std::ifstream &in, T1 &x) {
        in.read(reinterpret_cast<char *>(&x), sizeof(T1));
    }
};

template<typename vec_t>
class GpuAPQScanner {
public:
    GpuAPQScanner(int queryBatchSize, int maxK, const GpuPivots<vec_t> &gpuPivots, cudaStream_t stream)
            : queryBatchSize(queryBatchSize), maxK(maxK), bytePerVec(gpuPivots.getBytePerVec()),
              dim(gpuPivots.getDim()), subDim(gpuPivots.getSubDim()), gpuPivots(gpuPivots), stream(stream),
              devBaseCodes(blockSize, bytePerVec), midResult(maxK, queryBatchSize, bytePerVec, subDim, blockSize) {
        assert(std::has_single_bit(static_cast<uint32_t>(maxK)));
        assert(maxK <= blockSize);
    }

    void loadData(int n, uint8_t *codes) {
        assert(n > 0);
        bool flag = !isPinned((void *) codes);
        if (flag) {

            CHECK_CUDA_CURRENT_LAST_ERROR();
            flag = cudaHostRegister((void *) codes, (size_t) n * bytePerVec * sizeof(uint8_t),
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

    // devQuery (nq, bytePerVec,subDim)
    void search(bool initResultFlag, int K, int nq, const vec_t *devQuery, int *devResIndices, float *devResDist) {
        assert(K > 0);
        assert(K <= maxK);
        assert(nq <= queryBatchSize);
        int alignedK = static_cast<int>(std::bit_ceil(static_cast<uint32_t>(K)));
        // devQuery (nq, bytePerVec,subDim); gpuPivots.getDevPivots (bytePerVec,subDim,256))
        // midResult.devDistBook (nq, bytePerVec,256);
        dim3 gridDim(bytePerVec, nq);
        kernel_ns::apq_scan::makeQueryDistBook<vec_t><<<gridDim, 32, sizeof(float) *
                                                                     subDim, stream>>>(subDim, devQuery, gpuPivots.getDevPivots(), midResult.devDistBook);
        auto f = [&](auto BLOCK_THREADS, auto TOPK_THREADS) {
            auto bc = devBaseCodes.getData();
            constexpr int blockThreads = BLOCK_THREADS.value;
            FOREACH_BLOCK(start, end, devBaseCodes.n, blockSize) {
                int bs = end - start;
                kernel_ns::apq_scan::apqCodeToDistance<<<gridDim, 32, 0, stream>>>(bs, midResult.devDistBook, bc +
                                                                                                              (size_t) start *
                                                                                                              bytePerVec, midResult.devDist);
                CUDA_SYNC_STREAM(stream);
                CHECK_CUDA_LAST_ERROR();
                using kernel_ns::distance_computing::matrixSumRowInplace;
                matrixSumRowInplace<float><<<NUM_ITER((size_t) nq * bs, 32), 32, 0, stream>>>(bytePerVec,
                                                                                              nq * bs,
                                                                                              midResult.devDist);
                if (initResultFlag && start == 0) {
                    using BlockMergeSortT = cub::BlockMergeSort<float, blockThreads, 1, int>;
                    constexpr int sharedSize = sizeof(typename BlockMergeSortT::TempStorage);
                    kernel_ns::topk::fillTopK<BLOCK_THREADS, 1><<<nq, blockThreads, sharedSize, stream>>>(K, bs, start, midResult.devDist, devResIndices, devResDist);
                } else {
                    using BlockMergeSortT = cub::BlockMergeSort<float, blockThreads, 1, int>;
                    constexpr int sharedSize = sizeof(typename BlockMergeSortT::TempStorage);
                    kernel_ns::topk::updateTopk<BLOCK_THREADS, TOPK_THREADS><<<nq, blockThreads, sharedSize, stream>>>(K, bs, start, midResult.devDist, devResIndices, devResDist);
                }
            }
        };
        int m = std::max(alignedK, blockSize);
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
    }

private:
    static constexpr int blockSize = 512;
    int queryBatchSize;
    int maxK;
    int bytePerVec;
    int dim;
    int subDim;
    const GpuPivots<vec_t> &gpuPivots;
    cudaStream_t stream;

    struct DevBaseCodes {
        int blockSize;
        int n;
        int bytePerVec;
        size_t space = 0;
        uint8_t *devData = nullptr; // (nbs, bytePerVec,bs)

        DevBaseCodes(int blockSize, int bytePerVec) : blockSize(blockSize), bytePerVec(bytePerVec) {}

        ~DevBaseCodes() {
            if (devData) {
                CUDA_FREE_ALL(devData);
            }
        }

        void setData(int _n, const uint8_t *codes, cudaStream_t stream) {
            n = _n;
            int nbs = NUM_ITER(n, blockSize);
            int alignedN = nbs * blockSize;
            size_t needSpace = sizeof(uint8_t) * alignedN * bytePerVec;
            if (needSpace > space) {
                if (space) {
                    CUDA_FREE_ALL(devData);
                }
                space = needSpace;
                CHECK_CUDA_RETURN_CODE(cudaMalloc(&devData, space));
            }
            uint8_t *devData0;
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&devData0, sizeof(uint8_t) * n * bytePerVec));
            CHECK_CUDA_RETURN_CODE(
                    cudaMemcpyAsync(devData0, codes, (size_t) sizeof(uint8_t) * n * bytePerVec, cudaMemcpyHostToDevice,
                                    stream));
            FOREACH_BLOCK(start, end, n, blockSize) {
                int bs = end - start;
                auto p = devData + (size_t) start * bytePerVec;
                auto p0 = devData0 + (size_t) start * bytePerVec;
                devPermutation<uint8_t, uint8_t, 2>(std::array<int64_t, 2>({bs, bytePerVec}),
                                                    std::array<int, 2>({1, 0}), p0, p, stream);
            }
            CUDA_SYNC_STREAM(stream);
            CUDA_FREE_ALL(devData0);
        }

        // codes : (n,bytePerVec) 首先我们希望将n补全到bs的整数倍，(nbs,bs,bytePerVec), 然后交换后两个维度，变成(nbs,bytePerVec, bs)
        // 将第一个维度看作为索引，后边两个维度看作矩阵，那么最后一个矩阵(bytePerVec, bs)，如果数据没有填充满bs，其中的padding补充在了每一行的末尾。这不方便后续计算
        // 在最后一个矩阵有padding的情况下，对他进行专门处理，把padding从每行的末尾移动到整体的末尾。bs1为实际上有数据尺寸，那么将其变为[(bytePerVec,bs1),(bytePerVec * (bs-bs1))padding]
        [[nodiscard]] inline const uint8_t *getData() const {
            return devData;
        }

    } devBaseCodes;

    struct MidResult {
        int maxK;
        int queryBatchSize = 0;
        int blockSize;
        int bytePerVec;
        int subDim;
        int dim;
        float *devDist = nullptr; // (bytePerVec,queryBatchSize,blockSize) 中间结果
        float *devDistBook = nullptr; // (gbs, bytePerVec,256) // 每个query距离每个subVec的距离

        MidResult(int maxK, int queryBatchSize, int bytePerVec, int subDim, int blockSize) : maxK(maxK),
                                                                                             blockSize(blockSize),
                                                                                             queryBatchSize(
                                                                                                     queryBatchSize),
                                                                                             bytePerVec(bytePerVec),
                                                                                             subDim(subDim),
                                                                                             dim(subDim * bytePerVec) {
            assert(std::has_single_bit(static_cast<uint32_t>(maxK)));
            CHECK_CUDA_RETURN_CODE(
                    cudaMalloc(&devDist, (size_t) bytePerVec * queryBatchSize * blockSize * sizeof(float)));
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&devDistBook, sizeof(float) * queryBatchSize * bytePerVec * 256));
        }

        ~MidResult() {
            CUDA_FREE_ALL(devDist, devDistBook);
        }
    } midResult;

};

#endif //BI_INDEX_SCAN_APQ_CUH_CUH
