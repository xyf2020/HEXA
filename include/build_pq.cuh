//
// Created by xuyifei on 25-5-12.
//

#ifndef BI_INDEX_BUILD_PQ_CUH
#define BI_INDEX_BUILD_PQ_CUH

#include <fstream>
#include <omp.h>
#include <vector>
#include <cassert>
#include <string>
#include <cublas_v2.h>
#include <thrust/device_vector.h>
#include "file_vector_reader.h"
#include "random_utils.h"
#include "cuda_utils.cuh"
#include "common_utils.h"
#include "kmeans.cuh"
#include "gpu_distance_utils.cuh"
#include "defaults.h"

using std::vector, std::string;

template<typename T>
class BuildPQ {
public:
    BuildPQ(int bytePerVec, int samplePerCls, int iter, int nThread, FileVectorReader<T> &reader) : bytePerVec(
            bytePerVec), samplePerCls(samplePerCls), iter(iter), nThread(nThread), streams(nThread), handlers(nThread),
                                                                                                    reader(reader),
                                                                                                    ltHandlers(
                                                                                                            nThread) {
        dim = reader.getDim();
        n = reader.getN();
        assert(n >= 512);
        assert(bytePerVec <= dim);
        assert(dim % bytePerVec == 0);
        subDim = dim / bytePerVec;
        pivotSize = bytePerVec * 256 * subDim * sizeof(float);
        distanceSize = bytePerVec * 256 * 256 * sizeof(float);
        pivots = (float *) aligned_alloc(512, pivotSize);
        distances = (float *) aligned_alloc(512, distanceSize);
        for (int i = 0; i < nThread; ++i) {
            CHECK_CUDA_RETURN_CODE(cudaStreamCreate(&streams[i]));
            CHECK_CUBLAS_STATUS(cublasCreate_v2(&handlers[i]));
            CHECK_CUBLAS_STATUS(cublasSetStream_v2(handlers[i], streams[i]));
            CHECK_CUBLAS_STATUS(cublasLtCreate(&ltHandlers[i]));
        }
#pragma omp parallel for num_threads(nThread)
        for (int subVecIdx = 0; subVecIdx < bytePerVec; ++subVecIdx) {
            auto tid = omp_get_thread_num();
            auto p = makePivotForSubVec(subVecIdx, ltHandlers[tid], streams[tid]);
            gpu_distance_utils::crossDistance<float, float, DistanceType::l2>(subDim, 256, 256, p, p,
                                                                              distances + (size_t) subVecIdx *
                                                                                          256 * 256, ltHandlers[tid],
                                                                              streams[tid]);
        }
    }

    ~BuildPQ() {
        free(pivots);
        free(distances);
        for (auto &x: handlers) {
            CHECK_CUBLAS_STATUS(cublasDestroy_v2(x));
        }
        for (auto &x: streams) {
            CHECK_CUDA_RETURN_CODE(cudaStreamDestroy(x));
        }
        for (auto &x: ltHandlers) {
            CHECK_CUBLAS_STATUS(cublasLtDestroy(x));
        }
    }

    void saveCodebook(const std::string &storeFilename) {
        size_t pivotOffset = PQ_META_DATA_SIZE;
        size_t distanceOffset = pivotOffset + pivotSize;
        std::ofstream out(storeFilename, std::ios::binary);
        out.seekp(0, std::ofstream::beg);
        writeBinary(out, bytePerVec);
        writeBinary(out, dim);
        writeBinary(out, subDim);
        writeBinary(out, pivotOffset);
        writeBinary(out, distanceOffset);
        writeBinary(out, pivotSize);
        writeBinary(out, distanceSize);
        out.seekp(pivotOffset, out.beg);
        out.write(reinterpret_cast<const char *>(pivots), pivotSize);
        out.seekp(distanceOffset, out.beg);
        out.write(reinterpret_cast<const char *>(distances), distanceSize);
    }

    void encodeVectors(const string &storeFilename) {
        int blockSize = 100000; // GPU
        blockSize = std::min(blockSize, n);
        vector<uint8_t> blockCodes(blockSize * bytePerVec);
        vector<T> blockVecs(blockSize * dim);
        vector<float *> devPivotsColArr(bytePerVec); // bytePerVec * (256, subDim)col
        CUDA_MALLOC_ARR(devPivotsColArr.data(), bytePerVec, 256 * subDim * sizeof(float));
        // pivots bytePerVec * 256 * sub_dim
        { // make devPivotsColArr
            float *devPivots;
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&devPivots, pivotSize));
            CHECK_CUDA_RETURN_CODE(
                    cudaMemcpy(devPivots, pivots, pivotSize, cudaMemcpyHostToDevice)); // bytePerVec * (256, subDim)row

#pragma omp parallel for num_threads(nThread)
            for (int i = 0; i < bytePerVec; ++i) {
                int tid = omp_get_thread_num();
                devTranspose(256, subDim, devPivots + (size_t) 256 * subDim * i, devPivotsColArr[i], ltHandlers[tid],
                             streams[tid]);
            }
            CUDA_FREE_ALL(devPivots);
        }

        std::ifstream in(reader.getFilename(), std::ios::binary);
        std::ofstream out(storeFilename, std::ios::binary);
        in.seekg(8, in.beg);
        char *dev1;
        char *dev2;
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&dev1, blockSize * dim * sizeof(float)));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&dev2, blockSize * dim * sizeof(float)));
        uint8_t *devCodes;
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCodes, blockSize * bytePerVec * sizeof(uint8_t)));
        FOREACH_BLOCK(start, end, (size_t) n, (size_t) blockSize) {
            int bs = end - start;
            // load ssd->ram
            in.read(reinterpret_cast<char *>(blockVecs.data()), bs * dim * sizeof(T));
            // extract each subDim and convert to float
            // then compute code
            if constexpr (std::is_same_v<T, float>) {
                CHECK_CUDA_RETURN_CODE(
                        cudaMemcpyAsync(dev1, blockVecs.data(), bs * dim * sizeof(float), cudaMemcpyHostToDevice,
                                        streams[0]));
            } else {
                CHECK_CUDA_RETURN_CODE(
                        cudaMemcpyAsync(dev2, blockVecs.data(), bs * dim * sizeof(T), cudaMemcpyHostToDevice,
                                        streams[0]));
                CUDA_SYNC_STREAM(streams[0]);
                thrust::device_vector<float> dvTar(dev1, dev1 + bs * dim * sizeof(float));
                thrust::device_vector<T> dvSrc(dev2, dev2 + bs * dim * sizeof(T));
                thrust::transform(dvSrc.begin(), dvSrc.end(), dvTar.begin(), []__host__ __device__(T x) {
                    return static_cast<float>(x);
                });
            }
            CUDA_SYNC_STREAM(streams[0]);
            devTranspose(bs, dim, reinterpret_cast<const float *>(dev1), reinterpret_cast<float *>(dev2), ltHandlers[0],
                         streams[0]);
            CUDA_SYNC_STREAM(streams[0]);
            // dev2: (dim, bs)row
#pragma omp parallel for num_threads(nThread)
            for (int i = 0; i < bytePerVec; ++i) {
                int tid = omp_get_thread_num();
                devTranspose(subDim, bs, reinterpret_cast<const float *>(dev2) + i * subDim * bs,
                             reinterpret_cast<float *>(dev1) + i * subDim * bs, ltHandlers[tid], streams[tid]);
                // dev1: (bytePerVec, bs, subDim)row
                distance_computing::kernel_ns::getNearest<uint8_t><<<bs, 32, subDim *
                                                                             sizeof(float), streams[omp_get_thread_num()]>>>(subDim, 256,
                        reinterpret_cast<const float *>(dev1) + i * subDim * bs, devPivotsColArr[i],
                        reinterpret_cast<uint8_t *>(dev2) + bs * i, nullptr);
                // dev2: (bytePerVec, bs)row
            }
            for (int i = 0; i < nThread; ++i) {
                CUDA_SYNC_STREAM(streams[i]);
            }
            // dev2->transpose->devCodes
//            devTranspose(bytePerVec, bs, reinterpret_cast<const uint8_t *>(dev2), devCodes, ltHandlers[0], streams[0]);
            devPermutation<uint8_t,uint8_t,2>(std::array<int64_t,2>({bytePerVec,bs}),std::array<int,2>({1,0}),reinterpret_cast<const uint8_t *>(dev2), devCodes,streams[0]);
            CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(blockCodes.data(), devCodes, bs * bytePerVec * sizeof(uint8_t),
                                                   cudaMemcpyDeviceToHost, streams[0]));
            CUDA_SYNC_STREAM(streams[0]);
            out.write(reinterpret_cast<const char *>(blockCodes.data()), bs * bytePerVec * sizeof(uint8_t));
        }
        CUDA_FREE_VECTOR(devPivotsColArr);
        CUDA_FREE_ALL(dev1, dev2, devCodes);
    }

private:
    int n;
    int bytePerVec;
    int samplePerCls;
    int dim;
    int subDim;
    int iter;
    int nThread;
    size_t pivotSize;
    size_t distanceSize;
    float *pivots; // bytePerVec * 256 * sub_dim
    float *distances; // bytePerVec * 256 * 256
    std::vector<cudaStream_t> streams;
    std::vector<cublasHandle_t> handlers;
    std::vector<cublasLtHandle_t> ltHandlers;
    FileVectorReader<T> &reader;

    float *makePivotForSubVec(int subVecIdx, cublasLtHandle_t ltHandler, cudaStream_t stream) {
        int startDim = subVecIdx * subDim;
        int endDim = startDim + subDim;
        int ns = 256 * samplePerCls;
        ns = std::min(ns, n);
        std::vector<float> fVecs(ns * subDim); // ns * subDim
        {
            std::vector<uint32_t> indices(ns);
            RandomUtils::sampleInteger(indices, n, ns);
            const int blockSize = 1000;
            int readerCtx = reader.registerThread();
            std::vector<T> originVecs(blockSize * dim);
            FOREACH_BLOCK(start, end, ns, blockSize) {
                reader.readVectors(readerCtx, end - start, indices.data(), originVecs.data());
                for (size_t i = 0; i < end - start; ++i) {
                    biindex::typeTransfer<float, T>(fVecs.data() + (start + i) * subDim,
                                                    originVecs.data() + (size_t) i * dim + startDim, subDim);
                }
            }
            reader.deregisterThread();
        }
        Kmeans kmeans(ns, subDim, 256, fVecs.data(), ltHandler, stream);
        kmeans.iterate(iter);
        float *p = pivots + (size_t) subVecIdx * 256 * subDim;
        kmeans.getCentroids(p);
        for(int i=0;i<subDim*256;++i){
            assert(!std::isnan(p[i]));
        }
        return p;
    }

    template<typename Tx>
    static inline void writeBinary(std::ofstream &out, const Tx &val) {
        out.write(reinterpret_cast<const char *>(&val), sizeof(Tx));
    }
};

#endif //BI_INDEX_BUILD_PQ_CUH
