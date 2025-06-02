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
#include "scan_pq_gpu.cuh"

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

    void encodeVectors(const string &storeFilename, const string &pivotFilename) {
        int blockSize = 1000000; // GPU
        blockSize = std::min(blockSize, n);
        T *hstBlockVecs, *devBlockVecs;
        CHECK_CUDA_RETURN_CODE(cudaMallocHost(&hstBlockVecs, blockSize * dim * sizeof(T)));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devBlockVecs, blockSize * dim * sizeof(T)));
        uint8_t *devBlockCodesCol,  *hstBlockCodes;
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devBlockCodesCol, blockSize * bytePerVec * sizeof(uint8_t)));
        CHECK_CUDA_RETURN_CODE(cudaMallocHost(&hstBlockCodes, blockSize * bytePerVec * sizeof(uint8_t)));
        GpuPivotsDistance<T> gpuPivots(pivotFilename, 0);

        std::ifstream in(reader.getFilename(), std::ios::binary);
        std::ofstream out(storeFilename, std::ios::binary);
        in.seekg(8, in.beg);
        FOREACH_BLOCK(start, end, n, blockSize) {
            int bs = end - start;
            in.read(reinterpret_cast<char *>(hstBlockVecs), bs * dim * sizeof(T));
            CHECK_CUDA_RETURN_CODE(
                    cudaMemcpy(devBlockVecs, hstBlockVecs, bs * dim * sizeof(T), cudaMemcpyHostToDevice));
            gpuPivots.encode(bs, devBlockVecs, devBlockCodesCol, 0);
            devPermutation<uint8_t,uint8_t,2>(std::array<int64_t,2>({bytePerVec,bs}),std::array<int,2>({1,0}),devBlockCodesCol,reinterpret_cast<uint8_t*>(devBlockVecs),0);
            CHECK_CUDA_RETURN_CODE(cudaMemcpy(hstBlockCodes,devBlockVecs,bs*bytePerVec*sizeof(uint8_t),cudaMemcpyDeviceToHost));
            out.write(reinterpret_cast<const char *>(hstBlockCodes), bs * bytePerVec * sizeof(uint8_t));
        }
        CUDA_FREE_ALL(devBlockVecs, devBlockCodesCol);
        CUDA_FREE_HOST_ALL(hstBlockCodes, hstBlockVecs);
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
                reader.readVectors(readerCtx, end - start, indices.data()+start, originVecs.data());
                for (size_t i = 0; i < end - start; ++i) {
                    biindex::typeTransfer<float, T>(fVecs.data() + (size_t)(start + i) * subDim,
                                                    originVecs.data() + (size_t) i * dim + startDim, subDim);
                }
            }
            reader.deregisterThread();
        }
        Kmeans kmeans(ns, subDim, 256, fVecs.data(), ltHandler, stream);
        kmeans.iterate(iter);
        float *p = pivots + (size_t) subVecIdx * 256 * subDim;
        kmeans.getCentroids(p);
//        for (int i = 0; i < subDim * 256; ++i) {
//            assert(!std::isnan(p[i]));
//        }
        return p;
    }

    template<typename Tx>
    static inline void writeBinary(std::ofstream &out, const Tx &val) {
        out.write(reinterpret_cast<const char *>(&val), sizeof(Tx));
    }
};

#endif //BI_INDEX_BUILD_PQ_CUH
