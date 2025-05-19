//
// Created by xuyifei on 25-5-15.
//

#ifndef BI_INDEX_SCAN_PQ_H
#define BI_INDEX_SCAN_PQ_H

#include <string>
#include <fstream>
#include <cuda.h>
#include <cuda_runtime.h>
#include <thrust/pair.h>
#include "cuda_utils.cuh"
#include "defaults.h"
#include "kernels.cuh"

using std::string;

template<typename T>
class GpuPQScanner;

template<typename T>
class GpuPivots {
private:
    friend class GpuPQScanner<T>;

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
        assert(subDim<=256);
        CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(devDistances, hstPivots, pivotSize, cudaMemcpyHostToDevice,
                                               stream));
        // (bytePerVec,256,subDim) -> (bytePerVec,subDim,256
        devPermutation<float,float,3>(std::array<int64_t,3>({bytePerVec,256,subDim}),std::array<int,3>({0,2,1}),devDistances,devPivots,stream);
        in.seekg(distanceOffset);
        in.read(reinterpret_cast<char *>(hstDistance), distanceSize);
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpyAsync(devDistances, hstDistance, distanceSize, cudaMemcpyHostToDevice,
                                stream));// (bytePerVec,256,256)
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devPermutedQuery, bytePerVec * queryBatchSize * subDim * sizeof(float)));
        CUDA_SYNC_STREAM(stream);
    }

    ~GpuPivots() {
        CUDA_FREE_ALL(devPivots, devDistances, devPermutedQuery);
        CUDA_FREE_HOST_ALL(hstDistance, hstPivots);
    }

    GpuPivots(const GpuPivots &) = delete;

    void encode(int nq, const T *devQuery, uint8_t *devCodesCol, cudaStream_t stream) {
        // devQuery (nq,bytePerVec,subDim) -> permute (bytePerVec,nq,subDim), mode {1,0,2}
        // devCodes (bytePerVec,nq)
        FOREACH_BLOCK(start,end,nq,queryBatchSize){
            int qbs=end-start;
            auto q=devQuery+(size_t)start*dim;
            devPermutation<T,float,3>(std::array<int64_t,3>({qbs, bytePerVec, subDim}),std::array<int,3>({1,0,2}),q,devPermutedQuery,stream);
            // (bpv, qbs, subDim)
            for(int i=0;i<bytePerVec;++i){
                distance_computing::kernel_ns::getNearest<uint8_t>
                        <<<qbs,32,subDim*sizeof(float),stream>>>(subDim,256,
                                                                 devPermutedQuery+(size_t)i*qbs*subDim,
                                                                 devPivots+(size_t)i*256*subDim,
                                                                 devCodesCol+(size_t)i*nq+start,
                                                                 nullptr);
                CUDA_SYNC_STREAM(stream);
            }
        }
        CUDA_SYNC_STREAM(stream);
    }

    int getDim()const {
        return dim;
    }
    int getBytePerVec()const {
        return bytePerVec;
    }
    int getSubDim()const {
        return subDim;
    }
    const float *getHstPivots()const{
        return hstPivots;
    }
    const float *getHstDistances()const{
        return hstDistance;
    }

protected:
    int bytePerVec;
    int subDim;
    int dim;
    int n = -1;
    const int queryBatchSize = 1024;
    float *devPivots;
    float *devDistances;
    float *devPermutedQuery = nullptr; // (bytePerVec , queryBatchSize , subDim)
    float *hstPivots, *hstDistance;

    template<typename T1>
    static void readBinary(std::ifstream &in, T1 &x) {
        in.read(reinterpret_cast<char *>(&x), sizeof(T1));
    }
};

template<typename T>
class GpuPQScanner {
public:
    GpuPQScanner(int queryBatchSize, int maxK, const GpuPivots<T> &gpuPivots,
                 cudaStream_t stream) : stream(stream),
                                        gpuPivots(gpuPivots),
                                        devBaseCodes(gpuPivots.bytePerVec, 0),
                                        midResult(maxK, queryBatchSize, gpuPivots.bytePerVec, gpuPivots.subDim) {
    }

    ~GpuPQScanner() {
    }

    void loadData(int n, uint8_t *codes) {
        assert(n > 0);
        bool flag = !isPinned((void *) codes);
        if (flag) {
            CHECK_CUDA_RETURN_CODE(cudaHostRegister((void *) codes, n * gpuPivots.bytePerVec * sizeof(uint8_t),
                                                    cudaHostRegisterDefault));
        }
        devBaseCodes.setDataAsync(n, codes, stream);
        CUDA_SYNC_STREAM(stream);
        if (flag) {
            CUDA_HOST_UNREGISTER_ALL(codes);
        }
    }

    //
    void search(int nq, int K, const uint8_t *queryCodesCol){
        // todo
    }

private:

    struct MidResult {
        int maxK = 100;
        int queryBatchSize = 0;
        int blockSize = 1024;
        int bytePerVec;
        int subDim;
        uint8_t *devQueryCodes = nullptr; // (bytePerVec,queryBatchSize);
        float *devDist = nullptr; // (bytePerVec,queryBatchSize,blockSize)
        thrust::pair<float, int> *devRes = nullptr; // (queryBatchSize,maxK)

        MidResult(int maxK, int queryBatchSize, int bytePerVec, int subDim) : maxK(maxK),
                                                                              queryBatchSize(queryBatchSize),
                                                                              bytePerVec(bytePerVec), subDim(subDim) {
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&devQueryCodes, bytePerVec * queryBatchSize * sizeof(uint8_t)));
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&devDist, bytePerVec * queryBatchSize * blockSize * sizeof(float)));
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&devRes, queryBatchSize * maxK * sizeof(thrust::pair<float, int>)));
        }

        ~MidResult() {
            CUDA_FREE_ALL(devQueryCodes, devDist, devRes);
        }
    } midResult;

    struct DevBaseCodes {
        uint8_t *devData = nullptr;
        size_t space = 0;
        int n = 0;
        int bytePerVec = 0;

        DevBaseCodes(int bytePerVec, size_t preAlloc) : bytePerVec(bytePerVec) {
            assert(bytePerVec > 0);
            if (preAlloc > 0) {
                CHECK_CUDA_RETURN_CODE(cudaMalloc(&devData, preAlloc));
            }
            space = preAlloc;
        }

        ~DevBaseCodes() {
            if (devData) {
                CUDA_FREE_ALL(devData);
                space = 0;
            }
        }

        void setDataAsync(int _n, const uint8_t *codes, cudaStream_t stream) {
            size_t needSpace = _n * bytePerVec * sizeof(uint8_t);
            if (space && needSpace > space) {
                CUDA_FREE_ALL(devData);
            }
            space = needSpace;
            this->n = _n;
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&devData, space));
            CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(devData, codes, needSpace, cudaMemcpyHostToDevice, stream));
        }

        const uint8_t *getData() const {
            return devData;
        }
    } devBaseCodes;

    cudaStream_t stream;
    const GpuPivots<T> &gpuPivots;
};

#endif //BI_INDEX_SCAN_PQ_H
