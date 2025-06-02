//
// Created by xuyifei on 25-5-10.
//

#ifndef BI_INDEX_KMEANS_CUH
#define BI_INDEX_KMEANS_CUH

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include "cuda_utils.cuh"

class Kmeans {
public:
    // data 行优先布局 (n,dim)row
    Kmeans(int n, int dim, int k, const float *data, cublasLtHandle_t ltHandler, cudaStream_t stream);

    ~Kmeans();

    double iterate(int it = 1);

    void getCentroids(float *_centroids);

    void getAssign(int *indices, float *distance, int *clsSize);

    void setCentroids(const float *_centroids);

    static size_t estimateNSample(int dim, int k) {
        size_t freeMem, totalMem;
        CHECK_CUDA_RETURN_CODE(cudaMemGetInfo(&freeMem, &totalMem));
        freeMem-=1024ul*1024ul*1024ul;
        freeMem -= NUM_ITER(sizeof(float) * k * dim, 1024ul) * 1024 * 2; // centroids
        freeMem -= NUM_ITER(sizeof(int) * k, 1024ul) * 1024;
        size_t ans = (freeMem - 4 * 1024ul) / (sizeof(float) * (2 + dim));
        return ans;
    }

private:
    int n;
    int dim;
    int k;
    const float eta = 1e-3;
    const float *data;
    float *centroids; // 临时
    int *clusterSize; // 临时，有效数据存储在GPU
    int *hstNearestIndices;

    float *devCentroidsRow;
    float *devCentroidsCol;
    float *devData;
    int *devClusterSize;
    int *devNearestIndices;
    float *devNearestDistances;

    cublasLtHandle_t ltHandle; // 绑定默认流
    cudaStream_t stream;

// 返回centroids 为行优先布局
    void initCentroids(); // 初始化GPU上的数据

    void updateEmptyCentroids(); // 处理CPU上的数据

    template<bool MULTI_THREADS>
    static void countClsSize(int n, int k, const int *indices, int *clsSize);
};

#endif //BI_INDEX_KMEANS_CUH
