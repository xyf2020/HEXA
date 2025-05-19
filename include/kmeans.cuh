//
// Created by xuyifei on 25-5-10.
//

#ifndef BI_INDEX_KMEANS_CUH
#define BI_INDEX_KMEANS_CUH
#include <cublasLt.h>
#include <cublas_v2.h>

class Kmeans{
public:
    // data 行优先布局 (n,dim)row
    Kmeans(int n, int dim,int k, const float *data,cublasLtHandle_t ltHandler,cudaStream_t stream);
    ~Kmeans();
    double iterate(int it=1);
    void getCentroids(float *_centroids);
    void getAssign(int *indices, float *distance,int *clsSize);
    void setCentroids(const float *_centroids);
private:
    int n;
    int dim;
    int k;
    const float eta=1e-3;
    const float *data;
    float *centroids; // 临时
    int *clusterSize; // 临时，有效数据存储在GPU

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
    static void countClsSize(int n, int k, const int *indices,int *clsSize);
};

#endif //BI_INDEX_KMEANS_CUH
