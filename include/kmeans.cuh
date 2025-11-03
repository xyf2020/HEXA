//
// Created by xuyifei on 25-5-10.
//

#ifndef BI_INDEX_KMEANS_CUH
#define BI_INDEX_KMEANS_CUH

#include <cublasLt.h>
#include <cuda.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <vector>
#include <omp.h>
#include "file_vector_reader.h"
#include "cuda_utils.cuh"

class KmeansInterface {
public:
    virtual double iterate(int it = 1) = 0;

    virtual void getCentroids(float *_centroids) = 0;

    virtual void getAssign(int *indices, float *distance, int *clsSize) = 0;

    virtual void setCentroids(const float *_centroids) = 0;
};

class Kmeans : public KmeansInterface {
public:
    // data 行优先布局 (n,dim)row
    Kmeans(int n, int dim, int k, const float *data, cublasLtHandle_t ltHandler, cudaStream_t stream);

    ~Kmeans();

    double iterate(int it = 1);

    void getCentroids(float *_centroids);

    void getAssign(int *indices, float *distance, int *clsSize);

    void setCentroids(const float *_centroids) override;

    static size_t estimateNSample(int dim, int k) {
        size_t freeMem, totalMem;
        CHECK_CUDA_RETURN_CODE(cudaMemGetInfo(&freeMem, &totalMem));
        freeMem -= 1024ul * 1024ul * 1024ul;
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
namespace gnn_descent {
    class GNNDescent;
}
class FastKmeans : public KmeansInterface {
public:
    friend class gnn_descent::GNNDescent;

    FastKmeans(const FastKmeans &) = delete;

    FastKmeans &operator=(const FastKmeans &) = delete;

    FastKmeans(unsigned n, unsigned dim, unsigned K, const float *data, cudaStream_t stream, unsigned devId = 0);

    ~FastKmeans();

    double iterate(int it = 1) override;

    void getCentroids(float *_centroids) override;

    void getAssign(int *indices, float *distance, int *clsSize) override;

    void setCentroids(const float *_centroids) override;

    // 每个点计算距离自己最近的两个聚类，indices的尺寸为（n,2）,distance同理
    void getAssignTwo(int *indices, float *distance);

    void assignTwoForExternalData(unsigned n_ex, const float *exData, int *indices, float *distance);

protected:
    int devId;
    bool valid_data_flag;
    float coe, rev_coe_squ;
    cudaStream_t stream;
    const float *const data;
    unsigned n, dim, K;
    float *centroids; // 临时
    int *clusterSize; // 临时，有效数据存储在GPU
    int *nearestIndices;

    float *devCentroids;
    float *devDataPower;
    half *devDataHalf;
    half *devCentroidsHalf;
    float *devCentroidsPower;
    float *devData;
    int *devClusterSize;
    int *devNearestIndices;
    float *devNearestDistances;

    unsigned multiProcessorCount;

    // 返回centroids 为行优先布局
    void initCentroids(); // 初始化GPU上的数据
    void updateEmptyCentroids(); // 处理CPU上的数据

    template<bool MULTI_THREADS>
    static void countClsSize(int n, int num_clusters, const int *indices, int *clsSize) {
        if constexpr (!MULTI_THREADS) {
            memset(clsSize, 0, num_clusters * sizeof(int));
            for (int i = 0; i < n; ++i) {
                ++clsSize[indices[i]];
            }
        } else {
            int nt = omp_get_num_threads();
            std::vector<std::vector<int>> clsPerThread(nt, std::vector<int>(num_clusters, 0));
#pragma omp parallel for schedule(static, 100)
            for (int i = 0; i < n; ++i) {
                ++clsPerThread[omp_get_thread_num()][indices[i]];
            }
            memset(clsSize, 0, num_clusters * sizeof(int));
            for (const auto &cls: clsPerThread) {
                for (int i = 0; i < num_clusters; ++i) {
                    clsSize[i] += cls[i];
                }
            }
        }
    }

};

template<typename vec_t>
class LargeKmeans : KmeansInterface {
public:
    LargeKmeans(unsigned K, FileVectorReader<vec_t> &reader, const vector<unsigned> &dev_list) : K(K), reader(reader),
                                                                                                 n(reader.getN()),
                                                                                                 dim(reader.getDim()),
                                                                                                 dev_list(dev_list) {
        size_t gpuMem = ~0u;
        cudaDeviceProp prop;
        for (auto d: dev_list) {
            CHECK_CUDA_RETURN_CODE(cudaGetDeviceProperties(&prop, d));
            gpuMem = std::min(gpuMem, prop.totalGlobalMem);
        }
        maxVecPerGpu = (gpuMem-1024ll*1024*1024*2)/((sizeof(vec_t)+2ll)*dim);
        maxVecPerGpu = std::min(maxVecPerGpu, NUM_ITER(n,4));
        CHECK_CUDA_RETURN_CODE(cudaMallocHost(&centroids, sizeof(float) * K * dim));
    }

    ~LargeKmeans() {
        CUDA_FREE_HOST_ALL(centroids);
    }

    void setCentroids(const float *_centroids) override {
        throw "not support yet";
    }

    double iterate(int it = 10) override;

    void getCentroids(float *_centroids) override {
        memcpy(_centroids, centroids, sizeof(float) * dim * actualK);
    }

    void getAssign(int *indices, float *distance, int *clsSize) override {
        throw "not support yet";
    }

    unsigned getActualK() const {
        return actualK;
    }

protected:
    float coe = 1.0f;
    vector<unsigned> dev_list;
    unsigned maxVecPerGpu = 10'000'000;
    unsigned dim;
    unsigned n;
    unsigned K;
    unsigned actualK = 0;
    FileVectorReader<vec_t> &reader;
    float *centroids; // 没有乘coe
};

#endif //BI_INDEX_KMEANS_CUH
