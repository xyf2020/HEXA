//
// Created by xuyifei on 25-5-10.
//
#include <thrust/device_vector.h>
#include <thrust/reduce.h>
#include <vector>
#include <omp.h>
#include <cublas_v2.h>
#include "kmeans.cuh"
#include "kernels.cuh"
#include "cuda_utils.cuh"
#include "random_utils.h"
#include "logger.h"

template<>
void Kmeans::countClsSize<false>(int n, int k, const int *indices, int *clsSize) {
    memset(clsSize, 0, k * sizeof(int));
    for (int i = 0; i < n; ++i) {
        ++clsSize[indices[i]];
    }
}

template<>
void Kmeans::countClsSize<true>(int n, int k, const int *indices, int *clsSize) {
    int nt = omp_get_num_threads();
    std::vector<std::vector<int>> clsPerThread(nt, std::vector<int>(k, 0));
#pragma omp parallel for schedule(static, 100)
    for (int i = 0; i < n; ++i) {
        ++clsPerThread[omp_get_thread_num()][indices[i]];
    }
    memset(clsSize, 0, k * sizeof(int));
    for (const auto &cls: clsPerThread) {
        for (int i = 0; i < k; ++i) {
            clsSize[i] += cls[i];
        }
    }
}

Kmeans::Kmeans(int n, int dim, int k, const float *data, cublasLtHandle_t ltHandler, cudaStream_t stream) : n(n),
                                                                                                            dim(dim),
                                                                                                            k(k),
                                                                                                            data(data) {
    this->ltHandle = ltHandler;
    this->stream = stream;
    assert(n > 10);
    assert(n >= 2 * k);
    assert(k > 1);
    CHECK_CUDA_RETURN_CODE(cudaMallocHost(&centroids, sizeof(float) * k * dim));
    CHECK_CUDA_RETURN_CODE(cudaMallocHost(&clusterSize, k * sizeof(int)));
    CHECK_CUDA_RETURN_CODE(cudaMallocHost(&hstNearestIndices, n * sizeof(int)));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devData, sizeof(float) * dim * n));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCentroidsRow, sizeof(float) * k * dim));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCentroidsCol, sizeof(float) * k * dim));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devNearestIndices, n * sizeof(int)));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devNearestDistances, n * sizeof(float)));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devClusterSize, k * sizeof(int)));
    CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(devData, data, sizeof(float) * n * dim, cudaMemcpyHostToDevice, stream));
    initCentroids();
}

Kmeans::~Kmeans() {
    CUDA_FREE_ALL(devData, devCentroidsRow, devNearestDistances, devNearestIndices, devClusterSize, devCentroidsCol);
    CUDA_FREE_HOST_ALL(centroids, clusterSize, hstNearestIndices);
}

void Kmeans::getCentroids(float *_centroids) {
    CHECK_CUDA_RETURN_CODE(
            cudaMemcpyAsync(this->centroids, devCentroidsRow, k * dim * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_RETURN_CODE(cudaStreamSynchronize(stream));
    memcpy(_centroids, this->centroids, k * dim * sizeof(float));
}

void Kmeans::getAssign(int *indices, float *distance, int *clsSize) {
    assert(indices || distance || clsSize);
    devTranspose(k, dim, devCentroidsRow, devCentroidsCol, ltHandle, stream);
    kernel_ns::distance_computing::getNearest<int><<<n, dim3(32,2), dim * sizeof(float), stream>>>(
            dim, k, devData, devCentroidsCol, devNearestIndices, devNearestDistances);
    if (indices) {
        CHECK_CUDA_RETURN_CODE(cudaHostRegister(indices, n * sizeof(int), cudaHostRegisterDefault));
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpyAsync(indices, devNearestIndices, n * sizeof(int), cudaMemcpyDeviceToHost, stream));
    }
    if (distance) {
        CHECK_CUDA_RETURN_CODE(cudaHostRegister(distance, n * sizeof(float), cudaHostRegisterDefault));
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpyAsync(distance, devNearestDistances, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    CUDA_SYNC_STREAM(stream);
    if (indices) {
        CHECK_CUDA_RETURN_CODE(cudaHostUnregister(indices));
    }
    if (distance) {
        CHECK_CUDA_RETURN_CODE(cudaHostUnregister(distance));
    }

    if (clsSize) {
        bool flag = indices == nullptr;
        if (flag) {
            CHECK_CUDA_RETURN_CODE(cudaMallocHost(&indices, n * sizeof(int)));
            CHECK_CUDA_RETURN_CODE(
                    cudaMemcpyAsync(indices, devNearestIndices, n * sizeof(int), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA_RETURN_CODE(cudaStreamSynchronize(stream));
        }
        countClsSize<false>(n, k, indices, clsSize);
        if (flag) {
            CUDA_FREE_HOST_ALL(indices);
            indices = nullptr;
        }
    }
}

double Kmeans::iterate(int it) {
    assert(it > 0);
    for (auto _it = 0; _it < it; ++_it) {
        devTranspose(k, dim, devCentroidsRow, devCentroidsCol, ltHandle, stream);
        kernel_ns::distance_computing::getNearest<int><<<n, dim3(32,2), dim * sizeof(float), stream>>>(
                dim, k, devData, devCentroidsCol, devNearestIndices, devNearestDistances);
        assert(dim <= 512);
        kernel_ns::distance_computing::makeCentroids<<<k, dim3(32, 32), dim * sizeof(double) + 32 * 32, stream>>>(
                dim, n, devNearestIndices, devData, devCentroidsRow, devClusterSize);
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpyAsync(clusterSize, devClusterSize, k * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_SYNC_STREAM(stream);
        if (*std::min_element(clusterSize, clusterSize + k) == 0) {
            CHECK_CUDA_RETURN_CODE(
                    cudaMemcpyAsync(centroids, devCentroidsRow, k * dim * sizeof(float), cudaMemcpyDeviceToHost,
                                    stream));
            CHECK_CUDA_RETURN_CODE(
                    cudaMemcpyAsync(hstNearestIndices, devNearestIndices, n * sizeof(int), cudaMemcpyDeviceToHost,
                                    stream));
            CUDA_SYNC_STREAM(stream);
            CHECK_CUDA_LAST_ERROR();
            updateEmptyCentroids();
            CHECK_CUDA_RETURN_CODE(
                    cudaMemcpyAsync(devCentroidsRow, centroids, k * dim * sizeof(float), cudaMemcpyHostToDevice,
                                    stream));
        }
    }
    CUDA_SYNC_STREAM(stream);
    thrust::device_vector<float> tdNearestDist(devNearestDistances, devNearestDistances + n);
    double sumDist = thrust::reduce(tdNearestDist.begin(), tdNearestDist.end(), 0.0, thrust::plus<double>());
    return sumDist;
}

void Kmeans::updateEmptyCentroids() {
    std::vector<std::pair<int, int>> clsSizePairs;
    clsSizePairs.reserve(k);
    for (int i = 0; i < k; ++i) {
        clsSizePairs.emplace_back(clusterSize[i], i);
    }
    std::sort(clsSizePairs.begin(), clsSizePairs.end());// 按照cls size升序排列
    int nz = 0;
    for (; nz < clsSizePairs.size() && clsSizePairs[nz].first == 0; ++nz);
    if (0.8f * k <= nz) {
        biindex::cerr << "Error! kmeans generate too much empty cluster!" << std::endl;
        throw biindex::FormattedException("Kmeans Error!", "kmeans generate too much empty cluster: ", nz);
    }
    if (nz == 0) { return; }
    if (nz <= k / 2) {
        std::vector<std::vector<int>> clsToData(k);
        for (int i = 0; i < k; ++i) { clsToData[i].reserve(n / k); }
        for (int i = 0; i < n; ++i) {
            clsToData[hstNearestIndices[i]].push_back(i);
        }
        for (int i = 0; i < nz; ++i) {
            assert(clsSizePairs[i].first == 0);
            auto eptIndex = clsSizePairs[i].second;
            auto lgIndex = clsSizePairs[k - i - 1].second;
            auto pe = centroids + (size_t) eptIndex * dim;
            auto pl = centroids + (size_t) lgIndex * dim;
//        for (int j = 0; j < dim; ++j) {
//            pe[j] = pl[j];
//            if (RandomUtils::nextBool()) {
//                pe[j] += eta;
//                pl[j] -= eta;
//            } else {
//                pe[j] -= eta;
//                pl[j] += eta;
//            }
//        }
            assert(!clsToData[clsSizePairs[k - i - 1].second].empty());
            int j = RandomUtils::nextInt(0, (int) clsToData[clsSizePairs[k - i - 1].second].size() - 1);
            j = clsToData[clsSizePairs[k - i - 1].second][j];
            memcpy(pe, data + (size_t) j * dim, dim * sizeof(float));
        }
    } else {
        std::vector<uint32_t> indices(nz);
        RandomUtils::sampleInteger(indices, n, nz);
        for (int i = 0; i < nz; ++i) {
            assert(clsSizePairs[i].first == 0);
            auto eptIndex = clsSizePairs[i].second;
            auto pe = centroids + (size_t) eptIndex * dim;
            memcpy(pe, data + (size_t) dim * indices[i], dim * sizeof(float));
        }
    }

}

void Kmeans::initCentroids() {
    std::vector<uint32_t> indices;
    RandomUtils::sampleInteger(indices, n, k);
    for (int i = 0; i < k; ++i) {
        auto index = indices[i];
        memcpy(centroids + (size_t) i * dim, data + (size_t) index * dim, dim * sizeof(float));
    }
    CHECK_CUDA_RETURN_CODE(
            cudaMemcpyAsync(devCentroidsRow, centroids, k * dim * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_SYNC_STREAM(stream);
}

void Kmeans::setCentroids(const float *_centroids) {
    memcpy(centroids, _centroids, k * dim * sizeof(float));
    CHECK_CUDA_RETURN_CODE(
            cudaMemcpyAsync(devCentroidsRow, centroids, k * dim * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_SYNC_STREAM(stream);
}