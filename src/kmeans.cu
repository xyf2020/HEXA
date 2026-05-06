//
// Created by xuyifei on 25-5-10.
//
#include <thrust/device_vector.h>
#include <thrust/reduce.h>
#include <thrust/pair.h>
#include <thrust/scan.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <vector>
#include <omp.h>
#include <cublas_v2.h>
#include <atomic>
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
    kernel_ns::distance_computing::getNearest<int><<<n, dim3(32, 2), dim * sizeof(float), stream>>>(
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
        kernel_ns::distance_computing::getNearest<int><<<n, dim3(32, 2), dim * sizeof(float), stream>>>(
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

namespace fastKmeans_ns {
    using namespace nvcuda;
    // gridDim(n/2) blockDim(32,2)
    __global__ void makePower(const float *data, float *power, unsigned dim, unsigned n) {
        unsigned id = blockIdx.x * blockDim.y + threadIdx.y;
        if (id < n) {
            float ans = 0.0f;
            for (unsigned i = threadIdx.x; i < dim; i += blockDim.x) {
                ans += data[(size_t) id * dim + i] * data[(size_t) id * dim + i];
            }
#pragma unroll
            for (unsigned lane_mask = 16; lane_mask; lane_mask >>= 1) {
                ans += __shfl_down_sync(0xffff'ffff, ans, lane_mask, 32);
            }
            if (threadIdx.x == 0) {
                power[id] = ans;
            }
        }
    }
    // dataHalf = data*coe
    // n%2==0
    // gridDim (x), blockDim (y)
    __global__ void makeDataHalf(const float *data, half *dataHalf, size_t n, float coe) {
        for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
            dataHalf[i] = __float2half(coe * data[i]);
        }
    }
    // gridDim (n/(4x)) blockDim(8,4x)
    // assert(dim%4==0)
    __global__ void
    makePowerAndHalf(const float *data, half *dataHalf, float *power, unsigned dim, unsigned n, float coe) {
        unsigned id = blockIdx.x * blockDim.y + threadIdx.y;
        float pw = 0.0;
        if (id < n) {
            for (unsigned d = threadIdx.x; d < dim / 4; d += blockDim.x) {
                float4 f4 = reinterpret_cast<const float4 *>(data + id * dim)[d];
                f4.x *= coe;
                f4.y *= coe;
                f4.z *= coe;
                f4.w *= coe;
                reinterpret_cast<half2 *>(dataHalf + id * dim)[d * 2] = make_half2(f4.x, f4.y);
                reinterpret_cast<half2 *>(dataHalf + id * dim)[d * 2 + 1] = make_half2(f4.z, f4.w);
                pw += f4.x * f4.x + f4.y * f4.y + f4.z * f4.z + f4.w * f4.w;;
            }
        }
#pragma unroll
        for (unsigned lane_mask = 4; lane_mask; lane_mask >>= 1) {
            pw += __shfl_down_sync(0xffff'ffff, pw, lane_mask, 8);
        }
        if (threadIdx.x == 0 && id < n) {
            power[id] = pw;
        }
    }
    // gridDim (nQuery/16), blockDim(32)
    // rev_coe_squ=1/coe/coe
    __global__ void
    getNearest(unsigned nQuery, unsigned nBase, unsigned dim, const half *baseData, const half *queryData,
               const float *basePower, const float *queryPower, int *ansId, float *ansDist, float rev_coe_squ) {
        __shared__ half smem[16 * 16];
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_frag;
        float bestDist = 1e12f;
        unsigned bestId = -1;
        for (unsigned ib = 0; ib < nBase; ib += 16) {
            wmma::fill_fragment(acc_frag, 0.0f);
            for (unsigned d = 0; d < dim; d += 16) {
                if (blockIdx.x * 16 + 16 <= nQuery && d + 16 <= dim) {
                    wmma::load_matrix_sync(a_frag, queryData + blockIdx.x * 16 * dim + d, dim);
                } else {
                    for (unsigned i = threadIdx.x / 16; i < 16; i += 2) {
                        if (i + blockIdx.x * 16 < nQuery && d + threadIdx.x % 16 < dim) {
                            smem[i * 16 + threadIdx.x % 16] = queryData[(i + blockIdx.x * 16) * dim + d +
                                                                        threadIdx.x % 16];
                        } else {
                            smem[i * 16 + threadIdx.x % 16] = 0.0;
                        }
                    }
                    wmma::load_matrix_sync(a_frag, smem, 16);
                }
                if (ib + 16 <= nBase && d + 16 <= dim) {
                    wmma::load_matrix_sync(b_frag, baseData + ib * dim + d, dim);
                } else {
                    for (unsigned i = threadIdx.x / 16; i < 16; i += 2) {
                        if (i + ib < nBase && d + threadIdx.x % 16 < dim) {
                            smem[i * 16 + threadIdx.x % 16] = baseData[(i + ib) * dim + d + threadIdx.x % 16];
                        } else {
                            smem[i * 16 + threadIdx.x % 16] = 0.0;
                        }
                    }
                    wmma::load_matrix_sync(b_frag, smem, 16);
                }
                wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
            }
            acc_frag.x[0] = (ib + (threadIdx.x % 4) * 2 < nBase) ? (queryPower[blockIdx.x * 16 + threadIdx.x / 4] +
                                                                    basePower[ib + (threadIdx.x % 4) * 2] -
                                                                    2 * acc_frag.x[0]) : 1e12f;
            acc_frag.x[1] = (ib + (threadIdx.x % 4) * 2 + 1 < nBase) ? (queryPower[blockIdx.x * 16 + threadIdx.x / 4] +
                                                                        basePower[ib + (threadIdx.x % 4) * 2 + 1] -
                                                                        2 * acc_frag.x[1]) : 1e12f;
            acc_frag.x[2] = (ib + (threadIdx.x % 4) * 2 < nBase) ? (queryPower[blockIdx.x * 16 + threadIdx.x / 4 + 8] +
                                                                    basePower[ib + (threadIdx.x % 4) * 2] -
                                                                    2 * acc_frag.x[2]) : 1e12f;
            acc_frag.x[3] = (ib + (threadIdx.x % 4) * 2 + 1 < nBase) ? (
                    queryPower[blockIdx.x * 16 + threadIdx.x / 4 + 8] + basePower[ib + (threadIdx.x % 4) * 2 + 1] -
                    2 * acc_frag.x[3]) : 1e12f;
            acc_frag.x[4] = (ib + (threadIdx.x % 4) * 2 + 8 < nBase) ? (queryPower[blockIdx.x * 16 + threadIdx.x / 4] +
                                                                        basePower[ib + (threadIdx.x % 4) * 2 + 8] -
                                                                        2 * acc_frag.x[4]) : 1e12f;
            acc_frag.x[5] = (ib + (threadIdx.x % 4) * 2 + 9 < nBase) ? (queryPower[blockIdx.x * 16 + threadIdx.x / 4] +
                                                                        basePower[ib + (threadIdx.x % 4) * 2 + 9] -
                                                                        2 * acc_frag.x[5]) : 1e12f;
            acc_frag.x[6] = (ib + (threadIdx.x % 4) * 2 + 8 < nBase) ? (
                    queryPower[blockIdx.x * 16 + threadIdx.x / 4 + 8] + basePower[ib + (threadIdx.x % 4) * 2 + 8] -
                    2 * acc_frag.x[6]) : 1e12f;
            acc_frag.x[7] = (ib + (threadIdx.x % 4) * 2 + 9 < nBase) ? (
                    queryPower[blockIdx.x * 16 + threadIdx.x / 4 + 8] + basePower[ib + (threadIdx.x % 4) * 2 + 9] -
                    2 * acc_frag.x[7]) : 1e12f;

            unsigned min_ele_id1, min_ele_id2;
            float min_ele_val1, min_ele_val2;
// find the local nearest candidates
// 第一组筛选：从acc_frag.x[0]、1、4、5中找最小距离及对应基向量索引
            min_ele_id1 = (acc_frag.x[0] < acc_frag.x[1] ? ib + (threadIdx.x % 4) * 2 : ib + (threadIdx.x % 4) * 2 + 1);
            min_ele_val1 = min(acc_frag.x[0], acc_frag.x[1]);
            min_ele_id1 = (min_ele_val1 < acc_frag.x[4] ? min_ele_id1 : ib + (threadIdx.x % 4) * 2 + 8);
            min_ele_val1 = min(min_ele_val1, acc_frag.x[4]);
            min_ele_id1 = (min_ele_val1 < acc_frag.x[5] ? min_ele_id1 : ib + (threadIdx.x % 4) * 2 + 9);
            min_ele_val1 = min(min_ele_val1, acc_frag.x[5]);
// 线程束归约：对第一组结果（min_ele_id1/val1）合并，缩小最小范围. 对应blockIdx.x*16+threadIdx.x/4。 处理完成后laneid%4==0的线程持有有效数据
            float tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val1, 2);
            unsigned tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id1, 2);
            min_ele_id1 = (min_ele_val1 < tmp_val1 ? min_ele_id1 : tmp_id1);
            min_ele_val1 = min(min_ele_val1, tmp_val1);
            tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val1, 1);
            tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id1, 1);
            min_ele_id1 = (min_ele_val1 < tmp_val1 ? min_ele_id1 : tmp_id1);
            min_ele_val1 = min(min_ele_val1, tmp_val1);
// 第二组筛选：从acc_frag.x[2]、3、6、7中找最小距离及对应基向量索引
            min_ele_id2 = (acc_frag.x[2] < acc_frag.x[3] ? ib + (threadIdx.x % 4) * 2 : ib + (threadIdx.x % 4) * 2 + 1);
            min_ele_val2 = min(acc_frag.x[2], acc_frag.x[3]);
            min_ele_id2 = (min_ele_val2 < acc_frag.x[6] ? min_ele_id2 : ib + (threadIdx.x % 4) * 2 + 8);
            min_ele_val2 = min(min_ele_val2, acc_frag.x[6]);
            min_ele_id2 = (min_ele_val2 < acc_frag.x[7] ? min_ele_id2 : ib + (threadIdx.x % 4) * 2 + 9);
            min_ele_val2 = min(min_ele_val2, acc_frag.x[7]);
// 线程束归约：对第二组结果（min_ele_id2/val2）合并，缩小最小范围, 对应blockIdx.x*16+threadIdx.x/4+8. 处理完成后laneid%4==2的线程持有有效数据
            tmp_val1 = __shfl_up_sync(0xffffffff, min_ele_val2, 2);
            tmp_id1 = __shfl_up_sync(0xffffffff, min_ele_id2, 2);
            min_ele_id2 = (min_ele_val2 < tmp_val1 ? min_ele_id2 : tmp_id1);
            min_ele_val2 = min(min_ele_val2, tmp_val1);
            tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val2, 1);
            tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id2, 1);
            min_ele_id2 = (min_ele_val2 < tmp_val1 ? min_ele_id2 : tmp_id1);
            min_ele_val2 = min(min_ele_val2, tmp_val1);
            if (threadIdx.x % 4 == 2) {
                min_ele_val1 = min_ele_val2;
                min_ele_id1 = min_ele_id2;
            }
            if (threadIdx.x % 2 == 0) {
//                assert(min_ele_id1<nBase && min_ele_val1<1e10f);
                bestId = (min_ele_val1 < bestDist) ? min_ele_id1 : bestId;
                bestDist = min(min_ele_val1, bestDist);
            }
        }
        if (threadIdx.x % 2 == 0) {
            unsigned i = blockIdx.x * 16 + threadIdx.x / 4 + (threadIdx.x % 4) * 4;
            if (i < nQuery) {
                assert(bestId >= 0);
                assert(bestId < nBase);
                ansId[i] = bestId;
                if (ansDist) {
                    ansDist[i] = bestDist * rev_coe_squ;
                }
            }
        }
    }

    template<typename T1, typename T2>
    __forceinline__ __device__ void
    keepSmallestTwo(thrust::pair<T1, T2> &best, thrust::pair<T1, T2> &second, T1 val, T2 ele) {
        if (val < best.first) {
            second = best;
            best = thrust::make_pair(val, ele);
        } else if (val < second.first) {
            second = thrust::make_pair(val, ele);
        }
    }


    // 获取距离每个query点最近的2个base点。注意ansId尺寸为(n,2),ansDist同理。每一行第一个最近，然后是第二个
    // gridDim (nQuery/16), blockDim(32)
    // rev_coe_squ=1/coe/coe
    __global__ void
    getNearestTwo(unsigned nQuery, unsigned nBase, unsigned dim, const half *baseData, const half *queryData,
                  const float *basePower, const float *queryPower, int *ansId, float *ansDist, float rev_coe_squ) {
        using thrust::pair;
        __shared__ half smem[16 * 16];
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_frag;
        pair<float, unsigned> best = thrust::make_pair(FLT_MAX, -1);
        pair<float, unsigned> second = thrust::make_pair(FLT_MAX, -1);
        for (unsigned ib = 0; ib < nBase; ib += 16) {
            wmma::fill_fragment(acc_frag, 0.0f);
            for (unsigned d = 0; d < dim; d += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
                if (blockIdx.x * 16 + 16 <= nQuery && d + 16 <= dim) {
                    wmma::load_matrix_sync(a_frag, queryData + blockIdx.x * 16 * dim + d, dim);
                } else {
                    for (unsigned i = threadIdx.x / 16; i < 16; i += 2) {
                        if (i + blockIdx.x * 16 < nQuery && d + threadIdx.x % 16 < dim) {
                            smem[i * 16 + threadIdx.x % 16] = queryData[(i + blockIdx.x * 16) * dim + d +
                                                                        threadIdx.x % 16];
                        } else {
                            smem[i * 16 + threadIdx.x % 16] = 0.0;
                        }
                    }
                    wmma::load_matrix_sync(a_frag, smem, 16);
                }
                if (ib + 16 <= nBase && d + 16 <= dim) {
                    wmma::load_matrix_sync(b_frag, baseData + ib * dim + d, dim);
                } else {
                    for (unsigned i = threadIdx.x / 16; i < 16; i += 2) {
                        if (i + ib < nBase && d + threadIdx.x % 16 < dim) {
                            smem[i * 16 + threadIdx.x % 16] = baseData[(i + ib) * dim + d + threadIdx.x % 16];
                        } else {
                            smem[i * 16 + threadIdx.x % 16] = 0.0;
                        }
                    }
                    wmma::load_matrix_sync(b_frag, smem, 16);
                }
                wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
            }
            acc_frag.x[0] = (ib + (threadIdx.x % 4) * 2 < nBase) ? (queryPower[blockIdx.x * 16 + threadIdx.x / 4] +
                                                                    basePower[ib + (threadIdx.x % 4) * 2] -
                                                                    2 * acc_frag.x[0]) : FLT_MAX;
            acc_frag.x[1] = (ib + (threadIdx.x % 4) * 2 + 1 < nBase) ? (queryPower[blockIdx.x * 16 + threadIdx.x / 4] +
                                                                        basePower[ib + (threadIdx.x % 4) * 2 + 1] -
                                                                        2 * acc_frag.x[1]) : FLT_MAX;
            acc_frag.x[2] = (ib + (threadIdx.x % 4) * 2 < nBase) ? (queryPower[blockIdx.x * 16 + threadIdx.x / 4 + 8] +
                                                                    basePower[ib + (threadIdx.x % 4) * 2] -
                                                                    2 * acc_frag.x[2]) : FLT_MAX;
            acc_frag.x[3] = (ib + (threadIdx.x % 4) * 2 + 1 < nBase) ? (
                    queryPower[blockIdx.x * 16 + threadIdx.x / 4 + 8] + basePower[ib + (threadIdx.x % 4) * 2 + 1] -
                    2 * acc_frag.x[3]) : FLT_MAX;
            acc_frag.x[4] = (ib + (threadIdx.x % 4) * 2 + 8 < nBase) ? (queryPower[blockIdx.x * 16 + threadIdx.x / 4] +
                                                                        basePower[ib + (threadIdx.x % 4) * 2 + 8] -
                                                                        2 * acc_frag.x[4]) : FLT_MAX;
            acc_frag.x[5] = (ib + (threadIdx.x % 4) * 2 + 9 < nBase) ? (queryPower[blockIdx.x * 16 + threadIdx.x / 4] +
                                                                        basePower[ib + (threadIdx.x % 4) * 2 + 9] -
                                                                        2 * acc_frag.x[5]) : FLT_MAX;
            acc_frag.x[6] = (ib + (threadIdx.x % 4) * 2 + 8 < nBase) ? (
                    queryPower[blockIdx.x * 16 + threadIdx.x / 4 + 8] + basePower[ib + (threadIdx.x % 4) * 2 + 8] -
                    2 * acc_frag.x[6]) : FLT_MAX;
            acc_frag.x[7] = (ib + (threadIdx.x % 4) * 2 + 9 < nBase) ? (
                    queryPower[blockIdx.x * 16 + threadIdx.x / 4 + 8] + basePower[ib + (threadIdx.x % 4) * 2 + 9] -
                    2 * acc_frag.x[7]) : FLT_MAX;
            pair<float, unsigned> min1, min2, sec1, sec2;
//            unsigned min_ele_id1, min_ele_id2, sec_ele_id1, sec_ele_id2;
//            float min_ele_val1, min_ele_val2, sec_ele_val1, sec_ele_val2;
// find the local nearest candidates
// 第一组筛选：从acc_frag.x[0]、1、4、5中找最小距离及对应基向量索引
            if (acc_frag.x[0] < acc_frag.x[1]) {
                min1 = thrust::make_pair(acc_frag.x[0], ib + (threadIdx.x % 4) * 2);
                sec1 = thrust::make_pair(acc_frag.x[1], ib + (threadIdx.x % 4) * 2 + 1);
            } else {
                sec1 = thrust::make_pair(acc_frag.x[0], ib + (threadIdx.x % 4) * 2);
                min1 = thrust::make_pair(acc_frag.x[1], ib + (threadIdx.x % 4) * 2 + 1);
            }
            assert(sec1.second != min1.second);
//            min_ele_id1 = (acc_frag.x[0] < acc_frag.x[1] ? ib + (threadIdx.x % 4) * 2 : ib + (threadIdx.x % 4) * 2 + 1);
//            min_ele_val1 = min(acc_frag.x[0], acc_frag.x[1]);
            keepSmallestTwo(min1, sec1, acc_frag.x[4], ib + (threadIdx.x % 4) * 2 + 8);
            assert(sec1.second != min1.second);
//            min_ele_id1 = (min_ele_val1 < acc_frag.x[4] ? min_ele_id1 : ib + (threadIdx.x % 4) * 2 + 8);
//            min_ele_val1 = min(min_ele_val1, acc_frag.x[4]);
            keepSmallestTwo(min1, sec1, acc_frag.x[5], ib + (threadIdx.x % 4) * 2 + 9);
            assert(sec1.second != min1.second);
//            min_ele_id1 = (min_ele_val1 < acc_frag.x[5] ? min_ele_id1 : ib + (threadIdx.x % 4) * 2 + 9);
//            min_ele_val1 = min(min_ele_val1, acc_frag.x[5]);
// 线程束归约：对第一组结果（min_ele_id1/val1）合并，缩小最小范围. 对应blockIdx.x*16+threadIdx.x/4。 处理完成后laneid%4==0的线程持有有效数据
//            float tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val1, 2);
//            unsigned tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id1, 2);
            pair<float, unsigned> tmp;
            tmp.first = __shfl_down_sync(0xffff'ffff, min1.first, 2);
            tmp.second = __shfl_down_sync(0xffff'ffff, min1.second, 2);
            if (threadIdx.x % 4 < 2) {
                assert(tmp.second != min1.second);
                assert(tmp.second != sec1.second);
                assert(min1.second != sec1.second);
            }
            if (threadIdx.x % 4 < 2) { keepSmallestTwo(min1, sec1, tmp.first, tmp.second); }
            if (threadIdx.x % 4 < 2) {
                assert(min1.second != sec1.second);
                assert(sec1.second != min1.second);
            }
            tmp.first = __shfl_down_sync(0xffff'ffff, sec1.first, 2);
            tmp.second = __shfl_down_sync(0xffff'ffff, sec1.second, 2);
            if (threadIdx.x % 4 < 2) {
                assert(tmp.second != min1.second);
                assert(tmp.second != sec1.second);
                assert(min1.second != sec1.second);
            }
            if (threadIdx.x % 4 < 2) { keepSmallestTwo(min1, sec1, tmp.first, tmp.second); }
            if (threadIdx.x % 4 < 2) {
                assert(sec1.second != min1.second);
            }
//            min_ele_id1 = (min_ele_val1 < tmp_val1 ? min_ele_id1 : tmp_id1);
//            min_ele_val1 = min(min_ele_val1, tmp_val1);
            tmp.first = __shfl_down_sync(0xffff'ffff, min1.first, 1);
            tmp.second = __shfl_down_sync(0xffff'ffff, min1.second, 1);
            if (threadIdx.x % 4 == 0) {
                assert(tmp.second != min1.second);
                assert(tmp.second != sec1.second);
                assert(min1.second != sec1.second);
                keepSmallestTwo(min1, sec1, tmp.first, tmp.second);
            }
            tmp.first = __shfl_down_sync(0xffff'ffff, sec1.first, 1);
            tmp.second = __shfl_down_sync(0xffff'ffff, sec1.second, 1);
            if (threadIdx.x % 4 == 0) {
                assert(tmp.second != min1.second);
                assert(tmp.second != sec1.second);
                assert(min1.second != sec1.second);
                keepSmallestTwo(min1, sec1, tmp.first, tmp.second);
            }
//            tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val1, 1);
//            tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id1, 1);
//            min_ele_id1 = (min_ele_val1 < tmp_val1 ? min_ele_id1 : tmp_id1);
//            min_ele_val1 = min(min_ele_val1, tmp_val1);
// 第二组筛选：从acc_frag.x[2]、3、6、7中找最小距离及对应基向量索引
            if (acc_frag.x[2] < acc_frag.x[3]) {
                min2 = thrust::make_pair(acc_frag.x[2], ib + (threadIdx.x % 4) * 2);
                sec2 = thrust::make_pair(acc_frag.x[3], ib + (threadIdx.x % 4) * 2 + 1);
            } else {
                sec2 = thrust::make_pair(acc_frag.x[2], ib + (threadIdx.x % 4) * 2);
                min2 = thrust::make_pair(acc_frag.x[3], ib + (threadIdx.x % 4) * 2 + 1);
            }
//            min_ele_id2 = (acc_frag.x[2] < acc_frag.x[3] ? ib + (threadIdx.x % 4) * 2 : ib + (threadIdx.x % 4) * 2 + 1);
//            min_ele_val2 = min(acc_frag.x[2], acc_frag.x[3]);
            assert(min2.second != sec2.second);
            keepSmallestTwo(min2, sec2, acc_frag.x[6], ib + (threadIdx.x % 4) * 2 + 8);
//            min_ele_id2 = (min_ele_val2 < acc_frag.x[6] ? min_ele_id2 : ib + (threadIdx.x % 4) * 2 + 8);
//            min_ele_val2 = min(min_ele_val2, acc_frag.x[6]);
            assert(min2.second != sec2.second);
            keepSmallestTwo(min2, sec2, acc_frag.x[7], ib + (threadIdx.x % 4) * 2 + 9);
            assert(min2.second != sec2.second);
//            min_ele_id2 = (min_ele_val2 < acc_frag.x[7] ? min_ele_id2 : ib + (threadIdx.x % 4) * 2 + 9);
//            min_ele_val2 = min(min_ele_val2, acc_frag.x[7]);
// 线程束归约：对第二组结果（min_ele_id2/val2）合并，缩小最小范围, 对应blockIdx.x*16+threadIdx.x/4+8. 处理完成后laneid%4==2的线程持有有效数据
            tmp.first = __shfl_up_sync(0xffff'ffff, min2.first, 2);
            tmp.second = __shfl_up_sync(0xffff'ffff, min2.second, 2);
            if (threadIdx.x % 4 >= 2) {
                assert(tmp.second != min2.second);
                assert(tmp.second != sec2.second);
                assert(min2.second != sec2.second);
                keepSmallestTwo(min2, sec2, tmp.first, tmp.second);
            }
            tmp.first = __shfl_up_sync(0xffff'ffff, sec2.first, 2);
            tmp.second = __shfl_up_sync(0xffff'ffff, sec2.second, 2);
            if (threadIdx.x % 4 >= 2) {
                assert(tmp.second != min2.second);
                assert(tmp.second != sec2.second);
                assert(min2.second != sec2.second);
                keepSmallestTwo(min2, sec2, tmp.first, tmp.second);
            }
//            tmp_val1 = __shfl_up_sync(0xffffffff, min_ele_val2, 2);
//            tmp_id1 = __shfl_up_sync(0xffffffff, min_ele_id2, 2);
//            min_ele_id2 = (min_ele_val2 < tmp_val1 ? min_ele_id2 : tmp_id1);
//            min_ele_val2 = min(min_ele_val2, tmp_val1);
            tmp.first = __shfl_down_sync(0xffff'ffff, min2.first, 1);
            tmp.second = __shfl_down_sync(0xffff'ffff, min2.second, 1);
            if (threadIdx.x % 4 == 2) {
                assert(tmp.second != min2.second);
                assert(tmp.second != sec2.second);
                assert(min2.second != sec2.second);
                keepSmallestTwo(min2, sec2, tmp.first, tmp.second);
            }
            tmp.first = __shfl_down_sync(0xffff'ffff, sec2.first, 1);
            tmp.second = __shfl_down_sync(0xffff'ffff, sec2.second, 1);
            if (threadIdx.x % 4 == 2) {
                assert(tmp.second != min2.second);
                assert(tmp.second != sec2.second);
                assert(min2.second != sec2.second);
                keepSmallestTwo(min2, sec2, tmp.first, tmp.second);
            }
//            tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val2, 1);
//            tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id2, 1);
//            min_ele_id2 = (min_ele_val2 < tmp_val1 ? min_ele_id2 : tmp_id1);
//            min_ele_val2 = min(min_ele_val2, tmp_val1);
            if (threadIdx.x % 4 == 2) {
//                min_ele_val1 = min_ele_val2;
//                min_ele_id1 = min_ele_id2;
                min1 = min2;
                sec1 = sec2;
            }
            if (threadIdx.x % 2 == 0) {
                keepSmallestTwo(best, second, min1.first, min1.second);
                keepSmallestTwo(best, second, sec1.first, sec1.second);
//                bestId = (min_ele_val1 < bestDist) ? min_ele_id1 : bestId;
//                bestDist = min(min_ele_val1, bestDist);
            }
        }
        if (threadIdx.x % 2 == 0) {
            unsigned i = blockIdx.x * 16 + threadIdx.x / 4 + (threadIdx.x % 4) * 4;
            if (i < nQuery) {
                assert(best.second != second.second);
                reinterpret_cast<int2 *> (ansId)[i] = make_int2(best.second, second.second);
                if (ansDist) {
                    reinterpret_cast<float2 *>(ansDist)[i] = make_float2(best.first * rev_coe_squ,
                                                                         second.first * rev_coe_squ);
                }
            }
        }
    }
}

FastKmeans::FastKmeans(unsigned int n, unsigned int dim, unsigned int K, const float *data, cudaStream_t stream,
                       unsigned devId) : n(n), dim(dim), K(K), data(data), stream(stream), devId(devId) {
//    int devId;
//    CHECK_CUDA_RETURN_CODE(cudaGetDevice(&devId));
    CHECK_CUDA_RETURN_CODE(cudaSetDevice(devId));
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, devId);
    multiProcessorCount = prop.multiProcessorCount;
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devData, sizeof(float) * n * dim));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devDataHalf, sizeof(half) * n * dim));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devDataPower, sizeof(float) * n));
    CHECK_CUDA_RETURN_CODE(
            cudaMemcpyAsync(devData, data, sizeof(float) * dim * n, cudaMemcpyHostToDevice, stream)
    );
//    fastKmeans_ns::makePower<<<NUM_ITER(n, 2), dim3(32, 2), 0, stream>>>(devData, devDataPower, dim, n);
    double avg = 0.0;
    unsigned t0 = 0;
    for (auto i = 0; i < n; ++i) {
        if (data[i] != 0) {
            avg += abs(data[i]);
            ++t0;
        }
    }
    avg /= t0;
    coe = 1.0f;
    while (avg > 2) {
        avg /= 2;
        coe /= 2;
    }
    while (avg < 0.5) {
        avg *= 2;
        coe *= 2;
    }
    rev_coe_squ = 1.0 / ((double) coe * coe);
//    fastKmeans_ns::makeDataHalf<<<multiProcessorCount * 2, 1024, 0, stream>>>(devData, devDataHalf, (size_t) n *
//                                                                                                    dim, coe);
    fastKmeans_ns::makePowerAndHalf<<<NUM_ITER(n, 8), dim3(8,
                                                           8), 0, stream>>>(devData, devDataHalf, devDataPower, dim, n, coe);
    CHECK_CUDA_RETURN_CODE(cudaMallocHost(&centroids, sizeof(float) * K * dim));
    CHECK_CUDA_RETURN_CODE(cudaMallocHost(&clusterSize, K * sizeof(int)));
    CHECK_CUDA_RETURN_CODE(cudaMallocHost(&nearestIndices, n * sizeof(int)));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCentroids, sizeof(float) * K * dim));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devClusterSize, sizeof(int) * K));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devNearestIndices, sizeof(int) * n));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devNearestDistances, sizeof(float) * n));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCentroidsHalf, sizeof(half) * dim * K));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCentroidsPower, sizeof(float) * K));
    initCentroids();
    valid_data_flag = true;
}

FastKmeans::~FastKmeans() {
    CUDA_FREE_ALL(devDataHalf, devData, devDataPower, devNearestIndices, devNearestDistances, devClusterSize,
                  devCentroids, devCentroidsPower, devCentroidsHalf);
    CUDA_FREE_HOST_ALL(centroids, clusterSize, nearestIndices);
}

void FastKmeans::initCentroids() {
    std::vector<uint32_t> indices;
    RandomUtils::sampleInteger(indices, n, K);
    for (int i = 0; i < K; ++i) {
        auto index = indices[i];
        memcpy(centroids + (size_t) i * dim, data + (size_t) index * dim, dim * sizeof(float));
    }
    CHECK_CUDA_RETURN_CODE(
            cudaMemcpyAsync(devCentroids, centroids, K * dim * sizeof(float), cudaMemcpyHostToDevice, stream));
//    fastKmeans_ns::makeDataHalf<<<multiProcessorCount * 2, 1024, 0, stream>>>(devCentroids, devCentroidsHalf, K *
//                                                                                                              dim, coe);
//    fastKmeans_ns::makePower<<<NUM_ITER(K, 2), dim3(32, 2), 0, stream>>>(devCentroids, devCentroidsPower, dim, K);
    fastKmeans_ns::makePowerAndHalf<<<NUM_ITER(K, 8), dim3(8,
                                                           8), 0, stream>>>(devCentroids, devCentroidsHalf, devCentroidsPower, dim, K, coe);
    CUDA_SYNC_STREAM(stream);
}

double FastKmeans::iterate(int it) {
    assert(valid_data_flag);
    assert(it > 0);
    for (auto _it = 0; _it < it; ++_it) {
//        kernel_ns::distance_computing::getNearest<int><<<n, dim3(32, 2), dim * sizeof(float), stream>>>(
//                dim, k, devData, devCentroidsCol, devNearestIndices, devNearestDistances);

//(unsigned nQuery, unsigned nBase, unsigned dim, const half *baseData, const half *queryData,
//               const float *basePower, const float *queryPower, unsigned *ansId, float *ansDist)
        fastKmeans_ns::getNearest<<<NUM_ITER(n,
                                             16), 32, 0, stream>>>(n, K, dim, devCentroidsHalf, devDataHalf, devCentroidsPower, devDataPower, devNearestIndices, devNearestDistances, rev_coe_squ);
        assert(dim <= 512);
        kernel_ns::distance_computing::makeCentroids<<<K, dim3(32, 32), dim * sizeof(double) + 32 * 32, stream>>>(
                dim, n, devNearestIndices, devData, devCentroids, devClusterSize);
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpyAsync(clusterSize, devClusterSize, K * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_SYNC_STREAM(stream);
        if (*std::min_element(clusterSize, clusterSize + K) == 0) {
            CHECK_CUDA_RETURN_CODE(
                    cudaMemcpyAsync(centroids, devCentroids, K * dim * sizeof(float), cudaMemcpyDeviceToHost,
                                    stream));
            CHECK_CUDA_RETURN_CODE(
                    cudaMemcpyAsync(nearestIndices, devNearestIndices, n * sizeof(int), cudaMemcpyDeviceToHost,
                                    stream));
            CUDA_SYNC_STREAM(stream);
            CHECK_CUDA_LAST_ERROR();
            updateEmptyCentroids();
            CHECK_CUDA_RETURN_CODE(
                    cudaMemcpyAsync(devCentroids, centroids, K * dim * sizeof(float), cudaMemcpyHostToDevice,
                                    stream));
        }
        fastKmeans_ns::makePowerAndHalf<<<NUM_ITER(K, 8), dim3(8,
                                                               8), 0, stream>>>(devCentroids, devCentroidsHalf, devCentroidsPower, dim, K, coe);
//        fastKmeans_ns::makeDataHalf<<<multiProcessorCount * 2, 1024, 0, stream>>>(devCentroids, devCentroidsHalf, K *
//                                                                                                                  dim, coe);
//        fastKmeans_ns::makePower<<<NUM_ITER(K, 2), dim3(32, 2), 0, stream>>>(devCentroids, devCentroidsPower, dim, K);
    }
    CUDA_SYNC_STREAM(stream);
    thrust::device_vector<float> tdNearestDist(devNearestDistances, devNearestDistances + n);
    double sumDist = thrust::reduce(tdNearestDist.begin(), tdNearestDist.end(), 0.0, thrust::plus<double>());
    return sumDist;
}

void FastKmeans::updateEmptyCentroids() {
    std::vector<std::pair<int, int>> clsSizePairs;
    clsSizePairs.reserve(K);
    for (int i = 0; i < K; ++i) {
        clsSizePairs.emplace_back(clusterSize[i], i);
    }
    std::sort(clsSizePairs.begin(), clsSizePairs.end());// 按照cls size升序排列
    int nz = 0;
    for (; nz < clsSizePairs.size() && clsSizePairs[nz].first == 0; ++nz);
    if (0.8f * K <= nz) {
        biindex::cerr << "Error! fast kmeans generate too much empty cluster!" << std::endl;
        throw biindex::FormattedException("Kmeans Error!", "kmeans generate too much empty cluster: ", nz);
    }
    if (nz == 0) { return; }
    if (nz <= K / 2) {
        std::vector<std::vector<int>> clsToData(K);
        for (int i = 0; i < K; ++i) { clsToData[i].reserve(n / K); }
        for (int i = 0; i < n; ++i) {
            clsToData[nearestIndices[i]].push_back(i);
        }
        for (int i = 0; i < nz; ++i) {
            assert(clsSizePairs[i].first == 0);
            auto eptIndex = clsSizePairs[i].second;
            auto lgIndex = clsSizePairs[K - i - 1].second;
            auto pe = centroids + (size_t) eptIndex * dim;
//            auto pl = centroids + (size_t) lgIndex * dim;
            assert(!clsToData[clsSizePairs[K - i - 1].second].empty());
            int j = RandomUtils::nextInt(0, (int) clsToData[clsSizePairs[K - i - 1].second].size() - 1);
            j = clsToData[clsSizePairs[K - i - 1].second][j];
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

void FastKmeans::getAssign(int *indices, float *distance, int *clsSize) {
    assert(valid_data_flag);
    assert(indices || distance || clsSize);
    fastKmeans_ns::getNearest<<<NUM_ITER(n, 16), 32, 0, stream>>>(
            n, K, dim, devCentroidsHalf, devDataHalf, devCentroidsPower, devDataPower, devNearestIndices, devNearestDistances, rev_coe_squ);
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
        countClsSize<false>(n, K, indices, clsSize);
        if (flag) {
            CUDA_FREE_HOST_ALL(indices);
            indices = nullptr;
        }
    }
}

void FastKmeans::getCentroids(float *_centroids) {
    CHECK_CUDA_RETURN_CODE(
            cudaMemcpyAsync(this->centroids, devCentroids, K * dim * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA_RETURN_CODE(cudaStreamSynchronize(stream));
    memcpy(_centroids, this->centroids, K * dim * sizeof(float));

}

void FastKmeans::setCentroids(const float *_centroids) {
    CHECK_CUDA_RETURN_CODE(
            cudaMemcpyAsync(devCentroids, _centroids, K * dim * sizeof(float), cudaMemcpyHostToDevice, stream));
    fastKmeans_ns::makePowerAndHalf<<<NUM_ITER(K, 8), dim3(8,
                                                           8), 0, stream>>>(devCentroids, devCentroidsHalf, devCentroidsPower, dim, K, coe);
    CUDA_SYNC_STREAM(stream);
}

void FastKmeans::getAssignTwo(int *indices, float *distance) {
    assert(valid_data_flag);
    assert(indices);
    int *devIndicesTwo;
    float *devDistanceTwo = nullptr;
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devIndicesTwo, sizeof(int) * n * 2));
    if (distance) {
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devDistanceTwo, sizeof(float) * n * 2));
    }
    fastKmeans_ns::getNearestTwo<<<NUM_ITER(n,
                                            16), 32, 0, stream>>>(n, K, dim, devCentroidsHalf, devDataHalf, devCentroidsPower, devDataPower, devIndicesTwo, devDistanceTwo, rev_coe_squ);
    CHECK_CUDA_RETURN_CODE(
            cudaMemcpyAsync(indices, devIndicesTwo, n * sizeof(int) * 2, cudaMemcpyDeviceToHost, stream));
    if (distance) {
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpyAsync(distance, devDistanceTwo, n * sizeof(float) * 2, cudaMemcpyDeviceToHost, stream));
    }
    CUDA_SYNC_STREAM(stream);
    CUDA_FREE_ALL(devIndicesTwo, devDistanceTwo);
}

void FastKmeans::assignTwoForExternalData(unsigned int n_ex, const float *exData, int *indices, float *distance) {
    if (valid_data_flag) {
        valid_data_flag = false;
        CUDA_FREE_ALL(devData, devDataHalf, devDataPower);
    }
    float *devExData, *devExDataPower, *devDistance = nullptr;
    half *devExDataHalf;
    int *devIndices;
    assert(((size_t) n_ex) * dim < std::numeric_limits<int>::max());
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devExData, sizeof(float) * n_ex * dim));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devExDataHalf, sizeof(half) * n_ex * dim));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devExDataPower, sizeof(float) * n_ex));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devIndices, sizeof(int) * n_ex * 2));
    if (distance) {
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devDistance, sizeof(float) * n_ex * 2));
    }
    CHECK_CUDA_RETURN_CODE(
            cudaMemcpyAsync(devExData, exData, sizeof(float) * dim * n_ex, cudaMemcpyHostToDevice, stream));
    fastKmeans_ns::makePowerAndHalf<<<NUM_ITER(n_ex, 8), dim3(8,
                                                              8), 0, stream>>>(devExData, devExDataHalf, devExDataPower, dim, n_ex, coe);
    fastKmeans_ns::getNearestTwo<<<NUM_ITER(n_ex,
                                            16), 32, 0, stream>>>(n_ex, K, dim, devCentroidsHalf, devExDataHalf, devCentroidsPower, devExDataPower, devIndices, devDistance, rev_coe_squ);
    CHECK_CUDA_RETURN_CODE(
            cudaMemcpyAsync(indices, devIndices, n_ex * sizeof(int) * 2, cudaMemcpyDeviceToHost, stream));
    if (distance) {
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpyAsync(distance, devDistance, n_ex * sizeof(float) * 2, cudaMemcpyDeviceToHost, stream));
    }
    CUDA_SYNC_STREAM(stream);
    CUDA_FREE_ALL(devExDataPower, devExData, devExDataHalf, devIndices, devDistance);
}

namespace large_kmeans_kernel_ns {
//   gridDim(x), blockDim(32,y)
    template<typename vec_t>
    __global__ void
    transfer_and_power(const vec_t *__restrict__ data_in, half *__restrict__ data_out, float *power, unsigned dim,
                       unsigned n, float coe) {
        for (unsigned i = blockIdx.x * blockDim.y + threadIdx.y; i < n; i += gridDim.x * blockDim.y) {
            float pw = 0.0f;
            for (unsigned j = threadIdx.x; j < dim; j += 32) {
                vec_t v = data_in[i * dim + j];
                float fv = static_cast<float>(v) * coe;
                pw += fv * fv;
                data_out[i * dim + j] = __float2half(fv);
            }
#pragma unroll
            for (unsigned lane_mask = 16; lane_mask; lane_mask >>= 1) {
                pw += __shfl_down_sync(~0u, pw, lane_mask, 32);
            }
            if (threadIdx.x == 0) {
                power[i] = pw;
            }
        }
    }


    // dim<=512!!
    // data 行优先布局 (n,dim)row, (dim,n)col
    // centroids 行优先布局 (k,dim)row, (dim,k)col
    // gridDim (k), blockDim (32,x), shared_mem dim*sizeof(double) + x*32*sizeof(bool)
    template<typename vec_t>
    __global__ void
    makeCentroids(int dim, int n, const unsigned *__restrict__ indices, const vec_t *__restrict__ data,
                  float *__restrict__ centroids, unsigned *__restrict__ clusterSize) {
        __shared__ unsigned total_count;
        extern __shared__ double sum_shared[]; // dim
        bool *const cluster_mask = ((bool *) (sum_shared + dim)) + threadIdx.y * blockDim.x;
        unsigned tid = threadIdx.x + threadIdx.y * blockDim.x;
        float local_sum[16] = {0.0};
        int cnt_reg = 0;
        for (unsigned i = threadIdx.y * 32; i < n; i += blockDim.y * 32) {
            bool b = (i + threadIdx.x < n) && (indices[i + threadIdx.x] == blockIdx.x);
            if (__any_sync(0xffff'ffff, b)) {
                cluster_mask[threadIdx.x] = b;
                for (unsigned j = 0; j < blockDim.x; ++j) {
                    if (cluster_mask[j]) {
                        ++cnt_reg;
                        for (unsigned k = threadIdx.x; k < dim; k += blockDim.x) {
                            local_sum[k / 32] += static_cast<float>(data[(i + j) * dim + k]);
                        }
                    }
                }
            }
        }
        if (threadIdx.y == 0) {
            if (tid == 0) {
                total_count = cnt_reg;
            }
            for (unsigned i = threadIdx.x; i < dim; i += blockDim.x) {
                sum_shared[i] = (double) (local_sum[i / 32]);
            }
        }
        __syncthreads();
        if (threadIdx.y && cnt_reg) {
            if (threadIdx.x == 0) {
                atomicAdd(&total_count, cnt_reg);
            }
            for (unsigned i = threadIdx.x; i < dim; i += blockDim.x) {
                atomicAdd(sum_shared + i, (double) (local_sum[i / 32]));
            }
        }
        __syncthreads();
        if (tid == 0) {
            clusterSize[blockIdx.x] = (int) total_count;
        }
        if (total_count) {
            for (unsigned i = tid; i < dim; i += blockDim.x * blockDim.y) {
                centroids[blockIdx.x * dim + i] = (float) (sum_shared[i] / total_count);
            }
        }
    }
    // griDDim (x), blockDim(1024)
    // shared mem: 4*K
    __global__ void countClsSize(unsigned K, unsigned n, const unsigned *__restrict__ assign, unsigned *clsSize) {
        extern __shared__ unsigned sh_cnt[];
        unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
        for (unsigned i = threadIdx.x; i < K; i += blockDim.x) {
            sh_cnt[i] = 0;
        }
        __syncthreads();
        for (unsigned i = tid; i < n; i += gridDim.x * blockDim.x) {
            unsigned a = assign[i];
            if (a >= K) { printf("ERR! %d\n", a); }
            atomicAdd(sh_cnt + a, 1);
        }
        __syncthreads();
        for (unsigned i = threadIdx.x; i < K; i += blockDim.x) {
            if (sh_cnt[i]) {
                atomicAdd(clsSize + i, sh_cnt[i]);
            }
        }
    }

    // 全局作用域新增/扩展核与主机封装
// ... existing code ...

// 标记阶段：生成 flags[i] = (masks[i] == mask_val)
    __global__ void sampleData_make_flags_kernel(unsigned n,
                                                 const unsigned *__restrict__ masks,
                                                 unsigned mask_val,
                                                 unsigned *__restrict__ flags) {
        for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
            flags[i] = (masks[i] == mask_val) ? 1u : 0u;
        }
    }


// 复制阶段（扩展版）：按 prefix[i] 稳定紧凑写入 data 行，同时移动两个标量数组
// gridDim (*), blockDim(32, y)；dim <= 512 且 dim % 4 == 0
    template<typename vec_t>
    __global__ void sampleData_copy_compact(unsigned dim, unsigned n,
                                            const vec_t *__restrict__ full_data,
                                            vec_t *__restrict__ out_data,
                                            const unsigned *__restrict__ flags,
                                            const unsigned *__restrict__ prefix) {
        unsigned lane_x = threadIdx.x;   // 维度方向 0..31
        unsigned thr_y = threadIdx.y;   // 行方向并发
        unsigned blk_y = blockDim.y;
        unsigned grid_y = gridDim.x * blk_y;

        for (unsigned i = blockIdx.x * blk_y + thr_y; i < n; i += grid_y) {
            if (flags[i]) {
                unsigned out_row = prefix[i];
                const vec_t *src = full_data + (size_t) i * dim;
                vec_t *dst = out_data + (size_t) out_row * dim;

                // 行向量拷贝：跨步，dim<=512 且 dim%4==0
                for (unsigned d = lane_x; d < dim; d += 32) {
                    dst[d] = src[d];
                }
            }
        }
    }


    // 复制阶段（扩展版）：按 prefix[i] 稳定紧凑写入 data 行，同时移动两个标量数组
// gridDim (*), blockDim(32, y)；dim <= 512 且 dim % 4 == 0
    template<typename vec_t, typename T1>
    __global__ void sampleData_copy_compact(unsigned dim, unsigned n,
                                            const vec_t *__restrict__ full_data,
                                            vec_t *__restrict__ out_data,
                                            const unsigned *__restrict__ flags,
                                            const unsigned *__restrict__ prefix,
                                            const T1 *__restrict__ d_arr1,
                                            T1 *__restrict__ out_arr1) {
        unsigned lane_x = threadIdx.x;   // 维度方向 0..31
        unsigned thr_y = threadIdx.y;   // 行方向并发
        unsigned blk_y = blockDim.y;
        unsigned grid_y = gridDim.x * blk_y;

        for (unsigned i = blockIdx.x * blk_y + thr_y; i < n; i += grid_y) {
            if (flags[i]) {
                unsigned out_row = prefix[i];
                const vec_t *src = full_data + (size_t) i * dim;
                vec_t *dst = out_data + (size_t) out_row * dim;

                // 行向量拷贝：跨步，dim<=512 且 dim%4==0
                for (unsigned d = lane_x; d < dim; d += 32) {
                    dst[d] = src[d];
                }

                // 标量拷贝：仅 lane_x==0 执行一次，避免重复
                if (lane_x == 0) {
                    out_arr1[out_row] = d_arr1[i];
                }
            }
        }
    }

    template<typename vec_t, typename T1>
    void sampleData_compact(unsigned dim, unsigned n,
                            const vec_t *d_full_data,
                            vec_t *d_out_data,
                            const half *d_full_data_half,
                            half *d_out_data_half,
                            const unsigned *d_masks,
                            unsigned mask_val,
                            const T1 *d_arr1,
                            T1 *d_out_arr1,
                            cudaStream_t stream = 0) {
        // 设备侧临时缓冲
        thrust::device_vector<unsigned> d_flags(n);
        thrust::device_vector<unsigned> d_prefix(n);
        unsigned *flags_ptr = thrust::raw_pointer_cast(d_flags.data());
        unsigned *prefix_ptr = thrust::raw_pointer_cast(d_prefix.data());

        // 标记
        dim3 b1(1024, 1);
        dim3 g1(NUM_ITER(n, b1.x), 1);
        sampleData_make_flags_kernel<<<g1, b1, 0, stream>>>(n, d_masks, mask_val, flags_ptr);

        // 稳定前缀和：prefix[i] = 之前命中数量
        thrust::exclusive_scan(thrust::cuda::par.on(stream),
                               d_flags.begin(), d_flags.end(), d_prefix.begin(), 0u);

        // 复制：data 行 + 两个标量数组
        dim3 b2(32, 16);                 // 每个 block 16 行并发、32 线程维度拷贝
        dim3 g2(NUM_ITER(n, b2.y), 1);
        sampleData_copy_compact<vec_t, T1><<<g2, b2, 0, stream>>>(
                dim, n,
                d_full_data, d_out_data,
                flags_ptr, prefix_ptr,
                d_arr1, d_out_arr1
        );
        sampleData_copy_compact<half><<<g2, b2, 0, stream>>>(
                dim, n,
                d_full_data_half, d_out_data_half,
                flags_ptr, prefix_ptr
        );

        CUDA_SYNC_STREAM(stream);
    }

    // gridDim(nCtr) blockDim (32)
    template<typename vec_t>
    __global__ void init_ctr(unsigned dim, const unsigned *__restrict__ ctr_indices, const vec_t *__restrict__ data,
                             float *__restrict__ ctr, half *__restrict__ ctr_half, float *ctr_power, float coe) {
        unsigned from = ctr_indices[blockIdx.x];
        float pw = 0.0f;
        for (unsigned d = threadIdx.x; d < dim; d += 32) {
            float f = static_cast<float>(data[from * dim + d]);
            ctr[blockIdx.x * dim + d] = f;
            f *= coe;
            pw += f * f;
            ctr_half[blockIdx.x * dim + d] = __float2half(f);
        }
#pragma unroll
        for (unsigned lane_mask = 16; lane_mask; lane_mask >>= 1) {
            pw += __shfl_down_sync(~0u, pw, lane_mask, 32);
        }
        if (threadIdx.x == 0) {
            ctr_power[blockIdx.x] = pw;
        }
    }
}

template<typename vec_t>
double LargeKmeans<vec_t>::iterate(int it) {
    const double board_ratio = 2.0; // board_ratio>=1.5
    const unsigned round = 8;
    reader.batchRegister(omp_get_max_threads());
    vector<unsigned> indices(n);
    std::iota(indices.begin(), indices.end(), 0);
    RandomUtils::shuffle(indices.data(), n);
    unsigned n_sample = std::min((size_t) n, maxVecPerGpu * dev_list.size());
    unsigned expSize = n_sample / K;
    std::cout << "expect size after sampling: " << expSize << std::endl;
    unsigned lowerBound = expSize / board_ratio;
    unsigned upperBound = expSize * board_ratio;
    unsigned m = NUM_ITER(n_sample, dev_list.size()); // 理论上每个gpu需要处理的数据，但是最后一个GPU需要考虑边界
    indices.resize(std::min((unsigned) indices.size(), n_sample));
    std::sort(indices.begin(), indices.end());
    unsigned curK = K - K / 10;
    vector<vec_t> data((size_t) n_sample * dim);
#pragma omp parallel
    {
        for (unsigned i = omp_get_thread_num() * 32; i < n_sample; i += omp_get_num_threads() * 32) {
            unsigned len = std::min(32u, n_sample - i);
            reader.readVectors(omp_get_thread_num(), len, indices.data() + i, data.data() + (size_t) dim * i);
        }
    }
    reader.batchDeregister();
    std::cout << "sample done" << std::endl;
    double avg = 0.0;
    unsigned n_avg = 0;
#pragma omp parallel reduction(+:avg, n_avg)
    {
        unsigned gap = std::min((size_t) n, data.size()) / omp_get_num_threads();
        double avg_t = 0;
        unsigned n_avg_t = 0;
        for (unsigned i = omp_get_thread_num() * gap; i < n && i < (omp_get_thread_num() + 1) * gap; ++i) {
            if (data[i]) {
                if constexpr (std::is_same_v<vec_t, uint8_t>) {
                    avg_t += data[i];
                } else {
                    avg_t += std::abs(data[i]);
                }
                n_avg_t++;
            }
        }
        avg += avg_t;
        n_avg += n_avg_t;
    };
    avg /= n_avg;
    coe = 1.0;
    while (avg >= 2.0) {
        coe /= 2.0;
        avg /= 2.0;
    }
    while (avg <= 0.5) {
        coe *= 2.0;
        avg *= 2.0;
    }
    std::cout<<"shrink done"<<__FILE__<<__LINE__<<std::endl;
    float rev_coe_squ = 1.0 / ((double) coe * coe);
    vector<vec_t *> devDataRaw_list(dev_list.size());
    vector<half *> devDataHalf_list(dev_list.size());
    vector<float *> devDataPower_list(dev_list.size());
    vector<float *> devCtr_list(dev_list.size());
    vector<float *> devCtrPower_list(dev_list.size());
    vector<half *> devCtrHalf_list(dev_list.size());
    vector<unsigned *> devAssign_list(dev_list.size());
    vector<float *> devDist_list(dev_list.size());
    vector<unsigned *> devClsSize_list(dev_list.size());
    vector<unsigned *> hstClsSize_list(dev_list.size());
    vector<cudaDeviceProp> prop_list(dev_list.size());
    vector<float *> hstCtr_list(dev_list.size());
    for (unsigned i = 0; i < curK; ++i) {
        for (unsigned d = 0; d < dim; ++d) {
            float f = static_cast<float>(data[i * dim + d]);
            centroids[i * dim + d] = f;
        }
    }
//    std::cout<<dev_list.size()<<std::endl;
//    std::cout<<omp_get_max_threads()<<" "<<omp_in_parallel()<<" "<<omp_get_dynamic()<<std::endl;
#pragma omp parallel num_threads(dev_list.size())
    {
        unsigned tid = dev_list[omp_get_thread_num()];
//        std::cout<<tid<<"/"<<omp_get_num_threads()<<std::endl;
        CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_list[tid]));
        cudaGetDeviceProperties(&prop_list[tid], dev_list[tid]);
        unsigned start = m * tid, end = std::min(n_sample, m * (tid + 1));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&(devCtrHalf_list[tid]), sizeof(half) * K * dim));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&(devCtrPower_list[tid]), sizeof(float) * K));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&(devCtr_list[tid]), sizeof(float) * K * dim));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devDataRaw_list[tid], sizeof(vec_t) * m * dim));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devDataHalf_list[tid], sizeof(half) * m * dim));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devDataPower_list[tid], sizeof(float) * m));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devAssign_list[tid], sizeof(unsigned) * m));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devDist_list[tid], sizeof(float) * m));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devClsSize_list[tid], sizeof(unsigned) * K));
        CHECK_CUDA_RETURN_CODE(cudaMallocHost(&hstClsSize_list[tid], sizeof(unsigned) * K));
        CHECK_CUDA_RETURN_CODE(cudaMallocHost(&hstCtr_list[tid], sizeof(float) * dim * K));
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpy(devDataRaw_list[tid], data.data() + (size_t) start * dim,
                           sizeof(vec_t) * (end - start) * dim,
                           cudaMemcpyHostToDevice));
        large_kmeans_kernel_ns::transfer_and_power<<<prop_list[tid].multiProcessorCount * 2, dim3(32,
                                                                                                  32), 0, 0>>>(devDataRaw_list[tid], devDataHalf_list[tid], devDataPower_list[tid], dim,
                end - start, coe);
        CUDA_SYNC_STREAM(0);
    }
    // 下面执行kmeans聚类
    std::cout<<"start cluster: "<<__FILE__<<", "<<__LINE__<<std::endl;
    {
        CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_list[0]));
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpy(devCtr_list[0], centroids, sizeof(float) * curK * dim, cudaMemcpyHostToDevice));
        fastKmeans_ns::makePowerAndHalf<<<NUM_ITER(curK, 8), dim3(8,
                                                                  8), 0, 0>>>(devCtr_list[0], devCtrHalf_list[0], devCtrPower_list[0], dim, curK, coe);
        for (unsigned _it = 0; _it < it; ++_it) {
            fastKmeans_ns::getNearest<<<NUM_ITER(m,
                                                 16), 32, 0, 0>>>(m, curK, dim, devCtrHalf_list[0], devDataHalf_list[0], devCtrPower_list[0], devDataPower_list[0], (int *) devAssign_list[0], devDist_list[0], rev_coe_squ);
            large_kmeans_kernel_ns::makeCentroids<<<curK, dim3(32, 32), dim * sizeof(double) + 32 *
                                                                                               32, 0>>>(dim, m, devAssign_list[0], devDataRaw_list[0], devCtr_list[0], devClsSize_list[0]);
            fastKmeans_ns::makePowerAndHalf<<<NUM_ITER(curK, 8), dim3(8,
                                                                      8), 0, 0>>>(devCtr_list[0], devCtrHalf_list[0], devCtrPower_list[0], dim, curK, coe);
        }
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpy(centroids, devCtr_list[0], sizeof(float) * curK * dim, cudaMemcpyDeviceToHost));
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpy(hstClsSize_list[0], devClsSize_list[0], curK * sizeof(unsigned), cudaMemcpyDeviceToHost));
    }
    std::cout<<__FILE__<<", "<<__LINE__<<", "<<curK<<", "<<K<<", "<<dev_list.size()<<std::endl;
    for (unsigned rd = 0; curK < K && rd < round; ++rd) {
        // 计算size
#pragma omp parallel num_threads(dev_list.size())
        {
            unsigned tid = dev_list[omp_get_thread_num()];
            unsigned start = m * tid, end = std::min(n_sample, m * (tid + 1));
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_list[tid]));
            CHECK_CUDA_RETURN_CODE(
                    cudaMemcpy(devCtr_list[tid], centroids, sizeof(float) * curK * dim, cudaMemcpyHostToDevice));
            // std::cout<<tid<<" "<<std::flush;
            fastKmeans_ns::makePowerAndHalf<<<NUM_ITER(curK, 8), dim3(8,
                                                                      8), 0, 0>>>(devCtr_list[tid], devCtrHalf_list[tid], devCtrPower_list[tid], dim, curK, coe);
            fastKmeans_ns::getNearest<<<NUM_ITER(end - start,
                                                 16), 32, 0, 0>>>(m, curK, dim, devCtrHalf_list[tid], devDataHalf_list[tid], devCtrPower_list[tid], devDataPower_list[tid], (int *) devAssign_list[tid], devDist_list[tid], rev_coe_squ);
            CHECK_CUDA_RETURN_CODE(cudaMemset(devClsSize_list[tid], 0, sizeof(unsigned) * curK));
            large_kmeans_kernel_ns::countClsSize<<<prop_list[tid].multiProcessorCount, 1024, 4 * curK, 0>>>(curK, end -
                                                                                                                  start, devAssign_list[tid], devClsSize_list[tid]);
            CHECK_CUDA_RETURN_CODE(cudaMemcpy(hstClsSize_list[tid], devClsSize_list[tid], sizeof(unsigned) * curK,
                                              cudaMemcpyDeviceToHost));
        }
        vector<std::pair<unsigned, unsigned >> tmp; // (cls size, cls index)
        vector<unsigned> decisions(curK, 1); // 每个cls需要分裂成多少个。如果是0就丢弃，1就不动，大于1分裂
        tmp.reserve(curK);
        for (unsigned i = 0; i < curK; ++i) {
            unsigned s = 0;
            for (unsigned j = 0; j < dev_list.size(); ++j) {
                s += hstClsSize_list[j][i];
            }
            tmp.emplace_back(s, i);
        }
        std::sort(tmp.begin(), tmp.end());
        std::cout << "round: " << rd << ", curK: " << curK << "/" << K << ", minClsSize: " << tmp.front().first
                  << ", maxClsSize: " << tmp.back().first << std::endl;
        unsigned toSplit = K - curK;
        for (unsigned i = 0; i < curK; ++i) {
            if (tmp[i].first < lowerBound) {
                decisions[tmp[i].second] = 0;
                ++toSplit;
            } else {
                break;
            }
        }
        if (rd < round / 2) {
            toSplit /= 2;
        }
        for (int i = curK - 1; i >= 0; --i) {
            if (tmp[i].first > upperBound) {
                unsigned t = std::round((double) tmp[i].first / expSize);
                t = std::min(t, toSplit);
                if (t <= 1) { continue; }
                decisions[tmp[i].second] = t;
                toSplit -= t - 1;
                if (toSplit == 0) {
                    break;
                }
            } else {
                break;
            }
        }
        std::cout << "toSplit remaining: " << toSplit << std::endl;
        vector<float> newCentroids(K * dim);
        std::atomic<unsigned> ctrTop(0);
        vector<unsigned> toSplitCls;
        for (unsigned i = 0; i < decisions.size(); ++i) {
            if (decisions[i] == 1) {
                memcpy(newCentroids.data() + ctrTop * dim, centroids + i * dim, sizeof(float) * dim);
                ctrTop++;
            } else if (decisions[i] > 1) {
                toSplitCls.emplace_back(i);
            }
        }
        if (ctrTop.load() == curK) {
            std::cout << "early stop" << std::endl;
            break;
        }
#pragma omp parallel for num_threads(dev_list.size())
        for (unsigned i = 0; i < toSplitCls.size(); ++i) {
            unsigned tid = omp_get_thread_num();
            unsigned start = m * tid, end = std::min(n_sample, m * (tid + 1));
            auto c = toSplitCls[i];
            unsigned s = hstClsSize_list[tid][c];
            CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_list[tid]));
            vec_t *dev_partial_data;
            half *dev_partial_data_half;
            float *dev_partial_data_power;
            unsigned *dev_partial_assign;
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&dev_partial_data, sizeof(vec_t) * dim * s));
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&dev_partial_data_half, sizeof(half) * dim * s));
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&dev_partial_data_power, sizeof(float) * s));
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&dev_partial_assign, sizeof(unsigned) * s));
            large_kmeans_kernel_ns::sampleData_compact(dim, end - start, devDataRaw_list[tid], dev_partial_data,
                                                       devDataHalf_list[tid], dev_partial_data_half,
                                                       devAssign_list[tid], c, devDataPower_list[tid],
                                                       dev_partial_data_power, 0);
            unsigned localK = decisions[c];
            vector<unsigned> rad(localK);
            RandomUtils::sampleInteger(rad, s, localK);
            unsigned *dev_ctr_init_index;
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&dev_ctr_init_index, localK * sizeof(unsigned)));
            CHECK_CUDA_RETURN_CODE(cudaMemcpy(dev_ctr_init_index, rad.data(), 4 * localK, cudaMemcpyHostToDevice));
            large_kmeans_kernel_ns::init_ctr<<<localK, 32, 0, 0>>>(dim, dev_ctr_init_index, dev_partial_data, devCtr_list[tid], devCtrHalf_list[tid], devCtrPower_list[tid], coe);
            CUDA_SYNC_STREAM(0);
            CUDA_FREE_ALL(dev_ctr_init_index);
            for (unsigned _it = 0; _it < it; ++_it) {
                fastKmeans_ns::getNearest<<<NUM_ITER(s,
                                                     16), 32, 0, 0>>>(s, localK, dim, devCtrHalf_list[tid], dev_partial_data_half, devCtrPower_list[tid], dev_partial_data_power, (int *) devAssign_list[tid], nullptr, rev_coe_squ);
                large_kmeans_kernel_ns::makeCentroids<<<localK, dim3(32, 32), dim * sizeof(double) + 32 *
                                                                                                     32.0>>>(dim, s, devAssign_list[tid], dev_partial_data, devCtr_list[tid], devClsSize_list[tid]);
                fastKmeans_ns::makePowerAndHalf<<<NUM_ITER(localK, 8), dim3(8,
                                                                            8), 0, 0>>>(devCtr_list[tid], devCtrHalf_list[tid], devCtrPower_list[tid], dim, localK, coe);
            }
            CHECK_CUDA_RETURN_CODE(cudaMemcpy(hstCtr_list[tid], devCtr_list[tid], sizeof(float) * localK * dim,
                                              cudaMemcpyDeviceToHost));
            CUDA_FREE_ALL(dev_partial_data, dev_partial_data_half, dev_partial_data_power, dev_partial_assign);
            unsigned pos = ctrTop.fetch_add(localK);
            memcpy(newCentroids.data() + pos * dim, hstCtr_list[tid], localK * dim * sizeof(float));
        }
        curK = ctrTop.load();
        memcpy(centroids, newCentroids.data(), curK * dim * sizeof(float));
    }
    actualK = curK;
    std::cout<<"large kmeans start free cuda"<<std::endl;
    for(unsigned i=0;i<dev_list.size();++i){
        CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_list[i]));
        CUDA_FREE_ALL(
                devCtrHalf_list[i],
                devCtrPower_list[i],
                devCtr_list[i],
                devDataRaw_list[i],
                devDataHalf_list[i],
                devDataPower_list[i],
                devAssign_list[i],
                devDist_list[i],
                devClsSize_list[i]
        );
        CUDA_FREE_HOST_ALL(
                hstClsSize_list[i],
                hstCtr_list[i]
        );
    }
    std::cout<<"large kmeans done!"<<std::endl;
    return 0;
}

#define VECTOR_TYPE_FUNC(name, type) template class LargeKmeans<type>;

#include "definition_list.h"

#undef VECTOR_TYPE_FUNC