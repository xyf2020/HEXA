//
// Created by xuyifei on 25-5-10.
//
#include <stdio.h>
#include "kernels.cuh"

namespace distance_computing {
    namespace kernel_ns {

        // gridDim (n/32, ) blockDim(32)
        // data 行优先布局 (n,dim)row
        // shared memory 0;
        __global__ void selfDotsRow(int dim, int n, const float *data, float *res) {
            int id = blockIdx.x * 32;
            data += (size_t) id * dim;
            float r = 0;
            for (int i = 0; i < min(32, n - id); ++i, data += dim) {
                float sum = 0;
                for (int j = threadIdx.x; j < dim; j += blockDim.x) {
                    sum += data[j] * data[j];
                }
                sum += __shfl_down_sync(0xffffffff, sum, 16);
                sum += __shfl_down_sync(0xffff, sum, 8);
                sum += __shfl_down_sync(0xff, sum, 4);
                sum += __shfl_down_sync(0xf, sum, 2);
                sum += __shfl_down_sync(0b11, sum, 1);
                float t = __shfl_sync(0xffffffff, sum, 0, 32);
                if (threadIdx.x == i) {
                    r = t;
                }
            }
            if (threadIdx.x + id < n) {
                res[threadIdx.x + id] = r;
            }
        }

        //gridDim (n/32) blockDim (32)
        // data 列优先布局 (n,dim)col, (dim,n)row
        // shared memory 0
        __global__ void selfDotsCol(int dim, int n, const float *data, float *res) {
            int id = blockIdx.x * blockDim.x + threadIdx.x;
            if (id >= n) { return; }
            data += (size_t) id * dim;
            float sum = 0;
            for (int i = 0; i < dim; ++i) {
                sum += data[i] * data[i];
            }
            res[id] = sum;
        }

        // data 行优先布局 (n,dim)row, (dim,n)col
        // centroids 行优先布局 (k,dim)row, (dim,k)col
        // gridDim (k), blockDim (dim)
        __global__ void
        makeCentroids(int n, const int *indices, const float *data, float *__restrict__ centroids,
                      int *__restrict__ clusterSize) {
            double c = 0;
            int cnt = 0;
            data += threadIdx.x;
            for (int i = 0; i < n; ++i) {
                auto id = indices[i];
                if (id == blockIdx.x) {
                    c += data[(size_t) i * blockDim.x];
                    ++cnt;
                }
            }
            c /= cnt;
            centroids[(size_t) blockIdx.x * blockDim.x + threadIdx.x] = static_cast<float>(c);
            if (threadIdx.x == 0) {
                clusterSize[blockIdx.x] = cnt;
            }
        }
    }
}