//
// Created by xuyifei on 25-5-10.
//

#ifndef BI_INDEX_KERNELS_CUH
#define BI_INDEX_KERNELS_CUH

#include <cassert>
#include <limits>
#include <cuda_runtime.h>
#include "distance_utils.h"
#include "cuda_utils.cuh"

namespace distance_computing {
    namespace kernel_ns {
        // gridDim (n/32, ) blockDim(32)
        // data 行优先布局 (n,dim)row
        // shared memory 0;
        __global__ void selfDotsRow(int dim, int n, const float *data, float *res);

        //gridDim (n/32) blockDim (32)
        // data 列优先布局 (n,dim)col, (dim,n)row
        // shared memory 0
        __global__ void selfDotsCol(int dim, int n, const float *data, float *res);

        // query 行优先布局 (nq,dim)row, (dim,nq)col
        // data  列优先布局 (dim,nd)row, (nd,dim)col
        // gridDim (nq) blockDim (32) shared memory dim*sizeof(float)
        template<typename idx_t>
        __global__ void getNearest(int dim, int nd, const float *queryRow, const float *dataCol, idx_t *nearestIndices,
                                   float *nearestDistances){
            extern __shared__ float smem[];
            int id = blockIdx.x;
            queryRow += (size_t) id * dim;
            const int laneId = threadIdx.x % 32;
            for (int i = laneId; i < dim; i += 32) {
                smem[i] = queryRow[i];
            }
            int nId = -1;
            float nDist = std::numeric_limits<float>::max();
            for (int i = laneId; i < nd; i += 32) {
                float sum = 0;
                auto p = dataCol + i;
                for (int j = 0; j < dim; ++j) {
                    float f1 = smem[j];
                    float f2 = *p;
                    f1 -= f2;
                    sum += f1 * f1;
                    p += nd;
                }
//                printf("[%d ,%d]: %f (%f %f %f %f) q(%f %f %f %f)\n",blockIdx.x, i, sum, dataCol[i], dataCol[i + nd], dataCol[i + 2 * nd], dataCol[i + 3 * nd],smem[0],smem[1],smem[2],smem[3]);
                if (sum < nDist) {
                    nDist = sum;
                    nId = i;
                }
            }
            auto otherDist = __shfl_down_sync(0xffffffff, nDist, 16, 32);
            auto otherId = __shfl_down_sync(0xffffffff, nId, 16, 32);
            if (otherDist < nDist) {
                nDist = otherDist;
                nId = otherId;
            }
            otherDist = __shfl_down_sync(0xffffffff, nDist, 8, 32);
            otherId = __shfl_down_sync(0xffffffff, nId, 8, 32);
            if (otherDist < nDist) {
                nDist = otherDist;
                nId = otherId;
            }
            otherDist = __shfl_down_sync(0xffffffff, nDist, 4, 32);
            otherId = __shfl_down_sync(0xffffffff, nId, 4, 32);
            if (otherDist < nDist) {
                nDist = otherDist;
                nId = otherId;
            }
            otherDist = __shfl_down_sync(0xffffffff, nDist, 2, 32);
            otherId = __shfl_down_sync(0xffffffff, nId, 2, 32);
            if (otherDist < nDist) {
                nDist = otherDist;
                nId = otherId;
            }
            otherDist = __shfl_down_sync(0xffffffff, nDist, 1, 32);
            otherId = __shfl_down_sync(0xffffffff, nId, 1, 32);
            if (otherDist < nDist) {
                nDist = otherDist;
                nId = otherId;
            }
            if (laneId == 0) {
//                printf("%d: %d\n",blockIdx.x,nId);
                assert(nId >= 0 && nId < nd && "nId is out of range");
                if (nearestIndices) { nearestIndices[id] = static_cast<idx_t>(nId); }
                if (nearestDistances) { nearestDistances[id] = nDist; }
            }
        }

        // data 行优先布局 (n,dim)row, (dim,n)col
        // centroids 行优先布局 (k,dim)row, (dim,k)col
        // gridDim (k), blockDim (dim)
        __global__ void makeCentroids(int n, const int *indices, const float *data, float *__restrict__ centroids,
                                      int *__restrict__ clusterSize);

        // xRow (nx,dim)row * yCol (ny,dim)col -> dist (nx,ny)row
        // gridDim (nx/TILE, ny/TILE) blockDim (32)
        // smem dim*sizeof(res_t)
        template<typename vec_t, typename res_t, DistanceType distType = DistanceType::l2, int TILE = 32>
        __global__ void
        crossDistance(int dim, int nx, int ny, const vec_t *xRow, const vec_t *yCol,
                      res_t *__restrict__ distRow) {
            extern __shared__ res_t smem[];
            int xid = blockIdx.x * TILE;
            int xt = min(nx - xid, TILE);
            int yt = min(ny - blockIdx.y * TILE, TILE);
            for (int i = 0; i < xt; ++i, ++xid) {
                for (int j = threadIdx.x; j < dim; j += 32) {
                    smem[j] = static_cast<res_t>(xRow[(size_t) xid * dim + j]);
                }
                for (int j = threadIdx.x, yid = blockIdx.y * TILE + threadIdx.x; j < yt; j += 32) {
                    res_t sum = 0;
                    const vec_t *py = yCol + yid;
                    for (int d = 0; d < dim; ++d, py += ny) {
                        res_t x = smem[d];
                        res_t y = static_cast<res_t>(*py);
                        if constexpr (distType == DistanceType::cosine) {
                            sum += x * y;
                        } else if constexpr (distType == DistanceType::l2) {
                            sum += (x - y) * (x - y);
                        }
                    }
                    distRow[(size_t) xid * ny + yid] = sum;
                }
            }
        }

    }
}

#endif //BI_INDEX_KERNELS_CUH
