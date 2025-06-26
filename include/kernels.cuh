//
// Created by xuyifei on 25-5-10.
//

#ifndef BI_INDEX_KERNELS_CUH
#define BI_INDEX_KERNELS_CUH

#include <cassert>
#include <limits>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cub/util_type.cuh>
#include <thrust/pair.h>
#include "distance_utils.h"
#include "cuda_utils.cuh"

namespace kernel_ns {
    namespace distance_computing {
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
                                   float *nearestDistances) {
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

        // devCodesCol (bytePerVec,nq)
        // 该函数对devCodesCol的每一行分别进行排序，排序结果按行写入devQId。 devQId (bytePerVec,nq)
        // 排序后值相同的元素在devQId中排列在一起，每一行内，每个编码的query数目和offset记录在devQSize, devQOffset
        // devQSize (bytePerVec, 256) devQOffset (bytePerVec, 256)
        // gridDim (bytePerVec) blockDim (256)
        __global__ void sortQueryCode(int nq, const uint8_t *devCodesCol, int *devQId, int *devQSize, int *devQOffset);

        // gridDim (x=256,y=bytePerVec), blockDim (32)
        // devQSize (bytePerVec, 256) devQOffset (bytePerVec, 256)  devQId (bytePerVec,nq)
        // devDistance (bytePerVec,256,256) devBaseCodes (bytePerVec,blockSize)
        // result (bytePerVec,nq,blockSize)
        // 因为result的尺寸很大，所以推荐blockSize>=256 但是不要太大
        __global__ void
        pqCodeToDistance(int nq, int n, const int *__restrict__ devQId, const int *__restrict__ devQSize,
                         const int *__restrict__ devQOffset, const float *__restrict__ devDistance,
                         const uint8_t *__restrict__ devBaseCodes, float *__restrict__ result);


        // (row,col)->(col) 结果写在输入数据的第一行
        // gridDim (nRow/32) blockDim (32)
        template<typename T>
        __global__ void matrixSumRowInplace(int nRow, int nCol, T *data) {
            int id = blockIdx.x * 32 + threadIdx.x;
            if (id >= nCol) { return; }
            auto p = data + id;
            T res = 0;
            for (int i = 0; i < nRow; ++i, p += nCol) {
                res += *p;
            }
            data[id] = res;
//            printf("%d: %f\n",id,res);
        }

        // vec 长度等于nRow，沿着列的维度减
        // data (nRow,nCol)
        // gridDim (x=nRow, y=NUM_ITER(nCol, TILE)) gridDim (32)
        // !!!! 没经过测试
        template<typename T, int TILE = 256>
        __global__ void matrixColSubVectorInplace(int nCol, T *data, const T *vec) {
            auto &rowId = blockIdx.x;
            T subVal = vec[rowId];
            int start = TILE * blockIdx.y;
            int end = min(start + TILE, nCol);
            data += (size_t) rowId * nCol;
            for (int i = start + threadIdx.x; i < end; i += 32) {
                data[i] -= subVal;
            }
        }

        // data (nRow,nCol)
        // vec (nCol) !! nCol<=32
        // gridDim (x=NUM_ITER(nRow, TILE * 32/AlignedNCol)) blockDim (x=AlignedNCol, y=32/AlignedNCol)
        // shared mem sizeof(T)*nCol
        template<typename T, int AlignedNCol, int TILE = 8>
        __global__ void matrixRowSubSmallVectorInplace(int nRow, int nCol, T *data, const T *vec) {
            __shared__ T smem[32];
            int startRow = blockIdx.x * TILE * blockDim.y;
            int endRow = min(startRow + TILE * blockDim.y, nRow);
            if (threadIdx.x < nCol) {
                if (threadIdx.y == 0) {
                    smem[threadIdx.x] = vec[threadIdx.x];
                }
                for (int i = startRow + threadIdx.y; i < endRow; i += blockDim.y) {
                    size_t t = (size_t) i * nCol + threadIdx.x;
                    data[t] = data[t] - smem[threadIdx.x];
                }
            }
        }
        // 把只有neighbor id的邻接矩阵转化为neighbor id和距离
        // gridDim (n),blockDim m
        // shared mem sizeof(res_t) * dim
        template<typename vec_t, typename res_t, DistanceType distanceType>
        __global__ void
        makeAjdDistance(int dim, const vec_t *data, const int *adj, cuda::std::pair<res_t, int>* result) {
            __shared__ extern res_t sqry[];
            // load query vec_blockIdx.x
            for (int i = threadIdx.x; i < dim; i += blockDim.x) {
                sqry[i] = static_cast<res_t> (data[(size_t) blockIdx.x * dim + i]);
            }
            // load neighbor id
            __syncthreads();
            int nId = adj[(size_t) blockIdx.x * blockDim.x + threadIdx.x];
            result += (size_t) blockIdx.x * blockDim.x;
            result[threadIdx.x].second=nId;
            if(nId<0){
                return;
            }
            data+=(size_t)dim * nId;
            res_t sum=0;
            for(int d=0;d<dim;++d){
                auto t=static_cast<res_t>(data[d]);
                if constexpr (distanceType==DistanceType::l2){
                    t-=sqry[d];
                    sum+=t*t;
                }else if constexpr (distanceType==DistanceType::cosine){
                    sum+=t*sqry[d];
                }
            }
            result[threadIdx.x].first=sum;
        }
    }
    namespace topk {
        // devDist: (nq,n), devTopk: (nq, topK)
        // gridDim(nq) blockDim (BLOCK_THREADS) = max(n, topk)
        // n个编号从nStart开始
        // shared memory :
        //          using BlockMergeSortT = cub::BlockMergeSort<thrust::pair, BLOCK_THREADS, 1>;
        //        shared_mem_size = sizeof(typename BlockMergeSortT::TempStorage);
        // BLOCK_THREADS * ITEM_PER_THREAD = alignOf2 (n) && BLOCK_THREADS>=topk
        template<int BLOCK_THREADS, int ITEM_PER_THREAD>
        __global__ void
        fillTopK(int topk, int n, int nStart, const float *__restrict__ devDist, int *__restrict__ devResIndices,
                 float *__restrict__ devResDist) {
            extern __shared__ char smem[];
            using BlockMergeSortT = cub::BlockMergeSort<float, BLOCK_THREADS, 1, int>;
            typename BlockMergeSortT::TempStorage &tempStorage = *reinterpret_cast<typename BlockMergeSortT::TempStorage *>(smem);
            float threadDist[1];
            int threadIndices[1];
            devDist += (size_t) blockIdx.x * n;
            if (threadIdx.x < n) {
                threadDist[0] = devDist[threadIdx.x];
                threadIndices[0] = nStart + threadIdx.x;
            } else {
                threadDist[0] = std::numeric_limits<float>::max();
                threadIndices[0] = -1;
            }
            __syncthreads();
            auto ascendingCmp = [] __device__(const float &a, const float &b) {
                return a < b;
            };
            auto descendingCmp = [] __device__(const float &a, const float &b) {
                return a > b;
            };

            BlockMergeSortT blockSort(tempStorage);
            blockSort.Sort(threadDist, threadIndices, ascendingCmp);
            if constexpr (ITEM_PER_THREAD > 1) {
                float bestDist = threadDist[0];
                int bestIdx = threadIndices[0];
#pragma unroll
                for (int i = 1; i < ITEM_PER_THREAD; ++i) {
                    {
                        int t = threadIdx.x + i * BLOCK_THREADS;
                        if (t < n) {
                            threadDist[0] = devDist[t];
                            threadIndices[0] = nStart + t;
                        } else {
                            threadDist[0] = std::numeric_limits<float>::max();
                            threadIndices[0] = -1;
                        }
                    }
                    __syncthreads();
                    blockSort.Sort(threadDist, threadIndices, descendingCmp);
                    if (threadDist[0] > bestDist) {
                        threadDist[0] = bestDist;
                        threadIndices[0] = bestIdx;
                    }
                    __syncthreads();
                    blockSort.Sort(threadDist, threadIndices, ascendingCmp);
                }
            }
            if (threadIdx.x < topk) {
                auto t = (size_t) blockIdx.x * topk + threadIdx.x;
                devResDist[t] = threadDist[0];
                devResIndices[t] = threadIndices[0];
            }
        }

        // devDist: (nq,n), devTopk: (nq, topK)
        // gridDim(nq) blockDim BLOCK_THREADS = max(n, topk)
        // n个编号从nStart开始
        // shared memory :
        //          using BlockMergeSortT = cub::BlockMergeSort<thrust::pair, BLOCK_THREADS, 1>;
        //        shared_mem_size = sizeof(typename BlockMergeSortT::TempStorage);
        // TOPK_THREADS >= topk 并且按照2整数次幂对齐，并且最小为32
        template<int BLOCK_THREADS, int TOPK_THREADS>
        __global__ void
        updateTopk(int topk, int n, int nStart, const float *__restrict__ devDist, int *__restrict__ devResIndices,
                   float *__restrict__ devResDist) {
            extern __shared__ char smem[];
            auto descendingCmp = [] __device__(const float &a, const float &b) {
                return a > b;
            };

            // 自定义升序比较函数
            auto ascendingCmp = [] __device__(const float &a, const float &b) {
                return a < b;
            };
            float threadDist[1];
            int threadIndices[1];
            if (threadIdx.x < n) {
                threadDist[0] = devDist[(size_t) blockIdx.x * n + threadIdx.x];
                threadIndices[0] = nStart + threadIdx.x;
            } else {
                threadDist[0] = std::numeric_limits<float>::max();
                threadIndices[0] = -1;
            }
            {
                using BlockMergeSortT = cub::BlockMergeSort<float, BLOCK_THREADS, 1, int>;
                typename BlockMergeSortT::TempStorage &tempStorage = *reinterpret_cast<typename BlockMergeSortT::TempStorage *>(smem);
                BlockMergeSortT blockSort(tempStorage);
                __syncthreads();
                blockSort.Sort(threadDist, threadIndices, ascendingCmp); // 升序
            }
            if (threadIdx.x >= TOPK_THREADS) { return; }
            devResIndices += blockIdx.x * topk;
            devResDist += blockIdx.x * topk;
            {
                int t = TOPK_THREADS - threadIdx.x - 1; // 降序
                if (t < topk) {
                    float otherDist = devResDist[t];
                    if (otherDist < threadDist[0]) {
                        threadDist[0] = otherDist;
                        threadIndices[0] = devResIndices[t];
                    }
                }
            }
            {
                using BlockMergeSortT = cub::BlockMergeSort<float, TOPK_THREADS, 1, int>;
                typename BlockMergeSortT::TempStorage &tempStorage = *reinterpret_cast<typename BlockMergeSortT::TempStorage *>(smem);
                BlockMergeSortT blockSort(tempStorage);
                __syncthreads();
                blockSort.Sort(threadDist, threadIndices, ascendingCmp);
            }
            if (threadIdx.x < topk) {
                devResDist[threadIdx.x] = threadDist[0];
                devResIndices[threadIdx.x] = threadIndices[0];
            }
        }
    }
    namespace apq_scan {
        // query (nq, bytePerVec, subDim), pivots(bytePerVec, subDim, 256)
        // result distBook (nq, bytePerVec, 256)
        // gridDim (x=bytePerVec,y=nq) blockDim(32)
        // shared memory subDim*sizeof(float)
        template<typename vec_t>
        __global__ void makeQueryDistBook(int subDim, const vec_t *query, const float *pivots, float *distBook) {
            extern __shared__ float smem[];
            {
                size_t blockOffset = (size_t) blockIdx.y * gridDim.x + blockIdx.x;  // qid * bytePerVec+bid
                query += blockOffset * subDim;
                pivots += (size_t) blockIdx.x * subDim * 256;
                distBook += blockOffset * 256;
            }
            // load query subVec
            for (int i = threadIdx.x; i < subDim; i += 32) {
                smem[i] = static_cast<float>(query[i]);
            }
            for (int i = threadIdx.x; i < 256; i += 32) {
                float sum = 0;
                for (int j = 0; j < subDim; ++j) {
                    float f1 = smem[j];
                    float f2 = pivots[j * 256 + i];
                    sum += (f1 - f2) * (f1 - f2);
                }
                distBook[i] = sum;
            }
        }

        // gridDim (x=bytePerVec,y=nq), blockDim (32)
        // queryDistBook(nq, bytePerVec, 256), devBaseCodes (bytePerVec,n), n<=blockSize
        // result (bytePerVec,nq,n)
        // 因为result的尺寸很大，所以推荐blockSize>=256 但是不要太大
        __global__ void
        apqCodeToDistance(int n, const float *__restrict__ queryDistBook, const uint8_t *__restrict__ devBaseCodes,
                          float *__restrict__ result);
    }
}

#endif //BI_INDEX_KERNELS_CUH
