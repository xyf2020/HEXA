//
// Created by xuyifei on 25-5-10.
//
#include <stdio.h>
#include "kernels.cuh"

namespace kernel_ns {
    namespace distance_computing {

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
        // dim<=512!!
        // data 行优先布局 (n,dim)row, (dim,n)col
        // centroids 行优先布局 (k,dim)row, (dim,k)col
        // gridDim (k), blockDim (32,x), shared_mem dim*sizeof(double) + x*32*sizeof(bool)
        __global__ void
        makeCentroids(int dim, int n, const int *indices, const float *data, float *__restrict__ centroids,
                      int *__restrict__ clusterSize){
            __shared__ unsigned total_count;
            extern __shared__ double sum_shared[]; // dim
            bool *const cluster_mask = ((bool *) (sum_shared + dim)) + threadIdx.y * blockDim.x;
            unsigned tid = threadIdx.x + threadIdx.y * blockDim.x;
            float local_sum[16] = {0.0};
            int cnt_reg = 0;
            unsigned l = NUM_ITER(n, blockDim.y);
            unsigned start = threadIdx.y * l;
            unsigned end = min(start + l, n);
            for (unsigned i = start; i < end; i += blockDim.x) {
                bool b = (i + threadIdx.x < end) && (indices[i + threadIdx.x] == blockIdx.x);
                if (__any_sync(0xffff'ffff, b)) {
                    cluster_mask[threadIdx.x] = b;
                    for (unsigned j = 0; j < blockDim.x; ++j) {
                        if (cluster_mask[j]) {
                            ++cnt_reg;
                            for (unsigned k = threadIdx.x; k < dim; k += blockDim.x) {
                                local_sum[k / 32] += data[(i + j) * dim + k];
                            }
                        }
                    }
                }
            }
            if (tid == 0) {
                total_count = cnt_reg;
            }
            for (unsigned i = tid; i < dim; i += blockDim.x * blockDim.y) {
                sum_shared[i] = 0.0;
            }
            __syncthreads();
            if (threadIdx.x == 0 && cnt_reg && threadIdx.y) {
                atomicAdd(&total_count, cnt_reg);
            }
            for (unsigned i = threadIdx.x; i < dim; i += blockDim.x) {
//                sum_shared[i] += (double) local_sum[i / 32];
                atomicAdd(sum_shared + i, (double) (local_sum[i / 32]));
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
//            data += threadIdx.x;
//            for (int i = 0; i < n; ++i) {
//                auto id = indices[i];
//                if (id == blockIdx.x) {
//                    c += data[(size_t) i * blockDim.x];
//                    ++cnt;
//                }
//            }
//            c /= cnt;
//            centroids[(size_t) blockIdx.x * blockDim.x + threadIdx.x] = static_cast<float>(c);
//            if (threadIdx.x == 0) {
//                clusterSize[blockIdx.x] = cnt;
//            }
        }

        __global__ void
        sortQueryCode(int nq, const uint8_t *devCodesCol, int *devQId, int *devQSize, int *devQOffset) {
            devQId += blockIdx.x * nq;
            devQSize += blockIdx.x * 256;
            devQOffset += blockIdx.x * 256;
            typedef cub::BlockScan<int, 256> BlockScan;
            __shared__ union {
                typename BlockScan::TempStorage tempStorage;
                int rowSize[256];
                int rowOffset[256];
            } shared;
            shared.rowSize[threadIdx.x] = 0;
            shared.rowOffset[threadIdx.x] = 0;
            __syncthreads();
            devCodesCol += nq * blockIdx.x;
            for (int i = threadIdx.x; i < nq; i += 256) {
                int q = devCodesCol[i];
                atomicAdd(shared.rowSize + q, 1);
            }
            __syncthreads();
            int r = shared.rowSize[threadIdx.x];
            devQSize[threadIdx.x] = r;
            BlockScan(shared.tempStorage).ExclusiveSum(r, r);
            shared.rowOffset[threadIdx.x] = r;
            devQOffset[threadIdx.x] = r;
            __syncthreads();
            for (int i = threadIdx.x; i < nq; i += 256) {
                int q = devCodesCol[i];
                int pos = atomicAdd(shared.rowOffset + q, 1);
                devQId[pos] = i; // modified
            }
        }

        __global__ void
        pqCodeToDistance(int nq, int n, const int *__restrict__ devQId, const int *__restrict__ devQSize,
                         const int *__restrict__ devQOffset, const float *__restrict__ devDistance,
                         const uint8_t *__restrict__ devBaseCodes, float *__restrict__ result) {
            __shared__ float distCodeBook[256];
            __shared__ float sRes[256];
            const auto &qCode = blockIdx.x; // 编码取值
            int size = devQSize[(size_t) blockIdx.y * 256 + qCode];
            if (size == 0) { return; }
            // load codebook
            devDistance += (size_t) blockIdx.y * 256 * 256 + qCode * 256;
            for (int i = threadIdx.x; i < 256; i += 32) {
                distCodeBook[i] = devDistance[i];
            }
            devBaseCodes += blockIdx.y * n;
            result += (size_t) blockIdx.y * nq * n;
            devQId += nq * blockIdx.y + devQOffset[(size_t) 256 * blockIdx.y + qCode];
            assert(devQOffset[(size_t) 256 * blockIdx.y + qCode] <= nq);
//            if(threadIdx.x==0){printf(".");}
            FOREACH_BLOCK(start, end, n, 256) {
                for (int i = threadIdx.x; i < end - start; i += 32) {
                    int baseCode = devBaseCodes[i + start];
                    float d = distCodeBook[baseCode];
                    sRes[i] = d;
                }
                for (int i = 0; i < size; ++i) {
                    int qId = devQId[i];
                    float *tar = result + qId * n + start;
                    for (int j = threadIdx.x; j < end - start; j += 32) {
                        tar[j] = sRes[j];
                    }
                }
            }
        }
    }
    namespace apq_scan {
        // gridDim (x=bytePerVec,y=nq), blockDim (32)
        // queryDistBook(nq, bytePerVec, 256), devBaseCodes (bytePerVec,n), n<=blockSize
        // result (bytePerVec,nq,n) !!! 这个前两个维度和前边是反着的
        // 因为result的尺寸很大，所以推荐blockSize>=256 但是不要太大
        __global__ void
        apqCodeToDistance(int n, const float *__restrict__ queryDistBook, const uint8_t *__restrict__ devBaseCodes,
                          float *__restrict__ result) {
            __shared__ float book[256];
            queryDistBook += (size_t) (blockIdx.y * gridDim.x + blockIdx.x) * 256; // (qid*bytePerVec+bid)*256
            devBaseCodes += blockIdx.x * n;
            result += (size_t) (blockIdx.x * gridDim.y + blockIdx.y) * n; // (bid*nq+qid)*n
            // load book
            for (int i = threadIdx.x; i < 256; i += 32) {
                book[i] = queryDistBook[i];
//                printf("byte%d p%d: %f\n",blockIdx.x,i,book[i]);
            }
            // calculate
            for (int i = threadIdx.x; i < n; i += 32) {
                float d = book[devBaseCodes[i]];
                result[i] = d;
            }
        }
    }
}