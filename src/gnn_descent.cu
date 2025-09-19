//
// Created by xuyifei on 25-9-15.
//
#include <iostream>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <curand_kernel.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cassert>
#include <thread>
#include <map>
#include <string>
#include "gnn_descent.cuh"
#include "cuda_utils.cuh"

#define RESERVENUM 128
#define SS 128
#define BLK_H 16
#define BLK_W 16
#define MAX_P 512
#define SAMPLE 32
#define INF_DIS 10000000
#define SELECT_CAND 480

// K
#define MAX_K 96
// DIM
#define MAX_DIM 128

namespace gnn_descent {
    using namespace nvcuda;

    __device__ __forceinline__ half4 BitCast(const float2 &src) noexcept {
        half4 dst;
        std::memcpy(&dst, &src, sizeof(half4));
        return dst;
    }

    __device__ __forceinline__ half4 Load(const half *address) {
        float2 x = __ldg(reinterpret_cast<const float2 *>(address));
        return BitCast(x);
    }

    template<typename T>
    __device__ __forceinline__ void warp_sum(const unsigned laneid, T &val) {
#pragma unroll
        for (unsigned lane_mask = 16; lane_mask; lane_mask >>= 1) {
            val += __shfl_down_sync(0xffff'ffff, val, lane_mask, 32);
        }
        val = __shfl_sync(0xffff'ffff, val, 0, 32);
    }

    template<typename T>
    __device__ __forceinline__ void swap(T &a, T &b) {
        T t = a;
        a = b;
        b = t;
    }

    // bitonic sort by id within thread block
    __device__ void bitonic_sort_id_new2(unsigned *shared_arr, unsigned len) {
        const unsigned tid = threadIdx.y * blockDim.x + threadIdx.x;
        for (unsigned stride = 1; stride < len; stride <<= 1) {
            for (unsigned step = stride; step > 0; step >>= 1) {
                for (unsigned k = tid; k < len / 2; k += blockDim.x * blockDim.y) {
                    unsigned a = 2 * step * (k / step);
                    unsigned b = k % step;
                    unsigned u = ((step == stride) ? (a + step - 1 - b) : (a + b));
                    unsigned d = a + b + step;
                    if (d < len && shared_arr[u] > shared_arr[d]) {
                        swap(shared_arr[u], shared_arr[d]);
                    }
                }
                __syncthreads();
            }
        }
    }

// bitonic sort distance by id within thread block
    __device__ void bitonic_sort_by_id(float *shared_arr, unsigned *ids, unsigned len) {
        const unsigned tid = threadIdx.y * blockDim.x + threadIdx.x;
        for (unsigned stride = 1; stride < len; stride <<= 1) {
            for (unsigned step = stride; step > 0; step >>= 1) {
                for (unsigned k = tid; k < len / 2; k += blockDim.x * blockDim.y) {
                    unsigned a = 2 * step * (k / step);
                    unsigned b = k % step;
                    unsigned u = ((step == stride) ? (a + step - 1 - b) : (a + b));
                    unsigned d = a + b + step;
                    if (d < len && ids[u] > ids[d]) {
                        swap(shared_arr[u], shared_arr[d]);
                        swap(ids[u], ids[d]);
                    }
                }
                __syncthreads();
            }
        }
    }
    // bitonic sort by distance within thread block
    __device__ void bitonic_sort_new2(float *shared_arr, unsigned *ids, unsigned *ids2, unsigned len) {
        const unsigned tid = threadIdx.y * blockDim.x + threadIdx.x;
        // if(tid < len / 2){
        for (unsigned stride = 1; stride < len; stride <<= 1) {
            for (unsigned step = stride; step > 0; step >>= 1) {
                for (unsigned k = tid; k < len / 2; k += blockDim.x * blockDim.y) {
                    unsigned a = 2 * step * (k / step);
                    unsigned b = k % step;
                    unsigned u = ((step == stride) ? (a + step - 1 - b) : (a + b));
                    unsigned d = a + b + step;
                    if (d < len && shared_arr[u] > shared_arr[d]) {
                        swap(shared_arr[u], shared_arr[d]);
                        swap(ids[u], ids[d]);
                        swap(ids2[u], ids2[d]);
                    }
                }
                __syncthreads();
            }
        }
        // }
        // __syncthreads();
    }

// Initialize the neighbor lists in graph index using the GPU
    __device__ inline unsigned cinn_nvgpu_uniform_random(unsigned long long seed, unsigned node_num) {
        curandStatePhilox4_32_10_t state;
        int idx = threadIdx.x + threadIdx.y * blockDim.x + blockIdx.x * blockDim.x * blockDim.y;
        curand_init(seed, idx, 1, &state);
        return (unsigned) (((float) node_num) * curand_uniform(&state)) % node_num;
    }

// Initialize the graph index using the GPU
    __global__ void
    initialize_graph(unsigned *__restrict__ graph, unsigned node_num, float *__restrict__ nei_distance,
                     bool *__restrict__ nei_visit, unsigned K) {
        unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
        for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
            graph[bid * K + i] = cinn_nvgpu_uniform_random(clock() * (unsigned long long) bid,
                                                           node_num); // (K = 32 * n, is this assumption correct?)

            nei_distance[bid * K + i] = INF_DIS;
            nei_visit[bid * K + i] = false;
        }
    }

    // gridDim(point_num) blockDim(32) dim%2==0
    __global__ void cal_power(const half *__restrict__ data_half, float *__restrict__ data_power, unsigned dim) {
        auto data2 = reinterpret_cast<const half2 *>(data_half + blockIdx.x * dim);
        half2 val2 = {__float2half(0.0f), __float2half(0.0f)};
        for (int i = threadIdx.x; i < dim / 2; i += blockDim.x) {
            val2 = __hadd2(val2, __hmul2(data2[i], data2[i]));
        }
        float val = __half2float(val2.x) + __half2float(val2.y);
        warp_sum(threadIdx.x, val);
        if (threadIdx.x == 0) {
            data_power[blockIdx.x] = val;
        }
    }

    /*
nn_descent_opt_sample:
Sampling function in a sub-stage of Phase 1 in GNNDescent.
General process:
Distinguish between "new" and "old" neighbors from the neighbors of a node (using the nei-visit flag);
Save them separately in multiple sets of shared memory (or global memory) for subsequent calculations;
Update the reverse_num of these sampled neighbors using atomic operations and write it to the reverse_graph;
New_num_global/old_num_global records the number of new and old neighbor samples for each node.
*/
    __global__ void
    nn_descent_opt_sample(const unsigned *__restrict__ graph, unsigned *reverse_graph, bool *nei_visit,
                          unsigned *reverse_num,
                          unsigned *reverse_num_old, unsigned *new_num_global, unsigned *old_num_global,
                          unsigned *hybrid_list, unsigned K) {
        unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
        __shared__ unsigned new_nn[SAMPLE], old_nn[SAMPLE];

        __shared__ unsigned new_nn_count, old_nn_count;
        if (tid == 0) {
            new_nn_count = 0;
            old_nn_count = 0;
            unsigned pointer = 0;
            while (new_nn_count < SAMPLE && old_nn_count < SAMPLE && pointer < K) {
                if (!nei_visit[bid * K + pointer]) {
                    new_nn[new_nn_count] = graph[bid * K + pointer];
                    nei_visit[bid * K + pointer] = true;
                    new_nn_count++;
                } else {
                    old_nn[old_nn_count] = graph[bid * K + pointer];
                    old_nn_count++;
                }
                pointer++;
            }
            while (old_nn_count < SAMPLE && pointer < K) {
                if (nei_visit[bid * K + pointer]) {
                    old_nn[old_nn_count] = graph[bid * K + pointer];
                    old_nn_count++;
                }
                pointer++;
            }
            while (new_nn_count < SAMPLE && pointer < K) {
                if (!nei_visit[bid * K + pointer]) {
                    new_nn[new_nn_count] = graph[bid * K + pointer];
                    nei_visit[bid * K + pointer] = true;
                    new_nn_count++;
                }
                pointer++;
            }
        }
        __syncthreads();

        for (unsigned i = tid; i < new_nn_count; i += blockDim.x * blockDim.y) {
            unsigned id_tmp = atomicAdd(&reverse_num[new_nn[i]], 1);
            if (id_tmp < SAMPLE) {
                reverse_graph[new_nn[i] * K + id_tmp] = bid;
            }
            // new_list[bid][1 + i] = new_nn[i];
            hybrid_list[bid * (SAMPLE * 4) + i] = new_nn[i];
        }
        for (unsigned i = tid; i < old_nn_count; i += blockDim.x * blockDim.y) {
            unsigned id_tmp = atomicAdd(&reverse_num_old[old_nn[i]], 1);
            if (id_tmp < SAMPLE) {
                // reverse_graph_old[old_nn[i]][id_tmp] = bid;
                reverse_graph[old_nn[i] * K + SAMPLE + id_tmp] = bid;
            }
            // old_list[bid][1 + i] = old_nn[i];
            hybrid_list[bid * (SAMPLE * 4) + 2 * SAMPLE + i] = old_nn[i];
        }
        if (tid == 0) {
            // old_list[bid][0] = old_nn_count;
            // new_list[bid][0] = new_nn_count;
            new_num_global[bid] = new_nn_count;
            old_num_global[bid] = old_nn_count;
            // if(bid == 0) printf("%d %d | ", old_nn_count, new_nn_count);
        }
    }

    /*
nn_descent_opt_reverse_sample:
Sub-stage in Phase 1. For the new and old neighbors sampled in the previous step, perform another merging and deduplication operation in reverse_graph to further expand the candidate set.
General process:
1.Create a backup of new_nn/old_nn first, and then search and deduplicate the corresponding reverse_graph entries.
2.Write it back to new_num_global/old_num_global for subsequent kernel functions.
*/
    __global__ void nn_descent_opt_reverse_sample(unsigned *reverse_graph, unsigned *reverse_num,
                                                  unsigned *reverse_num_old, unsigned *new_num_global,
                                                  unsigned *old_num_global, unsigned *hybrid_list, unsigned K) {
        unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
        __shared__ unsigned new_nn[SAMPLE], old_nn[SAMPLE];

        unsigned new_num = new_num_global[bid];
        for (unsigned i = tid; i < new_num; i += blockDim.x * blockDim.y) {
            new_nn[i] = hybrid_list[bid * (SAMPLE * 4) + i];
        }
        unsigned new_reverse_num = min(reverse_num[bid], SAMPLE);

        // unsigned old_num = old_list[bid][0];
        unsigned old_num = old_num_global[bid];
        for (unsigned i = tid; i < old_num; i += blockDim.x * blockDim.y) {
            // old_nn[i] = old_list[bid][1 + i];
            old_nn[i] = hybrid_list[bid * (SAMPLE * 4) + 2 * SAMPLE + i];
        }
        unsigned old_reverse_num = min(reverse_num_old[bid], SAMPLE);

        __syncthreads();

        for (unsigned i = tid; i < new_reverse_num; i += blockDim.x * blockDim.y) {
            // unsigned val = reverse_graph[bid * K + i];
            unsigned val = reverse_graph[bid * K + i];
            // binary search
            unsigned tmp = new_num, res_id = 0;
            while (tmp > 1) {
                unsigned halfsize = tmp / 2;
                unsigned cand = new_nn[res_id + halfsize];
                res_id += ((cand < val) ? halfsize : 0);
                tmp -= halfsize;
            }
            res_id += (new_nn[res_id] < val);
            if (res_id < new_num && new_nn[res_id] == val) {
                reverse_graph[bid * K + i] = 0xFFFFFFFF;
                // hybrid_list[bid][2 * SAMPLE + i] = 0xFFFFFFFF;
            } else {
                // unsigned id_tmp = atomicAdd(&new_list[bid][0], 1);
                unsigned id_tmp = atomicAdd(&new_num_global[bid], 1);
                // if(bid == 0) printf("%d %d %d\n", id_tmp, tid, val);
                // new_list[bid][1 + id_tmp] = val;
                hybrid_list[bid * (SAMPLE * 4) + id_tmp] = val;
                // reverse_graph[bid * RESERVENUM + 1 + id_tmp] = val;
                // if(val == 0xFFFFFFFF){
                //     printf("A\n");
                // }
            }
        }
        for (unsigned i = tid; i < old_reverse_num; i += blockDim.x * blockDim.y) {
            // unsigned val = reverse_graph_old[bid][i];
            unsigned val = reverse_graph[bid * K + SAMPLE + i];
            // binary search
            unsigned tmp = old_num, res_id = 0;
            while (tmp > 1) {
                unsigned halfsize = tmp / 2;
                unsigned cand = old_nn[res_id + halfsize];
                res_id += ((cand < val) ? halfsize : 0);
                tmp -= halfsize;
            }
            res_id += (old_nn[res_id] < val);
            if (res_id < old_num && old_nn[res_id] == val) {
                // reverse_graph_old[bid][i] = 0xFFFFFFFF;
                reverse_graph[bid * K + SAMPLE + i] = 0xFFFFFFFF;
            } else {
                // unsigned id_tmp = atomicAdd(&old_list[bid][0], 1);
                unsigned id_tmp = atomicAdd(&old_num_global[bid], 1);
                // old_list[bid][1 + id_tmp] = val;
                hybrid_list[bid * (SAMPLE * 4) + 2 * SAMPLE + id_tmp] = val;
            }
        }
    }

    /*
nn_descent_opt_cal:
In Phase 1 of GNNDescent, the part that calculates the distance between new and old neighbor pairs is typically accelerated by matrix multiplication using Tensor Core (wmma) (converting Euclidean distance into inner product correlation operation to reduce computational complexity).
General process:
1. Load the vector data of new_nn and old_nn into shared memory;
2. Make full use of wmma:: fragments to perform block matrix multiplication, and convert the computed dist (a, b)=||a|| ^ 2 + ||b|| ^ 2 - 2 · a · b into data block multiplication;
3. After processing is completed, write the calculated partial shortest distance back to reverse-distance using shfl_sync and atomicAdd, and modify the relevant entries in reverse_graph.
*/
    __global__ void
    nn_descent_opt_cal(unsigned *reverse_graph, const half *__restrict__ data, const float *__restrict__ data_power,
                       float *reverse_distance, unsigned *reverse_num, unsigned *new_num_global,
                       unsigned *old_num_global, const unsigned *__restrict__ hybrid_list, unsigned dim) {
        unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x, warp_id_x =
                threadIdx.y / 4, warp_id_y = threadIdx.y % 4;
        __shared__ unsigned new_nn[SAMPLE * 2], old_nn[2 * SAMPLE];
        __shared__ half new_data[SAMPLE * 2 * SS], old_data[SAMPLE * 2 * SS];

//        for (unsigned i = tid; i < SAMPLE * 2 * SS; i += blockDim.x * blockDim.y) {
//            new_data[i] = 0.0;
//            old_data[i] = 0.0;
//        }

        // unsigned new_num = new_list[bid][0];
        unsigned new_num = new_num_global[bid];
        for (unsigned i = tid; i < SAMPLE * 2; i += blockDim.x * blockDim.y) {
            // if(i < new_num) new_nn[i] = new_list[bid][1 + i];
            if (i < new_num) new_nn[i] = hybrid_list[bid * (SAMPLE * 4) + i];
            else new_nn[i] = 0;
        }
        // unsigned old_num = old_list[bid][0];
        unsigned old_num = old_num_global[bid];
        for (unsigned i = tid; i < SAMPLE * 2; i += blockDim.x * blockDim.y) {
            // if(i < old_num) old_nn[i] = old_list[bid][1 + i];
            if (i < old_num) old_nn[i] = hybrid_list[bid * (SAMPLE * 4) + 2 * SAMPLE + i];
            else old_nn[i] = 0;
        }
        // if(it == 1 && bid == 0 && tid == 0){
        //     printf("A\n");
        // }
        __syncthreads();

        // calculate distance using Tensor cores
        wmma::fragment<wmma::matrix_a, BLK_H, BLK_H, BLK_W, half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, BLK_H, BLK_H, BLK_W, half, wmma::col_major> b_frag;
        wmma::fragment<wmma::accumulator, BLK_H, BLK_H, BLK_W, float> acc_frag;
        wmma::fill_fragment(acc_frag, 0.0f);
        __syncthreads();
        if (old_num > 0) {
            for (unsigned k = 0; k < (dim + SS - 1) / (SS); k++) {
                for (unsigned j = threadIdx.y; j < SAMPLE * 2; j += blockDim.y) {
                    if (j < new_num) {
                        for (unsigned i = 0; i < (SS) / 32; i++) {
                            new_data[j * SS + laneid + i * 32] = ((laneid + i * 32 + k * SS) < dim ? data[
                                    new_nn[j] * dim + laneid + i * 32 + k * SS] : __float2half(0));
                        }
                    }
                }
                // __syncthreads();
                for (unsigned j = threadIdx.y; j < SAMPLE * 2; j += blockDim.y) {
                    if (j < old_num) {
                        for (unsigned i = 0; i < (SS) / 32; i++) {
                            old_data[j * SS + laneid + i * 32] = ((laneid + i * 32 + k * SS) < dim ? data[
                                    old_nn[j] * dim + laneid + i * 32 + k * SS] : __float2half(0));
                        }
                    }
                }
                __syncthreads();
#pragma unroll
                for (unsigned j = 0; j < (SS) / BLK_W; j++) {
                    wmma::load_matrix_sync(a_frag, new_data + warp_id_x * SS * BLK_H + j * BLK_W, SS);
                    wmma::load_matrix_sync(b_frag, old_data + warp_id_y * SS * BLK_H + j * BLK_W, SS);
                    wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                    __syncthreads();
                }
                __syncthreads();
            }
            __syncthreads();
//#pragma unroll
//            for (unsigned i = 0; i < acc_frag.num_elements; i++) {
//                if (acc_frag.x[i] < 0.01f) acc_frag.x[i] = -INF_DIS;
//            }
            acc_frag.x[0] = data_power[new_nn[warp_id_x * BLK_H + laneid / 4]] +
                            data_power[old_nn[warp_id_y * BLK_W + (laneid % 4) * 2]] - 2 * acc_frag.x[0];
            acc_frag.x[1] = data_power[new_nn[warp_id_x * BLK_H + laneid / 4]] +
                            data_power[old_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 1]] - 2 * acc_frag.x[1];
            acc_frag.x[2] = data_power[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]] +
                            data_power[old_nn[warp_id_y * BLK_W + (laneid % 4) * 2]] - 2 * acc_frag.x[2];
            acc_frag.x[3] = data_power[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]] +
                            data_power[old_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 1]] - 2 * acc_frag.x[3];
            acc_frag.x[4] = data_power[new_nn[warp_id_x * BLK_H + laneid / 4]] +
                            data_power[old_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 8]] - 2 * acc_frag.x[4];
            acc_frag.x[5] = data_power[new_nn[warp_id_x * BLK_H + laneid / 4]] +
                            data_power[old_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 9]] - 2 * acc_frag.x[5];
            acc_frag.x[6] = data_power[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]] +
                            data_power[old_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 8]] - 2 * acc_frag.x[6];
            acc_frag.x[7] = data_power[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]] +
                            data_power[old_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 9]] - 2 * acc_frag.x[7];
//#pragma unroll
//            for (unsigned i = 0; i < acc_frag.num_elements; i++) {
//                if (acc_frag.x[i] < 0.01f) acc_frag.x[i] = INF_DIS;
//            }
            unsigned min_ele_id1, min_ele_id2;
            float min_ele_val1, min_ele_val2;

            // find the local nearest candidates
            min_ele_id1 = (acc_frag.x[0] < acc_frag.x[1] ? old_nn[warp_id_y * BLK_W + (laneid % 4) * 2] : old_nn[
                    warp_id_y * BLK_W + (laneid % 4) * 2 + 1]);
            min_ele_val1 = min(acc_frag.x[0], acc_frag.x[1]);
            min_ele_id1 = (min_ele_val1 < acc_frag.x[4] ? min_ele_id1 : old_nn[warp_id_y * BLK_W + (laneid % 4) * 2 +
                                                                               8]);
            min_ele_val1 = min(min_ele_val1, acc_frag.x[4]);
            min_ele_id1 = (min_ele_val1 < acc_frag.x[5] ? min_ele_id1 : old_nn[warp_id_y * BLK_W + (laneid % 4) * 2 +
                                                                               9]);
            min_ele_val1 = min(min_ele_val1, acc_frag.x[5]);

            min_ele_id2 = (acc_frag.x[2] < acc_frag.x[3] ? old_nn[warp_id_y * BLK_W + (laneid % 4) * 2] : old_nn[
                    warp_id_y * BLK_W + (laneid % 4) * 2 + 1]);
            min_ele_val2 = min(acc_frag.x[2], acc_frag.x[3]);
            min_ele_id2 = (min_ele_val2 < acc_frag.x[6] ? min_ele_id2 : old_nn[warp_id_y * BLK_W + (laneid % 4) * 2 +
                                                                               8]);
            min_ele_val2 = min(min_ele_val2, acc_frag.x[6]);
            min_ele_id2 = (min_ele_val2 < acc_frag.x[7] ? min_ele_id2 : old_nn[warp_id_y * BLK_W + (laneid % 4) * 2 +
                                                                               9]);
            min_ele_val2 = min(min_ele_val2, acc_frag.x[7]);

            float tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val1, 2);
            unsigned tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id1, 2);
            min_ele_id1 = (min_ele_val1 < tmp_val1 ? min_ele_id1 : tmp_id1);
            min_ele_val1 = min(min_ele_val1, tmp_val1);
            tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val1, 1);
            tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id1, 1);
            min_ele_id1 = (min_ele_val1 < tmp_val1 ? min_ele_id1 : tmp_id1);
            min_ele_val1 = min(min_ele_val1, tmp_val1);

            tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val2, 2);
            tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id2, 2);
            min_ele_id2 = (min_ele_val2 < tmp_val1 ? min_ele_id2 : tmp_id1);
            min_ele_val2 = min(min_ele_val2, tmp_val1);
            tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val2, 1);
            tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id2, 1);
            min_ele_id2 = (min_ele_val2 < tmp_val1 ? min_ele_id2 : tmp_id1);
            min_ele_val2 = min(min_ele_val2, tmp_val1);
            if (laneid % 4 == 0) {
                unsigned id_tmp;
                if (warp_id_x * BLK_H + laneid / 4 < new_num && min_ele_val1 < INF_DIS) {
                    id_tmp = atomicAdd(&reverse_num[new_nn[warp_id_x * BLK_H + laneid / 4]], 1);
                    if (id_tmp < RESERVENUM) {
                        reverse_graph[new_nn[warp_id_x * BLK_H + laneid / 4] * RESERVENUM + id_tmp] = min_ele_id1;
                        reverse_distance[new_nn[warp_id_x * BLK_H + laneid / 4] * RESERVENUM + id_tmp] = min_ele_val1;
                    }
                }
                if (warp_id_x * BLK_H + laneid / 4 + 8 < new_num && min_ele_val2 < INF_DIS) {
                    id_tmp = atomicAdd(&reverse_num[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]], 1);
                    if (id_tmp < RESERVENUM) {
                        reverse_graph[new_nn[warp_id_x * BLK_H + laneid / 4 + 8] * RESERVENUM + id_tmp] = min_ele_id2;
                        reverse_distance[new_nn[warp_id_x * BLK_H + laneid / 4 + 8] * RESERVENUM +
                                         id_tmp] = min_ele_val2;
                    }
                    // else{
                    //     if(min_ele_val2 < g_tmp_res_dis[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]][id_tmp % RESERVENUM]){
                    //         g_tmp_res[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]][id_tmp % RESERVENUM] = min_ele_id2;
                    //         g_tmp_res_dis[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]][id_tmp % RESERVENUM] = min_ele_val2;
                    //     }
                    // }
                }
            }
            __syncthreads();
            min_ele_id1 = (acc_frag.x[0] < acc_frag.x[2] ? new_nn[warp_id_x * BLK_H + laneid / 4] : new_nn[
                    warp_id_x * BLK_H + laneid / 4 + 8]);
            min_ele_val1 = min(acc_frag.x[0], acc_frag.x[2]);

            min_ele_id2 = (acc_frag.x[1] < acc_frag.x[3] ? new_nn[warp_id_x * BLK_H + laneid / 4] : new_nn[
                    warp_id_x * BLK_H + laneid / 4 + 8]);
            min_ele_val2 = min(acc_frag.x[1], acc_frag.x[3]);
#pragma unroll
            for (unsigned i = 0; i < 7; i++) {
                tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val1, 4);
                tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id1, 4);
                min_ele_id1 = (min_ele_val1 < tmp_val1 ? min_ele_id1 : tmp_id1);
                min_ele_val1 = min(min_ele_val1, tmp_val1);
            }
#pragma unroll
            for (unsigned i = 0; i < 7; i++) {
                tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val2, 4);
                tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id2, 4);
                min_ele_id2 = (min_ele_val2 < tmp_val1 ? min_ele_id2 : tmp_id1);
                min_ele_val2 = min(min_ele_val2, tmp_val1);
            }
            if (laneid / 4 == 0) {
                unsigned id_tmp;
                if (warp_id_y * BLK_H + (laneid % 4) * 2 < old_num && min_ele_val1 < INF_DIS) {
                    id_tmp = atomicAdd(&reverse_num[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2]], 1);
                    if (id_tmp < RESERVENUM) {
                        reverse_graph[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2] * RESERVENUM + id_tmp] = min_ele_id1;
                        reverse_distance[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2] * RESERVENUM +
                                         id_tmp] = min_ele_val1;
                    }
                    // else{
                    //     if(min_ele_val1 < g_tmp_res_dis[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2]][id_tmp % RESERVENUM]){
                    //         g_tmp_res[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2]][id_tmp % RESERVENUM] = min_ele_id1;
                    //         g_tmp_res_dis[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2]][id_tmp % RESERVENUM] = min_ele_val1;
                    //     }
                    // }
                }
                if (warp_id_y * BLK_H + (laneid % 4) * 2 + 1 < old_num && min_ele_val2 < INF_DIS) {
                    id_tmp = atomicAdd(&reverse_num[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 1]], 1);
                    if (id_tmp < RESERVENUM) {
                        reverse_graph[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 1] * RESERVENUM +
                                      id_tmp] = min_ele_id2;
                        reverse_distance[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 1] * RESERVENUM +
                                         id_tmp] = min_ele_val2;
                    }
                    // else{
                    //     if(min_ele_val2 < g_tmp_res_dis[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 1]][id_tmp % RESERVENUM]){
                    //         g_tmp_res[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 1]][id_tmp % RESERVENUM] = min_ele_id2;
                    //         g_tmp_res_dis[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 1]][id_tmp % RESERVENUM] = min_ele_val2;
                    //     }
                    // }
                }
            }

            min_ele_id1 = (acc_frag.x[4] < acc_frag.x[6] ? new_nn[warp_id_x * BLK_H + laneid / 4] : new_nn[
                    warp_id_x * BLK_H + laneid / 4 + 8]);
            min_ele_val1 = min(acc_frag.x[4], acc_frag.x[6]);

            min_ele_id2 = (acc_frag.x[5] < acc_frag.x[7] ? new_nn[warp_id_x * BLK_H + laneid / 4] : new_nn[
                    warp_id_x * BLK_H + laneid / 4 + 8]);
            min_ele_val2 = min(acc_frag.x[5], acc_frag.x[7]);

#pragma unroll
            for (unsigned i = 0; i < 7; i++) {
                tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val1, 4);
                tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id1, 4);
                min_ele_id1 = (min_ele_val1 < tmp_val1 ? min_ele_id1 : tmp_id1);
                min_ele_val1 = min(min_ele_val1, tmp_val1);
            }
#pragma unroll
            for (unsigned i = 0; i < 7; i++) {
                tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val2, 4);
                tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id2, 4);
                min_ele_id2 = (min_ele_val2 < tmp_val1 ? min_ele_id2 : tmp_id1);
                min_ele_val2 = min(min_ele_val2, tmp_val1);
            }
            if (laneid / 4 == 0) {
                unsigned id_tmp;
                if (warp_id_y * BLK_H + (laneid % 4) * 2 + 8 < old_num && min_ele_val1 < INF_DIS) {
                    id_tmp = atomicAdd(&reverse_num[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 8]], 1);
                    if (id_tmp < RESERVENUM) {
                        reverse_graph[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 8] * RESERVENUM +
                                      id_tmp] = min_ele_id1;
                        reverse_distance[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 8] * RESERVENUM +
                                         id_tmp] = min_ele_val1;
                    }
                    // else{
                    //     if(min_ele_val1 < g_tmp_res_dis[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 8]][id_tmp % RESERVENUM]){
                    //         g_tmp_res[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 8]][id_tmp % RESERVENUM] = min_ele_id1;
                    //         g_tmp_res_dis[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 8]][id_tmp % RESERVENUM] = min_ele_val1;
                    //     }
                    // }
                }

                if (warp_id_y * BLK_H + (laneid % 4) * 2 + 9 < old_num && min_ele_val2 < INF_DIS) {
                    id_tmp = atomicAdd(&reverse_num[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 9]], 1);
                    if (id_tmp < RESERVENUM) {
                        reverse_graph[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 9] * RESERVENUM +
                                      id_tmp] = min_ele_id2;
                        reverse_distance[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 9] * RESERVENUM +
                                         id_tmp] = min_ele_val2;
                    }
                    // else{
                    //     if(min_ele_val2 < g_tmp_res_dis[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 9]][id_tmp % RESERVENUM]){
                    //         g_tmp_res[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 9]][id_tmp % RESERVENUM] = min_ele_id2;
                    //         g_tmp_res_dis[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 9]][id_tmp % RESERVENUM] = min_ele_val2;
                    //     }
                    // }
                }
            }
        }
        __syncthreads();
        for (unsigned i = tid; i < SAMPLE * 2 * SS; i += blockDim.x * blockDim.y) {
            new_data[i] = 0.0;
        }
        __syncthreads();

        wmma::fill_fragment(acc_frag, 0.0);
        for (unsigned k = 0; k < (dim + SS - 1) / (SS); k++) {
            for (unsigned j = threadIdx.y; j < SAMPLE * 2; j += blockDim.y) {
                if (j < new_num) {
#pragma unroll
                    for (unsigned i = 0; i < (SS) / 32; i++) {
                        new_data[j * SS + laneid + i * 32] = ((laneid + i * 32 + k * SS) < dim ? data[new_nn[j] * dim +
                                                                                                      laneid + i * 32 +
                                                                                                      k * SS]
                                                                                               : __float2half(0));
                        // if(j * DIM + laneid + i * 32 > SAMPLE * 2 * SAMPLE * 2) printf("A");
                        // if(new_nn[j] * DIM + laneid + i * 32 + k * SAMPLE * 2 > 1000000 * DIM) printf("B");
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (unsigned j = 0; j < (SS) / BLK_W; j++) {
                wmma::load_matrix_sync(a_frag, new_data + warp_id_x * SS * BLK_H + j * BLK_W, SS);
                wmma::load_matrix_sync(b_frag, new_data + warp_id_y * SS * BLK_H + j * BLK_W, SS);
                wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                __syncthreads();
            }
            __syncthreads();
        }
        __syncthreads();
        if (warp_id_x <= warp_id_y) {
            // if(bid == 0 && warp_id_x == 0) printf("AA %f %f %f %f\n", acc_frag.x[0], acc_frag.x[1], acc_frag.x[2], acc_frag.x[3]);
//            for (unsigned i = 0; i < acc_frag.num_elements; i++) {
//                if (acc_frag.x[i] < 0.01f) {
//                    acc_frag.x[i] = -INF_DIS;
//                }
//            }
            acc_frag.x[0] = data_power[new_nn[warp_id_x * BLK_H + laneid / 4]] +
                            data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2]] - 2 * acc_frag.x[0];
            acc_frag.x[1] = data_power[new_nn[warp_id_x * BLK_H + laneid / 4]] +
                            data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 1]] - 2 * acc_frag.x[1];
            acc_frag.x[2] = data_power[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]] +
                            data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2]] - 2 * acc_frag.x[2];
            acc_frag.x[3] = data_power[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]] +
                            data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 1]] - 2 * acc_frag.x[3];
            acc_frag.x[4] = data_power[new_nn[warp_id_x * BLK_H + laneid / 4]] +
                            data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 8]] - 2 * acc_frag.x[4];
            acc_frag.x[5] = data_power[new_nn[warp_id_x * BLK_H + laneid / 4]] +
                            data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 9]] - 2 * acc_frag.x[5];
            acc_frag.x[6] = data_power[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]] +
                            data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 8]] - 2 * acc_frag.x[6];
            acc_frag.x[7] = data_power[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]] +
                            data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 9]] - 2 * acc_frag.x[7];

//            for (unsigned i = 0; i < acc_frag.num_elements; i++) {
//                if (acc_frag.x[i] < 0.01f) acc_frag.x[i] = INF_DIS;
//            }
            unsigned min_ele_id1, min_ele_id2;
            float min_ele_val1, min_ele_val2;

            min_ele_id1 = (acc_frag.x[0] < acc_frag.x[1] ? new_nn[warp_id_y * BLK_W + (laneid % 4) * 2] : new_nn[
                    warp_id_y * BLK_W + (laneid % 4) * 2 + 1]);
            min_ele_val1 = min(acc_frag.x[0], acc_frag.x[1]);
            min_ele_id1 = (min_ele_val1 < acc_frag.x[4] ? min_ele_id1 : new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 +
                                                                               8]);
            min_ele_val1 = min(min_ele_val1, acc_frag.x[4]);
            min_ele_id1 = (min_ele_val1 < acc_frag.x[5] ? min_ele_id1 : new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 +
                                                                               9]);
            min_ele_val1 = min(min_ele_val1, acc_frag.x[5]);
            min_ele_id2 = (acc_frag.x[2] < acc_frag.x[3] ? new_nn[warp_id_y * BLK_W + (laneid % 4) * 2] : new_nn[
                    warp_id_y * BLK_W + (laneid % 4) * 2 + 1]);
            min_ele_val2 = min(acc_frag.x[2], acc_frag.x[3]);
            min_ele_id2 = (min_ele_val2 < acc_frag.x[6] ? min_ele_id2 : new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 +
                                                                               8]);
            min_ele_val2 = min(min_ele_val2, acc_frag.x[6]);
            min_ele_id2 = (min_ele_val2 < acc_frag.x[7] ? min_ele_id2 : new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 +
                                                                               9]);
            min_ele_val2 = min(min_ele_val2, acc_frag.x[7]);

            float tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val1, 2);
            unsigned tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id1, 2);
            min_ele_id1 = (min_ele_val1 < tmp_val1 ? min_ele_id1 : tmp_id1);
            min_ele_val1 = min(min_ele_val1, tmp_val1);
            tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val1, 1);
            tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id1, 1);
            min_ele_id1 = (min_ele_val1 < tmp_val1 ? min_ele_id1 : tmp_id1);
            min_ele_val1 = min(min_ele_val1, tmp_val1);

            tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val2, 2);
            tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id2, 2);
            min_ele_id2 = (min_ele_val2 < tmp_val1 ? min_ele_id2 : tmp_id1);
            min_ele_val2 = min(min_ele_val2, tmp_val1);
            tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val2, 1);
            tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id2, 1);
            min_ele_id2 = (min_ele_val2 < tmp_val1 ? min_ele_id2 : tmp_id1);
            min_ele_val2 = min(min_ele_val2, tmp_val1);

            if (laneid % 4 == 0) {
                unsigned id_tmp;
                if (warp_id_x * BLK_H + laneid / 4 < new_num) {
                    id_tmp = atomicAdd(&reverse_num[new_nn[warp_id_x * BLK_H + laneid / 4]], 1);
                    if (id_tmp < RESERVENUM) {
                        reverse_graph[new_nn[warp_id_x * BLK_H + laneid / 4] * RESERVENUM + id_tmp] = min_ele_id1;
                        reverse_distance[new_nn[warp_id_x * BLK_H + laneid / 4] * RESERVENUM + id_tmp] = min_ele_val1;
                    }
                    // else{
                    //     if(min_ele_val1 < g_tmp_res_dis[new_nn[warp_id_x * BLK_H + laneid / 4]][id_tmp % RESERVENUM]){
                    //         g_tmp_res[new_nn[warp_id_x * BLK_H + laneid / 4]][id_tmp % RESERVENUM] = min_ele_id1;
                    //         g_tmp_res_dis[new_nn[warp_id_x * BLK_H + laneid / 4]][id_tmp % RESERVENUM] = min_ele_val1;
                    //     }
                    // }
                }

                if (warp_id_x * BLK_H + laneid / 4 + 8 < new_num) {
                    id_tmp = atomicAdd(&reverse_num[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]], 1);
                    if (id_tmp < RESERVENUM) {
                        reverse_graph[new_nn[warp_id_x * BLK_H + laneid / 4 + 8] * RESERVENUM + id_tmp] = min_ele_id2;
                        reverse_distance[new_nn[warp_id_x * BLK_H + laneid / 4 + 8] * RESERVENUM +
                                         id_tmp] = min_ele_val2;
                    }
                    // else{
                    //     if(min_ele_val2 < g_tmp_res_dis[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]][id_tmp % RESERVENUM]){
                    //         g_tmp_res[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]][id_tmp % RESERVENUM] = min_ele_id2;
                    //         g_tmp_res_dis[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]][id_tmp % RESERVENUM] = min_ele_val2;
                    //     }
                    // }
                }

            }
        }
    }

    /*
nn_descent_opt_merge
The candidate generated after one update in Phase 1 of GNNDescent (reverse_graph/reverse-distance) is then merged with the current neighbors to obtain new adjacent lists.
General process:
1. Filter neighbors have no potential to be updated in shared memory based on min_ele (the maximum distance among the current k-NN neighbors);
2. Use Bitonic sorting and binary search to remove duplicates and insert them into the neighbor list of the graph;
3. Perform a unified reordering and write back of the newly merged data.
*/
    __global__ void
    nn_descent_opt_merge(unsigned *graph, const unsigned *__restrict__ reverse_graph, float *nei_distance,
                         const float *__restrict__ reverse_distance, bool *nei_visit,
                         const unsigned *__restrict__ reverse_num, unsigned K) {
        unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
        __shared__ unsigned new_list_shared[RESERVENUM], new_list2[RESERVENUM], nei_list_shared[MAX_K];
        __shared__ float new_dist_shared[RESERVENUM], nei_dist_shared[MAX_K];
        __shared__ bool nei_visit_shared[MAX_K];
        float min_ele = nei_distance[bid * K + K - 1];
        __shared__ unsigned dup_num;
        if (tid == 0) dup_num = 0;
        __syncthreads();
        unsigned new_num = min(RESERVENUM, reverse_num[bid]);
        for (unsigned i = tid; i < new_num; i += blockDim.x * blockDim.y) {
            if (reverse_distance[bid * RESERVENUM + i] < min_ele) {
                unsigned id_tmp = atomicAdd(&dup_num, 1);
                new_list_shared[id_tmp] = reverse_graph[bid * RESERVENUM + i];
                new_dist_shared[id_tmp] = reverse_distance[bid * RESERVENUM + i];
            }
        }

        for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
            nei_visit_shared[i] = nei_visit[bid * K + i];
            nei_dist_shared[i] = nei_distance[bid * K + i];
            nei_list_shared[i] = graph[bid * K + i];
        }

        for (unsigned i = tid; i < RESERVENUM; i += blockDim.x * blockDim.y) {
            new_list2[i] = 0;
        }

        __syncthreads();
        bitonic_sort_by_id(new_dist_shared, new_list_shared, dup_num);
        for (unsigned i = tid + 1; i < dup_num; i += blockDim.x * blockDim.y) {
            if (new_list_shared[i] == new_list_shared[i - 1] || new_list_shared[i] == bid) {
                new_list2[i] = K;
                new_dist_shared[i] = INF_DIS;
            }
        }
        if (tid == 0 && new_list_shared[0] == bid) {
            new_list2[0] = K;
            new_dist_shared[0] = INF_DIS;
        }
        __syncthreads();

        // if(bid == 0 && tid == 0) printf("Dup: %d %d\n", dup_num, it);

        for (unsigned i = tid; i < dup_num; i += blockDim.x * blockDim.y) {
            if (new_list2[i] == K) {
                continue;
            }
            float val = new_dist_shared[i];
            // binary search
            unsigned tmp = K, res_id = 0;
            while (tmp > 1) {
                unsigned halfsize = tmp / 2;
                float cand = nei_dist_shared[res_id + halfsize];
                res_id += ((cand < val) ? halfsize : 0);
                tmp -= halfsize;
            }
            res_id += (nei_dist_shared[res_id] < val);
            unsigned tmp_count = 0;
            while (res_id + tmp_count < K && nei_dist_shared[res_id + tmp_count] == new_dist_shared[i]) {
                if (nei_list_shared[res_id + tmp_count] == new_list_shared[i]) {
                    new_dist_shared[i] = INF_DIS;
                    res_id = K;
                    break;
                }
                tmp_count++;
            }
            new_list2[i] = res_id;
        }
        __syncthreads();


        bitonic_sort_new2(new_dist_shared, new_list_shared, new_list2, dup_num);

        // merge
        if (dup_num > 0) {
            for (unsigned i = threadIdx.y; i < (K + dup_num + blockDim.x - 1) / blockDim.x; i += blockDim.y) {
                unsigned res_id = 0, id_reg;
                bool visit_reg = false;
                float val;
                if (i < K / blockDim.x) {
                    val = nei_dist_shared[laneid + i * blockDim.x];
                    id_reg = nei_list_shared[laneid + i * blockDim.x];
                    visit_reg = nei_visit_shared[laneid + i * blockDim.x];
                    unsigned tmp = dup_num;
                    while (tmp > 1) {
                        unsigned halfsize = tmp / 2;
                        float cand = new_dist_shared[res_id + halfsize];
                        res_id += ((cand <= val) ? halfsize : 0);
                        tmp -= halfsize;
                    }
                    res_id += (new_dist_shared[res_id] <= val);
                    res_id += (laneid + i * blockDim.x);
                } else {
                    if (laneid + i * blockDim.x - K < dup_num) {
                        val = new_dist_shared[laneid + i * blockDim.x - K];
                        id_reg = new_list_shared[laneid + i * blockDim.x - K];
                        res_id = (new_list2[laneid + i * blockDim.x - K] + laneid + i * blockDim.x - K);
                    } else {
                        res_id = K;
                    }
                }
                __syncthreads();
                if (res_id < K) {
                    nei_distance[bid * K + res_id] = val;
                    graph[bid * K + res_id] = id_reg;
                    nei_visit[bid * K + res_id] = visit_reg;
                }
            }
        }
    }

    // calculate the reverse graph based on the graph
    __global__ void do_reverse_graph(const unsigned *graph_dev, unsigned *reverse_graph_dev, const float *nei_distance,
                                     float *reverse_distance, unsigned *reverse_num, unsigned K) {
        unsigned bid = blockIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
        for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
            unsigned to_add = graph_dev[bid * K + i];
            unsigned tmp_id = atomicAdd(&reverse_num[to_add], 1);
            if (tmp_id < K) {
                reverse_graph_dev[to_add * K + tmp_id] = bid;
                reverse_distance[to_add * RESERVENUM + tmp_id] = nei_distance[bid * K + i];
            }
        }
    }

    __global__ void
    reset_visit_reversenum(unsigned *reverse_graph, bool *nei_visit, unsigned *reverse_num, unsigned K) {
        unsigned bid = blockIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
        for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
            nei_visit[bid * K + i] = false;
            if (reverse_graph[bid * K + i] > gridDim.x) reverse_graph[bid * K + i] = 0;
        }
        if (tid == 0) reverse_num[bid] = 0;
    }

    /*
sample_kernel6:
Phase 2 of GNNDescent, where each node is individually applied
The main processes are as follows:
1. Select several neighbors for iterative computation from the graph/reverse_graph and remove duplicates.
2. Merge the original neighbor list and the sample neighbor list into shared memory, and perform deduplication and sorting via bitonic_sort_id_new2.
3. For nodes requiring distance calculation, compute the distance between two points as needed.
4. After updating the distances, merge them into the current neighbor list through binary insertion and other methods, and make corresponding updates in the reverse_graph.
5. Finally, obtain the updated neighbor graph.
*/
    __global__ void
    sample_kernel6(unsigned *graph, unsigned *reverse_graph, const half *__restrict__ values, float *nei_distance,
                   float *reverse_distance, bool *nei_visit, unsigned *reverse_num, unsigned DIM, unsigned K) {
        unsigned tmp_it = threadIdx.y / 4;
        unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
        __shared__ unsigned fetch_ids[4];
        __shared__ int lock;
        __shared__ unsigned new_list_shared[MAX_P], nei_list_shared[MAX_K], new_list2[MAX_P];
        __shared__ float new_dist_shared[MAX_P], nei_dist_shared[MAX_K], new_dist2[MAX_P];
        __shared__ bool nei_visit_shared[MAX_K];
        __shared__ half4 tmp_val_sha[MAX_DIM / 4];
        if (tid == 0) lock = 1;
        __syncthreads();
        // sample new candidates
        if (threadIdx.y % 4 == 0 && laneid == 0) {
            while (atomicExch(&lock, 0) == 0);
            while (nei_visit[bid * K + tmp_it] && tmp_it < K) {
                tmp_it++;
            }
            nei_visit[bid * K + tmp_it] = true;
            lock = 1;
            fetch_ids[threadIdx.y / 4] = tmp_it % K;
        }
        __syncthreads();
        tmp_it = fetch_ids[threadIdx.y / 4];

        unsigned samp_id = graph[bid * K + tmp_it];
        if (threadIdx.y % 4 < 2) {
            new_list_shared[tid] = graph[samp_id * K + laneid + (threadIdx.y % 4) * 32];
            // if(new_list_shared[tid] == 0xFFFFFFFF) printf("A");
        } else {
            new_list_shared[tid] = reverse_graph[samp_id * K + cinn_nvgpu_uniform_random(clock(), K)];
            // if(new_list_shared[tid] == 0xFFFFFFFF) printf("B");
        }

        // sort (and remove duplicates)

        for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
            new_list2[i] = graph[bid * K + i];
        }
        __syncthreads();
        // remove duplicate candidates
        bitonic_sort_id_new2(new_list_shared, MAX_P);
        bitonic_sort_id_new2(new_list2, K);

        for (unsigned i = tid + 1; i < MAX_P; i += blockDim.x * blockDim.y) {
            new_dist_shared[i] = (new_list_shared[i] == new_list_shared[i - 1] ? INF_DIS : (new_list_shared[i] == bid
                                                                                            ? INF_DIS : 0));
        }
        // __syncthreads();
        if (tid == 0) {
//            if (new_list_shared[0] != bid) {
//                new_dist_shared[0] =0;
//            } else {
//                new_dist_shared[0] = INF_DIS;
//            }
            new_dist_shared[0] = (new_list_shared[0] != bid) ? 0 : INF_DIS;
        }
        __syncthreads();
        for (unsigned i = tid; i < MAX_P; i += blockDim.x * blockDim.y) {
            if (new_dist_shared[i] > 1.0f) continue;
            unsigned tmp = K, res_id = 0;
            unsigned val = new_list_shared[i];
            while (tmp > 1) {
                unsigned halfsize = tmp / 2;
                unsigned cand = new_list2[res_id + halfsize];
                res_id += ((cand < val) ? halfsize : 0);
                tmp -= halfsize;
            }
            res_id += (new_list2[res_id] < val);
            unsigned tmp_count = 0;
            if (res_id < K && new_list2[res_id] == new_list_shared[i]) {
                new_dist_shared[i] = INF_DIS;
            }
        }
        __syncthreads();

        // calculate distances
        for (unsigned i = tid; i < (DIM / 4); i += blockDim.x * blockDim.y) {
            tmp_val_sha[i] = Load(&values[bid * DIM + 4 * i]);
        }
        __syncthreads();
#pragma unroll 8
        for (unsigned i = threadIdx.y; i < MAX_P; i += blockDim.y) {
            if (new_dist_shared[i] < 1.0) {
                half2 val_res;
                val_res.x = 0.0;
                val_res.y = 0.0;

                // if(laneid < 24){
                //     half4 val2 = Load(&values[new_list_shared[i] * DIM + laneid * 4]);

                //     val_res = __hmul2(__hsub2(val1.x, val2.x), __hsub2(val1.x, val2.x));
                //     val_res = __hfma2(__hsub2(val1.y, val2.y), __hsub2(val1.y, val2.y), val_res);
                // }
                for (unsigned j = laneid; j < (DIM / 4); j += blockDim.x) {
                    half4 val2 = Load(&values[new_list_shared[i] * DIM + j * 4]);
                    val2.x = __hsub2(tmp_val_sha[j].x, val2.x);
                    val_res = __hfma2(val2.x, val2.x, val_res);
                    val2.y = __hsub2(tmp_val_sha[j].y, val2.y);
                    val_res = __hfma2(val2.y, val2.y, val_res);
                }
                float val_f = __half2float(val_res.x) + __half2float(val_res.y);
#pragma unroll
                for (int lane_mask = 16; lane_mask > 0; lane_mask /= 2) {
                    val_f += __shfl_down_sync(0xffff'ffff, val_f, lane_mask, 32);
                }
                if (laneid == 0) {
                    new_dist_shared[i] = val_f;
                }
            }
        }
        __syncthreads();
        for (unsigned i = tid; i < MAX_P; i += blockDim.x * blockDim.y) {
            new_list2[i] = new_list_shared[i];
            new_dist2[i] = new_dist_shared[i];
        }

        // merge
        // sort (and remove duplicates)

        float min_ele = nei_distance[bid * K + K - 1];
        __shared__ unsigned dup_num;
        if (tid == 0) dup_num = 0;
        __syncthreads();

        for (unsigned i = tid; i < MAX_P; i += blockDim.x * blockDim.y) {
            if (new_dist2[i] < min_ele) {
                unsigned id_tmp = atomicAdd(&dup_num, 1);
                new_list_shared[id_tmp] = new_list2[i];
                new_dist_shared[id_tmp] = new_dist2[i];
            }
        }

        for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
            nei_visit_shared[i] = nei_visit[bid * K + i];
            nei_dist_shared[i] = nei_distance[bid * K + i];
            nei_list_shared[i] = graph[bid * K + i];
        }
        __syncthreads();

        // if(bid == 0 && tid == 0) printf("Dup: %d %d\n", dup_num, it);

        for (unsigned i = tid; i < dup_num; i += blockDim.x * blockDim.y) {
            float val = new_dist_shared[i];
            // binary search
            unsigned tmp = K, res_id = 0;
            while (tmp > 1) {
                unsigned halfsize = tmp / 2;
                float cand = nei_dist_shared[res_id + halfsize];
                res_id += ((cand < val) ? halfsize : 0);
                tmp -= halfsize;
            }
            res_id += (nei_dist_shared[res_id] < val);
            unsigned tmp_count = 0;
            while (res_id + tmp_count < K && nei_dist_shared[res_id + tmp_count] == new_dist_shared[i]) {
                if (nei_list_shared[res_id + tmp_count] == new_list_shared[i]) {
                    new_dist_shared[i] = INF_DIS;
                    res_id = K;
                    break;
                }
                tmp_count++;
            }
            new_list2[i] = res_id;
        }
        __syncthreads();


        bitonic_sort_new2(new_dist_shared, new_list_shared, new_list2, dup_num);

        // merge
        if (dup_num) {
            for (unsigned i = threadIdx.y; i < (K + dup_num + blockDim.x - 1) / blockDim.x; i += blockDim.y) {
                unsigned res_id = 0, id_reg;
                bool visit_reg = false;
                float val;
                if (i < K / blockDim.x) {
                    val = nei_dist_shared[laneid + i * blockDim.x];
                    id_reg = nei_list_shared[laneid + i * blockDim.x];
                    visit_reg = nei_visit_shared[laneid + i * blockDim.x];
                    unsigned tmp = dup_num;
                    while (tmp > 1) {
                        unsigned halfsize = tmp / 2;
                        float cand = new_dist_shared[res_id + halfsize];
                        res_id += ((cand <= val) ? halfsize : 0);
                        tmp -= halfsize;
                    }
                    res_id += (new_dist_shared[res_id] <= val);
                    res_id += (laneid + i * blockDim.x);
                } else {
                    if (laneid + i * blockDim.x - K < dup_num) {
                        val = new_dist_shared[laneid + i * blockDim.x - K];
                        id_reg = new_list_shared[laneid + i * blockDim.x - K];
                        res_id = (new_list2[laneid + i * blockDim.x - K] + laneid + i * blockDim.x - K);
                    } else {
                        res_id = K;
                    }
                }
                __syncthreads();
                if (res_id < K) {
                    nei_distance[bid * K + res_id] = val;
                    graph[bid * K + res_id] = id_reg;
                    nei_visit[bid * K + res_id] = visit_reg;
                    unsigned tmp_id = atomicAdd(&reverse_num[id_reg], 1);
                    if (tmp_id < K) {
                        reverse_graph[id_reg * K + tmp_id] = bid;
                        reverse_distance[id_reg * RESERVENUM + tmp_id] = val;
                    } else {
                        if (val < reverse_distance[id_reg * RESERVENUM + (tmp_id % K)]) {
                            reverse_graph[id_reg * K + tmp_id % K] = bid;
                            reverse_distance[id_reg * RESERVENUM + (tmp_id % K)] = val;
                        }
                    }
                }
            }
        }
    }

    /*
merge_reverse_plus:
This process involves fusing forward information (graph, nei_distance) and reverse information (reverse_graph, reverse_distance) to update the neighbor table of each node.
The main steps are as follows:
1. Retrieve the top K forward neighbors and reverse neighbors of the current node from shared memory.
2. Eliminate duplicates and merge reverse neighbors through operations such as bitonic_sort_by_id and binary insertion.
3. Rewrite the merged results into the global nei_distance and graph.
*/
    __global__ void
    merge_reverse_plus(unsigned *graph, unsigned *reverse_graph, float *nei_distance, float *reverse_distance,
                       unsigned *reverse_num, unsigned K) {
        unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
        __shared__ unsigned graph_nei[MAX_K], reverse_nei[MAX_K], new_list2[MAX_K];
        __shared__ float graph_nei_dist[MAX_K], reverse_nei_dist[MAX_K];
        unsigned reverse_act_num = min(K, reverse_num[bid]);
        for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
            graph_nei[i] = graph[bid * K + i];
            graph_nei_dist[i] = nei_distance[bid * K + i];
        }
        for (unsigned i = tid; i < reverse_act_num; i += blockDim.x * blockDim.y) {
            reverse_nei[i] = reverse_graph[bid * K + i];
            reverse_nei_dist[i] = reverse_distance[bid * RESERVENUM + i];
        }
        __syncthreads();

        bitonic_sort_by_id(reverse_nei_dist, reverse_nei, reverse_act_num);
        for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
            unsigned val = graph_nei[i];
            // binary search
            unsigned tmp = reverse_act_num, res_id = 0;
            while (tmp > 1) {
                unsigned halfsize = tmp / 2;
                unsigned cand = reverse_nei[res_id + halfsize];
                res_id += ((cand < val) ? halfsize : 0);
                tmp -= halfsize;
            }
            res_id += (reverse_nei[res_id] < val);
            if (reverse_nei[res_id] == graph_nei[i]) {
                new_list2[res_id] = K;
                reverse_nei_dist[res_id] = INF_DIS;
            }
        }
        __syncthreads();
        for (unsigned i = tid; i < reverse_act_num; i += blockDim.x * blockDim.y) {
            float val = reverse_nei_dist[i];
            // binary search
            unsigned tmp = K, res_id = 0;
            while (tmp > 1) {
                unsigned halfsize = tmp / 2;
                float cand = graph_nei_dist[res_id + halfsize];
                res_id += ((cand < val) ? halfsize : 0);
                tmp -= halfsize;
            }
            res_id += (graph_nei_dist[res_id] < val);
            unsigned tmp_count = 0;
            while (res_id + tmp_count < K && abs(graph_nei_dist[res_id + tmp_count] - reverse_nei_dist[i]) < 0.1) {
                if (graph_nei[res_id + tmp_count] == reverse_nei[i]) {
                    reverse_nei_dist[i] = INF_DIS;
                    res_id = K;
                    break;
                }
                tmp_count++;
            }
            new_list2[i] = res_id;
        }
        __syncthreads();
        bitonic_sort_new2(reverse_nei_dist, reverse_nei, new_list2, reverse_act_num);

        if (reverse_act_num > 0) {
            for (unsigned i = threadIdx.y; i < (K + reverse_act_num + blockDim.x - 1) / blockDim.x; i += blockDim.y) {
                unsigned res_id = 0, id_reg;
                float val;
                if (i < K / blockDim.x) {
                    val = graph_nei_dist[laneid + i * blockDim.x];
                    id_reg = graph_nei[laneid + i * blockDim.x];
                    unsigned tmp = reverse_act_num;
                    while (tmp > 1) {
                        unsigned halfsize = tmp / 2;
                        float cand = reverse_nei_dist[res_id + halfsize];
                        res_id += ((cand <= val) ? halfsize : 0);
                        tmp -= halfsize;
                    }
                    res_id += (reverse_nei_dist[res_id] <= val);
                    res_id += (laneid + i * blockDim.x);
                } else {
                    if (laneid + i * blockDim.x - K < reverse_act_num) {
                        val = reverse_nei_dist[laneid + i * blockDim.x - K];
                        id_reg = reverse_nei[laneid + i * blockDim.x - K];
                        res_id = (new_list2[laneid + i * blockDim.x - K] + laneid + i * blockDim.x - K);
                    } else {
                        res_id = K;
                    }
                }
                __syncthreads();
                if (res_id < K) {
                    nei_distance[bid * K + res_id] = val;
                    graph[bid * K + res_id] = id_reg;
                }
            }
        }
    }

// 每个线程对应一个GPU，每个线程调用一次该函数
// n_sample 是每次new,old 分别sample的数目，实际上一共采样每行是4*sample，考虑正反邻居
// out_degree： 最终graph的出度
//points_num：向量数
// iter： 迭代数目
//n_reserve: 计算完距离保存多少个，因为计算距离与插入更新是不同的和函数。建议取值为4*sample，也可以略小一点
    void buildGraph(int iter, int n_sample, int out_degree, int points_num, int dim, const float *data_load_float,
                    unsigned *graph, int qid) {
        // adjust the data range
        float tmp_ave = 0.0;
        for (unsigned i = 0; i < std::max(points_num, dim) * 2; i++)
            tmp_ave += abs(data_load_float[i]);
        tmp_ave /= std::max(points_num, dim) * 2;
        float norm_factor = 1.0;
        while (tmp_ave < 0.5) {
            tmp_ave *= 2;
            norm_factor *= 2;
        }
        while (tmp_ave > 2) {
            tmp_ave /= 2;
            norm_factor /= 2;
        }
        std::cout << "Points: " << points_num << ", Dim: " << dim << std::endl;
        CHECK_CUDA_RETURN_CODE(cudaSetDevice(qid));
        cudaStream_t stream;
        cudaStreamCreate(&stream);
        // calculate the central point in the dataset
//        float *center = new float[dim];
//        half *center_half = new half[dim];
//        for (unsigned j = 0; j < dim; j++) center[j] = 0;
//        for (unsigned i = 0; i < points_num; i++) {
//            for (unsigned j = 0; j < dim; j++) {
//                center[j] += (data_load_float[i * dim + j]);
//            }
//        }
//        for (unsigned j = 0; j < dim; j++) {
//            center[j] /= (float) points_num;
//            center_half[j] = __float2half(center[j] * norm_factor);
//        }
        // float aa = compare(data_load_float + 123742 * DIM, center, DIM);
        // cout << "aaa: " << aa * aa << endl;
//        half *center_dev;
//        cudaMalloc((void **) &center_dev, dim * sizeof(half));
//        cudaMemcpy(center_dev, center_half, sizeof(half) * dim, cudaMemcpyHostToDevice);

        unsigned *graph_dev; // (n,out_degree)
        cudaMalloc((void **) &graph_dev, points_num * out_degree * sizeof(unsigned));
        unsigned *reverse_graph_dev;
        cudaMalloc((void **) &reverse_graph_dev, points_num * RESERVENUM * sizeof(unsigned));
        float *nei_distance;
        cudaMalloc((void **) &nei_distance, points_num * out_degree * sizeof(float));
        float *reverse_distance;
        cudaMalloc((void **) &reverse_distance, points_num * RESERVENUM * sizeof(float));
        bool *nei_visit;
        cudaMalloc((void **) &nei_visit, points_num * out_degree * sizeof(bool));
        unsigned *reverse_num;
        cudaMalloc((void **) &reverse_num, points_num * sizeof(unsigned));
        cudaMemsetAsync(reverse_num, 0, points_num * sizeof(unsigned),stream);
        unsigned *reverse_num_old;
        cudaMalloc((void **) &reverse_num_old, points_num * sizeof(unsigned));
        cudaMemsetAsync(reverse_num_old, 0, points_num * sizeof(unsigned),stream);
        unsigned *new_num_global;
        cudaMalloc((void **) &new_num_global, points_num * sizeof(unsigned));
        cudaMemsetAsync(new_num_global, 0, points_num * sizeof(unsigned),stream);
        unsigned *old_num_global;
        cudaMalloc((void **) &old_num_global, points_num * sizeof(unsigned));
        cudaMemsetAsync(old_num_global, 0, points_num * sizeof(unsigned),stream);
        unsigned *hybrid_list;
        cudaMalloc((void **) &hybrid_list, points_num * SAMPLE * 4 * sizeof(unsigned));
        float *data_power_dev;
        cudaMalloc((void **) &data_power_dev, points_num * sizeof(float));
        cudaMemsetAsync(data_power_dev, 0, points_num * sizeof(float),stream);


        half *data_half = new half[points_num * dim];
        for (unsigned i = 0; i < points_num * dim; i++) {
            data_half[i] = __float2half(data_load_float[i] * norm_factor);
        }

        half *data_dev;
        cudaMalloc((void **) &data_dev, points_num * dim * sizeof(half));
        cudaMemcpyAsync(data_dev, data_half, points_num * dim * sizeof(half), cudaMemcpyHostToDevice,stream);

        dim3 grid(points_num, 1, 1);
        dim3 block(32, MAX_P / 32, 1);
        dim3 block2(32, 16, 1);
        dim3 block3(32, 3, 1);
        dim3 block4(32, 3, 1);

        unsigned all_it = iter / 2, all_it2 = iter / 2;
        auto start = std::chrono::high_resolution_clock::now();
        initialize_graph<<<points_num, 32,0,stream>>>(graph_dev, points_num, nei_distance, nei_visit, out_degree);
//        cudaDeviceSynchronize();
//        CHECK_CUDA_RETURN_CODE(cudaGetLastError());

        cal_power<<<points_num, 32,0,stream>>>(data_dev, data_power_dev, dim);
//        cudaDeviceSynchronize();
//        CHECK_CUDA_RETURN_CODE(cudaGetLastError());

        // Phase 1
        for (unsigned it = 0; it < all_it; it++) {
            nn_descent_opt_sample<<<points_num, 32,0,stream>>>(graph_dev, reverse_graph_dev, nei_visit, reverse_num,
                                                      reverse_num_old, new_num_global, old_num_global, hybrid_list,
                                                      out_degree);
//            cudaDeviceSynchronize();
//            CHECK_CUDA_RETURN_CODE(cudaGetLastError());
            nn_descent_opt_reverse_sample<<<points_num, 32,0,stream>>>(reverse_graph_dev, reverse_num, reverse_num_old,
                                                              new_num_global, old_num_global,
                                                              hybrid_list, out_degree);
//            cudaDeviceSynchronize();
//            CHECK_CUDA_RETURN_CODE(cudaGetLastError());
            CHECK_CUDA_RETURN_CODE(cudaMemsetAsync(reverse_num, 0, sizeof(unsigned) * points_num,stream));
            CHECK_CUDA_RETURN_CODE(cudaMemsetAsync(reverse_num_old, 0, sizeof(unsigned) * points_num,stream));
            nn_descent_opt_cal<<<grid, block2,0,stream>>>(reverse_graph_dev, data_dev, data_power_dev,
                                                 reverse_distance, reverse_num, new_num_global, old_num_global,
                                                 hybrid_list, dim);
//            cudaDeviceSynchronize();
//            CHECK_CUDA_RETURN_CODE(cudaGetLastError());
            nn_descent_opt_merge<<<grid, block3,0,stream>>>(graph_dev, reverse_graph_dev, nei_distance, reverse_distance,
                                                   nei_visit, reverse_num, out_degree);
//            cudaDeviceSynchronize();
//            CHECK_CUDA_RETURN_CODE(cudaGetLastError());
            CHECK_CUDA_RETURN_CODE(cudaMemsetAsync(reverse_num, 0, sizeof(unsigned) * points_num,stream));
//            cudaDeviceSynchronize();
//            CHECK_CUDA_RETURN_CODE(cudaGetLastError());
        }
//        cudaDeviceSynchronize();
//        CHECK_CUDA_RETURN_CODE(cudaGetLastError());
        do_reverse_graph<<<points_num, 32,0,stream>>>(graph_dev, reverse_graph_dev, nei_distance, reverse_distance, reverse_num,
                                             out_degree);
        reset_visit_reversenum<<<points_num, 32,0,stream>>>(reverse_graph_dev, nei_visit, reverse_num, out_degree);

//        cudaDeviceSynchronize();
//        CHECK_CUDA_RETURN_CODE(cudaGetLastError());
        // Phase 2
        for (unsigned it = 0; it < all_it2; it++) {
            sample_kernel6<<<grid, block,0,stream>>>(graph_dev, reverse_graph_dev, data_dev, nei_distance, reverse_distance,
                                            nei_visit, reverse_num, dim, out_degree);
            if (it < all_it2 - 1) {
//                reset_reverse_num<<<1000, 1024>>>(reverse_num, POINTS);
                CHECK_CUDA_RETURN_CODE(cudaMemsetAsync(reverse_num, 0, sizeof(unsigned) * points_num,stream));
            }
        }
//        cudaDeviceSynchronize();
//        CHECK_CUDA_RETURN_CODE(cudaGetLastError());
        merge_reverse_plus<<<grid, block3,0,stream>>>(graph_dev, reverse_graph_dev, nei_distance, reverse_distance, reverse_num,
                                             out_degree);
//        reset_reverse_num<<<1000, 1024>>>(reverse_num, POINTS);
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpyAsync(graph, graph_dev, sizeof(unsigned) * points_num * out_degree, cudaMemcpyDeviceToHost,stream));
//        cudaDeviceSynchronize();
        CHECK_CUDA_RETURN_CODE(cudaStreamSynchronize(stream));
        CHECK_CUDA_RETURN_CODE(cudaGetLastError());
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<float> duration = end - start;
        std::cout << "time of GNN-Descent: " << duration.count() << "s" << std::endl;
        CUDA_FREE_ALL(
                graph_dev, nei_visit, nei_distance, reverse_num, reverse_graph_dev, reverse_num_old, data_dev,
                data_power_dev, old_num_global, new_num_global, reverse_distance, hybrid_list
        );
        cudaStreamDestroy(stream);
    }
}