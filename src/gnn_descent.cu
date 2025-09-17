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
// 共享内存粪块大小
#define SS 128
// tensor core乘法计算，每个warp每次计算tile宽度 （非dim方向）
#define BLK_W 16
// tensor core乘法计算，每个warp每次计算tile宽度 （dim方向）
#define BLK_H 16
namespace gnn_descent {
    using namespace nvcuda;
    namespace utils {
        __device__ __forceinline__ half4 load(const half *address) {
            half4 ans;
            *reinterpret_cast<float2 *>(&ans) = __ldg(reinterpret_cast<const float2 *>(address));
            return ans;
        }

        template<typename T>
        __device__ void swap(T &a, T &b) {
            T t = a;
            a = b;
            b = t;
        }

        __device__ inline unsigned cinn_nvgpu_uniform_random(unsigned long long seed, unsigned node_num) {
            curandStatePhilox4_32_10_t state;
            int idx = threadIdx.x + threadIdx.y * blockDim.x + blockIdx.x * blockDim.x * blockDim.y;
            curand_init(seed, idx, 1, &state);
            return (unsigned) (((float) node_num) * curand_uniform(&state)) % node_num;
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
                        if (d < len && u<len && ids[u] > ids[d]) {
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

    }

    // Initialize the graph index using the GPU
    __global__ void
    initialize_graph(unsigned *graph, unsigned node_num, float *nei_distance, bool *nei_visit, unsigned K) {
        unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
        for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
            graph[bid * K + i] = utils::cinn_nvgpu_uniform_random(clock() * (unsigned long long) bid,
                                                                  node_num); // (K = 32 * n, is this assumption correct?)

            nei_distance[bid * K + i] = std::numeric_limits<float>::max() / 2;
            nei_visit[bid * K + i] = false;
        }
    }

// calculate the quadratic sum of each vector in the vector dataset
//    __global__ void cal_power(half* data_half, float* data_power, unsigned dim, unsigned DIM){
//        unsigned bid = blockIdx.x, tid = threadIdx.x;
//        __shared__ half shared_val[(DIM_SIZE + 31) / 32];
//
//        half val_res = data_half[bid * dim + tid];
//        val_res = __hmul(val_res, val_res);
//#pragma unroll
//        for(int lane_mask = 16; lane_mask > 0; lane_mask /= 2){
//            val_res = __hadd(val_res, __shfl_down_sync(0xffffffff, val_res, lane_mask));
//        }
//        if(tid % 32 == 0) shared_val[tid / 32] = val_res;
//        __syncthreads();
//        if(tid == 0){
//            val_res = 0.0;
//            for(unsigned i = 0; i < (DIM + 31) / 32; i++){
//                val_res = __hadd(val_res, shared_val[i]);
//            }
//            data_power[bid] = __half2float(val_res);
//        }
//    }
    // gridDim(point_num) blockDim(32) dim%2==0
    __global__ void cal_power(const half *data_half, float *data_power, unsigned dim) {
        auto data2 = reinterpret_cast<const half2 *>(data_half + blockIdx.x * dim);
        half2 val2 = {__float2half(0.0f), __float2half(0.0f)};
        for (int i = threadIdx.x; i < dim / 2; i += 32) {
            val2 = __hadd2(val2, __hmul2(data2[i], data2[i]));
        }
        float val = __half2float(val2.x) + __half2float(val2.y);
#pragma unroll
        for (int lane_mask = 16; lane_mask > 0; lane_mask /= 2) {
            val = __shfl_down_sync(0xffffffff, val, lane_mask);
        }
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
    // gridDim (point_num) blockDim (32), shared_memory 2*sample
    // todo reverse_graph 是不是要求K大于2*sample？
    __global__ void
    nn_descent_opt_sample(const unsigned *graph, unsigned *reverse_graph, bool *nei_visit, unsigned *reverse_num,
                          unsigned *reverse_num_old, unsigned *new_num_global, unsigned *old_num_global,
                          unsigned *hybrid_list, unsigned K, unsigned sample) {
        unsigned bid = blockIdx.x;
//        laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
        __shared__ extern unsigned new_nn[];
        unsigned *const old_nn = new_nn + sample;

        unsigned new_nn_count, old_nn_count;
        if (threadIdx.x == 0) {
            new_nn_count = 0;
            old_nn_count = 0;
            unsigned pointer = 0;
            while (new_nn_count < sample && old_nn_count < sample && pointer < K) {
                if (!nei_visit[bid * K + pointer]) {
                    nei_visit[bid * K + pointer] = true;
                    new_nn[new_nn_count++] = graph[bid * K + pointer];
                } else {
                    old_nn[old_nn_count++] = graph[bid * K + pointer];
                }
                pointer++;
            }
            while (old_nn_count < sample && pointer < K) {
                if (nei_visit[bid * K + pointer]) {
                    old_nn[old_nn_count++] = graph[bid * K + pointer];
                }
                pointer++;
            }
            while (new_nn_count < sample && pointer < K) {
                if (!nei_visit[bid * K + pointer]) {
                    nei_visit[bid * K + pointer] = true;
                    new_nn[new_nn_count++] = graph[bid * K + pointer];
                }
                pointer++;
            }
        }
        new_nn_count = __shfl_sync(0xffffffff, new_nn_count, 0, 32);
        old_nn_count = __shfl_sync(0xffffffff, old_nn_count, 0, 32);
        assert(new_nn_count <= sample);
        assert(old_nn_count <= sample);
        for (unsigned i = threadIdx.x; i < new_nn_count; i += 32) {
            unsigned id_tmp = atomicAdd(&reverse_num[new_nn[i]], 1);
            if (id_tmp < sample) {
                assert(new_nn[i] < gridDim.x);
                reverse_graph[new_nn[i] * K + id_tmp] = bid;
            }
            // new_list[bid][1 + i] = new_nn[i];
            hybrid_list[bid * (sample * 4) + i] = new_nn[i];
        }
        for (unsigned i = threadIdx.x; i < old_nn_count; i += blockDim.x * blockDim.y) {
            unsigned id_tmp = atomicAdd(&reverse_num_old[old_nn[i]], 1);
            if (id_tmp < sample) {
                // reverse_graph_old[old_nn[i]][id_tmp] = bid;
                assert(old_nn[i] < gridDim.x);
                reverse_graph[old_nn[i] * K + sample + id_tmp] = bid;
            }
            // old_list[bid][1 + i] = old_nn[i];
            hybrid_list[bid * (sample * 4) + 2 * sample + i] = old_nn[i];
        }
        if (threadIdx.x == 0) {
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
    // shared_mem 2*sample*sizeof(int), 结果写入hybrid_list，每一行4*sample个元素，前2*sample对应new，后2*sample对应old。元素个数记录在new_num_global和old_num_global
    __global__ void nn_descent_opt_reverse_sample(unsigned *reverse_graph, unsigned *reverse_num_new,
                                                  unsigned *reverse_num_old, unsigned *new_num_global,
                                                  unsigned *old_num_global, unsigned *hybrid_list, unsigned K,
                                                  unsigned sample) {
        unsigned bid = blockIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
//        __shared__ unsigned new_nn[SAMPLE], old_nn[SAMPLE];
        __shared__ extern unsigned new_nn[];
        unsigned *const old_nn = new_nn + sample;
        unsigned new_num = new_num_global[bid];
        for (unsigned i = tid; i < new_num; i += blockDim.x * blockDim.y) {
            new_nn[i] = hybrid_list[bid * (sample * 4) + i];
        }

        unsigned old_num = old_num_global[bid];
        for (unsigned i = tid; i < old_num; i += blockDim.x * blockDim.y) {
            old_nn[i] = hybrid_list[bid * (sample * 4) + 2 * sample + i];
        }
        unsigned old_reverse_num = min(reverse_num_old[bid], sample);
        unsigned new_reverse_num = min(reverse_num_new[bid], sample);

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
            if (new_nn[res_id] == val) {
                reverse_graph[bid * K + i] = 0xFFFFFFFF;
                // hybrid_list[bid][2 * SAMPLE + i] = 0xFFFFFFFF;
            } else {
                // unsigned id_tmp = atomicAdd(&new_list[bid][0], 1);
                unsigned id_tmp = atomicAdd(&new_num_global[bid], 1);
                // if(bid == 0) printf("%d %d %d\n", id_tmp, tid, val);
                // new_list[bid][1 + id_tmp] = val;
                hybrid_list[bid * (sample * 4) + id_tmp] = val;
                // reverse_graph[bid * RESERVENUM + 1 + id_tmp] = val;
                // if(val == 0xFFFFFFFF){
                //     printf("A\n");
                // }
            }
        }
        for (unsigned i = tid; i < old_reverse_num; i += blockDim.x * blockDim.y) {
            // unsigned val = reverse_graph_old[bid][i];
            unsigned val = reverse_graph[bid * K + sample + i];
            // binary search
            unsigned tmp = old_num, res_id = 0;
            while (tmp > 1) {
                unsigned halfsize = tmp / 2;
                unsigned cand = old_nn[res_id + halfsize];
                res_id += ((cand < val) ? halfsize : 0);
                tmp -= halfsize;
            }
            res_id += (old_nn[res_id] < val);
            if (res_id < sample && old_nn[res_id] == val) {
                // reverse_graph_old[bid][i] = 0xFFFFFFFF;
                reverse_graph[bid * K + sample + i] = 0xFFFFFFFF;
            } else {
                // unsigned id_tmp = atomicAdd(&old_list[bid][0], 1);
                unsigned id_tmp = atomicAdd(&old_num_global[bid], 1);
                // old_list[bid][1 + id_tmp] = val;
                hybrid_list[bid * (sample * 4) + 2 * sample + id_tmp] = val;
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
注意计算完两两距离以后每一行每一列只选择最小的一个元素，并将结果记录在reverse_graph reverse_num reverse_distance中。每一行至多记录reserve_num个，其余的被直接忽略
     */
    //gridDim(points_num) blockDim(32,16) shared_memory 8*sample*SS + 16*sample = 8*sample*(SS+2)
    __global__ void
    nn_descent_opt_cal(unsigned *reverse_graph, half *data, const float *data_power, unsigned it,
                       float *reverse_distance, unsigned *reverse_num, const unsigned *new_num_global,
                       const unsigned *old_num_global, unsigned *hybrid_list, unsigned dim, unsigned K,
                       unsigned sample, unsigned n_reserve) {
        unsigned tid = threadIdx.x + threadIdx.y * blockDim.x;
        unsigned warp_id_x = threadIdx.y / 4, warp_id_y = threadIdx.y % 4;
//        __shared__ unsigned new_nn[sample * 2], old_nn[2 * sample];
//        __shared__ half new_data[sample * 2 * SS], old_data[sample * 2 * SS];
        extern __shared__ half new_data[]; // 2*SS*sample
        half *const old_data = new_data + 2 * SS * sample; // 2*SS*sample
        unsigned *const new_nn = (unsigned *) (old_data + 2 * SS * sample); // sample*2
//        unsigned *const old_nn = new_nn + sample * 2; // sample*2

        for (unsigned i = tid; i < sample * 2 * SS; i += blockDim.x * blockDim.y) {
            new_data[i] = 0.0;
            old_data[i] = 0.0;
        }

        // unsigned new_num = new_list[bid][0];
        unsigned new_num = new_num_global[blockIdx.x];
        for (unsigned i = tid; i < sample * 2; i += blockDim.x * blockDim.y) {
            if (i < new_num) new_nn[i] = hybrid_list[blockIdx.x * (sample * 4) + i];
            else new_nn[i] = 0;
        }
        // unsigned old_num = old_list[bid][0];
        unsigned old_num = old_num_global[blockIdx.x];
        for (unsigned i = tid; i < sample * 2; i += blockDim.x * blockDim.y) {
            if (i < old_num) new_nn[2 * sample + i] = hybrid_list[blockIdx.x * (sample * 4) + 2 * sample + i];
            else new_nn[2 * sample + i] = 0;
        }
        __syncthreads();

        // calculate distance using Tensor cores
        wmma::fragment<wmma::matrix_a, BLK_H, BLK_H, BLK_W, half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, BLK_H, BLK_H, BLK_W, half, wmma::col_major> b_frag;
        wmma::fragment<wmma::accumulator, BLK_H, BLK_H, BLK_W, float> acc_frag;
        wmma::fill_fragment(acc_frag, 0.0f);
        __syncthreads();
        if (old_num > 0) {
            for (unsigned k = 0; k < (dim + SS - 1) / (SS); k++) {
                for (unsigned j = threadIdx.y; j < sample * 2; j += blockDim.y) {
                    if (j < new_num) {
                        for (unsigned i = 0; i < (SS) / 32; i++) {
                            new_data[j * SS + threadIdx.x + i * 32] = ((threadIdx.x + i * 32 + k * SS) < dim ? data[
                                    new_nn[j] * dim + threadIdx.x + i * 32 + k * SS] : __float2half(0));
                        }
                    }
                }
                // __syncthreads();
                for (unsigned j = threadIdx.y; j < sample * 2; j += blockDim.y) {
                    if (j < old_num) {
                        for (unsigned i = 0; i < (SS) / 32; i++) {
                            old_data[j * SS + threadIdx.x + i * 32] = ((threadIdx.x + i * 32 + k * SS) < dim ? data[
                                    new_nn[2 * sample + j] * dim + threadIdx.x + i * 32 + k * SS] : __float2half(0));
                        }
                    }
                }
                __syncthreads();
                warp_id_x *= SS * BLK_H;
                warp_id_y *= SS * BLK_H;
#pragma unroll
                for (unsigned j = 0; j < (SS) / BLK_W; j++) {
                    wmma::load_matrix_sync(a_frag, new_data + warp_id_x + j * BLK_W, SS);
                    wmma::load_matrix_sync(b_frag, old_data + warp_id_y + j * BLK_W, SS);
                    wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                    __syncthreads();
                }
                warp_id_x /= SS * BLK_H;
                warp_id_y /= SS * BLK_H;
                __syncthreads();
            }
            __syncthreads();
#pragma unroll
            for (unsigned i = 0; i < acc_frag.num_elements; i++) {
                if (acc_frag.x[i] < 0.01f) acc_frag.x[i] = -std::numeric_limits<float>::max() / 2;
            }
            warp_id_x *= BLK_H;
            warp_id_y *= BLK_W;
            warp_id_y += 2 * sample;
            acc_frag.x[0] = data_power[new_nn[warp_id_x + threadIdx.x / 4]] +
                            data_power[new_nn[warp_id_y + (threadIdx.x % 4) * 2]] - 2 * acc_frag.x[0];
            acc_frag.x[1] = data_power[new_nn[warp_id_x + threadIdx.x / 4]] +
                            data_power[new_nn[warp_id_y + (threadIdx.x % 4) * 2 + 1]] - 2 * acc_frag.x[1];
            acc_frag.x[2] = data_power[new_nn[warp_id_x + threadIdx.x / 4 + 8]] +
                            data_power[new_nn[warp_id_y + (threadIdx.x % 4) * 2]] - 2 * acc_frag.x[2];
            acc_frag.x[3] = data_power[new_nn[warp_id_x + threadIdx.x / 4 + 8]] +
                            data_power[new_nn[warp_id_y + (threadIdx.x % 4) * 2 + 1]] - 2 * acc_frag.x[3];
            acc_frag.x[4] = data_power[new_nn[warp_id_x + threadIdx.x / 4]] +
                            data_power[new_nn[warp_id_y + (threadIdx.x % 4) * 2 + 8]] - 2 * acc_frag.x[4];
            acc_frag.x[5] = data_power[new_nn[warp_id_x + threadIdx.x / 4]] +
                            data_power[new_nn[warp_id_y + (threadIdx.x % 4) * 2 + 9]] - 2 * acc_frag.x[5];
            acc_frag.x[6] = data_power[new_nn[warp_id_x + threadIdx.x / 4 + 8]] +
                            data_power[new_nn[warp_id_y + (threadIdx.x % 4) * 2 + 8]] - 2 * acc_frag.x[6];
            acc_frag.x[7] = data_power[new_nn[warp_id_x + threadIdx.x / 4 + 8]] +
                            data_power[new_nn[warp_id_y + (threadIdx.x % 4) * 2 + 9]] - 2 * acc_frag.x[7];
            warp_id_y -= 2 * sample;
            warp_id_x /= BLK_H;
            warp_id_y /= BLK_W;
#pragma unroll
            for (unsigned i = 0; i < acc_frag.num_elements; i++) {
                if (acc_frag.x[i] < 0.01f) acc_frag.x[i] = std::numeric_limits<float>::max() / 2;
            }
            unsigned min_ele_id1, min_ele_id2;
            float min_ele_val1, min_ele_val2;

            // find the local nearest candidates
            min_ele_id1 = (acc_frag.x[0] < acc_frag.x[1] ? new_nn[2 * sample + warp_id_y * BLK_W +
                                                                  (threadIdx.x % 4) * 2] : new_nn[2 * sample +
                                                                                                  warp_id_y * BLK_W +
                                                                                                  (threadIdx.x % 4) *
                                                                                                  2 + 1]);
            min_ele_val1 = min(acc_frag.x[0], acc_frag.x[1]);
            min_ele_id1 = (min_ele_val1 < acc_frag.x[4] ? min_ele_id1 : new_nn[2 * sample + warp_id_y * BLK_W +
                                                                               (threadIdx.x % 4) * 2 + 8]);
            min_ele_val1 = min(min_ele_val1, acc_frag.x[4]);
            min_ele_id1 = (min_ele_val1 < acc_frag.x[5] ? min_ele_id1 : new_nn[2 * sample + warp_id_y * BLK_W +
                                                                               (threadIdx.x % 4) * 2 +
                                                                               9]);
            min_ele_val1 = min(min_ele_val1, acc_frag.x[5]);

            min_ele_id2 = (acc_frag.x[2] < acc_frag.x[3] ? new_nn[2 * sample + warp_id_y * BLK_W +
                                                                  (threadIdx.x % 4) * 2] : new_nn[2 * sample +
                                                                                                  warp_id_y * BLK_W +
                                                                                                  (threadIdx.x % 4) *
                                                                                                  2 + 1]);
            min_ele_val2 = min(acc_frag.x[2], acc_frag.x[3]);
            min_ele_id2 = (min_ele_val2 < acc_frag.x[6] ? min_ele_id2 : new_nn[2 * sample + warp_id_y * BLK_W +
                                                                               (threadIdx.x % 4) * 2 + 8]);
            min_ele_val2 = min(min_ele_val2, acc_frag.x[6]);
            min_ele_id2 = (min_ele_val2 < acc_frag.x[7] ? min_ele_id2 : new_nn[2 * sample + warp_id_y * BLK_W +
                                                                               (threadIdx.x % 4) * 2 + 9]);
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
            if (threadIdx.x % 4 == 0) {
                unsigned id_tmp;
                if (warp_id_x * BLK_H + threadIdx.x / 4 < new_num &&
                    min_ele_val1 < std::numeric_limits<float>::max() / 2) {
                    id_tmp = atomicAdd(&reverse_num[new_nn[warp_id_x * BLK_H + threadIdx.x / 4]], 1);
                    if (id_tmp < n_reserve) {
                        reverse_graph[new_nn[warp_id_x * BLK_H + threadIdx.x / 4] * n_reserve + id_tmp] = min_ele_id1;
                        reverse_distance[new_nn[warp_id_x * BLK_H + threadIdx.x / 4] * n_reserve +
                                         id_tmp] = min_ele_val1;
                    }
                }
                if (warp_id_x * BLK_H + threadIdx.x / 4 + 8 < new_num &&
                    min_ele_val2 < std::numeric_limits<float>::max() / 2) {
                    id_tmp = atomicAdd(&reverse_num[new_nn[warp_id_x * BLK_H + threadIdx.x / 4 + 8]], 1);
                    if (id_tmp < n_reserve) {
                        reverse_graph[new_nn[warp_id_x * BLK_H + threadIdx.x / 4 + 8] * n_reserve +
                                      id_tmp] = min_ele_id2;
                        reverse_distance[new_nn[warp_id_x * BLK_H + threadIdx.x / 4 + 8] * n_reserve +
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
            min_ele_id1 = (acc_frag.x[0] < acc_frag.x[2] ? new_nn[warp_id_x * BLK_H + threadIdx.x / 4] : new_nn[
                    warp_id_x * BLK_H + threadIdx.x / 4 + 8]);
            min_ele_val1 = min(acc_frag.x[0], acc_frag.x[2]);

            min_ele_id2 = (acc_frag.x[1] < acc_frag.x[3] ? new_nn[warp_id_x * BLK_H + threadIdx.x / 4] : new_nn[
                    warp_id_x * BLK_H + threadIdx.x / 4 + 8]);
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
            if (threadIdx.x / 4 == 0) {
                unsigned id_tmp;
                if (warp_id_y * BLK_H + (threadIdx.x % 4) * 2 < old_num &&
                    min_ele_val1 < std::numeric_limits<float>::max() / 2) {
                    id_tmp = atomicAdd(&reverse_num[new_nn[2 * sample + warp_id_y * BLK_H + (threadIdx.x % 4) * 2]], 1);
                    if (id_tmp < n_reserve) {
                        reverse_graph[new_nn[2 * sample + warp_id_y * BLK_H + (threadIdx.x % 4) * 2] * n_reserve +
                                      id_tmp] = min_ele_id1;
                        reverse_distance[new_nn[2 * sample + warp_id_y * BLK_H + (threadIdx.x % 4) * 2] * n_reserve +
                                         id_tmp] = min_ele_val1;
                    }
                    // else{
                    //     if(min_ele_val1 < g_tmp_res_dis[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2]][id_tmp % RESERVENUM]){
                    //         g_tmp_res[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2]][id_tmp % RESERVENUM] = min_ele_id1;
                    //         g_tmp_res_dis[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2]][id_tmp % RESERVENUM] = min_ele_val1;
                    //     }
                    // }
                }
                if (warp_id_y * BLK_H + (threadIdx.x % 4) * 2 + 1 < old_num &&
                    min_ele_val2 < std::numeric_limits<float>::max() / 2) {
                    id_tmp = atomicAdd(&reverse_num[new_nn[2 * sample + warp_id_y * BLK_H + (threadIdx.x % 4) * 2 + 1]],
                                       1);
                    if (id_tmp < n_reserve) {
                        reverse_graph[new_nn[2 * sample + warp_id_y * BLK_H + (threadIdx.x % 4) * 2 + 1] * n_reserve +
                                      id_tmp] = min_ele_id2;
                        reverse_distance[
                                new_nn[2 * sample + warp_id_y * BLK_H + (threadIdx.x % 4) * 2 + 1] * n_reserve +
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

            min_ele_id1 = (acc_frag.x[4] < acc_frag.x[6] ? new_nn[warp_id_x * BLK_H + threadIdx.x / 4] : new_nn[
                    warp_id_x * BLK_H + threadIdx.x / 4 + 8]);
            min_ele_val1 = min(acc_frag.x[4], acc_frag.x[6]);

            min_ele_id2 = (acc_frag.x[5] < acc_frag.x[7] ? new_nn[warp_id_x * BLK_H + threadIdx.x / 4] : new_nn[
                    warp_id_x * BLK_H + threadIdx.x / 4 + 8]);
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
            if (threadIdx.x / 4 == 0) {
                unsigned id_tmp;
                if (warp_id_y * BLK_H + (threadIdx.x % 4) * 2 + 8 < old_num &&
                    min_ele_val1 < std::numeric_limits<float>::max() / 2) {
                    id_tmp = atomicAdd(&reverse_num[new_nn[2 * sample + warp_id_y * BLK_H + (threadIdx.x % 4) * 2 + 8]],
                                       1);
                    if (id_tmp < n_reserve) {
                        reverse_graph[new_nn[2 * sample + warp_id_y * BLK_H + (threadIdx.x % 4) * 2 + 8] * n_reserve +
                                      id_tmp] = min_ele_id1;
                        reverse_distance[
                                new_nn[2 * sample + warp_id_y * BLK_H + (threadIdx.x % 4) * 2 + 8] * n_reserve +
                                id_tmp] = min_ele_val1;
                    }
                    // else{
                    //     if(min_ele_val1 < g_tmp_res_dis[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 8]][id_tmp % RESERVENUM]){
                    //         g_tmp_res[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 8]][id_tmp % RESERVENUM] = min_ele_id1;
                    //         g_tmp_res_dis[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 8]][id_tmp % RESERVENUM] = min_ele_val1;
                    //     }
                    // }
                }

                if (warp_id_y * BLK_H + (threadIdx.x % 4) * 2 + 9 < old_num &&
                    min_ele_val2 < std::numeric_limits<float>::max() / 2) {
                    id_tmp = atomicAdd(&reverse_num[new_nn[2 * sample + warp_id_y * BLK_H + (threadIdx.x % 4) * 2 + 9]],
                                       1);
                    if (id_tmp < n_reserve) {
                        reverse_graph[new_nn[2 * sample + warp_id_y * BLK_H + (threadIdx.x % 4) * 2 + 9] * n_reserve +
                                      id_tmp] = min_ele_id2;
                        reverse_distance[
                                new_nn[2 * sample + warp_id_y * BLK_H + (threadIdx.x % 4) * 2 + 9] * n_reserve +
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
        for (unsigned i = tid; i < sample * 2 * SS; i += blockDim.x * blockDim.y) {
            new_data[i] = 0.0;
        }
        __syncthreads();

        wmma::fill_fragment(acc_frag, 0.0);
        for (unsigned k = 0; k < (dim + SS - 1) / (SS); k++) {
            for (unsigned j = threadIdx.y; j < sample * 2; j += blockDim.y) {
                if (j < new_num) {
#pragma unroll
                    for (unsigned i = 0; i < (SS) / 32; i++) {
                        new_data[j * SS + threadIdx.x + i * 32] = ((threadIdx.x + i * 32 + k * SS) < dim ? data[
                                new_nn[j] * dim + threadIdx.x + i * 32 + k * SS] : __float2half(0));
                        // if(j * DIM + laneid + i * 32 > SAMPLE * 2 * SAMPLE * 2) printf("A");
                        // if(new_nn[j] * DIM + laneid + i * 32 + k * SAMPLE * 2 > 1000000 * DIM) printf("B");
                    }
                }
            }
            __syncthreads();
            // if(bid == 0 && tid == 0) printf("%f %f\n", __half2float(new_data[0]), __half2float(new_data[1]));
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
            for (unsigned i = 0; i < acc_frag.num_elements; i++) {
                if (acc_frag.x[i] < 0.01f) {
                    acc_frag.x[i] = -std::numeric_limits<float>::max() / 2;
                }
            }
            warp_id_x *= BLK_H;
            warp_id_y *= BLK_W;
            acc_frag.x[0] = data_power[new_nn[warp_id_x + threadIdx.x / 4]] +
                            data_power[new_nn[warp_id_y + (threadIdx.x % 4) * 2]] - 2 * acc_frag.x[0];
            acc_frag.x[1] = data_power[new_nn[warp_id_x + threadIdx.x / 4]] +
                            data_power[new_nn[warp_id_y + (threadIdx.x % 4) * 2 + 1]] - 2 * acc_frag.x[1];
            acc_frag.x[2] = data_power[new_nn[warp_id_x + threadIdx.x / 4 + 8]] +
                            data_power[new_nn[warp_id_y + (threadIdx.x % 4) * 2]] - 2 * acc_frag.x[2];
            acc_frag.x[3] = data_power[new_nn[warp_id_x + threadIdx.x / 4 + 8]] +
                            data_power[new_nn[warp_id_y + (threadIdx.x % 4) * 2 + 1]] - 2 * acc_frag.x[3];
            acc_frag.x[4] = data_power[new_nn[warp_id_x + threadIdx.x / 4]] +
                            data_power[new_nn[warp_id_y + (threadIdx.x % 4) * 2 + 8]] - 2 * acc_frag.x[4];
            acc_frag.x[5] = data_power[new_nn[warp_id_x + threadIdx.x / 4]] +
                            data_power[new_nn[warp_id_y + (threadIdx.x % 4) * 2 + 9]] - 2 * acc_frag.x[5];
            acc_frag.x[6] = data_power[new_nn[warp_id_x + threadIdx.x / 4 + 8]] +
                            data_power[new_nn[warp_id_y + (threadIdx.x % 4) * 2 + 8]] - 2 * acc_frag.x[6];
            acc_frag.x[7] = data_power[new_nn[warp_id_x + threadIdx.x / 4 + 8]] +
                            data_power[new_nn[warp_id_y + (threadIdx.x % 4) * 2 + 9]] - 2 * acc_frag.x[7];
            warp_id_x /= BLK_H;
            warp_id_y /= BLK_W;
#pragma unroll
            for (unsigned i = 0; i < acc_frag.num_elements; i++) {
                if (acc_frag.x[i] < 0.01f) acc_frag.x[i] = std::numeric_limits<float>::max() / 2;
            }
            unsigned min_ele_id1, min_ele_id2;
            float min_ele_val1, min_ele_val2;

            min_ele_id1 = (acc_frag.x[0] < acc_frag.x[1] ? new_nn[warp_id_y * BLK_W + (threadIdx.x % 4) * 2] : new_nn[
                    warp_id_y * BLK_W + (threadIdx.x % 4) * 2 + 1]);
            min_ele_val1 = min(acc_frag.x[0], acc_frag.x[1]);
            min_ele_id1 = (min_ele_val1 < acc_frag.x[4] ? min_ele_id1 : new_nn[warp_id_y * BLK_W +
                                                                               (threadIdx.x % 4) * 2 +
                                                                               8]);
            min_ele_val1 = min(min_ele_val1, acc_frag.x[4]);
            min_ele_id1 = (min_ele_val1 < acc_frag.x[5] ? min_ele_id1 : new_nn[warp_id_y * BLK_W +
                                                                               (threadIdx.x % 4) * 2 +
                                                                               9]);
            min_ele_val1 = min(min_ele_val1, acc_frag.x[5]);
            min_ele_id2 = (acc_frag.x[2] < acc_frag.x[3] ? new_nn[warp_id_y * BLK_W + (threadIdx.x % 4) * 2] : new_nn[
                    warp_id_y * BLK_W + (threadIdx.x % 4) * 2 + 1]);
            min_ele_val2 = min(acc_frag.x[2], acc_frag.x[3]);
            min_ele_id2 = (min_ele_val2 < acc_frag.x[6] ? min_ele_id2 : new_nn[warp_id_y * BLK_W +
                                                                               (threadIdx.x % 4) * 2 +
                                                                               8]);
            min_ele_val2 = min(min_ele_val2, acc_frag.x[6]);
            min_ele_id2 = (min_ele_val2 < acc_frag.x[7] ? min_ele_id2 : new_nn[warp_id_y * BLK_W +
                                                                               (threadIdx.x % 4) * 2 +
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

            if (threadIdx.x % 4 == 0) {
                unsigned id_tmp;
                if (warp_id_x * BLK_H + threadIdx.x / 4 < new_num) {
                    id_tmp = atomicAdd(&reverse_num[new_nn[warp_id_x * BLK_H + threadIdx.x / 4]], 1);
                    if (id_tmp < n_reserve) {
                        reverse_graph[new_nn[warp_id_x * BLK_H + threadIdx.x / 4] * n_reserve + id_tmp] = min_ele_id1;
                        reverse_distance[new_nn[warp_id_x * BLK_H + threadIdx.x / 4] * n_reserve +
                                         id_tmp] = min_ele_val1;
                    }
                    // else{
                    //     if(min_ele_val1 < g_tmp_res_dis[new_nn[warp_id_x * BLK_H + laneid / 4]][id_tmp % RESERVENUM]){
                    //         g_tmp_res[new_nn[warp_id_x * BLK_H + laneid / 4]][id_tmp % RESERVENUM] = min_ele_id1;
                    //         g_tmp_res_dis[new_nn[warp_id_x * BLK_H + laneid / 4]][id_tmp % RESERVENUM] = min_ele_val1;
                    //     }
                    // }
                }

                if (warp_id_x * BLK_H + threadIdx.x / 4 + 8 < new_num) {
                    id_tmp = atomicAdd(&reverse_num[new_nn[warp_id_x * BLK_H + threadIdx.x / 4 + 8]], 1);
                    if (id_tmp < n_reserve) {
                        reverse_graph[new_nn[warp_id_x * BLK_H + threadIdx.x / 4 + 8] * n_reserve +
                                      id_tmp] = min_ele_id2;
                        reverse_distance[new_nn[warp_id_x * BLK_H + threadIdx.x / 4 + 8] * n_reserve +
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
    // shared_memory: 12*RESERVENUM + 9*K
    // reverse_graph, reverse_distance 尺寸每行都是RESERVENUM
    __global__ void
    nn_descent_opt_merge(unsigned *graph, unsigned *reverse_graph, unsigned it, unsigned all_it, float *nei_distance,
                         float *reverse_distance, bool *nei_visit, unsigned *reverse_num, unsigned K,
                         unsigned RESERVENUM) {
        unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
        __shared__ unsigned dup_num;
//        __shared__ unsigned new_list_shared[RESERVENUM], new_list2[RESERVENUM], nei_list_shared[K_SIZE];
//        __shared__ float new_dist_shared[RESERVENUM], nei_dist_shared[K_SIZE];
//        __shared__ bool nei_visit_shared[K_SIZE];
        extern __shared__ unsigned new_list_shared[]; // RESERVENUM
        unsigned *const new_list2 = new_list_shared + RESERVENUM; // RESERVENUM
        unsigned *const nei_list_shared = new_list2 + RESERVENUM; // K
        float *const new_dist_shared = (float *) (nei_list_shared + K); // RESERVENUM
        float *const nei_dist_shared = new_dist_shared + RESERVENUM; // K
        bool *const nei_visit_shared = (bool *) (nei_dist_shared + K); // K
        float min_ele = nei_distance[bid * K + K - 1];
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
        utils::bitonic_sort_by_id(new_dist_shared, new_list_shared, dup_num); // dup_num为数组长度

        for (unsigned i = tid + 1; i < dup_num; i += blockDim.x * blockDim.y) { // 去重，去自环
            if (new_list_shared[i] == new_list_shared[i - 1] || new_list_shared[i] == bid) {
                new_list2[i] = K;
                new_dist_shared[i] = std::numeric_limits<float>::max() / 2;
            }
        }

        if (tid == 0 && new_list_shared[0] == bid) {
            new_list2[0] = K;
            new_dist_shared[0] = std::numeric_limits<float>::max() / 2;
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
                    new_dist_shared[i] = std::numeric_limits<float>::max() / 2;
                    res_id = K;
                    break;
                }
                tmp_count++;
            }
            new_list2[i] = res_id;
        }
        __syncthreads();
        utils::bitonic_sort_new2(new_dist_shared, new_list_shared, new_list2, dup_num);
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
    // todo!! reverse_graph_dev 尺寸为K，reverse_distance尺寸为RESERVENUM??
    __global__ void do_reverse_graph(const unsigned *graph_dev, unsigned *reverse_graph_dev, float *nei_distance,
                                     float *reverse_distance, unsigned *reverse_num, unsigned K, unsigned RESERVENUM) {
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
    // todo 最后再看看这个
    __global__ void
    reset_reversenum(unsigned *reverse_graph, bool *nei_visit, unsigned *reverse_num, unsigned POINTS, unsigned K) {
        unsigned bid = blockIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
        for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
            if (reverse_graph[bid * K + i] > POINTS) reverse_graph[bid * K + i] = 0;
        }
        if (tid == 0) reverse_num[bid] = 0;
    }

    constexpr unsigned MAX_P = 512;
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
    // MAX_P是一个比RESERVENUM更大的常数，推荐512
//      grid(points_num, 1, 1)  block(32, MAX_P / 32, 1); shared_mem 2*DIM+K*9
// reverse_graph尺寸每行K,reverse_distance 尺寸RESERVENUM
// value是half的向量
// 注意到tmp_val_she和new_list2可以重叠，但这似乎不重要
    __global__ void
    sample_kernel6(unsigned *graph, unsigned *reverse_graph, unsigned it, const half *__restrict__ values,
                   unsigned node_num, unsigned all_it, float *nei_distance, float *reverse_distance, bool *nei_visit,
                   unsigned *reverse_num, unsigned DIM, unsigned K, unsigned RESERVENUM) {
        constexpr float INF_DIS = std::numeric_limits<float>::max() / 2;
        unsigned tmp_it = threadIdx.y / 4;
        unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
        __shared__ int lock;
        __shared__ unsigned fetch_ids[4];
        __shared__ unsigned new_list_shared[MAX_P], new_list2[MAX_P];
        __shared__ float new_dist_shared[MAX_P], new_dist2[MAX_P];
//        __shared__ bool nei_visit_shared[K_SIZE];
//        __shared__ half4 tmp_val_sha[DIM_SIZE / 4];
        extern __shared__ half4 tmp_val_sha[]; // DIM_SIZE/4
        unsigned *const nei_list_shared = reinterpret_cast<unsigned *>(tmp_val_sha + DIM / 4); // K
        float *const nei_dist_shared = reinterpret_cast<float *>(nei_list_shared + K); // K
        bool *const nei_visit_shared = reinterpret_cast<bool *> (nei_dist_shared + K); // K
        if (tid == 0) lock = 1;
        __syncthreads();
        // sample new candidates 下面这段代码实际上就是找到前blockDim.y/4 个 nei_visit标记为false的节点，把这些节点的标记修改为true，然后将选择到的节点的位置（0到K-1）写入fetch_ids
        if (threadIdx.y < 4 && laneid == 0) {
            while (atomicExch(&lock, 0) == 0);
            while (nei_visit[bid * K + tmp_it] && tmp_it < K) {
                tmp_it++;
            }
            nei_visit[bid * K + tmp_it] = true;
            lock = 1;
            fetch_ids[threadIdx.y] = tmp_it % K;
        }
        __syncthreads();
        tmp_it = fetch_ids[threadIdx.y / 4]; // 如果MAX_P=512， blockDim.y=16, 则 (0-3),(4-7),(8-11),(12-15)

        unsigned samp_id = graph[bid * K + tmp_it];
        if (threadIdx.y % 4 < 2) { // new_list_shared中一半装之前采样的邻居的邻居（二阶邻居），这一步可能会采样到无效邻居
            new_list_shared[tid] = graph[samp_id * K + laneid + (threadIdx.y % 4) * 32]; // todo 这里可能会出问题！！数组访问越界
            // if(new_list_shared[tid] == 0xFFFFFFFF) printf("A");
        } else { // 2,3,6,7,10,11,14,15 一半装采样邻居的反向邻居
            new_list_shared[tid] = reverse_graph[samp_id * K + utils::cinn_nvgpu_uniform_random(clock(), K)];
            // if(new_list_shared[tid] == 0xFFFFFFFF) printf("B");
        }

        // sort (and remove duplicates)
        // 原始的graph邻居
        for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
            new_list2[i] = graph[bid * K + i];
        }
        __syncthreads();
        // remove duplicate candidates
        utils::bitonic_sort_id_new2(new_list_shared, MAX_P);
        utils::bitonic_sort_id_new2(new_list2, K);
        for (unsigned i = tid + 1; i < MAX_P; i += blockDim.x * blockDim.y) { // 去重和自环
            new_dist_shared[i] = (new_list_shared[i] == new_list_shared[i - 1] ? INF_DIS : (new_list_shared[i] == bid
                                                                                            ? INF_DIS : 0));
        }
        if (tid == 0) {
            if (new_list_shared[0] != bid) {
                new_dist_shared[0] = 0;
            } else {
                new_dist_shared[0] = INF_DIS;
            }
        }
        __syncthreads();
        for (unsigned i = tid; i < MAX_P; i += blockDim.x * blockDim.y) {
            if (new_dist_shared[i] > 1.0f) continue; // 对应id无效
            unsigned tmp = K, res_id = 0; // 下面对new_lists_shared中的每个元素去new_list2中二分查找，目的是去掉new_lists_shared中与new_list2中相同的元素
            unsigned val = new_list_shared[i];
            while (tmp > 1) {
                unsigned halfsize = tmp / 2;
                unsigned cand = new_list2[res_id + halfsize];
                res_id += ((cand < val) ? halfsize : 0);
                tmp -= halfsize;
            }
            res_id += (new_list2[res_id] < val);
            unsigned tmp_count = 0;
            if (new_list2[res_id] == new_list_shared[i]) {
                new_dist_shared[i] = INF_DIS;
            }
        }
        __syncthreads();

        // calculate distances
        for (unsigned i = tid; i < (DIM / 4); i += blockDim.x * blockDim.y) {
            tmp_val_sha[i] = utils::load(&values[bid * DIM + 4 * i]);
        }
        __syncthreads();
        // 下面计算距离，以warp为单位，一个warp计算一个距离
#pragma unroll
        for (unsigned i = threadIdx.y; i < MAX_P; i += blockDim.y) {
            if (new_dist_shared[i] < 1.0) {
                half2 val_res;
                val_res.x = 0.0;
                val_res.y = 0.0;
//                todo这里修改了距离计算逻辑，担心之前的纯粹半精度计算精度不够
//                for (unsigned j = laneid; j < (DIM / 4); j += blockDim.x) {
//                    half4 val2 = Load(&values[new_list_shared[i] * DIM + j * 4]);
//                    val_res = __hfma2(__hsub2(tmp_val_sha[j].x, val2.x), __hsub2(tmp_val_sha[j].x, val2.x), val_res);
//                    val_res = __hfma2(__hsub2(tmp_val_sha[j].y, val2.y), __hsub2(tmp_val_sha[j].y, val2.y), val_res);
//                }
//#pragma unroll
//                for (int lane_mask = 16; lane_mask > 0; lane_mask /= 2) {
//                    val_res = __hadd2(val_res, __shfl_down_sync(0xffffffff, val_res, lane_mask));
//                }
//
//                if (laneid == 0) {
//                    new_dist_shared[i] = __half2float(__hadd(val_res.x, val_res.y));
//                }
                for (unsigned j = 0; j < DIM / 2; j += blockDim.x) {
                    half2 val = reinterpret_cast<const half2 *>(values)[j];
                    val = __hsub2(val, reinterpret_cast<const half2 *>(tmp_val_sha)[j]);
                    val_res = __hfma2(val, val, val_res);
                }
                float f_res = __half2float(val_res.x) + __half2float(val_res.y);
#pragma unroll
                for (int lane_mask = 16; lane_mask; lane_mask >>= 1) {
                    f_res += __shfl_down_sync(0xffff'ffff, f_res, lane_mask);
                }
                if (laneid == 0) {
                    new_dist_shared[i] = f_res;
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


        utils::bitonic_sort_new2(new_dist_shared, new_list_shared, new_list2, dup_num);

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
                if (res_id < K) { // 添加反向边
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
//    shared_mem 20*K
    __global__ void
    merge_reverse_plus(unsigned *graph, unsigned *reverse_graph, float *nei_distance, float *reverse_distance,
                       unsigned *reverse_num, unsigned K, unsigned RESERVENUM) {
        unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
        extern __shared__ unsigned graph_nei[]; // k
        unsigned *const reverse_nei = graph_nei + K; // k
        unsigned *const new_list2 = reverse_nei + K; //K
        float *const graph_nei_dist = reinterpret_cast<float *>(new_list2 + K);
        float *const reverse_nei_dist = graph_nei_dist + K;
        constexpr float INF_DIS = std::numeric_limits<float>::max() / 2;
//        __shared__ unsigned graph_nei[K_SIZE], reverse_nei[K_SIZE], new_list2[K_SIZE];
//        __shared__ float graph_nei_dist[K_SIZE], reverse_nei_dist[K_SIZE];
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

        utils::bitonic_sort_by_id(reverse_nei_dist, reverse_nei, reverse_act_num);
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
        utils::bitonic_sort_new2(reverse_nei_dist, reverse_nei, new_list2, reverse_act_num);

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

// n_sample 是每次new,old 分别sample的数目，实际上一共采样每行是4*sample，考虑正反邻居
// out_degree： 最终graph的出度
//points_num：向量数
// iter： 迭代数目
//n_reserve: 计算完距离保存多少个，因为计算距离与插入更新是不同的和函数。建议取值为4*sample，也可以略小一点
    void buildGraph(int n_reserve, int iter, int n_sample, int out_degree, int points_num, int dim,
                    const float *data_load_float, unsigned *graph) {
        assert(n_reserve >= out_degree);
        // adjust the data range
        float tmp_ave = 0.0;
        for (unsigned i = 0; i < std::max(points_num, dim); i++) {
            tmp_ave += abs(data_load_float[i]);
        }
        tmp_ave /= (double) std::max(points_num, dim);
        float norm_factor = 1.0;
        while (tmp_ave < 0.5) {
            tmp_ave *= 10;
            norm_factor *= 10;
        }
        while (tmp_ave > 5) {
            tmp_ave /= 10;
            norm_factor /= 10;
        }
        std::cout << "Points: " << points_num << ", Dim: " << dim << std::endl;
        half *data_half = new half[points_num * dim];
        for (unsigned i = 0; i < points_num * dim; i++) {
            data_half[i] = __float2half(data_load_float[i] * norm_factor);
        }
        unsigned *graph_dev;
        cudaMalloc((void **) &graph_dev, points_num * out_degree * sizeof(unsigned));
        unsigned *reverse_graph_dev;
        cudaMalloc((void **) &reverse_graph_dev, points_num * n_reserve * sizeof(unsigned));
        float *nei_distance;
        cudaMalloc((void **) &nei_distance, points_num * out_degree * sizeof(float));
        float *reverse_distance;
        cudaMalloc((void **) &reverse_distance, points_num * n_reserve * sizeof(float));
        bool *nei_visit;
        cudaMalloc((void **) &nei_visit, points_num * out_degree * sizeof(bool));
        unsigned *reverse_num;
        cudaMalloc((void **) &reverse_num, points_num * sizeof(unsigned));
        cudaMemset(reverse_num, 0, points_num * sizeof(unsigned));
        unsigned *reverse_num_old;
        cudaMalloc((void **) &reverse_num_old, points_num * sizeof(unsigned));
        cudaMemset(reverse_num_old, 0, points_num * sizeof(unsigned));
        unsigned *new_num_global;
        cudaMalloc((void **) &new_num_global, points_num * sizeof(unsigned));
        cudaMemset(new_num_global, 0, points_num * sizeof(unsigned));
        unsigned *old_num_global;
        cudaMalloc((void **) &old_num_global, points_num * sizeof(unsigned));
        cudaMemset(old_num_global, 0, points_num * sizeof(unsigned));
        unsigned *hybrid_list;
        cudaMalloc((void **) &hybrid_list, points_num * n_sample * 4 * sizeof(unsigned));
        half *data_dev;
        cudaMalloc((void **) &data_dev, points_num * dim * sizeof(half));
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpy(data_dev, data_half, points_num * dim * sizeof(half), cudaMemcpyHostToDevice));
        float *data_power_dev;
        cudaMalloc((void **) &data_power_dev, points_num * sizeof(float));
        CHECK_CUDA_RETURN_CODE(cudaMemset(data_power_dev, 0, points_num * sizeof(float)));

        dim3 grid(points_num, 1, 1);
        dim3 block(32, MAX_P / 32, 1);
        dim3 block2(32, 16, 1);
        dim3 block3(32, 3, 1);
        dim3 block4(32, 3, 1);

        unsigned all_it = iter / 2, all_it2 = iter / 2;
        auto start = std::chrono::high_resolution_clock::now();
        initialize_graph<<<points_num, 32>>>(graph_dev, points_num, nei_distance, nei_visit, out_degree);
        assert(dim % 2 == 0);
        cal_power<<<points_num, 32>>>(data_dev, data_power_dev, dim);
        CHECK_CUDA_RETURN_CODE(cudaDeviceSynchronize());

        // Phase 1
        for (unsigned it = 0; it < all_it; it++) {
            assert(n_reserve >= 2 * n_sample);
            assert(out_degree >= 2 * n_sample);
            nn_descent_opt_sample<<<points_num, 32, sizeof(int) * n_sample * 2>>>(graph_dev, reverse_graph_dev,
                                                                                  nei_visit,
                                                                                  reverse_num, reverse_num_old,
                                                                                  new_num_global,
                                                                                  old_num_global, hybrid_list,
                                                                                  out_degree, n_sample);
            CHECK_CUDA_RETURN_CODE(cudaDeviceSynchronize());
            CHECK_CUDA_LAST_ERROR();
            nn_descent_opt_reverse_sample<<<points_num, 32, sizeof(int) * n_sample * 2>>>(reverse_graph_dev,
                                                                                          reverse_num,
                                                                                          reverse_num_old,
                                                                                          new_num_global,
                                                                                          old_num_global,
                                                                                          hybrid_list, out_degree,
                                                                                          n_sample);
            CHECK_CUDA_RETURN_CODE(cudaDeviceSynchronize());
            CHECK_CUDA_LAST_ERROR();
//            reset_reverse_new_old_num<<<1000, 1024>>>(reverse_num, reverse_num_old, POINTS);
            CHECK_CUDA_RETURN_CODE(cudaMemset(reverse_num, 0, sizeof(unsigned) * points_num));
            CHECK_CUDA_RETURN_CODE(cudaMemset(reverse_num_old, 0, sizeof(unsigned) * points_num));
            CHECK_CUDA_RETURN_CODE(cudaDeviceSynchronize());
            nn_descent_opt_cal<<<grid, block2, 8 * (SS + 2) * n_sample>>>(reverse_graph_dev, data_dev, data_power_dev,
                                                                          it, reverse_distance, reverse_num,
                                                                          new_num_global, old_num_global, hybrid_list,
                                                                          dim, out_degree, n_sample, n_reserve);
            CHECK_CUDA_RETURN_CODE(cudaDeviceSynchronize());
            CHECK_CUDA_LAST_ERROR();
            nn_descent_opt_merge<<<grid, block3, 12 * n_reserve + 9 * out_degree>>>(graph_dev, reverse_graph_dev, it,
                                                                                    all_it, nei_distance,
                                                                                    reverse_distance, nei_visit,
                                                                                    reverse_num, out_degree, n_reserve);
            CHECK_CUDA_RETURN_CODE(cudaDeviceSynchronize());
            CHECK_CUDA_LAST_ERROR();
//            reset_reverse_num<<<1000, 1024>>>(reverse_num, POINTS);
            CHECK_CUDA_RETURN_CODE(cudaMemset(reverse_num, 0, sizeof(unsigned) * points_num));
            CHECK_CUDA_RETURN_CODE(cudaDeviceSynchronize());
            CHECK_CUDA_LAST_ERROR();
            std::cout << it << " ";
        }
//        CHECK_CUDA_RETURN_CODE(cudaDeviceSynchronize());
//        do_reverse_graph<<<points_num, 32>>>(graph_dev, reverse_graph_dev, nei_distance, reverse_distance, reverse_num,
//                                             out_degree, n_reserve);
//        CHECK_CUDA_RETURN_CODE(cudaDeviceSynchronize());
//        CHECK_CUDA_LAST_ERROR();
//        CHECK_CUDA_RETURN_CODE(cudaMemset(nei_visit, 0, sizeof(bool) * points_num * out_degree));
//        CHECK_CUDA_RETURN_CODE(cudaDeviceSynchronize());
//        CHECK_CUDA_LAST_ERROR();
//        reset_reversenum<<<points_num, 32>>>(reverse_graph_dev, nei_visit, reverse_num, points_num, out_degree);
//        CHECK_CUDA_RETURN_CODE(cudaDeviceSynchronize());
//        CHECK_CUDA_LAST_ERROR();
//        // Phase 2
//        for (unsigned it = 0; it < all_it2; it++) {
//            assert(dim % 4 == 0);
//            sample_kernel6<<<grid, block, 2 * dim + out_degree * 9>>>(graph_dev, reverse_graph_dev, it, data_dev,
//                                                                      points_num, all_it2, nei_distance,
//                                                                      reverse_distance,
//                                                                      nei_visit, reverse_num, dim, out_degree,
//                                                                      n_reserve);
//            CHECK_CUDA_RETURN_CODE(cudaDeviceSynchronize());
//            CHECK_CUDA_LAST_ERROR();
//            if (it < all_it2 - 1) {
//                cudaMemset(reverse_num, 0, sizeof(unsigned) * points_num); // 每次重新构建反向边，是否可以设置为-1？？
//            }
//            CHECK_CUDA_RETURN_CODE(cudaDeviceSynchronize());
//            CHECK_CUDA_LAST_ERROR();
//        }
//        merge_reverse_plus<<<grid, block3, 20 * out_degree>>>(graph_dev, reverse_graph_dev, nei_distance,
//                                                              reverse_distance, reverse_num, out_degree, n_reserve);
//        CHECK_CUDA_RETURN_CODE(cudaDeviceSynchronize());
//        CHECK_CUDA_LAST_ERROR();
//        CHECK_CUDA_RETURN_CODE(cudaMemset(reverse_num, 0, sizeof(unsigned) * points_num));
//        CHECK_CUDA_RETURN_CODE(cudaDeviceSynchronize());
//        CHECK_CUDA_LAST_ERROR();
        delete[] data_half;
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpy(graph, graph_dev, sizeof(unsigned) * points_num * out_degree, cudaMemcpyDeviceToHost));
        CUDA_FREE_ALL(graph_dev, reverse_graph_dev, nei_distance, reverse_distance, nei_visit, reverse_num,
                      reverse_num_old, new_num_global, old_num_global, data_dev, data_power_dev);
    }
}