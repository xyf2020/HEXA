//
// Created by xuyifei on 25-9-15.
//
//#define SIMPLE_RNG

#include <thrust/reduce.h>
#include <thrust/extrema.h>
#include <thrust/device_vector.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include<thrust/transform.h>
#include <iostream>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <curand_kernel.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cassert>
#include <thread>
#include <vector>
#include <map>
#include <string>
#include <format>
#include <type_traits>
#include "gnn_descent.cuh"
#include "cuda_utils.cuh"
#include "distance_utils.h"
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

#define RESERVENUM 128
#define SS 128
#define BLK_H 16
#define BLK_W 16
#define MAX_P 512
#define SAMPLE 32
#define INF_DIS 10000000
#define SELECT_CAND 480
#define MAX_PATH_L 24

// K
#define MAX_K 96
// DIM
#define MAX_DIM 256
using std::vector;
namespace gnn_descent {
    using namespace nvcuda;

    template<typename vec_t, typename res_t>
    concept AllowedGNNDescentType =(std::is_same_v<vec_t, half> && std::is_same_v<res_t, float>) ||
                                   (std::is_same_v<vec_t, uint8_t> && std::is_same_v<res_t, int>);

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

    __device__ __forceinline__ bool is_pow2(unsigned x) { return (x & (x - 1)) == 0; }

    __forceinline__ __device__ int
    bitFieldExtract(const int x, const int pos, const int length = 1) { // read the bit at the pos's position of x
        int res;
        asm("bfe.u32 %0,%1,%2,%3;" : "=r"(res) : "r"(x), "r"(pos), "r"(length));
        return res;
    }

    template<typename T>
    __device__ __forceinline__ T inclusive_warp_prefix_sum(T val, unsigned laneid) {
        T tmp;
        tmp = __shfl_sync(0xffff'ffff, val, 0, 2);
        if (laneid & 1) {
            val += tmp;
        }
        tmp = __shfl_sync(0xffff'ffff, val, 1, 4);
        if (laneid & 0b10) {
            val += tmp;
        }
        tmp = __shfl_sync(0xffff'ffff, val, 3, 8);
        if (laneid & 0b100) {
            val += tmp;
        }
        tmp = __shfl_sync(0xffff'ffff, val, 7, 16);
        if (laneid & 0b1000) {
            val += tmp;
        }
        tmp = __shfl_sync(0xffff'ffff, val, 15, 32);
        if (laneid & 0b10000) {
            val += tmp;
        }
        return val;
    }

    template<typename T>
    __device__ __forceinline__ T exclusive_warp_prefix_sum(T val, unsigned laneid) {
        T tmp;
        tmp = __shfl_sync(0xffff'ffff, val, 0, 2);
        T x = val + ((laneid & 1) ? tmp : T{});
        tmp = __shfl_sync(0xffff'ffff, x, 1, 4);
        if (laneid & 0b10) {
            x += tmp;
        }
        tmp = __shfl_sync(0xffff'ffff, x, 3, 8);
        if (laneid & 0b100) {
            x += tmp;
        }
        tmp = __shfl_sync(0xffff'ffff, x, 7, 16);
        if (laneid & 0b1000) {
            x += tmp;
        }
        tmp = __shfl_sync(0xffff'ffff, x, 15, 32);
        if (laneid & 0b10000) {
            x += tmp;
        }
        return x - val;
    }

    __device__ __forceinline__ unsigned inclusive_warp_prefix_sum(bool val, unsigned laneid) {
        unsigned mask = __ballot_sync(__activemask(), val);
        return __popc(mask << (31 - laneid));
    }

    __device__ __forceinline__ unsigned exclusive_warp_prefix_sum(bool val, unsigned laneid) {
        unsigned mask = __ballot_sync(__activemask(), val);
        return __popc(mask << (31 - laneid)) - val;
    }

    // block-level bitonic sort按照第一个排序，并随之调整之后的数组
    template<typename Group, typename T>
    __device__ void bitonic_sort(unsigned len, T *shared_arr, const Group &g) {
        static_assert(!std::is_same_v<Group, cg::grid_group> && !std::is_same_v<Group, cg::multi_grid_group>);
        unsigned rank = g.thread_rank();
        g.sync();
        if (len <= 32) {
            if (rank < 32) {
                T val = (rank < len) ? shared_arr[rank] : std::numeric_limits<T>::max();
                for (unsigned s = 1; s < 32; s <<= 1) {
                    bool asc = ((rank & (s * 2)) == 0);
                    for (unsigned d = s; d > 0; d >>= 1) {
//                        cg::shfl_xor(g,val,d);
                        T other = __shfl_xor_sync(0xffff'ffff, val, d, 32);
//                        T other = cg::shfl_xor(g, val, d);
                        bool swap = ((asc != ((rank & d) != 0)) ? (val > other) : (val < other));
                        if (swap) {
                            val = other;
                        }
                    }
                }
                if (rank < len) {
                    shared_arr[rank] = val;
                }
            }
            g.sync();
        } else {
            for (unsigned stride = 1; stride < len; stride <<= 1) {
                for (unsigned step = stride; step > 0; step >>= 1) {
                    for (unsigned k = rank; k < len / 2; k += g.size()) {
                        unsigned a = 2 * step * (k / step);
                        unsigned b = k % step;
                        unsigned u = ((step == stride) ? (a + step - 1 - b) : (a + b));
                        unsigned d = a + b + step;
                        auto x = shared_arr[u];
                        auto y = shared_arr[d];
                        if (d < len && x > y) {
                            shared_arr[d] = x;
                            shared_arr[u] = y;
                        }
                    }
                    g.sync();
                }
            }
        }
    }

    template<typename Group, typename T1, typename T2>
    __device__ void bitonic_sort(unsigned len, T1 *shared_arr, T2 *arr2, const Group &g) {
        static_assert(!std::is_same_v<Group, cg::grid_group> && !std::is_same_v<Group, cg::multi_grid_group>);
        g.sync();
        if (len <= 1) {
            return;
        }
        unsigned rank = g.thread_rank();
        if (len <= 32) { // 只考虑整数次幂
            if (rank < 32) {
                T1 key;
                T2 val2;
                if (rank < len) {
                    key = shared_arr[rank];
                    val2 = arr2[rank];
                } else {
                    key = std::numeric_limits<T1>::max();
                    val2 = std::numeric_limits<T2>::max();
                }
                for (unsigned s = 1; s < len; s <<= 1) {
                    bool asc = ((rank & (s * 2)) == 0);
                    for (unsigned d = s; d > 0; d >>= 1) {
                        T1 otherKey = __shfl_xor_sync(0xffff'ffff, key, d, 32);
                        T2 otherVal2 = __shfl_xor_sync(0xffff'ffff, val2, d, 32);
                        bool swap = ((asc != ((rank & d) != 0)) ? (key > otherKey) : (key < otherKey));
                        if (swap) {
                            key = otherKey;
                            val2 = otherVal2;
                        }
                    }
                }
                if (rank < len) {
                    shared_arr[rank] = key;
                    arr2[rank] = val2;
                }
            }
            g.sync();
        } else {
            for (unsigned stride = 1; stride < len; stride <<= 1) {
                for (unsigned step = stride; step > 0; step >>= 1) {
                    for (unsigned k = rank; k < len / 2; k += g.size()) {
                        unsigned a = 2 * step * (k / step);
                        unsigned b = k % step;
                        unsigned u = ((step == stride) ? (a + step - 1 - b) : (a + b));
                        unsigned d = a + b + step;
                        auto x = shared_arr[u];
                        auto y = shared_arr[d];
                        if (d < len && x > y) {
                            shared_arr[u] = y;
                            shared_arr[d] = x;
                            swap(arr2[u], arr2[d]);
                        }
                    }
                    g.sync();
                }
            }
        }
    }

    template<typename T1, typename T2, typename T3>
    __device__ void bitonic_sort(unsigned len, unsigned tid, T1 *shared_arr, T2 *arr2, T3 *arr3) {
        if (len <= 1) {
            __syncthreads();
            return;
        }
        if (len <= 32) { // 只考虑整数次幂
            __syncthreads();
            if (tid < 32) {
                T1 key;
                T2 val2;
                T3 val3;
                if (tid < len) {
                    key = shared_arr[tid];
                    val2 = arr2[tid];
                    val3 = arr3[tid];
                } else {
                    key = std::numeric_limits<T1>::max();
                    val2 = std::numeric_limits<T2>::max();
                    val3 = std::numeric_limits<T3>::max();
                }
                for (unsigned s = 1; s < len; s <<= 1) {
                    bool asc = ((tid & (s * 2)) == 0);
                    for (unsigned d = s; d > 0; d >>= 1) {
                        T1 otherKey = __shfl_xor_sync(0xffff'ffff, key, d, 32);
                        T2 otherVal2 = __shfl_xor_sync(0xffff'ffff, val2, d, 32);
                        T3 otherVal3 = __shfl_xor_sync(0xffff'ffff, val3, d, 32);
                        bool swap = ((asc != ((tid & d) != 0)) ? (key > otherKey) : (key < otherKey));
                        if (swap) {
                            key = otherKey;
                            val2 = otherVal2;
                            val3 = otherVal3;
                        }
                    }
                }
                if (tid < len) {
                    shared_arr[tid] = key;
                    arr2[tid] = val2;
                    arr3[tid] = val3;
                }
            }
            __syncthreads();
        } else {
            for (unsigned stride = 1; stride < len; stride <<= 1) {
                for (unsigned step = stride; step > 0; step >>= 1) {
                    for (unsigned k = tid; k < len / 2; k += blockDim.x * blockDim.y) {
                        unsigned a = 2 * step * (k / step);
                        unsigned b = k % step;
                        unsigned u = ((step == stride) ? (a + step - 1 - b) : (a + b));
                        unsigned d = a + b + step;
                        if (d < len && shared_arr[u] > shared_arr[d]) {
                            swap(shared_arr[u], shared_arr[d]);
                            swap(arr2[u], arr2[d]);
                            swap(arr3[u], arr3[d]);
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
/*
    template<typename Group, typename T>
    __device__ void bitonic_sort_group(unsigned len, T *arr, Group g) {
        unsigned size = g.size();
        unsigned rank = g.thread_rank();
        if (len <= size && is_pow2(size) && size <= 32) {
            g.sync();
            T val;
            if (rank < len) {
                val = arr[rank];
            } else {
                val = std::numeric_limits<T>::max();
            }
            for (unsigned s = 1; s < size; s <<= 1) {
                bool asc = ((rank & (s * 2)) == 0);
                for (unsigned d = s; d > 0; d >>= 1) {
                    unsigned peer = rank ^ d;
                    if (peer < size) {
                        T other = cg::shfl(g, val, peer);
                        bool swap_cond = ((asc != ((rank & d) != 0)) ? (val > other) : (val < other));
                        if (swap_cond) {
                            val = other;
                        }
                    }
                }
            }
            if (rank < len) {
                arr[rank] = val;
            }
            g.sync();
        } else {
            for (unsigned stride = 1; stride < len; stride <<= 1) {
                for (unsigned step = stride; step > 0; step >>= 1) {
                    for (unsigned k = rank; k < len / 2; k += size) {
                        unsigned a = 2 * step * (k / step);
                        unsigned b = k % step;
                        unsigned u = ((step == stride) ? (a + step - 1 - b) : (a + b));
                        unsigned d = a + b + step;
                        if (d < len && arr[u] > arr[d]) {
                            swap(arr[u], arr[d]);
                        }
                    }
                    g.sync();
                }
            }
        }
    }

    template<typename Group, typename T1, typename T2>
    __device__ void bitonic_sort_group(unsigned len, T1 *arr1, T2 *arr2, Group g) {
        unsigned size = g.size();
        unsigned rank = g.thread_rank();
        if (len <= size && is_pow2(size) && size <= 32) {
            g.sync();
            T1 k1;
            T2 v2;
            if (rank < len) {
                k1 = arr1[rank];
                v2 = arr2[rank];
            } else {
                k1 = std::numeric_limits<T1>::max();
                v2 = std::numeric_limits<T2>::max();
            }
            for (unsigned s = 1; s < size; s <<= 1) {
                bool asc = ((rank & (s * 2)) == 0);
                for (unsigned d = s; d > 0; d >>= 1) {
                    unsigned peer = rank ^ d;
                    if (peer < size) {
                        T1 ok1 = cg::shfl(g, k1, peer);
                        T2 ov2 = cg::shfl(g, v2, peer);
                        bool swap_cond = ((asc != ((rank & d) != 0)) ? (k1 > ok1) : (k1 < ok1));
                        if (swap_cond) {
                            k1 = ok1;
                            v2 = ov2;
                        }
                    }
                }
            }
            if (rank < len) {
                arr1[rank] = k1;
                arr2[rank] = v2;
            }
            g.sync();
        } else {
            for (unsigned stride = 1; stride < len; stride <<= 1) {
                for (unsigned step = stride; step > 0; step >>= 1) {
                    for (unsigned k = rank; k < len / 2; k += size) {
                        unsigned a = 2 * step * (k / step);
                        unsigned b = k % step;
                        unsigned u = ((step == stride) ? (a + step - 1 - b) : (a + b));
                        unsigned d = a + b + step;
                        if (d < len && arr1[u] > arr1[d]) {
                            swap(arr1[u], arr1[d]);
                            swap(arr2[u], arr2[d]);
                        }
                    }
                    g.sync();
                }
            }
        }
    }

    template<typename Group, typename T1, typename T2, typename T3>
    __device__ void bitonic_sort_group(unsigned len, T1 *arr1, T2 *arr2, T3 *arr3, Group g) {
        unsigned size = g.size();
        unsigned rank = g.thread_rank();
        if (len <= size && is_pow2(size) && size <= 32) {
            g.sync();
            T1 k1;
            T2 v2;
            T3 v3;
            if (rank < len) {
                k1 = arr1[rank];
                v2 = arr2[rank];
                v3 = arr3[rank];
            } else {
                k1 = std::numeric_limits<T1>::max();
                v2 = std::numeric_limits<T2>::max();
                v3 = std::numeric_limits<T3>::max();
            }
            for (unsigned s = 1; s < size; s <<= 1) {
                bool asc = ((rank & (s * 2)) == 0);
                for (unsigned d = s; d > 0; d >>= 1) {
                    unsigned peer = rank ^ d;
                    if (peer < size) {
                        T1 ok1 = cg::shfl(g, k1, peer);
                        T2 ov2 = cg::shfl(g, v2, peer);
                        T3 ov3 = cg::shfl(g, v3, peer);
                        bool swap_cond = ((asc != ((rank & d) != 0)) ? (k1 > ok1) : (k1 < ok1));
                        if (swap_cond) {
                            k1 = ok1;
                            v2 = ov2;
                            v3 = ov3;
                        }
                    }
                }
            }
            if (rank < len) {
                arr1[rank] = k1;
                arr2[rank] = v2;
                arr3[rank] = v3;
            }
            g.sync();
        } else {
            for (unsigned stride = 1; stride < len; stride <<= 1) {
                for (unsigned step = stride; step > 0; step >>= 1) {
                    for (unsigned k = rank; k < len / 2; k += size) {
                        unsigned a = 2 * step * (k / step);
                        unsigned b = k % step;
                        unsigned u = ((step == stride) ? (a + step - 1 - b) : (a + b));
                        unsigned d = a + b + step;
                        if (d < len && arr1[u] > arr1[d]) {
                            swap(arr1[u], arr1[d]);
                            swap(arr2[u], arr2[d]);
                            swap(arr3[u], arr3[d]);
                        }
                    }
                    g.sync();
                }
            }
        }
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
*/


// Initialize the neighbor lists in graph index using the GPU
    __device__ inline unsigned cinn_nvgpu_uniform_random(unsigned long long seed, unsigned node_num) {
        curandStatePhilox4_32_10_t state;
        int idx = threadIdx.x + threadIdx.y * blockDim.x + blockIdx.x * blockDim.x * blockDim.y;
        curand_init(seed, idx, 1, &state);
        return ((unsigned) (((float) node_num) * curand_uniform(&state)) % node_num);
    }

// Initialize the graph index using the GPU
    __global__ void
    initialize_graph(unsigned *__restrict__ graph, unsigned node_num, float *__restrict__ nei_distance,
                     uint8_t *__restrict__ nei_visit, unsigned K, const half *__restrict__ data,
                     const float *__restrict__ data_power, unsigned dim) {
        __shared__ half shared_vec[MAX_DIM];
        __shared__ unsigned shared_nei[MAX_K];
        __shared__ float shared_dist[MAX_K];
        curandStatePhilox4_32_10_t state;
        unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
        for (unsigned i = tid; i < dim; i += blockDim.x * blockDim.y) {
            shared_vec[i] = data[bid * dim + i];
        }
        float pw = data_power[bid];
        uint64_t seed = clock() * (unsigned long long) (bid + 1) * (tid + 1);
        curand_init(seed, tid, 1, &state);
        for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
            unsigned nb = ((unsigned) (((float) (node_num - 1)) * curand_uniform(&state)) %
                           (node_num - 1)); // (K = 32 * n, is this assumption correct?)
            nb += nb >= bid;
            shared_nei[i] = nb;
            if (i < NUM_ITER(K, 8)) {
                nei_visit[bid * NUM_ITER(K, 8) + i] = 0;
            }
        }
        __syncthreads();
        if (threadIdx.y == 0) {
            unsigned r_data[NUM_ITER(MAX_K, 32)];
            for (unsigned i = laneid; i < K; i += 32) {
                r_data[i / 32] = shared_nei[i];
            }
            for (unsigned i = 1; i < K; ++i) {
                while (true) {
                    unsigned val = __shfl_sync(~0u, r_data[i / 32], i % 32, 32);
                    bool flag = false;
                    for (unsigned j = laneid; j < i; j += 32) {
                        if (r_data[j / 32] == val) {
                            flag = true;
                        }
                    }
                    if (__any_sync(~0u, flag)) {
                        if (laneid == i % 32) {
                            r_data[i / 32] = ((unsigned) (((float) (node_num - 1)) * curand_uniform(&state)) %
                                              (node_num - 1));
                            r_data[i / 32] += r_data[i / 32] >= bid;
                        }
                    } else {
                        break;
                    }
                }
            }
            for (unsigned i = laneid; i < K; i += 32) {
                shared_nei[i] = r_data[i / 32];
            }
        }
        __syncthreads();
        for (unsigned i = threadIdx.y; i < K; i += blockDim.y) {
            unsigned tar = shared_nei[i];
            half res_h{};
            for (unsigned j = threadIdx.x; j < dim; j += 32) {
                res_h = __hfma(shared_vec[j], data[tar * dim + j], res_h);
            }
            float res_f = __half2float(res_h);
#pragma unroll
            for (unsigned lane_mask = 16; lane_mask; lane_mask >>= 1) {
                res_f += __shfl_down_sync(~0u, res_f, lane_mask, 32);
            }
            if (threadIdx.x == 0) {
                shared_dist[i] = pw + data_power[tar] - 2 * res_f;
            }
        }
        __syncthreads();
        for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
            nei_distance[bid * K + i] = shared_dist[i];
            graph[bid * K + i] = shared_nei[i];
        }
    }

    // gridDim(point_num) blockDim(32) dim%2==0
    template<typename vec_t, typename res_t>
    requires AllowedGNNDescentType<vec_t, res_t>
    __global__
    void cal_power(const vec_t *__restrict__ data, res_t *__restrict__ data_power, unsigned dim) {
        res_t val;
        if constexpr (std::is_same_v<vec_t, half>) {
            auto data2 = reinterpret_cast<const half2 *>(data + blockIdx.x * dim);
            val = 0;
            for (int i = threadIdx.x; i < dim / 2; i += blockDim.x) {
                auto t1 = data2[i];
                float t = __half2float(t1.x);
                val += t * t;
                t = __half2float(t1.y);
                val += t * t;
            }
        } else { // uint8_t, int32
            val = 0;
            auto data4 = reinterpret_cast<const uchar4 *>(data + blockIdx.x * dim);
            for (int i = threadIdx.x; i < dim / 4; i += blockDim.x) {
                auto val4 = data4[i];
                val += (int) val4.x * val4.x;;
                val += (int) val4.y * val4.y;
                val += (int) val4.z * val4.z;
                val += (int) val4.w * val4.w;
            }
        }
        warp_sum(threadIdx.x, val);
        if (threadIdx.x == 0) {
            data_power[blockIdx.x] = val;
        }
    }

    // gridDim(point_num) blockDim(32)
    template<typename vec_t, typename res_t>
    __global__ void cal_power_transfer_type(const vec_t *__restrict__ data_origin, half *__restrict__ data_half,
                                            res_t *__restrict__ data_power, unsigned dim, float coe) {
        data_origin += blockIdx.x * dim;
        data_half += blockIdx.x * dim;
        res_t pw{};
        for (unsigned i = threadIdx.x; i < dim; i += 32) {
            float v = static_cast<float>(data_origin[i]) * coe;
            pw += static_cast<res_t>(v * v);
            data_half[i] = __float2half(v);
        }
        warp_sum(threadIdx.x, pw);
        if (threadIdx.x == 0) {
            data_power[blockIdx.x] = pw;
        }
    }

    // 下面的代码目的是，基于与包络线的距离
    // data (n,dim), envelop (16,dim),ne可能小于16
    // result(ne,n)
    // gridDim(n/16), blockDim (32)
    __global__ void make_distance_to_envelop(unsigned dim, unsigned n, unsigned ne, const half *__restrict__ data,
                                             const half *__restrict__ envelop, float *__restrict__ result) {
        __shared__ half smem[16 * 16 * 2];
        unsigned id = blockIdx.x * 16;
        if (id >= n) { return; }
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> frag_a; //elp
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> frag_b; // data
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_acc;
        wmma::fill_fragment(frag_acc, 0);
        for (unsigned d = 0; d < dim; d += 16) {
            // load a
            if (ne == 16 && d + 16 <= dim) {
                wmma::load_matrix_sync(frag_a, envelop + d, dim);
            } else {
                for (unsigned i = threadIdx.x / 16; i < 16; i += 2) {
                    smem[i * 16 + threadIdx.x % 16] = (d + threadIdx.x % 16 < dim && i < ne) ? (envelop[i * dim + d +
                                                                                                        threadIdx.x %
                                                                                                        16]) : half{};
                }
                wmma::load_matrix_sync(frag_a, smem, 16);
            }
            // load b
            if (id + 16 <= n && d + 16 <= dim) {
                wmma::load_matrix_sync(frag_b, data + id * dim + d, dim);
            } else {
                for (unsigned i = threadIdx.x / 16; i < 16; i += 2) {
                    smem[i * 16 + threadIdx.x % 16] = (d + threadIdx.x % 16 < dim && id + i < n) ? (data[
                            (i + id) * dim + d + threadIdx.x % 16]) : half{};
                }
                wmma::load_matrix_sync(frag_b, smem, 16);
            }
            wmma::mma_sync(frag_acc, frag_a, frag_b, frag_acc);
        }
        if (ne == 16 && id + 16 <= n) {
            wmma::store_matrix_sync(result + id, frag_acc, n, wmma::mem_row_major);
        } else {
            auto *fs = reinterpret_cast<float *>(smem);
            wmma::store_matrix_sync(fs, frag_acc, 16, wmma::mem_row_major); //(ne,16)
            for (unsigned i = threadIdx.x / 16; i < ne; i += 2) {
                if (id + threadIdx.x % 16 < n) {
                    result[i * n + id + threadIdx.x % 16] = fs[i * 16 + threadIdx.x % 16];
                }
            }
        }
    }


    __global__ void mark_plus_one(const unsigned *__restrict__ indices, unsigned n, unsigned *values) {
        unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
        unsigned step = gridDim.x * blockDim.x;
        for (unsigned i = id; i < n; i += step) {
            atomicAdd(values + indices[i], 1);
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
     reverse_graph 每行大小2*sample
*/
    __global__ void
    nn_descent_opt_sample(const unsigned *__restrict__ graph, unsigned *reverse_graph, uint8_t *nei_visit,
                          unsigned *reverse_num, unsigned *reverse_num_old, uint16_t *new_num_global,
                          uint16_t *old_num_global, unsigned *hybrid_list, unsigned K) {
        unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
        __shared__ bool sh_nei_visit[MAX_K];
        __shared__ unsigned new_nn[SAMPLE], old_nn[SAMPLE];
        __shared__ unsigned new_nn_count, old_nn_count;
        for (unsigned i = tid; i < NUM_ITER(K, 8); i += blockDim.x * blockDim.y) {
            auto val = nei_visit[bid * NUM_ITER(K, 8) + i];
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                sh_nei_visit[i * 8 + j] = val & (1 << j);
            }
        }
        __syncwarp();
        if (tid == 0) {
            new_nn_count = 0;
            old_nn_count = 0;
            unsigned pointer = 0;
            while (new_nn_count < SAMPLE && old_nn_count < SAMPLE && pointer < K) {
                if (!sh_nei_visit[pointer]) {
                    new_nn[new_nn_count] = graph[bid * K + pointer];
                    sh_nei_visit[pointer] = true;
                    new_nn_count++;
                } else {
                    old_nn[old_nn_count] = graph[bid * K + pointer];
                    old_nn_count++;
                }
                pointer++;
            }
            while (old_nn_count < SAMPLE && pointer < K) {
                if (sh_nei_visit[pointer]) {
                    old_nn[old_nn_count] = graph[bid * K + pointer];
                    old_nn_count++;
                }
                pointer++;
            }
            while (new_nn_count < SAMPLE && pointer < K) {
                if (!sh_nei_visit[pointer]) {
                    new_nn[new_nn_count] = graph[bid * K + pointer];
                    sh_nei_visit[pointer] = true;
                    new_nn_count++;
                }
                pointer++;
            }
        }
        __syncthreads();
        for (unsigned i = tid; i < new_nn_count; i += blockDim.x * blockDim.y) {
            unsigned id_tmp = atomicAdd(&reverse_num[new_nn[i]], 1);
            if (id_tmp < SAMPLE) {
                reverse_graph[new_nn[i] * 2 * SAMPLE + id_tmp] = bid;
            }
            // new_list[bid][1 + i] = new_nn[i];
            hybrid_list[bid * (SAMPLE * 4) + i] = new_nn[i];
        }
        for (unsigned i = tid; i < old_nn_count; i += blockDim.x * blockDim.y) {
            unsigned id_tmp = atomicAdd(&reverse_num_old[old_nn[i]], 1);
            if (id_tmp < SAMPLE) {
                // reverse_graph_old[old_nn[i]][id_tmp] = bid;
                reverse_graph[old_nn[i] * 2 * SAMPLE + SAMPLE + id_tmp] = bid;
            }
            // old_list[bid][1 + i] = old_nn[i];
            hybrid_list[bid * (SAMPLE * 4) + 2 * SAMPLE + i] = old_nn[i];
        }
        if (tid == 0) {
            new_num_global[bid] = new_nn_count;
            old_num_global[bid] = old_nn_count;
        }
        for (unsigned i = tid; i < NUM_ITER(K, 8); i += blockDim.x * blockDim.y) {
            uint8_t val = 0;
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                if (sh_nei_visit[i * 8 + j]) {
                    val |= (1 << j);
                }
            }
            nei_visit[bid * NUM_ITER(K, 8) + i] = val;
        }
    }

    /*
nn_descent_opt_reverse_sample:
Sub-stage in Phase 1. For the new and old neighbors sampled in the previous step, perform another merging and deduplication operation in reverse_graph to further expand the candidate set.
General process:
1.Create a backup of new_nn/old_nn first, and then search and deduplicate the corresponding reverse_graph entries.
2.Write it back to new_num_global/old_num_global for subsequent kernel functions.
     hybridlist已经存放了正向采样结果，reverse_graph中存放的是逆向采样结果。这个函数的功能是把他们整理好并去重，都写入hybridlist中。reverse数据在函数执行完毕后，如果没有插入hybird，就设置为~0u
*/
    __global__ void nn_descent_opt_reverse_sample(unsigned *reverse_graph, unsigned *reverse_num,
                                                  unsigned *reverse_num_old, uint16_t *new_num_global,
                                                  uint16_t *old_num_global, unsigned *hybrid_list, unsigned K) {
        unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
        __shared__ unsigned new_nn[SAMPLE], old_nn[SAMPLE];
        __shared__ unsigned new_num_shared, old_num_shared;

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
        if (tid == 0) {
            new_num_shared = new_num;
            old_num_shared = old_num;
        }
        __syncthreads();

        for (unsigned i = tid; i < new_reverse_num; i += blockDim.x * blockDim.y) {
            // unsigned val = reverse_graph[bid * K + i];
            unsigned val = reverse_graph[bid * 2 * SAMPLE + i];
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
                reverse_graph[bid * 2 * SAMPLE + i] = 0xFFFFFFFF;
            } else {
                unsigned id_tmp = atomicAdd(&new_num_shared, 1);
                hybrid_list[bid * (SAMPLE * 4) + id_tmp] = val;
            }
        }
        for (unsigned i = tid; i < old_reverse_num; i += blockDim.x * blockDim.y) {
            // unsigned val = reverse_graph_old[bid][i];
            unsigned val = reverse_graph[bid * 2 * SAMPLE + SAMPLE + i];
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
                reverse_graph[bid * 2 * SAMPLE + SAMPLE + i] = 0xFFFFFFFF;
            } else {
                unsigned id_tmp = atomicAdd(&old_num_shared, 1);
//                unsigned id_tmp = atomicAdd(&old_num_global[bid], 1);
                hybrid_list[bid * (SAMPLE * 4) + 2 * SAMPLE + id_tmp] = val;
            }
        }
        __syncthreads();
        if (tid == 0) {
            new_num_global[bid] = new_num_shared;
            old_num_global[bid] = old_num_shared;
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
    template<unsigned N_REV, bool IS_PARTIAL = false, bool IS_ODD = false>
    __global__ void
    nn_descent_opt_cal(unsigned *reverse_graph, const half *__restrict__ data, const float *__restrict__ data_power,
                       float *reverse_distance, unsigned *reverse_num, uint16_t *new_num_global,
                       uint16_t *old_num_global, const unsigned *__restrict__ hybrid_list, unsigned dim,
                       const float *__restrict__ nei_distance, unsigned K) {
        unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x, warp_id_x =
                threadIdx.y / 4, warp_id_y = threadIdx.y % 4;
        if constexpr (IS_PARTIAL) {
            if constexpr (IS_ODD) {
                bid = 2 * bid + 1;
            } else {
                bid = 2 * bid;
            }
        }
        __shared__ unsigned new_nn[SAMPLE * 2], old_nn[2 * SAMPLE];
        __shared__ half new_data[SAMPLE * 2 * SS], old_data[SAMPLE * 2 * SS];

        // unsigned new_num = new_list[bid][0];
        unsigned new_num = new_num_global[bid];
        if (new_num == 0) { return; }
        for (unsigned i = tid; i < SAMPLE * 2; i += blockDim.x * blockDim.y) {
            // if(i < new_num) new_nn[i] = new_list[bid][1 + i];
            if (i < new_num) new_nn[i] = hybrid_list[bid * (SAMPLE * 4) + i];
            else new_nn[i] = 0;
        }
        // unsigned old_num = old_list[bid][0];
        unsigned old_num = old_num_global[bid];
        for (unsigned i = tid; i < SAMPLE * 2; i += blockDim.x * blockDim.y) {
            if (i < old_num) old_nn[i] = hybrid_list[bid * (SAMPLE * 4) + 2 * SAMPLE + i];
            else old_nn[i] = 0;
        }
        __syncthreads();
//        if(tid==0 && (new_num && old_num && new_num*old_num<128 || new_num && new_num*new_num<128)){
//            printf("(%d,%d,%d)",bid,new_num,old_num);
//        }

        // calculate distance using Tensor cores
        wmma::fragment<wmma::matrix_a, BLK_H, BLK_H, BLK_W, half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, BLK_H, BLK_H, BLK_W, half, wmma::col_major> b_frag;
        wmma::fragment<wmma::accumulator, BLK_H, BLK_H, BLK_W, float> acc_frag;
        wmma::fill_fragment(acc_frag, float{});
        __syncthreads();
        if (old_num > 0) {
            for (unsigned k = 0; k < (dim + SS - 1) / (SS); k++) {
                for (unsigned j = threadIdx.y; j < new_num; j += blockDim.y) {
                    for (unsigned i = 0; i < (SS) / 32; i++) {
                        new_data[j * SS + laneid + i * 32] = ((laneid + i * 32 + k * SS) < dim ? data[
                                new_nn[j] * dim + laneid + i * 32 + k * SS] : (half{}));
                    }
                }
                for (unsigned j = threadIdx.y; j < old_num; j += blockDim.y) {
                    for (unsigned i = 0; i < (SS) / 32; i++) {
                        old_data[j * SS + laneid + i * 32] = ((laneid + i * 32 + k * SS) < dim ? data[
                                old_nn[j] * dim + laneid + i * 32 + k * SS] : (half{}));
                    }
                }
                __syncthreads();
                if (warp_id_x * BLK_H < new_num && warp_id_y * BLK_H < old_num) {
                    for (unsigned j = 0; j < (min(SS, dim - k * SS) + BLK_W - 1) / BLK_W; j++) {
                        wmma::load_matrix_sync(a_frag, new_data + warp_id_x * SS * BLK_H + j * BLK_W, SS);
                        wmma::load_matrix_sync(b_frag, old_data + warp_id_y * SS * BLK_H + j * BLK_W, SS);
                        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                    }
                }
                __syncthreads();
            }
            if (warp_id_x * BLK_H < new_num && warp_id_y * BLK_H < old_num) {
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
                unsigned min_ele_id1, min_ele_id2;
                float min_ele_val1, min_ele_val2;

                // find the local nearest candidates
                min_ele_id1 = (acc_frag.x[0] < acc_frag.x[1] ? old_nn[warp_id_y * BLK_W + (laneid % 4) * 2] : old_nn[
                        warp_id_y * BLK_W + (laneid % 4) * 2 + 1]);
                min_ele_val1 = min(acc_frag.x[0], acc_frag.x[1]);
                min_ele_id1 = (min_ele_val1 < acc_frag.x[4] ? min_ele_id1 : old_nn[warp_id_y * BLK_W +
                                                                                   (laneid % 4) * 2 +
                                                                                   8]);
                min_ele_val1 = min(min_ele_val1, acc_frag.x[4]);
                min_ele_id1 = (min_ele_val1 < acc_frag.x[5] ? min_ele_id1 : old_nn[warp_id_y * BLK_W +
                                                                                   (laneid % 4) * 2 +
                                                                                   9]);
                min_ele_val1 = min(min_ele_val1, acc_frag.x[5]);

                min_ele_id2 = (acc_frag.x[2] < acc_frag.x[3] ? old_nn[warp_id_y * BLK_W + (laneid % 4) * 2] : old_nn[
                        warp_id_y * BLK_W + (laneid % 4) * 2 + 1]);
                min_ele_val2 = min(acc_frag.x[2], acc_frag.x[3]);
                min_ele_id2 = (min_ele_val2 < acc_frag.x[6] ? min_ele_id2 : old_nn[warp_id_y * BLK_W +
                                                                                   (laneid % 4) * 2 +
                                                                                   8]);
                min_ele_val2 = min(min_ele_val2, acc_frag.x[6]);
                min_ele_id2 = (min_ele_val2 < acc_frag.x[7] ? min_ele_id2 : old_nn[warp_id_y * BLK_W +
                                                                                   (laneid % 4) * 2 +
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
                        if (min_ele_val1 < nei_distance[new_nn[warp_id_x * BLK_H + laneid / 4] * K + K - 1] &&
                            reverse_num[new_nn[warp_id_x * BLK_H + laneid / 4]] < N_REV) {
                            id_tmp = atomicAdd(&reverse_num[new_nn[warp_id_x * BLK_H + laneid / 4]], 1);
                            if (id_tmp < N_REV) {
                                reverse_graph[new_nn[warp_id_x * BLK_H + laneid / 4] * N_REV +
                                              id_tmp] = min_ele_id1;
                                reverse_distance[new_nn[warp_id_x * BLK_H + laneid / 4] * N_REV +
                                                 id_tmp] = min_ele_val1;
                            }
                        }
                    }
                    if (warp_id_x * BLK_H + laneid / 4 + 8 < new_num && min_ele_val2 < INF_DIS) {
                        if (min_ele_val2 < nei_distance[new_nn[warp_id_x * BLK_H + laneid / 4 + 8] * K + K - 1] &&
                            reverse_num[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]] < N_REV) {
                            id_tmp = atomicAdd(&reverse_num[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]], 1);
                            if (id_tmp < N_REV) {
                                reverse_graph[new_nn[warp_id_x * BLK_H + laneid / 4 + 8] * N_REV +
                                              id_tmp] = min_ele_id2;
                                reverse_distance[new_nn[warp_id_x * BLK_H + laneid / 4 + 8] * N_REV +
                                                 id_tmp] = min_ele_val2;
                            }
                        }
                    }
                }
                min_ele_id1 = (acc_frag.x[0] < acc_frag.x[2] ? new_nn[warp_id_x * BLK_H + laneid / 4] : new_nn[
                        warp_id_x * BLK_H + laneid / 4 + 8]);
                min_ele_val1 = min(acc_frag.x[0], acc_frag.x[2]);
                min_ele_id2 = (acc_frag.x[1] < acc_frag.x[3] ? new_nn[warp_id_x * BLK_H + laneid / 4] : new_nn[
                        warp_id_x * BLK_H + laneid / 4 + 8]);
                min_ele_val2 = min(acc_frag.x[1], acc_frag.x[3]);
#pragma unroll
                for (unsigned i = 16; i >= 4; i >>= 1) {
                    tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val1, i);
                    tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id1, i);
                    min_ele_id1 = (min_ele_val1 < tmp_val1 ? min_ele_id1 : tmp_id1);
                    min_ele_val1 = min(min_ele_val1, tmp_val1);
                }
#pragma unroll
                for (unsigned i = 16; i >= 4; i >>= 1) {
                    tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val2, i);
                    tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id2, i);
                    min_ele_id2 = (min_ele_val2 < tmp_val1 ? min_ele_id2 : tmp_id1);
                    min_ele_val2 = min(min_ele_val2, tmp_val1);
                }

                if (laneid / 4 == 0) {
                    unsigned id_tmp;
                    if (warp_id_y * BLK_H + (laneid % 4) * 2 < old_num && min_ele_val1 < INF_DIS) {
                        if (min_ele_val1 < nei_distance[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2] * K + K - 1] &&
                            reverse_num[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2]] < N_REV) {
                            id_tmp = atomicAdd(&reverse_num[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2]], 1);
                            if (id_tmp < N_REV) {
                                reverse_graph[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2] * N_REV +
                                              id_tmp] = min_ele_id1;
                                reverse_distance[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2] * N_REV +
                                                 id_tmp] = min_ele_val1;
                            }
                        }
                    }
                    if (warp_id_y * BLK_H + (laneid % 4) * 2 + 1 < old_num && min_ele_val2 < INF_DIS) {
                        if (min_ele_val2 < nei_distance[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 1] * K + K - 1] &&
                            reverse_num[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 1]] < N_REV) {
                            id_tmp = atomicAdd(&reverse_num[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 1]], 1);
                            if (id_tmp < N_REV) {
                                reverse_graph[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 1] * N_REV +
                                              id_tmp] = min_ele_id2;
                                reverse_distance[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 1] * N_REV +
                                                 id_tmp] = min_ele_val2;
                            }
                        }
                    }
                }
                min_ele_id1 = (acc_frag.x[4] < acc_frag.x[6] ? new_nn[warp_id_x * BLK_H + laneid / 4] : new_nn[
                        warp_id_x * BLK_H + laneid / 4 + 8]);
                min_ele_val1 = min(acc_frag.x[4], acc_frag.x[6]);

                min_ele_id2 = (acc_frag.x[5] < acc_frag.x[7] ? new_nn[warp_id_x * BLK_H + laneid / 4] : new_nn[
                        warp_id_x * BLK_H + laneid / 4 + 8]);
                min_ele_val2 = min(acc_frag.x[5], acc_frag.x[7]);

#pragma unroll
                for (unsigned i = 16; i >= 4; i >>= 1) {
                    tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val1, i);
                    tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id1, i);
                    min_ele_id1 = (min_ele_val1 < tmp_val1 ? min_ele_id1 : tmp_id1);
                    min_ele_val1 = min(min_ele_val1, tmp_val1);
                }
#pragma unroll
                for (unsigned i = 16; i >= 4; i >>= 1) {
                    tmp_val1 = __shfl_down_sync(0xffffffff, min_ele_val2, i);
                    tmp_id1 = __shfl_down_sync(0xffffffff, min_ele_id2, i);
                    min_ele_id2 = (min_ele_val2 < tmp_val1 ? min_ele_id2 : tmp_id1);
                    min_ele_val2 = min(min_ele_val2, tmp_val1);
                }
                if (laneid / 4 == 0) {
                    unsigned id_tmp;
                    if (warp_id_y * BLK_H + (laneid % 4) * 2 + 8 < old_num && min_ele_val1 < INF_DIS) {
                        if (min_ele_val1 < nei_distance[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 8] * K + K - 1] &&
                            reverse_num[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 8]] < N_REV) {
                            id_tmp = atomicAdd(&reverse_num[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 8]], 1);
                            if (id_tmp < N_REV) {
                                reverse_graph[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 8] * N_REV +
                                              id_tmp] = min_ele_id1;
                                reverse_distance[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 8] * N_REV +
                                                 id_tmp] = min_ele_val1;
                            }
                        }
                    }

                    if (warp_id_y * BLK_H + (laneid % 4) * 2 + 9 < old_num && min_ele_val2 < INF_DIS) {
                        if (min_ele_val2 < nei_distance[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 9] * K + K - 1] &&
                            reverse_num[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 9]] < N_REV) {
                            id_tmp = atomicAdd(&reverse_num[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 9]], 1);
                            if (id_tmp < N_REV) {
                                reverse_graph[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 9] * N_REV +
                                              id_tmp] = min_ele_id2;
                                reverse_distance[old_nn[warp_id_y * BLK_H + (laneid % 4) * 2 + 9] * N_REV +
                                                 id_tmp] = min_ele_val2;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
        wmma::fill_fragment(acc_frag, float{});
        if (old_num) { // 可以复用之前结尾的结果
            if (warp_id_x <= warp_id_y && warp_id_y * BLK_H < new_num) {
#pragma unroll
                for (unsigned j = 0; j < (SS) / BLK_W; j++) {
                    wmma::load_matrix_sync(a_frag, new_data + warp_id_x * SS * BLK_H + j * BLK_W, SS);
                    wmma::load_matrix_sync(b_frag, new_data + warp_id_y * SS * BLK_H + j * BLK_W, SS);
                    wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                }
            }
            for (unsigned k = 0; k < (dim + SS - 1) / (SS) - 1; k++) {
                for (unsigned j = threadIdx.y; j < new_num; j += blockDim.y) {
#pragma unroll
                    for (unsigned i = 0; i < (SS) / 32; i++) {
                        new_data[j * SS + laneid + i * 32] = ((laneid + i * 32 + k * SS) < dim ? data[
                                new_nn[j] * dim + laneid + i * 32 + k * SS] : (half{}));
                    }
                }
                __syncthreads();
                if (warp_id_x <= warp_id_y && warp_id_y * BLK_H < new_num) {
#pragma unroll
                    for (unsigned j = 0; j < (SS) / BLK_W; j++) {
                        wmma::load_matrix_sync(a_frag, new_data + warp_id_x * SS * BLK_H + j * BLK_W, SS);
                        wmma::load_matrix_sync(b_frag, new_data + warp_id_y * SS * BLK_H + j * BLK_W, SS);
                        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                    }
                }
                __syncthreads();
            }
        } else {
            for (unsigned i = tid; i < SAMPLE * 2 * SS; i += blockDim.x * blockDim.y) {
                new_data[i] = half{};
            }
            __syncthreads();
            for (unsigned k = 0; k < (dim + SS - 1) / (SS); k++) {
                for (unsigned j = threadIdx.y; j < new_num; j += blockDim.y) {
#pragma unroll
                    for (unsigned i = 0; i < (SS) / 32; i++) {
                        new_data[j * SS + laneid + i * 32] = ((laneid + i * 32 + k * SS) < dim ? data[
                                new_nn[j] * dim + laneid + i * 32 + k * SS] : (half{}));
                    }
                }
                __syncthreads();
                if (warp_id_x <= warp_id_y && warp_id_y * BLK_H < new_num) {
                    if (k < (dim + SS - 1) / (SS) - 1 || dim % SS == 0) {
#pragma unroll
                        for (unsigned j = 0; j < (SS) / BLK_W; j++) {
                            wmma::load_matrix_sync(a_frag, new_data + warp_id_x * SS * BLK_H + j * BLK_W, SS);
                            wmma::load_matrix_sync(b_frag, new_data + warp_id_y * SS * BLK_H + j * BLK_W, SS);
                            wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                        }
                    } else {
                        for (unsigned j = 0; j < (min(SS, dim - k * SS) + BLK_W - 1) / BLK_W; j++) {
                            wmma::load_matrix_sync(a_frag, new_data + warp_id_x * SS * BLK_H + j * BLK_W, SS);
                            wmma::load_matrix_sync(b_frag, new_data + warp_id_y * SS * BLK_H + j * BLK_W, SS);
                            wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                        }
                    }
                }
                __syncthreads();
            }
        }
        if (warp_id_x <= warp_id_y && warp_id_y * BLK_H < new_num) {
            if (warp_id_x < warp_id_y) {
                acc_frag.x[0] = (warp_id_y * BLK_W + (laneid % 4) * 2 < new_num)
                                ? (data_power[new_nn[warp_id_x * BLK_H + laneid / 4]] +
                                   data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2]] - 2 * acc_frag.x[0])
                                : FLT_MAX;
                acc_frag.x[1] = (warp_id_y * BLK_W + (laneid % 4) * 2 + 1 < new_num)
                                ? (data_power[new_nn[warp_id_x * BLK_H + laneid / 4]] +
                                   data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 1]] - 2 * acc_frag.x[1])
                                : FLT_MAX;
                acc_frag.x[2] = (warp_id_y * BLK_W + (laneid % 4) * 2 < new_num)
                                ? (data_power[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]] +
                                   data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2]] - 2 * acc_frag.x[2])
                                : FLT_MAX;
                acc_frag.x[3] = (warp_id_y * BLK_W + (laneid % 4) * 2 + 1 < new_num)
                                ? (data_power[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]] +
                                   data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 1]] - 2 * acc_frag.x[3])
                                : FLT_MAX;
                acc_frag.x[4] = (warp_id_y * BLK_W + (laneid % 4) * 2 + 8 < new_num)
                                ? (data_power[new_nn[warp_id_x * BLK_H + laneid / 4]] +
                                   data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 8]] - 2 * acc_frag.x[4])
                                : FLT_MAX;
                acc_frag.x[5] = (warp_id_y * BLK_W + (laneid % 4) * 2 + 9 < new_num)
                                ? (data_power[new_nn[warp_id_x * BLK_H + laneid / 4]] +
                                   data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 9]] - 2 * acc_frag.x[5])
                                : FLT_MAX;
                acc_frag.x[6] = (warp_id_y * BLK_W + (laneid % 4) * 2 + 8 < new_num)
                                ? (data_power[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]] +
                                   data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 8]] - 2 * acc_frag.x[6])
                                : FLT_MAX;
                acc_frag.x[7] = (warp_id_y * BLK_W + (laneid % 4) * 2 + 9 < new_num)
                                ? (data_power[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]] +
                                   data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 9]] - 2 * acc_frag.x[7])
                                : FLT_MAX;
            } else {
                acc_frag.x[0] = (warp_id_x * BLK_H + laneid / 4 < new_num &&
                                 warp_id_y * BLK_W + (laneid % 4) * 2 < new_num &&
                                 laneid / 4 != (laneid % 4) * 2)
                                ? (data_power[new_nn[warp_id_x * BLK_H + laneid / 4]] +
                                   data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2]] - 2 * acc_frag.x[0])
                                : FLT_MAX;
                acc_frag.x[1] = (warp_id_x * BLK_H + laneid / 4 < new_num &&
                                 warp_id_y * BLK_W + (laneid % 4) * 2 + 1 < new_num &&
                                 laneid / 4 != (laneid % 4) * 2 + 1)
                                ? (data_power[new_nn[warp_id_x * BLK_H + laneid / 4]] +
                                   data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 1]] - 2 * acc_frag.x[1])
                                : FLT_MAX;
                acc_frag.x[2] = (warp_id_x * BLK_H + laneid / 4 + 8 < new_num &&
                                 warp_id_y * BLK_W + (laneid % 4) * 2 < new_num &&
                                 laneid / 4 + 8 != (laneid % 4) * 2)
                                ? (data_power[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]] +
                                   data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2]] - 2 * acc_frag.x[2])
                                : FLT_MAX;
                acc_frag.x[3] = (warp_id_x * BLK_H + laneid / 4 + 8 < new_num &&
                                 warp_id_y * BLK_W + (laneid % 4) * 2 + 1 < new_num &&
                                 laneid / 4 + 8 != (laneid % 4) * 2 + 1)
                                ? (data_power[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]] +
                                   data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 1]] - 2 * acc_frag.x[3])
                                : FLT_MAX;
                acc_frag.x[4] = (warp_id_x * BLK_H + laneid / 4 < new_num &&
                                 warp_id_y * BLK_W + (laneid % 4) * 2 + 8 < new_num &&
                                 laneid / 4 != (laneid % 4) * 2 + 8)
                                ? (data_power[new_nn[warp_id_x * BLK_H + laneid / 4]] +
                                   data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 8]] - 2 * acc_frag.x[4])
                                : FLT_MAX;
                acc_frag.x[5] = (warp_id_x * BLK_H + laneid / 4 < new_num &&
                                 warp_id_y * BLK_W + (laneid % 4) * 2 + 9 < new_num &&
                                 laneid / 4 != (laneid % 4) * 2 + 9)
                                ? (data_power[new_nn[warp_id_x * BLK_H + laneid / 4]] +
                                   data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 9]] - 2 * acc_frag.x[5])
                                : FLT_MAX;
                acc_frag.x[6] = (warp_id_x * BLK_H + laneid / 4 + 8 < new_num &&
                                 warp_id_y * BLK_W + (laneid % 4) * 2 + 8 < new_num &&
                                 laneid / 4 + 8 != (laneid % 4) * 2 + 8)
                                ? (data_power[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]] +
                                   data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 8]] - 2 * acc_frag.x[6])
                                : FLT_MAX;
                acc_frag.x[7] = (warp_id_x * BLK_H + laneid / 4 + 8 < new_num &&
                                 warp_id_y * BLK_W + (laneid % 4) * 2 + 9 < new_num &&
                                 laneid / 4 + 8 != (laneid % 4) * 2 + 9)
                                ? (data_power[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]] +
                                   data_power[new_nn[warp_id_y * BLK_W + (laneid % 4) * 2 + 9]] - 2 * acc_frag.x[7])
                                : FLT_MAX;
            }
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
                if (warp_id_x * BLK_H + laneid / 4 < new_num && min_ele_val1 < FLT_MAX) {
                    if (min_ele_val1 < nei_distance[new_nn[warp_id_x * BLK_H + laneid / 4] * K + K - 1] &&
                        reverse_num[new_nn[warp_id_x * BLK_H + laneid / 4]] < N_REV) {
                        id_tmp = atomicAdd(&reverse_num[new_nn[warp_id_x * BLK_H + laneid / 4]], 1);
                        if (id_tmp < N_REV) {
                            reverse_graph[new_nn[warp_id_x * BLK_H + laneid / 4] * N_REV + id_tmp] = min_ele_id1;
                            reverse_distance[new_nn[warp_id_x * BLK_H + laneid / 4] * N_REV +
                                             id_tmp] = min_ele_val1;
                        }
                    }
                    if (warp_id_x != warp_id_y) {
                        if (min_ele_val1 < nei_distance[min_ele_id1 * K + K - 1] &&
                            reverse_num[min_ele_id1] < N_REV) {
                            id_tmp = atomicAdd(&reverse_num[min_ele_id1], 1);
                            if (id_tmp < N_REV) {
                                reverse_graph[min_ele_id1 * N_REV + id_tmp] = new_nn[warp_id_x * BLK_H +
                                                                                     laneid / 4];
                                reverse_distance[min_ele_id1 * N_REV + id_tmp] = min_ele_val1;
                            }
                        }
                    }
                }

                if (warp_id_x * BLK_H + laneid / 4 + 8 < new_num && min_ele_val2 < FLT_MAX) {
                    if (min_ele_val2 < nei_distance[new_nn[warp_id_x * BLK_H + laneid / 4 + 8] * K + K - 1] &&
                        reverse_num[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]] < N_REV) {
                        id_tmp = atomicAdd(&reverse_num[new_nn[warp_id_x * BLK_H + laneid / 4 + 8]], 1);
                        if (id_tmp < N_REV) {
                            reverse_graph[new_nn[warp_id_x * BLK_H + laneid / 4 + 8] * N_REV +
                                          id_tmp] = min_ele_id2;
                            reverse_distance[new_nn[warp_id_x * BLK_H + laneid / 4 + 8] * N_REV +
                                             id_tmp] = min_ele_val2;
                        }
                    }
                    if (warp_id_x != warp_id_y) {
                        if (min_ele_val2 < nei_distance[min_ele_id2 * K + K - 1] &&
                            reverse_num[min_ele_id2] < N_REV) {
                            id_tmp = atomicAdd(&reverse_num[min_ele_id2], 1);
                            if (id_tmp < N_REV) {
                                reverse_graph[min_ele_id2 * N_REV + id_tmp] = new_nn[warp_id_x * BLK_H +
                                                                                     laneid / 4 + 8];
                                reverse_distance[min_ele_id2 * N_REV + id_tmp] = min_ele_val2;
                            }
                        }
                    }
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
     blockDim.x=32!!
*/
    template<unsigned N_REV>
    __global__ void
    nn_descent_opt_merge(unsigned *graph, const unsigned *__restrict__ reverse_graph, float *nei_distance,
                         const float *__restrict__ reverse_distance, uint8_t *nei_visit,
                         const unsigned *__restrict__ reverse_num, unsigned K) {
        __shared__ unsigned new_list_shared[N_REV], new_list2[N_REV], nei_list_shared[MAX_K];
        __shared__ float new_dist_shared[N_REV], nei_dist_shared[MAX_K];
        __shared__ bool nei_visit_shared[MAX_K], new_nei_visit_shared[MAX_K];
        auto block = cg::this_thread_block();
        unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = block.thread_rank();
        float min_ele = nei_distance[bid * K + K - 1];
        __shared__ unsigned dup_num;
        if (tid == 0) dup_num = 0;
        __syncthreads();
        unsigned new_num = min(N_REV, reverse_num[bid]);
        for (unsigned i = tid; i < new_num; i += block.size()) {
            if (reverse_distance[bid * N_REV + i] < min_ele) {
                unsigned mask = __activemask();
                unsigned id_tmp = __popc(mask << (31 - laneid)) - 1;
                unsigned t;
                if (laneid == __ffs(mask) - 1) {
                    t = atomicAdd(&dup_num, __popc(mask));
                }
                id_tmp += __shfl_sync(mask, t, __ffs(mask) - 1, 32);
                new_list_shared[id_tmp] = reverse_graph[bid * N_REV + i];
                new_dist_shared[id_tmp] = reverse_distance[bid * N_REV + i];
            }
        }
        for (unsigned i = tid; i < NUM_ITER(K, 8); i += blockDim.x * blockDim.y) {
            auto val = nei_visit[bid * NUM_ITER(K, 8) + i];
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                new_nei_visit_shared[i * 8 + j] = nei_visit_shared[i * 8 + j] = val & (1 << j);
            }
        }
        for (unsigned i = tid; i < K; i += block.size()) {
            nei_dist_shared[i] = nei_distance[bid * K + i];
            nei_list_shared[i] = graph[bid * K + i];
        }

        for (unsigned i = tid; i < N_REV; i += block.size()) {
            new_list2[i] = 0;
        }

        __syncthreads();
        bitonic_sort(dup_num, new_list_shared, new_dist_shared, block);
        for (unsigned i = tid + 1; i < dup_num; i += block.size()) {
            if (new_list_shared[i] == new_list_shared[i - 1] || new_list_shared[i] == bid ||
                new_list_shared[i] >= gridDim.x) {
                new_list2[i] = K;
                new_dist_shared[i] = INF_DIS;
            }
        }
        if (tid == 0 && (new_list_shared[0] == bid || new_list_shared[0] >= gridDim.x)) {
            new_list2[0] = K;
            new_dist_shared[0] = INF_DIS;
        }
        __syncthreads();

        // if(bid == 0 && tid == 0) printf("Dup: %d %d\n", dup_num, it);

        for (unsigned i = tid; i < dup_num; i += block.size()) {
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

        bitonic_sort(dup_num, tid, new_dist_shared, new_list_shared, new_list2);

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
                    new_nei_visit_shared[res_id] = visit_reg;
                }
            }
            for (unsigned i = tid; i < NUM_ITER(K, 8); i += block.size()) {
                uint8_t val = 0;
#pragma unroll
                for (unsigned j = 0; j < 8; ++j) {
                    if (new_nei_visit_shared[i * 8 + j]) {
                        val |= (1 << j);
                    }
                }
                nei_visit[bid * NUM_ITER(K, 8) + i] = val;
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
            if (tmp_id < RESERVENUM) {
                reverse_graph_dev[to_add * RESERVENUM + tmp_id] = bid;
                reverse_distance[to_add * RESERVENUM + tmp_id] = nei_distance[bid * K + i];
            }
        }
    }

    __global__ void
    reset_visit_reversenum(unsigned *reverse_graph, uint8_t *nei_visit, unsigned *reverse_num, unsigned K) {
        unsigned bid = blockIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
        for (unsigned i = tid; i < RESERVENUM; i += blockDim.x * blockDim.y) {
            if (i < NUM_ITER(K, 8)) {
                nei_visit[bid * NUM_ITER(K, 8) + i] = 0;
            }
            if (reverse_graph[bid * RESERVENUM + i] >= gridDim.x) reverse_graph[bid * RESERVENUM + i] = 0;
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
     blockDim(32, MAX_P / 32, 1)  512/32=16
*/
    template<bool REVERSE_ORDER = false>
    __global__ void
    sample_kernel6(unsigned *graph, unsigned *reverse_graph, const half *__restrict__ values, float *nei_distance,
                   float *reverse_distance, uint8_t *nei_visit, unsigned *reverse_num, unsigned DIM, unsigned K) {
        auto block = cg::this_thread_block();
        unsigned bid = (REVERSE_ORDER ? (gridDim.x - blockIdx.x - 1)
                                      : blockIdx.x), laneid = threadIdx.x, tid = block.thread_rank();
        unsigned tmp_it = threadIdx.y / 4;
        __shared__ unsigned fetch_ids[4];
        __shared__ int lock;
        __shared__ unsigned new_list_shared[MAX_P], nei_list_shared[MAX_K], new_list2[MAX_P];
        __shared__ float new_dist_shared[MAX_P], nei_dist_shared[MAX_K], new_dist2[MAX_P];
        __shared__ bool nei_visit_shared[MAX_K], new_nei_visit_shared[MAX_K];
        __shared__ half4 tmp_val_sha[MAX_DIM / 4];
        if (tid == 0) lock = 1;
        for (unsigned i = tid; i < NUM_ITER(K, 8); i += block.size()) {
            auto val = nei_visit[bid * NUM_ITER(K, 8) + i];
#pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                nei_visit_shared[i * 8 + j] = val & (1 << j);
            }
        }
        __syncthreads();
        // sample new candidates  获取前4个false
        if (threadIdx.y == 0) {
            unsigned j = 0;
            if (threadIdx.x < 4) { fetch_ids[threadIdx.x] = ~0u; }
            for (unsigned i = 0; i < K; i += 32) {
                bool flag = (i + threadIdx.x < K) ? !nei_visit_shared[i + threadIdx.x] : false;
                bool mask = __ballot_sync(~0u, flag);
                while (mask && j < 4) {
                    unsigned t = __ffs(mask) - 1;
                    mask -= (1 << t);
                    if (threadIdx.x == 0) {
                        fetch_ids[j] = i + t;
                        nei_visit_shared[i + t] = true;
                    }
                    ++j;
                }
            }
            if (j < 4 && threadIdx.x < 4) {
                if (!__any_sync(0b1111, fetch_ids[threadIdx.x] == 0)) {
                    if (threadIdx.x == 0) {
                        fetch_ids[j] = 0;
                    }
                    ++j;
                }
                if (j < 4) {
                    for (unsigned t = (fetch_ids[0] + 1) % K; j < 4; t = (t + 1) % K) {
                        if (__all_sync(0b1111, fetch_ids[threadIdx.x] != t)) {
                            if (threadIdx.x == 0) { fetch_ids[j] = t; }
                            ++j;
                        }
                    }
                }
            }
        }

        __syncthreads();
        tmp_it = fetch_ids[threadIdx.y / 4];

        unsigned samp_id = graph[bid * K + tmp_it];
        if (threadIdx.y % 4 < 2) { //0 1 4 5 7 8 12 13
            new_list_shared[tid] = (laneid + (threadIdx.y % 4) * 32 < K) ? graph[samp_id * K + laneid +
                                                                                 (threadIdx.y % 4) * 32] : ~0u;
        } else {
            new_list_shared[tid] = (laneid + (threadIdx.y % 4 - 2) * 32 < min(RESERVENUM, reverse_num[samp_id]))
                                   ? reverse_graph[
                                           samp_id * RESERVENUM + laneid + (threadIdx.y % 4 - 2) * 32] : ~0u;
        }

        // sort (and remove duplicates)

        for (unsigned i = tid; i < K; i += block.size()) {
            new_list2[i] = graph[bid * K + i];
        }

        // remove duplicate candidates
        bitonic_sort(MAX_P, new_list_shared, block);
        bitonic_sort(K, new_list2, block);

        for (unsigned i = tid + 1; i < MAX_P; i += block.size()) {
            new_dist_shared[i] = (new_list_shared[i] == new_list_shared[i - 1] || new_list_shared[i] == bid ||
                                  new_list_shared[i] >= gridDim.x) ? INF_DIS : 0.0f;
        }
        if (tid == 0) {
            new_dist_shared[0] = (new_list_shared[0] == bid || new_list_shared[0] >= gridDim.x) ? INF_DIS : 0.0f;
        }
        __syncthreads();
        for (unsigned i = tid; i < MAX_P; i += block.size()) {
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
        for (unsigned i = tid; i < (DIM / 4); i += block.size()) {
            tmp_val_sha[i] = Load(&values[bid * DIM + 4 * i]);
        }
        __syncthreads();
#pragma unroll 8
        for (unsigned i = threadIdx.y; i < MAX_P; i += blockDim.y) {
            if (new_dist_shared[i] < 1.0) {
                half2 val_res;
                val_res.x = 0.0;
                val_res.y = 0.0;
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
        for (unsigned i = tid; i < MAX_P; i += block.size()) { // 暂存在new_list2，原本graph中的数据失效
            new_list2[i] = new_list_shared[i];
            new_dist2[i] = new_dist_shared[i];
        }

        // merge
        // sort (and remove duplicates)

        float min_ele = nei_distance[bid * K + K - 1];
        __shared__ unsigned dup_num;
        if (tid == 0) dup_num = 0;
        __syncthreads();

        for (unsigned i = tid; i < MAX_P; i += block.size()) { // 数据拷贝回new_list_shared 但是致密排列
            if (new_dist2[i] < min_ele) {
                unsigned mask = __activemask();
                unsigned id_tmp = __popc(mask << (31 - laneid)) - 1;
                unsigned t;
                if (laneid == __ffs(mask) - 1) {
                    t = atomicAdd(&dup_num, __popc(mask));
                }
                id_tmp += __shfl_sync(mask, t, __ffs(mask) - 1, 32);
                new_list_shared[id_tmp] = new_list2[i];
                new_dist_shared[id_tmp] = new_dist2[i];
            }
        }

        for (unsigned i = tid; i < K; i += block.size()) { // 加载graph
            nei_dist_shared[i] = nei_distance[bid * K + i];
            nei_list_shared[i] = graph[bid * K + i];
            new_nei_visit_shared[i] = 0;
        }
        __syncthreads();

        for (unsigned i = tid; i < dup_num; i += block.size()) {
            float val = new_dist_shared[i]; // 待插入的元素的距离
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

        bitonic_sort(dup_num, tid, new_dist_shared, new_list_shared, new_list2);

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
                    new_nei_visit_shared[res_id] = visit_reg;
                    unsigned tmp_id = atomicAdd(&reverse_num[id_reg], 1);
                    if (tmp_id < RESERVENUM) {
                        reverse_graph[id_reg * RESERVENUM + tmp_id] = bid;
                        reverse_distance[id_reg * RESERVENUM + tmp_id] = val;
                    } else {
                        if (val < reverse_distance[id_reg * RESERVENUM + (tmp_id % RESERVENUM)]) {
                            reverse_graph[id_reg * RESERVENUM + tmp_id % RESERVENUM] = bid;
                            reverse_distance[id_reg * RESERVENUM + (tmp_id % RESERVENUM)] = val;
                        }
                    }
                }
            }
            for (unsigned i = tid; i < NUM_ITER(K, 8); i += block.size()) {
                uint8_t val = 0;
#pragma unroll
                for (unsigned j = 0; j < 8; ++j) {
                    if (new_nei_visit_shared[i * 8 + j]) {
                        val |= (1 << j);
                    }
                }
                nei_visit[bid * NUM_ITER(K, 8) + i] = val;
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
    merge_reverse_plus(unsigned *graph, const unsigned *__restrict__ reverse_graph, float *nei_distance,
                       const float *__restrict__ reverse_distance, unsigned *reverse_num, unsigned K) {
        __shared__ unsigned graph_nei[MAX_K], reverse_nei[RESERVENUM], new_list2[MAX_K];
        __shared__ float graph_nei_dist[MAX_K], reverse_nei_dist[RESERVENUM];
        auto block = cg::this_thread_block();
        unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = block.thread_rank();
        unsigned reverse_act_num = min(RESERVENUM, reverse_num[bid]);
        for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
            graph_nei[i] = graph[bid * K + i];
            graph_nei_dist[i] = nei_distance[bid * K + i];
        }
        for (unsigned i = tid; i < reverse_act_num; i += blockDim.x * blockDim.y) {
            reverse_nei[i] = reverse_graph[bid * RESERVENUM + i];
            reverse_nei_dist[i] = reverse_distance[bid * RESERVENUM + i];
        }
        __syncthreads();
        bitonic_sort(reverse_act_num, reverse_nei, reverse_nei_dist, block);
//        bitonic_sort_by_id(reverse_nei_dist, reverse_nei, reverse_act_num);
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
        for (unsigned i = tid; i < reverse_act_num; i += block.size()) {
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
        bitonic_sort(reverse_act_num, tid, reverse_nei_dist, reverse_nei, new_list2);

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

    template<typename T>
    __global__ void fill(size_t n, T value, T *arr) {
        size_t gap = blockDim.x * blockDim.y * blockDim.z;
        size_t id = blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.x * gridDim.y;
        id *= gap;
        id += threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
        gap *= gridDim.x * gridDim.y * gridDim.z;
        for (; id < n; id += gap) {
            arr[id] = value;
        }
    }

    __forceinline__ __device__ float warp_l2_dist(unsigned laneid, unsigned dim, const half *x, const half *y) {
        half2 val;
        val.x = 0.0;
        val.y = 0.0;
        for (unsigned i = laneid; i < dim / 2; i += 32) {
            half2 v = __hsub2(reinterpret_cast<const half2 *>(x)[i], reinterpret_cast<const half2 *>(y)[i]);
            val = __hfma2(v, v, val);
        }
        float f = __half2float(val.x) + __half2float(val.y);
#pragma unroll
        for (unsigned lane_mask = 16; lane_mask > 0; lane_mask >>= 1) {
            f += __shfl_down_sync(0xffff'ffff, f, lane_mask, 32);
        }
        return __shfl_sync(0xffff'ffff, f, 0, 32);
    }

    __forceinline__ __device__ float warp_ip_dist(unsigned laneid, unsigned dim, const half *x, const half *y) {
        half2 val{};
        for (unsigned i = laneid; i < dim / 2; i += 32) {
            val = __hfma2(reinterpret_cast<const half2 *>(x)[i], reinterpret_cast<const half2 *>(y)[i], val);
        }
        float f = __half2float(val.x) + __half2float(val.y);
#pragma unroll
        for (unsigned lane_mask = 16; lane_mask > 0; lane_mask >>= 1) {
            f += __shfl_down_sync(0xffff'ffff, f, lane_mask, 32);
        }
        return __shfl_sync(0xffff'ffff, f, 0, 32);

    }

    // 从ep到tar的路径，tar也就是blockIdx.x. n是gridDim.x, ep是eps[blockIdx.x]
    // gridDim(n) blockDim(32,x)
    // 下面采用简化的计算方法。在smem中存储所有explored过的节点id；计算过距离但是还没有explored过的节点的id和距离cdd。每次explore的时候从cdd数组中选择元素
    // 每次explore之后要维持cdd的大小，维持在MAX_PATH_LEN就行
    // cdd按照dist升序排列，explored的顺序为插入顺序
    // path_id 每一行长度为MAX_PATH_L，第0个位置是ep，然后依次向后延伸到tar的二阶邻居停止。注意这里不是一阶邻居，是二阶邻居。！！空余的位置用-1补齐.
    // 所以说如果ep恰好是tar或着ep的一阶邻居是tar，那么实际上path_id全都写-1就行，因为这个查询路径的目的是后续pruning
    static_assert(MAX_PATH_L <= 32 && MAX_PATH_L > 1);

    __global__ void
    find_path(unsigned K, unsigned dim, const unsigned *__restrict__ eps, const unsigned *__restrict__ graph,
              const float *__restrict__ data_power, const half *__restrict__ data, int *path_id, float *path_distance) {
        __shared__ half qvec_shared[MAX_DIM];
        __shared__ unsigned cdd_id_shared[MAX_PATH_L * 2 + MAX_K];
        __shared__ float cdd_dist_shared[MAX_PATH_L * 2 + MAX_K];
        __shared__ unsigned cdd_parent_shared[MAX_PATH_L * 2 + MAX_K]; // 这个记录的不是节点的id，而是parent在explored_id_shared中的下标
        unsigned *const explored_id_shared = cdd_id_shared + MAX_PATH_L + MAX_K;
        unsigned *const explored_parend_shared =
                cdd_parent_shared + MAX_PATH_L + MAX_K;// 这个记录的不是节点的id，而是parent在explored_id_shared中的下标
        float *const explored_dist_shared = cdd_dist_shared + MAX_PATH_L + MAX_K;
        __shared__ unsigned explored_num_shared;
        __shared__ unsigned cdd_num_shared;
        __shared__ unsigned to_explore_id_shared;
        __shared__ unsigned tmp_cnt_shared;
        __shared__ bool reachFlag;
        __shared__ unsigned back_points[8];
        __shared__ float back_points_dist[8];
        auto block = cg::this_thread_block();
        unsigned tid = block.thread_rank();
        // load query vec
        float qvec_power = data_power[blockIdx.x];
        for (unsigned i = tid; i < dim; i += blockDim.x * blockDim.y) {
            qvec_shared[i] = data[blockIdx.x * dim + i];
        }
        for (unsigned i = tid; i < MAX_PATH_L + MAX_K; i += blockDim.x * blockDim.y) {
            cdd_id_shared[i] = -1;
            cdd_dist_shared[i] = FLT_MAX;
            cdd_parent_shared[i] = -1;
            if (i < MAX_PATH_L) {
                explored_id_shared[i] = -1;
                explored_parend_shared[i] = -1;
            }
        }
        {
            unsigned ep = eps[blockIdx.x];
            if (ep == blockIdx.x) {
//                if (tid == 0) {
//                    path_id[blockIdx.x * MAX_PATH_L] = 1;
//                }
                for (unsigned i = tid; i < MAX_PATH_L; i += blockDim.x * blockDim.y) {
                    path_id[blockIdx.x * MAX_PATH_L + i] = -1;
                    path_distance[blockIdx.x * MAX_PATH_L + i] = std::numeric_limits<float>::max();
                }
                return;
            }
            if (threadIdx.y == 0) {
                // 下面计算ep的距离
                float dist = warp_l2_dist(threadIdx.x, dim, data + ep * dim, qvec_shared);
                if (threadIdx.x == 0) {
                    explored_num_shared = 0;
//                    cdd_parent_shared[0] = -1;
                    cdd_id_shared[0] = ep;
                    cdd_num_shared = 1;
                    cdd_dist_shared[0] = dist;
                    reachFlag = false;
                }
            }
        }
        __syncthreads();
        for (unsigned it = 0; it < MAX_PATH_L - 1 && cdd_num_shared; ++it) {
//            现在to_explore_id_shared中装的就是需要explore的点的id。
//            下面首先需要把这个点移动到已经explored过的数组当中去
            unsigned cdd_num = cdd_num_shared - 1;
            if (tid == 0) {
                unsigned t = explored_num_shared;
                explored_id_shared[t] = to_explore_id_shared = cdd_id_shared[0];
                explored_parend_shared[t] = cdd_parent_shared[0];
                explored_dist_shared[t] = cdd_dist_shared[0];
                explored_num_shared = t + 1;
                if (cdd_num) {
                    cdd_id_shared[0] = cdd_id_shared[cdd_num];
                    cdd_dist_shared[0] = cdd_dist_shared[cdd_num];
                    cdd_parent_shared[0] = cdd_parent_shared[cdd_num];
                }
                tmp_cnt_shared = 0; // 用于记录待计算距离的nb的总数
            }
            __syncthreads();
            // 下面去遍历to explore的邻居，写入cdd_id_shared的PATH_LEN开始的位置
            assert(to_explore_id_shared < gridDim.x);
            bool flag = false;
            for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
                unsigned nb = graph[to_explore_id_shared * K + i];
                if (nb == blockIdx.x) { // 如果找到目标，那么to_explore_id_shared就是距离目标最近的一阶邻居
                    flag = true;
                    break;
                }
                if (nb == -1) { break; }
                bool skip = false;
                for (unsigned j = 0; j < cdd_num; ++j) {
                    if (cdd_id_shared[j] == nb) {
                        skip = true;
                        break;
                    }
                }
                if (!skip) {
                    for (unsigned j = 0; j < explored_num_shared; ++j) {
                        if (explored_id_shared[j] == nb) {
                            skip = true;
                            break;
                        }
                    }
                }
                if (!skip) {
                    unsigned pos = atomicAdd(&tmp_cnt_shared, 1);
                    cdd_id_shared[cdd_num + pos] = nb;
                }
            }
            flag = __any_sync(0xffff'ffff, flag);
            if (flag && threadIdx.x == 0) { reachFlag = true; }
            __syncthreads();
//            if (tid == 0 && blockIdx.x < 5000 && reachFlag) { printf("%d ", it); }
            if (reachFlag) { break; }
            // 下面计算距离，节点为cdd_id_shared[MAX_PATH_L]到cdd_id_shared[MAX_PATH_L+tmp_cnt_shared], 一共tmp_cnt_shared个
            for (unsigned i = threadIdx.y; i < tmp_cnt_shared; i += blockDim.y) {
                float dist = warp_l2_dist(threadIdx.x, dim, qvec_shared, data + cdd_id_shared[cdd_num + i] * dim);
                if (threadIdx.x == 0) {
                    cdd_dist_shared[cdd_num + i] = dist;
                    cdd_parent_shared[cdd_num + i] = explored_num_shared - 1; // 设置为explored_id中的下标。不是节点id
                }
            }
            cdd_num += tmp_cnt_shared;
            __syncthreads();
            bitonic_sort(cdd_num, tid, cdd_dist_shared, cdd_id_shared, cdd_parent_shared);
            cdd_num = min(cdd_num, MAX_PATH_L + 1);
            for (unsigned i = tid; i < MAX_PATH_L + K; i += blockDim.x * blockDim.y) {
                if (i > cdd_num) {
                    cdd_id_shared[i] = -1;
                    cdd_dist_shared[i] = FLT_MAX;
                    cdd_parent_shared[i] = -1;
                }
            }
            if (tid == 0) {
                cdd_num_shared = cdd_num;
            }
            __syncthreads();
        }
        unsigned ep = eps[blockIdx.x];
        if (to_explore_id_shared == ep) { return; }
        if (reachFlag) {
            if (tid == 0) {
                // 这里由0号线程,先暂时将path写入cdd_id_shared中，注意这里写入shared的顺序是从距离tar近到远，与最后写入global 的顺序相反
                unsigned l = 0;
                unsigned next_explored_idx = explored_parend_shared[explored_num_shared - 1];
                do {
                    cdd_dist_shared[l] = explored_dist_shared[next_explored_idx];
                    explored_dist_shared[next_explored_idx] = FLT_MAX;
                    cdd_id_shared[l++] = explored_id_shared[next_explored_idx];
                    explored_id_shared[next_explored_idx] = -1;
                    next_explored_idx = explored_parend_shared[next_explored_idx];
                } while (next_explored_idx != -1); // todo next_explored_idx>=0
                cdd_num_shared = l; // l 记录在cdd_num_shared
            }
            __syncthreads();
            auto cdd_num = cdd_num_shared;
            // 部分不在最有路径上的回溯点也要被添加，最多添加4个
            for (unsigned i = tid; i < MAX_PATH_L; i += blockDim.x * blockDim.y) {
                if (i < cdd_num) {
                    path_id[blockIdx.x * MAX_PATH_L + i] = cdd_id_shared[cdd_num - i - 1];
                    path_distance[blockIdx.x * MAX_PATH_L + i] = cdd_dist_shared[cdd_num - i - 1];
                } else {
                    path_id[blockIdx.x * MAX_PATH_L + i] = -1;
                    path_distance[blockIdx.x * MAX_PATH_L + i] = FLT_MAX;
                }
            }
            if (explored_num_shared > 1 && cdd_num < MAX_PATH_L) {
                __syncthreads();
                if (tid == 0) { cdd_num_shared = 0; }
                __syncthreads();
                for (unsigned i = tid; i < explored_num_shared - 1; i += blockDim.x * blockDim.y) {
                    if (explored_id_shared[i] >= 0 && explored_parend_shared[i] >= 0 &&
                        explored_id_shared[explored_parend_shared[i]] >= 0) {
                        auto pos = atomicAdd(&cdd_num_shared, 1);
                        cdd_id_shared[pos] = explored_id_shared[i];
                        cdd_dist_shared[pos] = explored_dist_shared[i];
                    }
                }
                __syncthreads();
                if (cdd_num_shared) {
                    bitonic_sort(cdd_num_shared, cdd_dist_shared, (unsigned *) cdd_id_shared, block);
                    __syncthreads();
                    if (tid < min(4, cdd_num_shared) && tid + cdd_num < MAX_PATH_L) {
                        path_id[blockIdx.x * MAX_PATH_L + cdd_num + tid] = cdd_id_shared[tid];
                        path_distance[blockIdx.x * MAX_PATH_L + cdd_num + tid] = cdd_dist_shared[tid];
                    }
                }
            }
        } else {
            for (unsigned i = 0; i < explored_num_shared; i += block.size()) {
                int id;
                float dist;
                if (i + tid < explored_num_shared) {
                    id = explored_id_shared[i + tid];
                    dist = explored_dist_shared[i + tid];
                }
                __syncthreads();
                if (i + tid < explored_num_shared) {
                    cdd_id_shared[cdd_num_shared + i + tid] = id;
                    cdd_dist_shared[cdd_num_shared + i + tid] = dist;
                }
            }
            __syncthreads();
            if (tid == 0) {
                cdd_num_shared += explored_num_shared;
            }
            __syncthreads();
            bitonic_sort(cdd_num_shared, cdd_dist_shared, cdd_id_shared, block);
            for (unsigned i = tid; i < MAX_PATH_L; i += block.size()) {
                if (i < cdd_num_shared) {
                    path_id[blockIdx.x * MAX_PATH_L + i] = cdd_id_shared[min(MAX_PATH_L, cdd_num_shared) - i - 1];
                    path_distance[blockIdx.x * MAX_PATH_L + i] = cdd_dist_shared[min(MAX_PATH_L, cdd_num_shared) - i -
                                                                                 1];
                } else {
                    path_id[blockIdx.x * MAX_PATH_L + i] = -1;
                    path_distance[blockIdx.x * MAX_PATH_L + i] = FLT_MAX;
                }
            }
        }
    }
    // 把path的sample结果转化为candidates以方便之后插入使用
    // reverse每一行元素个数为RESERVENUM
    __global__ void
    path_to_reverse_candidates(unsigned idx_path, unsigned n, const int *__restrict__ path_id, const float *path_dist,
                               unsigned *reverse_id, float *reverse_dist,
                               unsigned *reverse_num) {
        unsigned tid = threadIdx.x + blockDim.x * blockIdx.x;
        for (unsigned i = tid; i < n; i += blockDim.x * gridDim.x) {
            int j = path_id[i * MAX_PATH_L + idx_path];
            if (j >= 0 && i != j) {
                unsigned pos = atomicAdd(reverse_num + j, 1);
                if (pos < RESERVENUM) {
                    reverse_id[j * RESERVENUM + pos] = i;
                    reverse_dist[j * RESERVENUM + pos] = path_dist[i * MAX_PATH_L + idx_path];
                }
            }
        }
    }

    // reverse_id reverse_dist尺寸都是（n, RESERVENUM）
//    blockDim(K)
    __global__ void
    sampleReverse(const unsigned *__restrict__ graph, const float *__restrict__ nei_distance, unsigned *reverse_num,
                  unsigned *reverse_id, float *reverse_dist) {
        unsigned nb = graph[blockIdx.x * blockDim.x + threadIdx.x];
        if (nb < gridDim.x) {
            unsigned pos = atomicAdd(reverse_num + nb, 1);
            if (pos < RESERVENUM) {
                reverse_id[nb * RESERVENUM + pos] = blockIdx.x;
                reverse_dist[nb * RESERVENUM + pos] = nei_distance[blockIdx.x * blockDim.x + threadIdx.x];
            }
        }
    }

    static_assert(MAX_K <= RESERVENUM);

    // reverse 每行NUMRESERVE，graph每行K !!! 要求graph必须按照距离升序排列
    //blockDim (32,x)

    __global__ void
    rng_update_increamental(unsigned K, unsigned dim, unsigned *graph, float *nei_dist, unsigned *reverse_id,
                            float *reverse_dist,
                            unsigned *reverse_num, const half *__restrict__ data,
                            const float *__restrict__ data_power) {
        __shared__ half vec_shared[MAX_DIM];
        __shared__ unsigned id_shared[MAX_K + RESERVENUM];
        __shared__ float dist_shared[MAX_K + RESERVENUM];
        __shared__ unsigned id_shared_2[RESERVENUM];
        __shared__ float dist_shared_2[RESERVENUM];
        __shared__ unsigned old_cnt_shared;
        __shared__ unsigned new_cnt_shared;
        __shared__ bool skip_shared;
        __shared__ float min_new_dist_shared;
        __shared__ unsigned preSaved;
        auto block = cg::this_thread_block();
        unsigned new_nei_num = min(RESERVENUM, reverse_num[blockIdx.x]);
        if (new_nei_num == 0) { return; }
        unsigned tid = block.thread_rank();
        if (tid == 0) {
            old_cnt_shared = K;
            new_cnt_shared = 0;
            skip_shared = false;
            if constexpr (true) {
                min_new_dist_shared = FLT_MAX;
                preSaved = 0;
            }
        }
        if constexpr (true) {
            float d = FLT_MAX;
            for (unsigned i = tid; i < new_nei_num; i += block.size()) {
                id_shared_2[i] = reverse_id[blockIdx.x * RESERVENUM + i];
                float t = reverse_dist[blockIdx.x * RESERVENUM + i];
                dist_shared_2[i] = t;
                d = min(d, t);
            }
#pragma unroll
            for (unsigned lane_mask = 16; lane_mask; lane_mask >>= 1) {
                d = min(d, __shfl_down_sync(~0u, d, lane_mask, 32));
            }
            if (threadIdx.y && threadIdx.x == 0) {
                dist_shared[threadIdx.y] = d;
            }
            __syncthreads();
            if (tid == 0) {
                for (unsigned i = 1; i < blockDim.y; ++i) {
                    d = min(d, dist_shared[i]);
                }
                min_new_dist_shared = d;
            }
        }
        __syncthreads();
        for (unsigned i = tid; i < K; i += block.size()) {
            unsigned id = graph[blockIdx.x * K + i];
            if (id >= gridDim.x) {
                atomicMin(&old_cnt_shared, i);
                break;
            }
            id_shared[i] = id;
            dist_shared[i] = nei_dist[blockIdx.x * K + i];
        }
        __syncthreads();
        if constexpr (true) {
            if (dist_shared[old_cnt_shared - 1] < min_new_dist_shared) {
                if (tid == 0) {
                    preSaved = old_cnt_shared;
                }
            } else {
                for (unsigned i = tid; i < old_cnt_shared - 1; i += block.size()) {
                    if (dist_shared[i] < min_new_dist_shared && dist_shared[i + 1] >= min_new_dist_shared) {
                        preSaved = i + 1;
                    }
                }
            }
        }
        // 现在old_nei_numt装的是graph中原本的邻居数目，也就是此时id_shared中的有效元素数目
        unsigned old_nei_num = old_cnt_shared;
        // old 按照id升序排列
        bitonic_sort(old_nei_num, id_shared, dist_shared, block);
        bitonic_sort(new_nei_num, id_shared_2, dist_shared_2, block);
        // 遍历所有新插入的节点，去重
        for (unsigned i = tid; i < new_nei_num; i += block.size()) {
            unsigned nb = id_shared_2[i];
            assert(nb < gridDim.x);
            if (nb != blockIdx.x && (i == 0 || id_shared_2[i - 1] != nb)) {
                bool dup = old_nei_num != 0 && nb >= id_shared[0] && nb <= id_shared[old_nei_num - 1];
                if (dup) {
                    unsigned tmp = old_nei_num, res_id = 0;
                    while (tmp > 1) {
                        unsigned halfsize = tmp / 2;
                        unsigned cand = id_shared[res_id + halfsize];
                        res_id += (cand <= nb) ? halfsize : 0;
                        tmp -= halfsize;
                    }
                    res_id += id_shared[res_id] < nb;
                    dup = res_id < old_nei_num && id_shared[res_id] == nb;
                }
                if (!dup) {
                    unsigned mask = __activemask();
                    unsigned pos = __popc(mask << (31 - threadIdx.x)) - 1;
                    unsigned t;
                    if (threadIdx.x == __ffs(mask) - 1) {
                        t = atomicAdd(&new_cnt_shared, __popc(mask));
                    }
                    pos += __shfl_sync(mask, t, __ffs(mask) - 1, 32);
                    id_shared[old_nei_num + pos] = nb;
                    dist_shared[old_nei_num + pos] = dist_shared_2[i];
                }
            }
        }
        __syncthreads();
        if (new_cnt_shared == 0) { return; }
        unsigned pivot = old_nei_num;
        old_nei_num += new_cnt_shared;
        if constexpr (true) {
            new_nei_num = max(1, preSaved);
            for (unsigned i = tid; i < pivot; i += block.size()) {
                id_shared[i] = ~id_shared[i];
            }
            bitonic_sort(old_nei_num, dist_shared, id_shared, block);
            for (unsigned i = tid; i < new_nei_num; i += block.size()) {
                id_shared_2[i] = id_shared[i];
                dist_shared_2[i] = dist_shared[i];
            }
        }
        __syncthreads();
        for (unsigned i = new_nei_num; i < old_nei_num && new_nei_num < K; ++i) {
            assert(new_nei_num <= i);
            unsigned to_ins = id_shared[i];
            unsigned to_ins_val = min(to_ins, ~to_ins);
            float to_ins_power = data_power[to_ins_val];
            for (unsigned j = tid; j < dim; j += block.size()) {
                vec_shared[j] = data[to_ins_val * dim + j];
            }
            __syncthreads();
            // 下边遍历已经final中的所有点
            for (unsigned j = threadIdx.y; j < new_nei_num && !skip_shared; j += blockDim.y) {
                unsigned inserted = id_shared_2[j];
                if constexpr (true) {
                    if (to_ins > gridDim.x && inserted > gridDim.x) {
                        continue;
                    }
                    inserted = min(inserted, ~inserted);
                }
                if (inserted == to_ins_val) {
                    if (threadIdx.x == 0) {
                        skip_shared = true;
                    }
                    break;
                }
                float d = to_ins_power + data_power[inserted] -
                          2.0f * warp_ip_dist(threadIdx.x, dim, vec_shared, data + dim * inserted);
#ifdef SIMPLE_RNG
                if (1.1*d < dist_shared[i])
#else
                    if (d < (dist_shared_2[j] + dist_shared[i]) / 2.0f || d < (dist_shared_2[j] + dist_shared[i]) &&
                                                                          (dist_shared_2[j] + dist_shared[i] - d) *
                                                                          (dist_shared_2[j] + dist_shared[i] - d) >
                                                                          3.0f * dist_shared_2[j] * dist_shared[i])
#endif
                {
                    if (threadIdx.x == 0) {
                        skip_shared = true;
                    }
                    break;
                }
            }
            __syncthreads();
            if (!skip_shared) {
                if (tid == 0) {
                    id_shared_2[new_nei_num] = to_ins;
                    dist_shared_2[new_nei_num] = dist_shared[i];
                }
                new_nei_num++;
            } else {
                __syncthreads();
                if (tid == 0) {
                    skip_shared = false;
                }
            }
            __syncthreads();
        }
        for (unsigned i = tid; i < K; i += block.size()) {
            if constexpr (true) {
                graph[blockIdx.x * K + i] = (i < new_nei_num) ? min(id_shared_2[i], ~id_shared_2[i]) : 0xffff'ffff;
            }
            nei_dist[blockIdx.x * K + i] = (i < new_nei_num) ? dist_shared_2[i] : FLT_MAX;
        }
        bitonic_sort(new_nei_num, id_shared_2, block);
        for (unsigned i = tid; i < new_nei_num - 1; i += block.size()) {
            if (min(~id_shared_2[i], id_shared_2[i]) == min(~id_shared_2[i + 1], id_shared_2[i + 1])) {
                printf("$");
            }
        }
    }

    // blockDim(32,2)
    __global__ void
    rng_update_from_scratch(unsigned K, unsigned dim, unsigned *graph, float *nei_dist, unsigned *reverse_id,
                            float *reverse_dist, unsigned *reverse_num, const half *__restrict__ data,
                            const float *__restrict__ data_power) {
        __shared__ half vec_shared[MAX_DIM];
        __shared__ unsigned id_shared[MAX_K + RESERVENUM];
        __shared__ float dist_shared[MAX_K + RESERVENUM];
        __shared__ unsigned id_shared_2[RESERVENUM];
        __shared__ float dist_shared_2[RESERVENUM];
        __shared__ unsigned old_cnt_shared;
        __shared__ unsigned new_cnt_shared;
        __shared__ bool skip_shared;
        __shared__ float min_new_dist_shared;
        __shared__ unsigned preSaved;
        auto block = cg::this_thread_block();
        unsigned new_nei_num = min(RESERVENUM, reverse_num[blockIdx.x]);
        if (new_nei_num == 0) { return; }
        unsigned tid = block.thread_rank();
        if (tid == 0) {
            old_cnt_shared = K;
            new_cnt_shared = 0;
            skip_shared = false;
        }
        for (unsigned i = tid; i < new_nei_num; i += block.size()) {
            id_shared_2[i] = reverse_id[blockIdx.x * RESERVENUM + i];
            dist_shared_2[i] = reverse_dist[blockIdx.x * RESERVENUM + i];
        }
        __syncthreads();
        for (unsigned i = tid; i < K; i += block.size()) {
            unsigned id = graph[blockIdx.x * K + i];
            if (id >= gridDim.x) {
                atomicMin(&old_cnt_shared, i);
                break;
            }
            id_shared[i] = id;
            dist_shared[i] = nei_dist[blockIdx.x * K + i];
        }
        __syncthreads();
        // 现在old_nei_numt装的是graph中原本的邻居数目，也就是此时id_shared中的有效元素数目
        unsigned old_nei_num = old_cnt_shared;
        // old 按照id升序排列
        bitonic_sort(old_nei_num, id_shared, dist_shared, block);
        bitonic_sort(new_nei_num, id_shared_2, dist_shared_2, block);
        // 遍历所有新插入的节点，去重
        for (unsigned i = tid; i < new_nei_num; i += block.size()) {
            unsigned nb = id_shared_2[i];
            assert(nb < gridDim.x);
            if (nb != blockIdx.x && (i == 0 || id_shared_2[i - 1] != nb)) {
                bool dup = old_nei_num != 0 && nb >= id_shared[0] && nb <= id_shared[old_nei_num - 1];
                if (dup) {
                    unsigned tmp = old_nei_num, res_id = 0;
                    while (tmp > 1) {
                        unsigned halfsize = tmp / 2;
                        unsigned cand = id_shared[res_id + halfsize];
                        res_id += (cand <= nb) ? halfsize : 0;
                        tmp -= halfsize;
                    }
                    res_id += id_shared[res_id] < nb;
                    dup = res_id < old_nei_num && id_shared[res_id] == nb;
                }
                if (!dup) {
                    unsigned mask = __activemask();
                    unsigned pos = __popc(mask << (31 - threadIdx.x)) - 1;
                    unsigned t;
                    if (threadIdx.x == __ffs(mask) - 1) {
                        t = atomicAdd(&new_cnt_shared, __popc(mask));
                    }
                    pos += __shfl_sync(mask, t, __ffs(mask) - 1, 32);
                    id_shared[old_nei_num + pos] = nb;
                    dist_shared[old_nei_num + pos] = dist_shared_2[i];
                }
            }
        }
        __syncthreads();
        if (new_cnt_shared == 0) { return; }
        unsigned pivot = old_nei_num;
        old_nei_num += new_cnt_shared;
        bitonic_sort(old_nei_num, dist_shared, id_shared, block);
        // 下面把final结果装入id_shared2中
        new_nei_num = 1;
        if (tid == 0) {
            id_shared_2[0] = id_shared[0];
            assert(id_shared[0] < gridDim.x);
            dist_shared_2[0] = dist_shared[0];
        }
        __syncthreads();
        for (unsigned i = 1; i < old_nei_num && new_nei_num < K; ++i) {
            assert(new_nei_num <= i);
            unsigned to_ins = id_shared[i];
            float to_ins_power = data_power[to_ins];
            for (unsigned j = tid; j < dim; j += block.size()) {
                vec_shared[j] = data[to_ins * dim + j];
            }
            __syncthreads();
            // 下边遍历已经final中的所有点
            for (unsigned j = threadIdx.y; j < new_nei_num && !skip_shared; j += blockDim.y) {
                unsigned inserted = id_shared_2[j];
                if (inserted == to_ins) {
                    if (threadIdx.x == 0) {
                        skip_shared = true;
                    }
                    break;
                }
                float d = to_ins_power + data_power[inserted] -
                          2.0f * warp_ip_dist(threadIdx.x, dim, vec_shared, data + dim * inserted);
#ifdef SIMPLE_RNG
#pragma message("using simple rng")
                if (1.1 * d < dist_shared[i])
#else
                    if (d < (dist_shared_2[j] + dist_shared[i]) / 2.0f || d < (dist_shared_2[j] + dist_shared[i]) &&
                                                                          (dist_shared_2[j] + dist_shared[i] - d) *
                                                                          (dist_shared_2[j] + dist_shared[i] - d) >
                                                                          3.0f * dist_shared_2[j] * dist_shared[i])
#endif
                {
                    if (threadIdx.x == 0) {
                        skip_shared = true;
                    }
                    break;
                }
            }
            __syncthreads();
            if (!skip_shared) {
                if (tid == 0) {
                    id_shared_2[new_nei_num] = to_ins;
                    dist_shared_2[new_nei_num] = dist_shared[i];
                }
                new_nei_num++;
            } else {
                __syncthreads();
                if (tid == 0) {
                    skip_shared = false;
                }
            }
            __syncthreads();
        }
        for (unsigned i = tid; i < K; i += block.size()) {
            graph[blockIdx.x * K + i] = (i < new_nei_num) ? id_shared_2[i] : 0xffff'ffff;
            nei_dist[blockIdx.x * K + i] = (i < new_nei_num) ? dist_shared_2[i] : FLT_MAX;
        }
        bitonic_sort(new_nei_num, id_shared_2, block);
        for (unsigned i = tid; i < new_nei_num - 1; i += block.size()) {
            if (min(~id_shared_2[i], id_shared_2[i]) == min(~id_shared_2[i + 1], id_shared_2[i + 1])) {
                printf("$");
            }
        }
    }


    // reverse 每行NUMRESERVE，graph每行K
    //blockDim (32,x)
    __global__ void
    rng_update(unsigned K, unsigned dim, unsigned *graph, float *nei_dist, unsigned *reverse_id, float *reverse_dist,
               unsigned *reverse_num, const half *__restrict__ data, const float *__restrict__ data_power,
               const float *__restrict__ alphas) {
        __shared__ half vec_shared[MAX_DIM];
        __shared__ unsigned id_shared[MAX_K + RESERVENUM];
        __shared__ float dist_shared[MAX_K + RESERVENUM];
        __shared__ unsigned id_shared_2[RESERVENUM];
        __shared__ float dist_shared_2[RESERVENUM];
        __shared__ unsigned old_cnt_shared;
        __shared__ unsigned new_cnt_shared;
        __shared__ bool skip_shared;
        auto block = cg::this_thread_block();
        unsigned new_nei_num = min(RESERVENUM, reverse_num[blockIdx.x]);
        if (new_nei_num == 0) { return; }
        unsigned tid = block.thread_rank();
        if (tid == 0) {
            old_cnt_shared = K;
            new_cnt_shared = 0;
        }
        for (unsigned i = tid; i < new_nei_num; i += block.size()) {
            id_shared_2[i] = reverse_id[blockIdx.x * RESERVENUM + i];
            dist_shared_2[i] = reverse_dist[blockIdx.x * RESERVENUM + i];
        }
        __syncthreads();
        for (unsigned i = tid; i < K; i += block.size()) {
            unsigned id = graph[blockIdx.x * K + i];
            if (id >= gridDim.x) {
                atomicMin(&old_cnt_shared, i);
                break;
            }
            id_shared[i] = id;
            dist_shared[i] = nei_dist[blockIdx.x * K + i];
        }
        __syncthreads();
        // 现在old_nei_numt装的是graph中原本的邻居数目，也就是此时id_shared中的有效元素数目
        unsigned old_nei_num = old_cnt_shared;
        // old 按照id升序排列
        bitonic_sort(old_nei_num, id_shared, dist_shared, block);
        bitonic_sort(new_nei_num, id_shared_2, dist_shared_2, block);
        // 遍历所有新插入的节点，去重
        for (unsigned i = tid; i < new_nei_num; i += block.size()) {
            unsigned nb = id_shared_2[i];
            assert(nb < gridDim.x);
            if (nb != blockIdx.x && (i == 0 || id_shared_2[i - 1] != nb)) {
                bool dup = old_nei_num != 0 && nb >= id_shared[0] && nb <= id_shared[old_nei_num - 1];
                if (dup) {
                    unsigned tmp = old_nei_num, res_id = 0;
                    while (tmp > 1) {
                        unsigned halfsize = tmp / 2;
                        unsigned cand = id_shared[res_id + halfsize];
                        res_id += (cand <= nb) ? halfsize : 0;
                        tmp -= halfsize;
                    }
                    res_id += id_shared[res_id] < nb;
                    dup = res_id < old_nei_num && id_shared[res_id] == nb;
                }
                if (!dup) {
//                    unsigned pos = atomicAdd(&new_cnt_shared, 1);
                    unsigned mask = __activemask();
                    unsigned pos = __popc(mask << (31 - threadIdx.x)) - 1;
                    unsigned t;
                    if (threadIdx.x == __ffs(mask) - 1) {
                        t = atomicAdd(&new_cnt_shared, __popc(mask));
                    }
                    pos += __shfl_sync(mask, t, __ffs(mask) - 1, 32);
                    id_shared[old_nei_num + pos] = nb;
                    dist_shared[old_nei_num + pos] = dist_shared_2[i];
                }
            }
        }
        __syncthreads();
        new_nei_num = new_cnt_shared;
        if (new_nei_num == 0) { return; }
        old_nei_num += new_nei_num;
        bitonic_sort(old_nei_num, dist_shared, id_shared, block);
        // 下面把final结果装入id_shared2中
        if (tid == 0) {
            id_shared_2[0] = id_shared[0];
            assert(id_shared[0] < gridDim.x);
            dist_shared_2[0] = dist_shared[0];
            skip_shared = false;
        }
        new_nei_num = 1;
        __syncthreads();
        float ctr_alpha = alphas[blockIdx.x];
        for (unsigned i = 1; i < old_nei_num && new_nei_num < K; ++i) {
            assert(new_nei_num <= i);
            unsigned to_ins = id_shared[i];
            for (unsigned j = tid; j < dim; j += blockDim.x * blockDim.y) {
                vec_shared[j] = data[to_ins * dim + j];
            }
            __syncthreads();
            float to_ins_power = data_power[to_ins];
            float alpha = ctr_alpha * alphas[to_ins] * 2.0f;
            assert(to_ins < gridDim.x);
            // 下边遍历已经final中的所有点
            for (unsigned j = threadIdx.y; j < new_nei_num && !skip_shared; j += blockDim.y) {
                unsigned inserted = id_shared_2[j];
                float d = to_ins_power + data_power[inserted] -
                          2.0f * warp_ip_dist(threadIdx.x, dim, vec_shared, data + dim * inserted);
#ifdef SIMPLE_RNG
#pragma message("using simple rng")
                if (1.1 * d < dist_shared[i])
#else
                if (d * alpha < (dist_shared[i] + dist_shared_2[j])/2)
#endif
                {
                    if (threadIdx.x == 0) {
                        skip_shared = true;
                    }
                    break;
                }
            }
            __syncthreads();
            if (!skip_shared) {
                if (tid == 0) {
                    assert(to_ins < gridDim.x);
                    id_shared_2[new_nei_num] = to_ins;
                    dist_shared_2[new_nei_num] = dist_shared[i];
                }
                new_nei_num++;
            } else {
                __syncthreads();
                if (tid == 0) {
                    skip_shared = false;
                }
            }
            __syncthreads();
        }
        for (unsigned i = tid; i < K; i += block.size()) {
            graph[blockIdx.x * K + i] = (i < new_nei_num) ? id_shared_2[i] : 0xffff'ffff;
            nei_dist[blockIdx.x * K + i] = (i < new_nei_num) ? dist_shared_2[i] : FLT_MAX;
        }
    }

    //gridDim(n/32), blockDim(32)
    __global__ void
    countInOutDegree(unsigned n, unsigned out_degree, const unsigned *graph, unsigned *d_outs, unsigned *d_in) {
        unsigned n_out = out_degree;
        for (unsigned i = blockIdx.x * 32; i < min(blockIdx.x * 32 + 32, n); ++i) {
            auto g = graph + i * out_degree;
            for (unsigned j = 0; j < out_degree; j += 32) {
                unsigned to = (j + threadIdx.x < out_degree) ? g[j + threadIdx.x] : ~0u;
                unsigned mask = __ballot_sync(~0u, to >= n);
                if (mask) {
                    unsigned pos = __ffs(mask) - 1;
                    if (threadIdx.x < pos) {
                        atomicAdd(d_in + to, 1);
                    }
                    if (threadIdx.x == 0) {
                        n_out = pos + j;
                    }
                    break;
                } else {
                    atomicAdd(d_in + to, 1);
                }
            }
            if (threadIdx.x == 0) {
                d_outs[i] = n_out;
                n_out = out_degree;
            }
        }
    }
    // 统计出度，但是忽略了指向id<removeSmall的边
    // gridDim(n), blockDim(32,x)
    __global__ void
    countOutDegree(unsigned K, unsigned removeSmall, unsigned *graph, unsigned *d_out) {
        __shared__ unsigned shared_nei[MAX_K];
        __shared__ unsigned shared_new_nei[MAX_K];
        __shared__ unsigned cnt;
        __shared__ unsigned sh1[32];
        auto block = cg::this_thread_block();
        unsigned bid = blockIdx.x;
        unsigned tid = block.thread_rank();
        if (tid == 0) {
            cnt = 0;
        }
        for (unsigned i = tid; i < K; i += block.size()) {
            auto t = graph[bid * K + i];
            if (t == bid || t >= gridDim.x || t < removeSmall) {
                t = ~0u;
            }
            shared_nei[i] = t;
        }
        __syncthreads();
        bitonic_sort(K, shared_nei, block);
        // unique and compact: remove duplicates and ~0u, write count to cnt
        for (unsigned i = tid; i < K; i += block.size()) {
            unsigned v = shared_nei[i];
            bool keep = (v < gridDim.x && (i == 0 || i > 0 && v != shared_nei[i - 1]));
            unsigned pos = exclusive_warp_prefix_sum(keep, threadIdx.x);
            unsigned mask = __activemask();
            unsigned add = __popc(__ballot_sync(mask, keep));
            unsigned base;
            if (threadIdx.x == 0) {
                base = atomicAdd(&cnt, add);
            }
            base = __shfl_sync(mask, base, 0);
            if (keep) {
                shared_new_nei[base + pos] = v;
            }
        }
        __syncthreads();
        unsigned m = cnt;
        bitonic_sort(m, shared_new_nei, block);
        for (unsigned i = tid; i < K; i += block.size()) {
            graph[bid * K + i] = (i < m) ? shared_new_nei[i] : ~0u;
        }
        if (tid == 0) {
            d_out[bid] = m;
        }
    }

    __global__ void
    flattenGraph(unsigned n, unsigned out_degree, const unsigned *graph, const unsigned *offset,
                 unsigned *flattenedGraph) {
        unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
        if (tid < n) {
            auto g = graph + tid * out_degree;
            auto f = flattenedGraph + offset[tid];
            unsigned st = offset[tid], ed = offset[tid + 1];
            for (unsigned i = 0; i < ed - st; ++i) {
                f[i] = g[i];
            }
        }
    }
    // gridDim(n/32) blockDim(32)
    __global__ void
    reorderGraph(unsigned n, unsigned out_degree, const unsigned *graph, unsigned *newGraph,
                 const unsigned *old_to_new) {
        auto block = cg::this_thread_block();
        __shared__ unsigned nbs[MAX_K];
        for (unsigned id = blockIdx.x * 32; id < min(n, blockIdx.x * 32 + 32); ++id) {
            unsigned to = old_to_new[id];
            for (unsigned i = threadIdx.x; i < out_degree; i += 32) {
                unsigned vOld = graph[id * out_degree + i];
//                newGraph[to * out_degree + i] = (vOld < n) ? old_to_new[vOld] : (~0u);
                nbs[i] = (vOld < n) ? old_to_new[vOld] : (~0u);
            }
            bitonic_sort(out_degree, nbs, block);
            for (unsigned i = threadIdx.x; i < out_degree; i += 32) {
                newGraph[to * out_degree + i] = nbs[i];
            }
        }
    }

//    candidates(n,RESERVENUM)
//gridDim (n), blockDim(32,x)
    __global__ void
    sample_2hop(unsigned out_degree, unsigned dim, const unsigned *__restrict__ graph,
                unsigned *__restrict__ candidates, unsigned *__restrict__ candidates_num,
                float *__restrict__ candidates_dist, const half *__restrict__ data,
                const float *__restrict__ data_power) {
        __shared__ unsigned shared_nb[MAX_K];
        __shared__ unsigned shared_cdd[RESERVENUM + 10];
        __shared__ float shared_cdd_dist[RESERVENUM];
        __shared__ half shared_vec[MAX_DIM];
        __shared__ unsigned n_cdd, n_nb;
        unsigned tid = threadIdx.x + threadIdx.y * blockDim.x;
        if (tid == 0) { n_nb = 0; }
        __syncthreads();
        {// load nb
            unsigned n_nb_reg = 0;
            for (unsigned i = tid; i < out_degree; i += blockDim.x * blockDim.y) {
                auto t = graph[blockIdx.x * out_degree + i];
                n_nb_reg += (t < gridDim.x);
                t = shared_nb[i] = t;
            }
            warp_sum(threadIdx.x, n_nb_reg);
            if (threadIdx.x == 0) {
                atomicAdd(&n_nb, n_nb_reg);
            }
        }
        if (tid == 0) { n_cdd = RESERVENUM; }
        __syncthreads();
        if (n_nb == 0) {
            if (tid == 0) { candidates_num[blockIdx.x] = 0; }
            return;
        }
        bool has_invalid = false;
        for (unsigned i = tid; i < RESERVENUM + 10; i += blockDim.x * blockDim.y) {
            auto t = graph[shared_nb[i % n_nb] * out_degree + i / n_nb];
            t = (t != blockIdx.x) ? t : ~0u;
            shared_cdd[i] = t;
            has_invalid = (t > gridDim.x && i < RESERVENUM) || has_invalid;
        }
        has_invalid = __any_sync(~0u, has_invalid);
        if (threadIdx.x == 0 && has_invalid) {
            n_cdd = 0;
        }
        __syncthreads();
        has_invalid = n_cdd == 0;
        __syncthreads();
        if (has_invalid) {
            if (threadIdx.y == 0) {
                if (threadIdx.x == 0) { n_cdd = 0; }
                for (unsigned i = threadIdx.x; i < RESERVENUM + 10; i += blockDim.x) {
                    unsigned v = shared_cdd[i];
                    if (v < gridDim.x) {
                        unsigned act_mask = __activemask();
                        unsigned pos = n_cdd + __popc(act_mask << (31 - threadIdx.x)) - 1;
                        shared_cdd[pos] = v;
                        if (threadIdx.x == __ffs(act_mask) - 1) {
                            n_cdd += __popc(act_mask);
                        }
                    }
                }
                if (threadIdx.x == 0) {
                    n_cdd = min(n_cdd, RESERVENUM);
                }
            }
        }
        float ctr_pow = data_power[blockIdx.x];
        for (unsigned i = tid; i < dim; i += blockDim.x * blockDim.y) {
            shared_vec[i] = data[blockIdx.x * dim + i];
        }
        __syncthreads();
        for (unsigned i = threadIdx.y; i < n_cdd; i += blockDim.y) {
            assert(shared_cdd[i] < gridDim.x);
            float dist = warp_ip_dist(threadIdx.x, dim, shared_vec, data + shared_cdd[i] * dim);
            if (threadIdx.x == 0) {
                shared_cdd_dist[i] = ctr_pow + data_power[shared_cdd[i]] - 2.0f * dist;
            }
        }
        if (tid == 0) {
            candidates_num[blockIdx.x] = n_cdd;
        }
        __syncthreads();
        for (unsigned i = tid; i < n_cdd; i += blockDim.x * blockDim.y) {
            candidates[blockIdx.x * RESERVENUM + i] = shared_cdd[i];
            candidates_dist[blockIdx.x * RESERVENUM + i] = shared_cdd_dist[i];
        }
    }
    // gridDIm (n) blockDim (32,2)
    //
    __global__ void
    make_ext_graph(unsigned out_degree, const unsigned *__restrict__ graph, unsigned *ext_graph, float *ext_distance) {
        __shared__ unsigned sh_nb[MAX_K];
        __shared__ unsigned sh_nb_ext[MAX_K];
        __shared__ float sh_dist_ext[MAX_K];
        __shared__ unsigned n_ext;
        auto block = cg::this_thread_block();
        unsigned tid = block.thread_rank();
        for (unsigned i = tid; i < out_degree; i += block.size()) {
            auto t = graph[blockIdx.x * out_degree + i];
            sh_nb[i] = (t < gridDim.x) ? t : (~0u);
        }
        if (tid == 0) { n_ext = 0; }
        __syncthreads();
        bitonic_sort(out_degree, sh_nb, block);
        __syncthreads();
        for (unsigned i = tid; i < out_degree; i += block.size()) {
            unsigned v = ext_graph[blockIdx.x * out_degree + i];
            bool keep = v < gridDim.x;
            if (keep) {
                unsigned tmp = out_degree, res_id = 0;
                while (tmp > 1) {
                    unsigned halfsize = tmp / 2;
                    unsigned cand = sh_nb[res_id + halfsize];
                    res_id += (cand <= v) ? halfsize : 0;
                    tmp -= halfsize;
                }
                res_id += sh_nb[res_id] < v;
                keep = !(res_id < out_degree && sh_nb[res_id] == v);
            }
            if (keep) {
                unsigned pos = atomicAdd(&n_ext, 1);
                sh_nb_ext[pos] = v;
                sh_dist_ext[pos] = ext_distance[blockIdx.x * out_degree + i];
            }
        }
        __syncthreads();
        bitonic_sort(n_ext, sh_dist_ext, sh_nb_ext, block);
        auto t = n_ext;
        for (unsigned i = tid; i < out_degree; i += block.size()) {
            if (i < t) {
                ext_graph[blockIdx.x * out_degree + i] = sh_nb_ext[i];
                ext_distance[blockIdx.x * out_degree + i] = sh_dist_ext[i];
            } else {
                ext_graph[blockIdx.x * out_degree + i] = ~0u;
                ext_distance[blockIdx.x * out_degree + i] = FLT_MAX;
            }
        }
    }

    __global__ void
    adjust_line_size(unsigned n, unsigned old_out_degree, unsigned new_out_degree, const unsigned *graph,
                     unsigned *new_graph) {
        unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
        unsigned m = blockDim.x * gridDim.x;
        if (tid >= m / new_out_degree * new_out_degree) {
            return;
        }
        unsigned x = tid / new_out_degree;
        unsigned y = tid % new_out_degree;
        m /= new_out_degree;
        for (unsigned i = x; i < n; i += m) {
            new_graph[i * new_out_degree + y] = graph[i * old_out_degree + y];
        }
    }

    struct MakeAlpha {
        const float t;
        const unsigned clip;

        __host__ __device__ MakeAlpha(float t, unsigned clip) : t(t), clip(clip) {}

        __host__ __device__ float operator()(unsigned x) const {
            return 1.0f + (float) ((x < clip) ? x : clip) * t;
        }
    };

// 每个线程对应一个GPU，每个线程调用一次该函数
// out_degree： 最终graph的出度
//points_num：向量数
// iter： 迭代数目
//n_reserve: 计算完距离保存多少个，因为计算距离与插入更新是不同的和函数。建议取值为4*sample，也可以略小一点
    /*void buildGraph(int iter, int out_degree, int points_num, int dim, const float *data_load_float,
                    unsigned *graph, int dev_id) {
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
        CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_id));
        cudaStream_t stream;
        cudaStreamCreate(&stream);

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
        cudaMemsetAsync(reverse_num, 0, points_num * sizeof(unsigned), stream);
        unsigned *reverse_num_old;
        cudaMalloc((void **) &reverse_num_old, points_num * sizeof(unsigned));
        cudaMemsetAsync(reverse_num_old, 0, points_num * sizeof(unsigned), stream);
        uint16_t *new_num_global;
        cudaMalloc((void **) &new_num_global, points_num * sizeof(uint16_t));
        cudaMemsetAsync(new_num_global, 0, points_num * sizeof(uint16_t), stream);
        uint16_t *old_num_global;
        cudaMalloc((void **) &old_num_global, points_num * sizeof(uint16_t));
        cudaMemsetAsync(old_num_global, 0, points_num * sizeof(uint16_t), stream);
        unsigned *hybrid_list;
        cudaMalloc((void **) &hybrid_list, points_num * SAMPLE * 4 * sizeof(unsigned));
        float *data_power_dev;
        cudaMalloc((void **) &data_power_dev, points_num * sizeof(float));
        cudaMemsetAsync(data_power_dev, 0, points_num * sizeof(float), stream);


        half *data_half = new half[points_num * dim];
        for (unsigned i = 0; i < points_num * dim; i++) {
            data_half[i] = __float2half(data_load_float[i] * norm_factor);
        }

        half *data_dev;
        cudaMalloc((void **) &data_dev, points_num * dim * sizeof(half));
        cudaMemcpyAsync(data_dev, data_half, points_num * dim * sizeof(half), cudaMemcpyHostToDevice, stream);

        dim3 grid(points_num, 1, 1);
        dim3 block(32, MAX_P / 32, 1);
        dim3 block2(32, 16, 1);
        dim3 block3(32, 3, 1);
        dim3 block4(32, 3, 1);

        unsigned all_it = iter / 2, all_it2 = iter / 2;
        auto start = std::chrono::high_resolution_clock::now();
        initialize_graph<<<points_num, 32, 0, stream>>>(graph_dev, points_num, nei_distance, nei_visit, out_degree,
                                                        data_dev, data_power_dev, dim);
        cal_power<<<points_num, 32, 0, stream>>>(data_dev, data_power_dev, dim);

        // Phase 1
        for (unsigned it = 0; it < all_it; it++) {
            nn_descent_opt_sample<<<points_num, 32, 0, stream>>>(graph_dev, reverse_graph_dev, nei_visit, reverse_num,
                                                                 reverse_num_old, new_num_global, old_num_global,
                                                                 hybrid_list,
                                                                 out_degree);
            nn_descent_opt_reverse_sample<<<points_num, 32, 0, stream>>>(reverse_graph_dev, reverse_num,
                                                                         reverse_num_old,
                                                                         new_num_global, old_num_global,
                                                                         hybrid_list, out_degree);
            CHECK_CUDA_RETURN_CODE(cudaMemsetAsync(reverse_num, 0, sizeof(unsigned) * points_num, stream));
            CHECK_CUDA_RETURN_CODE(cudaMemsetAsync(reverse_num_old, 0, sizeof(unsigned) * points_num, stream));
            nn_descent_opt_cal<<<grid, block2, 0, stream>>>(reverse_graph_dev, data_dev, data_power_dev,
                                                            reverse_distance, reverse_num, new_num_global,
                                                            old_num_global,
                                                            hybrid_list, dim);
            nn_descent_opt_merge<<<grid, block3, 0, stream>>>(graph_dev, reverse_graph_dev, nei_distance,
                                                              reverse_distance,
                                                              nei_visit, reverse_num, out_degree);
            CHECK_CUDA_RETURN_CODE(cudaMemsetAsync(reverse_num, 0, sizeof(unsigned) * points_num, stream));
        }
        do_reverse_graph<<<points_num, 32, 0, stream>>>(graph_dev, reverse_graph_dev, nei_distance, reverse_distance,
                                                        reverse_num,
                                                        out_degree);
        reset_visit_reversenum<<<points_num, 32, 0, stream>>>(reverse_graph_dev, nei_visit, reverse_num, out_degree);

        // Phase 2
        for (unsigned it = 0; it < all_it2; it++) {
            sample_kernel6<<<grid, block, 0, stream>>>(graph_dev, reverse_graph_dev, data_dev, nei_distance,
                                                       reverse_distance,
                                                       nei_visit, reverse_num, dim, out_degree);
            if (it < all_it2 - 1) {
                CHECK_CUDA_RETURN_CODE(cudaMemsetAsync(reverse_num, 0, sizeof(unsigned) * points_num, stream));
            }
        }
        merge_reverse_plus<<<grid, block3, 0, stream>>>(graph_dev, reverse_graph_dev, nei_distance, reverse_distance,
                                                        reverse_num,
                                                        out_degree);
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpyAsync(graph, graph_dev, sizeof(unsigned) * points_num * out_degree, cudaMemcpyDeviceToHost,
                                stream));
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
    }*/

    GNNDescent::GNNDescent(unsigned out_degree, unsigned int points_num, unsigned int dim, unsigned int dev_id,
                           const float *data, const float *graphCentroids, unsigned nGraph, unsigned g, float max_alpha,
                           unsigned nOmpThread)
            : dev_id(dev_id), points_num(points_num), dim(dim), out_degree(out_degree), data(data) {
        CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_id));
        cudaStreamCreate(&stream);
        cudaMalloc((void **) &data_power_dev, points_num * sizeof(float));
        cudaMalloc((void **) &data_dev, points_num * dim * sizeof(half));
        float tmp_ave = 0.0;
        for (unsigned i = 0; i < std::max(points_num, dim) * 2; i++)
            tmp_ave += abs(data[i]);
        tmp_ave /= std::max(points_num, dim) * 2;
        float norm_factor = 1.0f;
        while (tmp_ave <= 0.5f) {
            tmp_ave *= 2.0f;
            norm_factor *= 2.0f;
        }
        while (tmp_ave >= 2.0f) {
            tmp_ave /= 2.0f;
            norm_factor /= 2.0f;
        }
        float *dev_data_origin;
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&dev_data_origin, sizeof(float) * points_num * dim));
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpyAsync(dev_data_origin, data, sizeof(float) * points_num * dim, cudaMemcpyHostToDevice,
                                stream));
        cal_power_transfer_type<<<points_num, 32, 0, stream>>>(dev_data_origin, data_dev, data_power_dev, dim,
                                                               norm_factor);
        if (graphCentroids) {
            float *envelop = (float *) malloc((nGraph - 1) * dim * sizeof(float));
            half *envelop_half = (half *) malloc(sizeof(half) * dim * (nGraph - 1));
#pragma omp parallel for num_threads(nOmpThread)
            for (unsigned i = 0; i < nGraph; ++i) {
                if (i != g) {
                    float avg = 0.0f;
                    for (unsigned d = 0; d < dim; ++d) {
                        envelop[(i - (i >= g)) * dim + d] = graphCentroids[g * dim + d] - graphCentroids[i * dim + d];
                        avg += abs(envelop[(i - (i >= g)) * dim + d]);
                    }
                    avg /= (float) dim;
                    float coe = 1.0f;
                    while (avg >= 2.0f) {
                        avg /= 2.0f;
                        coe /= 2.0f;
                    }
                    while (avg <= 0.5f) {
                        avg *= 2.0f;
                        coe *= 2.0f;
                    }
                    for (unsigned d = 0; d < dim; ++d) {
                        envelop_half[(i - (i >= g)) * dim + d] = __float2half(envelop[(i - (i >= g)) * dim + d] * coe);
                    }
                }
            }
            half *envelop_half_dev = nullptr;
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&envelop_half_dev, sizeof(half) * (nGraph - 1) * dim));
            CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(envelop_half_dev, envelop_half, sizeof(half) * (nGraph - 1) * dim,
                                                   cudaMemcpyHostToDevice, stream));
            if (dim < 18) {
                CUDA_SYNC_STREAM(stream);
                CUDA_FREE_ALL(dev_data_origin);
                CHECK_CUDA_RETURN_CODE(cudaMalloc(&dev_data_origin, sizeof(float) * points_num * (18)));
            }
            cudaDeviceProp prop;
            cudaGetDeviceProperties(&prop, dev_id);
            unsigned *dev_p1 = reinterpret_cast<unsigned *>(dev_data_origin + points_num * 16); // 辅助排序
            unsigned *dev_p2 = reinterpret_cast<unsigned *>(dev_p1 + points_num); // 标记
            CHECK_CUDA_RETURN_CODE(cudaMemsetAsync(dev_p2, 0, sizeof(unsigned) * points_num, stream));
            for (unsigned i = 0; i < nGraph - 1; i += 16) {
                make_distance_to_envelop<<<NUM_ITER(points_num, 16), 16, 0, stream>>>(dim, points_num,
                                                                                      std::min(16u, nGraph - 1 - i),
                                                                                      data_dev,
                                                                                      envelop_half_dev + i * dim,
                                                                                      dev_data_origin);
                for (unsigned j = 0; j < std::min(16u, nGraph - 1 - i); ++j) {
                    thrust::sequence(thrust::cuda::par.on(stream), dev_p1, dev_p1 + points_num, 0);
                    thrust::sort_by_key(thrust::cuda::par.on(stream), dev_data_origin + j * points_num,
                                        dev_data_origin + (j + 1) * points_num, dev_p1);
                    // 保存数量 points_num/(nGraph-1)/10
                    mark_plus_one<<<2 * prop.multiProcessorCount, 1024, 0, stream>>>(dev_p1,
                                                                                     NUM_ITER(points_num,
                                                                                              (nGraph - 1) * 5),
                                                                                     dev_p2);
                }
            }
            // 现在命中次数已经被标记过了，下面计算alpha
            float t = sqrt(max_alpha);
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&alphas_dev, sizeof(float) * points_num));
            if (!alphas_dev) { std::terminate(); }
            thrust::device_ptr<unsigned> dev_p2_thr = thrust::device_pointer_cast(dev_p2);
            unsigned max_hit = *thrust::max_element(thrust::cuda::par.on(stream), dev_p2_thr, dev_p2_thr + points_num);
            constexpr unsigned clip = 6;
            max_hit = std::min(max_hit, clip);
            t = (t - 1.0f) / max_hit;
            thrust::device_ptr<float> alphas_dev_thr = thrust::device_pointer_cast(alphas_dev);
            // 之后alpha_dev元素等于1.0+hit*t
            thrust::transform(thrust::cuda::par.on(stream), dev_p2_thr, dev_p2_thr + points_num, alphas_dev_thr,
                              MakeAlpha(t, clip));
//            {
//                auto it = thrust::minmax_element(thrust::cuda::par.on(stream), alphas_dev_thr,
//                                                 alphas_dev_thr + points_num);
//                float min_val = *(it.first);
//                float max_val = *(it.second);
//                float mean =
//                        thrust::reduce(thrust::cuda::par.on(stream), alphas_dev_thr, alphas_dev_thr + points_num, 0.0) /
//                        points_num;
//                std::cout << std::format("graph: {}, alpha: ({:.3f} ~ {:.3f}), mean {:.3f}", g, min_val, max_val, mean)
//                          << std::endl;
//            }
            CUDA_SYNC_STREAM(stream);
            free(envelop);
            free(envelop_half);
            CUDA_FREE_ALL(envelop_half_dev);
        } else {
            CUDA_SYNC_STREAM(stream);
        }
        CUDA_FREE_ALL(dev_data_origin);
        cudaMalloc((void **) &graph_dev, points_num * out_degree * sizeof(unsigned));
        cudaMalloc((void **) &nei_distance_dev, points_num * out_degree * sizeof(float));
        cudaMalloc((void **) &nei_visit_dev, points_num * NUM_ITER(out_degree, 8) * sizeof(uint8_t));
        initialize_graph<<<points_num, 32, 0, stream>>>(graph_dev, points_num, nei_distance_dev, nei_visit_dev,
                                                        out_degree, data_dev, data_power_dev, dim);
        CUDA_SYNC_STREAM(stream);
    }

    void GNNDescent::buildGraph(unsigned int iter) {
        if (needSyncNsgPruning) {
            nsgPruningSync();
        }
        CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_id));
        auto start = std::chrono::high_resolution_clock::now();
        unsigned all_it = iter / 2, all_it2 = iter / 2;
        unsigned *reverse_graph_dev;
        CHECK_CUDA_RETURN_CODE(
                cudaMalloc((void **) &reverse_graph_dev, points_num * RESERVENUM / 2 * sizeof(unsigned)));
        float *reverse_distance;
        CHECK_CUDA_RETURN_CODE(cudaMalloc((void **) &reverse_distance, points_num * RESERVENUM / 2 * sizeof(float)));
        unsigned *reverse_num;
        CHECK_CUDA_RETURN_CODE(cudaMalloc((void **) &reverse_num, points_num * sizeof(unsigned)));
        CHECK_CUDA_RETURN_CODE(cudaMemsetAsync(reverse_num, 0, points_num * sizeof(unsigned), stream));
        unsigned *reverse_num_old;
        CHECK_CUDA_RETURN_CODE(cudaMalloc((void **) &reverse_num_old, points_num * sizeof(unsigned)));
        CHECK_CUDA_RETURN_CODE(cudaMemsetAsync(reverse_num_old, 0, points_num * sizeof(unsigned), stream));
        uint16_t *new_num_global;
        CHECK_CUDA_RETURN_CODE(cudaMalloc((void **) &new_num_global, points_num * sizeof(uint16_t)));
        CHECK_CUDA_RETURN_CODE(cudaMemsetAsync(new_num_global, 0, points_num * sizeof(uint16_t), stream));
        uint16_t *old_num_global;
        CHECK_CUDA_RETURN_CODE(cudaMalloc((void **) &old_num_global, points_num * sizeof(uint16_t)));
        CHECK_CUDA_RETURN_CODE(cudaMemsetAsync(old_num_global, 0, points_num * sizeof(uint16_t), stream));
        unsigned *hybrid_list;
        CHECK_CUDA_RETURN_CODE(cudaMalloc((void **) &hybrid_list, points_num * SAMPLE * 4 * sizeof(unsigned)));
        dim3 grid(points_num, 1, 1);
        dim3 block1(32, MAX_P / 32, 1);
        dim3 block2(32, 16, 1);
        dim3 block3(32, 3, 1);
        dim3 block4(32, 3, 1);
        // Phase 1
        for (unsigned it = 0; it < all_it; it++) {
            static_assert(2 * SAMPLE <= RESERVENUM / 2);
            nn_descent_opt_sample<<<points_num, 32, 0, stream>>>(graph_dev, reverse_graph_dev, nei_visit_dev,
                                                                 reverse_num, reverse_num_old, new_num_global,
                                                                 old_num_global, hybrid_list, out_degree);
            nn_descent_opt_reverse_sample<<<points_num, 32, 0, stream>>>(reverse_graph_dev, reverse_num,
                                                                         reverse_num_old,
                                                                         new_num_global, old_num_global,
                                                                         hybrid_list, out_degree);
            CHECK_CUDA_RETURN_CODE(cudaMemsetAsync(reverse_num, 0, sizeof(unsigned) * points_num, stream));
            CHECK_CUDA_RETURN_CODE(cudaMemsetAsync(reverse_num_old, 0, sizeof(unsigned) * points_num, stream));
            if (it % 2) {
                nn_descent_opt_cal<RESERVENUM / 2, true, false><<<(points_num + 1) / 2, block2, 0, stream>>>(
                        reverse_graph_dev, data_dev, data_power_dev,
                        reverse_distance, reverse_num, new_num_global,
                        old_num_global, hybrid_list, dim, nei_distance_dev,
                        out_degree);
            } else {
                nn_descent_opt_cal<RESERVENUM / 2, true, true><<<points_num / 2, block2, 0, stream>>>(
                        reverse_graph_dev, data_dev, data_power_dev, reverse_distance, reverse_num, new_num_global,
                        old_num_global, hybrid_list, dim, nei_distance_dev, out_degree);
            }
            nn_descent_opt_merge<RESERVENUM / 2><<<grid, block3, 0, stream>>>(graph_dev, reverse_graph_dev,
                                                                              nei_distance_dev, reverse_distance,
                                                                              nei_visit_dev, reverse_num, out_degree);
            CHECK_CUDA_RETURN_CODE(cudaMemsetAsync(reverse_num, 0, sizeof(unsigned) * points_num, stream));
            if (it % 2) {
                nn_descent_opt_cal<RESERVENUM / 2, true, true><<<points_num / 2, block2, 0, stream>>>(
                        reverse_graph_dev, data_dev, data_power_dev, reverse_distance, reverse_num, new_num_global,
                        old_num_global, hybrid_list, dim, nei_distance_dev, out_degree);
            } else {
                nn_descent_opt_cal<RESERVENUM / 2, true, false><<<(points_num + 1) / 2, block2, 0, stream>>>(
                        reverse_graph_dev, data_dev, data_power_dev, reverse_distance, reverse_num, new_num_global,
                        old_num_global, hybrid_list, dim, nei_distance_dev, out_degree);
            }
            nn_descent_opt_merge<RESERVENUM / 2><<<grid, block3, 0, stream>>>(graph_dev, reverse_graph_dev,
                                                                              nei_distance_dev, reverse_distance,
                                                                              nei_visit_dev, reverse_num, out_degree);
            CHECK_CUDA_RETURN_CODE(cudaMemsetAsync(reverse_num, 0, sizeof(unsigned) * points_num, stream));
        }
        CUDA_SYNC_STREAM(stream);
        CUDA_FREE_ALL(reverse_distance);
        reverse_distance = 0;
        if constexpr (4 * SAMPLE >= RESERVENUM) {
            CUDA_FREE_ALL(reverse_graph_dev);
            reverse_graph_dev = hybrid_list;
            hybrid_list = 0;
        } else {
            CUDA_FREE_ALL(reverse_graph_dev, hybrid_list);
            hybrid_list = 0;
            CHECK_CUDA_RETURN_CODE(
                    cudaMalloc((void **) &reverse_graph_dev, points_num * RESERVENUM * sizeof(unsigned)));
        }
        CHECK_CUDA_RETURN_CODE(
                cudaMalloc((void **) &reverse_distance, points_num * RESERVENUM * sizeof(float)));

        do_reverse_graph<<<points_num, 32, 0, stream>>>(graph_dev, reverse_graph_dev, nei_distance_dev,
                                                        reverse_distance,
                                                        reverse_num,
                                                        out_degree);
        reset_visit_reversenum<<<points_num, 32, 0, stream>>>(reverse_graph_dev, nei_visit_dev, reverse_num,
                                                              out_degree);
        // Phase 2
        for (unsigned it = 0; it < all_it2; it++) {
            if (it % 2) {
                sample_kernel6<true><<<grid, block1, 0, stream>>>(graph_dev, reverse_graph_dev, data_dev,
                                                                  nei_distance_dev,
                                                                  reverse_distance, nei_visit_dev, reverse_num, dim,
                                                                  out_degree);
            } else {
                sample_kernel6<false><<<grid, block1, 0, stream>>>(graph_dev, reverse_graph_dev, data_dev,
                                                                   nei_distance_dev,
                                                                   reverse_distance, nei_visit_dev, reverse_num, dim,
                                                                   out_degree);
            }
            if (it < all_it2 - 2 && it % 2) {
                CHECK_CUDA_RETURN_CODE(cudaMemsetAsync(reverse_num, 0, sizeof(unsigned) * points_num, stream));
            }
        }
        merge_reverse_plus<<<grid, block3, 0, stream>>>(graph_dev, reverse_graph_dev, nei_distance_dev,
                                                        reverse_distance, reverse_num, out_degree);
        CUDA_SYNC_STREAM(stream);
        CHECK_CUDA_RETURN_CODE(cudaGetLastError());
        CUDA_FREE_ALL(reverse_num, reverse_graph_dev, reverse_distance, reverse_num_old, new_num_global, old_num_global,
                      hybrid_list);
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<float> duration = end - start;
        std::cout << "nn-descent done, time: " << duration.count() << "sec" << std::endl;
    }

    void GNNDescent::getGraph(unsigned int *graph) {
        if (needSyncNsgPruning) {
            nsgPruningSync();
        }
        CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_id));
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpyAsync(graph, graph_dev, sizeof(unsigned) * points_num * out_degree, cudaMemcpyDeviceToHost,
                                stream));
        CUDA_SYNC_STREAM(stream);
        CHECK_CUDA_RETURN_CODE(cudaGetLastError());
    }

    void GNNDescent::nsgPruning(const unsigned *eps, unsigned times, bool async, bool is_make_ext) {
        if (needSyncNsgPruning) {
            nsgPruningSync();
        }
        CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_id));
        int *path_id_dev;
        float *path_distance_dev;
        unsigned *eps_dev;
        cudaMalloc((void **) &path_id_dev, MAX_PATH_L * points_num * sizeof(int));
        cudaMalloc((void **) &path_distance_dev, MAX_PATH_L * points_num * sizeof(float));
        cudaMalloc((void **) &eps_dev, points_num * sizeof(unsigned));
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, dev_id);
        assert(prop.multiProcessorCount > 10 && prop.multiProcessorCount < 1000);
        unsigned *reverse_id_dev;
        unsigned *reverse_num_dev;
        float *reverse_distance_dev;
        cudaMalloc((void **) &reverse_id_dev, sizeof(unsigned) * RESERVENUM * points_num);
        cudaMalloc((void **) &reverse_num_dev, sizeof(unsigned) * points_num);
        cudaMalloc((void **) &reverse_distance_dev, sizeof(float) * RESERVENUM * points_num);

        // reverse pruning
        sampleReverse<<<points_num, out_degree, 0, stream>>>(graph_dev, nei_distance_dev, reverse_num_dev,
                                                             reverse_id_dev, reverse_distance_dev);
        unsigned *pin_graph = 0;
        float *pin_distance = 0;
        cudaStream_t stream1;
        if (is_make_ext) {
            CHECK_CUDA_RETURN_CODE(cudaMallocHost(&pin_graph, sizeof(unsigned) * out_degree * points_num));
            CHECK_CUDA_RETURN_CODE(cudaMallocHost(&pin_distance, sizeof(float) * out_degree * points_num));
            CHECK_CUDA_RETURN_CODE(cudaStreamCreate(&stream1));
        }
        if (is_make_ext) {
            CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(pin_graph, graph_dev, sizeof(unsigned) * out_degree * points_num,
                                                   cudaMemcpyDeviceToHost, stream1));
            CHECK_CUDA_RETURN_CODE(
                    cudaMemcpyAsync(pin_distance, nei_distance_dev, sizeof(float) * out_degree * points_num,
                                    cudaMemcpyDeviceToHost, stream1));
            CUDA_SYNC_STREAM(stream1);
            CHECK_CUDA_RETURN_CODE(cudaStreamDestroy(stream1));
        }
        if (alphas_dev) {
            rng_update<<<points_num, dim3(32, 2), 0, stream>>>(out_degree, dim, graph_dev, nei_distance_dev,
                                                               reverse_id_dev,
                                                               reverse_distance_dev, reverse_num_dev, data_dev,
                                                               data_power_dev, alphas_dev);
        } else {
            rng_update_from_scratch<<<points_num, dim3(32, 2), 0, stream>>>(out_degree, dim, graph_dev,
                                                                            nei_distance_dev,
                                                                            reverse_id_dev,
                                                                            reverse_distance_dev, reverse_num_dev,
                                                                            data_dev,
                                                                            data_power_dev);
        }

        sample_2hop<<<points_num, dim3(32, 2), 0, stream>>>(out_degree, dim, graph_dev, reverse_id_dev, reverse_num_dev,
                                                            reverse_distance_dev, data_dev, data_power_dev);
        if (alphas_dev) {
            rng_update<<<points_num, dim3(32, 2), 0, stream>>>(out_degree, dim, graph_dev, nei_distance_dev,
                                                               reverse_id_dev,
                                                               reverse_distance_dev, reverse_num_dev, data_dev,
                                                               data_power_dev, alphas_dev);
        } else {
            // rng_update_increamental<<<points_num, dim3(32, 2), 0, stream>>>(out_degree, dim, graph_dev,
            //                                                                 nei_distance_dev,
            //                                                                 reverse_id_dev,
            //                                                                 reverse_distance_dev, reverse_num_dev,
            //                                                                 data_dev,
            //                                                                 data_power_dev);

            rng_update_from_scratch<<<points_num, dim3(32, 2), 0, stream>>>(out_degree, dim, graph_dev,
                                                                            nei_distance_dev,
                                                                            reverse_id_dev,
                                                                            reverse_distance_dev, reverse_num_dev,
                                                                            data_dev,
                                                                            data_power_dev);
        }

        CHECK_CUDA_RETURN_CODE(
                cudaMemcpyAsync(eps_dev, eps, sizeof(unsigned) * points_num, cudaMemcpyHostToDevice, stream)
        );
        // nsg pruning
//        CUDA_SYNC_STREAM(stream);
//        CHECK_CUDA_RETURN_CODE(cudaGetLastError());
        for (unsigned it = 0; it < times; ++it) {
//            CUDA_SYNC_STREAM(stream);
//            CHECK_CUDA_RETURN_CODE(cudaGetLastError());
            find_path<<<points_num, dim3(32, 2)>>>(out_degree, dim, eps_dev, graph_dev, data_power_dev, data_dev,
                                                   path_id_dev, path_distance_dev);

//            CUDA_SYNC_STREAM(stream);
//            CHECK_CUDA_RETURN_CODE(cudaGetLastError());
            CHECK_CUDA_RETURN_CODE(cudaMemsetAsync(reverse_num_dev, 0, sizeof(unsigned) * points_num, stream));
            for (int i = MAX_PATH_L - 1; i >= 0; --i) {
                path_to_reverse_candidates<<<2 * prop.multiProcessorCount, 1024, 0, stream>>>(i, points_num,
                                                                                              path_id_dev,
                                                                                              path_distance_dev,
                                                                                              reverse_id_dev,
                                                                                              reverse_distance_dev,
                                                                                              reverse_num_dev);
            }
            if (alphas_dev) {
                rng_update<<<points_num, dim3(32, 2), 0, stream>>>(out_degree, dim, graph_dev, nei_distance_dev,
                                                                   reverse_id_dev, reverse_distance_dev,
                                                                   reverse_num_dev,
                                                                   data_dev, data_power_dev, alphas_dev);
            } else {
                // rng_update_increamental<<<points_num, dim3(32, 2), 0, stream>>>(out_degree, dim, graph_dev,
                //                                                                 nei_distance_dev,
                //                                                                 reverse_id_dev, reverse_distance_dev,
                //                                                                 reverse_num_dev,
                //                                                                 data_dev, data_power_dev);
                rng_update_from_scratch<<<points_num, dim3(32, 2), 0, stream>>>(out_degree, dim, graph_dev,
                                                                                nei_distance_dev,
                                                                                reverse_id_dev,
                                                                                reverse_distance_dev, reverse_num_dev,
                                                                                data_dev,
                                                                                data_power_dev);
            }
        }
        if (is_make_ext) {
            CHECK_CUDA_RETURN_CODE(
                    cudaMemcpyAsync(reverse_id_dev, pin_graph, sizeof(unsigned) * out_degree * points_num,
                                    cudaMemcpyHostToDevice, stream));
            CHECK_CUDA_RETURN_CODE(
                    cudaMemcpyAsync(reverse_distance_dev, pin_distance, sizeof(float) * out_degree * points_num,
                                    cudaMemcpyHostToDevice, stream));
            make_ext_graph<<<points_num, (32, 2), 0, stream>>>(out_degree, graph_dev, reverse_id_dev,
                                                               reverse_distance_dev);
            CHECK_CUDA_RETURN_CODE(cudaDeviceSynchronize());
            CHECK_CUDA_LAST_ERROR();
            ext_graph_dev = reverse_id_dev;
            reverse_id_dev = 0;
        }
        // 下面要处理in-degree和out-degree，避免节点in-degree过小
        if (!async) {
            CUDA_SYNC_STREAM(stream);
            CHECK_CUDA_RETURN_CODE(cudaGetLastError());
            if (is_make_ext) {
                CUDA_FREE_ALL(path_id_dev, path_distance_dev, eps_dev, reverse_num_dev, reverse_distance_dev);
            } else {
                CUDA_FREE_ALL(path_id_dev, path_distance_dev, eps_dev, reverse_num_dev, reverse_id_dev,
                              reverse_distance_dev);
            }
            std::cout << "nsg pruning done" << std::endl;
        } else {
            nsgSyncFreePtrs.insert(nsgSyncFreePtrs.end(),
                                   {path_id_dev, path_distance_dev, eps_dev, reverse_num_dev, reverse_distance_dev});
            if (!is_make_ext) {
                nsgSyncFreePtrs.emplace_back(reverse_id_dev);
            }
            nsgSyncFreeHostPtrs.insert(nsgSyncFreeHostPtrs.end(), {pin_graph, pin_distance});
            needSyncNsgPruning = true;
        }
    }

    void GNNDescent::nsgPruningSync() {
        if (!needSyncNsgPruning) {
            return;
        }
        CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_id));
        CUDA_SYNC_STREAM(stream);
        CHECK_CUDA_RETURN_CODE(cudaGetLastError());
        for (auto ptr: nsgSyncFreePtrs) {
            CUDA_FREE_ALL(ptr);
        }
        for (auto ptr: nsgSyncFreeHostPtrs) {
            CUDA_FREE_HOST_ALL(ptr);
        }
        nsgSyncFreePtrs.clear();
        needSyncNsgPruning = false;
    }

    void GNNDescent::reversePruning(float threshold) {
        if (needSyncNsgPruning) {
            nsgPruningSync();
        }
        std::cout << "starting reverse pruning" << std::endl;
        CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_id));
        unsigned *reverse_id_dev;
        unsigned *reverse_num_dev;
        float *reverse_distance_dev;
        cudaMalloc((void **) &reverse_id_dev, sizeof(unsigned) * RESERVENUM * points_num);
        cudaMalloc((void **) &reverse_num_dev, sizeof(unsigned) * points_num);
        cudaMalloc((void **) &reverse_distance_dev, sizeof(float) * RESERVENUM * points_num);
        cudaMemsetAsync(reverse_num_dev, 0, sizeof(unsigned) * points_num, stream);
        sampleReverse<<<points_num, out_degree, 0, stream>>>(graph_dev, nei_distance_dev, reverse_num_dev,
                                                             reverse_id_dev, reverse_distance_dev);
        rng_update_from_scratch<<<points_num, dim3(32, 2), 0, stream>>>(out_degree, dim, graph_dev, nei_distance_dev,
                                                                        reverse_id_dev,
                                                                        reverse_distance_dev, reverse_num_dev, data_dev,
                                                                        data_power_dev);
        CUDA_SYNC_STREAM(stream);
        CHECK_CUDA_RETURN_CODE(cudaGetLastError());
        CUDA_FREE_ALL(reverse_distance_dev, reverse_num_dev, reverse_id_dev);
        std::cout << "reverse pruning done" << std::endl;
    }

    void
    GNNDescent::getOffsetIndexedGraph(vector<unsigned int> &values, unsigned int *offsets, unsigned int removeHead) {
        CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_id));
        if (needSyncNsgPruning) {
            nsgPruningSync();
        }
        unsigned *dev_offset;
        unsigned *dev_values;
        unsigned *dev_d_out;
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&dev_offset, sizeof(unsigned) * (points_num + 1)));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&dev_d_out, sizeof(unsigned) * (points_num + 1)));
        countOutDegree<<<points_num, dim3(32, 2), 0, stream>>>(out_degree, removeHead, graph_dev,
                                                               dev_d_out);
        CHECK_CUDA_RETURN_CODE(cudaMemsetAsync(dev_offset, 0, sizeof(unsigned) * (points_num + 1)));
        thrust::exclusive_scan(thrust::cuda::par.on(stream), thrust::device_ptr<unsigned>(dev_d_out),
                               thrust::device_ptr<unsigned>(dev_d_out) + points_num + 1,
                               thrust::device_ptr<unsigned>(dev_offset));
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpyAsync(offsets, dev_offset, sizeof(unsigned) * (points_num + 1), cudaMemcpyDeviceToHost,
                                stream));
//        CUDA_SYNC_STREAM(stream);
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&dev_values, sizeof(unsigned) * offsets[points_num]));
        flattenGraph<<<NUM_ITER(points_num, 64), 64, 0, stream>>>(points_num, out_degree, graph_dev,
                                                                  dev_offset, dev_values);
        values.resize(offsets[points_num]);
        CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(values.data(), dev_values, offsets[points_num] * sizeof(unsigned),
                                               cudaMemcpyDeviceToHost, stream));
        CUDA_SYNC_STREAM(stream);
        CUDA_FREE_ALL(dev_offset, dev_values, dev_d_out);
    }

    void GNNDescent::reorder(const unsigned int *old_to_new) {
        CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_id));
        if (needSyncNsgPruning) {
            nsgPruningSync();
        }
        unsigned *dev_old_to_new, *dev_new_graph;
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&dev_old_to_new, sizeof(unsigned) * points_num));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&dev_new_graph, sizeof(unsigned) * points_num * out_degree));
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpyAsync(dev_old_to_new, old_to_new, sizeof(unsigned) * points_num, cudaMemcpyHostToDevice,
                                stream));
        reorderGraph<<<NUM_ITER(points_num, 32), 32, 0, stream>>>(points_num, out_degree, graph_dev, dev_new_graph,
                                                                  dev_old_to_new);
        unsigned *tmp_dev = graph_dev;
        graph_dev = dev_new_graph;
        if (ext_graph_dev) {
            reorderGraph<<<NUM_ITER(points_num, 32), 32, 0, stream>>>(points_num, out_degree, ext_graph_dev, tmp_dev,
                                                                      dev_old_to_new);
            std::swap(ext_graph_dev, tmp_dev);
        }
        CUDA_SYNC_STREAM(stream);
        CUDA_FREE_ALL(tmp_dev, dev_old_to_new);
    }

    bool GNNDescent::getExtGraph(unsigned int n_keep, unsigned int *extGraph) {
        CHECK_CUDA_RETURN_CODE(cudaSetDevice(dev_id));
        if (ext_graph_dev == nullptr || n_keep > out_degree || n_keep == 0) { return false; }
        if (n_keep == out_degree) {
            CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(extGraph, ext_graph_dev, sizeof(unsigned) * out_degree * points_num,
                                                   cudaMemcpyDeviceToHost, stream));
            CUDA_SYNC_STREAM(stream);
        } else {
            unsigned *new_ext_graph_dev;
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&new_ext_graph_dev, sizeof(unsigned) * n_keep * points_num));
            cudaDeviceProp prop;
            cudaGetDeviceProperties(&prop, dev_id);
            adjust_line_size<<<prop.multiProcessorCount * 2, 1024, 0, stream>>>(points_num, out_degree, n_keep,
                                                                                ext_graph_dev, new_ext_graph_dev);
            CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(extGraph, new_ext_graph_dev, sizeof(unsigned) * n_keep * points_num,
                                                   cudaMemcpyDeviceToHost, stream));
            CUDA_SYNC_STREAM(stream);
        }
        return true;
    }
}