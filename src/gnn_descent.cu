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
// tensor core乘法计算，每个warp每次计算tile宽度
#define BLK_W 16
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
        template<typename T>
        __device__ void bitonic_sort(unsigned len, T *arr) {
            const unsigned tid = threadIdx.y * blockDim.x + threadIdx.x;
            for (unsigned stride = 1; stride < len; stride <<= 1) {
                for (unsigned step = stride; step > 0; step >>= 1) {
                    for (unsigned k = tid; k < len / 2; k += blockDim.x * blockDim.y) {
                        unsigned a = 2 * step * (k / step);
                        unsigned b = k % step;
                        unsigned u = ((step == stride) ? (a + step - 1 - b) : (a + b));
                        unsigned d = a + b + step;
                        if (d < len && u < len && arr[u] > arr[d]) {
                            swap(arr[u], arr[d]);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        // 根据第一个升序排列，并同时调整第二个元素
        template<typename T1, typename T2>
        __device__ void bitonic_sort(unsigned len, T1 *arr, T2 *other) {
            const unsigned tid = threadIdx.y * blockDim.x + threadIdx.x;
            for (unsigned stride = 1; stride < len; stride <<= 1) {
                for (unsigned step = stride; step > 0; step >>= 1) {
                    for (unsigned k = tid; k < len / 2; k += blockDim.x * blockDim.y) {
                        unsigned a = 2 * step * (k / step);
                        unsigned b = k % step;
                        unsigned u = ((step == stride) ? (a + step - 1 - b) : (a + b));
                        unsigned d = a + b + step;
                        if (d < len && u < len && arr[u] > arr[d]) {
                            swap(arr[u], arr[d]);
                            swap(other[u], other[d]);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        // 根据第一个升序排列，并同时调整第二、三个元素
        template<typename T1, typename T2, typename T3>
        __device__ void bitonic_sort(unsigned len, T1 *arr, T2 *other1, T3 *other2) {
            const unsigned tid = threadIdx.y * blockDim.x + threadIdx.x;
            for (unsigned stride = 1; stride < len; stride <<= 1) {
                for (unsigned step = stride; step > 0; step >>= 1) {
                    for (unsigned k = tid; k < len / 2; k += blockDim.x * blockDim.y) {
                        unsigned a = 2 * step * (k / step);
                        unsigned b = k % step;
                        unsigned u = ((step == stride) ? (a + step - 1 - b) : (a + b));
                        unsigned d = a + b + step;
                        if (d < len && u < len && arr[u] > arr[d]) {
                            swap(arr[u], arr[d]);
                            swap(other1[u], other1[d]);
                            swap(other2[u], other2[d]);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        template<typename T>
        __device__ __forceinline__ void warp_sum(const unsigned laneid, T &val) {
#pragma unroll
            for (unsigned lane_mask = 16; lane_mask; lane_mask >>= 1) {
                val = __shfl_down_sync(0xffff'ffff, val, lane_mask, 32);
            }
            val = __shfl_sync(0xffff'ffff, val, 0, 32);
        }

        // 以warp为单位
        __device__ __forceinline__ float
        dist_func(const unsigned laneid, const unsigned dim, const half *vec1, const half *vec2) {
            half2 h2_val;
            h2_val.x = 0.0;
            h2_val.y = 0.0;
            for (int i = laneid; i < dim / 2; i += 32) {
                half2 tmp = __hsub2(reinterpret_cast<const half2 *>(vec1)[i], reinterpret_cast<const half2 *>(vec2)[i]);
                h2_val = __hfma2(tmp, tmp, h2_val);
            }
            float res = __half2float(h2_val.x) + __half2float(h2_val.y);
            warp_sum(laneid, res);
            return res;
        }
    }

    // Initialize the graph index using the GPU
    // gridDim n, blockDim, (32, K/32)
    // smme dim * 2 + K * 8
    __global__ void
    initialize_graph(unsigned *graph, unsigned node_num, float *nei_distance, unsigned K, const half *data,
                     unsigned dim) {
        extern __shared__ unsigned nei_list_shared[]; //K
        float *const nei_dist_shared = (float *) (nei_list_shared + K);//K
        half *const vec_shared = (half *) (nei_dist_shared + K); // dim
        unsigned bid = blockIdx.x, laneid = threadIdx.x, tid = threadIdx.x + threadIdx.y * blockDim.x;
        for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
            unsigned t = utils::cinn_nvgpu_uniform_random(clock() * (unsigned long long) bid,
                                                          node_num - 1); // (K = 32 * n, is this assumption correct?)
            nei_list_shared[i] = t + (t == blockIdx.x);

        }
        for (unsigned i = tid; i < dim; i += blockDim.x * blockDim.y) {
            vec_shared[i] = data[bid * dim + i];
        }
        __syncthreads();
        for (unsigned i = threadIdx.y; i < K; i += blockDim.y) {
            float d = utils::dist_func(laneid, dim, vec_shared, data + nei_list_shared[i] * dim);
            if (laneid == 0) {
                nei_dist_shared[bid * K + i] = d;
            }
        }
        __syncthreads();
        utils::bitonic_sort(K, nei_dist_shared, nei_list_shared);
        for (unsigned i = tid; i < K; i += blockDim.x * blockDim.y) {
            graph[bid * K + i] = nei_list_shared[i];
            nei_distance[bid * K + i] = nei_dist_shared[i];
        }
    }

    // gridDim(point_num) blockDim(32) dim%2==0
    __global__ void cal_power(const half *data_half, float *data_power, unsigned dim) {
        auto data2 = reinterpret_cast<const half2 *>(data_half + blockIdx.x * dim);
        half2 val2 = {__float2half(0.0f), __float2half(0.0f)};
        for (int i = threadIdx.x; i < dim / 2; i += blockDim.x) {
            val2 = __hadd2(val2, __hmul2(data2[i], data2[i]));
        }
        float val = __half2float(val2.x) + __half2float(val2.y);
        utils::warp_sum(threadIdx.x, val);
        if (threadIdx.x == 0) {
            data_power[blockIdx.x] = val;
        }
    }

//     在这之前需要memset sample_result为最大值
    // blockDim (32)
    // result 每行4*sample，前2sample对应new，后sample对应old
    __global__ void
    sample1(int K, int n_sample, const unsigned *graph, bool *nei_visit, unsigned *sample_result, unsigned *new_count,
            unsigned *old_count, unsigned *new_reverse_count, unsigned *old_reverse_count) {
        __shared__ unsigned new_count_shared, old_count_shared;
        unsigned tid = threadIdx.x;
        if (tid == 0) {
            new_count_shared = old_count_shared = 0;
        }
        nei_visit += K * blockIdx.x;
        graph += K * blockIdx.x;
        for (int i = tid; i < K; i += blockDim.x) {
            int v = graph[i];
            if (nei_visit[i]) { // old
                int pos;
                pos = atomicAdd(&old_count_shared, 1);
                if (pos < n_sample) {
                    sample_result[4 * n_sample * blockIdx.x + 2 * n_sample + pos] = v;
                }
                pos = atomicAdd(old_reverse_count + v, 1);
                if (pos < n_sample) {
                    sample_result[4 * n_sample * v + n_sample + pos] = i;
                }

            } else { // new
                int pos;
                pos = atomicAdd(&new_count_shared, 1);
                if (pos < n_sample) {
                    nei_visit[i] = true;
                    sample_result[4 * n_sample * blockIdx.x + pos] = v;
                }
                pos = atomicAdd(new_reverse_count + v, 1);
                if (pos < n_sample) {
                    sample_result[4 * n_sample * v + 3 * n_sample + pos] = i;
                }
            }
        }
        if (tid == 0) {
            new_count[blockIdx.x] = min(n_sample, new_count_shared);
            old_count[blockIdx.x] = min(n_sample, old_count_shared);
        }
    }
    // 目的是去重,写回sample_result,并修改new_count,old_count。reverse_count失效
    // shared mem 6*sample*sizeof(unsigned)
    __global__ void sample2(unsigned n_sample, unsigned *sample_result, unsigned *new_count, unsigned *old_count,
                            const unsigned *new_reverse_count, const unsigned *old_reverse_count) {
        __shared__ unsigned oc_shared, nc_shared;
        extern __shared__ unsigned new_shared[];
        unsigned *const old_shared = new_shared + 2 * n_sample;
        unsigned *const list_shared = old_shared + 2 * n_sample;
        unsigned tid = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
        unsigned nrc = min(n_sample, new_reverse_count[blockIdx.x]);
        unsigned orc = min(n_sample, old_reverse_count[blockIdx.x]);
        unsigned nc = new_count[blockIdx.x];
        unsigned oc = old_count[blockIdx.x];

        if (tid == 0) {
            oc_shared = 0;
            nc_shared = 0;
        }

        sample_result += 4 * n_sample * blockIdx.x;
        // 加载old
        for (unsigned i = tid; i < oc; i += blockDim.x) {
            old_shared[i] = sample_result[2 * n_sample + i];
        }
        for (unsigned i = tid; i < orc; i += blockDim.x) {
            old_shared[i + oc] = sample_result[3 * n_sample + i];
        }
        oc += orc; // 数目oc个

        // 加载new
        for (unsigned i = tid; i < nc; i += blockDim.x) {
            new_shared[i] = sample_result[i];
        }
        for (unsigned i = tid; i < nrc; i += blockDim.x) {
            new_shared[i + nc] = sample_result[n_sample + i];
        }
        nc += nrc; // 数目nc个
        // 对old排序
        utils::bitonic_sort(oc, old_shared);
//        去除new中与old相同的元素
        if (oc) {
            for (unsigned i = tid; i < nc; i += blockDim.x) {
                unsigned val = new_shared[i];
                unsigned tmp = oc, res_id = 0;
                while (tmp > 1) {
                    unsigned halfsize = tmp / 2;
                    unsigned cand = old_shared[res_id + halfsize];
                    res_id += ((cand < val) ? halfsize : 0);
                    tmp -= halfsize;
                }
                res_id += (old_shared[res_id] < val);
                if (res_id < oc && old_shared[res_id] == val) {
                    new_shared[i] = -1;
                }
            }
        }
        __syncthreads();
        // 对old内部去重,修改后写回sample_result
        for (unsigned i = tid + 1; i < oc; i += blockDim.x) {
            list_shared[i] = (old_shared[i] == old_shared[i - 1]) ? -1 : old_shared[i];
        }
        if (tid == 0) {
            list_shared[0] = old_shared[0];
        }
        __syncthreads();
        for (unsigned i = tid; i < oc; i += blockDim.x) {
            int t = list_shared[i];
            if (t != -1) {
                int pos = atomicAdd(&oc_shared, 1);
                sample_result[2 * n_sample + pos] = t;
            }
        }
        // 对new内部去重
        for (unsigned i = tid + 1; i < nc; i += blockDim.x) {
            list_shared[i] = (new_shared[i - 1] == new_shared[i]) ? -1 : new_shared[i];
        }
        if (tid == 0) {
            list_shared[0] = new_shared[0];
        }
        __syncthreads();
        for (unsigned i = tid; i < nc; i += blockDim.x) {
            int t = list_shared[i];
            if (t != -1) {
                int pos = atomicAdd(&nc_shared, 1);
                sample_result[pos] = t;
            }
        }
        __syncthreads();
        if (tid == 0) {
            old_count[blockIdx.x] = oc_shared;
            new_count[blockIdx.x] = nc_shared;
        }
    }
    // blockDim (32, 2*n_sample / BLK_W, 2*n_sample / BLK_W)
    // SS >= 2*n_sample
    __global__ void cal_merge(unsigned K, unsigned n_sample, unsigned dim, unsigned *graph, unsigned *sample_result,
                              unsigned *new_count, unsigned *old_count, unsigned *lock, const half *data,
                              const float *data_power) {
        static_assert(SS % BLK_W == 0);
        extern __shared__ half new_data_shared[]; //2*n_sample * SS
        half *const old_data_shared = new_data_shared + 2 * n_sample * SS;//2*n_sample * SS
        unsigned *const old_nn_shared = (unsigned *) (old_data_shared + 2 * n_sample * SS);// 2*n_sample
        unsigned *const new_nn_shared = (unsigned *) (old_nn_shared + 2 * n_sample);
        const int tid = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
        unsigned nc = new_count[blockIdx.x], oc = old_count[blockIdx.x];
        if (nc == 0) { return; }
        {
            sample_result += 4 * n_sample * blockIdx.x;
            unsigned blk_dim = blockDim.x * blockDim.y * blockDim.z;
            if (tid < blk_dim / 2) { // load new
                for (unsigned i = tid; i < n_sample; i += blk_dim / 2) {
                    if (i < nc) {
                        new_nn_shared[i] = sample_result[i];
                    } else {
                        new_nn_shared[i] = 0;
                    }
                }
            } else { // load old
                for (unsigned i = tid - blk_dim / 2; i < n_sample; i += blk_dim / 2) {
                    if (i < oc) {
                        old_nn_shared[i] = sample_result[2 * n_sample + i];
                    } else {
                        old_nn_shared[i] = 0;
                    }
                }
            }
        }
        __syncthreads();
        if (oc) {
            wmma::fragment<wmma::matrix_a, BLK_W, BLK_W, BLK_W, half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, BLK_W, BLK_W, BLK_W, half, wmma::col_major> b_frag;
            wmma::fragment<wmma::accumulator, BLK_W, BLK_W, BLK_W, float> acc_frag;
            wmma::fill_fragment(acc_frag, 0.0f);
            for (unsigned d = 0; d < dim; d += SS) {
                unsigned subvec_len = min(SS, dim - d);
                // load new vec
                for (unsigned i = threadIdx.y + threadIdx.z * blockDim.y; i < nc; i += blockDim.y * blockDim.z) {
                    // load vec for new_nn_shared[i] to (new_data_shared+i*SS)
                    for (unsigned j = threadIdx.x; j < SS / 2; j += blockDim.x) {
                        reinterpret_cast<half2 *>(new_data_shared + i * SS)[j] =
                                (j * 2 < subvec_len) ? reinterpret_cast<const half2 *>(
                                        data + new_nn_shared[i] * dim + d)[j] : half2(0.0, 0.0);
                    }
                }
                // load old vec
                for (unsigned i = threadIdx.y + threadIdx.z * blockDim.y; i < oc; i += blockDim.y * blockDim.z) {
                    for (unsigned j = threadIdx.x; j < SS / 2; j += blockDim.x) {
                        reinterpret_cast<half2 *>(old_data_shared + i * SS)[j] =
                                (j * 2 < subvec_len) ? reinterpret_cast<const half2 *>(
                                        data + old_nn_shared[i] * dim + d)[j] : half2(0.0, 0.0);
                    }
                }
                __syncthreads();
                // 每个warp处理的数据为new：threadIdx.y*BLK_W, old: threadIdx.z*BLK_W
                // 于是a矩阵原始尺寸为（n_sample,SS）, b 矩阵原始尺寸为（n_sample，SS），b矩阵需要转置
                for (unsigned i = 0; i < SS / BLK_W; ++i) {
                    wmma::load_matrix_sync(a_frag, new_data_shared + SS * threadIdx.y * BLK_W + i * BLK_W, SS);
                    wmma::load_matrix_sync(b_frag, old_data_shared + SS * threadIdx.z * BLK_W + i * BLK_W, SS);
                    wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
                }
                __syncthreads();
            }
            // 要考虑power,从内积转化为l2
            for(unsigned i=0;i<acc_frag.num_elements;++i){

            }

            // 完成距离计算，下面写入数据并合并
            // 因为显存不足，所以要写入4次数据，每次只利用一半。前两次利用old更新new，我们需要保留完整的行，于是使用行优先；后两次使用new更新old，需要保留完整的列，于是使用列优先布局
            // 写入的矩阵大小为（2*n_sample）**2，但是每次只利用一半
//            float *dist = (float*)new_data_shared;
//            wmma::store_matrix_sync(dist,acc_frag,2*n_sample,wmma::mem_row_major);
//            __syncthreads();

        }
    }

// n_sample 是每次new,old 分别sample的数目，实际上一共采样每行是4*sample，考虑正反邻居
// out_degree： 最终graph的出度
//points_num：向量数
// iter： 迭代数目
//n_reserve: 计算完距离保存多少个，因为计算距离与插入更新是不同的和函数。建议取值为4*sample，也可以略小一点
    void buildGraph(int iter, int n_sample, int out_degree, int points_num, int dim,
                    const float *data_load_float, unsigned *graph) {
        // adjust the data range
        float tmp_ave = 0.0f;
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
        unsigned *graph_dev; // out_degree
        cudaMalloc((void **) &graph_dev, points_num * out_degree * sizeof(unsigned));
        unsigned *reverse_graph_dev;// reserve
        cudaMalloc((void **) &reverse_graph_dev, points_num * 4 * n_sample * sizeof(unsigned));
        float *nei_distance;// out_degree
        cudaMalloc((void **) &nei_distance, points_num * out_degree * sizeof(float));
        float *reverse_distance; // reserve
        cudaMalloc((void **) &reverse_distance, points_num * 4 * n_sample * sizeof(float));
        bool *nei_visit; // out_degree
        cudaMalloc((void **) &nei_visit, points_num * out_degree * sizeof(bool));
        cudaMemset(nei_visit, 0, points_num * out_degree);
        unsigned *reverse_num; // 1
        cudaMalloc((void **) &reverse_num, points_num * sizeof(unsigned));
        cudaMemset(reverse_num, 0, points_num * sizeof(unsigned));
        unsigned *reverse_num_old; // 1
        cudaMalloc((void **) &reverse_num_old, points_num * sizeof(unsigned));
        cudaMemset(reverse_num_old, 0, points_num * sizeof(unsigned));
        unsigned *new_num_global; // 1
        cudaMalloc((void **) &new_num_global, points_num * sizeof(unsigned));
        cudaMemset(new_num_global, 0, points_num * sizeof(unsigned));
        unsigned *old_num_global; // 1
        cudaMalloc((void **) &old_num_global, points_num * sizeof(unsigned));
        cudaMemset(old_num_global, 0, points_num * sizeof(unsigned));
        unsigned *locks; // 1
        cudaMalloc((void **) locks, points_num * sizeof(unsigned));
        cudaMemset(locks, 0, points_num * sizeof(unsigned));
//        unsigned *hybrid_list;
//        cudaMalloc((void **) &hybrid_list, points_num * n_sample * 4 * sizeof(unsigned));
        half *data_dev; // half dim
        cudaMalloc((void **) &data_dev, points_num * dim * sizeof(half));
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpy(data_dev, data_half, points_num * dim * sizeof(half), cudaMemcpyHostToDevice));
        float *data_power_dev; // float 1
        cudaMalloc((void **) &data_power_dev, points_num * sizeof(float));
        CHECK_CUDA_RETURN_CODE(cudaMemset(data_power_dev, 0, points_num * sizeof(float)));
        assert(dim % 2 == 0);

        dim3 grid(points_num, 1, 1);

        auto start = std::chrono::high_resolution_clock::now();

        initialize_graph<<<points_num, dim3(32, NUM_ITER(out_degree, 32), 1), 8 * out_degree + dim * 2>>>(graph_dev,
                                                                                                          points_num,
                                                                                                          nei_distance,
                                                                                                          out_degree,
                                                                                                          data_dev,
                                                                                                          dim);
        cal_power<<<points_num, 32>>>(data_dev, data_power_dev, dim);
        CHECK_CUDA_RETURN_CODE(cudaDeviceSynchronize());

        // Phase 1
        for (unsigned it = 0; it < iter; it++) {
            unsigned *const new_reverse_count_dev = reverse_num;
            unsigned *const old_reverse_count_dev = reverse_num_old;
            cudaMemset(new_num_global, 0, sizeof(unsigned) * points_num);
            cudaMemset(old_num_global, 0, sizeof(unsigned) * points_num);
            cudaMemset(new_reverse_count_dev, 0, sizeof(unsigned) * points_num);
            cudaMemset(old_reverse_count_dev, 0, sizeof(unsigned) * points_num);
            sample1<<<grid, 32>>>(out_degree, n_sample, graph_dev, nei_visit, reverse_graph_dev, new_num_global,
                                  old_num_global, new_reverse_count_dev, old_reverse_count_dev);
            CHECK_CUDA_RETURN_CODE(cudaDeviceSynchronize());
            CHECK_CUDA_LAST_ERROR();
            sample2<<<grid, 32, 6 * n_sample * sizeof(unsigned)>>>(n_sample, reverse_graph_dev, new_num_global,
                                                                   old_num_global, new_reverse_count_dev,
                                                                   old_reverse_count_dev);
            CHECK_CUDA_RETURN_CODE(cudaDeviceSynchronize());
            CHECK_CUDA_LAST_ERROR();
            std::cout << it << " ";
        }
        delete[] data_half;
        CHECK_CUDA_RETURN_CODE(
                cudaMemcpy(graph, graph_dev, sizeof(unsigned) * points_num * out_degree, cudaMemcpyDeviceToHost));
    }
}