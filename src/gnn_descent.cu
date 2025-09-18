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

// n_sample 是每次new,old 分别sample的数目，实际上一共采样每行是4*sample，考虑正反邻居
// out_degree： 最终graph的出度
//points_num：向量数
// iter： 迭代数目
//n_reserve: 计算完距离保存多少个，因为计算距离与插入更新是不同的和函数。建议取值为4*sample，也可以略小一点
    void buildGraph(int iter, int n_sample, int out_degree, int points_num, int dim,
                    const float *data_load_float, unsigned *graph) {
        float* data_load_float = NULL;
        unsigned points_num, dim;
        load_data(fname, data_load_float, points_num, dim);
        // adjust the data range
        float tmp_ave = 0.0;
        for(unsigned i = 0; i < dim; i++)
            tmp_ave += abs(data_load_float[i]);
        tmp_ave /= dim;
        float norm_factor = 1.0;
        while(tmp_ave < 0.5){
            tmp_ave *= 10;
            norm_factor *= 10;
        }
        while(tmp_ave > 5){
            tmp_ave /= 10;
            norm_factor /= 10;
        }
        cout << "Points: " << points_num << ", Dim: " << dim << endl;

        // calculate the central point in the dataset
        float *center = new float [DIM];
        half *center_half = new half[DIM];
        for (unsigned j = 0; j < DIM; j++) center[j] = 0;
        for (unsigned i = 0; i < points_num; i++) {
            for (unsigned j = 0; j < DIM; j++) {
                center[j] += (data_load_float[i * DIM + j]);
            }
        }
        for (unsigned j = 0; j < DIM; j++) {
            center[j] /= (float)points_num;
            center_half[j] = __float2half(center[j]*norm_factor);
        }
        // float aa = compare(data_load_float + 123742 * DIM, center, DIM);
        // cout << "aaa: " << aa * aa << endl;
        half* center_dev;
        cudaMalloc((void**)&center_dev, dim * sizeof(half));
        cudaMemcpy(center_dev, center_half, sizeof(half) * dim, cudaMemcpyHostToDevice);

        half* data_half = new half[points_num * dim];
        for(unsigned i = 0; i < points_num * dim; i++){
            data_half[i] = __float2half(data_load_float[i]*norm_factor);
        }


        unsigned* graph_dev;
        cudaMalloc((void**)&graph_dev, points_num * K * sizeof(unsigned));
        unsigned* reverse_graph_dev;
        cudaMalloc((void**)&reverse_graph_dev, points_num * RESERVENUM * sizeof(unsigned));
        float* nei_distance;
        cudaMalloc((void**)&nei_distance, POINTS * K * sizeof(float));
        float* reverse_distance;
        cudaMalloc((void**)&reverse_distance, POINTS * RESERVENUM * sizeof(float));
        bool* nei_visit;
        cudaMalloc((void**)&nei_visit, POINTS * K * sizeof(bool));
        unsigned* reverse_num;
        cudaMalloc((void**)&reverse_num, POINTS * sizeof(unsigned));
        cudaMemset(reverse_num, 0, POINTS * sizeof(unsigned));
        unsigned* reverse_num_old;
        cudaMalloc((void**)&reverse_num_old, POINTS * sizeof(unsigned));
        cudaMemset(reverse_num_old, 0, POINTS * sizeof(unsigned));
        unsigned* new_num_global;
        cudaMalloc((void**)&new_num_global, POINTS * sizeof(unsigned));
        cudaMemset(new_num_global, 0, POINTS * sizeof(unsigned));
        unsigned* old_num_global;
        cudaMalloc((void**)&old_num_global, POINTS * sizeof(unsigned));
        cudaMemset(old_num_global, 0, POINTS * sizeof(unsigned));
        unsigned* hybrid_list;
        cudaMalloc((void**)&hybrid_list, POINTS * SAMPLE * 4 * sizeof(unsigned));
        half* data_dev;
        cudaMalloc((void**)&data_dev, points_num * dim * sizeof(half));
        cudaMemcpy(data_dev, data_half, points_num * dim * sizeof(half), cudaMemcpyHostToDevice);
        float* data_power_dev;
        cudaMalloc((void**)&data_power_dev, points_num * sizeof(float));
        cudaMemset(data_power_dev, 0, points_num * sizeof(float));

        dim3 grid(points_num, 1, 1);
        dim3 block(32, MAX_P / 32, 1);
        dim3 block2(32, 16, 1);
        dim3 block3(32, 3, 1);
        dim3 block4(32, 3, 1);

        unsigned all_it = iter/2, all_it2 = iter/2;
        auto start = std::chrono::high_resolution_clock::now();
        initialize_graph<<<points_num, 32>>>(graph_dev, points_num, nei_distance, nei_visit, K);
        cudaDeviceSynchronize();
        checkCudaErrors(cudaGetLastError());

        cal_power<<<points_num, DIM>>>(data_dev, data_power_dev, dim, DIM);
        cudaDeviceSynchronize();
        checkCudaErrors(cudaGetLastError());

        // Phase 1
        for(unsigned it = 0; it < all_it; it++){
            nn_descent_opt_sample<<<points_num, 32>>>(graph_dev, reverse_graph_dev, nei_visit ,reverse_num, reverse_num_old, new_num_global, old_num_global, hybrid_list, K);
            cudaDeviceSynchronize();
            checkCudaErrors(cudaGetLastError());
            nn_descent_opt_reverse_sample<<<points_num, 32>>>(graph_dev, reverse_graph_dev, reverse_num, reverse_num_old, new_num_global, old_num_global, hybrid_list, K);
            cudaDeviceSynchronize();
            checkCudaErrors(cudaGetLastError());
            reset_reverse_new_old_num<<<1000, 1024>>>(reverse_num,reverse_num_old,POINTS);
            cudaDeviceSynchronize();
            checkCudaErrors(cudaGetLastError());
            nn_descent_opt_cal<<<grid, block2>>>(graph_dev, reverse_graph_dev, data_dev, data_power_dev, it, reverse_distance, reverse_num, new_num_global, old_num_global, hybrid_list, DIM, K);
            cudaDeviceSynchronize();
            checkCudaErrors(cudaGetLastError());
            nn_descent_opt_merge<<<grid, block3>>>(graph_dev, reverse_graph_dev, it, all_it, nei_distance, reverse_distance, nei_visit, reverse_num, K);
            cudaDeviceSynchronize();
            checkCudaErrors(cudaGetLastError());
            reset_reverse_num<<<1000, 1024>>>(reverse_num,POINTS);
            cudaDeviceSynchronize();
            checkCudaErrors(cudaGetLastError());
        }
        cudaDeviceSynchronize();
        checkCudaErrors(cudaGetLastError());
        do_reverse_graph<<<points_num, 32>>>(graph_dev, reverse_graph_dev, nei_distance, reverse_distance, reverse_num, K);
        reset_visit_reversenum<<<points_num, 32>>>(reverse_graph_dev, nei_visit, reverse_num, POINTS, K);

        cudaDeviceSynchronize();
        checkCudaErrors(cudaGetLastError());
        // Phase 2
        for(unsigned it = 0; it < all_it2; it++){
            sample_kernel6<<<grid, block>>>(graph_dev, reverse_graph_dev, it, data_dev, points_num, all_it2, nei_distance, reverse_distance, nei_visit, reverse_num, DIM, K);
            if(it < all_it2 - 1) reset_reverse_num<<<1000, 1024>>>(reverse_num,POINTS);
        }
        cudaDeviceSynchronize();
        checkCudaErrors(cudaGetLastError());
        merge_reverse_plus<<<grid, block3>>>(graph_dev, reverse_graph_dev, nei_distance, reverse_distance, reverse_num, K);
        reset_reverse_num<<<1000, 1024>>>(reverse_num, POINTS);

        cudaDeviceSynchronize();
        checkCudaErrors(cudaGetLastError());
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<float> duration = end - start;
        std::cout << "time of GNN-Descent: " << duration.count() << "s" << std::endl;
    }
}