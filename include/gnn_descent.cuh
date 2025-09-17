//
// Created by xuyifei on 25-9-15.
//

#ifndef BI_INDEX_GNN_DESCENT_CUH
#define BI_INDEX_GNN_DESCENT_CUH

#include <cuda.h>
#include <cuda_fp16.h>

namespace gnn_descent {

    void buildGraph(int n_reserve, int iter, int n_sample, int out_degree, int points_num, int dim,
                    const float *data_load_float,unsigned *graph);

    struct __align__(8) half4 {
    half2 x, y;
};

__global__ void
initialize_graph(unsigned *graph, unsigned node_num, float *nei_distance, bool *nei_visit, unsigned K);

//    __global__ void
//    nn_descent_opt_sample(unsigned *graph, unsigned *reverse_graph, bool *nei_visit, unsigned *reverse_num,
//                          unsigned *reverse_num_old, unsigned *new_num_global, unsigned *old_num_global,
//                          unsigned *hybrid_list, unsigned K);
//
//    __global__ void nn_descent_opt_reverse_sample(unsigned *graph, unsigned *reverse_graph, unsigned *reverse_num,
//                                                  unsigned *reverse_num_old, unsigned *new_num_global,
//                                                  unsigned *old_num_global, unsigned *hybrid_list, unsigned K);
}

#endif //BI_INDEX_GNN_DESCENT_CUH
