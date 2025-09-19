//
// Created by xuyifei on 25-9-15.
//

#ifndef BI_INDEX_GNN_DESCENT_CUH
#define BI_INDEX_GNN_DESCENT_CUH

#include <cuda.h>
#include <cuda_fp16.h>

namespace gnn_descent {

    void buildGraph(int iter, int n_sample, int out_degree, int points_num, int dim,
                    const float *data_load_float, unsigned *graph,int qid);

    struct __align__(8) half4 {
    half2 x, y;
};

}

#endif //BI_INDEX_GNN_DESCENT_CUH
