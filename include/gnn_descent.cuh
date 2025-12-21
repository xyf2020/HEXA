//
// Created by xuyifei on 25-9-15.
//

#ifndef BI_INDEX_GNN_DESCENT_CUH
#define BI_INDEX_GNN_DESCENT_CUH

#include <cuda.h>
#include <cuda_fp16.h>
#include <vector>
#include "kmeans.cuh"
#include "cuda_utils.cuh"

namespace gnn_descent {
    struct __align__(8) half4 {
    half2 x, y;
};
using std::vector;

class GNNDescent {
public:
    // g表示自己所在的graph编号
    GNNDescent(unsigned out_degree, unsigned points_num, unsigned dim, unsigned dev_id, const float *data,
               const float *graphCentroids = nullptr, unsigned nGraph = 0, unsigned g = 0, float max_alpha = 1.0f,unsigned nOmpThread=1);

//    GNNDescent(FastKmeans&& fastKmeans, unsigned out_degree, unsigned )

    ~GNNDescent() {
        cudaStreamDestroy(stream);
        CUDA_FREE_ALL(data_dev, data_power_dev, graph_dev, nei_distance_dev, nei_visit_dev,alphas_dev,ext_graph_dev);
    }

    void buildGraph(unsigned iter);

    void getGraph(unsigned *graph);

    void nsgPruning(const unsigned *eps, unsigned times = 1, bool async = false,bool is_make_ext=false);

//    void nsgPruningBiased(const unsigned *eps);

    void nsgPruningSync();

    // removeHead指的是，删除编号小于removeHead的节点的入边
    void getOffsetIndexedGraph(std::vector<unsigned> &values, unsigned *offsets, unsigned removeHead = 0);

    // 修改graph和nei_distance，但是nei_visit失效
    void reversePruning(float threshold);

    void reorder(const unsigned *old_to_new);

    bool getExtGraph(unsigned n_keep, unsigned *extGraph);

protected:
    bool needSyncNsgPruning = false;
    std::vector<void *> nsgSyncFreePtrs;
        std::vector<void *> nsgSyncFreeHostPtrs;
    unsigned dim;
    unsigned points_num;
    unsigned dev_id;
    unsigned out_degree;
    cudaStream_t stream;
    half *data_dev;
    float *data_power_dev;
    unsigned *graph_dev;
    float *nei_distance_dev;
    uint8_t *nei_visit_dev;
    float *alphas_dev = nullptr;
    unsigned *ext_graph_dev=nullptr;

    const float *data;
};

void buildGraph(int iter, int out_degree, int points_num, int dim, const float *data_load_float, unsigned *graph,
                int dev_id);


}

#endif //BI_INDEX_GNN_DESCENT_CUH
