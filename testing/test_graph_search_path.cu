//
// Created by xuyifei on 25-9-15.
//

#include <omp.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <iostream>
#include <vector>
#include <mma.h>
#include <algorithm>
#include <numeric>
#include <string>
#include <cassert>
#include <fstream>
#include <atomic>
#include "file_vector_reader.h"
#include "graph_searcher.h"
#include "distance_utils.h"
#include "random_utils.h"
#include "evaluator.h"
#include "gnn_descent.cuh"
#include "kmeans.cuh"


#define DISTURB
#define TAGORE

using std::vector, std::string;
using namespace nvcuda;


void checkGpuResources() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    std::cout << "GPU: " << prop.name << std::endl;
    std::cout << "Max threads per block: " << prop.maxThreadsPerBlock << std::endl;
    std::cout << "Max grid size: (" << prop.maxGridSize[0] << ", "
              << prop.maxGridSize[1] << ", " << prop.maxGridSize[2] << ")" << std::endl;
}

void build(const string &nnFilename, int dim, int n, const float *data) {
    checkGpuResources();
    int m = 64;
    vector<unsigned> flattenedGraph;
    vector<unsigned> offset(n + 1);
    Timer timer;
    std::cout << "start build graph" << std::endl;
    timer.start();
    gnn_descent::GNNDescent gnnDescent(m, n, dim, 0, data);
    gnnDescent.buildGraph(15);
    vector<unsigned> eps(n);
    // 123742 sift1m
//    419288 deep1m
    std::fill(eps.begin(), eps.end(), 419288);
    gnnDescent.nsgPruning(eps.data(), 2, false, false);
    gnnDescent.getOffsetIndexedGraph(flattenedGraph, offset.data(), 0);
    timer.stop();
    for (unsigned i = 0; i < n; ++i) {
        for (unsigned j = offset[i] + 1; j < offset[i + 1]; ++j) {
            if (flattenedGraph[j] == flattenedGraph[j - 1]) {
                std::cout << i << " " << j - offset[i] << " " << flattenedGraph[j] << std::endl;
//                throw "duplicated element";
            }
            if (flattenedGraph[j] < flattenedGraph[j - 1] || flattenedGraph[j] >= n) {
                std::cout << i << " " << j - offset[i] << " " << flattenedGraph[j - 1] << " " << flattenedGraph[j]
                          << std::endl;
            }
        }
    }
    std::cout << "build graph done, time: " << timer.formatted_time() << std::endl;
//    offset[0] = 0;
//    for (int i = 0; i < n; ++i) {
//        int j = 0;
//        for (; j < m && graph[i * m + j] < n; ++j);
//        offset[i + 1] = offset[i] + j;
//    }
    std::ofstream out(nnFilename, std::ios::binary);
    out.write((const char *) offset.data(), sizeof(unsigned) * (n + 1));
    out.write((const char *) flattenedGraph.data(), sizeof(unsigned) * flattenedGraph.size());
//    for (int i = 0; i < n; ++i) {
//        out.write((const char *) (graph.data() + (size_t) i * m), sizeof(unsigned) * (offset[i + 1] - offset[i]));
//    }
    std::cout << "graph saved: " << nnFilename << std::endl;
}

int main() {
    constexpr unsigned efSearch = 50;
    string baseFilename="/home/xuyifei/ann_data/deep1m/deep1m_base.fbin";
//    string baseFilename = "/home/xuyifei/ann_data/sift1m/base.fbin";
#ifndef DISTURB
    string queryFilename = "/data1/xuyifei/ann_data/sift1m/sift1m_query.fbin";
    string gtFilename = "/data1/xuyifei/ann_data/sift1m/sift1m_groundtruth.ibin";
#endif
#ifdef TAGORE
    string nnFilename="/home/xuyifei/projects/Tagore/nsg_graph_deep1m.bin";
//    string nnFilename = "/home/xuyifei/projects/Tagore/build/index.data";
#else
//    string nnFilename = "/home/xuyifei/projects/bi_index/test_data/tmp_graph_sift1m.bin";
    string nnFilename = "/home/xuyifei/projects/bi_index/test_data/tmp_graph_deep1m.bin";
#endif
    string extNbFilename="/home/xuyifei/projects/bi_index/test_data/deep1m_exact_nn_dists.fbin";
//    string extNbFilename = "/home/xuyifei/projects/bi_index/test_data/sift1m_exact_nn_dists.fbin";
    int dim, n;
    FileVectorReader<float> reader(baseFilename);
    dim = reader.getDim();
    n = reader.getN();
    vector<float> data((size_t) n * dim);
    {
        std::ifstream in(baseFilename, std::ios::binary);
        in.seekg(8, in.beg);
        in.read((char *) data.data(), (size_t) n * dim * sizeof(float));
        assert(in.gcount() == (size_t) n * dim * sizeof(float));
    }
#ifdef DISTURB
    std::cout << "disturbing mode!!" << std::endl;
    vector<float> dist_to_nn(n);
    {
        std::ifstream in(extNbFilename, std::ios::binary);
        in.seekg(8, in.beg);
        in.read((char *) dist_to_nn.data(), n * 4);
    }
#else
    unsigned nq;
    vector<float> query;
    {
        std::ifstream in(queryFilename, std::ios::binary);
        in.read((char *) (&nq), 4);
        in.seekg(4, in.cur);
        query.resize(nq * dim);
        in.read((char *) query.data(), 4 * query.size());
    }
    vector<int> gt;

    {
        std::ifstream in(gtFilename, std::ios::binary);
        in.seekg(8, in.cur);
        gt.resize(nq * 100);
        in.read((char *) gt.data(), 4 * gt.size());
    }
#endif
#ifndef TAGORE
    build(nnFilename, dim, n, data.data());
#endif
    int m = 0;
    vector<int> adj;
    unsigned ep_point = 0;
    Timer timer;
#ifdef TAGORE
    {
        std::ifstream in(nnFilename, std::ios::binary);
        in.read((char *) (&m), 4);
        in.read((char *) (&ep_point), 4);
        std::cout << "m: " << m << ", ep: " << ep_point << ", n:" << n << std::endl;
        size_t ne=0;
        adj.resize((size_t) m * n, -1);
        for (unsigned i = 0; i < n; ++i) {
            unsigned t;
            in.read((char *) (&t), 4);
            ne+=t;
            in.read((char *) (adj.data() + i * m), t * 4);
        }
        unsigned t;
        in.read((char *) &t, 1);
        if (!in.eof()) {
            std::cout << "Err" << std::endl;
        } else {
            std::cout << "read done, average out degree: "<<(double)ne/n << std::endl;
        }
    }
#else
    {
        vector<int> value;
        vector<uint32_t> offset;
        offset.reserve(n + 1);
        std::ifstream in(nnFilename, std::ios::binary);
        offset.resize(n + 1);
        in.read((char *) offset.data(), sizeof(uint32_t) * (n + 1));
        size_t n_edge = offset.back();
        std::cout << "average out degree: " << (float) n_edge / n << std::endl;
        assert(in.gcount() == sizeof(uint32_t) * (n + 1));
        value.resize(offset.back());
        in.read((char *) value.data(), sizeof(int) * value.size());
        assert(in.gcount() == sizeof(int) * value.size());
        for (int i = 0; i < n; ++i) {
            m = std::max(m, (int) offset[i + 1] - (int) offset[i]);
        }
        adj.resize(n * m, -1);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            memcpy(adj.data() + i * m, value.data() + offset[i], sizeof(int) * (offset[i + 1] - offset[i]));
        }
    }
#endif
    int n0 = n / 100;
    std::cout << "============================" << std::endl;
    {
        std::cout << "center as EP, only one EP: " << std::endl;
        vector<double> center(dim, 0);
        for (int i = 0; i < n; ++i) {
            for (int d = 0; d < dim; ++d) {
                center[d] += data[i * dim + d];
            }
        }
        vector<float> fcenter(dim);
        for (int d = 0; d < dim; ++d) { fcenter[d] = center[d] / n; }
        int ep = -1;
        float dep = std::numeric_limits<float>::max();
        {
            distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier querier(dim, fcenter.data());
            for (int i = 0; i < n; ++i) {
                float d = querier(data.data() + i * dim);
                if (d < dep) {
                    dep = d;
                    ep = i;
                }
            }
            std::cout << "ep: " << ep << " distance center to ep: " << dep << std::endl;
#ifndef TAGORE
            ep_point = ep;
#endif
        }
        vector<int> pathLength(n0);
        vector<unsigned> dist_cnt(n0);
        int nr = 0;
        timer.start();
#pragma omp parallel for
        for (int i = 0; i < n0; ++i) {
            vector<int> path;
            vector<int> cur_eps;
            cur_eps.emplace_back(ep);
            dist_cnt[i] = GraphSearcher::beamSearchGetPath<float, float, DistanceType::l2>(efSearch, m, n, dim, cur_eps,
                                                                                           i,
                                                                                           adj,
                                                                                           path, data.data());
            pathLength[i] = path.size() - 1;
            if (path.empty()) {
#pragma omp atomic
                ++nr;
            }
        }
        timer.stop();
        unsigned cnt = 0;
        int t = 0;
        for (int i = 0; i < n0; ++i) {
            if (pathLength[i] != -1) {
                cnt += dist_cnt[i];
                ++t;
            }
        }
        assert(t + nr == n0);
        std::cout << " search time: " << timer.formatted_time() << std::endl;
        std::cout << "avg path length (without non-reachable): "
                  << (float) std::accumulate(pathLength.begin(), pathLength.end(), 0, [&](int acc, int cur) {
                      if (cur >= 0) {
                          return acc + cur;
                      } else {
                          return acc;
                      }
                  }) / (n0 - nr) << ", number of non-reachable point: " << nr << ", avg dist compute: "
                  << (float) cnt / (n0 - nr) << std::endl;
        std::cout << "path length: ";
        pathLength.clear();
#ifdef DISTURB
        pathLength.resize(n);
        dist_cnt.resize(n);
#ifdef TAGORE
        for (unsigned _efSearch: {40,50})
#else
        for (unsigned _efSearch: {1,2,3,4,5,7,10,15,20,30})
#endif
        {
#pragma omp parallel for num_threads(28) schedule(dynamic, 50)
            for (int i = 0; i < n; ++i) {
                vector<int> path;
                vector<int> cur_eps;
                cur_eps.emplace_back(ep_point);
                std::mt19937 engin(i * n + i);
                std::uniform_real_distribution<float> rd(-1.0f, 1.0f);
                vector<float> vq(dim);
                float len = 0;
                for (unsigned j = 0; j < dim; ++j) {
                    vq[j] = rd(engin);
                    len += vq[j] * vq[j];
                }
                std::uniform_real_distribution<float> rd1(0.1f, 0.225f);
                len = std::sqrt(rd1(engin) * dist_to_nn[i] / len);
                for (unsigned j = 0; j < dim; ++j) {
                    vq[j] = len * vq[j] + data[(size_t) i * dim + j];
                }
                auto _d = GraphSearcher::beamSearchGetPath<float, float, DistanceType::l2>(_efSearch, m, n, dim, cur_eps,
                                                                                           i,
                                                                                           adj, path, data.data(),
                                                                                           vq.data());

                pathLength[i] = ((int) path.size()) - 1;
                dist_cnt[i] = _d;
            }
            size_t hit=0,tc=0;
            for(unsigned i=0;i<n;++i){
                if(pathLength[i]>0){
                    ++hit;
                    tc+=dist_cnt[i];
                }
            }
            std::cout<<"efSearch: "<<_efSearch<<", recall: "<<(double)hit/n<<", average dist: "<<(double)tc/hit<<std::endl;
        }

#else
#ifdef TAGORE
        for (unsigned _efSearch: {1, 2, 3, 5, 10, 20, 30, 40, 50, 60, 70, 80, 100,110,120,130,140,150,160,170,180,190,200})
#else
            for(unsigned _efSearch:{1,5,10,20,30,40,50,60,70,80,90,100,120,130,140,150,160})
#endif
        {
            pathLength.clear();
            dist_cnt.clear();
            pathLength.resize(nq);
            dist_cnt.resize(nq);
#pragma omp parallel for num_threads(28) schedule(dynamic, 50)
            for (int i = 0; i < nq; ++i) {
                vector<int> path;
                vector<int> cur_eps;
                cur_eps.emplace_back(ep_point);
                auto _d = GraphSearcher::beamSearchGetPath<float, float, DistanceType::l2>(_efSearch, m, n, dim,
                                                                                           cur_eps,
                                                                                           gt[i * 100],
                                                                                           adj, path, data.data(),
                                                                                           query.data() + i * dim);

                pathLength[i] = ((int) path.size()) - 1;
                dist_cnt[i] = _d;
            }
            unsigned unreach = 0;
            size_t l = 0;
            size_t ld = 0;
            for (unsigned i = 0; i < nq; ++i) {
                if (pathLength[i] < 0) {
                    unreach++;
                } else {
                    l += pathLength[i];
                    ld += dist_cnt[i];
                }
            }
            std::cout << "query: efSearch:" << _efSearch << ", 1-nn recall: " << 1.0 - (double) unreach / nq
                      << ", avg path len: "
                      << (double) l / (nq - unreach) << ", avg dist: " << (double) ld / (nq - unreach) << std::endl;
        }
#endif
        std::cout << std::endl;

    }

    std::cout << "============================" <<
              std::endl;

    {
        vector<int> pathLength(n0);
        vector<unsigned> dist_cnt(n0);
        std::cout << "closest ep in random 100 points" <<
                  std::endl;
        vector<unsigned> eps(100);
        RandomUtils::sampleInteger(eps, n, 100);
        timer.start();

        int nr = 0;
#pragma omp parallel for
        for (
                int i = 0;
                i < n0;
                ++i) {
            float dist = std::numeric_limits<float>::max();
            int ep = -1;
            distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier querier(dim, data.data() +
                                                                                                        dim * i);
            for (
                auto e
                    : eps) {
                float d = querier(data.data() + dim * e);
                if (d < dist) {
                    dist = d;
                    ep = e;
                }
            }
            assert(ep >= 0);
            vector<int> path;
            vector<int> cur_eps;
            cur_eps.
                    emplace_back(ep);
            dist_cnt[i] = GraphSearcher::beamSearchGetPath<float, float, DistanceType::l2>(20, m, n, dim, cur_eps, i,
                                                                                           adj, path, data.

                            data()

            );
            pathLength[i] = path.

                    size()

                            - 1;
            if (path.

                    empty()

                    ) {
#pragma omp atomic
                ++
                        nr;
            }
        }
        timer.

                stop();

        int cnt = 0;
        for (
                int i = 0;
                i < n0;
                ++i) {
            if (pathLength[i] != -1) {
                cnt += dist_cnt[i];
            }
        }
        std::cout << " search time: " << timer.formatted_time() << std::endl;
        std::cout << "avg path length (without non-reachable): "
                  << (float) std::accumulate(pathLength.begin(), pathLength.end(), 0, [&](int acc, int cur) {
                      if (cur >= 0) { return acc + cur; } else { return acc; }
                  }) / (n0 - nr) << ", number of non-reachable point: " << nr
                  << ", avg dist compute: "
                  << (float) cnt / (n0 - nr) <<
                  std::endl;

    }

    std::cout << "============================" <<
              std::endl;

    {
        vector<int> pathLength(n0);
        vector<unsigned> dist_cnt(n0);
        std::cout << "closest ep in 100 cluster centroids" <<
                  std::endl;
        cublasLtHandle_t handle;
        cublasLtCreate(&handle);
        Kmeans kmeans(n, dim, 100, data.data(), handle, 0);
        kmeans.iterate(20);
        vector<float> centroids(100 * dim);
        kmeans.
                getCentroids(centroids
                                     .

                                             data()

        );
        vector<int> point_to_cls(n);
        vector<float> point_to_cls_dist(n);
        kmeans.
                getAssign(point_to_cls.data(), point_to_cls_dist.data(), nullptr);
        vector<int> closest_point_in_cls(100, -1);
        vector<float> closest_dist_in_cls(100, std::numeric_limits<float>::max());
        for (
                int i = 0;
                i < n;
                ++i) {
            int cls = point_to_cls[i];
            if (closest_dist_in_cls[cls] > point_to_cls_dist[i]) {
                closest_dist_in_cls[cls] = point_to_cls_dist[i];
                closest_point_in_cls[cls] =
                        i;
            }
        }
        cublasLtDestroy(handle);
        timer.

                start();

        int nr = 0;
#pragma omp parallel for
        for (
                int i = 0;
                i < n0;
                ++i) {
            float dist = std::numeric_limits<float>::max();
            int ep = -1;
            distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier querier(dim,
                                                                                                   data.data() +
                                                                                                   dim * i);
            for (
                    int j = 0;
                    j < 100; ++j) {
                float d = querier(centroids.data() + dim * j);
                if (d < dist) {
                    dist = d;
                    ep = j;
                }
            }
            ep = closest_point_in_cls[ep];
            assert(ep < n);
            assert(ep >= 0);
            vector<int> path;
            vector<int> cur_eps;
            cur_eps.
                    emplace_back(ep);
            dist_cnt[i] = GraphSearcher::beamSearchGetPath<float, float, DistanceType::l2>(20, m, n, dim, cur_eps, i,
                                                                                           adj,
                                                                                           path, data.

                            data()

            );
            pathLength[i] = path.

                    size()

                            - 1;
            if (path.

                    empty()

                    ) {
#pragma omp atomic
                ++
                        nr;
            }
        }
        timer.

                stop();

        int cnt = 0;
        for (
                int i = 0;
                i < n0;
                ++i) {
            if (pathLength[i] != -1) {
                cnt += dist_cnt[i];
            }
        }
        std::cout << " search time: " << timer.

                formatted_time()

                  <<
                  std::endl;
        std::cout << "avg path length (without non-reachable): "
                  << (float)
                             std::accumulate(pathLength
                                                     .

                                                             begin(), pathLength

                                                     .

                                                             end(),

                                             0, [&](
                                             int acc,
                                             int cur
                                     ) {
                                         if (cur >= 0) {
                                             return acc +
                                                    cur;
                                         } else {
                                             return
                                                     acc;
                                         }
                                     }) / (n0 - nr) << ", number of non-reachable point: " << nr
                  << ", avg dist compute: "
                  << (float) cnt / (n0 - nr) <<
                  std::endl;
    }
    std::cout << "============================" <<
              std::endl;
    {
        vector<int> pathLength(n0);
        vector<unsigned> dist_cnt(n0);
        std::cout << "closest ep in 1000 cluster centroids" <<
                  std::endl;
        cublasLtHandle_t handle;
        cublasLtCreate(&handle);
        Kmeans kmeans(n, dim, 1000, data.data(), handle, 0);
        kmeans.iterate(20);
        vector<float> centroids(1000 * dim);
        kmeans.
                getCentroids(centroids
                                     .

                                             data()

        );
        vector<int> point_to_cls(n);
        vector<float> point_to_cls_dist(n);
        kmeans.
                getAssign(point_to_cls
                                  .

                                          data(), point_to_cls_dist

                                  .

                                          data(),

                          nullptr);
        vector<int> closest_point_in_cls(1000, -1);
        vector<float> closest_dist_in_cls(1000, std::numeric_limits<float>::max());
        for (
                int i = 0;
                i < n;
                ++i) {
            int cls = point_to_cls[i];
            if (closest_dist_in_cls[cls] > point_to_cls_dist[i]) {
                closest_dist_in_cls[cls] = point_to_cls_dist[i];
                closest_point_in_cls[cls] =
                        i;
            }
        }
        cublasLtDestroy(handle);
        timer.

                start();

        int nr = 0;
#pragma omp parallel for
        for (
                int i = 0;
                i < n0;
                ++i) {
            float dist = std::numeric_limits<float>::max();
            int ep = -1;
            distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier querier(dim,
                                                                                                   data.data() +
                                                                                                   dim * i);
            for (
                    int j = 0;
                    j < 1000; ++j) {
                float d = querier(centroids.data() + dim * j);
                if (d < dist) {
                    dist = d;
                    ep = j;
                }
            }
            ep = closest_point_in_cls[ep];
            assert(ep < n);
            assert(ep >= 0);
            vector<int> path;
            vector<int> cur_eps;
            cur_eps.
                    emplace_back(ep);
            dist_cnt[i] = GraphSearcher::beamSearchGetPath<float, float, DistanceType::l2>(20, m, n, dim, cur_eps, i,
                                                                                           adj,
                                                                                           path, data.

                            data()

            );
            pathLength[i] = path.

                    size()

                            - 1;
            if (path.

                    empty()

                    ) {
#pragma omp atomic
                ++
                        nr;
            }
        }
        timer.

                stop();

        int cnt = 0;
        for (
                int i = 0;
                i < n0;
                ++i) {
            if (pathLength[i] != -1) {
                cnt += dist_cnt[i];
            }
        }
        std::cout << " search time: " << timer.

                formatted_time()

                  <<
                  std::endl;
        std::cout << "avg path length (without non-reachable): "
                  << (float)
                             std::accumulate(pathLength
                                                     .

                                                             begin(), pathLength

                                                     .

                                                             end(),

                                             0, [&](
                                             int acc,
                                             int cur
                                     ) {
                                         if (cur >= 0) {
                                             return acc +
                                                    cur;
                                         } else {
                                             return
                                                     acc;
                                         }
                                     }) / (n0 - nr) << ", number of non-reachable point: " << nr
                  << ", avg dist compute: "
                  << (float) cnt / (n0 - nr) <<
                  std::endl;
    }
    std::cout << "============================" <<
              std::endl;
    return 0;
}



/*
 *
 *
 * Tagore
efSearch=8 (7.9, 0, 332.8), (8.52222, 0.0111111, 330.244), (8.33408, 0.0133333, 331.386), (8.75926, 0.0165556, 317.498), (8.60513, 0.0130556, 318.693), (8.74545, 0.0143167, 314.569),
efSearch=9 (7.9, 0, 353.1), (8.52222, 0.0111111, 347.356), (8.35162, 0.00888889, 350.342), (8.77501, 0.0128889, 334.293), (8.61719, 0.0100333, 335.642), (8.75938, 0.0107978, 331.044),
efSearch=10 (7.9, 0, 371.6), (8.54945, 0, 370.209), (8.36384, 0.00555556, 368.562), (8.78554, 0.0105556, 350.834), (8.62621, 0.00801111, 352.375), (8.76936, 0.00843222, 347.376),
efSearch=18 (7.9, 0, 545.8), (8.54945, 0, 511.758), (8.37, 0.00111111, 514.53), (8.82613, 0.00255556, 479.663), (8.65525, 0.002, 483.702), (8.80023, 0.00206, 475.552),  avgMisRate=
efSearch=20 (7.9, 0, 579.6), (8.54945, 0, 546.835), (8.37, 0.00111111, 549.923), (8.83023, 0.002, 511.096), (8.65738, 0.00164444, 515.925), (8.80283, 0.00163556, 507.126)
efSearch=22 (7.9, 0, 625.4), (8.54945, 0, 580.747), (8.37, 0.00111111, 585.81), (8.83311, 0.00144444, 542.759), (8.65939, 0.00134444, 548.03), (8.80471, 0.00132889, 538.502),

Mine
efSearch=3 (4.9, 0, 388.5), (5.87912, 0, 398.022), (5.74388, 0.00333333, 384.401), (5.82841, 0.00677778, 359.454), (5.90506, 0.00531111, 365.324), (6.10009, 0.01028, 367.78)
efSearch=5: (4.9, 0, 475.6), (5.87912, 0, 462.67), (5.75472, 0, 454.967), (5.83829, 0.00177778, 422.786), (5.91308, 0.00146667, 427.326), (6.11574, 0.00296444, 427.92),
efSearch=6: (4.9, 0, 520.6), (5.87912, 0, 498.901), (5.75472, 0, 488.839), (5.84006, 0.00111111, 454.698), (5.91417, 0.00103333, 458.713), (6.11845, 0.00193556, 458.267),
efSearch=8: (4.9, 0, 614.1), (5.87912, 0, 574.451), (5.75472, 0, 560.284), (5.84184, 0.000444444, 517.511), (5.9149, 0.000766667, 520.924), (6.12095, 0.00108222, 519.092)

moti8vation 更广一点，不要说推荐系统的问题，而是现有的工作的问题
 *
 * */