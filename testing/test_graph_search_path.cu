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
    gnnDescent.buildGraph(10);
    vector<unsigned> eps(n);
    std::fill(eps.begin(), eps.end(), 123742);
    gnnDescent.nsgPruning(eps.data(), 1,false,false);
    gnnDescent.getOffsetIndexedGraph(flattenedGraph, offset.data(), 0);
    timer.stop();
    for(unsigned i=0;i<n;++i){
        for(unsigned j=offset[i]+1;j<offset[i+1];++j){
            if(flattenedGraph[j]==flattenedGraph[j-1]){
                    std::cout<<i<<" "<<j-offset[i]<<" "<<flattenedGraph[j]<<std::endl;
//                throw "duplicated element";
            }
            if(flattenedGraph[j]<flattenedGraph[j-1] || flattenedGraph[j]>=n){
                std::cout<<i<<" "<<j-offset[i]<<" "<<flattenedGraph[j-1]<<" "<<flattenedGraph[j]<<std::endl;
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
    string baseFilename = "/home/xuyifei/ann_data/sift1m/base.fbin";
    string nnFilename = "/home/xuyifei/projects/bi_index/test_data/tmp_graph_sift1m.bin";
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
    build(nnFilename, dim, n, data.data());
    int m = 0;
    vector<int> adj;
    Timer timer;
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
//        std::cout << "start reverse  refine: " << std::endl;
//        timer.start();
//        vector<int> reverseAdj(n * m, -1);
//        vector<std::atomic<int>> nReverse(n);
//        memset(nReverse.data(), 0, sizeof(int) * n);
//        for (int j = 0; j < m; ++j) {
//#pragma omp parallel for schedule(static)
//            for (int i = 0; i < n; ++i) {
//                int v = adj[i * m + j];
//                if (v >= 0) {
//                    int pos = nReverse[v].fetch_add(1);
//                    if (pos < m) {
//                        reverseAdj[v * m + pos] = i;
//                    }
//                }
//            }
//        }
//#pragma omp parallel for
//        for (int i = 0; i < n; ++i) {
//            vector<std::pair<float, int>> a;
//            a.reserve(2 * m);
//            distance_utils::QueryDistanceComputer<float, float, DistanceType::l2> computer;
//            typename distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier querier(dim,
//                                                                                                            data.data() +
//                                                                                                            i * dim);
//            for (int j = 0; j < m && adj[i * m + j] >= 0; ++j) {
//                int v = adj[i * m + j];
//                if (v != i) {
//                    a.emplace_back(querier(data.data() + v * dim), v);
//                }
//            }
//            for (int j = 0; j < nReverse[i].load(std::memory_order_relaxed) && j < m; ++j) {
//                int v = reverseAdj[i * m + j];
//                assert(v >= 0);
//                if (v != i && !std::any_of(a.begin(), a.end(), [v](pair<float, int> x) {
//                    return x.second == v;
//                })) {
//                    a.emplace_back(querier(data.data() + v * dim), v);
//                }
//            }
//            std::sort(a.begin(), a.end());
//            vector<pair<float, int>> nb, skipped;
//            nb.emplace_back(a[0]);
//            for (int j = 1; j < a.size(); ++j) {
//                bool flag = false;
//                for (auto u: nb) {
//                    if (computer.l2(data.data() + a[j].second * dim, data.data() + u.second * dim, dim) < a[j].first) {
//                        flag = true;
//                        break;
//                    }
//                }
//                if (flag) {
//                    skipped.emplace_back(a[j]);
//                } else {
//                    nb.emplace_back(a[j]);
//                }
//            }
//            for (int j = 0; nb.size() < m && j < skipped.size(); ++j) {
//                nb.emplace_back(skipped[j]);
//            }
//            std::sort(nb.begin(), nb.end());
//            for (int j = 0; j < nb.size(); ++j) {
//                adj[i * m + j] = nb[j].second;
//            }
//        }
//        timer.stop();
//        std::cout << "reverse refine done, time: " << timer.formatted_time() << std::endl;
    }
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
            dist_cnt[i] = GraphSearcher::beamSearchGetPath<float, float, DistanceType::l2>(20, m, n, dim, cur_eps, i,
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
    }

    std::cout << "============================" << std::endl;

    {
        vector<int> pathLength(n0);
        vector<unsigned> dist_cnt(n0);
        std::cout << "closest ep in random 100 points" << std::endl;
        vector<unsigned> eps(100);
        RandomUtils::sampleInteger(eps, n, 100);
        timer.start();
        int nr = 0;
#pragma omp parallel for
        for (int i = 0; i < n0; ++i) {
            float dist = std::numeric_limits<float>::max();
            int ep = -1;
            distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier querier(dim, data.data() +
                                                                                                        dim * i);
            for (auto e: eps) {
                float d = querier(data.data() + dim * e);
                if (d < dist) {
                    dist = d;
                    ep = e;
                }
            }
            assert(ep >= 0);
            vector<int> path;
            vector<int> cur_eps;
            cur_eps.emplace_back(ep);
            dist_cnt[i] = GraphSearcher::beamSearchGetPath<float, float, DistanceType::l2>(20, m, n, dim, cur_eps, i,
                                                                                           adj, path, data.data());
            pathLength[i] = path.size() - 1;
            if (path.empty()) {
#pragma omp atomic
                ++nr;
            }
        }
        timer.stop();
        int cnt = 0;
        for (int i = 0; i < n0; ++i) {
            if (pathLength[i] != -1) {
                cnt += dist_cnt[i];
            }
        }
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

    }

    std::cout << "============================" << std::endl;

    {
        vector<int> pathLength(n0);
        vector<unsigned> dist_cnt(n0);
        std::cout << "closest ep in 100 cluster centroids" << std::endl;
        cublasLtHandle_t handle;
        cublasLtCreate(&handle);
        Kmeans kmeans(n, dim, 100, data.data(), handle, 0);
        kmeans.iterate(20);
        vector<float> centroids(100 * dim);
        kmeans.getCentroids(centroids.data());
        vector<int> point_to_cls(n);
        vector<float> point_to_cls_dist(n);
        kmeans.getAssign(point_to_cls.data(), point_to_cls_dist.data(), nullptr);
        vector<int> closest_point_in_cls(100, -1);
        vector<float> closest_dist_in_cls(100, std::numeric_limits<float>::max());
        for (int i = 0; i < n; ++i) {
            int cls = point_to_cls[i];
            if (closest_dist_in_cls[cls] > point_to_cls_dist[i]) {
                closest_dist_in_cls[cls] = point_to_cls_dist[i];
                closest_point_in_cls[cls] = i;
            }
        }
        cublasLtDestroy(handle);
        timer.start();
        int nr = 0;
#pragma omp parallel for
        for (int i = 0; i < n0; ++i) {
            float dist = std::numeric_limits<float>::max();
            int ep = -1;
            distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier querier(dim,
                                                                                                   data.data() +
                                                                                                   dim * i);
            for (int j = 0; j < 100; ++j) {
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
            cur_eps.emplace_back(ep);
            dist_cnt[i] = GraphSearcher::beamSearchGetPath<float, float, DistanceType::l2>(20, m, n, dim, cur_eps, i,
                                                                                           adj,
                                                                                           path, data.data());
            pathLength[i] = path.size() - 1;
            if (path.empty()) {
#pragma omp atomic
                ++nr;
            }
        }
        timer.stop();
        int cnt = 0;
        for (int i = 0; i < n0; ++i) {
            if (pathLength[i] != -1) {
                cnt += dist_cnt[i];
            }
        }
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
    }
    std::cout << "============================" << std::endl;
    {
        vector<int> pathLength(n0);
        vector<unsigned> dist_cnt(n0);
        std::cout << "closest ep in 1000 cluster centroids" << std::endl;
        cublasLtHandle_t handle;
        cublasLtCreate(&handle);
        Kmeans kmeans(n, dim, 1000, data.data(), handle, 0);
        kmeans.iterate(20);
        vector<float> centroids(1000 * dim);
        kmeans.getCentroids(centroids.data());
        vector<int> point_to_cls(n);
        vector<float> point_to_cls_dist(n);
        kmeans.getAssign(point_to_cls.data(), point_to_cls_dist.data(), nullptr);
        vector<int> closest_point_in_cls(1000, -1);
        vector<float> closest_dist_in_cls(1000, std::numeric_limits<float>::max());
        for (int i = 0; i < n; ++i) {
            int cls = point_to_cls[i];
            if (closest_dist_in_cls[cls] > point_to_cls_dist[i]) {
                closest_dist_in_cls[cls] = point_to_cls_dist[i];
                closest_point_in_cls[cls] = i;
            }
        }
        cublasLtDestroy(handle);
        timer.start();
        int nr = 0;
#pragma omp parallel for
        for (int i = 0; i < n0; ++i) {
            float dist = std::numeric_limits<float>::max();
            int ep = -1;
            distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier querier(dim,
                                                                                                   data.data() +
                                                                                                   dim * i);
            for (int j = 0; j < 1000; ++j) {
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
            cur_eps.emplace_back(ep);
            dist_cnt[i] = GraphSearcher::beamSearchGetPath<float, float, DistanceType::l2>(20, m, n, dim, cur_eps, i,
                                                                                           adj,
                                                                                           path, data.data());
            pathLength[i] = path.size() - 1;
            if (path.empty()) {
#pragma omp atomic
                ++nr;
            }
        }
        timer.stop();
        int cnt = 0;
        for (int i = 0; i < n0; ++i) {
            if (pathLength[i] != -1) {
                cnt += dist_cnt[i];
            }
        }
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
    }
    std::cout << "============================" << std::endl;
    return 0;
}