//
// Created by xuyifei on 25-10-19.
//
#include <format>
#include <vector>
#include <iostream>
#include <unordered_set>
#include "evaluator.h"
#include "distance_utils.h"
#include "final.h"
#include "matplotlibcpp.h"

using std::vector, std::pair, std::unordered_set;
namespace plt = matplotlibcpp;
namespace final_ns {
    template<typename vec_t, typename res_t, DistanceType distanceType>
    class Analyst : public IndexSearcher<vec_t, res_t, distanceType> {
        static_assert(std::is_same_v<vec_t, float>);
        static_assert(std::is_same_v<res_t, float>);
        using IndexSearcher<vec_t, res_t, distanceType>::nGraph;
        using IndexSearcher<vec_t, res_t, distanceType>::n;
        using IndexSearcher<vec_t, res_t, distanceType>::dim;
        using IndexSearcher<vec_t, res_t, distanceType>::data;
        using IndexSearcher<vec_t, res_t, distanceType>::nodes;
        using IndexSearcher<vec_t, res_t, distanceType>::graph_to_node_offset;
        using IndexSearcher<vec_t, res_t, distanceType>::graphCentroids;
        using IndexSearcher<vec_t, res_t, distanceType>::graphCentroidsPower;
    public:
        Analyst(const std::string &dataFilename, const std::string &indexFilename)
                : IndexSearcher<vec_t, res_t, distanceType>(dataFilename, indexFilename) {
            edge_nodes1.reserve(n / 10 + nGraph);
            // 计算edge_nodes1
            for (unsigned g = 0; g < nGraph; ++g) {
                distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier querier(dim,
                                                                                                       graphCentroids +
                                                                                                       dim * g);
                vector<pair<float, unsigned >> tmp(graph_to_node_offset[g + 1] - graph_to_node_offset[g]);
#pragma omp parallel for schedule(static, 1000)
                for (unsigned i = graph_to_node_offset[g]; i < graph_to_node_offset[g + 1]; ++i) {
                    tmp[i - graph_to_node_offset[g]] = {querier(data.data() + (size_t) i * dim), i};
                }
                std::sort(tmp.begin(), tmp.end(), std::greater<>());
                tmp.resize(NUM_ITER(tmp.size(), 10));
                for (const auto &x: tmp) {
                    edge_nodes1.emplace(nodes[x.second]);
                }
            }
            std::cout << "build edge_node1 done" << std::endl;
            // 下面首先为每个graph计算包络 envelop，解析式可以写成Ax+b>=0.一共有nGraph*(nGraph-1)个包络面，每个包络面用（dim+1）维度向量表示，[A,b]
            float *envelop_A = (float *) aligned_alloc(32, sizeof(float) * nGraph * (nGraph - 1) * dim);
            float *envelop_B_mid = (float *) malloc(sizeof(float) * nGraph * (nGraph - 1));
            float *envelop_B_tight = (float *) malloc(sizeof(float) * nGraph * (nGraph - 1));
            float *envelop_B_loose = (float *) malloc(sizeof(float) * nGraph * (nGraph - 1));
            // tight < mid<loose
            // tight_(i,j) = - loose_(j,i)
#pragma omp parallel for
            for (unsigned i = 0; i < nGraph; ++i) {// i 为中心
                for (unsigned j = 0; j < nGraph; ++j) {
                    if (i != j) {
                        auto pa = envelop_A + (i * (nGraph - 1) + (j - (j > i))) * dim;
                        auto pb = envelop_B_mid + (i * (nGraph - 1) + (j - (j > i)));
                        double coe = 0.0f;
                        for (unsigned d = 0; d < dim; ++d) {
                            pa[d] = graphCentroids[i * dim + d] - graphCentroids[j * dim + d];
                            coe += pa[d] * pa[d];
                        }
                        coe = 1.0 / sqrt(coe);
                        for (unsigned d = 0; d < dim; ++d) {
                            pa[d] *= coe;
                        }
                        pb[0] = (graphCentroidsPower[j] - graphCentroidsPower[i]) / 2.0 * coe;
                    }
                }
            }
            // 注意！！！！！！query在计算l2距离会返回负数，需要手动再取符号
            std::cout << "build envelop done" << std::endl;
            Timer timer;
            timer.start();
            for (unsigned g = 0; g < nGraph; ++g) {
                unsigned m = (graph_to_node_offset[g + 1] - graph_to_node_offset[g]) / 6 / (nGraph - 1);
                vector<unsigned> tmp((nGraph - 1) * m, ~0u);
#pragma omp parallel for
                for (unsigned i = 0; i < nGraph; ++i) {
                    if (i == g) { continue; }
                    const auto pa = envelop_A + (g * (nGraph - 1) + i - (i >= g)) * dim;
                    const auto pb = envelop_B_mid + (g * (nGraph - 1) + i - (i >= g));
                    std::priority_queue<pair<float, unsigned>> q;
                    distance_utils::QueryDistanceComputer<float, float, DistanceType::cosine>::Querier querier(dim, pa);
                    unsigned cnt=0;
                    for (unsigned j = graph_to_node_offset[g]; j < graph_to_node_offset[g + 1]; ++j) {
                        pair<float, unsigned> e = {pb[0] -querier(data.data() + (size_t) dim * j), j};
                        cnt+=e.first<-1.0;
                        PRIORITY_QUEUE_MAINTAIN_TOP_K(q, e, m);
                    }
                    if(cnt){
                        std::cout << cnt << "/" << graph_to_node_offset[g + 1] - graph_to_node_offset[g] << std::endl;
                    }
                    float minDist = FLT_MAX;
                    {
                        unsigned j = 0;
                        PRIORITY_QUEUE_TRAVERSE_AND_DELETE(q, e, {
                            tmp[(i - (i > g)) * m + j++] = nodes[e.second];
                            minDist = std::min(minDist, e.first);
                        })
                    }
                    if(minDist<-1.0){
                        std::cout<<"E: "<<i<<" "<<minDist<<std::endl;
                        std::terminate();
                    }
                    envelop_B_tight[(g * (nGraph - 1) + i - (i >= g))] =
                            envelop_B_mid[(g * (nGraph - 1) + i - (i >= g))] - minDist + 1e-2;
                    envelop_B_loose[(i * (nGraph - 1) + g - (g >= i))] = -envelop_B_tight[(g * (nGraph - 1) + i -
                                                                                           (i >= g))];
                }
                edge_nodes2.insert(tmp.begin(), tmp.end());
            }
            timer.stop();
            std::cout << "size of edge_nodes2: " << edge_nodes2.size() << ", time: " << timer.formatted_time()
                      << std::endl;
//            timer.start();
//            // 下面计算每个graph中每个点，到各个tight包络面最近的距离。整体按照距离排序，选择最近的1%
//            for (unsigned g = 0; g < nGraph; ++g) {
//                vector<pair<float, unsigned>> dist_mid(graph_to_node_offset[g + 1] - graph_to_node_offset[g]);
//                vector<pair<float, unsigned>> dist_tight(graph_to_node_offset[g + 1] - graph_to_node_offset[g]);
//                vector<pair<float, unsigned>> dist_loose(graph_to_node_offset[g + 1] - graph_to_node_offset[g]);
//#pragma omp parallel for
//                for (unsigned i = graph_to_node_offset[g]; i < graph_to_node_offset[g + 1]; ++i) {
//                    distance_utils::QueryDistanceComputer<float, float, DistanceType::cosine>::Querier querier(dim,
//                                                                                                               data.data() +
//                                                                                                               (size_t)
//                                                                                                                       i *
//                                                                                                               dim);
//                    float f_mid = FLT_MAX, f_tight = FLT_MAX, f_loose = FLT_MAX;
//                    for (unsigned j = 0; j < nGraph; ++j) {
//                        if (j == g) { continue; }
//                        const auto pa = envelop_A + (g * (nGraph - 1) + j - (j > g)) * dim;
//                        float dst = -querier(pa);
//                        f_mid = std::min(f_mid, dst + envelop_B_mid[g * (nGraph - 1) + j - (j > g)]);
//                        f_loose = std::min(f_loose, dst + envelop_B_loose[g * (nGraph - 1) + j - (j > g)]);
//                        f_tight = std::min(f_tight, dst + envelop_B_tight[g * (nGraph - 1) + j - (j > g)]);
//                    }
//                    if (f_mid < -1.0) {
//                        std::cout<<"mid" << i << " " << f_mid << std::endl;
//                        std::terminate();
//                    }
//                    if (f_tight < -1.0) {
//                        std::cout<<"tight" << i << " " << f_tight << std::endl;
//                        std::terminate();
//                    }
//                    if (f_loose < -1.0) {
//                        std::cout<<"loose" << i << " " << f_loose << std::endl;
//                        std::terminate();
//                    }
//                    dist_mid[i - graph_to_node_offset[g]] = {f_mid, i};
//                    dist_tight[i - graph_to_node_offset[g]] = {f_tight, i};
//                    dist_loose[i - graph_to_node_offset[g]] = {f_loose, i};
//                }
//                std::sort(dist_mid.begin(), dist_mid.end());
//                dist_mid.resize(dist_mid.size() / 20);
//                for (auto x: dist_mid) {
//                    edge_nodes_mid.emplace(nodes[x.second]);
//                }
//                std::sort(dist_tight.begin(), dist_tight.end());
//                dist_tight.resize(dist_tight.size() / 20);
//                for (auto x: dist_tight) {
//                    edge_nodes_tight.emplace(nodes[x.second]);
//                }
//                std::sort(dist_loose.begin(), dist_loose.end());
//                dist_loose.resize(dist_loose.size() / 20);
//                for (auto x: dist_loose) {
//                    edge_nodes_loose.emplace(nodes[x.second]);
//                }
//            }
//            timer.stop();
//            std::cout << "size of edge_nodes3: " << edge_nodes_loose.size() << ", time: " << timer.formatted_time()
//                      << std::endl;

            free(envelop_A);
            free(envelop_B_mid);
            free(envelop_B_tight);
            free(envelop_B_loose);
        }

        void eval(unsigned nq, const vector<float> &queryVecs, const unordered_set<unsigned> *edge_node,
                  const string &selection_title, RecallEvaluator &evaluator) {

            unsigned K = 100;
            vector<float> all_miss_rate_list, edge_miss_rate_list, non_miss_rate_list;
            for (unsigned efSearch: {100, 300, 600, 1000, 1200}) {
                for (unsigned glook: {10, 20, 30, 40}) {
                    vector<vector<int>> ans(nq);
                    for (auto &x: ans) {
                        x.reserve(K);
                    }
                    std::cout << "graph search, efSearch: " << efSearch << ", graph: " << glook << ", start querying"
                              << std::endl;
                    Timer timer;
                    timer.start();
#pragma omp parallel for
                    for (int iq = 0; iq < nq; ++iq) {
                        std::priority_queue<std::pair<float, unsigned>, std::vector<std::pair<float, unsigned>>, std::less<std::pair<float, unsigned>>> res;
                        PRIORITY_QUEUE_RESERVE(res, K + 1);
                        this->graphSearch(queryVecs.data() + iq * dim, K, efSearch, glook, res);
                        auto &a = ans[iq];
                        PRIORITY_QUEUE_TRAVERSE_AND_DELETE(res, ele, { a.emplace_back(ele.second); });
                    }
                    timer.stop();
                    std::cout << "time: " << timer.formatted_time() << std::endl;
                    vector<vector<unsigned >> miss_nodes, hit_nodes;
                    auto recall = evaluator.evaluateByGroundTruth(K, ans, hit_nodes, miss_nodes);
                    std::cout << "recall@" << K << ":" << recall << std::endl;
                    vector<unsigned> edge_hit(K / 10), edge_miss(K / 10), ctr_hit(K / 10), ctr_miss(K / 10);
#pragma omp parallel for
                    for (unsigned i = 0; i < K / 10; ++i) {
                        unsigned t = 0, u = 0;
                        for (unsigned j = i * 10; j < std::min(K, i * 10 + 10); ++j) {
                            for (auto x: hit_nodes[j]) {
                                if (edge_node->contains(x)) {
                                    ++t;
                                } else {
                                    ++u;
                                }
                            }
                        }
                        ctr_hit[i] = u;
                        edge_hit[i] = t;
                    }
#pragma omp parallel for
                    for (unsigned i = 0; i < K / 10; ++i) {
                        unsigned t = 0, u = 0;
                        for (unsigned j = i * 10; j < std::min(K, i * 10 + 10); ++j) {
                            for (auto x: miss_nodes[j]) {
                                if (edge_node->contains(x)) {
                                    ++t;
                                } else {
                                    ++u;
                                }
                            }
                        }
                        ctr_miss[i] = u;
                        edge_miss[i] = t;
                    }
                    vector<float> x_axis(K / 10);
                    for (unsigned i = 0; i < K / 10; ++i) {
                        x_axis[i] = i * 10 + 5;
                    }
                    vector<float> y_axis(K / 10);
                    for (unsigned i = 0; i < K / 10; ++i) {
                        y_axis[i] = (edge_miss[i]) ? (edge_miss[i] / (float) (edge_hit[i] + edge_miss[i])) : 0.0f;
                    }
                    plt::plot(x_axis, y_axis, {{"label", std::format("avg_miss: {:.4f}", (double) (1.0 - recall))}});
                    all_miss_rate_list.emplace_back(1 - recall);
                    edge_miss_rate_list.emplace_back((float) std::accumulate(edge_miss.begin(), edge_miss.end(), 0) /
                                                     (std::accumulate(edge_miss.begin(), edge_miss.end(), 0) +
                                                      std::accumulate(edge_hit.begin(), edge_hit.end(), 0)));
                    non_miss_rate_list.emplace_back((float) std::accumulate(ctr_miss.begin(), ctr_miss.end(), 0) /
                                                    (std::accumulate(ctr_miss.begin(), ctr_miss.end(), 0) +
                                                     std::accumulate(ctr_hit.begin(), ctr_hit.end(), 0)));
                    std::cout << "average miss: " << 1 - recall << ", edge miss: "
                              << edge_miss_rate_list.back() << ", non-edge miss: "
                              << non_miss_rate_list.back() << std::endl;
                }
            }
            plt::title(std::format("{:.1f}% edge node miss rate (", (float) edge_node->size() / n * 100) +
                       selection_title + ")");
            plt::xlabel("K'th");
            plt::ylabel("miss rate");
            plt::grid(true);
            plt::legend();
            plt::save("/home/xuyifei/projects/bi_index/test_data/images/" + selection_title + ".png");
            plt::clf();
            vector<float> x_axis(all_miss_rate_list.size());
            std::iota(x_axis.begin(), x_axis.end(), 1);
            plt::title(std::format("{:.1f}% edge node miss rate (", (float) edge_node->size() / n * 100) +
                       selection_title + ")");
            plt::plot(x_axis, all_miss_rate_list, {{"label",  "average"},
                                                   {"marker", "o"}});
            plt::plot(x_axis, edge_miss_rate_list, {{"label",  "edge node"},
                                                    {"marker", "o"}});
            plt::plot(x_axis, non_miss_rate_list, {{"label",  "centroid node"},
                                                   {"marker", "o"}});
            plt::ylabel("miss rate");
            plt::legend();
            plt::grid(true);
            plt::save("/home/xuyifei/projects/bi_index/test_data/images/analysis1/" +
                      std::format("{:.0f}_percent_",(float) edge_node->size() * 100 / n) + selection_title + "_1.png");
            plt::clf();
        }

        void run1(const string &queryFilename, const string &gtFilename) {
            unsigned _dim;
            unsigned nq;
            vector<float> queryVecs;
            {
                std::ifstream queryIn(queryFilename, std::ios::binary);
                queryIn.read((char *) &nq, 4);
                queryIn.read((char *) &_dim, 4);
                assert(_dim == dim);
                queryVecs.resize(nq * _dim);
                queryIn.read((char *) queryVecs.data(), (size_t) nq * dim * sizeof(float));
            }
            RecallEvaluator evaluator(gtFilename);
            eval(nq, queryVecs, &edge_nodes1, "farthest_from_graph_center", evaluator);
            eval(nq, queryVecs, &edge_nodes2, "closest_to_each_envelop", evaluator);
//            unordered_set<unsigned > edge_union;
//            edge_union.insert(edge_nodes1.begin(),edge_nodes1.end());
//            edge_union.insert(edge_nodes2.begin(),edge_nodes2.end());
//            eval(nq, queryVecs, &edge_union, "closest_union_farthest", evaluator);
//            eval(nq, queryVecs, &edge_nodes_loose, "closest_to_all_loose_envelop", evaluator);
//            eval(nq, queryVecs, &edge_nodes_tight, "closest_to_all_tight_envelop", evaluator);
//            eval(nq, queryVecs, &edge_nodes_mid, "closest_to_all_mid_envelop", evaluator);
        }

    protected:
        unordered_set<unsigned> edge_nodes1; // 每个graph中距离centroids最远的1%节点，这里记录的是global id
        unordered_set<unsigned> edge_nodes2; // 距离每个mid包络面最近的1%节点
        unordered_set<unsigned> edge_nodes_tight; // 距离tight包络面最近的1%节点
        unordered_set<unsigned> edge_nodes_mid; // 距离mid包络面最近的1%节点
        unordered_set<unsigned> edge_nodes_loose; // 距离loose包络面最近的1%节点
    };
};

int main() {

    string dataFilename = "/data1/xuyifei/ann_data/sift100m/base.fbin";
    string indexFilename = "/data1/xuyifei/ann_data/bi_index_data/final_sift100m/index1.bin";
    string queryFilename = "/data1/xuyifei/ann_data/sift100m/query.fbin";
    string gtFilename = "/data1/xuyifei/ann_data/sift100m/groundtruth.ibin";
    final_ns::Analyst<float, float, DistanceType::l2> analyst(dataFilename, indexFilename);
    analyst.run1(queryFilename, gtFilename);
    return 0;
}