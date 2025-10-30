//
// Created by xuyifei on 25-9-24.
//
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>
#include "final.h"
#include "evaluator.h"

using std::string, std::vector;

int main() {
    omp_set_schedule(omp_sched_static, 0);
    vector<unsigned> dev_list = {0, 1, 2, 3};
    string dataFilename = "/data1/xuyifei/ann_data/sift100m/base.fbin";
    string indexFilename = "/data1/xuyifei/ann_data/bi_index_data/final_sift100m/index1.bin";
    string queryFilename = "/data1/xuyifei/ann_data/sift100m/query.fbin";
    string gtFilename = "/data1/xuyifei/ann_data/sift100m/groundtruth.ibin";
    string vecTypeName = "float";
    unsigned nGraph = 100;
    unsigned elePerPostList = 50000;
    unsigned outDegree = 64;
    constexpr float maxAlpha = 1.0;
//    unsigned pLook=50;
//    unsigned K = 100;
    {
//        Timer timer;
//        timer.start();
//        final_ns::IndexBuilder<float> indexBuilder(dataFilename, nGraph, elePerPostList, outDegree, dev_list, maxAlpha,0);
//        timer.stop();
//        std::cout << "build index took: " << timer.formatted_time() << std::endl;
//        indexBuilder.saveIndex(indexFilename);
    }
    final_ns::IndexSearcher<float, float, DistanceType::l2> indexSearcher(dataFilename, indexFilename);
    vector<float> query;
    unsigned dim;
    unsigned nq;
    vector<float> queryVecs;
    {
        std::ifstream queryIn(queryFilename, std::ios::binary);
        queryIn.read((char *) &nq, 4);
        queryIn.read((char *) &dim, 4);
        queryVecs.resize(nq * dim);
        queryIn.read((char *) queryVecs.data(), (size_t) nq * dim * sizeof(float));
    }
    for (unsigned K: {1, 10, 100}) {
        vector<unsigned> efSearchList;
        if (K == 1) {
            efSearchList.insert(efSearchList.end(), {10, 20, 40, 60, 80, 100, 120});
        } else if (K == 10) {
            efSearchList.insert(efSearchList.end(), {25, 50, 100, 200, 300, 500, 750});
        } else if (K == 100) {
            efSearchList.insert(efSearchList.end(), {100, 200, 400, 700, 1000, 1250, 1500});
        }
        for (unsigned efSearch: efSearchList) {
            for (unsigned glook: {5, 10, 20, 30}) {
                {
                    vector<vector<int>> ans(nq);
                    for (auto &x: ans) {
                        x.reserve(K);
                    }
                    vector<std::priority_queue<std::pair<float, unsigned>, std::vector<std::pair<float, unsigned>>, std::less<std::pair<float, unsigned>>>> res_list(
                            nq);
                    for (auto &x: res_list) {
                        PRIORITY_QUEUE_RESERVE(x, K + 1);
                    }
                    std::cout << "graph search, efSearch: " << efSearch << ", graph: " << glook << ", start querying"
                              << std::endl;
                    Timer timer;
                    timer.start();
#pragma omp parallel for schedule(dynamic,1)
                    for (int iq = 0; iq < nq; ++iq) {
                        __builtin_prefetch(queryVecs.data() + iq * dim,0,3);
                        indexSearcher.graphSearch(queryVecs.data() + iq * dim, K, efSearch, glook, res_list[iq]);
                    }
                    timer.stop();
#pragma omp parallel for
                    for (int iq = 0; iq < nq; ++iq) {
                        PRIORITY_QUEUE_TRAVERSE_AND_DELETE(res_list[iq], e, {
                            ans[iq].emplace_back(e.second);
                        });
                    }
                    std::cout << "time: " << timer.formatted_time() << ", QPS: "
                              << (double) nq * 1.0 / timer.elapsed_seconds() << std::endl;
//                std::cout << "recall@" << K << ":" << std::endl;
                    RecallEvaluator evaluator(gtFilename);
                    evaluator.evaluate(K, ans, omp_get_max_threads(), nullptr, false);
                    std::cout << std::endl;
                }
                {
                    vector<vector<int>> ans(nq);
                    for (auto &x: ans) {
                        x.reserve(100);
                    }
                    vector<std::priority_queue<std::pair<float, unsigned>, std::vector<std::pair<float, unsigned>>, std::less<std::pair<float, unsigned>>>> res_list(
                            nq);
                    for (auto &x: res_list) {
                        PRIORITY_QUEUE_RESERVE(x, K + 1);
                    }
                    auto pLook = glook * 6;
                    std::cout << "postlist_graph search, efSearch: " << efSearch << ", glook: " << glook << ", pLook: "
                              << pLook
                              << ", start querying"
                              << std::endl;
                    Timer timer;
                    timer.start();
#pragma omp parallel for
                    for (int iq = 0; iq < nq; ++iq) {
                        indexSearcher.postlistGraphSearch(queryVecs.data() + iq * dim, K, glook, pLook, efSearch, res_list[iq]);
                    }
                    timer.stop();
                    for (int iq = 0; iq < nq; ++iq) {
                        PRIORITY_QUEUE_TRAVERSE_AND_DELETE(res_list[iq], e, {
                            ans[iq].emplace_back(e.second);
                        });
                    }
                    std::cout << "time: " << timer.formatted_time() << ", QPS: "
                              << (double) nq * 1.0 / timer.elapsed_seconds() << std::endl;
//                std::cout << "recall@" << K << ":" << std::endl;
                    RecallEvaluator evaluator(gtFilename);
                    evaluator.evaluate(K, ans, omp_get_max_threads(), nullptr, false);
                    std::cout << std::endl;
                }
            }
        }
    }

    return 0;
}