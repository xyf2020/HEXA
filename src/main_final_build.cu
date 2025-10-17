//
// Created by xuyifei on 25-9-24.
//
#include <iostream>
#include <string>
#include <vector>
#include "final.h"
#include "evaluator.h"

using std::string, std::vector;

int main() {
    vector<unsigned> dev_list = {0, 1, 2, 3};
    string dataFilename = "/data1/xuyifei/ann_data/sift100m/base.fbin";
    string indexFilename = "/data1/xuyifei/ann_data/bi_index_data/final_sift100m/index1.bin";
    string queryFilename = "/data1/xuyifei/ann_data/sift100m/query.fbin";
    string gtFilename = "/data1/xuyifei/ann_data/sift100m/groundtruth.ibin";
    string vecTypeName = "float";
    unsigned nGraph = 100;
    unsigned elePerPostList = 50000;
    unsigned outDegree = 64;
    unsigned efSearch = 400;
//    unsigned pLook=50;
    unsigned K = 100;
//    {
//        Timer timer;
//        timer.start();
//        final_ns::IndexBuilder<float> indexBuilder(dataFilename, nGraph, elePerPostList, outDegree, dev_list);
//        timer.stop();
//        std::cout<<"build index took: "<<timer.formatted_time()<<std::endl;
//        indexBuilder.saveIndex(indexFilename);
//    }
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
    for (auto glook: {5, 10, 20, 30, 40, 50, 60}) {
        vector<vector<int>> ans(nq);
        for (auto &x: ans) {
            x.reserve(100);
        }
        std::cout << "graph search, graph: " << glook << ", start querying" << std::endl;
        Timer timer;
        timer.start();
#pragma omp parallel for
        for (int iq = 0; iq < nq; ++iq) {
            std::priority_queue<std::pair<float, unsigned>, std::vector<std::pair<float, unsigned>>, std::less<std::pair<float, unsigned>>> res;
//        indexSearcher.postlistSearch(queryVecs.data()+iq*dim,100,efSearch,pLook,res);
//        indexSearcher.postlistGraphSearch(queryVecs.data()+iq*dim,K,efSearch,pLook,res);
            indexSearcher.graphSearch(queryVecs.data() + iq * dim, K, efSearch, glook, res);
            auto &a = ans[iq];
            PRIORITY_QUEUE_TRAVERSE_AND_DELETE(res, ele, { a.emplace_back(ele.second); });
        }
        timer.stop();
        RecallEvaluator evaluator(gtFilename);
        evaluator.evaluate(K, ans);
        std::cout << "time: " << timer.formatted_time() << std::endl;
    }

//    {
//        vector<vector<int>> ans(nq);
//        for (auto &x: ans) {
//            x.reserve(100);
//        }
//        std::cout << "postlist search, start querying" << std::endl;
//        Timer timer;
//        timer.start();
//#pragma omp parallel for
//        for (int iq = 0; iq < nq; ++iq) {
//            std::priority_queue<std::pair<float, unsigned>, std::vector<std::pair<float, unsigned>>, std::less<std::pair<float, unsigned>>> res;
//            indexSearcher.postlistSearch(queryVecs.data() + iq * dim, 100, efSearch, 100, res);
////        indexSearcher.postlistGraphSearch(queryVecs.data()+iq*dim,K,efSearch,pLook,res);
////            indexSearcher.graphSearch(queryVecs.data() + iq * dim, K, efSearch, pLook, res);
//            auto &a = ans[iq];
//            PRIORITY_QUEUE_TRAVERSE_AND_DELETE(res, ele, { a.emplace_back(ele.second); });
//        }
//        timer.stop();
//        RecallEvaluator evaluator(gtFilename);
//        evaluator.evaluate(K, ans);
//        std::cout << "time: " << timer.formatted_time() << std::endl;
//    }

    for (auto glook: {5, 10, 20, 30, 40, 50, 60}) {
        vector<vector<int>> ans(nq);
        for (auto &x: ans) {
            x.reserve(100);
        }
        auto pLook = glook * 8;
        std::cout << "postlist_graph search, glook: " << glook << ", pLook: " << pLook << ", start querying"
                  << std::endl;
        Timer timer;
        timer.start();
#pragma omp parallel for
        for (int iq = 0; iq < nq; ++iq) {
            std::priority_queue<std::pair<float, unsigned>, std::vector<std::pair<float, unsigned>>, std::less<std::pair<float, unsigned>>> res;
//        indexSearcher.postlistSearch(queryVecs.data()+iq*dim,100,efSearch,pLook,res);
            indexSearcher.postlistGraphSearch(queryVecs.data() + iq * dim, K, glook, pLook, efSearch, res);
//            indexSearcher.graphSearch(queryVecs.data() + iq * dim, K, efSearch, pLook, res);
            auto &a = ans[iq];
            PRIORITY_QUEUE_TRAVERSE_AND_DELETE(res, ele, { a.emplace_back(ele.second); });
        }
        timer.stop();
        RecallEvaluator evaluator(gtFilename);
        evaluator.evaluate(K, ans);
        std::cout << "time: " << timer.formatted_time() << std::endl;
    }


    return 0;
}