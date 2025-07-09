//
// Created by xuyifei on 25-6-15.
//
#include <boost/program_options.hpp>
#include <iostream>
#include <vector>
#include <queue>
//#define READER_CUH_DEBUG
#include "reader.h"

#undef READER_CUH_DEBUG

#include "distance_utils.h"
#include "common_utils.h"
#include "evaluator.h"
#include "file_vector_reader.h"

#define OUT_MEM_SEARCH_H_DEBUG

#include "out_mem_searcher.h"

#undef OUT_MEM_SEARCH_H_DEBUG

namespace po = boost::program_options;
using std::string, std::vector,std::priority_queue;

template<typename vec_t, typename res_t, DistanceType distanceType>
void
test(int qbs, int gb, int pstEfSearch, int vecEfSearch, int lookPst, int lookVec, int K, const string &baseFilename,
     const string &queryFilename,
     const string &gtFilename, const string &prefix) {
    string pivotsFilename = prefix + "_pivots_rpq.bin";
    string codesFilename = prefix + "_pq_codes_subgroup.bin";
    string graphFilename = prefix + "_graph.bin";
    string clsGraphEPFilename=prefix +"_clsgraph_eps.bin";
    int nq, dim;
    vector<vec_t> queryVecs;
    {
        std::ifstream queryIn(queryFilename, std::ios::binary);
        queryIn.read((char *) &nq, 4);
        queryIn.read((char *) &dim, 4);
        queryVecs.resize(nq * dim);
        queryIn.read((char *) queryVecs.data(), (size_t) nq * dim * sizeof(vec_t));
        std::cout << "load query done: " << nq << std::endl;
    }
    FileVectorReader<vec_t> reader(baseFilename);
    vector<priority_queue<pair<res_t,int>>> ans;
    OutMemSearcher<vec_t, res_t, distanceType> searcher(gb, qbs, pivotsFilename, codesFilename, graphFilename,clsGraphEPFilename, reader);
    int64_t totalTime=0;
    FOREACH_BLOCK(st, ed, nq, qbs) {
        Timer timer;
        timer.start();
        searcher.search(ed-st, queryVecs.data() + (size_t)st * dim, K, lookVec, lookPst, pstEfSearch,vecEfSearch,ans);
        timer.stop();
        totalTime+=timer.elapsed_milliseconds();
        for(auto &q:ans){
            CLEAR_PRIORITY_QUEUE(q);
        }
    }
    std::cout<<"total time: "<<totalTime<<"ms"<<std::endl;
}

int main(int argc, char *argv[]) {
    string baseFilename, queryFilename, vecType, indexPrefix, gtFilename;
    DistanceType disType;
    int lookPst, lookVec, K;
    int pstEfSearch, vecEfSearch;
    int gb; // 最大可用内存
    int qbs; // 查询批次大小
    try {
        po::options_description desc("Required options");
        desc.add_options()
                ("help,h", "显示帮助信息")
                ("base,b", po::value<std::string>()->required(), "base vector filename")
                ("query,q", po::value<std::string>()->required(), "query file name")
                ("groundtruth,g", po::value<std::string>()->required(), "groundtruth file name")
                ("base_vector_type", po::value<std::string>(), "data type of vector, (int8, uint8, float)")
                ("index_prefix", po::value<string>(), "index prefix")
                ("topk,k", po::value<int>(), "topk,k")
                ("lookPst,l", po::value<int>(), "number postlist to look")
                ("lookVec,v", po::value<int>(), "number original vector to look")
                ("pstEfSearch", po::value<int>(), "postlist efSearch")
                ("vecEfSearch", po::value<int>(), "vector efSearch")
                ("disType", po::value<string>(), "distance type (l2,cosine)")
                ("gb", po::value<int>(), "maximum available memory")
                ("qbs", po::value<int>(), "query batch size");
        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help")) {
            std::cout << desc << "\n";
            return 1;
        }
        po::notify(vm);
        vecType = vm["base_vector_type"].as<string>();
        baseFilename = vm["base"].as<string>();
        queryFilename = vm["query"].as<string>();
        gtFilename = vm["groundtruth"].as<string>();
        indexPrefix = vm["index_prefix"].as<string>();
        K = vm["topk"].as<int>();
        lookPst = vm["lookPst"].as<int>();
        lookVec = vm["lookVec"].as<int>();
        pstEfSearch = vm["pstEfSearch"].as<int>();
        vecEfSearch = vm["vecEfSearch"].as<int>();
        disType = getDistanceType(vm["disType"].as<string>());
        biindex::stringToLower(vecType);
        biindex::checkPathPrefix(indexPrefix);
        gb = vm["gb"].as<int>();
        qbs = vm["qbs"].as<int>();
    } catch (std::exception &e) {
        std::cerr << "Error" << e.what() << std::endl;
        return 1;
    }
#define VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC(name, vec_t, res_t, _distType) \
    if(vecType==name && disType==_distType){                                \
        test<vec_t,res_t,_distType>(qbs,gb,pstEfSearch,vecEfSearch,lookPst,lookVec,K,baseFilename,queryFilename,gtFilename,indexPrefix);\
    }else

#include "definition_list.h"
#undef  VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC
    {
        std::cerr << "Error! wrong parameter base_vector_type" << std::endl;
        assert(false);
    }
    return 0;
}