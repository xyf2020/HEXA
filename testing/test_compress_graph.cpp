//
// Created by xuyifei on 25-6-23.
//
#include <boost/program_options.hpp>
#include <iostream>
#include <vector>
#include "distance_utils.h"
#include "common_utils.h"
#include "evaluator.h"
#include "in_mem_cp_graph_searcher.h"
#include "cls_graph_compressor.h"
#include "file_vector_reader.h"

namespace po = boost::program_options;
using std::string, std::vector;

template<typename vec_t, typename res_t, DistanceType distanceType>
void test(int efSearch, int lookCls, int lookVec, int K, const string &baseFilename, const string &queryFilename,
          const string &gtFilename, const string &prefix,bool doTest=true) {
    string pivotsFilename = prefix + "_pivots_rpq.bin";
    string codesFilename = prefix + "_pq_codes_subgroup.bin";
    string cpGraphFilename = prefix + "_cp_graph.bin";
    if(doTest){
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
        InMemCPGraphSearcher<vec_t, res_t, distanceType> searcher(pivotsFilename, codesFilename, cpGraphFilename,
                                                                  reader);
        vector<vector<int>> result(nq);
        {
            Timer t1;
            Timer::ScopedTimer t2("in memory ivf graph do_search", t1);
            searcher.cpuSearch(K, lookCls, lookVec, nq, efSearch, queryVecs.data(), result);
        }
        RecallEvaluator evaluator(gtFilename);
        evaluator.evaluate(K, result);
    }
}

int main(int argc, char *argv[]){
    string baseFilename, queryFilename, vecType, indexPrefix, gtFilename;
    DistanceType disType;
    int efSearch, lookCls, lookVec, K;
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
                ("lookCls,l", po::value<int>(), "number cluster to look")
                ("lookVec,v", po::value<int>(), "number original vector to look")
                ("efSearch", po::value<int>(), "efSearch")
                ("disType", po::value<string>(), "distance type (l2,cosine)");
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
        lookCls = vm["lookCls"].as<int>();
        lookVec = vm["lookVec"].as<int>();
        efSearch = vm["efSearch"].as<int>();
        disType = getDistanceType(vm["disType"].as<string>());
        biindex::stringToLower(vecType);
        biindex::checkPathPrefix(indexPrefix);
    } catch (std::exception &e) {
        std::cerr << "Error" << e.what() << std::endl;
        return 1;
    }

    string graphFilename = indexPrefix + "_graph.bin";
    string cpGraphFilename = indexPrefix + "_cp_graph.bin";

    ClsGraphCompressor compressor(graphFilename);
    compressor.save(cpGraphFilename);
    std::cout<<"compressed done!"<<std::endl;

#define VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC(name, vec_t, res_t, _distType) \
    if(vecType==name && disType==_distType){                                \
        test<vec_t,res_t,_distType>(efSearch,lookCls,lookVec,K,baseFilename,queryFilename,gtFilename,indexPrefix);\
    }else

#include "definition_list.h"
#undef  VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC
    {
        std::cerr << "Error! wrong parameter base_vector_type" << std::endl;
        assert(false);
    }
    return 0;
}