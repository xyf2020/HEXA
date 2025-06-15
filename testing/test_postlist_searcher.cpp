//
// Created by xuyifei on 25-6-5.
//
#include <boost/program_options.hpp>
#include <iostream>
#include <vector>
#include "distance_utils.h"
#include "common_utils.h"
#include "evaluator.h"
#include "postlist_searcher.h"

namespace po = boost::program_options;
using std::string, std::vector;

template<typename vec_t, typename res_t, DistanceType distType>
void test(int efSearch, int lookPst, int lookVec, int K, const string &baseFilename, const string &queryFilename,
          const string &gtFilename, const string &prefix) {
    string pivotsFilename = prefix + "_pivots_rpq.bin";
    string subGroupFilename = prefix + "_pq_codes_subgroup.bin";
    FileVectorReader<vec_t> reader(baseFilename);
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
    PostListSearcher<vec_t,res_t,distType> searcher(subGroupFilename,pivotsFilename,reader);
    vector<vector<int>> result(nq);{
        Timer t1;
        Timer::ScopedTimer t2("in memory ivf graph search", t1);
        searcher.searchCpu(nq,K,efSearch,lookPst,lookVec,queryVecs.data(),result);
    }
    RecallEvaluator evaluator(gtFilename);
    evaluator.evaluate(K, result);
}

int main(int argc, char *argv[]) {
    string baseFilename, queryFilename, vecType, indexPrefix, gtFilename;
    int K, lookVec, lookPst, efSearch;
    DistanceType disType;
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
                ("lookPst", po::value<int>(), "")
                ("lookVec", po::value<int>(), "")
                ("efSearch", po::value<int>(), "")
                ("distType",po::value<std::string>(),"(l2, cosine)");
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
        efSearch = vm["efSearch"].as<int>();
        biindex::stringToLower(vecType);
        biindex::checkPathPrefix(indexPrefix);
        disType= getDistanceType(vm["distType"].as<std::string>());
    } catch (std::exception &e) {
        std::cerr << "Error" << e.what() << std::endl;
        return 1;
    }

#define VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC(name, vec_t, res_t, _distType) \
    if(vecType==name && disType==_distType){                                \
        test<vec_t,res_t,_distType>(efSearch,lookPst,lookVec,K,baseFilename,queryFilename,gtFilename,indexPrefix);\
    }else
#include "definition_list.h"
#undef  VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC
    {
        std::cerr << "Error! wrong parameter base_vector_type" << std::endl;
    }

    return 0;
}