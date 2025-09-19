//
// Created by xuyifei on 25-5-28.
//
#include <boost/program_options.hpp>
#include <iostream>
#include <vector>
#include "common_utils.h"
#include "evaluator.h"
#include "scan_rapq_gpu.cuh"

namespace po = boost::program_options;
using std::string, std::vector;

template<typename vec_t, typename res_t>
void testSearchRAPQ(int K, int l, const string &queryFilename, const string &gtFilename, const string &prefix) {
    string pivotFilename = prefix + "_pivots_rpq.bin";
    string codeFilename = prefix + "_pq_codes.bin";
//    string codeFilename = prefix + "_pq_codes_subgroup.bin";
    int alignedK = static_cast<int>(std::bit_ceil(static_cast<uint32_t>(K)));
    int qbs = 1024;
    int nq, dim;
    vector<vec_t> queryVecs;
    {
        std::ifstream queryIn(queryFilename, std::ios::binary);
        queryIn.read((char *) &nq, 4);
        queryIn.read((char *) &dim, 4);
        queryVecs.resize(nq * dim);
        queryIn.read((char *) queryVecs.data(), (size_t) nq * dim * sizeof(vec_t));
        std::cout << "load query done" << std::endl;
    }
    GpuRAPQScanner<vec_t> scanner(qbs, alignedK, pivotFilename, codeFilename);
    vector<vector<int>> ans;
    vector<vector<int>> blockAns;
    {
        Timer t;
        Timer::ScopedTimer timer("searching by cpu", t);
        FOREACH_BLOCK(start, end, nq, qbs) {
            blockAns.clear();
            scanner.searchCpu(K, end - start, l, queryVecs.data() + (size_t) start * dim, blockAns);
            for (auto &x: blockAns) {
                ans.emplace_back(std::move(x));
            }
        }
    }
    RecallEvaluator evaluator(gtFilename);
    evaluator.evaluate(K, ans);
}

int main(int argc, char *argv[]) {
    string baseFilename, queryFilename, vecType, indexPrefix, gtFilename;
    int k, l;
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
                ("lookCls,l", po::value<int>(), "number cluster to look");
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
        k = vm["topk"].as<int>();
        l = vm["lookCls"].as<int>();
        biindex::stringToLower(vecType);
        biindex::checkPathPrefix(indexPrefix);
    } catch (std::exception &e) {
        std::cerr << "Error" << e.what() << std::endl;
        return 1;
    }

#define VECTOR_TYPE_RES_TYPE_FUNC(name, vec_t, res_t) \
    if(vecType==name){                                \
        testSearchRAPQ<vec_t,res_t>(k,l,queryFilename,gtFilename,indexPrefix);\
    }else
#include "definition_list.h"
#undef  VECTOR_TYPE_RES_TYPE_FUNC
    {
        std::cerr << "Error! wrong parameter base_vector_type" << std::endl;
    }

    return 0;
}