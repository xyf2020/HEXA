//
// Created by xuyifei on 25-5-29.
//
#include <boost/program_options.hpp>
#include <iostream>
#include <vector>
#include "common_utils.h"
#include "evaluator.h"

#define  GRAPH_BUILDER_CUH_DEBUG

#include "graph_builder.cuh"

#undef GRAPH_BUILDER_CUH_DEBUG

namespace po = boost::program_options;
using std::string, std::vector;

template<typename vec_t, typename res_t, DistanceType distType>
void test(int m, int efConstruction, const string &baseFilename, const string &prefix) {
    std::cout << "start build graph! m: " << m << " efConstruction: " << efConstruction << " baseFilename: "
              << baseFilename << std::endl;
    string codeFilename = prefix + "_pq_codes_subgroup.bin";
    string pivotFilename = prefix + "_pivots_rpq.bin";
    string graphFilename = prefix + "_graph.bin";
    string tmpFilename1 = getUniqueTmpFile(prefix);
    string tmpFilename2 = getUniqueTmpFile(prefix);
    FileVectorReader<vec_t> reader(baseFilename);
    GraphBuilder<vec_t, res_t, distType> graphBuilder(m, efConstruction, codeFilename, reader, tmpFilename1,
                                                      tmpFilename2, graphFilename);
}

int main(int argc, char *argv[]) {
    string baseFilename, indexPrefix, vecType;
    int m, efConstruction;
    DistanceType distType;
    try {
        po::options_description desc("Required options");
        desc.add_options()
                ("help,h", "显示帮助信息")
                ("base,b", po::value<std::string>()->required(), "base vector filename")
                ("base_vector_type", po::value<std::string>(), "data type of vector, (int8, uint8, float)")
                ("index_prefix", po::value<string>(), "index prefix")
                ("degree,m", po::value<int>(), "degree")
                ("distType,d", po::value<std::string>(), "l2, cosine")
                ("efConstruction", po::value<int>(), "efConstruction, at least equals to degree");
        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help")) {
            std::cout << desc << "\n";
            return 1;
        }
        po::notify(vm);
        m = vm["degree"].as<int>();
        baseFilename = vm["base"].as<string>();
        indexPrefix = vm["index_prefix"].as<string>();
        biindex::checkPathPrefix(indexPrefix);
        vecType = vm["base_vector_type"].as<string>();
        biindex::stringToLower(vecType);
        distType = getDistanceType(vm["distType"].as<string>());
        efConstruction = vm["efConstruction"].as<int>();
    } catch (std::exception &e) {
        std::cerr << "Error" << e.what() << std::endl;
        return 1;
    }
#define VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC(name, vec_t, res_t, _distType) \
    if(vecType==name && distType==_distType){                                \
        test<vec_t,res_t,_distType>(m,efConstruction,baseFilename,indexPrefix);\
    }else

#include "definition_list.h"
#undef  VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC
    {
        std::cerr << "Error! wrong parameter base_vector_type" << std::endl;
    }
    return 0;
}