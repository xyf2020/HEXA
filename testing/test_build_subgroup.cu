//
// Created by xuyifei on 25-6-3.
//
#include <boost/program_options.hpp>
#include <iostream>
#include <string>
#include <vector>
#include "random_utils.h"
#include "common_utils.h"
#include "file_vector_reader.h"

#define BI_INDEX_BUILD_POSTLIST_CUH_DEBUG

#include "build_postlist.cuh"

#undef  BI_INDEX_BUILD_POSTLIST_CUH_DEBUG
namespace po = boost::program_options;
using std::string, std::vector, std::pair;

template<typename vec_t, typename res_t, DistanceType distanceType>
void test(int expectPostLength, int nThread, int iter, int efConstruction, int m, const string &baseFilename,
          const string &prefix) {
    string codeFilename = prefix + "_pq_codes.bin";
    string subGroupFilename = prefix + "_pq_codes_subgroup.bin";
    FileVectorReader<vec_t> reader(baseFilename);
    string tmpFilename = getUniqueTmpFile(prefix);
    BuildPostList<vec_t, res_t, distanceType> builder(expectPostLength, nThread, iter, efConstruction, m, codeFilename,
                                                      subGroupFilename, reader,tmpFilename);
}

int main(int argc, char *argv[]) {

    string baseFilename, indexPrefix, vecType;
    int expectPostLength, nThread, iter, m, efConstruction;
    DistanceType distType;
    try {
        po::options_description desc("Required options");
        desc.add_options()
                ("help,h", "显示帮助信息")
                ("base,b", po::value<std::string>()->required(), "base vector filename")
                ("base_vector_type", po::value<std::string>(), "data type of vector, (int8, uint8, float)")
                ("index_prefix", po::value<string>(), "index prefix")
                ("expectPostLength,e", po::value<int>(), "expected length of postlist")
                ("nThread,t", po::value<int>(), "number of threads")
                ("iter,i", po::value<int>(), "iter")
                ("efConstruction", po::value<int>(), "efCOnstruction")
                ("degree,m", po::value<int>(), "in degree")
                ("distType,d", po::value<std::string>(), "l2, cosine");
        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help")) {
            std::cout << desc << "\n";
            return 1;
        }
        po::notify(vm);
        baseFilename = vm["base"].as<string>();
        indexPrefix = vm["index_prefix"].as<string>();
        biindex::checkPathPrefix(indexPrefix);
        vecType = vm["base_vector_type"].as<string>();
        biindex::stringToLower(vecType);
        expectPostLength = vm["expectPostLength"].as<int>();
        nThread = vm["nThread"].as<int>();
        iter = vm["iter"].as<int>();
        efConstruction = vm["efConstruction"].as<int>();
        m = vm["degree"].as<int>();
        distType = getDistanceType(vm["distType"].as<string>());
    } catch (std::exception &e) {
        std::cerr << "Error" << e.what() << std::endl;
        return 1;
    }

#define VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC(name, vec_t, res_t, _distType) \
    if(vecType==name && distType==_distType){                                 \
        test<vec_t,res_t,_distType>(expectPostLength,nThread,iter,efConstruction,m,baseFilename,indexPrefix);                                              \
    }else

#include "definition_list.h"
#undef  VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC
    {
        std::cerr << "Error! wrong parameter base_vector_type" << std::endl;
    }

    return 0;
}