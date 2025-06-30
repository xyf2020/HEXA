//
// Created by xuyifei on 25-6-30.
//
#include <boost/program_options.hpp>
#include <iostream>
#include <string>
#include "config.h"
#include "evaluator.h"
#include "file_vector_reader.h"
#include "out_mem_searcher.h"

namespace po = boost::program_options;
using std::string;

template<typename vec_t, typename res_t, DistanceType distanceType>
void run() {
    const auto &config = Config::getConfig();
    FileVectorReader<vec_t> reader(config.basic.baseFilename);
    int nq, dim;
    vector<vec_t> queryVecs;
    {
        std::ifstream queryIn(config.basic.queryFilename, std::ios::binary);
        queryIn.read((char *) &nq, 4);
        queryIn.read((char *) &dim, 4);
        queryVecs.resize(nq * dim);
        queryIn.read((char *) queryVecs.data(), (size_t) nq * dim * sizeof(vec_t));
        std::cout << "load query done: " << nq << std::endl;
    }
    OutMemSearcher<vec_t, res_t, distanceType> searcher(config.query.memoryLimit, config.query.queryBatchSize,
                                                        config.basic.pivotFilename, config.basic.codePostListFilename,
                                                        config.basic.compressGraphFilename, reader);

    std::cout << "search done" << std::endl;
}

int main(int argc, char *argv[]) {
    string configFilename;
    try {
        po::options_description desc("Required options");
        desc.add_options()
                ("help,h", "显示帮助信息")
                ("config", po::value<string>()->required(), "config filename");
        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help")) {
            std::cout << desc << "\n";
            return 1;
        }
        po::notify(vm);
        configFilename = vm["config"].as<string>();
    } catch (std::exception &e) {
        std::cerr << "Error" << e.what() << std::endl;
        return 1;
    }
    auto config = Config::getConfig(configFilename);
    std::cout << "config file: " << configFilename << std::endl;
#define VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC(name, vec_t, res_t, _distType) \
    if(config.basic.vecType==name && config.basic.distanceType==_distType){         \
        run<vec_t,res_t,_distType>();          \
    }else

#include "definition_list.h"

#undef  VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC
    {
        std::cerr << "Error! wrong parameter base_vector_type" << std::endl;
    }
    return 0;
}