//
// Created by xuyifei on 25-5-9.
//
#include <boost/program_options.hpp>
#include <cassert>
#include <string>
#include <iostream>
#include <filesystem>
#include "logger.h"
#include "config.h"
#include "common_utils.h"
#include "evaluator.h"
#include "file_vector_reader.h"
#include "build_rpq.cuh"
#include "build_postlist.cuh"
#include "graph_builder.cuh"
#include "cls_graph_compressor.h"

namespace po = boost::program_options;
namespace fs = std::filesystem;
using std::string;

template<typename vec_t, typename res_t, DistanceType distanceType>
void run(bool clearMidRes=false) {
    Timer t0;
    t0.start();
    const auto &config = Config::getConfig();
    FileVectorReader<vec_t> reader(config.basic.baseFilename);
    Timer timer;
    {
        std::cout << "start build rpq index" << std::endl;
        timer.start();

        BuildRPQ<vec_t> buildRPQ(config.buildRPQ.nCls, config.buildRPQ.bytePerVec, config.buildRPQ.samplePerCls,
                                 config.buildRPQ.nIter, config.buildRPQ.nThread, reader);
        buildRPQ.saveCodebook(config.basic.pivotFilename);
        timer.stop();
        std::cout << "build rpq done! time: " << timer.elapsed_seconds() << "sec" << std::endl;
        timer.start();
        buildRPQ.encodeVectors(config.basic.codeFilename);
        timer.stop();
        std::cout << "encode vectors done! time: " << timer.elapsed_seconds() << "sec" << std::endl;
    }
    {
        std::cout << "start build post list" << std::endl;
        timer.start();
        string tmpFilename = getUniqueTmpFile(config.basic.indexPrefix);
        BuildPostList<vec_t, res_t, distanceType> buildPostList(config.buildPostList.postListSize, config.buildPostList.nThread,
                                                  config.buildPostList.nIter, config.buildPostList.efConstruction,
                                                  config.buildPostList.degree, config.basic.codeFilename,
                                                  config.basic.codePostListFilename, reader, tmpFilename);
        timer.stop();
        std::cout << "build post list done! time: " << timer.elapsed_seconds() << "sec" << std::endl;
        fs::remove(tmpFilename);
        if(clearMidRes){
            fs::remove(config.basic.codeFilename);
            std::cout<<"remove file: "<<config.basic.codeFilename<<std::endl;
        }
    }
    {
        std::cout << "start build cls graph" << std::endl;
        timer.start();
        string tmpFilename1 = getUniqueTmpFile(config.basic.indexPrefix);
        string tmpFilename2 = getUniqueTmpFile(config.basic.indexPrefix);
        GraphBuilder<vec_t, res_t, distanceType> graphBuilder(config.buildClsGraph.degree,
                                                              config.buildClsGraph.efConstruction,
                                                              config.basic.codePostListFilename, reader, tmpFilename1,
                                                              tmpFilename2, config.basic.graphFilename);
        timer.stop();
        std::cout << "build cls graph done! time: " << timer.elapsed_seconds() << "sec" << std::endl;
    }
    {
        std::cout << "start compress cls graph" << std::endl;
        timer.start();
        ClsGraphCompressor compressor(config.basic.graphFilename);
        compressor.save(config.basic.compressGraphFilename);
        timer.stop();
        std::cout << "compress cls graph done! time: " << timer.elapsed_seconds() << "sec" << std::endl;
        if(clearMidRes){
            fs::remove(config.basic.graphFilename);
            std::cout<<"remove file: "<<config.basic.graphFilename<<std::endl;
        }
    }
    t0.stop();
    std::cout<<"build index done! total time: "<<t0.elapsed_seconds()<<std::endl;
}

int main(int argc, char *argv[]) {
    string configFilename = argv[1];
    bool clearMidRes;
    try{
        po::options_description desc("Required options");
        desc.add_options()
                ("help,h", "显示帮助信息")
                ("config",po::value<string>()->required(),"config filename")
                ("clear_middle_result",po::value<bool>()->default_value(false),"");
        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help")) {
            std::cout << desc << "\n";
            return 1;
        }
        po::notify(vm);
        configFilename=vm["config"].as<string>();
        clearMidRes=vm["clear_middle_result"].as<bool>();
    }catch (std::exception &e){
        std::cerr<<"Error"<<e.what()<<std::endl;
        return 1;
    }
    auto config = Config::getConfig(configFilename);
    std::cout << "config file: " << configFilename << std::endl;
#define VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC(name, vec_t, res_t, _distType) \
    if(config.basic.vecType==name && config.basic.distanceType==_distType){         \
        run<vec_t,res_t,_distType>(clearMidRes);          \
    }else

#include "definition_list.h"

#undef  VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC
    {
        std::cerr << "Error! wrong parameter base_vector_type" << std::endl;
    }
    return 0;
}