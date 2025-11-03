//
// Created by xuyifei on 25-6-30.
//
#include <boost/program_options.hpp>
#include <iostream>
#include <string>
#include <queue>
#include "config.h"
#include "common_utils.h"
#include "evaluator.h"
#include "file_vector_reader.h"

#define OUT_MEM_SEARCH_H_DEBUG

#include "out_mem_searcher.h"

#undef OUT_MEM_SEARCH_H_DEBUG

namespace po = boost::program_options;
using std::string, std::priority_queue, std::pair;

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
    int qbs = std::min(config.query.queryBatchSize, nq);
    vector<priority_queue<pair<res_t, int>>> resQ;
    vector<vector<int>> res;
    resQ.resize(qbs);
    res.resize(nq);
    for(auto &x:resQ){
        PRIORITY_QUEUE_RESERVE(x,config.query.K+1);
    }
    for(auto &x:res){
        x.reserve(config.query.K+1);
    }
    size_t m1 = getCurrentRSS();
    OutMemSearcher<vec_t, res_t, distanceType> searcher(config.query.memoryLimit, qbs, config.basic.pivotFilename,
                                                        config.basic.codePostListFilename,
                                                        config.basic.compressGraphFilename,
                                                        config.basic.clsgraphEntriesFilename, reader);
    int64_t totalTime = 0;
    FOREACH_BLOCK(start, end, nq, qbs) {
        std::cout << std::endl << "start to query [" << start << ", " << end << "]" << std::endl;
        Timer timer;
        timer.start();
        searcher.search(end - start, queryVecs.data() + (size_t) start * dim, config.query.K, config.query.lookVec,
                        config.query.lookPost, config.query.efSearchTop, config.query.efSearchBottom, resQ);
        timer.stop();
        std::cout << "time: " << timer.elapsed_milliseconds() << "ms" << std::endl;
        totalTime += timer.elapsed_milliseconds();
        for (int i = start; i < end; ++i) {
            res[i].reserve(config.query.K);
            PRIORITY_QUEUE_TRAVERSE_AND_DELETE(resQ[i - start], ele, {
                res[i].emplace_back(ele.second);
            });
            assert(resQ[i - start].empty());
        }
    }
    size_t m2 = getProcessPeakRSS();
    std::cout << "total do_search time: " << totalTime << "ms, peak memory: " << m2 - m1 << "mb, QPS: "<<nq*1000/totalTime << std::endl;
    if (m1 == m2) {
        std::cout << m1 << " " << m2 << std::endl;
    }
    RecallEvaluator evaluator(config.basic.groundTruthFilename);
    evaluator.evaluate(config.query.K, res);

    std::cout << "do_search done" << std::endl;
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