//
// Created by xuyifei on 25-9-24.
//
#include "final_configs.h"

#ifdef PAR_THREADS

#include "parallel.hpp"

#endif

#include <boost/program_options.hpp>
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>
#include "final.h"
#include "evaluator.h"

namespace po = boost::program_options;
using std::string, std::vector;

vector<unsigned> parse_dev_list(const string &s) {
    vector<unsigned> devs;
    std::stringstream ss(s);
    string token;
    while (std::getline(ss, token, ',')) {
        if (token.empty()) continue; // 跳过空字符串（如连续逗号的情况）
        try {
            unsigned dev = std::stoul(token); // 转换为无符号整数
            devs.push_back(dev);
        } catch (...) {
            throw std::invalid_argument("Invalid device index: " + token + " (must be non-negative integer)");
        }
    }
    if (devs.empty()) {
        throw std::invalid_argument("Device list cannot be empty");
    }
    return devs;
}

bool parse_triple(const string &s, unsigned &K, unsigned &efSearch, unsigned &glook, unsigned &reach_limit) {
    size_t pos1 = s.find(',');
    size_t pos2 = (pos1 == string::npos) ? string::npos : s.find(',', pos1 + 1);
    if (pos1 == string::npos || pos2 == string::npos) return false;
    try {
        K = std::stoul(s.substr(0, pos1));
        efSearch = std::stoul(s.substr(pos1 + 1, pos2 - pos1 - 1));
        size_t pos3 = s.find(',', pos2 + 1);
        if (pos3 == string::npos) {
            glook = std::stoul(s.substr(pos2 + 1));
            reach_limit = 0;
        } else {
            glook = std::stoul(s.substr(pos2 + 1, pos3 - pos2 - 1));
            reach_limit = std::stoul(s.substr(pos3 + 1));
        }
    } catch (...) {
        return false;
    }
    return true;
}

template<typename vec_t, typename res_t, DistanceType distType>
void
do_search(const string &dataFilename, const string &indexFilename, const string &queryFilename,
          const string &gtFilename,
          const vector<std::tuple<unsigned, unsigned, unsigned, unsigned>> &triples) {
    unsigned nq, dim;
    vec_t *queryVecs;
    {
        std::ifstream queryIn(queryFilename, std::ios::binary);
        queryIn.read((char *) &nq, 4);
        queryIn.read((char *) &dim, 4);
        if (dim % 4 != 0) {
            std::cerr << "dim%4!=0" << std::endl;
            return;
        }
        if (dim % 8 == 0) {
            queryVecs = (vec_t *) aligned_alloc(sizeof(vec_t) * 8, sizeof(vec_t) * nq * dim);
        } else {
            queryVecs = (vec_t *) aligned_alloc(sizeof(vec_t) * 4, sizeof(vec_t) * nq * dim);
        }
        if (!queryVecs) {
            std::cerr << "bad alloc" << std::endl;
            return;
        }
        queryIn.read((char *) queryVecs, (size_t) nq * dim * sizeof(vec_t));
        std::cout << "load query file done: " << queryFilename << ", gtFilename: " << gtFilename << ", nq: " << nq
                  << ", dim: " << dim << std::endl;
    }
#ifndef PAR_THREADS
    omp_set_dynamic(0);
#endif
    final_ns::IndexSearcher<vec_t, res_t, distType> indexSearcher(dataFilename, indexFilename);
//    RecallEvaluator evaluator(gtFilename);
    std::unique_ptr<RecallEvaluatorInterface> evaluator;
    {
        int nq, mk;
        std::ifstream in(gtFilename);
        in.read((char *) &nq, 4);
        in.read((char *) &mk, 4);
        in.seekg(0, in.end);
        auto fs = (size_t) in.tellg();
        if (fs == 8 + 8ull * nq * mk) {
            evaluator = std::make_unique<RecallDistEvaluator<res_t>>(gtFilename);
        } else if (fs == 8 + 4ull * nq * mk) {
            evaluator = std::make_unique<RecallEvaluator>(gtFilename);
        } else {
            std::cerr << "Wrong gt file size" << std::endl;
        }
    }
    {// warm up
        auto t = triples.front();
        unsigned K = std::get<0>(t);
        unsigned efSearch = std::get<1>(t);
        unsigned glook = std::get<2>(t);
        unsigned reach_limit = std::get<3>(t);
        vector<std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>>> res_list(
                nq);
        for (auto &x: res_list) { PRIORITY_QUEUE_RESERVE(x, K + 1); }
//        indexSearcher.reset();
        Timer timer;
        timer.start();
#ifdef PAR_THREADS
        parallel_ns::parallel_for(0, nq, [&](int iq) {
            __builtin_prefetch(queryVecs + iq * dim, 0, 3);
            indexSearcher.graphSearch(queryVecs + iq * dim, K, efSearch, glook, res_list[iq], reach_limit);
        });
#else
#pragma omp parallel for num_threads(omp_get_num_procs()) proc_bind(spread) schedule(dynamic, 1)
        for (int iq = 0; iq < nq; ++iq) {
            __builtin_prefetch(queryVecs + iq * dim, 0, 3);
            indexSearcher.graphSearch(queryVecs + iq * dim, K, efSearch, glook, res_list[iq], reach_limit);
        }
#endif
        timer.stop();
    }
    for (const auto &t: triples) {
        unsigned K = std::get<0>(t);
        unsigned efSearch = std::get<1>(t);
        unsigned glook = std::get<2>(t);
        unsigned reach_limit = std::get<3>(t);
        {
            vector<std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>>> res_list(
                    nq);
            for (auto &x: res_list) { PRIORITY_QUEUE_RESERVE(x, K + 1); }
            size_t dist_counts[128];
            memset(dist_counts,0,128*4);
//            indexSearcher.reset();
            Timer timer;
            timer.start();
#ifdef PAR_THREADS
            parallel_ns::parallel_for(0, nq, [&](int iq) {
                __builtin_prefetch(queryVecs + iq * dim, 0, 3);
                auto c=indexSearcher.graphSearch(queryVecs + iq * dim, K, efSearch, glook, res_list[iq], reach_limit);
                dist_counts[parallel_ns::worker_id()]+=c;
            });
#else
#pragma omp parallel for num_threads(omp_get_num_procs()) proc_bind(spread) schedule(dynamic, 1)
            for (int iq = 0; iq < nq; ++iq) {
                __builtin_prefetch(queryVecs + iq * dim, 0, 3);
                auto c=indexSearcher.graphSearch(queryVecs + iq * dim, K, efSearch, glook, res_list[iq], reach_limit);
                dist_counts[omp_get_thread_num()]+=c;
            }
#endif
            timer.stop();

            vector<vector<int>> ans(nq);
            for (int iq = 0; iq < nq; ++iq) {
                ans[iq].reserve(K);
                PRIORITY_QUEUE_TRAVERSE_AND_DELETE(res_list[iq], e, {
                    ans[iq].emplace_back(e.second);
                });
            }
#ifdef PAR_THREADS
            for(unsigned i=1;i<parallel_ns::num_workers();++i){
                dist_counts[0]+=dist_counts[i];
            }
#else
            for(unsigned i=1;i<omp_get_num_threads();++i){
                dist_counts[0]+=dist_counts[i];
            }
#endif
            std::cout << "Graph search. efSearch: " << efSearch << ", glook: " << glook;
            if (reach_limit) {
                std::cout << ", reach_limit: " << reach_limit;
            }
            std::cout << ", time: " << timer.formatted_time()
                      << ", QPS: " << (double) nq / timer.elapsed_seconds() << ", cmp: "<<(double)(dist_counts[0])/nq<<", ";
            evaluator->evaluate(K, ans, omp_get_max_threads(), nullptr, false);
            std::cout << std::endl;
        }
    }
    std::cout << "===============================================================================" << std::endl;
    {// warm up
        auto t = triples.front();
        unsigned K = std::get<0>(t);
        unsigned efSearch = std::get<1>(t);
        unsigned glook = std::get<2>(t);
        unsigned reach_limit = std::get<3>(t);
        auto plook = glook * 4;
        vector<std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>>> res_list(
                nq);
        for (auto &x: res_list) { PRIORITY_QUEUE_RESERVE(x, K + 1); }
//        indexSearcher.reset();
        Timer timer;
        timer.start();
#ifdef PAR_THREADS
        parallel_ns::parallel_for(0, nq, [&](int iq) {
            __builtin_prefetch(queryVecs + iq * dim, 0, 3);
            indexSearcher.postlistGraphSearch(queryVecs + iq * dim, K, glook, plook, efSearch, res_list[iq],
                                              reach_limit);
        });
#else
#pragma omp parallel for num_threads(omp_get_num_procs()) proc_bind(spread)
        for (int iq = 0; iq < nq; ++iq) {
            __builtin_prefetch(queryVecs + iq * dim, 0, 3);
            indexSearcher.postlistGraphSearch(queryVecs + iq * dim, K, glook, plook, efSearch, res_list[iq],
                                              reach_limit);
        }
#endif
        timer.stop();
    }
    for (const auto &t: triples) {
        unsigned K = std::get<0>(t);
        unsigned efSearch = std::get<1>(t);
        unsigned glook = std::get<2>(t);
        unsigned reach_limit = std::get<3>(t);
        {
            vector<std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>>> res_list(
                    nq);
            for (auto &x: res_list) { PRIORITY_QUEUE_RESERVE(x, K + 1); }
            auto plook = glook * 4;
            size_t dist_counts[128];
            memset(dist_counts,0,128*4);
//            indexSearcher.reset();
            Timer timer;
            timer.start();
#ifdef PAR_THREADS
            parallel_ns::parallel_for(0,nq,[&](int iq){
                __builtin_prefetch(queryVecs + iq * dim, 0, 3);
                auto c=indexSearcher.postlistGraphSearch(queryVecs + iq * dim, K, glook, plook, efSearch, res_list[iq],
                                                  reach_limit);
                dist_counts[parallel_ns::worker_id()]+=c;
            });
#else
#pragma omp parallel for num_threads(omp_get_num_procs()) proc_bind(spread)
            for (int iq = 0; iq < nq; ++iq) {
                __builtin_prefetch(queryVecs + iq * dim, 0, 3);
                auto c=indexSearcher.postlistGraphSearch(queryVecs + iq * dim, K, glook, plook, efSearch, res_list[iq],
                                                  reach_limit);
                dist_counts[omp_get_thread_num()]+=c;
            }
#endif
            timer.stop();
            vector<vector<int>> ans(nq);
            for (int iq = 0; iq < nq; ++iq) {
                ans[iq].reserve(K);
                PRIORITY_QUEUE_TRAVERSE_AND_DELETE(res_list[iq], e, {
                    ans[iq].emplace_back(e.second);
                });
            }
#ifdef PAR_THREADS
            for(unsigned i=1;i<parallel_ns::num_workers();++i){
                dist_counts[0]+=dist_counts[i];
            }
#else
            for(unsigned i=1;i<omp_get_num_threads();++i){
                dist_counts[0]+=dist_counts[i];
            }
#endif
            std::cout << "Postlist_graph search. efSearch: " << efSearch << ", glook: " << glook;
            if (reach_limit) {
                std::cout << ", reach_limit: " << reach_limit;
            }
            std::cout << ", time: " << timer.formatted_time() << ", QPS: " << (double) nq / timer.elapsed_seconds()
                      << ", cmp: "<<(double)(dist_counts[0])/nq<<", ";
            evaluator->evaluate(K, ans, omp_get_max_threads(), nullptr, false);
            std::cout << std::endl;
        }
    }
    free(queryVecs);
}

template<typename vec_t, typename res_t, DistanceType distType>
void doOptimize(const vector<std::pair<unsigned, final_ns::SearchSpace>> &parameters, const string &queryFilename,
                const string &gtFilename, const string &indexFilename, const string &baseFilename) {
    final_ns::ParameterOptimizer<vec_t, res_t, distType> optimizer(baseFilename, indexFilename, queryFilename,
                                                                   gtFilename);
    for (unsigned ig = 0; ig < parameters.size(); ++ig) {
        unsigned K = parameters[ig].first;
        const final_ns::SearchSpace &space = parameters[ig].second;
        std::cout << "K: " << K << std::endl;
        std::cout << "efSearch: ";
        for (auto v: space.efSearchList) std::cout << v << " ";
        std::cout << std::endl;
        std::cout << "lookGraph: ";
        for (auto v: space.lookGraphList) std::cout << v << " ";
        std::cout << std::endl;
        std::cout << "reachLimit: ";
        for (auto v: space.reachLimitList) std::cout << v << " ";
        std::cout << std::endl;
        vector<float> targetRecall = {0.8, 0.85, 0.9, 0.95, 0.97, 0.99};
        vector<std::tuple<float, unsigned, unsigned, unsigned>> ans;
        optimizer.findParameter(K, targetRecall, space, ans);
    }
}

int main(int argc, char *argv[]) {
    omp_set_schedule(omp_sched_static, 0);
    po::options_description desc("Allowed optiona");
    desc.add_options()
            ("help,h", "produce help message");
    po::options_description build_desc("Build options");
    build_desc.add_options()
            ("data", po::value<string>()->required(), "Path to data file")
            ("index", po::value<string>()->required(), "Path to save index file")
            ("vec-type", po::value<string>()->required(), "Vector type (only 'float' and 'uint8_t' supported)")
            ("dist-type", po::value<string>()->required(), "distance type: ('l2' and 'cosine')")
            ("n-graph", po::value<unsigned>()->required(), "Number of graphs (positive integer)")
            ("ele-per-postlist", po::value<unsigned>()->required(), "Elements per post list (positive integer)")
            ("out-degree", po::value<unsigned>()->required(), "Out degree (positive integer)")
            ("dev-list", po::value<string>()->default_value("0,1,2,3"),
             "Comma-separated list of device indices (e.g., 0,1,2; default: 0,1,2,3)")
            ("limit-n", po::value<unsigned>()->default_value(0),
             "Limit number of vectors to build (default: 0, all)");
    po::options_description search_desc("Search options");
    search_desc.add_options()
            ("data", po::value<string>()->required(), "Path to data file")
            ("index", po::value<string>()->required(), "Path to index file")
            ("query", po::value<string>()->required(), "Path to query file")
            ("gt", po::value<string>()->required(), "Path to groundtruth file")
            ("vec-type", po::value<string>()->required(), "Vector type (only 'float' supported)")
            ("dist-type", po::value<string>()->required(), "distance type: ('l2' and 'cosine')")
            ("triple", po::value<vector<string>>()->required(),
             "Search triple (K,efSearch,glook[,reach_limit]), can specify multiple times");
    po::options_description compress_desc("Compress options");
    compress_desc.add_options()
            ("index", po::value<string>()->required(), "Path to index file")
            ("out", po::value<string>()->required(), "Path to compressed file")
            ("dev-list", po::value<string>()->default_value("0,1,2,3"), "Comma-separated list of device indices");

    po::options_description optimize_desc("Optimize options");
    optimize_desc.add_options()
            ("data", po::value<string>()->required(), "Path to data file")
            ("index", po::value<string>()->required(), "Path to index file")
            ("query", po::value<string>()->required(), "Path to query file")
            ("gt", po::value<string>()->required(), "Path to groundtruth file")
            ("vec-type", po::value<string>()->required(), "Vector type (only 'float' supported)")
            ("dist-type", po::value<string>()->required(), "distance type: ('l2' and 'cosine')");

    po::options_description optimize_param_desc("Optimize parameter group");
    optimize_param_desc.add_options()
            ("param", "Parameter group separator")
            ("K", po::value<unsigned>()->required(), "K value (single integer)")
            ("efSearch", po::value<string>()->required(), "efSearch value(s)")
            ("lookGraph", po::value<string>()->required(), "lookGraph value(s)")
            ("reachLimit", po::value<string>()->required(), "reachLimit value(s)");

    // 全局帮助
    if (argc == 1 || (argc == 2 && (string(argv[1]) == "--help" || string(argv[1]) == "-h"))) {
        std::cout << "Usage:\n";
        std::cout << "  " << argv[0] << " build [options]\n";
        std::cout << build_desc << "\n";
        std::cout << "  " << argv[0] << " search [options]\n";
        std::cout << search_desc << "\n";
        std::cout << "  " << argv[0] << " compress [options]\n";
        std::cout << compress_desc << "\n";
        std::cout << "  " << argv[0] << " optimize [options] --param [group_options] ...\n";
        std::cout << optimize_desc << "\n";
        std::cout << optimize_param_desc << "\n";
        return 0;
    }

    // 手工读取子命令并解析后续参数
    string subcommand = argv[1];
    vector<string> subargs;
    for (int i = 2; i < argc; ++i) subargs.emplace_back(argv[i]);

    po::variables_map vm;
    if (subcommand == "build") {
        po::store(po::command_line_parser(subargs).options(build_desc).run(), vm);
        po::notify(vm);  // 必填校验
        string dataFilename = vm["data"].as<string>();
        string indexFilename = vm["index"].as<string>();
        unsigned n_graph = vm["n-graph"].as<unsigned>();
        unsigned ele_per_postlist = vm["ele-per-postlist"].as<unsigned>();
        unsigned out_degree = vm["out-degree"].as<unsigned>();
        unsigned limit_n = vm["limit-n"].as<unsigned>();
        string vec_type = vm["vec-type"].as<string>();
        DistanceType distType;
        if (vm["dist-type"].as<string>() == "l2") {
            distType = DistanceType::l2;
        } else if (vm["dist-type"].as<string>() == "cosine") {
            distType = DistanceType::cosine;
        } else {
            std::cerr << "wrong distance type" << std::endl;
            return 1;
        }
        string dev_list_str = vm["dev-list"].as<string>();
        vector<unsigned> dev_list;
        try {
            dev_list = parse_dev_list(dev_list_str);
        } catch (const std::invalid_argument &e) {
            std::cerr << "Error parsing device list: " << e.what() << "\n";
            return 1;
        }
        std::cout << "Building index..." << std::endl << "Parameters: data=" << dataFilename
                  << ", index=" << indexFilename
                  << ", nGraph=" << n_graph
                  << ", elePerPostlist=" << ele_per_postlist
                  << ", outDegree=" << out_degree << std::endl;
        constexpr float maxAlpha = 1.0;

#define VECTOR_TYPE_RES_TYPE_FUNC(name, vec_t, res_t) \
        if(vec_type==name){                           \
            Timer timer;                              \
            timer.start();\
            final_ns::IndexBuilder<vec_t> indexBuilder(dataFilename, n_graph, ele_per_postlist, out_degree, dev_list, maxAlpha,limit_n);\
            timer.stop();                             \
            std::cout << "build index took: " << timer.formatted_time() << std::endl;                                             \
            timer.start();                                          \
            indexBuilder.saveIndex(indexFilename);    \
            timer.stop();                                          \
            std::cout<<"save index done! "<<timer.formatted_time()<<std::endl;\
        }else

#include "definition_list.h"

#undef  VECTOR_TYPE_RES_TYPE_FUNC
        {
            std::cerr << "Error! wrong parameter base_vector_type" << std::endl;
            return 1;
        }

    } else if (subcommand == "search") {
        po::store(po::command_line_parser(subargs).options(search_desc).run(), vm);
        po::notify(vm);  // 必填校验
        string vec_type = vm["vec-type"].as<string>();
        // 规范化 vec_type，移除可能的不可见字符（空格/制表符/回车）
        vec_type.erase(std::remove(vec_type.begin(), vec_type.end(), '\r'), vec_type.end());
        // 去除前后空白
        while (!vec_type.empty() && std::isspace(static_cast<unsigned char>(vec_type.front())))
            vec_type.erase(vec_type.begin());
        while (!vec_type.empty() && std::isspace(static_cast<unsigned char>(vec_type.back()))) vec_type.pop_back();
        // 小写化
        biindex::stringToLower(vec_type);

        string dataFilename = vm["data"].as<string>();
        string indexFilename = vm["index"].as<string>();
        string queryFilename = vm["query"].as<string>();
        string gtFilename = vm["gt"].as<string>();
        vector<string> triple_strs = vm["triple"].as<vector<string>>();
        vector<std::tuple<unsigned, unsigned, unsigned, unsigned>> triples;
        for (const auto &s: triple_strs) {
            unsigned K, efSearch, glook, reach_limit;
            if (!parse_triple(s, K, efSearch, glook, reach_limit)) {
                std::cerr << "Error: Invalid triple format: " << s
                          << " (should be K,efSearch,glook[,reach_limit])\n";
                return 1;
            }
            triples.emplace_back(K, efSearch, glook, reach_limit);
        }
        // 使用统一解析，避免手写字符串比较失误
        DistanceType distType = getDistanceType(vm["dist-type"].as<string>());
        std::cout << (int) distType << " " << vec_type << std::endl;
#define VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC(name, vec_t, res_t, _distType) \
        if((vec_type==(name)) && (distType==(_distType))){ \
               do_search<vec_t,res_t,_distType>(dataFilename, indexFilename,queryFilename,gtFilename,triples); \
        } else

#include "definition_list.h"

#undef VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC
        {
            std::cerr << "Error! wrong parameter base_vector_type" << std::endl;
            return 1;
        }
    } else if (subcommand == "compress") {
        po::positional_options_description pos;
        pos.add("index", 1).add("out", 1);
        po::store(po::command_line_parser(subargs).options(compress_desc).positional(pos).run(), vm);
        po::notify(vm);
        string indexFilename = vm["index"].as<string>();
        string compressedFilename = vm["out"].as<string>();
        string dev_list_str = vm["dev-list"].as<string>();
        vector<unsigned> dev_list;
        try {
            dev_list = parse_dev_list(dev_list_str);
        } catch (const std::invalid_argument &e) {
            std::cerr << "Error parsing device list: " << e.what() << "\n";
            return 1;
        }
        {
            Timer timer;
            timer.start();
            final_ns::Compressor compressor(indexFilename, dev_list);
            timer.stop();
            std::cout << "Compressor construction time: " << timer.formatted_time() << std::endl;
            Timer timer2;
            timer2.start();
            compressor.saveIndex(compressedFilename);
            timer2.stop();
            std::cout << "Compressor saveIndex time: " << timer2.formatted_time() << std::endl;
        }
    } else if (subcommand == "optimize") {
        vector<string> global_args;
        vector<vector<string>> param_groups;
        vector<string> current_group;

        bool in_group = false;
        for (const auto &arg: subargs) {
            if (arg == "--param") {
                if (in_group) {
                    param_groups.push_back(current_group);
                    current_group.clear();
                } else {
                    in_group = true;
                }
            } else {
                if (in_group) {
                    current_group.push_back(arg);
                } else {
                    global_args.push_back(arg);
                }
            }
        }
        if (in_group && !current_group.empty()) {
            param_groups.push_back(current_group);
        } else if (!in_group && !global_args.empty()) {
            // Case where no --param is present?
            // "optimize" requires groups.
        }

        // Parse global args
        po::store(po::command_line_parser(global_args).options(optimize_desc).run(), vm);
        po::notify(vm);

        string dataFilename = vm["data"].as<string>();
        string indexFilename = vm["index"].as<string>();
        string queryFilename = vm["query"].as<string>();
        string gtFilename = vm["gt"].as<string>();
        string vec_type = vm["vec-type"].as<string>();
        DistanceType distType;
        if (vm["dist-type"].as<string>() == "l2") {
            distType = DistanceType::l2;
        } else if (vm["dist-type"].as<string>() == "cosine") {
            distType = DistanceType::cosine;
        } else {
            std::cerr << "wrong distance type" << std::endl;
            return 1;
        }

        std::cout << "Optimize parameters. Data: " << dataFilename << ", Index: " << indexFilename << ", Query: "
                  << queryFilename << ", GT: " << gtFilename << std::endl;
        vector<std::pair<unsigned, final_ns::SearchSpace>> parameters;
        for (size_t i = 0; i < param_groups.size(); ++i) {
            po::variables_map vm_param;
            try {
                po::store(po::command_line_parser(param_groups[i]).options(optimize_param_desc).run(), vm_param);
                po::notify(vm_param);
            } catch (std::exception &e) {
                std::cerr << "Error parsing group " << i << ": " << e.what() << std::endl;
                return 1;
            }

            string efSearch_str = vm_param["efSearch"].as<string>();
            string lookGraph_str = vm_param["lookGraph"].as<string>();
            string reachLimit_str = vm_param["reachLimit"].as<string>();
            unsigned K = vm_param["K"].as<unsigned>();

            vector<unsigned> efSearch_list = parse_dev_list(efSearch_str);
            vector<unsigned> lookGraph_list = parse_dev_list(lookGraph_str);
            vector<unsigned> reachLimit_list = parse_dev_list(reachLimit_str);

            // std::cout << "Group " << i << ":" << std::endl;
            // std::cout << "  K: " << K << std::endl;
            // std::cout << "  efSearch: ";
            // for (auto v: efSearch_list) std::cout << v << " ";
            // std::cout << std::endl;
            // std::cout << "  lookGraph: "; for(auto v : lookGraph_list) std::cout << v << " "; std::cout << std::endl;
            // std::cout << "  reachLimit: "; for(auto v : reachLimit_list) std::cout << v << " "; std::cout << std::endl;
            parameters.push_back({K, {efSearch_list, lookGraph_list, reachLimit_list}});
        }
#define VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC(name, vec_t, res_t, _distType) \
        if((vec_type==(name)) && (distType==(_distType))){ \
               doOptimize<vec_t,res_t,_distType>(parameters,queryFilename,gtFilename,indexFilename,dataFilename); \
        } else

#include "definition_list.h"

#undef VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC
        {
            std::cerr << "Error! wrong parameter base_vector_type" << std::endl;
            return 1;
        }
    } else {
        std::cerr << "Error: Unknown subcommand: " << subcommand << "\n";
        std::cerr << "Use 'build' or 'search' or 'compress'\n";
        return 1;
    }


//    vector<unsigned> dev_list = {0, 1, 2, 3};
//    string dataFilename = "/data1/xuyifei/ann_data/sift100m/base.fbin";
//    string indexFilename = "/data1/xuyifei/ann_data/bi_index_data/final_sift100m/index1.bin";
//    string queryFilename = "/data1/xuyifei/ann_data/sift100m/query.fbin";
//    string gtFilename = "/data1/xuyifei/ann_data/sift100m/groundtruth.ibin";
//    string vecTypeName = "float";
//    unsigned nGraph = 100;
//    unsigned elePerPostList = 50000;
//    unsigned outDegree = 64;
//    constexpr float maxAlpha = 1.0;
//    {
//        Timer timer;
//        timer.start();
//        final_ns::IndexBuilder<float> indexBuilder(dataFilename, nGraph, elePerPostList, outDegree, dev_list, maxAlpha,0);
//        timer.stop();
//        std::cout << "build index took: " << timer.formatted_time() << std::endl;
//        indexBuilder.saveIndex(indexFilename);
//    }
//    final_ns::IndexSearcher<float, float, DistanceType::l2> indexSearcher(dataFilename, indexFilename);
//    unsigned dim;
//    unsigned nq;
//    vector<float> queryVecs;
//    {
//        std::ifstream queryIn(queryFilename, std::ios::binary);
//        queryIn.read((char *) &nq, 4);
//        queryIn.read((char *) &dim, 4);
//        queryVecs.resize(nq * dim);
//        queryIn.read((char *) queryVecs.data(), (size_t) nq * dim * sizeof(float));
//    }
//    for (unsigned K: {1, 10, 100}) {
//        vector<unsigned> efSearchList;
//        if (K == 1) {
//            efSearchList.insert(efSearchList.end(), {10, 20, 40, 60, 80, 100, 120});
//        } else if (K == 10) {
//            efSearchList.insert(efSearchList.end(), {25, 50, 100, 200, 300, 500, 750});
//        } else if (K == 100) {
//            efSearchList.insert(efSearchList.end(), {100, 200, 400, 700, 1000, 1250, 1500});
//        }
//        for (unsigned efSearch: efSearchList) {
//            for (unsigned glook: {5, 10, 20, 30}) {
//                {
//                    vector<vector<int>> ans(nq);
//                    for (auto &x: ans) {
//                        x.reserve(K);
//                    }
//                    vector<std::priority_queue<std::pair<float, unsigned>, std::vector<std::pair<float, unsigned>>, std::less<std::pair<float, unsigned>>>> res_list(
//                            nq);
//                    for (auto &x: res_list) {
//                        PRIORITY_QUEUE_RESERVE(x, K + 1);
//                    }
//                    std::cout << "graph search, efSearch: " << efSearch << ", graph: " << glook << ", start querying"
//                              << std::endl;
//                    Timer timer;
//                    timer.start();
//#pragma omp parallel for schedule(dynamic, 1)
//                    for (int iq = 0; iq < nq; ++iq) {
//                        __builtin_prefetch(queryVecs.data() + iq * dim, 0, 3);
//                        indexSearcher.graphSearch(queryVecs.data() + iq * dim, K, efSearch, glook, res_list[iq]);
//                    }
//                    timer.stop();
//#pragma omp parallel for
//                    for (int iq = 0; iq < nq; ++iq) {
//                        PRIORITY_QUEUE_TRAVERSE_AND_DELETE(res_list[iq], e, {
//                            ans[iq].emplace_back(e.second);
//                        });
//                    }
//                    std::cout << "time: " << timer.formatted_time() << ", QPS: "
//                              << (double) nq * 1.0 / timer.elapsed_seconds() << std::endl;
//                    RecallEvaluator evaluator(gtFilename);
//                    evaluator.evaluate(K, ans, omp_get_max_threads(), nullptr, false);
//                    std::cout << std::endl;
//                }
//                {
//                    vector<vector<int>> ans(nq);
//                    for (auto &x: ans) {
//                        x.reserve(100);
//                    }
//                    vector<std::priority_queue<std::pair<float, unsigned>, std::vector<std::pair<float, unsigned>>, std::less<std::pair<float, unsigned>>>> res_list(
//                            nq);
//                    for (auto &x: res_list) {
//                        PRIORITY_QUEUE_RESERVE(x, K + 1);
//                    }
//                    auto pLook = glook * 6;
//                    std::cout << "postlist_graph search, efSearch: " << efSearch << ", glook: " << glook << ", pLook: "
//                              << pLook
//                              << ", start querying"
//                              << std::endl;
//                    Timer timer;
//                    timer.start();
//#pragma omp parallel for
//                    for (int iq = 0; iq < nq; ++iq) {
//                        indexSearcher.postlistGraphSearch(queryVecs.data() + iq * dim, K, glook, pLook, efSearch,
//                                                          res_list[iq]);
//                    }
//                    timer.stop();
//                    for (int iq = 0; iq < nq; ++iq) {
//                        PRIORITY_QUEUE_TRAVERSE_AND_DELETE(res_list[iq], e, {
//                            ans[iq].emplace_back(e.second);
//                        });
//                    }
//                    std::cout << "time: " << timer.formatted_time() << ", QPS: "
//                              << (double) nq * 1.0 / timer.elapsed_seconds() << std::endl;
//                    RecallEvaluator evaluator(gtFilename);
//                    evaluator.evaluate(K, ans, omp_get_max_threads(), nullptr, false);
//                    std::cout << std::endl;
//                }
//            }
//        }
//    }

    return 0;
}
