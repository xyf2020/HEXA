#include <boost/program_options.hpp>
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>
#include <cstdlib>
#include "final.h"
#include "evaluator.h"
#include "common_utils.h"

namespace po = boost::program_options;
using std::string, std::vector;

static bool parse_triple(const string &s, unsigned &K, unsigned &efSearch, unsigned &glook) {
    size_t pos1 = s.find(',');
    size_t pos2 = s.find(',', pos1 + 1);
    if (pos1 == string::npos || pos2 == string::npos) return false;
    try {
        K = std::stoul(s.substr(0, pos1));
        efSearch = std::stoul(s.substr(pos1 + 1, pos2 - pos1 - 1));
        glook = std::stoul(s.substr(pos2 + 1));
    } catch (...) {
        return false;
    }
    return true;
}

template<typename vec_t, typename res_t, DistanceType distType>
static void do_search(const string &dataFilename,
                      const string &indexFilename,
                      const string &queryFilename,
                      const string &gtFilename,
                      const vector<std::tuple<unsigned, unsigned, unsigned>> &triples) {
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
    omp_set_dynamic(0);
    final_ns::IndexSearcher<vec_t, res_t, distType> indexSearcher(dataFilename, indexFilename);
    RecallEvaluator evaluator(gtFilename);

//    {
//        auto t = triples.front();
//        unsigned K = std::get<0>(t);
//        unsigned efSearch = std::get<1>(t);
//        unsigned glook = std::get<2>(t);
//        vector<std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>>> res_list(nq);
//        for (auto &x: res_list) { PRIORITY_QUEUE_RESERVE(x, K + 1); }
//        Timer timer;
//        timer.start();
//#pragma omp parallel for num_threads(omp_get_num_procs()) proc_bind(spread) schedule(dynamic,1)
//        for (int iq = 0; iq < (int)nq; ++iq) {
//            __builtin_prefetch(queryVecs + iq * dim, 0, 3);
//            indexSearcher.graphSearch(queryVecs + iq * dim, K, efSearch, glook, res_list[iq]);
//        }
//        timer.stop();
//    }
//
//    for (const auto &t: triples) {
//        unsigned K = std::get<0>(t);
//        unsigned efSearch = std::get<1>(t);
//        unsigned glook = std::get<2>(t);
//        vector<std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>>> res_list(nq);
//        for (auto &x: res_list) { PRIORITY_QUEUE_RESERVE(x, K + 1); }
//        Timer timer;
//        timer.start();
//#pragma omp parallel for num_threads(omp_get_num_procs()) proc_bind(spread) schedule(dynamic,1)
//        for (int iq = 0; iq < (int)nq; ++iq) {
//            __builtin_prefetch(queryVecs + iq * dim, 0, 3);
//            indexSearcher.graphSearch(queryVecs + iq * dim, K, efSearch, glook, res_list[iq]);
//        }
//        timer.stop();
//
//        vector<vector<int>> ans(nq);
//#pragma omp parallel for num_threads(omp_get_num_procs()) proc_bind(spread)
//        for (int iq = 0; iq < (int)nq; ++iq) {
//            ans[iq].reserve(K);
//            PRIORITY_QUEUE_TRAVERSE_AND_DELETE(res_list[iq], e, {
//                ans[iq].emplace_back(e.second);
//            });
//        }
//        std::cout << "Graph search. efSearch: " << efSearch << ", glook: " << glook << ", time: "
//                  << timer.formatted_time()
//                  << ", QPS: " << (double) nq / timer.elapsed_seconds() << ", ";
//        evaluator.evaluate(K, ans, omp_get_max_threads(), nullptr, false);
//        std::cout << std::endl;
//    }
//
//    std::cout << "===============================================================================" << std::endl;

    // warm up (postlistGraphSearch)
    {
        auto t = triples.front();
        unsigned K = std::get<0>(t);
        unsigned efSearch = std::get<1>(t);
        unsigned glook = std::get<2>(t);
        auto plook = glook * 5;
        vector<std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>>> res_list(nq);
        for (auto &x: res_list) { PRIORITY_QUEUE_RESERVE(x, K + 1); }
        Timer timer;
        timer.start();
#pragma omp parallel for num_threads(omp_get_num_procs()) proc_bind(spread)
        for (int iq = 0; iq < (int)nq; ++iq) {
            __builtin_prefetch(queryVecs + iq * dim, 0, 3);
            indexSearcher.postlistGraphSearch(queryVecs + iq * dim, K, glook, plook, efSearch, res_list[iq]);
        }
        timer.stop();
    }

    for (const auto &t: triples) {
        unsigned K = std::get<0>(t);
        unsigned efSearch = std::get<1>(t);
        unsigned glook = std::get<2>(t);
        auto plook = glook * 5;
        vector<std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>>> res_list(nq);
        for (auto &x: res_list) { PRIORITY_QUEUE_RESERVE(x, K + 1); }
        Timer timer;
        timer.start();
#pragma omp parallel for num_threads(omp_get_num_procs()) proc_bind(spread)
        for (int iq = 0; iq < (int)nq; ++iq) {
            __builtin_prefetch(queryVecs + iq * dim, 0, 3);
            indexSearcher.postlistGraphSearch(queryVecs + iq * dim, K, glook, plook, efSearch, res_list[iq]);
        }
        timer.stop();

        vector<vector<int>> ans(nq);
#pragma omp parallel for num_threads(omp_get_num_procs()) proc_bind(spread)
        for (int iq = 0; iq < (int)nq; ++iq) {
            ans[iq].reserve(K);
            PRIORITY_QUEUE_TRAVERSE_AND_DELETE(res_list[iq], e, {
                ans[iq].emplace_back(e.second);
            });
        }
        std::cout << "Postlist_graph search. efSearch: " << efSearch << ", glook: " << glook << ", time: "
                  << timer.formatted_time()
                  << ", QPS: " << (double) nq / timer.elapsed_seconds() << ", ";
        evaluator.evaluate(K, ans, omp_get_max_threads(), nullptr, false);
        std::cout << std::endl;
    }

    free(queryVecs);
}

int main(int argc, char *argv[]) {
    omp_set_schedule(omp_sched_static, 0);
    po::options_description search_desc("Search options");
    search_desc.add_options()
            ("data", po::value<string>()->required(), "Path to data file")
            ("index", po::value<string>()->required(), "Path to index file")
            ("query", po::value<string>()->required(), "Path to query file")
            ("gt", po::value<string>()->required(), "Path to groundtruth file")
            ("vec-type", po::value<string>()->required(), "Vector type (e.g., 'float')")
            ("dist-type", po::value<string>()->required(), "distance type: ('l2' and 'cosine')")
            ("triple", po::value<vector<string>>()->required(), "Search triple (K,efSearch,glook), can specify multiple times");

    if (argc == 1 || (argc == 2 && (string(argv[1]) == "--help" || string(argv[1]) == "-h"))) {
        std::cout << "Usage:\n  " << argv[0] << " [options]\n";
        std::cout << search_desc << "\n";
        return 0;
    }

    vector<string> args;
    for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);
    po::variables_map vm;
    po::store(po::command_line_parser(args).options(search_desc).run(), vm);
    po::notify(vm);

    string vec_type = vm["vec-type"].as<string>();
    vec_type.erase(std::remove(vec_type.begin(), vec_type.end(), '\r'), vec_type.end());
    while (!vec_type.empty() && std::isspace(static_cast<unsigned char>(vec_type.front()))) vec_type.erase(vec_type.begin());
    while (!vec_type.empty() && std::isspace(static_cast<unsigned char>(vec_type.back()))) vec_type.pop_back();
    biindex::stringToLower(vec_type);

    string dataFilename = vm["data"].as<string>();
    string indexFilename = vm["index"].as<string>();
    string queryFilename = vm["query"].as<string>();
    string gtFilename = vm["gt"].as<string>();
    vector<string> triple_strs = vm["triple"].as<vector<string>>();
    vector<std::tuple<unsigned, unsigned, unsigned>> triples;
    for (const auto &s: triple_strs) {
        unsigned K, efSearch, glook;
        if (!parse_triple(s, K, efSearch, glook)) {
            std::cerr << "Error: Invalid triple format: " << s << " (should be K,efSearch,glook)\n";
            return 1;
        }
        triples.emplace_back(K, efSearch, glook);
    }

    DistanceType distType = getDistanceType(vm["dist-type"].as<string>());
    std::cout << (int) distType << " " << vec_type << std::endl;

#define VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC(name, vec_t, res_t, _distType) \
    if ((vec_type == (name)) && (distType == (_distType))) { \
        do_search<vec_t, res_t, _distType>(dataFilename, indexFilename, queryFilename, gtFilename, triples); \
    } else

#include "definition_list.h"

#undef VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC
    {
        std::cerr << "Error! wrong parameter base_vector_type" << std::endl;
        return 1;
    }

    return 0;
}

