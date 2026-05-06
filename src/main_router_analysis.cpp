#include <boost/program_options.hpp>
#include <iostream>
#include <string>
#include <vector>
#include "final.h"

namespace po = boost::program_options;
using std::string, std::vector;

static bool parse_triple(const string &s, unsigned &efSearch, unsigned &glook, unsigned &reach_limit) {
    size_t pos1 = s.find(',');
    size_t pos2 = s.find(',', pos1 + 1);
    if (pos1 == string::npos || pos2 == string::npos) return false;
    try {
        efSearch = std::stoul(s.substr(0, pos1));
        glook = std::stoul(s.substr(pos1 + 1, pos2 - pos1 - 1));
        reach_limit = std::stoul(s.substr(pos2 + 1));
    } catch (...) {
        return false;
    }
    return true;
}

template<typename vec_t, typename res_t, DistanceType distType>
static void do_analysis(const string &dataFilename,
                        const string &indexFilename,
                        const string &queryFilename,
                        const string &gtFilename,
                        unsigned K,
                        const vector<std::tuple<unsigned, unsigned, unsigned>> &triples) {
    final_ns::RouterAnalysis<vec_t, res_t, distType> routerAnalysis(dataFilename, indexFilename, queryFilename, gtFilename);
    for (const auto &t: triples) {
        unsigned efSearch = std::get<0>(t);
        unsigned glook = std::get<1>(t);
        unsigned reach_limit = std::get<2>(t);
        routerAnalysis.analysis(K, efSearch, glook, reach_limit);
    }
}

int main(int argc, char *argv[]) {
    po::options_description desc("Router analysis options");
    desc.add_options()
            ("data", po::value<string>()->required(), "Path to data file")
            ("index", po::value<string>()->required(), "Path to index file")
            ("query", po::value<string>()->required(), "Path to query file")
            ("gt", po::value<string>()->required(), "Path to groundtruth file")
            ("k", po::value<unsigned>()->required(), "K value for search")
            ("vec-type", po::value<string>()->required(), "Vector type (e.g., 'float', 'uint8', 'int8')")
            ("dist-type", po::value<string>()->required(), "Distance type: 'l2' or 'cosine'")
            ("triple", po::value<vector<string>>()->required(), "Triple (efSearch,glook,reach_limit), can specify multiple times");

    if (argc == 1 || (argc == 2 && (string(argv[1]) == "--help" || string(argv[1]) == "-h"))) {
        std::cout << "Usage:\n  " << argv[0] << " [options]\n";
        std::cout << desc << "\n";
        return 0;
    }

    vector<string> args;
    for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);
    po::variables_map vm;
    po::store(po::command_line_parser(args).options(desc).run(), vm);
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
    unsigned K = vm["k"].as<unsigned>();
    vector<string> triple_strs = vm["triple"].as<vector<string>>();
    vector<std::tuple<unsigned, unsigned, unsigned>> triples;
    for (const auto &s: triple_strs) {
        unsigned efSearch, glook, reach_limit;
        if (!parse_triple(s, efSearch, glook, reach_limit)) {
            std::cerr << "Error: Invalid triple format: " << s << " (should be efSearch,glook,reach_limit)\n";
            return 1;
        }
        triples.emplace_back(efSearch, glook, reach_limit);
    }

    DistanceType distType = getDistanceType(vm["dist-type"].as<string>());

#define VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC(name, vec_t, res_t, _distType) \
    if ((vec_type == (name)) && (distType == (_distType))) { \
        do_analysis<vec_t, res_t, _distType>(dataFilename, indexFilename, queryFilename, gtFilename, K, triples); \
    } else

#include "definition_list.h"

#undef VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC
    {
        std::cerr << "Error! wrong parameter vec-type or dist-type" << std::endl;
        return 1;
    }

    return 0;
}
