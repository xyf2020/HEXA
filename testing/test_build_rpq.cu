//
// Created by xuyifei on 25-5-27.
//
#include <boost/program_options.hpp>
#include <iostream>
#include <string>
#include <vector>
#include "random_utils.h"
#include "common_utils.h"
#include "file_vector_reader.h"
#include "build_rpq.cuh"
#include "evaluator.h"

namespace po = boost::program_options;
using std::string, std::vector, std::pair;

template<typename vec_t, typename res_t>
void test(int nCls, int bytePerVec, const string &baseFilename, const string &prefix) {
    FileVectorReader<vec_t> reader(baseFilename.c_str());
    string pivotsFilename = prefix + "_pivots_rpq.bin";
    string codeFilename = prefix + "_pq_codes.bin";
    Timer timer;
    timer.start();
    BuildRPQ<vec_t> buildRPQ(nCls, bytePerVec, 2048, 25, 16, reader);
    std::cout << "build rpq done" << std::endl;
    timer.elapsed_seconds();
    buildRPQ.saveCodebook(pivotsFilename);
    timer.start();
    buildRPQ.encodeVectors(codeFilename);
    std::cout << "encode done" << std::endl;
    timer.elapsed_seconds();
    {
        int dim, subDim, n;
        std::ifstream in(pivotsFilename, std::ios::binary);
        vector<float> topCentroids;
        vector<vector<float>> pivots;
        {
            auto read = [&in]<typename T1>(T1 &x) { in.read(reinterpret_cast<char *>(&x), sizeof(T1)); };
            {
                int _nCls;
                read(_nCls);
                assert(_nCls == nCls);
            }
            {
                int _bytePerVec;
                read(_bytePerVec);
                assert(_bytePerVec == bytePerVec);
            }
            read(subDim);
            read(dim);
            assert(dim == subDim * bytePerVec);
            size_t topCentroidsOffset, pivotsOffset, topCentroidsSize, pivotsSize;
            read(topCentroidsSize);
            read(topCentroidsOffset);
            read(pivotsSize);
            read(pivotsOffset);
            assert(topCentroidsSize == sizeof(float) * nCls * dim);
            in.seekg(topCentroidsOffset, in.beg);
            topCentroids.resize(nCls * dim);
            in.read(reinterpret_cast<char *>(topCentroids.data()), topCentroidsSize);
            auto x = in.tellg();
            in.seekg(pivotsOffset, in.beg);
            assert(in.tellg() >= x);
            pivots.resize(nCls, vector<float>(bytePerVec * 256 * subDim));
            assert(pivotsSize == sizeof(float) * nCls * bytePerVec * 256 * subDim);
            for (int c = 0; c < nCls; ++c) {
                in.read(reinterpret_cast<char *>(pivots[c].data()), sizeof(float) * bytePerVec * 256 * subDim);
            }
            std::cout << "dim: " << dim << ", subDim: " << subDim << ", bytePerVec: " << bytePerVec << ", nCls: "
                      << nCls
                      << std::endl;
        }

        vector<vector<int>> groups;
        vector<vector<uint8_t>> groupCodes;
        {
            groups.clear();
            groups.resize(nCls);
            groupCodes.clear();
            groupCodes.resize(nCls);
            std::ifstream in(codeFilename, std::ios::binary);
            auto read = [&in]<typename T1>(T1 &x) { in.read(reinterpret_cast<char *>(&x), sizeof(T1)); };
            size_t groupOffset, codesOffset;
            read(n);
            {
                int _bpv;
                read(_bpv);
                assert(_bpv == bytePerVec);
            }
            in.seekg(sizeof(size_t), in.cur); // 跳过groupSize
            read(groupOffset);
            read(codesOffset);
            in.seekg(groupOffset, in.beg);
            vector<int> groupSize;
            {
                int _nCls;
                read(_nCls);
                assert(_nCls == nCls);
            }
            // read group size
            for (int c = 0; c < nCls; ++c) {
                int s;
                read(s);
                groupSize.push_back(s);
            }
            assert(std::accumulate(groupSize.begin(), groupSize.end(), 0) == n);
            // read group id
            for (int c = 0; c < nCls; ++c) {
                groups[c].resize(groupSize[c]);
                in.read(reinterpret_cast<char *>(groups[c].data()), sizeof(int) * groupSize[c]);
            }
            in.seekg(codesOffset, in.beg);
            for (int c = 0; c < nCls; ++c) {
                groupCodes[c].resize((size_t) groupSize[c] * bytePerVec * sizeof(uint8_t));
                in.read(reinterpret_cast<char *>(groupCodes[c].data()),
                        (size_t) groupSize[c] * bytePerVec * sizeof(uint8_t));
            }
        }
        // check group assign
        auto l2 = [](const float *px, const float *py, int dim) -> float {
            float dis = 0;
            for (int d = 0; d < dim; ++d) {
                float tmp = px[d] - py[d];
                dis += tmp * tmp;
            }
            return dis;
        };
        auto ctx = reader.registerThread();
        for (int c = 0; c < nCls; ++c) {
            int ns = std::min(100, (int) groups[c].size());
            vector<uint32_t> indices(ns);
            RandomUtils::sampleInteger(indices, groups[c].size(), ns);
            for (auto x: indices) {
                uint32_t gid = groups[c][x];
                vector<vec_t> oriVec(dim);
                reader.readVectors(ctx, 1, &gid, oriVec.data());
                vector<float> fVec(dim);
                biindex::typeTransfer<float, vec_t>(fVec.data(), oriVec.data(), dim);
                vector<pair<float, int>> topDis;
                for (int d = 0; d < nCls; ++d) {
                    float dis = l2(fVec.data(), topCentroids.data() + d * dim, dim);
                    topDis.emplace_back(dis, d);
                }
                std::sort(topDis.begin(), topDis.end());
                assert(topDis[0].second == c);
            }
        }
        std::cout << "check group assign done!!" << std::endl;
        // check code
        for (int c = 0; c < nCls; ++c) {
            int ns = std::min(100, (int) groups[c].size());
            vector<uint32_t> indices(ns);
            RandomUtils::sampleInteger(indices, groups[c].size(), ns);
            const float *const pp = pivots[c].data();
            vector<vec_t> oriVec(dim);
            vector<float> fVec(dim);
            for (auto x: indices) {
                uint32_t gid = groups[c][x];
                reader.readVectors(ctx, 1, &gid, oriVec.data());
                biindex::typeTransfer<float, vec_t>(fVec.data(), oriVec.data(), dim);
//                for(int d=0;d<dim;++d){
//                    fVec[d]-=topCentroids[c*dim+d];
//                }
                const uint8_t *const pc = groupCodes[c].data() + (size_t) x * bytePerVec;
                vector<pair<float, int>> s;
                for (int b = 0; b < bytePerVec; ++b) {
                    s.clear();
                    for (int i = 0; i < 256; ++i) {
                        s.emplace_back(l2(fVec.data() + b * subDim, pp + b * 256 * subDim + i * subDim, subDim), i);
                    }
                    std::sort(s.begin(), s.end());
                    bool flag = false;
                    for (int j = 0; j < 256 && s[j].first == s[0].first; ++j) {
                        if (static_cast<uint8_t>(s[j].second) == pc[b]) {
                            flag = true;
                            break;
                        }
                    }
                    assert(flag);
                }
            }
        }
        std::cout << "check encode done!!" << std::endl;
        reader.deregisterThread();
    }
}

int main(int argc, char *argv[]) {
    string baseFilename, indexPrefix, vecType;
    int bytePerVec, nCls;
    try {
        po::options_description desc("Required options");
        desc.add_options()
                ("help,h", "显示帮助信息")
                ("base,b", po::value<std::string>()->required(), "base vector filename")
                ("base_vector_type", po::value<std::string>(), "data type of vector, (int8, uint8, float)")
                ("byte_per_vec", po::value<int>(), "byte per vector")
                ("index_prefix", po::value<string>(), "index prefix")
                ("nCls,c", po::value<int>(), "num top cluster");
        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help")) {
            std::cout << desc << "\n";
            return 1;
        }
        po::notify(vm);
        nCls = vm["nCls"].as<int>();
        bytePerVec = vm["byte_per_vec"].as<int>();
        baseFilename = vm["base"].as<string>();
        indexPrefix = vm["index_prefix"].as<string>();
        biindex::checkPathPrefix(indexPrefix);
        vecType = vm["base_vector_type"].as<string>();
        biindex::stringToLower(vecType);
    } catch (std::exception &e) {
        std::cerr << "Error" << e.what() << std::endl;
        return 1;
    }

#define VECTOR_TYPE_RES_TYPE_FUNC(name, vec_t, res_t) \
    if(vecType==name){                                \
        test<vec_t,res_t>(nCls, bytePerVec,baseFilename,indexPrefix);                                              \
    }else

#include "definition_list.h"
#undef  VECTOR_TYPE_RES_TYPE_FUNC
    {
        std::cerr << "Error! wrong parameter base_vector_type" << std::endl;
    }
    return 0;
}