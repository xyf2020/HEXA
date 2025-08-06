//
// Created by xuyifei on 25-7-28.
//

#define DEBUG_RABITQ_CUH

#include "rabitq.cuh"

#undef DEBUG_RABITQ_CUH

#include <queue>
#include <boost/program_options.hpp>
#include <iostream>
#include <string>
#include <vector>
#include "file_vector_reader.h"

#include "random_utils.h"
#include "evaluator.h"

namespace po = boost::program_options;
using std::string, std::vector, std::pair;

template<typename vec_t, typename res_t>
void
run(int nCls, const string &baseFilename, const string &prefix, const string &queryFilename, const string &gtFilename,
    int lookCls, int lookVec) {
    FileVectorReader<vec_t> reader(baseFilename);
    string codeFilename = prefix + "_codeq.bin";
    Timer timer;
    timer.start();
//    BuildRabitQ<vec_t> buildRabitQ(nCls, 1024, 30, reader);
//    buildRabitQ.save(codeFilename);
    timer.stop();
    std::cout << "build rabitq time: " << timer.elapsed_seconds() << " sec" << std::endl;
    // 下面计算平均误差
    int nq;
    int dim = reader.getDim();
    vector<vec_t> queryVecs;
    {
        std::ifstream queryIn(queryFilename, std::ios::binary);
        queryIn.read((char *) &nq, 4);
        int _t;
        queryIn.read((char *) &_t, 4);
        assert(_t == dim);
        queryVecs.resize(nq * dim);
        queryIn.read((char *) queryVecs.data(), (size_t) nq * dim * sizeof(vec_t));
        std::cout << "load query done" << std::endl;
    }
    vector<uint32_t> qi;
    qi.resize(100);
    RandomUtils::sampleInteger(qi, nq, 100);
    vector<uint32_t> xi;
    xi.resize(100);
    RandomUtils::sampleInteger(xi, reader.getN(), 100);
    ReadRabitQ<true, true, true, true, true> readRabitQ(codeFilename);
    auto cpt = std::move(readRabitQ.getDistanceComputer());
    vector<vec_t> oriVec(dim);
    auto ctx = reader.registerThread();
    vector<float> mape;
    for (auto iq: qi) {
        const vec_t *vq = queryVecs.data() + iq * dim;
        cpt.set(0, vq);
        for (int ix: xi) {
            int c = 0;
            for (; c < nCls; ++c) {
                if (readRabitQ.getCls2AllOffset()[c] <= ix && ix < readRabitQ.getCls2AllOffset()[c + 1]) {
                    break;
                }
            }
            assert(c < nCls);
            if (c != cpt.getC()) { cpt.set(c, vq); }
            float r = cpt.compute(ix - readRabitQ.getCls2AllOffset()[c]);
            // 下面计算groundtruth
            float gt = 0.0;
            ix = readRabitQ.getAllIndices()[ix]; // 转为原始vector下标
            reader.readVectors(ctx, 1, (uint32_t *) (&ix), oriVec.data());
            for (int d = 0; d < dim; ++d) {
                gt += (static_cast<float>(vq[d]) - static_cast<float>(oriVec[d])) *
                      (static_cast<float>(vq[d]) - static_cast<float>(oriVec[d]));
            }
            if (gt != 0) {
                mape.emplace_back(std::abs(gt - r) / gt);
            }
        }
    }
    reader.deregisterThread();
    distributionAnalysis_ns::uniform(mape.size(), mape.data(), 10);

    RecallEvaluator evaluator(gtFilename);
    vector<vector<int>> allRes(nq);
    timer.start();
#pragma omp parallel for firstprivate(cpt)
    for (int iq = 0; iq < nq; ++iq) {
        const vec_t *vq = queryVecs.data() + dim * iq;
        vector<pair<float, int>> cs;
        for (int c = 0; c < nCls; ++c) {
            auto pc = readRabitQ.getTopCentroids().data() + c * dim;
            float s = 0;
            for (int d = 0; d < dim; ++d) {
                s += (pc[d] - vq[d]) * (pc[d] - vq[d]);
            }
            cs.emplace_back(s, c);
        }
        std::partial_sort(cs.data(), cs.data() + lookCls, cs.data() + cs.size());
        cs.resize(lookCls);
        std::priority_queue<pair<float, int>> res;
        for (auto [_d, c]: cs) {
            cpt.set(c, vq);
            int t = readRabitQ.getCls2AllOffset()[c + 1] - readRabitQ.getCls2AllOffset()[c];
            for (int i = 0; i < t; ++i) {
                auto d = cpt.compute(i);
                if (res.size() < lookVec || res.top().first > d) {
                    res.emplace(d, i + readRabitQ.getCls2AllOffset()[c]);
                    if (res.size() > lookVec) {
                        res.pop();
                    }
                }
            }
        }
        assert(res.size() <= lookVec);
        while (!res.empty()) {
            allRes[iq].emplace_back(readRabitQ.getAllIndices()[res.top().second]);
            res.pop();
        }
    }
    timer.stop();
    std::cout<<" search time: "<<timer.elapsed_seconds()<<"search qps: "<<nq / timer.elapsed_seconds()<<std::endl;
    evaluator.evaluate(100, allRes);
}

int main(int argc, char *argv[]) {
    string baseFilename, indexPrefix, vecType, queryFilename, gtFilename;
    int nCls, lookCls, lookVec;
    try {
        po::options_description desc("Required options");
        desc.add_options()
                ("help,h", "显示帮助信息")
                ("base,b", po::value<std::string>()->required(), "base vector filename")
                ("base_vector_type", po::value<std::string>(), "data type of vector, (int8, uint8, float)")
                ("query,q", po::value<std::string>()->required(), "query file name")
                ("groundtruth,g", po::value<std::string>()->required(), "groundtruth file name")
                ("index_prefix", po::value<string>(), "index prefix")
                ("nCls,c", po::value<int>(), "num top cluster")
                ("lookCls,c", po::value<int>(), "lookCls")
                ("lookVec,v", po::value<int>(), "lookVec");
        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help")) {
            std::cout << desc << "\n";
            return 1;
        }
        po::notify(vm);
        nCls = vm["nCls"].as<int>();
        baseFilename = vm["base"].as<string>();
        queryFilename = vm["query"].as<string>();
        indexPrefix = vm["index_prefix"].as<string>();
        biindex::checkPathPrefix(indexPrefix);
        vecType = vm["base_vector_type"].as<string>();
        gtFilename = vm["groundtruth"].as<string>();
        lookCls = vm["lookCls"].as<int>();
        lookVec = vm["lookVec"].as<int>();
        biindex::stringToLower(vecType);
    } catch (std::exception &e) {
        std::cerr << "Error" << e.what() << std::endl;
        return 1;
    }
#define VECTOR_TYPE_RES_TYPE_FUNC(name, vec_t, res_t) \
    if(vecType==name){                                \
        run<vec_t,res_t>(nCls,baseFilename,indexPrefix,queryFilename,gtFilename,lookCls,lookVec);    \
    }else

#include "definition_list.h"
#undef  VECTOR_TYPE_RES_TYPE_FUNC
    {
        std::cerr << "Error! wrong parameter base_vector_type" << std::endl;
    }
    return 0;
}