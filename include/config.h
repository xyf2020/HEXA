//
// Created by xuyifei on 25-6-29.
//

#ifndef BI_INDEX_CONFIG_H
#define BI_INDEX_CONFIG_H

#include <mutex>
#include <iostream>
#include <string>
#include "INIReader.h"
#include "distance_utils.h"
#include "common_utils.h"

using std::string;

class Config {
public:
    struct {
        string baseFilename;
        string queryFilename;
        string groundTruthFilename;
        string indexPrefix;
        DistanceType distanceType;
        string vecType;
        string pivotFilename;
        string codeFilename;
        string codePostListFilename;
        string graphFilename;
        string compressGraphFilename;
        string clsgraphEntriesFilename;
    } basic;
    struct {
        int nCls;
        int bytePerVec;
        int nIter;
        int nThread;
        int samplePerCls;
    } buildRPQ;
    struct {
        int postListSize;
        int nIter;
        int degree;
        int nThread;
        int efConstruction;
    } buildPostList;
    struct {
        int degree;
        int efConstruction;
    } buildClsGraph;
    struct {
    } buildCompressClsGraph;
    struct {
        int queryBatchSize;
        int memoryLimit; //GB
        int K;
        int lookVec;
        int lookPost;
        int efSearchTop;
        int efSearchBottom;
    } query;
public:
    static const Config &getConfig(const string &configFilename) {
        static std::once_flag flag;
        static bool called = false;
        std::call_once(flag, [] {
            called = false;
        });
        if (called) {
            throw std::runtime_error("This function can only be called once");
        }
        assert(instance == nullptr);
        instance = new Config(configFilename);
        return *instance;
    }

    static const Config &getConfig() {
        assert(instance);
        return *instance;
    }

protected:
    static Config *instance;

    Config(const string &configFilename) {
        INIReader iniReader(configFilename);
        if (iniReader.ParseError() < 0) {
            std::cerr << "Can't load " << configFilename << std::endl;
            assert(false);
        }
        assert(iniReader.HasSection("basic"));
        assert(iniReader.HasSection("build_rpq"));
        assert(iniReader.HasSection("build_post_list"));
        assert(iniReader.HasSection("build_cls_graph"));
        assert(iniReader.HasSection("query"));
        string prefix = iniReader.Get("basic", "indexPrefix", "");
        assert(prefix.size() > 1);
        biindex::checkPathPrefix(prefix);
//        assert(iniReader.HasSection("build_compress_cls_graph"));
        basic = {
                iniReader.Get("basic", "baseFilename", ""),
                iniReader.Get("basic", "queryFilename", ""),
                iniReader.Get("basic", "groundtruthFilename", ""),
                prefix,
                getDistanceType(iniReader.Get("basic", "distType", "l2")),
                iniReader.Get("basic", "baseVecType", "float"),
                prefix + "_pivots_rpq.bin",
                prefix + "_pq_codes.bin",
                prefix + "_pq_codes_postlist.bin",
                prefix + "_graph.bin",
                prefix + "_cp_graph.bin",
                prefix + "_clsgraph_eps.bin"
        };
        buildRPQ = {
                (int32_t) iniReader.GetInteger("build_rpq", "nCls", 1000),
                (int32_t) iniReader.GetInteger("build_rpq", "bytePerVec", 32),
                (int32_t) iniReader.GetInteger("build_rpq", "nIter", 25),
                (int32_t) iniReader.GetInteger("build_rpq", "nThread", 16),
                (int32_t) iniReader.GetInteger("build_rpq", "samplePerCls", 1024)
        };
        buildPostList = {
                (int32_t) iniReader.GetInteger("build_post_list", "postListSize", 1000),
                (int32_t) iniReader.GetInteger("build_post_list", "nIter", 25),
                (int32_t) iniReader.GetInteger("build_post_list", "degree", 100),
                (int32_t) iniReader.GetInteger("build_post_list", "nThread", 16),
                (int32_t) iniReader.GetInteger("build_post_list", "efConstruction", 100)
        };
        buildClsGraph = {
                (int32_t) iniReader.GetInteger("build_cls_graph", "degree", 32),
                (int32_t) iniReader.GetInteger("build_cls_graph", "efConstruction", 100)
        };
        query = {
                (int32_t) iniReader.GetInteger("query", "queryBatchSize", 1000),
                (int32_t) iniReader.GetInteger("query", "memoryLimit", 10),
                (int32_t) iniReader.GetInteger("query", "K", 100),
                (int32_t) iniReader.GetInteger("query", "lookVec", 100),
                (int32_t) iniReader.GetInteger("query", "lookPost", 10),
                (int32_t) iniReader.GetInteger("query", "efSearchTop", 20),
                (int32_t) iniReader.GetInteger("query", "efSearchBottom", 100)
        };
        std::cout<<"====================configs======================"<<std::endl;
        for(auto &section:iniReader.Sections()){
            std::cout<<"Section "<<section<<": "<<std::endl;
            for(auto &name:iniReader.Keys(section)){
                std::cout<<"    "<<name<<" = "<<iniReader.Get(section,name,"")<<std::endl;
            }
        }
        std::cout<<"====================end configs=================="<<std::endl;
    }
};

#endif //BI_INDEX_CONFIG_H
