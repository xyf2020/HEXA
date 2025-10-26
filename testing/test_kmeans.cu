//
// Created by xuyifei on 25-5-11.
//
#include <numeric>
#include <iostream>
#include <cstring>
#include <cstdint>
#include <vector>
#include <limits>
#include <boost/program_options.hpp>
#include "kmeans.cuh"
#include "common_utils.h"
#include "distance_utils.h"
#include "cuda_utils.cuh"
#include "evaluator.h"

namespace po = boost::program_options;
using std::string, std::vector, std::pair;

void eval(unsigned dim, unsigned n, unsigned K, const float *centroids, const int *indices, const string &queryFilename,
          const string &gtFilename) {
    unsigned nq;
    unsigned look = int(0.1 * K);
    vector<float> query;
    {
        assert(queryFilename.ends_with("bin"));
        std::ifstream in(queryFilename, std::ios::binary);
        in.read((char *) &nq, 4);
        unsigned t;
        in.read((char *) &t, 4);
        assert(t == dim);
        query.resize(nq * dim);
        in.read((char *) query.data(), sizeof(float) * query.size());
    }
    vector<vector<unsigned>> node_of_cls(K);
    for (unsigned i = 0; i < n; ++i) {
        node_of_cls[indices[i]].emplace_back(i);
    }
    vector<vector<int>> ans(nq);
#pragma omp parallel for
    for (unsigned i = 0; i < nq; ++i) {
        const float *q = query.data() + i * dim;
        distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier querier(dim, q);
        vector<pair<float, unsigned>> cDist;
        for (unsigned j = 0; j < K; ++j) {
            cDist.emplace_back(querier(centroids + j * dim), j);
        }
        std::sort(cDist.begin(), cDist.end());
        cDist.resize(look);
        for (auto e: cDist) {
            ans[i].insert(ans[i].end(), node_of_cls[e.second].begin(), node_of_cls[e.second].end());
        }
    }
    RecallEvaluator evaluator(gtFilename);
    evaluator.evaluate(K, ans);
}

template<typename T>
void test(const string &filename, int k,const string &queryFilename, const string &gtFilename) {
    uint32_t n, dim;
    std::vector<T> data;
    biindex::readFullBinFile<T>(filename.c_str(), n, dim, data);
    assert(n > 0);
    assert(dim == dim);
    std::vector<float> fdata((size_t) n * dim);
    biindex::typeTransfer(fdata.data(), data.data(), (size_t) n * dim);
    data.clear();
    {
        cublasLtHandle_t handler;
        CHECK_CUBLAS_STATUS(cublasLtCreate(&handler));
        std::cout << "start to test kmeans" << std::endl;
        auto start = std::chrono::high_resolution_clock::now();
        Kmeans kmeans(n, dim, k, fdata.data(), handler, 0);
        double prevD = std::numeric_limits<double>::max();
        for (int i = 0; i < 30; i += 2) {
            auto d = kmeans.iterate(2);
            std::cout << "iter: " << i << "distance: " << d << std::endl;
            assert(d <= prevD);
            prevD = d;
        }
        std::vector<int> indices(n), clsSize(k);
        std::vector<float> distance(n);
        std::vector<float> centroids(k * dim);
        kmeans.getAssign(indices.data(), distance.data(), clsSize.data());
        kmeans.getCentroids(centroids.data());
        std::for_each(indices.begin(), indices.end(), [&](int &x) {
            assert(x >= 0);
            assert(x < k);
        });
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<float> duration = end - start;
        std::cout << "time of kmeans: " << duration.count() << "s" << std::endl;
        int m = std::accumulate(clsSize.begin(), clsSize.end(), 0);
        assert(m == n);
        int minSize = *std::min_element(clsSize.begin(), clsSize.end());
        int maxSize = *std::max_element(clsSize.begin(), clsSize.end());
        float mean = (float) n / k;
        float var = 0.0;
        for (auto x: clsSize) {
            var += std::pow(x - mean, 2);
        }
        var /= (clsSize.size() - 1);
        assert(minSize > 0);
        std::cout << "min cls: " << minSize << " max cls: " << maxSize << " mean: " << mean << " std: "
                  << std::sqrt(var)
                  << std::endl;
        CHECK_CUBLAS_STATUS(cublasLtDestroy(handler));
//        eval(dim,n,k,centroids.data(),indices.data(),queryFilename, gtFilename);
    }
    {
        std::cout << "start to test fast kmeans" << std::endl;
        auto start = std::chrono::high_resolution_clock::now();
        FastKmeans fastKmeans(n, dim, k, fdata.data(), 0,0);
        double prevD = std::numeric_limits<double>::max();
        for (int i = 0; i < 30; i += 2) {
            auto d = fastKmeans.iterate(2);
            std::cout << "iter: " << i << "distance: " << d << std::endl;
            assert(d <= prevD);
            prevD = d;
        }
        std::vector<int> indices(n), clsSize(k);
        std::vector<float> distance(n);
        std::vector<float> centroids(k * dim);
        fastKmeans.getAssign(indices.data(), distance.data(), clsSize.data());
        fastKmeans.getCentroids(centroids.data());
        std::for_each(indices.begin(), indices.end(), [&](int &x) {
            assert(x >= 0);
            assert(x < k);
        });
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<float> duration = end - start;
        std::cout << "time of fast kmeans: " << duration.count() << "s" << std::endl;
        vector<int> indicesTwo(n*2);
        vector<float> distanceTwo(n*2);
        fastKmeans.getAssignTwo(indicesTwo.data(),distanceTwo.data());
//#pragma omp parallel for
        for(unsigned i=0;i<n/100;++i){
            distance_utils::QueryDistanceComputer<float,float,DistanceType::l2>::Querier querier(dim,fdata.data()+i*dim);
            auto firstIdx=indicesTwo[2*i];
            auto secondIdx=indicesTwo[2*i+1];
            if(!(firstIdx>=0 && secondIdx>=0 && firstIdx<k && secondIdx<k && firstIdx!=secondIdx)){
                std::cout<<i<<": Err,wrong idx range: "<<firstIdx<<", "<<secondIdx<<", "<<distanceTwo[2*i]<<", "<<distanceTwo[2*i+1]<<std::endl;
                throw std::runtime_error("wrong idx range");
            }
            vector<pair<float,int>> tmp;
            for(unsigned j=0;j<k;++j){
                tmp.emplace_back(querier(centroids.data()+j*dim),j);
            }
            std::sort(tmp.begin(), tmp.end());
            if(tmp[0].second!=firstIdx){
                auto gtDist=tmp[0].first;
                auto gtIdx=tmp[0].second;
                auto predDist=  querier(centroids.data()+firstIdx*dim);
                if(abs(gtDist-predDist) > gtDist*1e-3) {
                    std::cout <<i<< ": wrong first value, pred: " << secondIdx << ", " << distanceTwo[2 * i]
                              << ", actual: " << tmp[0].second << ", " << tmp[0].first << std::endl;
                    throw std::runtime_error("wrong second value");
                }
            }
            if(tmp[1].second!=secondIdx){
                auto gtDist=tmp[1].first;
                auto gtIdx=tmp[1].second;
                auto predDist=  querier(centroids.data()+secondIdx*dim);
                if(abs(gtDist-predDist) > gtDist*1e-3) {
                    std::cout <<i<< ": wrong second value, pred: " << secondIdx << ", " << distanceTwo[2 * i + 1]
                              << ", actual: " << tmp[1].second << ", " << tmp[1].first << std::endl;
                    throw std::runtime_error("wrong second value");
                }
            }
        }
        std::cout<<"test assignTwo pass"<<std::endl;
        int m = std::accumulate(clsSize.begin(), clsSize.end(), 0);
        assert(m == n);
        int minSize = *std::min_element(clsSize.begin(), clsSize.end());
        int maxSize = *std::max_element(clsSize.begin(), clsSize.end());
        float mean = (float) n / k;
        float var = 0.0;
        for (auto x: clsSize) {
            var += std::pow(x - mean, 2);
        }
        var /= (clsSize.size() - 1);
        assert(minSize > 0);
        std::cout << "min cls: " << minSize << " max cls: " << maxSize << " mean: " << mean << " std: "
                  << std::sqrt(var)
                  << std::endl;
        eval(dim,n,k,centroids.data(),indices.data(),queryFilename, gtFilename);
    }
}

int main(int argc, char *argv[]) {
    string filename,queryFilename,gtFilename;
    int k;
    string vecTypeStr;
    try {
        po::options_description desc("Required options");
        desc.add_options()
                ("help,h", "显示帮助信息")
                ("base,b", po::value<std::string>()->required(), "vector filename")
                ("g,g",po::value<string>(),"gtFilename")
                ("q,q",po::value<string>(),"queryFilename")
                ("vector_type", po::value<std::string>(), "data type of vector, (int8, uint8, float)")
                ("k,k", po::value<int>(), "number of clusters");
        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help")) {
            std::cout << desc << "\n";
            return 1;
        }
        po::notify(vm);
        vecTypeStr = vm["vector_type"].as<string>();
        filename = vm["base"].as<string>();
        queryFilename=vm["q"].as<string>();
        gtFilename=vm["g"].as<string>();
        k = vm["k"].as<int>();
        std::transform(vecTypeStr.begin(), vecTypeStr.end(), vecTypeStr.begin(), ::tolower);
    } catch (std::exception &e) {
        std::cerr << "Error" << e.what() << std::endl;
        return 1;
    }
#define VECTOR_TYPE_FUNC(Name, Type) \
       if(vecTypeStr == Name){                     \
            test<Type>(filename,k,queryFilename,gtFilename);                                         \
       }else

#include "definition_list.h"
#undef VECTOR_TYPE_FUNC
    {
        std::cerr << "Error parameter: vector_type" << std::endl;
        std::terminate();
    }
    return 0;
}
/*
 * old record:
 * 3: iter: 18distance: 6.30918e+10
 * 3: time of kmeans: 3.41174s
 * 3: min cls: 3895 max cls: 18295 mean: 10000 std: 2736.11
 * */