//
// Created by xuyifei on 25-5-20.
//

#ifndef BI_INDEX_EVALUATOR_H
#define BI_INDEX_EVALUATOR_H
#include <cassert>
#include <vector>
#include <string>
#include<fstream>
#include <numeric>
#include <chrono>
#include <unordered_set>
#include <omp.h>
#include <cmath>
#include <type_traits>

using std::string, std::vector;

class Timer {
public:
    // 开始计时
    void start() {
        start_time = std::chrono::high_resolution_clock::now();
        running = true;
    }

    // 停止计时
    void stop() {
        end_time = std::chrono::high_resolution_clock::now();
        running = false;
    }

    // 获取经过的时间（纳秒）
    long long elapsed_nanoseconds() const {
        auto end = running ? std::chrono::high_resolution_clock::now() : end_time;
        return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start_time).count();
    }

    // 获取经过的时间（微秒）
    long long elapsed_microseconds() const {
        auto end = running ? std::chrono::high_resolution_clock::now() : end_time;
        return std::chrono::duration_cast<std::chrono::microseconds>(end - start_time).count();
    }

    // 获取经过的时间（毫秒）
    long long elapsed_milliseconds() const {
        auto end = running ? std::chrono::high_resolution_clock::now() : end_time;
        return std::chrono::duration_cast<std::chrono::milliseconds>(end - start_time).count();
    }

    // 获取经过的时间（秒）
    double elapsed_seconds() const {
        auto end = running ? std::chrono::high_resolution_clock::now() : end_time;
        return std::chrono::duration<double>(end - start_time).count();
    }

    // 格式化输出时间
    std::string formatted_time() const {
        double seconds = elapsed_seconds();

        if (seconds < 1e-6) {
            return std::to_string(seconds * 1e9) + " ns";
        } else if (seconds < 1e-3) {
            return std::to_string(seconds * 1e6) + " μs";
        } else if (seconds < 1.0) {
            return std::to_string(seconds * 1e3) + " ms";
        } else {
            return std::to_string(seconds) + " s";
        }
    }

    // 自动作用域计时器
    class ScopedTimer {
    public:
        ScopedTimer(const std::string &name, Timer &timer)
                : name(name), timer(timer) {
            timer.start();
        }

        ~ScopedTimer() {
            timer.stop();
            std::cout << name << " took " << timer.formatted_time() << std::endl;
        }

    private:
        std::string name;
        Timer &timer;
    };

private:
    std::chrono::time_point <std::chrono::high_resolution_clock> start_time;
    std::chrono::time_point <std::chrono::high_resolution_clock> end_time;
    bool running = false;
};

class RecallEvaluatorInterface {
public:
    virtual double evaluate(int k, const std::vector <std::vector<int>> &ans, int nThreads = omp_get_max_threads(),
                    std::vector<float> *detailRecall = nullptr,bool verbose=true) = 0;
};

class RecallEvaluator : public RecallEvaluatorInterface {
public:
    RecallEvaluator(const string &gtFilename) {
        if (!gtFilename.ends_with("bin")) {
            throw std::runtime_error("wrong gt file format");
        }
        std::ifstream in(gtFilename, std::ios::binary);
        in.read((char *) &nq, 4);
        in.read((char *) &maxK, 4);
        data.resize(nq * maxK);
        auto g1 = in.tellg();
        in.read((char *) data.data(), nq * maxK * sizeof(int));
        auto g2 = in.tellg();
    }

//    detailRecall表示每个query的recall
    double evaluate(int k, const std::vector <std::vector<int>> &ans, int nThreads = omp_get_max_threads(),
                    std::vector<float> *detailRecall = nullptr,bool verbose=true) {
        assert(ans.size() <= nq);
        assert(k <= maxK);
        hits.resize(nq);
        int t = std::min(nq, (int) ans.size());
#pragma omp parallel for num_threads(nThreads)
        for (int i = 0; i < t; ++i) {
            hits[i] = getHit(k, data.data() + i * maxK, ans[i]);
        }
        if (detailRecall) {
            detailRecall->clear();
            detailRecall->reserve(t);
            for (int i = 0; i < t; ++i) {
                detailRecall->emplace_back((float) hits[i] / k);
            }
        }
        int totalHit = std::accumulate(hits.data(), hits.data() + t, 0);
        double avgRecall = (double) totalHit / (t * k);
        std::sort(hits.data(), hits.data() + t, std::greater<int>());
        float p50 = (float) hits[t / 2] / k;
        float p90 = (float) hits[int(t * 0.9)] / k;
        float p95 = (float) hits[int(t * 0.95)] / k;
        float p99 = (float) hits[int(t * 0.99)] / k;
        if(verbose) {
            std::cout << "===== ANN Recall Evaluation =====" << std::endl;
            std::cout << "Queries: " << t << ", Top-K: " << k << std::endl;
            std::cout << "Average Recall: " << avgRecall << std::endl;
            std::cout << "50th Percentile: " << p50 << std::endl;
            std::cout << "90th Percentile: " << p90 << std::endl;
            std::cout << "95th Percentile: " << p95 << std::endl;
            std::cout << "99th Percentile: " << p99 << std::endl;
            std::cout << "===============================" << std::endl;
        }else{
            std::cout<<"recall@"<<k<<" = "<<avgRecall<<std::endl;
        }
        return avgRecall;
    }

    // 按照每个K，每个groundtruth point是否被召回进行细致分析
//    返回值 vector<vector<unsigned>> hits, miss. 外层分别表示对于每个k，内层表示每个groundtruth points。 注意相同的元素可能出现多次
    double evaluateByGroundTruth(int k, const std::vector <std::vector<int>> &ans,
                                 std::vector <std::vector<unsigned>> &hits_gt,
                                 std::vector <std::vector<unsigned>> &miss_gt) {
        hits_gt.clear();
        miss_gt.clear();
        hits_gt.resize(k);
        miss_gt.resize(k);
        vector <std::unordered_set<unsigned>> ans_set;
        ans_set.resize(ans.size());
#pragma omp parallel for
        for (unsigned i = 0; i < ans.size(); ++i) {
            ans_set[i].insert(ans[i].begin(), ans[i].end());
        }
#pragma omp parallel for
        for (unsigned i = 0; i < k; ++i) {
            for (unsigned j = 0; j < ans.size(); ++j) {
                unsigned g = data[j * maxK + i];
                if (ans_set[j].contains(g)) {
                    hits_gt[i].push_back(g);
                } else {
                    miss_gt[i].push_back(g);
                }
            }
        }
        // 下面计算总recall
        unsigned total_hit = 0;
        unsigned total_miss = 0;
#pragma omp parallel sections
        {
#pragma omp section
            {
                for (const auto &x: hits_gt) {
                    total_hit += x.size();
                }
            }
#pragma omp section
            {
                for (const auto &x: miss_gt) {
                    total_miss += x.size();
                }
            }
        };
        return ((double) total_hit) / (total_hit + total_miss);
    }

private:
    int nq;
    int maxK;
    std::vector<int> data;
    std::vector<int> hits;

    static int getHit(int k, const int *gt, const std::vector<int> &ann_results) {
        std::unordered_set<int> ansSet(ann_results.begin(), ann_results.end());
        int hit = 0;
        for (int i = 0; i < k; ++i) {
            if (ansSet.contains(gt[i])) {
                hit++;
            }
        }
        return hit;
    }
};
template<typename res_t>
class RecallDistEvaluator:public RecallEvaluatorInterface{
public:
    RecallDistEvaluator(const string &gtFilename){
        std::ifstream in(gtFilename,std::ios::binary);
        in.read((char *)&nq, sizeof(unsigned));
        in.read((char *)&maxK, sizeof(unsigned));
        gts.resize(nq * maxK);
        in.read((char *)gts.data(), nq * maxK * sizeof(int));
        gtDist.resize(nq * maxK);
        in.read((char *)gtDist.data(), nq * maxK * sizeof(res_t));
        if(in.fail() || in.eof()){
            std::cerr<<"read nq failed"<<std::endl;
            exit(1);
        }
    }
    static inline bool eqDist(res_t a, res_t b) {
        if constexpr (std::is_floating_point_v<res_t>) {
            return std::fabs(static_cast<double>(a) - static_cast<double>(b)) <= 1e-8;
        } else {
            return a == b;
        }
    }
    double evaluate(int k,const std::vector<std::vector<int>>& ans, int nThreads=omp_get_max_threads(),std::vector<float> *detailRecall = nullptr,bool verbose=true){
        if(detailRecall){
            std::cerr<<"detailRecall not supported"<<std::endl;
            exit(1);
        }
        if(k>maxK){
            std::cerr<<"k>maxK"<<std::endl;
            exit(1);
        }
        std::vector<unsigned> hit(std::min<unsigned>(nq,ans.size()),0);
        #pragma  omp parallel for num_threads(nThreads)
        for(unsigned i=0;i<hit.size();++i){
            unsigned h=0;
            if(k<maxK && eqDist(gtDist[i*maxK+k-1], gtDist[i*maxK+k])){
                unsigned pvt=k-1;
                while(pvt>0 && eqDist(gtDist[i*maxK+pvt-1], gtDist[i*maxK+pvt])){
                    pvt--;
                }
                for(unsigned j=0;j<pvt;++j){
                    auto g=gts[i*maxK+j];
                    for(unsigned t=0;t<std::min<int>(k,ans[i].size());++t){
                        if(ans[i][t]==g){
                            h++;
                            break;
                        }
                    }
                }
                unsigned ed=k;
                while(ed<maxK && eqDist(gtDist[i*maxK+ed-1], gtDist[i*maxK+ed])){
                    ed++;
                }
                unsigned h1=0;
                for(unsigned j=pvt;j<ed;++j){
                    auto g=gts[i*maxK+j];
                    for(unsigned t=0;t<std::min<int>(k,ans[i].size());++t){
                        if(ans[i][t]==g){
                            h1++;
                            break;
                        }
                    }
                }
                h1=std::min(h1,(unsigned)k-pvt);
                h+=h1;
            }else{
                for(unsigned j=0;j<k;++j){
                    auto g=gts[i*maxK+j];
                    for(unsigned t=0;t<std::min<int>(k,ans[i].size());++t){
                        if(ans[i][t]==g){
                            h++;
                            break;
                        }
                    }
                }
            }
            hit[i]=h;
        }
        
        size_t t = hit.size();
        int totalHit = std::accumulate(hit.begin(), hit.end(), 0);
        double avgRecall = t ? (double) totalHit / (t * k) : 0.0;
        std::sort(hit.begin(), hit.end(), std::greater<unsigned>());
        float p50 = t ? (float) hit[t / 2] / k : 0.0f;
        size_t idx90 = t ? std::min(static_cast<size_t>(t * 0.9), t - 1) : 0;
        size_t idx95 = t ? std::min(static_cast<size_t>(t * 0.95), t - 1) : 0;
        size_t idx99 = t ? std::min(static_cast<size_t>(t * 0.99), t - 1) : 0;
        float p90 = t ? (float) hit[idx90] / k : 0.0f;
        float p95 = t ? (float) hit[idx95] / k : 0.0f;
        float p99 = t ? (float) hit[idx99] / k : 0.0f;
        if(verbose) {
            std::cout << "===== ANN Recall Evaluation =====" << std::endl;
            std::cout << "Queries: " << t << ", Top-K: " << k  << ", Average Recall: " << avgRecall << std::endl;
            std::cout << "50th Percentile: " << p50 << std::endl;
            std::cout << "90th Percentile: " << p90 << std::endl;
            std::cout << "95th Percentile: " << p95 << std::endl;
            std::cout << "99th Percentile: " << p99 << std::endl;
            std::cout << "===============================" << std::endl;
        }else{
            std::cout<<"recall@"<<k<<" = "<<avgRecall<<std::endl;
        }
        return avgRecall;
    }
protected:
    unsigned nq;
    unsigned maxK;
    std::vector<int> gts;
    std::vector<res_t> gtDist;
};

namespace distributionAnalysis_ns {
    template<typename T>
    void uniform(size_t n, const T *data, size_t nGap) {
        auto t = std::minmax_element(data, data + n);
        std::cout << "minval: " << *(t.first) << ", maxval: " << *(t.second) << std::endl;
        double meanVal = std::accumulate(data, data + n, 0.0) / n;
        std::cout << "meanVal: " << meanVal << std::endl;
        double minVal = static_cast<double>(*(t.first));
        double maxVal = static_cast<double>(*(t.second));
        if constexpr(std::is_integral_v < T > )
        {
            nGap = std::min(nGap, (size_t) maxVal - (size_t) minVal + 1);
        } else if constexpr(std::is_floating_point_v < T > )
        {

        } else {
            assert(false && "data type not supported");
        }
        double gap = (maxVal - minVal + 1) / nGap;
        std::vector <size_t> cnt(nGap, 0);
        for (size_t i = 0; i < n; ++i) {
            double t = static_cast<double>(data[i]);
            size_t idx = (size_t)((t - minVal) / gap);
            cnt[idx]++;
        }
        for (size_t i = 0; i < nGap; ++i) {
            std::cout << "[" << minVal + i * gap << ", " << minVal + i * gap + gap << "]: " << cnt[i] << std::endl;
        }
    }

}

#endif //BI_INDEX_EVALUATOR_H
