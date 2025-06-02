//
// Created by xuyifei on 25-5-20.
//

#ifndef BI_INDEX_EVALUATOR_H
#define BI_INDEX_EVALUATOR_H
#include <string>
#include<fstream>
#include <numeric>
#include <chrono>
#include <unordered_set>

using std::string;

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
    std::chrono::time_point<std::chrono::high_resolution_clock> start_time;
    std::chrono::time_point<std::chrono::high_resolution_clock> end_time;
    bool running = false;
};

class RecallEvaluator {
public:
    RecallEvaluator(const string &gtFilename) {
        std::ifstream in(gtFilename, std::ios::binary);
        in.read((char *) &nq, 4);
        in.read((char *) &maxK, 4);
        data.resize(nq * maxK);
        auto g1 = in.tellg();
        in.read((char *) data.data(), nq * maxK * sizeof(int));
        auto g2 = in.tellg();
    }

    void evaluate(int k, const std::vector<std::vector<int>> &ans, int nThreads=32) {
        assert(ans.size() <= nq);
        assert(k <= maxK);
        hits.resize(nq);
        int t = std::min(nq,(int)ans.size());
#pragma omp parallel for num_threads(nThreads)
        for (int i = 0; i < t; ++i) {
            hits[i] = getHit(k, data.data() + i * maxK, ans[i]);
        }
        int totalHit = std::accumulate(hits.data(), hits.data()+t, 0);
        double avgRecall = (double) totalHit / (t * k);
        std::sort(hits.data(), hits.data()+t, std::greater<int>());
        float p50 = (float) hits[t / 2] / k;
        float p90 = (float) hits[int(t * 0.9)] / k;
        float p95 = (float) hits[int(t * 0.95)] / k;
        float p99 = (float) hits[int(t * 0.99)] / k;
        std::cout << "===== ANN Recall Evaluation =====" << std::endl;
        std::cout << "Queries: " << t << ", Top-K: " << k << std::endl;
        std::cout << "Average Recall: " << avgRecall << std::endl;
        std::cout << "50th Percentile: " << p50 << std::endl;
        std::cout << "90th Percentile: " << p90 << std::endl;
        std::cout << "95th Percentile: " << p95 << std::endl;
        std::cout << "99th Percentile: " << p99 << std::endl;
        std::cout << "===============================" << std::endl;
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

#endif //BI_INDEX_EVALUATOR_H
