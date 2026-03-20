//
// Created by xuyifei on 25-7-11.
//
#include <iostream>
#include <vector>
#include <queue>
#include <sstream>
#include <iomanip>
#include <cmath>
#include <string>
#include <cassert>
#include <Python.h>
#include <omp.h>
#include <matplotlibcpp.h>
#include "evaluator.h"
#include "graph_searcher.h"
#include "common_utils.h"
#include "file_vector_reader.h"

using std::pair, std::vector, std::string;
namespace plt = matplotlibcpp;

template<typename vec_t, typename res_t, typename Func>
requires std::invocable<Func, const vec_t *, const vec_t *, int> &&
         std::same_as<std::invoke_result_t<Func, const vec_t *, const vec_t *, int>, res_t>
static void
beamSearchWithCount(int efSearch, int K, int m, int n, int dim, vector<pair<res_t, int>> *entries,
                    const vector<int> &adj,
                    std::priority_queue<pair<res_t, int>> &res, VisitedTable &visitedTable, const vec_t *query,
                    const vec_t *vecs, Func distFunc, vector<float> &distComputeCount, vector<float> &bestDistCount,
                    vector<float> &worstDistCount, vector<float> &centerDistCount, vector<int> &computePerCenter) {
    // 这三个向量的元素个数都等于距离计算次数
    static_assert(is_priority_queue<std::remove_cvref_t<decltype(res)>>::value, "Must be a std::priority_queue!");
    assert(efSearch < n);
    assert(efSearch >= K);
    assert(visitedTable.getN() >= n);
    visitedTable.reset();
    std::priority_queue<pair<res_t, int>, vector<pair<res_t, int>>, std::greater<pair<res_t, int>>> work; // 小顶堆
    std::priority_queue<pair<res_t, int>> candidates,cddK;// 大顶堆
    distComputeCount.clear();
    bestDistCount.clear();
    worstDistCount.clear();
    centerDistCount.clear();
    float best = std::numeric_limits<float>::max();
    if (!entries || entries->size() <= efSearch) {
        if (entries) {
            for (const auto &u: *entries) {
                work.emplace(u);
                candidates.emplace(u);
                PRIORITY_QUEUE_MAINTAIN_TOP_K(cddK, u, K);
                visitedTable.set(u.second);
                best = std::min(best, u.first);
            }
        }
        for (int i = 0; work.size() < efSearch && i < n; ++i) {
            if (!visitedTable.isSet(i)) {
                visitedTable.set(i);
                auto u = pair<res_t, int>(distFunc(query, vecs + (size_t) i * dim, dim), i);
                work.emplace(u);
                candidates.emplace(u);
                PRIORITY_QUEUE_MAINTAIN_TOP_K(cddK, u, K);
                best = std::min(best, u.first);
            }
        }
    } else {
        std::sort(entries->begin(), entries->end());
        for (int i = 0; i < efSearch; ++i) {
            const auto &u = entries->at(i);
            work.emplace(u);
            candidates.emplace(u);
            PRIORITY_QUEUE_MAINTAIN_TOP_K(cddK, u, K);
            visitedTable.set(u.second);
            best = std::min(best, u.first);
        }
    }
    bestDistCount.emplace_back(best);
    worstDistCount.emplace_back(cddK.top().first);
    while (!work.empty()) {
        auto u = work.top();
        if (u.first > candidates.top().first) {
            break;
        }
        work.pop();
        const int *nb = adj.data() + (size_t) m * u.second;
        int c = 0;
        for (int i = 0; i < m; ++i) {
            int v = nb[i];
            if (v < 0) { break; }
            auto pv = vecs + (size_t) v * dim;
            __builtin_prefetch(pv, 0, 0);
            if (!visitedTable.isSet(v)) {
                visitedTable.set(v);
                ++c;
                auto dist = distFunc(query, pv, dim);
                distComputeCount.emplace_back(dist);
                if (dist < candidates.top().first) {
//                        if (candidates.size() > efSearch) {
                    candidates.pop();
//                        }
                    candidates.emplace(dist, v);
                    work.emplace(dist, v);
                    best = std::min(best, dist);
                    auto tmp_e = std::make_pair(dist, v);
                    PRIORITY_QUEUE_MAINTAIN_TOP_K(cddK, tmp_e, K);
                }
                bestDistCount.emplace_back(best);
                worstDistCount.emplace_back(cddK.top().first);
            }
        }
        if (c) {
            centerDistCount.emplace_back(u.first);
            computePerCenter.emplace_back(c);
        }
    }
    while (candidates.size() > K) {
        candidates.pop();
    }
    if (res.empty()) {
        std::swap(res, candidates);
        CLEAR_PRIORITY_QUEUE(candidates);
    } else {
        PRIORITY_QUEUE_REVERSED_TRAVERSE_AND_DELETE(candidates, u, {
            PRIORITY_QUEUE_MAINTAIN_TOP_K(res, u, K);
        });
    }
}

std::pair<int, int> findClosestFactors(int n) {
    int a = 1, b = n; // Initialize with the trivial factor pair (1, n)
    int min_diff = b - a;

    // Iterate from 1 up to sqrt(n)
    for (int i = 1; i <= std::sqrt(n); ++i) {
        if (n % i == 0) { // If i is a factor
            int current_a = i;
            int current_b = n / i;
            int current_diff = current_b - current_a;

            if (current_diff < min_diff) {
                a = current_a;
                b = current_b;
                min_diff = current_diff;
            }
        }
    }
    assert(a * b == n);
    return {a, b};
}

void eval(int n, int m, const vector<int> &adj, const float *data) {
    string queryFilename = "/home/xuyifei/ann_data/sift1m/sift1m_query.fbin";
    string gtFilename = "/home/xuyifei/ann_data/sift1m/sift1m_groundtruth.ibin";
    int dim;
    int nq;
    vector<float> queryVecs;
    {
        std::ifstream queryIn(queryFilename, std::ios::binary);
        queryIn.read((char *) &nq, 4);
        queryIn.read((char *) &dim, 4);
        queryVecs.resize(nq * dim);
        queryIn.read((char *) queryVecs.data(), (size_t) nq * dim * sizeof(float));
    }
    std::function<float(const float *, const float *, int)> l2 = [](const float *px, const float *py,
                                                                    int dim) -> float {
        float res = 0;
        for (int i = 0; i < dim; ++i) {
            float t = px[i] - py[i];
            res += t * t;
        }
        return res;
    };
    VisitedTablePoolNUM visitedTablePoolNum(omp_get_max_threads(), n);
    vector<vector<int>> ans(nq);
#pragma omp parallel for proc_bind(spread)
    for (int iq = 0; iq < nq; ++iq) {
        auto visitedTable = visitedTablePoolNum.getWrapperNoWait();
        std::priority_queue<pair<float, int>> res;
        GraphSearcher::beamSearch<float, float, std::function<float(const float *, const float *, int)>>(30, 10, m, n,
                                                                                                         dim, nullptr,
                                                                                                         adj, res,
                                                                                                         visitedTable,
                                                                                                         queryVecs.data() +
                                                                                                         iq * dim,
                                                                                                         data, l2);
        auto &a = ans[iq];
        a.reserve(res.size());
        PRIORITY_QUEUE_TRAVERSE_AND_DELETE(res, ele, { a.emplace_back(ele.second); });
    }
    RecallEvaluator evaluator(gtFilename);
    vector<float> detailRecall;
    evaluator.evaluate(10, ans, omp_get_max_threads(), &detailRecall);
    vector<pair<int, float>> tmp;
    for (int i = 0; i < detailRecall.size(); ++i) {
        tmp.emplace_back(i, detailRecall[i]);
    }
    std::sort(tmp.begin(), tmp.end(), [](const auto &x, const auto &y) {
        return x.second > y.second;
    }); // 按照recall 降序排列
    int nPic = 10;
    int gap = nq / nPic;
    nPic = 0;
    for (int iq = 0; iq < nq; iq += gap) { ++nPic; }
    const auto [nRow, nCol] = findClosestFactors(nPic);
    plt::backend("Agg");
    for (int id = 0; id < nq; id += gap) {
        int iq=tmp[id].first;
        plt::figure();
        plt::figure_size(490, 360);
        vector<float> distComputeCount;
        vector<float> bestDistCount;
        vector<float> worstDistCount;
        vector<float> centerDistCount;
        vector<int> computePerCenter;
        auto visitedTable = visitedTablePoolNum.getWrapperNoWait();
        std::priority_queue<pair<float, int>> res;
        beamSearchWithCount<float, float, std::function<float(const float *, const float *, int)>>(30, 10, m, n,
                                                                                                   dim, nullptr,
                                                                                                   adj, res,
                                                                                                   visitedTable,
                                                                                                   queryVecs.data() +
                                                                                                   iq * dim,
                                                                                                   data, l2,
                                                                                                   distComputeCount,
                                                                                                   bestDistCount,
                                                                                                   worstDistCount,
                                                                                                   centerDistCount,
                                                                                                   computePerCenter);
        vector<int> x;
        x.resize(bestDistCount.size());
        std::iota(x.begin(), x.end(), 0);
//        plt::title(std::to_string(iq) + " recall: " + std::to_string(detailRecall[iq]));
        vector<float> bestDistCount_div = bestDistCount;
        for (auto &v: bestDistCount_div) v /= 100000.0f;
        vector<float> worstDistCount_div = worstDistCount;
        for (auto &v: worstDistCount_div) v /= 100000.0f;
        size_t sep_idx = 0;
        for (size_t i = 1; i < bestDistCount_div.size(); ++i) {
            if (bestDistCount_div[i] < bestDistCount_div[sep_idx]) sep_idx = i;
        }
        plt::named_plot("1-NN", x, bestDistCount_div);
        plt::named_plot("10-NN", x, worstDistCount_div);
        x.erase(x.begin());
        vector<int> x_scatter = x;
        int c = 0;
        x.clear();
        for (int i = 0; i < computePerCenter.size(); ++i) {
            c += computePerCenter[i];
            x.emplace_back(c);
        }
        vector<int> x1;
        vector<float> y1;
        vector<float> centerDistCount_div = centerDistCount;
        for (auto &v: centerDistCount_div) v /= 100000.0f;
        x1.emplace_back(x.front());
        y1.emplace_back(centerDistCount_div.front());
        for(int i=1;i<computePerCenter.size();++i){
            x1.emplace_back(x[i]-1);
            x1.emplace_back(x[i]);
            y1.emplace_back(centerDistCount_div[i-1]);
            y1.emplace_back(centerDistCount_div[i]);
        }
        plt::named_plot("Exploring node", x1,y1);
        vector<float> distComputeCount_div = distComputeCount;
        for (auto &v: distComputeCount_div) v /= 100000.0f;
        plt::scatter(x_scatter, distComputeCount_div, 2, {{"color","cyan"},{"label","Visiting node"}});
        float ymax = 0.0f;
        float ymin = 1e9f;
        for (auto v: bestDistCount_div) {ymax = std::max(ymax, v);ymin=std::min(ymin,v);}
        for (auto v: worstDistCount_div) {ymax = std::max(ymax, v);ymin=std::min(ymin,v);}
        for (auto v: y1) {ymax = std::max(ymax, v);ymin=std::min(ymin,v);}
        for (auto v: distComputeCount_div) {ymax = std::max(ymax, v);ymin=std::min(ymin,v);}
        vector<float> vx = {(float)sep_idx+64, (float)sep_idx+64};
        vector<float> vy = {ymin * 0.8f, ymax};
        plt::plot(vx, vy, {{"color","orange"},{"linestyle","--"},{"label","Seperator of two phases"}});

        plt::xlabel("Step", {{"fontsize", "12"}});
        plt::ylabel("$\\mathrm{Distance}(10^5)$", {{"fontsize", "13"}});
        plt::legend({{"fontsize", "13"}});
        plt::tick_params({{"labelsize", "13"}});
        plt::ylim(ymin * 0.8f, ymax * 1.05f);
        double y_start = std::ceil(static_cast<double>(ymin) * 2.0) / 2.0;
        double y_end = std::ceil(static_cast<double>(ymax-0.5) * 2.0) / 2.0;
        vector<double> y_ticks;
        vector<string> y_labels;
        for (double v = y_start; v <= y_end + 1e-9; v += 0.5) {
            y_ticks.push_back(v);
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(1) << v;
            y_labels.emplace_back(oss.str());
        }
        plt::yticks(y_ticks, y_labels);
        plt::tight_layout();
        plt::subplots_adjust(std::map<std::string, double>{{"left", 0.16}, {"right", 0.99}, {"top", 0.99}, {"bottom", 0.14}});
        plt::save("/home/xuyifei/projects/bi_index/test_data/images/" + std::to_string(id / gap) + ".png", 300);
    }
}

int main() {
    string baseFilename = "/home/xuyifei/ann_data/sift1m/base.fbin";
    string tmpFilename = "/home/xuyifei/projects/bi_index/test_data/tmp_graph_sift1m.bin";
//    string tmpFilename = "/home/xuyifei/ann_data/sift1m/sift1m_K32_graph.ivecs";
    int dim, n;
    FileVectorReader<float> reader(baseFilename);
    dim = reader.getDim();
    n = reader.getN();
    vector<float> data((size_t) n * dim);
    {
        std::ifstream in(baseFilename, std::ios::binary);
        in.seekg(8, in.beg);
        in.read((char *) data.data(), (size_t) n * dim * sizeof(float));
        assert(in.gcount() == (size_t) n * dim * sizeof(float));
    }
    vector<int> value;
    vector<uint32_t> offset;
    int m=0;
    offset.reserve(n + 1);
    if(tmpFilename.ends_with(".bin")){
        std::ifstream in(tmpFilename, std::ios::binary);
        offset.resize(n + 1);
        in.read((char *) offset.data(), sizeof(uint32_t) * (n + 1));
        assert(in.gcount() == sizeof(uint32_t) * (n + 1));
        value.resize(offset.back());
        in.read((char *) value.data(), sizeof(int) * value.size());
        assert(in.gcount() == sizeof(int) * value.size());
    }else if(tmpFilename.ends_with(".ivecs")){
        std::ifstream in(tmpFilename, std::ios::binary);
        in.read((char*)&m,4);
        in.seekg(0,std::ifstream::beg);
        value.resize(n*m);
        offset[0]=0;
        for(int i=0;i<n;++i){
            offset[i+1]=offset[i]+m;
            in.seekg(4,in.cur);
            in.read((char*)(value.data()+i*m),4*m);
        }
    }
    for(int i=0;i<n;++i){
        m=std::max(m,(int)(offset[i+1]-offset[i]));
    }
    std::cout<<"out degree: "<<m<<std::endl;
    std::cout << "#edges: " << value.size() << std::endl;
    std::cout << "total size: " << value.size() * sizeof(int) + offset.size() * sizeof(uint32_t) << std::endl;
    vector<int> adj((size_t) n * m, -1);
    vector<int> outDegree(n, 0);
#pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        memcpy(adj.data() + (size_t) i * m, value.data() + offset[i], sizeof(int) * (offset[i + 1] - offset[i]));
        outDegree[i] = offset[i + 1] - offset[i];
    }
    std::cout << "start eval" << std::endl;
    eval(n, m, adj, data.data());
    return 0;
}
