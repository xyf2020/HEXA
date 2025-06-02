//
// Created by xuyifei on 25-5-30.
//

#ifndef BI_INDEX_GRAPH_SEARCHER_H
#define BI_INDEX_GRAPH_SEARCHER_H

#include <queue>
#include <cassert>
#include <vector>
#include "common_utils.h"

using std::vector, std::pair;

class GraphSearcher {
public:
    using Unit = pair<float, int>;
protected:
    // entries 中为local id。
    // 返回的res是global id 大顶堆
    // indices 长度为n，表示有n个local节点。
    // codes尺寸为(n,bytePerVec)
    // distbook (bytePerVec,256)
    static void
    beamSearchWithPQ(int efSearch, int K, int m, int bytePerVec, vector<Unit> *entries, const vector<int> &indices,
                     const vector<int> &adj, const vector<uint8_t> &codes, const vector<float> &distBook,
                     std::priority_queue<Unit> &res, VisitedTable &visitedTable) {
        auto pqDistFunc = [&codes, &distBook, &bytePerVec](int idx) -> float {
            const uint8_t *pc = codes.data() + (size_t) idx * bytePerVec;
            float ans = 0;
            for (int b = 0; b < bytePerVec; ++b) {
                ans += distBook[b * 256 + pc[b]];
            }
            return ans;
        };
        int n = indices.size();
        assert(efSearch < n);
        assert(efSearch >= K);
        assert(visitedTable.getN() >= n);
        visitedTable.reset();
        std::priority_queue<Unit, vector<Unit>, std::greater<Unit>> work; // 小顶堆
        std::priority_queue<Unit> candidates;// 大顶堆
        if (!entries || entries->size() <= efSearch) {
            if(entries){
                for (const auto &u: *entries) {
                    work.emplace(u);
                    candidates.emplace(u);
                    visitedTable.set(u.second);
                }
            }
            for (int i = 0; work.size() < efSearch && i < n; ++i) {
                if (!visitedTable.isSet(i)) {
                    visitedTable.set(i);
                    auto u = Unit(pqDistFunc(i), i);
                    work.emplace(u);
                    candidates.emplace(u);
                }
            }
        } else {
            std::sort(entries->begin(), entries->end());
            for (int i = 0; i < efSearch; ++i) {
                const auto &u = entries->at(i);
                work.emplace(u);
                candidates.emplace(u);
                visitedTable.set(u.second);
            }
        }
        while (!work.empty()) {
            auto u = work.top();
            if (u.first > candidates.top().first) {
                break;
            }
            work.pop();
            const int *nb = adj.data() + (size_t) m * u.second;
            for (int i = 0; i < m; ++i) {
                int v = nb[i];
                if (v < 0) { break; }
                if (!visitedTable.isSet(v)) {
                    visitedTable.set(v);
                    auto dist = pqDistFunc(v);
                    if (dist < candidates.top().first) {
                        candidates.emplace(dist, v);
                        if (candidates.size() > efSearch) {
                            candidates.pop();
                        }
                        work.emplace(dist, v);
                    }
                }
            }
        }
        while (candidates.size() > K) {
            candidates.pop();
        }
        while (!candidates.empty()) {
            auto u = candidates.top();
            candidates.pop();
            res.emplace(u.first, indices[u.second]);
            if (res.size() > K) {
                res.pop();
            }
        }
    }
};

#endif //BI_INDEX_GRAPH_SEARCHER_H
