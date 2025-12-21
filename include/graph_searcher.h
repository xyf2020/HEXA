//
// Created by xuyifei on 25-5-30.
//

#ifndef BI_INDEX_GRAPH_SEARCHER_H
#define BI_INDEX_GRAPH_SEARCHER_H

#include <queue>
#include <cassert>
#include <vector>
#include "common_utils.h"
#include "distance_utils.h"

using std::vector, std::pair;

class NeighborGetter {
public:
    inline virtual void getNeighbor(uint32_t x, vector<int> &nb) = 0;

    inline virtual void prefetch(uint32_t x) = 0;
};

class GraphSearcher {
public:
    using Unit = pair<float, int>;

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
            if (entries) {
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

    static void
    beamSearchWithPQ_CSR(int n, int efSearch, int K, int bytePerVec, vector<Unit> *entries, const int *indices,
                         const uint32_t *csrOffset, const int *csrValues, const uint8_t *codes,
                         const float *distBook, std::priority_queue<Unit> &res, VisitedTable &visitedTable) {
        auto pqDistFunc = [&codes, &distBook, &bytePerVec](int idx) -> float {
            const uint8_t *pc = codes + (size_t) idx * bytePerVec;
            float ans = 0;
            for (int b = 0; b < bytePerVec; ++b) {
                ans += distBook[b * 256 + pc[b]];
            }
            return ans;
        };
        int bytePerVec_1_2 = bytePerVec / 2;
        int bytePerVec_3_4 = bytePerVec * 3 / 4;
        assert(efSearch < n);
        assert(efSearch >= K);
        assert(visitedTable.getN() >= n);
        visitedTable.reset();
        std::priority_queue<Unit, vector<Unit>, std::greater<Unit>> work; // 小顶堆
        std::priority_queue<Unit> candidates;// 大顶堆
        if (!entries || entries->size() <= efSearch) {
            if (entries) {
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
            const int *nb = csrValues + csrOffset[u.second];
            int n_nb = csrOffset[u.second + 1] - csrOffset[u.second];
            for (int i = 0; i < n_nb; ++i) {
                int v = nb[i];
                const uint8_t *pc = codes + (size_t) v * bytePerVec;
                __builtin_prefetch(pc, 0, 0);
                if (!visitedTable.checkAndSet(v)) {
                    float limit = candidates.top().first;
                    float dist = 0;
                    int b = 0;
                    for (; b < bytePerVec_1_2; ++b) {
                        dist += distBook[b * 256 + pc[b]];
                    }
                    if (dist >= limit) { continue; }
                    for (; b < bytePerVec_3_4; ++b) {
                        dist += distBook[b * 256 + pc[b]];
                    }
                    if (dist >= limit) { continue; }
                    for (; b < bytePerVec; ++b) {
                        dist += distBook[b * 256 + pc[b]];
                    }
                    if (dist >= limit) { continue; }
                    candidates.pop();
                    candidates.emplace(dist, v);
                    work.emplace(dist, v);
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

    template<bool useThreshold = false, bool randomFill = true, int slack = 32>
    // 这里的slack表示当最佳邻居稳定了多少次迭代以后就认为进入了phase2. 对于出度32的graph来说，slack=32意味着最近的点的二阶邻居已经被遍历了，几乎可以认定这就是最近的点了
    // randomFill 表示，如果给出了entry points但是数目小于efSearch，是否随即补全
    static void
    beamSearchWithPQ_NeighborGetter(int n, int efSearch, int K, int bytePerVec, vector<Unit> *entries,
                                    const int *indices, NeighborGetter *neighborGetter, const uint8_t *codes,
                                    const float *distBook, auto &res, VisitedTable &visitedTable,
                                    float threshold = std::numeric_limits<float>::max()) {
        using _t = std::remove_cvref_t<decltype(res)>;
        static_assert(is_priority_queue<_t>::value, "Must be a std::priority_queue!");
        static_assert(std::is_same_v<typename _t::value_type, std::pair<float, int>>);
        auto pqDistFunc = [&codes, &distBook, &bytePerVec](int idx) -> float {
            const uint8_t *pc = codes + (size_t) idx * bytePerVec;
            float ans = 0;
            for (int b = 0; b < bytePerVec; ++b) {
                ans += distBook[b * 256 + pc[b]];
            }
            return ans;
        };
        int bytePerVec_3_4 = bytePerVec * 3 / 4;
        assert(efSearch < n);
        assert(efSearch >= K);
        assert(visitedTable.getN() >= n);
        visitedTable.reset();
        updatable_priority_queue<Unit, vector<Unit>, PairFirstGreaterCmp> work; // 小顶堆
        work.reserve(2 * efSearch);
//        _t candidates;// 大顶堆
        updatable_priority_queue<typename _t::value_type, typename _t::container_type, typename _t::value_compare> candidates;
        candidates.reserve(efSearch + 1);
//        PRIORITY_QUEUE_RESERVE(candidates, efSearch + 1);
        if (!entries || entries->size() <= efSearch) {
            if (entries) {
                for (const auto &u: *entries) {
                    if (!visitedTable.checkAndSet(u.second)) { // 防止entry point重复
                        work.emplace(u);
                    }
                }
            }
            if (randomFill || candidates.empty()) {
                for (int i = 0; work.size() < efSearch && i < n; ++i) {
                    if (!visitedTable.isSet(i)) {
                        visitedTable.set(i);
                        work.emplace(pqDistFunc(i), i);
                    }
                }
            }
        } else {
            std::sort(entries->begin(), entries->end());
            for (int i = 0; i < efSearch; ++i) {
                const auto &u = entries->at(i);
                work.emplace(u);
                visitedTable.set(u.second);
            }
        }
        candidates.assign(work);
        vector<int> nbs;
        float bestCddDist; // 用于判断搜索过程是否进入了phase2. 如果不用阈值判断就不需要这个了
        int unChange = 0; // 检测是否进入phase 2
        if constexpr (useThreshold) {
            bestCddDist = work.top().first;
        }
        neighborGetter->prefetch(work.top().second);
        while (!work.empty()) {
            auto u = work.top();
            if constexpr (useThreshold) {
                if (unChange > slack && u.first > threshold ||
                    (randomFill || candidates.size() >= efSearch) && u.first > candidates.top().first) {
                    break;
                }
            } else {
                if ((randomFill || candidates.size() >= efSearch) && u.first > candidates.top().first) {
                    break;
                }
            }
            work.pop();
            neighborGetter->getNeighbor(u.second, nbs);
            neighborGetter->prefetch(work.top().second);
            const uint8_t *pcNext = codes + (size_t) nbs.front() * bytePerVec;
            __builtin_prefetch(pcNext, 0, 1);
            for (int i = 0; i < nbs.size(); ++i) {
                const auto v = nbs[i];
                const uint8_t *pc = pcNext;
                if (i < nbs.size() - 1) {
                    pcNext = codes + (size_t) nbs[i + 1] * bytePerVec;
                    __builtin_prefetch(pcNext, 0, 1);
                }
                if (!visitedTable.checkAndSet(v)) {
                    float limit = candidates.top().first;
                    float dist = 0;
                    int b = 0;
                    for (; b < bytePerVec_3_4; ++b) {
                        dist += distBook[b * 256 + pc[b]];
                    }
                    if (dist >= limit) { continue; }
                    for (; b < bytePerVec; ++b) {
                        dist += distBook[b * 256 + pc[b]];
                    }
                    if constexpr (!randomFill) { //  这意味着candidates数目可能小于efSearch
                        if (candidates.size() < efSearch || dist < limit) {
                            work.emplace(dist, v);
                        }
                        candidates.update(std::make_pair(dist, v), efSearch);
                    } else if (dist < limit) {
                        candidates.update(std::make_pair(dist, v), efSearch);
                        work.emplace(dist, v);
                    }
                }
            }
            if constexpr (useThreshold) {
                if (work.top().first < bestCddDist) {
                    bestCddDist = work.top().first;
                    unChange = 0;
                } else {
                    ++unChange;
                    if (unChange == slack / 2) {
                        work.deleteTail(candidates.top());
                    }
                }
            }
        }
        while (candidates.size() > K) {
            candidates.pop();
        }
        for (const auto &e: candidates.getContainer()) {
            if (res.size() < K) {
                res.emplace(e.first, indices[e.second]);
            } else if (res.top().first > e.first) {
                res.pop();
                res.emplace(e.first, indices[e.second]);
            }
        }
    }

    // 通过distFunc指定的距离度量进行搜索，要求距离越近越好。如果是cosine距离，要取负
    template<typename vec_t, typename res_t, typename Func>
    requires std::invocable<Func, const vec_t *, const vec_t *, int> &&
             std::same_as<std::invoke_result_t<Func, const vec_t *, const vec_t *, int>, res_t>
    static void
    beamSearch(int efSearch, int K, int m, int n, int dim, vector<pair<res_t, int>> *entries, const vector<int> &adj,
               std::priority_queue<pair<res_t, int>> &res, VisitedTable &visitedTable, const vec_t *query,
               const vec_t *vecs, Func distFunc) {
        static_assert(is_priority_queue<std::remove_cvref_t<decltype(res)>>::value, "Must be a std::priority_queue!");
        assert(efSearch < n);
        assert(efSearch >= K);
        assert(visitedTable.getN() >= n);
        visitedTable.reset();
        std::priority_queue<pair<res_t, int>, vector<pair<res_t, int>>, std::greater<pair<res_t, int>>> work; // 小顶堆
        PRIORITY_QUEUE_RESERVE(work, 2 * efSearch);
        updatable_priority_queue<pair<res_t, int>> candidates;
        candidates.reserve(efSearch + 1);
        if (!entries || entries->size() <= efSearch) {
            if (entries) {
                for (const auto &u: *entries) {
                    work.emplace(u);
                    candidates.emplace(u);
                    visitedTable.set(u.second);
                }
            }
            for (int i = 0; work.size() < efSearch && i < n; ++i) {
                if (!visitedTable.isSet(i)) {
                    visitedTable.set(i);
                    auto u = pair<res_t, int>(distFunc(query, vecs + (size_t) i * dim, dim), i);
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
                auto pv = vecs + (size_t) v * dim;
                __builtin_prefetch(pv, 0, 0);
                if (!visitedTable.isSet(v)) {
                    visitedTable.set(v);
                    auto dist = distFunc(query, pv, dim);
                    candidates.update(std::move(std::make_pair(dist, v)), efSearch);
                    if (dist < candidates.top().first) {
                        work.emplace(dist, v);
                    }
                }
            }
        }
        while (candidates.size() > K) {
            candidates.pop();
        }
        if (res.empty()) {
            std::swap(res, candidates);
        } else {
            for (const auto &u: candidates.getContainer()) {
                PRIORITY_QUEUE_MAINTAIN_TOP_K(res, u, K);
            }
        }
    }

    template<typename vec_t, typename res_t, DistanceType distanceType>
    static void
    beamSearch(int efSearch, int K, int m, int n, int dim, vector<pair<res_t, int>> *const entries,
               const vector<int> &adj, auto &res, VisitedTable &visitedTable, const vec_t *vecs,
               distance_utils::QueryDistanceComputer<vec_t, res_t, distanceType>::Querier &querier) {
        static_assert(is_priority_queue<std::remove_cvref_t<decltype(res)>>::value, "Must be a std::priority_queue!");
        using _t = std::remove_cvref_t<decltype(res)>;
        static_assert(std::is_same_v<typename _t::value_type, std::pair<res_t, int>>);
        efSearch = std::max(efSearch, K);
        assert(efSearch < n && K > 0);
        assert(visitedTable.getN() >= n);
        visitedTable.reset();
        std::priority_queue<pair<res_t, int>, vector<pair<res_t, int>>, PairFirstGreaterCmp> work; // 小顶堆
        _t candidates;// 大顶堆
        PRIORITY_QUEUE_RESERVE(candidates, efSearch + 1);
        PRIORITY_QUEUE_RESERVE(work, 2 * efSearch);
        if (!entries || entries->size() <= efSearch) {
            if (entries) {
                for (const auto &u: *entries) {
                    work.emplace(u);
                    candidates.emplace(u);
                    visitedTable.set(u.second);
                }
            }
            for (int i = 0; work.size() < efSearch && i < n; ++i) {
                if (!visitedTable.isSet(i)) {
                    visitedTable.set(i);
                    auto u = pair<res_t, int>(querier(vecs + (size_t) i * dim), i);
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
                auto pv = vecs + (size_t) v * dim;
                __builtin_prefetch(pv, 0, 0);
                if (!visitedTable.isSet(v)) {
                    visitedTable.set(v);
                    auto dist = querier(pv);
                    if (dist < candidates.top().first) {
                        candidates.pop();
                        candidates.emplace(dist, v);
                        work.emplace(dist, v);
                    }
                }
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

    // path 保存了从ep到query的路线
    template<typename vec_t, typename res_t, DistanceType distanceType>
    static unsigned
    beamSearchGetPath(int efSearch, int m, int n, int dim, const vector<int> &eps, int q, const vector<int> &adj,
                      vector<int> &path,
                      const vec_t *vecs) {
        assert((!eps.empty()));
        typename distance_utils::QueryDistanceComputer<vec_t, res_t, distanceType>::Querier querier(dim,
                                                                                                    vecs + q * dim);
        unsigned cnt = 0;
        vector<int> trace(n, -1);
        std::priority_queue<std::pair<res_t, int>> candidates; // 大顶堆
        std::priority_queue<std::pair<res_t, int>, vector<std::pair<res_t, int>>, std::greater<std::pair<res_t, int>>> works; // 小顶堆
        for (auto ep: eps) {
            res_t d = querier(vecs + dim * ep);
            ++cnt;
            works.emplace(d, ep);
            candidates.emplace(d, ep);
            trace[ep] = std::numeric_limits<int>::max();
            path.clear();
            if (ep == q) {
                path.push_back(ep);
                return cnt;
            }
        }
        bool flag = false;
        while (!flag && !works.empty()) {
            auto u = works.top();
            works.pop();
            if (u.first > candidates.top().first) { break; }
            auto nb = adj.data() + m * u.second;
            for (int i = 0; i < m; ++i) {
                int v = nb[i];
                if (v < 0) { break; }
                if (trace[v] != -1) { continue; }
                trace[v] = u.second;
                if (v == q) {
                    flag = true;
                }
                res_t d = querier(vecs + v * dim);
                ++cnt;
                if (d <= candidates.top().first) {
                    works.emplace(d, v);
                    candidates.emplace(d, v);
                    if (candidates.size() > efSearch) { candidates.pop(); }
                }
            }
        }
        if (flag) {
            path.emplace_back(q);
            while (trace[q] < n) {
                q = trace[q];
                assert(q >= 0);
                path.push_back(q);
            }
            std::reverse(path.begin(), path.end()); // 从ep到query

            for(unsigned j=0;j<efSearch && !works.empty();++j){
                auto u = works.top();
                works.pop();
                if (u.first > candidates.top().first) { break; }
                auto nb = adj.data() + m * u.second;
                for (int i = 0; i < m; ++i) {
                    int v = nb[i];
                    if (v < 0) { break; }
                    if (trace[v] != -1) { continue; }
                    trace[v] = u.second;
                    res_t d = querier(vecs + v * dim);
                    ++cnt;
                    if (d <= candidates.top().first) {
                        works.emplace(d, v);
                        candidates.emplace(d, v);
                        if (candidates.size() > efSearch) { candidates.pop(); }
                    }
                }
            }
        }
        return cnt;
    }

    template<typename vec_t, typename res_t, DistanceType distanceType>
    static unsigned
    beamSearchGetPath(int efSearch, int m, int n, int dim, const vector<int> &eps, int q, const vector<int> &adj,
                      vector<int> &path, const vec_t *vecs, const vec_t *vq) {
        assert((!eps.empty()));
        typename distance_utils::QueryDistanceComputer<vec_t, res_t, distanceType>::Querier querier(dim, vq);
        unsigned cnt = 0;
        vector<int> trace(n, -1);
        std::priority_queue<std::pair<res_t, int>> candidates; // 大顶堆
        std::priority_queue<std::pair<res_t, int>, vector<std::pair<res_t, int>>, std::greater<std::pair<res_t, int>>> works; // 小顶堆
        for (auto ep: eps) {
            res_t d = querier(vecs + dim * ep);
            ++cnt;
            works.emplace(d, ep);
            candidates.emplace(d, ep);
            trace[ep] = std::numeric_limits<int>::max();
            path.clear();
            if (ep == q) {
                path.push_back(ep);
                return cnt;
            }
        }
        bool flag = false;
        while (!flag && !works.empty()) {
            auto u = works.top();
            works.pop();
            if (u.first > candidates.top().first) { break; }
            auto nb = adj.data() + m * u.second;
            for (int i = 0; i < m; ++i) {
                int v = nb[i];
                if (v < 0) { break; }
                if (trace[v] != -1) { continue; }
                trace[v] = u.second;
                if (v == q) {
                    flag = true;
                }
                res_t d = querier(vecs + v * dim);
                ++cnt;
                if (d <= candidates.top().first) {
                    works.emplace(d, v);
                    candidates.emplace(d, v);
                    if (candidates.size() > efSearch) { candidates.pop(); }
                }
            }
        }
        if (flag) {
            path.emplace_back(q);
            while (trace[q] < n) {
                q = trace[q];
                assert(q >= 0);
                path.push_back(q);
            }
            std::reverse(path.begin(), path.end()); // 从ep到query
            for(unsigned j=0;j<efSearch && !works.empty();++j){
                auto u = works.top();
                works.pop();
                if (u.first > candidates.top().first) { break; }
                auto nb = adj.data() + m * u.second;
                for (int i = 0; i < m; ++i) {
                    int v = nb[i];
                    if (v < 0) { break; }
                    if (trace[v] != -1) { continue; }
                    trace[v] = u.second;
                    res_t d = querier(vecs + v * dim);
                    ++cnt;
                    if (d <= candidates.top().first) {
                        works.emplace(d, v);
                        candidates.emplace(d, v);
                        if (candidates.size() > efSearch) { candidates.pop(); }
                    }
                }
            }
        }
        return cnt;
    }

};

#endif //BI_INDEX_GRAPH_SEARCHER_H
