//
// Created by xuyifei on 26-3-30.
//
#include "final_configs.h"

#define  __IMM__

#include <vector>
#include <tuple>
#include "final.h"

using std::pair, std::vector, std::tuple;
namespace final_ns {
    constexpr unsigned REACH_LIMIT = 8;

    template<typename vec_t, typename res_t, DistanceType distanceType>
    unsigned RouterAnalysis<vec_t, res_t, distanceType>::run(unsigned iq, const unsigned K,
                                                         unsigned int efSearch, unsigned int gLook,
                                                         unsigned int reach_limit, float &avg_dis_err,
                                                         float &graph_loss,
                                                         float &postlist_loss, float &search_loss) {
        const auto& graphCentroids = this->graphCentroids;
        auto& visitedTables = this->visitedTables;
        const auto& graphCentroidsPower = this->graphCentroidsPower;
        const auto& nGraph = this->nGraph;
        const auto& graph_to_node_offset = this->graph_to_node_offset;
        const auto& dim = this->dim;
        const auto& n_postlist_per_graph = this->n_postlist_per_graph;
        const auto& n_total_postlist = this->n_total_postlist;
        const auto& data = this->data;
        const auto& adjOffsets = this->adjOffsets;
        const auto& adjValues = this->adjValues;
        const auto& eps_by_sec_graph_pst_linear = this->eps_by_sec_graph_pst_linear;
        const auto& eps_by_sec_graph = this->eps_by_sec_graph;
        const auto& out_degree = this->out_degree;
        const auto& nodes = this->nodes;
        const auto& Kmax = this->Kmax;
        unsigned pLook = gLook * 3;
        std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> ans;
        std::vector<unsigned> primary_select_graphs;
        std::vector<unsigned> pst_select_graphs;
        const vec_t *q = ParameterOptimizer<vec_t, res_t, distanceType>::query + dim * iq;
        const int *qg = ParameterOptimizer<vec_t, res_t, distanceType>::gt + Kmax * iq;

        if (reach_limit == 0) {
            reach_limit = REACH_LIMIT;
        }
        int dist_count = 0;
        __builtin_prefetch(graphCentroids, 0, 3);
        unsigned cpu = sched_getcpu();
        auto &visitedTable = visitedTables[cpu];
        float *fQuery;
        if constexpr (!std::is_same_v<vec_t, float>) {
            if (dim % 8 == 0) {
                fQuery = (float *) aligned_alloc(32, sizeof(float) * dim);
            } else {
                fQuery = (float *) aligned_alloc(16, sizeof(float) * dim);
            }
            for (unsigned i = 0; i < dim; ++i) {
                fQuery[i] = static_cast<float>(q[i]);
            }
        } else {
            fQuery = const_cast<float *>(q);
        }
        __builtin_prefetch(graphCentroidsPower.data(), 0, 3);
        thread_local vector<pair<float, unsigned >> topDist(nGraph);
        topDist.resize(nGraph);
        for (unsigned i = 0; i < nGraph; ++i) {
            __m128 r = _mm_setzero_ps();
            for (unsigned d = 0; d < dim; d += 4) {
                r = _mm_fmadd_ps(_mm_load_ps(graphCentroids + i * dim + d), _mm_load_ps(fQuery + d), r);
            }
            r = _mm_hadd_ps(r, r);
            r = _mm_hadd_ps(r, r);
            float t;
            _mm_store_ss(&t, r);
            if constexpr (distanceType == DistanceType::l2) {
                topDist[i].first = graphCentroidsPower[i] - 2 * t;
            } else {
                topDist[i].first = t;
            }
            topDist[i].second = i;
        }
        dist_count += nGraph;
//        std::sort(topDist.begin(), topDist.end());
        if (gLook < nGraph) {
            std::nth_element(topDist.begin(), topDist.begin() + gLook - 1, topDist.end());
            topDist.resize(gLook);
        }
        for(auto &e:topDist){
            primary_select_graphs.emplace_back(e.second);
        }
        if (topDist.size() == 2) {
            if (topDist[0].first > topDist[1].first) {
                std::swap(topDist[0], topDist[1]);
            }
        } else {
            unsigned fst = 0, scd = 1;
            if (topDist[fst].first > topDist[scd].first) {
                std::swap(fst, scd);
            }
            for (unsigned i = 2; i < topDist.size(); ++i) {
                if (topDist[i].first < topDist[fst].first) {
                    scd = fst;
                    fst = i;
                } else if (topDist[i].first < topDist[scd].first) {
                    scd = i;
                }
            }
            if (fst != 0) {
                std::swap(topDist[fst], topDist[0]);
            }
            if (scd == 0) {
                scd = fst;
            }
            if (scd != 1) {
                std::swap(topDist[scd], topDist[1]);
            }
        }
        auto fstGraph = topDist.front().second;
        unsigned scdGraph = 0;
        if (topDist.size() > 0) { scdGraph = topDist[1].second; }
        if (gLook < nGraph) { topDist.resize(gLook); }
        thread_local vector<vector<pair<res_t, int>>> works(topDist.size()); // 记录graph中的local id
        if (works.size() < topDist.size()) {
            works.resize(topDist.size());
        }
        // 下面首先计算每个graph中的postlist的距离,记录在每个works中
        typename distance_utils::QueryDistanceComputer<vec_t, res_t, distanceType>::Querier querier(dim, q);
        unsigned t = 0;
        for (unsigned i = 0; i < topDist.size(); ++i) {
            const auto &g = topDist[i].second;
            unsigned s = graph_to_node_offset[g];
            visitedTable.prefetch(s);
            auto &work = works[i];
            work.clear();
//            work.reserve(n_postlist_per_graph[g] + 200);
            dist_count += n_postlist_per_graph[g];
            for (unsigned j = 0; j < n_postlist_per_graph[g]; ++j) {
                res_t dst = querier(data + (size_t) (j + s) * dim);
                work.emplace_back(dst, j);
                visitedTable.set(s + j);
            }
            if (i + 1 < topDist.size()) {
                __builtin_prefetch(data + (size_t) dim * graph_to_node_offset[topDist[i + 1].second], 0, 3);
            }
            std::sort(work.begin(), work.end());
            t += work.size();
        }
        if (t > pLook) {
            vector<unsigned> workTops(topDist.size(), 1);
            std::priority_queue<pair<res_t, unsigned>, vector<pair<res_t, unsigned >>, std::greater<>> q;
            PRIORITY_QUEUE_RESERVE(q, topDist.size());
            for (unsigned i = 0; i < topDist.size(); ++i) {
                q.emplace(works[i].front().first, i);
            }
            for (unsigned i = 0; !q.empty() && i < pLook - 1; ) {
                auto e = q.top();
                q.pop();
                if (workTops[e.second] < works[e.second].size()) {
                    q.emplace(works[e.second][workTops[e.second]++].first, e.second);
                    ++i;
                }
            }
            if(!q.empty()){workTops[q.top().second]++;}
            int j = 0;
            for (int i = 0; i < workTops.size(); ++i) {
                if (workTops[i] > 1) {
                    if (i != j) {
                        topDist[j] = topDist[i];
                        works[j] = std::move(works[i]);
                    }
                    ++j;
                }
            }
            works.resize(j);
            topDist.resize(j);
        }
        for(auto &e:topDist){
            pst_select_graphs.emplace_back(e.second);
        }

        thread_local std::priority_queue<pair<res_t, int>> glb_cdd; // 大顶堆
        CLEAR_PRIORITY_QUEUE(glb_cdd);
//        PRIORITY_QUEUE_RESERVE(glb_cdd, efSearch);
        // tuple<res_t, int,int>: distance, idx in topDist, idx in graph
        thread_local std::priority_queue<tuple<res_t, int, int>, vector<tuple<res_t, int, int>>, std::greater<tuple<res_t, int, int>>> glb_work; // 小顶堆
        CLEAR_PRIORITY_QUEUE(glb_work);
//        PRIORITY_QUEUE_RESERVE(glb_work, efSearch);
        vector<unsigned> tmp_vec2;
        tmp_vec2.reserve(out_degree + 1);
        thread_local vector<const vec_t *> gDatas;
        gDatas.clear();
//        gDatas.reserve(topDist.size());
        for (unsigned i = 0; i < topDist.size(); ++i) {
            auto g = topDist[i].second;
            const auto *gData = data + (size_t) dim * graph_to_node_offset[g];
            gDatas.emplace_back(gData);
            auto &work = works[i];
            const auto adjVal = adjValues[g].data();
            const auto adjOff = adjOffsets[g].data();
            unsigned s = graph_to_node_offset[g];
            // 此时work按照距离升序排列
            if (topDist.size() > 1) {
                unsigned ep;
                if (g == fstGraph) {
                    ep = eps_by_sec_graph[g * nGraph + scdGraph];
                } else {
                    ep = eps_by_sec_graph[g * nGraph + fstGraph];
                    if (ep == ~0u && g != scdGraph) {
                        ep = eps_by_sec_graph[g * nGraph + scdGraph];
                    }
                }
                if (ep >= 0x8000'0000 && ep != ~0u) {
                    auto t = ep;
                    ep = eps_by_sec_graph_pst_linear[t + work[0].second - 0x8000'0000];
                    if (ep == ~0u) {
                        ep = eps_by_sec_graph_pst_linear[t + work[1].second - 0x8000'0000];
                    }
                }
                if (ep != ~0u && !visitedTable.checkAndSet(ep + s)) {
                    res_t dst = querier(gData + ep * dim);
                    ++dist_count;
                    if (dst < work.front().first) {
                        work.emplace_back(work.front());
                        work[0] = {dst, ep};
                    } else {
                        work.emplace_back(dst, ep);
                    }
                }
            }
            res_t bestDist;
            unsigned reachBest = 0;
            bool firstExplore = true;
            while (!work.empty() && reachBest < reach_limit) {
                std::remove_reference_t<decltype(*work.begin())> e;
                if (firstExplore) {
                    firstExplore = false;
                    e = work.front();
                    bestDist = e.first;
                    work.front() = work.back();
                } else {
                    auto it = std::min_element(work.begin(), work.end());
                    e = *it;
                    if (std::distance(work.begin(), it) != work.size() - 1) {
                        *it = work.back();
                    }
                }
                work.pop_back();
                {
                    auto t0 = adjOff[e.second];
                    auto t1 = adjOff[e.second + 1];
                    __builtin_prefetch(gData + (size_t) dim * adjVal[t0 + 1]);
                    for (unsigned j = t0; j < t1; ++j) {
                        auto nb = adjVal[j];
                        if (j + 2 < t1) {
                            __builtin_prefetch(gData + (size_t) dim * adjVal[j + 2]);
                        }
                        if (!visitedTable.checkAndSet(nb + s)) {
                            res_t dst = querier(gData + (size_t) nb * dim);
                            ++dist_count;
                            work.emplace_back(dst, nb);
                            if (dst < bestDist) {
                                bestDist = dst;
                                reachBest = 0;
                            }
                        }
                    }
                }
                ++reachBest;
                e.second += s;
                PRIORITY_QUEUE_MAINTAIN_TOP_K(glb_cdd, e, efSearch);
            }
        }
        for (unsigned i = 0; i < topDist.size(); ++i) {
            auto g = topDist[i].second;
            auto &work = works[i];
            unsigned s = graph_to_node_offset[g];
            for (const auto &x: work) {
                auto e = std::make_pair(x.first, x.second + s);
                PRIORITY_QUEUE_MAINTAIN_TOP_K(glb_cdd, e, efSearch);
            }
        }
        res_t lmt = glb_cdd.top().first;
        for (unsigned i = 0; i < topDist.size(); ++i) {
            auto g = topDist[i].second;
            auto &work = works[i];
            unsigned s = graph_to_node_offset[g];
            for (const auto &x: work) {
                if (x.first <= lmt) {
                    glb_work.emplace(x.first, i, x.second);
                }
            }
        }
        while (!glb_work.empty()) {
            auto e = glb_work.top();
            if (std::get<0>(e) >= glb_cdd.top().first) { break; }
            glb_work.pop();
            unsigned l = std::get<1>(e);
            unsigned g = topDist[l].second;
            unsigned s = graph_to_node_offset[g];
            const auto adjVal = adjValues[g].data();
            tmp_vec2.clear();
            __builtin_prefetch((const char *) tmp_vec2.data(), 1, 3);
            {
                unsigned t0 = adjOffsets[g][std::get<2>(e)];
                unsigned t1 = adjOffsets[g][std::get<2>(e) + 1];
                for (unsigned j = t0; j < t1; ++j) {
                    auto nb = adjVal[j];
                    if (!visitedTable.checkAndSet(nb + s)) {
                        tmp_vec2.emplace_back(nb);
                        if (tmp_vec2.size() <= 2) {
                            __builtin_prefetch(gDatas[l] + (size_t) nb * dim, 0, 3);
                        }
                    }
                }
            }
            for (unsigned j = 0; j < tmp_vec2.size(); ++j) {
                auto nb = tmp_vec2[j];
                if (j + 2 < tmp_vec2.size()) {
                    __builtin_prefetch(gDatas[l] + (size_t) dim * tmp_vec2[j + 2], 0, 3);
                }
                res_t dst = querier(gDatas[l] + (size_t) nb * dim);
                ++dist_count;
                if (dst < glb_cdd.top().first) {
                    auto e1 = std::make_pair(dst, nb + s);
                    PRIORITY_QUEUE_MAINTAIN_TOP_K(glb_cdd, e1, efSearch);
                    glb_work.emplace(dst, l, nb);
                }
            }
        }
        if (K > 1) {
            PRIORITY_QUEUE_REVERSED_TRAVERSE_AND_DELETE(glb_cdd, e, {
                if (ans.size() < K) {
                    ans.emplace(e.first, nodes[e.second]);
                } else if (ans.top().first > e.first) {
                    ans.pop();
                    ans.emplace(e.first, nodes[e.second]);
                }
            });
        } else {
            pair<res_t, unsigned> tar = {std::numeric_limits<res_t>::max(), ~0u};
            PRIORITY_QUEUE_REVERSED_TRAVERSE_AND_DELETE(glb_cdd, e, {
                if (e.first < tar.first) {
                    tar = e;
                }
            });
            ans.emplace(tar.first, nodes[tar.second]);
        }
        if constexpr (!std::is_same_v<vec_t, float>) {
            free(fQuery);
        }
        visitedTable.reset();
        vector<pair<res_t, unsigned>> ans_vec;
        PRIORITY_QUEUE_TRAVERSE_AND_DELETE(ans, e, {
            ans_vec.push_back(e);
        })
        // 下面计算平均距离误差
        float d_sum_pred = 0, d_sum_truth = 0;
        for(unsigned i=0;i<K;++i){
            d_sum_pred+=ans_vec[i].first;
            d_sum_truth+=res_dist[iq*Kmax+i];
        }
        avg_dis_err = d_sum_pred/d_sum_truth;
        // 下面计算graph loss
        int primary_grap_hit=0;
        for(unsigned i=0;i<K;++i){
            auto tar = qg[i];
            for(auto g:primary_select_graphs){
                if(truth_node_of_graph[g].find(tar)!=truth_node_of_graph[g].end()){
                    primary_grap_hit++;
                    break;
                }
            }
        }
        // if(primary_grap_hit>K){std::throw std::runtime_error("primary_grap_hit>K");}
        graph_loss = 1.0 - (float)primary_grap_hit / K;
        // postlist loss
        int pst_graph_hit=0;
        for(unsigned i=0;i<K;++i){
            auto tar = qg[i];
            for(auto g:pst_select_graphs){
                if(truth_node_of_graph[g].find(tar)!=truth_node_of_graph[g].end()){
                    pst_graph_hit++;
                    break;
                }
            }
        }
        postlist_loss=(float)(primary_grap_hit-pst_graph_hit)/K;
        // 计算search loss
        int search_hit=0;
        for(unsigned i=0;i<K;++i){
            auto tar = qg[i];
            for(auto &e:ans_vec){
                if(tar==e.second){
                    search_hit++;
                    break;
                }
            }
        }
        search_loss = (float)(pst_graph_hit-search_hit)/K;
        return dist_count;
    }

#define VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC(name, vec_t, res_t, distType) \
    template class RouterAnalysis<vec_t,res_t,distType>;

#include "definition_list.h"

#undef VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC
}