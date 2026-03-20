//
// Created by xuyifei on 25-10-19.
//
#include <format>
#include <vector>
#include <iostream>
#include <fstream>
#include <unordered_set>
// #include <immintrin.h>
#include "evaluator.h"
#include "distance_utils.h"
#include "final.h"
#include "matplotlibcpp.h"

#ifdef __FMA__
#undef __FMA__
#endif

using std::vector, std::pair, std::unordered_set,std::tuple;
namespace plt = matplotlibcpp;

template<typename vec_t,typename res_t,DistanceType distanceType>
void run(const string &dataFilename,const string &,const string &,const string &);

namespace final_ns {
    template<typename vec_t, typename res_t, DistanceType distanceType>
    class Analyst : public IndexSearcher<vec_t, res_t, distanceType> {
    public:
        // static_assert(std::is_same_v<vec_t, float>);
        // static_assert(std::is_same_v<res_t, float>);
        using IndexSearcher<vec_t, res_t, distanceType>::nGraph;
        using IndexSearcher<vec_t, res_t, distanceType>::n;
        using IndexSearcher<vec_t, res_t, distanceType>::dim;
        using IndexSearcher<vec_t, res_t, distanceType>::data;
        using IndexSearcher<vec_t, res_t, distanceType>::nodes; // inter-id to exter-id
        using IndexSearcher<vec_t, res_t, distanceType>::out_degree;
        using IndexSearcher<vec_t, res_t, distanceType>::graph_to_node_offset;
        using IndexSearcher<vec_t, res_t, distanceType>::graphCentroids;
        using IndexSearcher<vec_t, res_t, distanceType>::graphCentroidsPower;
        using IndexSearcher<vec_t, res_t, distanceType>::visitedTables;
        using IndexSearcher<vec_t, res_t, distanceType>::adjValues;
        using IndexSearcher<vec_t, res_t, distanceType>::adjOffsets;
        using IndexSearcher<vec_t, res_t, distanceType>::eps_by_sec_graph;
        using IndexSearcher<vec_t, res_t, distanceType>::eps_by_sec_graph_pst_linear;
        using IndexSearcher<vec_t, res_t, distanceType>::n_postlist_per_graph;
        using IndexSearcher<vec_t, res_t, distanceType>::glb_hufNodes;
        using IndexSearcher<vec_t, res_t, distanceType>::numa_hufNodes;
        using IndexSearcher<vec_t, res_t, distanceType>::glb_directs;
        using IndexSearcher<vec_t, res_t, distanceType>::numa_directs;
        constexpr static unsigned REACH_LIMIT=8;

        template<typename T1, typename T2, DistanceType T3>
        friend void ::run(const std::string&, const std::string&, const std::string&, const std::string&);
        

        Analyst(const std::string &dataFilename, const std::string &indexFilename)
                : IndexSearcher<vec_t, res_t, distanceType>(dataFilename, indexFilename) {
                    std::cout<<"read done"<<std::endl;
            if(this->is_compressed){
                std::cerr<<"not support compressed index"<<std::endl;
                std::terminate();
            }
            exter_to_inter_id.resize(n);
            exter_to_graph.resize(n);
            for(unsigned i=0;i<this->n;++i){
                exter_to_inter_id[this->nodes[i]]=i;
            }
            for(unsigned i=0;i<nGraph;++i){
                auto st=graph_to_node_offset[i];
                auto ed=graph_to_node_offset[i+1];
                for(unsigned j=st;j<ed;++j){
                    exter_to_graph[this->nodes[j]]=i;
                }
            }
        }
        template<bool IS_COMPRESSED=false>
        void search(const vec_t *query, unsigned int K, unsigned gLook,
                                                                   unsigned pLook, unsigned efSearch,
                                                                   std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans,
                                                                   unsigned reach_limit,vector<pair<res_t,unsigned>> &record){
            static_assert(!IS_COMPRESSED);
            if (reach_limit == 0) {
                reach_limit = REACH_LIMIT;
            }
            __builtin_prefetch(graphCentroids, 0, 3);
            unsigned cpu = sched_getcpu();
            auto &visitedTable = visitedTables[cpu];
            HufDirectNode *directs;
            HufNode *hufNodes;
            if constexpr (IS_COMPRESSED) {
                if (numa_available() != -1) {
                    directs = numa_directs[numa_node_of_cpu(cpu)];
                    hufNodes = numa_hufNodes[numa_node_of_cpu(cpu)];
                } else {
                    directs = glb_directs;
                    hufNodes = glb_hufNodes;
                }
            }
            float *fQuery;
            if constexpr (!std::is_same_v<vec_t, float>) {
                if (dim % 8 == 0) {
                    fQuery = (float *) aligned_alloc(32, sizeof(float) * dim);
                } else {
                    fQuery = (float *) aligned_alloc(16, sizeof(float) * dim);
                }
                for (unsigned i = 0; i < dim; ++i) {
                    fQuery[i] = static_cast<float>(query[i]);
                }
            } else {
                fQuery = const_cast<float *>(query);
            }
            __builtin_prefetch(graphCentroidsPower.data(), 0, 3);
            vector<pair<float, unsigned >> topDist(nGraph);
            for (unsigned i = 0; i < nGraph; ++i) {
                __m128 r = _mm_setzero_ps();
                for (unsigned d = 0; d < dim; d += 4) {
                    __m128 a = _mm_load_ps(graphCentroids + i * dim + d);
                    __m128 b = _mm_load_ps(fQuery + d);
#if defined(__FMA__)
                    r = _mm_fmadd_ps(a, b, r);
#else
                    r = _mm_add_ps(_mm_mul_ps(a, b), r);
#endif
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
    //        std::sort(topDist.begin(), topDist.end());
            if (gLook < nGraph) {
                std::nth_element(topDist.begin(), topDist.begin() + gLook - 1, topDist.end());
                topDist.resize(gLook);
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
            if(topDist.size()>0){scdGraph=topDist[1].second;}
            if (gLook < nGraph) { topDist.resize(gLook); }
            vector<vector<pair<res_t, int>>> works(topDist.size()); // 记录graph中的local id
            // 下面首先计算每个graph中的postlist的距离,记录在每个works中
            // typename distance_utils::QueryDistanceComputer<vec_t, res_t, distanceType>::Querier querier(dim, query);
            QuerierWIthMemory<vec_t, res_t, distanceType> querier(typename distance_utils::QueryDistanceComputer<vec_t, res_t, distanceType>::Querier(dim,query), data, dim);

            unsigned t = 0;
            for (unsigned i = 0; i < topDist.size(); ++i) {
                const auto &g = topDist[i].second;
                unsigned s = graph_to_node_offset[g];
                visitedTable.prefetch(s);
                auto &work = works[i];
                work.reserve(n_postlist_per_graph[g] + 200);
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
                for (unsigned i = 0; i < pLook - 1; ++i) {
                    auto e = q.top();
                    q.pop();
                    if (workTops[e.second] < works[e.second].size()) {
                        q.emplace(works[e.second][workTops[e.second]++].first, e.second);
                    }
                }
                workTops[q.top().second]++;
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

            std::priority_queue<pair<res_t, int>> glb_cdd; // 大顶堆
            PRIORITY_QUEUE_RESERVE(glb_cdd, efSearch);
            // tuple<res_t, int,int>: distance, idx in topDist, idx in graph
            std::priority_queue<tuple<res_t, int, int>, vector<tuple<res_t, int, int>>, std::greater<tuple<res_t, int, int>>> glb_work; // 小顶堆
            PRIORITY_QUEUE_RESERVE(glb_work, efSearch);
            vector<unsigned> tmp_vec2;
            tmp_vec2.reserve(out_degree + 1);
            vector<const vec_t *> gDatas;
            gDatas.reserve(topDist.size());
            for (unsigned i = 0; i < topDist.size(); ++i) {
                auto g = topDist[i].second;
                const auto *gData = data + (size_t) dim * graph_to_node_offset[g];
                gDatas.emplace_back(gData);
                auto &work = works[i];
                const auto adjVal = adjValues[g].data();
                const auto adjOff = adjOffsets[g].data();
                unsigned s = graph_to_node_offset[g];
                // 此时work按照距离升序排列
                if(topDist.size()>1){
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
                    if constexpr (IS_COMPRESSED) {
                        __builtin_prefetch((const char *) tmp_vec2.data(), 1, 3);
                        const auto *p = adjVal + adjOff[e.second];
                        unsigned n_nb = p[0];
                        unsigned n0 = n_nb & ((1u << 25) - 1);
                        n_nb >>= 25u;
                        ++p;
                        tmp_vec2.clear();
                        if (!visitedTable.checkAndSet(n0 + s)) {
                            __builtin_prefetch(gData + (size_t) dim * n0);
                            tmp_vec2.emplace_back(n0);
                        }
                        decode(n0, p, n_nb, tmp_vec2, visitedTable, s, gData, directs, hufNodes);
                        for (unsigned j = 0; j < tmp_vec2.size(); ++j) {
                            auto nb = tmp_vec2[j];
                            if (j + 2 < tmp_vec2.size()) {
                                __builtin_prefetch(gData + (size_t) dim * tmp_vec2[j + 2]);
                            }
                            res_t dst = querier(gData + (size_t) nb * dim);
                            work.emplace_back(dst, nb);
                            if (dst < bestDist) {
                                bestDist = dst;
                                reachBest = 0;
                            }
                        }
                    } else {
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
                if constexpr (IS_COMPRESSED) {
                    const auto adjOff = adjOffsets[g].data();
                    const unsigned row = std::get<2>(e);
                    const unsigned *p = adjVal + adjOff[row];
                    unsigned header = p[0];
                    unsigned nb0 = header & ((1u << 25u) - 1u);
                    unsigned n_follow = header >> 25u;
                    ++p;
                    if (!visitedTable.checkAndSet(nb0 + s)) {
                        __builtin_prefetch(gDatas[l] + (size_t) nb0 * dim, 0, 3);
                        tmp_vec2.emplace_back(nb0);
                    }
                    decode(nb0, p, n_follow, tmp_vec2, visitedTable, s, gDatas[l], directs, hufNodes);
                } else {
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
            record.clear();;
            record.reserve(querier.getRecord().size());
            for(auto x:querier.getRecord()){
                record.emplace_back(x.first,nodes[x.second]);
            }
        }
        // 返回分别是select graph，local traverse global competition 的时间, 单位微秒
        template<bool IS_COMPRESSED=false>
        std::tuple<double,double,double> search_get_detail_time(const vec_t *query, unsigned int K, unsigned gLook,
                                                                   unsigned pLook, unsigned efSearch,
                                                                   std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans,
                                                                   unsigned reach_limit){
            std::tuple<double,double,double> ret;
            Timer timer;
            timer.start();
            static_assert(!IS_COMPRESSED);
            if (reach_limit == 0) {
                reach_limit = REACH_LIMIT;
            }
            __builtin_prefetch(graphCentroids, 0, 3);
            unsigned cpu = sched_getcpu();
            auto &visitedTable = visitedTables[cpu];
            HufDirectNode *directs;
            HufNode *hufNodes;
            if constexpr (IS_COMPRESSED) {
                if (numa_available() != -1) {
                    directs = numa_directs[numa_node_of_cpu(cpu)];
                    hufNodes = numa_hufNodes[numa_node_of_cpu(cpu)];
                } else {
                    directs = glb_directs;
                    hufNodes = glb_hufNodes;
                }
            }
            float *fQuery;
            if constexpr (!std::is_same_v<vec_t, float>) {
                if (dim % 8 == 0) {
                    fQuery = (float *) aligned_alloc(32, sizeof(float) * dim);
                } else {
                    fQuery = (float *) aligned_alloc(16, sizeof(float) * dim);
                }
                for (unsigned i = 0; i < dim; ++i) {
                    fQuery[i] = static_cast<float>(query[i]);
                }
            } else {
                fQuery = const_cast<float *>(query);
            }
            __builtin_prefetch(graphCentroidsPower.data(), 0, 3);
            vector<pair<float, unsigned >> topDist(nGraph);
            for (unsigned i = 0; i < nGraph; ++i) {
                __m128 r = _mm_setzero_ps();
                for (unsigned d = 0; d < dim; d += 4) {
                    __m128 a = _mm_load_ps(graphCentroids + i * dim + d);
                    __m128 b = _mm_load_ps(fQuery + d);
#if defined(__FMA__)
                    r = _mm_fmadd_ps(a, b, r);
#else
                    r = _mm_add_ps(_mm_mul_ps(a, b), r);
#endif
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
    //        std::sort(topDist.begin(), topDist.end());
            if (gLook < nGraph) {
                std::nth_element(topDist.begin(), topDist.begin() + gLook - 1, topDist.end());
                topDist.resize(gLook);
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
            if(topDist.size()>0){scdGraph=topDist[1].second;}
            if (gLook < nGraph) { topDist.resize(gLook); }
            vector<vector<pair<res_t, int>>> works(topDist.size()); // 记录graph中的local id
            // 下面首先计算每个graph中的postlist的距离,记录在每个works中
            typename distance_utils::QueryDistanceComputer<vec_t, res_t, distanceType>::Querier querier(dim, query);
            // QuerierWIthMemory<vec_t, res_t, distanceType> querier(typename distance_utils::QueryDistanceComputer<vec_t, res_t, distanceType>::Querier(dim,query), data, dim);
            unsigned t = 0;
            for (unsigned i = 0; i < topDist.size(); ++i) {
                const auto &g = topDist[i].second;
                unsigned s = graph_to_node_offset[g];
                visitedTable.prefetch(s);
                auto &work = works[i];
                work.reserve(n_postlist_per_graph[g] + 200);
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
                for (unsigned i = 0; i < pLook - 1; ++i) {
                    auto e = q.top();
                    q.pop();
                    if (workTops[e.second] < works[e.second].size()) {
                        q.emplace(works[e.second][workTops[e.second]++].first, e.second);
                    }
                }
                workTops[q.top().second]++;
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

            
            timer.stop();
            std::get<0>(ret) = timer.elapsed_microseconds();
            timer.start();

            std::priority_queue<pair<res_t, int>> glb_cdd; // 大顶堆
            PRIORITY_QUEUE_RESERVE(glb_cdd, efSearch);
            // tuple<res_t, int,int>: distance, idx in topDist, idx in graph
            std::priority_queue<tuple<res_t, int, int>, vector<tuple<res_t, int, int>>, std::greater<tuple<res_t, int, int>>> glb_work; // 小顶堆
            PRIORITY_QUEUE_RESERVE(glb_work, efSearch);
            vector<unsigned> tmp_vec2;
            tmp_vec2.reserve(out_degree + 1);
            vector<const vec_t *> gDatas;
            gDatas.reserve(topDist.size());
            for (unsigned i = 0; i < topDist.size(); ++i) {
                auto g = topDist[i].second;
                const auto *gData = data + (size_t) dim * graph_to_node_offset[g];
                gDatas.emplace_back(gData);
                auto &work = works[i];
                const auto adjVal = adjValues[g].data();
                const auto adjOff = adjOffsets[g].data();
                unsigned s = graph_to_node_offset[g];
                // 此时work按照距离升序排列
                if(topDist.size()>1){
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
                    if constexpr (IS_COMPRESSED) {
                        __builtin_prefetch((const char *) tmp_vec2.data(), 1, 3);
                        const auto *p = adjVal + adjOff[e.second];
                        unsigned n_nb = p[0];
                        unsigned n0 = n_nb & ((1u << 25) - 1);
                        n_nb >>= 25u;
                        ++p;
                        tmp_vec2.clear();
                        if (!visitedTable.checkAndSet(n0 + s)) {
                            __builtin_prefetch(gData + (size_t) dim * n0);
                            tmp_vec2.emplace_back(n0);
                        }
                        decode(n0, p, n_nb, tmp_vec2, visitedTable, s, gData, directs, hufNodes);
                        for (unsigned j = 0; j < tmp_vec2.size(); ++j) {
                            auto nb = tmp_vec2[j];
                            if (j + 2 < tmp_vec2.size()) {
                                __builtin_prefetch(gData + (size_t) dim * tmp_vec2[j + 2]);
                            }
                            res_t dst = querier(gData + (size_t) nb * dim);
                            work.emplace_back(dst, nb);
                            if (dst < bestDist) {
                                bestDist = dst;
                                reachBest = 0;
                            }
                        }
                    } else {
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
            timer.stop();
            std::get<1>(ret) = timer.elapsed_microseconds();
            timer.start();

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
                if constexpr (IS_COMPRESSED) {
                    const auto adjOff = adjOffsets[g].data();
                    const unsigned row = std::get<2>(e);
                    const unsigned *p = adjVal + adjOff[row];
                    unsigned header = p[0];
                    unsigned nb0 = header & ((1u << 25u) - 1u);
                    unsigned n_follow = header >> 25u;
                    ++p;
                    if (!visitedTable.checkAndSet(nb0 + s)) {
                        __builtin_prefetch(gDatas[l] + (size_t) nb0 * dim, 0, 3);
                        tmp_vec2.emplace_back(nb0);
                    }
                    decode(nb0, p, n_follow, tmp_vec2, visitedTable, s, gDatas[l], directs, hufNodes);
                } else {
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
            timer.stop();
            std::get<2>(ret) = timer.elapsed_microseconds();
            visitedTable.reset();
            return ret;
        }

    protected:
        template<typename T1,typename T2,DistanceType T3>
        class QuerierWIthMemory{
        public:
            QuerierWIthMemory(distance_utils::QueryDistanceComputer<T1,T2,T3>::Querier querier, const T1 * data, unsigned dim):querier(querier),data(data),dim(dim){
            }

            T2 operator()(const T1 *px){
                auto ans= querier(px);
                record.emplace_back(ans,((uint64_t)(px-data)) / dim);
                return ans;
            }

            const vector<pair<T2,unsigned>> &getRecord() const{
                return record;
            }
        protected:
            distance_utils::QueryDistanceComputer<T1,T2,T3>::Querier querier;
            const T1 * data;
            unsigned dim;
            vector<pair<T2,unsigned>> record; 
        };
            vector<unsigned> exter_to_inter_id;
            vector<unsigned> exter_to_graph;
    };
};

template<typename vec_t,typename res_t,DistanceType distanceType>
void run(const string &dataFilename,const string &indexFilename,const string &queryFilename,const string &gtFilename){
    unsigned nq,maxK,dim;
    vector<vec_t> query;
    vector<unsigned> gts;
    {
        std::ifstream qin(queryFilename, std::ios::binary);
        qin.read((char *)&nq, 4);
        qin.read((char *)&dim, 4);
        query.resize((size_t)nq * dim);
        qin.read((char *)query.data(), sizeof(vec_t) * (size_t)nq * dim);
        std::ifstream gin(gtFilename, std::ios::binary);
        unsigned gtNq;
        gin.read((char *)&gtNq, 4);
        gin.read((char *)&maxK, 4);
        std::vector<int> tmp;
        gts.resize((size_t)gtNq * maxK);
        gin.read((char *)gts.data(), sizeof(int) * gts.size());
        if(gtNq != nq){
            std::cerr << "gtNq != nq" << std::endl;
            exit(-1);
        }
    }
    final_ns::Analyst<vec_t, res_t, distanceType> analyst(dataFilename, indexFilename);
    std::cout<<"init analyst done"<<std::endl;

    unsigned efSearch=300;
    unsigned glook=10;
    unsigned pLook=glook*5;
    unsigned reach_limit=7;
    vector<unsigned> graph_count_gt;
    graph_count_gt.resize(analyst.nGraph);
    auto make_graph_count_gt = [&](const unsigned *gt, unsigned K){
        graph_count_gt.resize(analyst.nGraph,0);
        std::fill(graph_count_gt.begin(),graph_count_gt.end(),0);
        for(unsigned i=0;i<K;++i){
            graph_count_gt[analyst.exter_to_graph[gt[i]]]++;
        }
    };
    vector<pair<unsigned,unsigned>> gt_cal_ingraph;
    vector<pair<unsigned,unsigned>> gt_ans_ingraph;
    unsigned nProfile = 1000;
    for(unsigned i=0;i<std::min(nProfile,nq);++i){
        vector<pair<res_t,unsigned>> record;
        const vec_t *q=query.data() + (size_t)i * dim;
        const unsigned *gt=gts.data() + (size_t)i * maxK;
        make_graph_count_gt(gt,maxK);
        std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> ans;
        analyst.search(q,maxK,glook,pLook,efSearch,ans,reach_limit,record);
        vector<unsigned> count(analyst.nGraph,0);
        for(auto x:record){
            count[analyst.exter_to_graph[x.second]]++;
        }
        for(unsigned j=0;j<analyst.nGraph;++j){
            if(graph_count_gt[j] || count[j]){gt_cal_ingraph.emplace_back(graph_count_gt[j],count[j]);}
        }
        std::fill(count.begin(),count.end(),0);
        PRIORITY_QUEUE_TRAVERSE_AND_DELETE(ans,e,{
            count[analyst.exter_to_graph[e.second]]++;
        });
        for(unsigned j=0;j<analyst.nGraph;++j){
            if(count[j] || graph_count_gt[j]){gt_ans_ingraph.emplace_back(graph_count_gt[j],count[j]);}
        }
    }
    unsigned width,height;
    width=450;
    height=370;
    // std::cin>>width>>height;
    plt::backend("Agg");
    plt::figure();
    plt::figure_size(width, height);
    vector<int> xs, ys;
    xs.reserve(gt_cal_ingraph.size());
    ys.reserve(gt_cal_ingraph.size());
    for (const auto &p : gt_cal_ingraph) {
        xs.emplace_back((int) p.first);
        ys.emplace_back((int) p.second);
    }
    plt::scatter(xs, ys, 1, {{"color","blue"}});
    plt::xlabel("#Groundtruth per Graph", {{"fontsize","14"}});
    plt::ylabel("#Computation per Graph", {{"fontsize","14"}});
    // plt::title("GT vs CAL in Graph");
    plt::tight_layout();
    plt::save("/home/xuyifei/projects/bi_index/benchmark-python/gt_cal_distribution_deep100m.png");

    {
        std::ofstream fout("/home/xuyifei/projects/bi_index/benchmark-python/gt_cal_distribution_deep100m.txt");
        fout<<gt_cal_ingraph.size()<<std::endl;
        for (const auto &p : gt_cal_ingraph) {
            fout << p.first << " " << p.second << std::endl;
        }
    }

    plt::figure();
    plt::figure_size(500, 380);
    xs.clear();
    ys.clear();
    for (const auto &p : gt_ans_ingraph) {
        xs.emplace_back((int) p.first);
        ys.emplace_back((int) p.second);
    }
    plt::scatter(xs, ys, 5, {{"color","red"}});
    plt::xlabel("GT", {{"fontsize","12"}});
    plt::ylabel("ANS", {{"fontsize","12"}});
    plt::title("GT vs ANS in Graph", {{"fontsize","12"}});
    plt::tight_layout();
    plt::save("/home/xuyifei/projects/bi_index/benchmark-python/gt_ans_distribution.png");
}

template<typename vec_t,typename res_t,DistanceType distanceType>
void run_time(const string &dataFilename,const string &indexFilename,const string &queryFilename,const string &gtFilename){
    unsigned nq,maxK,dim;
    vector<vec_t> query;
    vector<unsigned> gts;
    {
        std::ifstream qin(queryFilename, std::ios::binary);
        qin.read((char *)&nq, 4);
        qin.read((char *)&dim, 4);
        query.resize((size_t)nq * dim);
        qin.read((char *)query.data(), sizeof(vec_t) * (size_t)nq * dim);
        std::ifstream gin(gtFilename, std::ios::binary);
        unsigned gtNq;
        gin.read((char *)&gtNq, 4);
        gin.read((char *)&maxK, 4);
        std::vector<int> tmp;
        gts.resize((size_t)gtNq * maxK);
        gin.read((char *)gts.data(), sizeof(int) * gts.size());
        if(gtNq != nq){
            std::cerr << "gtNq != nq" << std::endl;
            exit(-1);
        }
    }
    final_ns::Analyst<vec_t, res_t, distanceType> analyst(dataFilename, indexFilename);
    std::cout<<"init analyst done"<<std::endl;

    unsigned     K=10;
    // unsigned efSearch=300;
    // unsigned glook=13;
    // unsigned reach_limit=8;
    
    for(auto &p:std::vector<std::vector<int>>{{36,6,3},{48,7,4},{85,8,5},{140,9,7},{300,13,8}}){
        unsigned efSearch=p[0],glook=p[1],reach_limit=p[2];
        unsigned pLook=glook*5;
        vector<vector<int>> ans(nq);
        std::vector<std::tuple<double,double,double>> times;
        for(unsigned i=0;i<nq;++i){
            const vec_t *q=query.data() + (size_t)i * dim;
            const unsigned *gt=gts.data() + (size_t)i * maxK;
            std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> res;
            auto t = analyst.search_get_detail_time(q,K,glook,pLook,efSearch,res,reach_limit);
            times.emplace_back(t);
            PRIORITY_QUEUE_TRAVERSE_AND_DELETE(res, e, {
                        ans[i].emplace_back(e.second);
                    });
        }
        RecallEvaluator evaluator(gtFilename);
        auto rec = evaluator.evaluate(K,ans);
        std::cout<<"recall@"<<K<<":"<<rec<<std::endl;
        double t1=0,t2=0,t3=0;
        for(auto x:times){
            t1+=std::get<0>(x);
            t2+=std::get<1>(x);
            t3+=std::get<2>(x);
        }
        t1/=nq;
        t2/=nq;
        t3/=nq;
        std::cout<<"t1:"<<t1<<" t2:"<<t2<<" t3:"<<t3<<std::endl;
    }
    // std::string txtfilename = "/home/xuyifei/projects/bi_index/benchmark-python/sift1b_search_time_details.txt";
    // std::ofstream fout(txtfilename);
    // fout<<nq<<std::endl;
    // for(auto x:times){
    //     fout<<std::get<0>(x)<<" "<<std::get<1>(x)<<" "<<std::get<2>(x)<<std::endl;
    // }
    // std::cout<<"done: "<<txtfilename<<std::endl;
}

int main() {
    string dataFilename = "/data1/xuyifei/ann_data/sift1b/base.1B.u8bin";
    string indexFilename = "/data1/xuyifei/ann_data/bi_index_data/final_sift1b/index1.bin";
    string queryFilename = "/home/xuyifei/ann_data/sift1b/bigann_query.bin";
    string gtFilename = "/home/xuyifei/ann_data/sift1b/idx_1000M.bin";
    // string dataFilename = "/data1/xuyifei/ann_data/sift100m/base.fbin";
    // string indexFilename = "/data1/xuyifei/ann_data/bi_index_data/final_sift100m/index1.bin";
    // string queryFilename = "/data1/xuyifei/ann_data/sift100m/query.fbin";
    // string gtFilename = "/data1/xuyifei/ann_data/sift100m/groundtruth.ibin";
    // run<float,float,DistanceType::l2>(dataFilename,indexFilename,queryFilename,gtFilename);
    run_time<uint8_t,int,DistanceType::l2>(dataFilename,indexFilename,queryFilename,gtFilename);
    return 0;
}
