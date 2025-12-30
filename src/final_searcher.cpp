//
// Created by xuyifei on 25-9-30.
//
#define  __IMM__

#include "distance_utils.h"

#undef __IMM__

#include <omp.h>
#include <fstream>
#include <immintrin.h>
#include "final.h"
#include "graph_searcher.h"
#include "common_utils.h"
#include "evaluator.h"
#include "random_utils.h"

namespace final_ns {
    constexpr unsigned REACH_LIMIT = 8;

    using std::tuple;

    template<typename vec_t, typename res_t, DistanceType distanceType>
    IndexSearcher<vec_t, res_t, distanceType>::IndexSearcher(const std::string &dataFilename,
                                                             const std::string &indexFilename) {
        Timer timer;
        timer.start();
        // load index
        {
            std::ifstream in(indexFilename, std::ios::binary);
            auto read = [&in](auto &x) {
                in.read((char *) &x, sizeof(x));
            };
            read(nGraph);
            align16_nGraph = NUM_ITER(nGraph, 16) * 16;
            read(n);
            read(dim);
            read(out_degree);
            read(n_total_postlist);
            read(is_compressed);
            std::cout << "is_compressed: " << is_compressed << std::endl;
            graph_to_node_offset.resize(nGraph + 1);
            graph_to_node_offset[0] = 0;
            for (unsigned i = 0; i < nGraph; ++i) {
                unsigned t;
                read(t);
                graph_to_node_offset[i + 1] = graph_to_node_offset[i] + t;
            }
            assert(graph_to_node_offset.back() == n);
            n_postlist_per_graph.resize(nGraph);
            in.read((char *) n_postlist_per_graph.data(), sizeof(unsigned) * nGraph);
            nodes.resize(n);
            in.read((char *) nodes.data(), sizeof(unsigned) * n);

            graphCentroids = (float *) aligned_alloc(64, nGraph * dim * sizeof(float));
            in.read((char *) graphCentroids, sizeof(float) * nGraph * dim);
//            adjs.resize(nGraph);
            adjValues.resize(nGraph);
            adjOffsets.resize(nGraph);
            size_t tmp_c = 0;
            for (unsigned i = 0; i < nGraph; ++i) {
                adjOffsets[i].resize(graph_to_node_offset[i + 1] - graph_to_node_offset[i] + 1);
                in.read((char *) adjOffsets[i].data(), sizeof(unsigned) * adjOffsets[i].size());
                adjValues[i].reserve(adjOffsets[i].back() + 8);
                adjValues[i].resize(adjOffsets[i].back());
                in.read((char *) adjValues[i].data(), adjValues[i].size() * sizeof(unsigned));
                tmp_c += adjOffsets[i].back();
            }
            if (!is_compressed) {
                std::cout << "average out degree: " << tmp_c / n << std::endl;
            }
            graphCentroidsPower.resize(nGraph);
#pragma omp parallel for
            for (unsigned i = 0; i < nGraph; ++i) {
                float p = 0.0;
                for (unsigned j = 0; j < dim; ++j) {
                    p += graphCentroids[i * dim + j] * graphCentroids[i * dim + j];
                }
                graphCentroidsPower[i] = p;
            }
            eps_by_sec_graph.resize(nGraph * nGraph);
            in.read((char *) eps_by_sec_graph.data(), eps_by_sec_graph.size() * sizeof(unsigned));
            unsigned t;
            read(t);
            eps_by_sec_graph_pst_linear.resize(t);
            in.read((char *) eps_by_sec_graph_pst_linear.data(), sizeof(unsigned) * t);
            if (is_compressed) {
                read(directs_size);
                glb_directs = (HufDirectNode *) aligned_alloc(64, sizeof(HufDirectNode) * directs_size);
                in.read((char *) glb_directs, sizeof(HufDirectNode) * directs_size);
                read(hufNodes_size);
                glb_hufNodes = (HufNode *) aligned_alloc(64, sizeof(HufNode) * hufNodes_size);
                in.read((char *) glb_hufNodes, sizeof(HufNode) * hufNodes_size);
                if (numa_available() != -1) { // 支持numa架构
                    numa_directs = (HufDirectNode **) aligned_alloc(64,
                                                                    sizeof(HufDirectNode *) * (numa_max_node() + 1));
                    numa_hufNodes = (HufNode **) aligned_alloc(64, sizeof(HufNode *) * (numa_max_node() + 1));
                    for (unsigned i = 0; i < numa_max_node() + 1; ++i) {
                        numa_directs[i] = (HufDirectNode *) numa_alloc_onnode(sizeof(HufDirectNode) * directs_size, i);
                        numa_hufNodes[i] = (HufNode *) numa_alloc_onnode(sizeof(HufNode) * hufNodes_size, i);
                        memcpy(numa_directs[i], glb_directs, sizeof(HufDirectNode) * directs_size);
                        memcpy(numa_hufNodes[i], glb_hufNodes, sizeof(HufNode) * hufNodes_size);
                    }
                }
            }
            in.read((char *) &t, 1);
            if (!in.eof()) {
                std::cerr << "this should end here" << std::endl;
                throw std::runtime_error("this should end here");
            }
        }
        assert(graph_to_node_offset.back() == n);
        // load data
        {
            data = (vec_t *) aligned_alloc(32, sizeof(vec_t) * n * dim);
            std::ifstream in(dataFilename, std::ios::binary);
            vector<unsigned> tmp(n);
            for (unsigned i = 0; i < n; ++i) {
                tmp[nodes[i]] = i;
            }
            if (dataFilename.ends_with("bin")) {
                unsigned t;
                in.read((char *) &t, 4);
                if (t != n) {
                    std::cout << "n in index file: " << t << ", n in data file: " << n << ". We use " << n << std::endl;
                }
                in.read((char *) &t, 4);
                if (t != dim) {
                    throw std::runtime_error("dim in index file does not match with data file");
                }
                unsigned bf = 256 * omp_get_max_threads();
                vector<vec_t> buffer(bf * dim);
                for (unsigned i = 0; i < n; i += bf) {
                    unsigned s = std::min(n, i + bf);
                    in.read((char *) buffer.data(), sizeof(vec_t) * (s - i) * dim);
#pragma omp parallel for schedule(static, 256)
                    for (unsigned j = i; j < s; ++j) {
                        memcpy(data + (size_t) tmp[j] * dim, buffer.data() + (j - i) * dim, sizeof(vec_t) * dim);
                    }
                }
            } else if (dataFilename.ends_with("vecs")) {
                unsigned t;
                in.read((char *) &t, 4);
                if (t != dim) {
                    throw std::runtime_error("dim in index file does not match with data file");
                }
                in.seekg(0, in.beg);
                for (size_t i = 0; i < n; ++i) {
                    in.seekg(4, in.cur);
                    in.read((char *) (data + (size_t) tmp[i] * dim), sizeof(vec_t) * dim);
                }
                in.read((char *) &t, 1);
                if (!in.eof()) {
                    throw std::runtime_error("n in index file does not match with data file");
                }
            }
        }
        unsigned maxGraph = n_total_postlist;
        for (unsigned i = 0; i < nGraph; ++i) {
            maxGraph = std::max(maxGraph, graph_to_node_offset[i + 1] - graph_to_node_offset[i]);
        }
        visitedTables = (VisitedTableNUM *) malloc(sizeof(VisitedTableNUM) * omp_get_num_procs());
        for (unsigned i = 0; i < omp_get_max_threads(); ++i) {
            new(visitedTables + i) VisitedTableNUM(n, numa_node_of_cpu(i)); // 这里是n
        }
        timer.stop();
        std::cout << "load done, time: " << timer.formatted_time() << std::endl;
    }

    template<typename vec_t, typename res_t, DistanceType distanceType>
    void
    IndexSearcher<vec_t, res_t, distanceType>::postlistGraphSearch(const vec_t *query, unsigned int K, unsigned gLook,
                                                                   unsigned pLook, unsigned efSearch,
                                                                   std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans,
                                                                   unsigned reach_limit) {
        if (reach_limit <= 2 * REACH_LIMIT) {
            if (is_compressed) {
                _postlistGraphSearch<true>(query, K, gLook, pLook, efSearch, ans, reach_limit);
            } else {
                _postlistGraphSearch<false>(query, K, gLook, pLook, efSearch, ans, reach_limit);
            }
        } else {
            if (is_compressed) {
                _postlistGraphSearchLargeLimit<true>(query, K, gLook, pLook, efSearch, ans, reach_limit);
            } else {
                _postlistGraphSearchLargeLimit<false>(query, K, gLook, pLook, efSearch, ans, reach_limit);
            }
        }
    }


    template<typename vec_t, typename res_t, DistanceType distanceType>
    void IndexSearcher<vec_t, res_t, distanceType>::graphSearch(const vec_t *query, unsigned int K, unsigned efSearch,
                                                                unsigned gLook,
                                                                std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans,
                                                                unsigned reach_limit) {
        if (reach_limit <= 2 * REACH_LIMIT) {
            if (is_compressed) {
                _graphSearch<true>(query, K, efSearch, gLook, ans, reach_limit);
            } else {
                _graphSearch<false>(query, K, efSearch, gLook, ans, reach_limit);
            }
        } else {
            if (is_compressed) {
                _graphSearchLargeLimit<true>(query, K, efSearch, gLook, ans, reach_limit);
            } else {
                _graphSearchLargeLimit<false>(query, K, efSearch, gLook, ans, reach_limit);
            }
        }
    }


    template<typename vec_t, typename res_t, DistanceType distanceType>
    template<bool IS_COMPRESSED>
    void
    IndexSearcher<vec_t, res_t, distanceType>::_postlistGraphSearch(const vec_t *query, unsigned int K, unsigned gLook,
                                                                    unsigned pLook, unsigned efSearch,
                                                                    std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans,
                                                                    unsigned reach_limit) {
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
    }

    template<typename vec_t, typename res_t, DistanceType distanceType>
    template<bool IS_COMPRESSED>
    void
    IndexSearcher<vec_t, res_t, distanceType>::_postlistGraphSearchLargeLimit(const vec_t *query, unsigned int K,
                                                                              unsigned gLook,
                                                                              unsigned pLook, unsigned efSearch,
                                                                              std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans,
                                                                              unsigned reach_limit) {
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
        if(topDist.size()>1){scdGraph=topDist[1].second;}
        if (gLook < nGraph) { topDist.resize(gLook); }
        vector<vector<pair<res_t, int>>> works(topDist.size()); // 记录graph中的local id
        // 下面首先计算每个graph中的postlist的距离,记录在每个works中
        typename distance_utils::QueryDistanceComputer<vec_t, res_t, distanceType>::Querier querier(dim, query);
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
        vector<std::priority_queue<pair<res_t, int>>> local_exploreds(topDist.size()); // 大顶堆
        vector<std::priority_queue<pair<res_t, int>, vector<pair<res_t, int>>, std::greater<>>> local_workq(
                topDist.size()); // 小顶堆
        vector<unsigned> tmp_vec2;
        tmp_vec2.reserve(out_degree + 1);
        vector<const vec_t *> gDatas;
        gDatas.reserve(topDist.size());
        std::vector<tuple<res_t, int, int>> glb_work_list;
        glb_work_list.reserve(topDist.size() * reach_limit * K + efSearch);
        for (unsigned i = 0; i < topDist.size(); ++i) {
            auto g = topDist[i].second;
            const auto *gData = data + (size_t) dim * graph_to_node_offset[g];
            gDatas.emplace_back(gData);
            auto &workq = local_workq[i];
            for (auto e: works[i]) {
                workq.emplace(e);
            }
            auto &expd = local_exploreds[i];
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
                    ep = eps_by_sec_graph_pst_linear[t + works[i][0].second - 0x8000'0000];
                    if (ep == ~0u) {
                        ep = eps_by_sec_graph_pst_linear[t + works[i][1].second - 0x8000'0000];
                    }
                }
                if (ep != ~0u && !visitedTable.checkAndSet(ep + s)) {
                    res_t dst = querier(gData + ep * dim);
                    workq.emplace(dst, ep);
                }
            }
            res_t bestDist = workq.top().first;
            unsigned reachBest = 0;
            while (!workq.empty() && reachBest < reach_limit) {
                auto e = workq.top();
                if (expd.size() >= 2 * reach_limit && e.first > expd.top().first) { break; }
                workq.pop();
                if (expd.size() >= 2 * reach_limit) {
                    auto e1 = expd.top();
                    e1.second += s;
                    PRIORITY_QUEUE_MAINTAIN_TOP_K(glb_cdd, e1, efSearch);
                    expd.pop();
                }
                expd.emplace(e);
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
                        if (expd.size() < 2 * reach_limit || dst < expd.top().first) {
                            workq.emplace(dst, nb);
                            if (dst < bestDist) {
                                bestDist = dst;
                                reachBest = 0;
                            }
                        } else {
                            if (glb_cdd.size() < efSearch) {
                                glb_cdd.emplace(dst, nb + s);
                                glb_work_list.emplace_back(dst, i, nb);
//                                glb_work.emplace(dst,i,nb);
                            } else if (glb_cdd.top().first > dst) {
                                glb_cdd.pop();
                                glb_cdd.emplace(dst, nb + s);
                                glb_work_list.emplace_back(dst, i, nb);
//                                glb_work.emplace(dst,i,nb);
                            }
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
                            if (expd.size() < 2 * reach_limit || dst < expd.top().first) {
                                workq.emplace(dst, nb);
                                if (dst < bestDist) {
                                    bestDist = dst;
                                    reachBest = 0;
                                }
                            } else {
                                if (glb_cdd.size() < efSearch) {
                                    glb_cdd.emplace(dst, nb + s);
                                    glb_work_list.emplace_back(dst, i, nb);
//                                    glb_work.emplace(dst,i,nb);
                                } else if (glb_cdd.top().first > dst) {
                                    glb_cdd.pop();
                                    glb_cdd.emplace(dst, nb + s);
                                    glb_work_list.emplace_back(dst, i, nb);
//                                    glb_work.emplace(dst,i,nb);
                                }
                            }
                        }
                    }
                }
                ++reachBest;
            }
            // 下面开始向glb_cdd添加数据
            PRIORITY_QUEUE_TRAVERSE_AND_DELETE(expd, e, {
                e.second += s;
                PRIORITY_QUEUE_MAINTAIN_TOP_K(glb_cdd, e, efSearch);
            });
        }
        // 把local work添加进glb_cdd和glb_work
        for (unsigned i = 0; i < topDist.size(); ++i) {
            auto &workq = local_workq[i];
            auto g = topDist[i].second;
            unsigned s = graph_to_node_offset[g];
            if (glb_cdd.size() >= efSearch) {
                while (!workq.empty()) {
                    auto e = workq.top();
                    if (e.first > glb_cdd.top().first) { break; }
                    workq.pop();
                    glb_cdd.pop();
                    glb_cdd.emplace(e.first, e.second + s);
                    glb_work.emplace(e.first, i, e.second);
                }
            } else {
                PRIORITY_QUEUE_TRAVERSE_AND_DELETE(workq, e, {
                    if (glb_cdd.size() < efSearch) {
                        glb_cdd.emplace(e.first, e.second + s);
                        glb_work.emplace(e.first, i, e.second);
                    } else if (glb_cdd.top().first > e.first) {
                        glb_cdd.pop();
                        glb_cdd.emplace(e.first, e.second + s);
                        glb_work.emplace(e.first, i, e.second);
                    }
                })
            }
        }
        {
            auto lmt = glb_cdd.top().first;
            for (auto &e: glb_work_list) {
                if (std::get<0>(e) < lmt) {
                    glb_work.emplace(e);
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
                if (glb_cdd.size() < efSearch || dst < glb_cdd.top().first) {
                    auto e1 = std::make_pair(dst, nb + s);
                    if (glb_cdd.size() >= efSearch) {
                        glb_cdd.pop();
                    }
                    glb_cdd.emplace(e1);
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
    }

    template<typename vec_t, typename res_t, DistanceType distanceType>
    template<bool IS_COMPRESSED>
    void
    IndexSearcher<vec_t, res_t, distanceType>::_graphSearch(const vec_t *query, unsigned int K, unsigned int efSearch,
                                                            unsigned int gLook,
                                                            std::priority_queue<std::pair<res_t, unsigned int>, std::vector<std::pair<res_t, unsigned int>>, std::less<std::pair<res_t, unsigned int>>> &ans,
                                                            unsigned reach_limit) {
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
        distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier topQuerier(dim, fQuery);
        vector<pair<float, int>> topDist(nGraph);
        for (unsigned i = 0; i < nGraph; ++i) {
            __m128 r = _mm_setzero_ps();
            for (unsigned d = 0; d < dim; d += 4) {
                r = _mm_fmadd_ps(_mm_load_ps(graphCentroids + i * dim + d), _mm_load_ps(fQuery + d), r);
            }
            r = _mm_hadd_ps(r, r);
            r = _mm_hadd_ps(r, r);
            float t;
            _mm_store_ss(&t, r);
            topDist[i].first = graphCentroidsPower[i] - 2 * t;
            topDist[i].second = i;
        }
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
        if (topDist.size() > 1) { scdGraph = topDist[1].second; }
        vector<vector<pair<res_t, int>>> works(topDist.size());
        vector<unsigned> tmp_vec2;
        tmp_vec2.reserve(out_degree);
        vector<pair<res_t, int>> tmp_vec;
        tmp_vec.reserve(K + 1);
        std::priority_queue<pair<res_t, int>> glb_cdd(std::less<pair<res_t, int>>(), std::move(tmp_vec),
                                                      std::allocator<pair<res_t, int>>()); // 大顶堆
        std::priority_queue<res_t> glb_tile;
        // tuple<res_t, int,int>: distance, idx in topDist, idx in graph
        vector<tuple<res_t, int, int>> tmp_vec_1;
        tmp_vec_1.reserve(efSearch);
        std::priority_queue<tuple<res_t, int, int>, vector<tuple<res_t, int, int>>, std::greater<tuple<res_t, int, int>>> glb_work(
                std::greater<tuple<res_t, int, int>>(), std::move(tmp_vec_1),
                std::allocator<tuple<res_t, int, int>>()); // 小顶堆
        __builtin_prefetch(data + (size_t) dim * graph_to_node_offset[fstGraph], 0, 3);
        vector<const vec_t *> gDatas;
        gDatas.reserve(topDist.size());
        vector<pair<res_t, int>> glb_cdd_list;
        glb_cdd_list.reserve(topDist.size() * out_degree * 10);
        typename distance_utils::QueryDistanceComputer<vec_t, res_t, distanceType>::Querier querier(dim, query);
        for (unsigned i = 0; i < topDist.size(); ++i) {
            auto g = topDist[i].second;
            unsigned s = graph_to_node_offset[g];
            visitedTable.prefetch(s);
            auto gData = data + (size_t) dim * s;
            gDatas.emplace_back(gData);
            auto &work = works[i];
            work.reserve(n_postlist_per_graph[g] + 200);
            const auto adjVal = adjValues[g].data();
            const auto adjOff = adjOffsets[g].data();
            for (unsigned j = 0; j < n_postlist_per_graph[g]; ++j) {
                float dst = querier(gData + (size_t) dim * j);
                work.emplace_back(dst, j);
                visitedTable.set(s + j);
            }
            {
                unsigned ep;
                if (i == 0) {
                    if (topDist.size() > 1) { ep = eps_by_sec_graph[g * nGraph + scdGraph]; }
                } else {
                    ep = eps_by_sec_graph[g * nGraph + fstGraph];
                    if (ep == ~0u && i > 1) {
                        ep = eps_by_sec_graph[g * nGraph + scdGraph];
                    }
                }
                if (ep >= 0x8000'0000 && ep != ~0u) {
                    ep = eps_by_sec_graph_pst_linear[ep + std::min_element(work.begin(), work.end())->second -
                                                     0x8000'0000];
                }
                if (ep != ~0u && !visitedTable.checkAndSet(ep + s)) {
                    res_t dst = querier(gData + ep * dim);
                    work.emplace_back(dst, ep);
                }
            }
            res_t bestDist = std::numeric_limits<res_t>::max();
            unsigned best_local_id = ~0u;
            unsigned reachBest = 0;
            while (!work.empty() && reachBest < reach_limit) {
                auto it = std::min_element(work.begin(), work.end());
                auto e = *it;
                if (std::distance(work.begin(), it) != work.size() - 1) {
                    *it = work.back();
                }
                work.pop_back();
                __builtin_prefetch((const char *) tmp_vec2.data(), 1, 3);
                tmp_vec2.clear();
                if constexpr (IS_COMPRESSED) {
                    const unsigned *p = adjVal + adjOff[e.second];
                    unsigned header = p[0];
                    unsigned nb0 = header & ((1u << 25u) - 1u);
                    unsigned n_follow = header >> 25u;
                    ++p;
                    if (!visitedTable.checkAndSet(nb0 + s)) {
                        tmp_vec2.emplace_back(nb0);
                        __builtin_prefetch((const char *) (gData + (size_t) nb0 * dim), 0, 3);
                    }
                    decode(nb0, p, n_follow, tmp_vec2, visitedTable, s, gData, directs, hufNodes);
                } else {
                    for (unsigned j = adjOff[e.second]; j < adjOff[e.second + 1]; ++j) {
                        auto nb = adjVal[j];
                        if (!visitedTable.checkAndSet(nb + s)) {
                            tmp_vec2.emplace_back(nb);
                            if (tmp_vec2.size() <= 2) {
                                __builtin_prefetch((const char *) (gData + (size_t) nb * dim), 0, 3);
                            }
                        }
                    }
                }
                for (auto j = 0; j < tmp_vec2.size(); ++j) {
                    const auto nb = tmp_vec2[j];
                    assert(nb + s < graph_to_node_offset[g + 1]);
                    if (j + 2 < tmp_vec2.size()) {
                        __builtin_prefetch((const char *) (gData + (size_t) tmp_vec2[j + 2] * dim), 0, 3);
                    }
                    res_t dst = querier(gData + (size_t) nb * dim);
                    work.emplace_back(dst, nb);
                    if (dst < bestDist) {
                        bestDist = dst;
                        best_local_id = nb;
                        reachBest = 0;
                    }
                }
                ++reachBest;
                e.second += s;
                glb_cdd_list.emplace_back(e);
            }
        }
        for (unsigned i = 0; i < topDist.size(); ++i) {
            auto g = topDist[i].second;
            auto &work = works[i];
            unsigned s = graph_to_node_offset[g];
            for (const auto &x: work) {
                glb_cdd_list.emplace_back(x.first, x.second + s);
            }
        }
        if (glb_cdd_list.size() > efSearch) {
            std::nth_element(glb_cdd_list.data(), glb_cdd_list.data() + efSearch,
                             glb_cdd_list.data() + glb_cdd_list.size());
            glb_cdd_list.resize(efSearch);
        }
        if (glb_cdd_list.size() > K) {
            std::nth_element(glb_cdd_list.data(), glb_cdd_list.data() + K,
                             glb_cdd_list.data() + glb_cdd_list.size());
            for (unsigned i = 0; i < K; ++i) {
                glb_cdd.emplace(glb_cdd_list[i]);
            }
            if (eta > 0) {
                res_t r0 = glb_cdd.top().first * (1 + eta);
                for (unsigned i = K; i < glb_cdd_list.size(); ++i) {
                    if (glb_cdd_list[i].first < r0) { glb_tile.emplace(glb_cdd_list[i].first); }
                }
            } else {
                for (unsigned i = K; i < glb_cdd_list.size(); ++i) {
                    glb_tile.emplace(glb_cdd_list[i].first);
                }
            }
        } else {
            for (auto x: glb_cdd_list) {
                glb_cdd.emplace(x);
            }
        }
        res_t lmt = std::numeric_limits<res_t>::max();
        if (eta > 0 && glb_cdd.size() >= K) {
            lmt = glb_cdd.top().first * (1 + eta);
        }
        if (glb_tile.size() >= (int) efSearch - (int) K) {
            lmt = std::min(lmt, (res_t) (glb_tile.top()));
        }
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
            if (std::get<0>(e) >= lmt) { break; }
            glb_work.pop();
            unsigned l = std::get<1>(e);
            unsigned g = topDist[l].second;
            unsigned s = graph_to_node_offset[g];
            const auto adjVal = adjValues[g].data();

            __builtin_prefetch(tmp_vec2.data(), 1, 3);
            tmp_vec2.clear();
            if constexpr (IS_COMPRESSED) {
                const unsigned row = std::get<2>(e);
                const unsigned *p = adjVal + adjOffsets[g][row];
                unsigned header = p[0];
                unsigned nb0 = header & ((1u << 25u) - 1u);
                unsigned n_follow = header >> 25u;
                ++p;
                if (!visitedTable.checkAndSet(nb0 + s)) {
                    tmp_vec2.emplace_back(nb0);
                    __builtin_prefetch(gDatas[l] + (size_t) nb0 * dim, 0, 3);
                }
                decode(nb0, p, n_follow, tmp_vec2, visitedTable, s, gDatas[l], directs, hufNodes);
            } else {
                unsigned t1 = adjOffsets[g][std::get<2>(e) + 1];
                for (unsigned j = adjOffsets[g][std::get<2>(e)]; j < t1; ++j) {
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
                const auto nb = tmp_vec2[j];
                if (j + 2 < tmp_vec2.size()) {
                    __builtin_prefetch(gDatas[l] + (size_t) tmp_vec2[j + 2] * dim, 0, 3);
                }
                res_t dst = querier(gDatas[l] + (size_t) nb * dim);
                if (dst < lmt) {
                    if (glb_cdd.size() < K) {
                        glb_cdd.emplace(dst, nb + s);
                        glb_work.emplace(dst, l, nb);
                        if (eta > 0 && glb_cdd.size() == K) {
                            lmt = std::min(lmt, (res_t) ((1 + eta) * glb_cdd.top().first));
                        }
                    } else if (dst < glb_cdd.top().first) {
                        glb_cdd.emplace(dst, nb + s);
                        auto x = glb_cdd.top().first;
                        glb_cdd.pop();
                        if (eta > 0) {
                            lmt = std::min(lmt, (res_t) ((1 + eta) * glb_cdd.top().first));
                        }
                        if (eta == 0 || x < lmt) {
                            if (glb_tile.size() < efSearch - K) {
                                glb_tile.emplace(x);
                            } else if (x < glb_tile.top()) {
                                glb_tile.emplace(x);
                                glb_tile.pop();
                                lmt = std::min(lmt, glb_tile.top());
                            }
                        }
                        glb_work.emplace(dst, l, nb);
                    }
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
    }

    template<typename vec_t, typename res_t, DistanceType distanceType>
    template<bool IS_COMPRESSED>
    void
    IndexSearcher<vec_t, res_t, distanceType>::_graphSearchLargeLimit(const vec_t *query, unsigned int K,
                                                                      unsigned int efSearch,
                                                                      unsigned int gLook,
                                                                      std::priority_queue<std::pair<res_t, unsigned int>, std::vector<std::pair<res_t, unsigned int>>, std::less<std::pair<res_t, unsigned int>>> &ans,
                                                                      unsigned reach_limit) {
        // todo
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
        distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier topQuerier(dim, fQuery);
        vector<pair<float, int>> topDist(nGraph);
        for (unsigned i = 0; i < nGraph; ++i) {
            __m128 r = _mm_setzero_ps();
            for (unsigned d = 0; d < dim; d += 4) {
                r = _mm_fmadd_ps(_mm_load_ps(graphCentroids + i * dim + d), _mm_load_ps(fQuery + d), r);
            }
            r = _mm_hadd_ps(r, r);
            r = _mm_hadd_ps(r, r);
            float t;
            _mm_store_ss(&t, r);
            topDist[i].first = graphCentroidsPower[i] - 2 * t;
            topDist[i].second = i;
        }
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
        if(topDist.size()>1){scdGraph=topDist[1].second;}
        vector<std::priority_queue<pair<res_t, int>, vector<pair<res_t, int>>, std::greater<>>> local_works(
                topDist.size()); // 小顶堆
        vector<std::priority_queue<pair<res_t, int>>> local_explored(topDist.size()); // 大顶堆
        vector<unsigned> tmp_vec2;
        tmp_vec2.reserve(out_degree);
        vector<pair<res_t, int>> tmp_vec;
        tmp_vec.reserve(K + 1);
        std::priority_queue<pair<res_t, int>> glb_cdd(std::less<pair<res_t, int>>(), std::move(tmp_vec),
                                                      std::allocator<pair<res_t, int>>()); // 大顶堆
//        std::priority_queue<res_t> glb_tile;
        // tuple<res_t, int,int>: distance, idx in topDist, idx in graph
        vector<tuple<res_t, int, int>> tmp_vec_1;
        tmp_vec_1.reserve(efSearch);
        // distance, topDist_index, local_id
        std::priority_queue<tuple<res_t, int, int>, vector<tuple<res_t, int, int>>, std::greater<tuple<res_t, int, int>>> glb_work(
                std::greater<tuple<res_t, int, int>>(), std::move(tmp_vec_1),
                std::allocator<tuple<res_t, int, int>>()); // 小顶堆
        __builtin_prefetch(data + (size_t) dim * graph_to_node_offset[fstGraph], 0, 3);
        vector<const vec_t *> gDatas;
        gDatas.reserve(topDist.size());
        vector<pair<res_t, int>> glb_cdd_list;
        glb_cdd_list.reserve(topDist.size() * out_degree * 10);
        typename distance_utils::QueryDistanceComputer<vec_t, res_t, distanceType>::Querier querier(dim, query);
        for (unsigned i = 0; i < topDist.size(); ++i) {
            auto g = topDist[i].second;
            unsigned s = graph_to_node_offset[g];
            visitedTable.prefetch(s);
            auto gData = data + (size_t) dim * s;
            gDatas.emplace_back(gData);
            auto &work = local_works[i];
            auto &expd = local_explored[i];
            const auto adjVal = adjValues[g].data();
            const auto adjOff = adjOffsets[g].data();
            for (unsigned j = 0; j < n_postlist_per_graph[g]; ++j) {
                auto e = std::make_pair(querier(gData + (size_t) dim * j), j);
                work.emplace(e);
                visitedTable.set(s + j);
            }
            {
                unsigned ep;
                if (i == 0) {
                    if(topDist.size()>1){ ep = eps_by_sec_graph[g * nGraph + scdGraph]; }
                } else {
                    ep = eps_by_sec_graph[g * nGraph + fstGraph];
                    if (ep == ~0u && i > 1) {
                        ep = eps_by_sec_graph[g * nGraph + scdGraph];
                    }
                }
                if (ep >= 0x8000'0000 && ep != ~0u) {
                    ep = eps_by_sec_graph_pst_linear[ep + work.top().second - 0x8000'0000];
                }
                if (ep != ~0u && !visitedTable.checkAndSet(ep + s)) {
                    auto e = std::make_pair(querier(gData + ep * dim), ep);
                    work.emplace(e);
                }
            }
            res_t bestDist = work.top().first;
            unsigned best_local_id = ~0u;
            unsigned reachBest = 0;
            while (!work.empty() && reachBest < reach_limit) {
                auto e = work.top();
                if (expd.size() >= 2 * reach_limit && e.first > expd.top().first) { break; }
                work.pop();
                if (expd.size() >= 2 * reach_limit) {
                    auto e1 = expd.top();
                    expd.pop();
                    e1.second += s;
                    PRIORITY_QUEUE_MAINTAIN_TOP_K(glb_cdd, e1, efSearch); // 局部explored的节点只添加glb_cdd不添加glb_work
                }
                expd.emplace(e);
                __builtin_prefetch((const char *) tmp_vec2.data(), 1, 3);
                tmp_vec2.clear();
                if constexpr (IS_COMPRESSED) {
                    const unsigned *p = adjVal + adjOff[e.second];
                    unsigned header = p[0];
                    unsigned nb0 = header & ((1u << 25u) - 1u);
                    unsigned n_follow = header >> 25u;
                    ++p;
                    if (!visitedTable.checkAndSet(nb0 + s)) {
                        tmp_vec2.emplace_back(nb0);
                        __builtin_prefetch((const char *) (gData + (size_t) nb0 * dim), 0, 3);
                    }
                    decode(nb0, p, n_follow, tmp_vec2, visitedTable, s, gData, directs, hufNodes);
                } else {
                    for (unsigned j = adjOff[e.second]; j < adjOff[e.second + 1]; ++j) {
                        auto nb = adjVal[j];
                        if (!visitedTable.checkAndSet(nb + s)) {
                            tmp_vec2.emplace_back(nb);
                            if (tmp_vec2.size() <= 2) {
                                __builtin_prefetch((const char *) (gData + (size_t) nb * dim), 0, 3);
                            }
                        }
                    }
                }
                for (auto j = 0; j < tmp_vec2.size(); ++j) {
                    const auto nb = tmp_vec2[j];
                    assert(nb + s < graph_to_node_offset[g + 1]);
                    if (j + 2 < tmp_vec2.size()) {
                        __builtin_prefetch((const char *) (gData + (size_t) tmp_vec2[j + 2] * dim), 0, 3);
                    }
                    res_t dst = querier(gData + (size_t) nb * dim);
                    if (expd.size() < 2 * reach_limit || expd.top().first > dst) { // 添加local work
                        work.emplace(dst, nb);
                        if (dst < bestDist) {
                            bestDist = dst;
                            best_local_id = nb;
                            reachBest = 0;
                        }
                    } else {// 如果local work添加失败，尝试添加glb_work和glb_cdd
                        if (glb_cdd.size() < efSearch) {
                            glb_cdd.emplace(dst, nb + s);
                            glb_work.emplace(dst, i, nb);
                        } else if (glb_cdd.top().first > dst) {
                            glb_cdd.pop();
                            glb_cdd.emplace(dst, nb + s);
                            glb_work.emplace(dst, i, nb);
                        }
                    }
                }
                ++reachBest;
            }
        }
        // 下面开始向glb_cdd添加数据
        for (unsigned i = 0; i < topDist.size(); ++i) {
            auto &expd = local_explored[i];
            auto g = topDist[i].second;
            unsigned s = graph_to_node_offset[g];
            PRIORITY_QUEUE_TRAVERSE_AND_DELETE(expd, e, {
                e.second += s;
                PRIORITY_QUEUE_MAINTAIN_TOP_K(glb_cdd, e, efSearch);
            });
        }
        // 把local work添加进glb_cdd和glb_work
        for (unsigned i = 0; i < topDist.size(); ++i) {
            auto &work = local_works[i];
            auto g = topDist[i].second;
            unsigned s = graph_to_node_offset[g];
            if (glb_cdd.size() >= efSearch) {
                while (!work.empty()) {
                    auto e = work.top();
                    if (e.first > glb_cdd.top().first) { break; }
                    work.pop();
                    glb_cdd.pop();
                    glb_cdd.emplace(e.first, e.second + s);
                    glb_work.emplace(e.first, i, e.second);
                }
            } else {
                PRIORITY_QUEUE_TRAVERSE_AND_DELETE(work, e, {
                    if (glb_cdd.size() < efSearch) {
                        glb_cdd.emplace(e.first, e.second + s);
                        glb_work.emplace(e.first, i, e.second);
                    } else if (glb_cdd.top().first > e.first) {
                        glb_cdd.pop();
                        glb_cdd.emplace(e.first, e.second + s);
                        glb_work.emplace(e.first, i, e.second);
                    }
                })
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

            __builtin_prefetch(tmp_vec2.data(), 1, 3);
            tmp_vec2.clear();
            if constexpr (IS_COMPRESSED) {
                const unsigned row = std::get<2>(e);
                const unsigned *p = adjVal + adjOffsets[g][row];
                unsigned header = p[0];
                unsigned nb0 = header & ((1u << 25u) - 1u);
                unsigned n_follow = header >> 25u;
                ++p;
                if (!visitedTable.checkAndSet(nb0 + s)) {
                    tmp_vec2.emplace_back(nb0);
                    __builtin_prefetch(gDatas[l] + (size_t) nb0 * dim, 0, 3);
                }
                decode(nb0, p, n_follow, tmp_vec2, visitedTable, s, gDatas[l], directs, hufNodes);
            } else {
                unsigned t1 = adjOffsets[g][std::get<2>(e) + 1];
                for (unsigned j = adjOffsets[g][std::get<2>(e)]; j < t1; ++j) {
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
                const auto nb = tmp_vec2[j];
                if (j + 2 < tmp_vec2.size()) {
                    __builtin_prefetch(gDatas[l] + (size_t) tmp_vec2[j + 2] * dim, 0, 3);
                }
                res_t dst = querier(gDatas[l] + (size_t) nb * dim);
                if (glb_cdd.size() < efSearch) {
                    glb_cdd.emplace(dst, nb + s);
                    glb_work.emplace(dst, l, nb);
                } else if (dst < glb_cdd.top().first) {
                    glb_cdd.pop();
                    glb_cdd.emplace(dst, nb + s);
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
    }


#define VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC(name, vec_t, res_t, distType) \
    template class IndexSearcher<vec_t,res_t,distType>;                   \
    template void  IndexSearcher<vec_t,res_t,distType>::_graphSearch<true>(const vec_t *query, unsigned int K, unsigned int efSearch, unsigned int gLook, std::priority_queue<std::pair<res_t, unsigned int>, std::vector<std::pair<res_t, unsigned int>>, std::less<std::pair<res_t, unsigned int>>> &ans,unsigned reach_limit);\
    template void  IndexSearcher<vec_t,res_t,distType>::_graphSearch<false>(const vec_t *query, unsigned int K, unsigned int efSearch, unsigned int gLook, std::priority_queue<std::pair<res_t, unsigned int>, std::vector<std::pair<res_t, unsigned int>>, std::less<std::pair<res_t, unsigned int>>> &ans,unsigned reach_limit); \
    template void  IndexSearcher<vec_t,res_t,distType>::_postlistGraphSearch<true>(const vec_t *query, unsigned int K, unsigned int gLook, unsigned int pLook, unsigned int efSearch, std::priority_queue<std::pair<res_t, unsigned int>, std::vector<std::pair<res_t, unsigned int>>, std::less<std::pair<res_t, unsigned int>>> &ans,unsigned reach_limit); \
    template void IndexSearcher<vec_t,res_t,distType>::_postlistGraphSearch<false>(const vec_t *query, unsigned int K, unsigned int gLook, unsigned int pLook, unsigned int efSearch, std::priority_queue<std::pair<res_t, unsigned int>, std::vector<std::pair<res_t, unsigned int>>, std::less<std::pair<res_t, unsigned int>>> &ans,unsigned reach_limit);\
    template void  IndexSearcher<vec_t,res_t,distType>::_graphSearchLargeLimit<true>(const vec_t *query, unsigned int K, unsigned int efSearch, unsigned int gLook, std::priority_queue<std::pair<res_t, unsigned int>, std::vector<std::pair<res_t, unsigned int>>, std::less<std::pair<res_t, unsigned int>>> &ans,unsigned reach_limit);\
    template void  IndexSearcher<vec_t,res_t,distType>::_graphSearchLargeLimit<false>(const vec_t *query, unsigned int K, unsigned int efSearch, unsigned int gLook, std::priority_queue<std::pair<res_t, unsigned int>, std::vector<std::pair<res_t, unsigned int>>, std::less<std::pair<res_t, unsigned int>>> &ans,unsigned reach_limit);                  \
    template void  IndexSearcher<vec_t,res_t,distType>::_postlistGraphSearchLargeLimit<true>(const vec_t *query, unsigned int K, unsigned int gLook, unsigned int pLook, unsigned int efSearch, std::priority_queue<std::pair<res_t, unsigned int>, std::vector<std::pair<res_t, unsigned int>>, std::less<std::pair<res_t, unsigned int>>> &ans,unsigned reach_limit); \
    template void IndexSearcher<vec_t,res_t,distType>::_postlistGraphSearchLargeLimit<false>(const vec_t *query, unsigned int K, unsigned int gLook, unsigned int pLook, unsigned int efSearch, std::priority_queue<std::pair<res_t, unsigned int>, std::vector<std::pair<res_t, unsigned int>>, std::less<std::pair<res_t, unsigned int>>> &ans,unsigned reach_limit);

#include "definition_list.h"

#undef VECTOR_TYPE_RES_TYPE_DIST_TYPE_FUNC
//    template class IndexSearcher<float, float, DistanceType::l2>;
}