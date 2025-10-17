//
// Created by xuyifei on 25-9-30.
//
#include <omp.h>
#include <fstream>
#include <immintrin.h>
#include "final.h"
#include "graph_searcher.h"
#include "common_utils.h"
#include "evaluator.h"
#include "random_utils.h"

namespace final_ns {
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
            for (unsigned i = 0; i < nGraph; ++i) {
                adjOffsets[i].resize(graph_to_node_offset[i + 1] - graph_to_node_offset[i] + 1);
                in.read((char *) adjOffsets[i].data(), sizeof(unsigned) * adjOffsets[i].size());
                adjValues[i].resize(adjOffsets[i].back());
                in.read((char *) adjValues[i].data(), adjValues[i].size() * sizeof(unsigned));
//                adjs[i].resize(out_degree * (graph_to_node_offset[i + 1] - graph_to_node_offset[i]));
//                in.read((char *) adjs[i].data(), sizeof(int) * adjs[i].size());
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
        }
        assert(graph_to_node_offset.back() == n);
        // load data
        {
            data.resize((size_t) n * dim);
            std::ifstream in(dataFilename, std::ios::binary);
            vector<unsigned> tmp(n);
            for (unsigned i = 0; i < n; ++i) {
                tmp[nodes[i]] = i;
            }
            if (dataFilename.ends_with("bin")) {
                unsigned t;
                in.read((char *) &t, 4);
                if (t != n) {
                    throw std::runtime_error("n in index file does not match with data file");
                }
                in.read((char *) &t, 4);
                if (t != dim) {
                    throw std::runtime_error("dim in index file does not match with data file");
                }
                unsigned bf = 256 * omp_get_max_threads();
                vector<vec_t> buffer(bf * dim);
                for (unsigned i = 0; i < n; i += bf) {
                    in.read((char *) buffer.data(), sizeof(vec_t) * buffer.size());
                    unsigned s = std::min(n, i + bf);
#pragma omp parallel for schedule(static, 256)
                    for (unsigned j = i; j < s; ++j) {
                        memcpy(data.data() + (size_t) tmp[j] * dim, buffer.data() + (j - i) * dim, sizeof(vec_t) * dim);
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
                    in.read((char *) (data.data() + (size_t) tmp[i] * dim), sizeof(vec_t) * dim);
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
        visitedTables = (VisitedTableUM *) malloc(sizeof(VisitedTableUM) * omp_get_max_threads());
        for (unsigned i = 0; i < omp_get_max_threads(); ++i) {
            new(visitedTables + i) VisitedTableUM(n); // 这里是n
        }
        timer.stop();
        std::cout << "load done, time: " << timer.formatted_time() << std::endl;
    }

//    template<typename vec_t, typename res_t, DistanceType distanceType>
//    void
//    IndexSearcher<vec_t, res_t, distanceType>::postlistSearch(const vec_t *query, unsigned int K, unsigned efSearch,
//                                                              unsigned pLook,
//                                                              std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans) {
//        vector<float> fQuery(dim);
//        for (unsigned i = 0; i < dim; ++i) {
//            fQuery[i] = static_cast<float>(query[i]);
//        }
//        distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier topQuerier(dim, fQuery.data());
//        vector<std::pair<res_t, int> > entries(std::min(efSearch, nGraph));
//        for (unsigned i = 0; i < entries.size(); ++i) {
//            entries[i].second = graph_to_postlist_offset[i];
//            entries[i].first = topQuerier(postlist_centroids.data() + entries[i].second * dim);
//        }
//        std::priority_queue<std::pair<float, int>, std::vector<std::pair<float, int>>, std::less<std::pair<float, int>>> q;
//        GraphSearcher::beamSearch<float, float, DistanceType::l2>(std::max(efSearch, pLook), pLook, out_degree,
//                                                                  n_total_postlist, dim, nullptr, topAdj, q,
//                                                                  visitedTables[omp_get_thread_num()],
//                                                                  postlist_centroids.data(), topQuerier);
//        typename distance_utils::QueryDistanceComputer<vec_t, res_t, distanceType>::Querier querier(dim, query);
//        PRIORITY_QUEUE_TRAVERSE_AND_DELETE(q, ele, {
//            unsigned p = ele.second;
//            for (unsigned i = postlist_to_node_offset[p]; i < postlist_to_node_offset[p + 1]; ++i) {
//                auto e = std::make_pair(querier(data.data() + (size_t) i * dim), nodes[i]);
//                PRIORITY_QUEUE_MAINTAIN_TOP_K(ans, e, K);
//            }
//        });
//    }

    template<typename vec_t, typename res_t, DistanceType distanceType>
    void
    IndexSearcher<vec_t, res_t, distanceType>::postlistGraphSearch(const vec_t *query, unsigned int K, unsigned gLook,
                                                                   unsigned pLook, unsigned efSearch,
                                                                   std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans) {
        float *fQuery = (float *) aligned_alloc(16, sizeof(float) * dim);
        for (unsigned i = 0; i < dim; ++i) {
            fQuery[i] = static_cast<float>(query[i]);
        }
        auto &visitedTable = visitedTables[omp_get_thread_num()];
//        distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier topQuerier(dim, fQuery);
        vector<pair<float, unsigned >> topDist(nGraph);
        for (unsigned i = 0; i < nGraph; ++i) {
            __m128 r = _mm_setzero_ps();
            for (unsigned d = 0; d < dim; d += 4) {
                __m128 v = _mm_load_ps(graphCentroids + i * dim + d);
                r = _mm_fmadd_ps(_mm_load_ps(graphCentroids + i * dim + d), _mm_load_ps(fQuery + d), r);
            }
            r = _mm_hadd_ps(r, r);
            r = _mm_hadd_ps(r, r);
            float t;
            _mm_store_ss(&t, r);
            topDist[i].first = graphCentroidsPower[i] - 2 * t;
            topDist[i].second = i;
        }
        std::sort(topDist.begin(), topDist.end());
        auto fstGraph = topDist.front().second;
        auto scdGraph = topDist[1].second;
        if (gLook < nGraph) { topDist.resize(gLook); }
        vector<vector<pair<res_t, int>>> works(topDist.size()); // 记录graph中的local id
        // 下面首先计算每个graph中的postlist的距离,记录在每个works中
        typename distance_utils::QueryDistanceComputer<vec_t, res_t, distanceType>::Querier querier(dim, query);
        unsigned t = 0;
        for (unsigned i = 0; i < topDist.size(); ++i) {
            const auto &g = topDist[i].second;
            unsigned s = graph_to_node_offset[g];
            auto &work = works[i];
            work.reserve(n_postlist_per_graph[g]);
            for (unsigned j = 0; j < n_postlist_per_graph[g]; ++j) {
                res_t dst = querier(data.data() + (size_t) (j + s) * dim);
                work.emplace_back(dst, j);
                visitedTable.set(s + j);
            }
            std::sort(work.begin(), work.end());
            t += work.size();
        }
        if (t > pLook) {
            vector<unsigned> workTops(topDist.size(), 1);
            std::priority_queue<pair<float, unsigned>, vector<pair<float, unsigned >>, std::greater<>> q;
            PRIORITY_QUEUE_RESERVE(q, topDist.size());
            for (unsigned i = 0; i < topDist.size(); ++i) {
                q.emplace(works[i].front().first, i);
            }
            for (unsigned i = 0; i < pLook-1; ++i) {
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
        PRIORITY_QUEUE_RESERVE(glb_cdd,efSearch);
        // tuple<res_t, int,int>: distance, idx in topDist, idx in graph
        std::priority_queue<tuple<res_t, int, int>, vector<tuple<res_t, int, int>>, std::greater<tuple<res_t, int, int>>> glb_work; // 小顶堆
        vector<const float *> gDatas;
        gDatas.reserve(topDist.size());
        for (unsigned i = 0; i < topDist.size(); ++i) {
            auto g = topDist[i].second;
            auto gData = data.data() + (size_t) dim * graph_to_node_offset[g];
            gDatas.emplace_back(gData);
            auto &work = works[i];
            work.reserve(n_postlist_per_graph[g] + 1);
            const auto adjVal = adjValues[g].data();
            const auto adjOff = adjOffsets[g].data();
            unsigned s = graph_to_node_offset[g];
            // 此时work按照距离升序排列
            {
                unsigned ep;
                if (i == 0) {
                    ep = eps_by_sec_graph[g * nGraph + scdGraph];
                } else {
                    ep = eps_by_sec_graph[g * nGraph + fstGraph];
                }
                if (ep < graph_to_node_offset[g + 1] - graph_to_node_offset[g] && !visitedTable.checkAndSet(ep)) {
                    float dst = querier(gData + ep * dim);
                    if (dst < work.front().first) {
                        work.emplace_back(work.front());
                        work[0] = {dst, ep};
                    } else {
                        work.emplace_back(dst, ep);
                    }
                }
            }
            float bestDist = std::numeric_limits<res_t>::max();
            unsigned reachBest = 0;
            bool firstExplore = true;
            while (!work.empty() && reachBest < 3) {
                std::remove_reference_t<decltype(*work.begin())> e;
                if (firstExplore) {
                    firstExplore = false;
                    e = work.front();
                    work.front() = work.back();
                } else {
                    auto it = std::min_element(work.begin(), work.end());
                    e = *it;
                    if (std::distance(work.begin(), it) != work.size() - 1) {
                        *it = work.back();
                    }
                }
                work.pop_back();
//                auto pa = adj + e.second * out_degree;
                for (unsigned j = adjOff[e.second]; j < adjOff[e.second+1]; ++j) {
                    auto nb = adjVal[j];
//                    if (nb < 0) { break; }
                    if (!visitedTable.checkAndSet(nb + s)) {
                        float dst = querier(gData + (size_t) nb * dim);
                        work.emplace_back(dst, nb);
                        if (dst < bestDist) {
                            bestDist = dst;
                            reachBest = 0;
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
        float lmt = glb_cdd.top().first;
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
//            auto pa = adjs[g].data() + out_degree * std::get<2>(e);
            const auto adjVal=adjValues[g].data();
            unsigned t1=adjOffsets[g][std::get<2>(e)+1];
            for (unsigned j = adjOffsets[g][std::get<2>(e)]; j < t1; ++j) {
                auto nb = adjVal[j];
//                if (nb < 0) { break; }
                if (!visitedTable.checkAndSet(nb + s)) {
                    float dst = querier(gDatas[l] + (size_t) nb * dim);
                    if (dst < glb_cdd.top().first) {
                        auto e1 = std::make_pair(dst, nb + s);
                        PRIORITY_QUEUE_MAINTAIN_TOP_K(glb_cdd, e1, efSearch);
                        glb_work.emplace(dst, l, nb);
                    }
                }
            }
        }
        PRIORITY_QUEUE_TRAVERSE_AND_DELETE(glb_cdd, e, {
            if (ans.size() < K) {
                ans.emplace(e.first, nodes[e.second]);
            } else if (ans.top().first > e.first) {
                ans.pop();
                ans.emplace(e.first, nodes[e.second]);
            }
        })
        free(fQuery);
        visitedTable.reset();
    }

    template<typename vec_t, typename res_t, DistanceType distanceType>
    void
    IndexSearcher<vec_t, res_t, distanceType>::graphSearch(const vec_t *query, unsigned int K, unsigned int efSearch,
                                                           unsigned int gLook,
                                                           std::priority_queue<std::pair<res_t, unsigned int>, std::vector<std::pair<res_t, unsigned int>>, std::less<std::pair<res_t, unsigned int>>> &ans) {
        float *fQuery = (float *) aligned_alloc(16, sizeof(float) * dim);
        for (unsigned i = 0; i < dim; ++i) {
            fQuery[i] = static_cast<float>(query[i]);
        }
        distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier topQuerier(dim, fQuery);
        vector<pair<float, int>> topDist(nGraph);
        for (unsigned i = 0; i < nGraph; ++i) {
            __m128 r = _mm_setzero_ps();
            for (unsigned d = 0; d < dim; d += 4) {
                __m128 v = _mm_load_ps(graphCentroids + i * dim + d);
                r = _mm_fmadd_ps(_mm_load_ps(graphCentroids + i * dim + d), _mm_load_ps(fQuery + d), r);
            }
            r = _mm_hadd_ps(r, r);
            r = _mm_hadd_ps(r, r);
            float t;
            _mm_store_ss(&t, r);
            topDist[i].first = graphCentroidsPower[i] - 2 * t;
            topDist[i].second = i;
        }
        std::sort(topDist.begin(), topDist.end());
        auto fstGraph = topDist.front().second;
        auto scdGraph = topDist[1].second;
        if (gLook < nGraph) {
            topDist.resize(gLook);
        }
        vector<int> graph_to_look(nGraph, -1);
        for (unsigned i = 0; i < topDist.size(); ++i) {
            graph_to_look[topDist[i].second] = i;
        }
        auto &visitedTable = visitedTables[omp_get_thread_num()];
        vector<vector<pair<res_t, int>>> works(topDist.size());
        std::priority_queue<pair<res_t, int>> glb_cdd; // 大顶堆
        PRIORITY_QUEUE_RESERVE(glb_cdd,efSearch);
        // tuple<res_t, int,int>: distance, idx in topDist, idx in graph
        std::priority_queue<tuple<res_t, int, int>, vector<tuple<res_t, int, int>>, std::greater<tuple<res_t, int, int>>> glb_work; // 小顶堆
        vector<const float *> gDatas;
        gDatas.reserve(topDist.size());
        typename distance_utils::QueryDistanceComputer<vec_t, res_t, distanceType>::Querier querier(dim, query);
        for (unsigned i = 0; i < topDist.size(); ++i) {
            auto g = topDist[i].second;
            auto gData = data.data() + (size_t) dim * graph_to_node_offset[g];
            gDatas.emplace_back(gData);
            auto &work = works[i];
            work.reserve(n_postlist_per_graph[g] + 1);
            const auto adjVal = adjValues[g].data();
            const auto adjOff = adjOffsets[g].data();
            unsigned s = graph_to_node_offset[g];
            for (unsigned j = 0; j < n_postlist_per_graph[g]; ++j) {
                float dst = querier(data.data() + (size_t) dim * (s + j));
                work.emplace_back(dst, j);
                visitedTable.set(s + j);
            }
            {
                unsigned ep;
                if (i == 0) {
                    ep = eps_by_sec_graph[g * nGraph + scdGraph];
                } else {
                    ep = eps_by_sec_graph[g * nGraph + fstGraph];
                }
                if (ep < graph_to_node_offset[g + 1] - graph_to_node_offset[g] && !visitedTable.checkAndSet(ep)) {
                    float dst = querier(gData + ep * dim);
                    work.emplace_back(dst, ep);
                }
            }
            float bestDist = std::numeric_limits<res_t>::max();
            unsigned reachBest = 0;
//            int cnt=0;
            while (!work.empty() && reachBest < 3) {
//                ++cnt;
                auto it = std::min_element(work.begin(), work.end());
                auto e = *it;
                if (std::distance(work.begin(), it) != work.size() - 1) {
                    *it = work.back();
                }
                work.pop_back();
                for (unsigned j = adjOff[e.second]; j < adjOff[e.second+1]; ++j) {
                    auto nb = adjVal[j];
//                    if (nb < 0) { break; }
                    if (!visitedTable.checkAndSet(nb + s)) {
                        float dst = querier(gData + (size_t) nb * dim);
                        work.emplace_back(dst, nb);
                        if (dst < bestDist) {
                            bestDist = dst;
                            reachBest = 0;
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
        float lmt = glb_cdd.top().first;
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
//            auto pa = adjs[g].data() + out_degree * std::get<2>(e);
            const auto adjVal=adjValues[g].data();
            unsigned t1=adjOffsets[g][std::get<2>(e)+1];
            for (unsigned j = adjOffsets[g][std::get<2>(e)]; j < t1; ++j) {
                auto nb = adjVal[j];
//                if (nb < 0) { break; }
                if (!visitedTable.checkAndSet(nb + s)) {
                    float dst = querier(gDatas[l] + (size_t) nb * dim);
                    if (dst < glb_cdd.top().first) {
                        auto e1 = std::make_pair(dst, nb + s);
                        PRIORITY_QUEUE_MAINTAIN_TOP_K(glb_cdd, e1, efSearch);
                        glb_work.emplace(dst, l, nb);
                    }
                }
            }
        }
        PRIORITY_QUEUE_TRAVERSE_AND_DELETE(glb_cdd, e, {
            if (ans.size() < K) {
                ans.emplace(e.first, nodes[e.second]);
            } else if (ans.top().first > e.first) {
                ans.pop();
                ans.emplace(e.first, nodes[e.second]);
            }
        })
        free(fQuery);
        visitedTable.reset();
    }

    template
    class IndexSearcher<float, float, DistanceType::l2>;
}