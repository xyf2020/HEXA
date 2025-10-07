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
            graph_to_postlist_offset.resize(1, 0);
            graph_to_postlist_offset.reserve(nGraph + 1);
            postlist_to_graph.resize(0);
            postlist_to_graph.reserve(n_total_postlist);
            for (unsigned i = 0; i < nGraph; ++i) {
                unsigned t;
                read(t);
                graph_to_postlist_offset.push_back(graph_to_postlist_offset[i] + t);
                postlist_to_graph.resize(graph_to_postlist_offset.back(), i);
            }
            assert(graph_to_postlist_offset.back() == n_total_postlist);
            postlist_to_node_offset.resize(1, 0);
            postlist_to_node_offset.reserve(n_total_postlist + 1);
            for (unsigned i = 0; i < n_total_postlist; ++i) {
                unsigned t;
                read(t);
                postlist_to_node_offset.push_back(postlist_to_node_offset.back() + t);
            }
            nodes.resize(n);
            in.read((char *) nodes.data(), sizeof(unsigned) * n);
            postlist_centroids.resize(n_total_postlist * dim);
            in.read((char *) postlist_centroids.data(), sizeof(float) * n_total_postlist * dim);
            topAdj.resize(n_total_postlist * out_degree);
            in.read((char *) topAdj.data(), sizeof(unsigned) * topAdj.size());
            graphCentroids = (float *) aligned_alloc(64, nGraph * dim * sizeof(float));
            in.read((char *) graphCentroids, sizeof(float) * nGraph * dim);
            graph_to_node_offset.resize(1, 0);
            graph_to_node_offset.reserve(nGraph + 1);
            for (unsigned i = 0; i < nGraph; ++i) {
                graph_to_node_offset.push_back(postlist_to_node_offset[graph_to_postlist_offset[i + 1]]);
            }
            assert(graph_to_node_offset.back() == n);
            adjs.resize(nGraph);
            for (unsigned i = 0; i < nGraph; ++i) {
                adjs[i].resize(out_degree * (graph_to_node_offset[i + 1] - graph_to_node_offset[i]));
                in.read((char *) adjs[i].data(), sizeof(int) * adjs[i].size());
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
            eps_by_sec_graph.resize(nGraph);
            for (unsigned i = 0; i < nGraph; ++i) {
                eps_by_sec_graph[i].resize(nGraph);
                in.read((char *) eps_by_sec_graph[i].data(), nGraph * sizeof(unsigned));
            }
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
//                    in.read((char *) data.data() + i * dim, sizeof(vec_t) * dim);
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

    template<typename vec_t, typename res_t, DistanceType distanceType>
    void
    IndexSearcher<vec_t, res_t, distanceType>::postlistSearch(const vec_t *query, unsigned int K, unsigned efSearch,
                                                              unsigned pLook,
                                                              std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans) {
        vector<float> fQuery(dim);
        for (unsigned i = 0; i < dim; ++i) {
            fQuery[i] = static_cast<float>(query[i]);
        }
        distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier topQuerier(dim, fQuery.data());
        vector<std::pair<res_t, int> > entries(std::min(efSearch, nGraph));
        for (unsigned i = 0; i < entries.size(); ++i) {
            entries[i].second = graph_to_postlist_offset[i];
            entries[i].first = topQuerier(postlist_centroids.data() + entries[i].second * dim);
        }
        std::priority_queue<std::pair<float, int>, std::vector<std::pair<float, int>>, std::less<std::pair<float, int>>> q;
        GraphSearcher::beamSearch<float, float, DistanceType::l2>(std::max(efSearch, pLook), pLook, out_degree,
                                                                  n_total_postlist, dim, nullptr, topAdj, q,
                                                                  visitedTables[omp_get_thread_num()],
                                                                  postlist_centroids.data(), topQuerier);
        typename distance_utils::QueryDistanceComputer<vec_t, res_t, distanceType>::Querier querier(dim, query);
        PRIORITY_QUEUE_TRAVERSE_AND_DELETE(q, ele, {
            unsigned p = ele.second;
            for (unsigned i = postlist_to_node_offset[p]; i < postlist_to_node_offset[p + 1]; ++i) {
                auto e = std::make_pair(querier(data.data() + (size_t) i * dim), nodes[i]);
                PRIORITY_QUEUE_MAINTAIN_TOP_K(ans, e, K);
            }
        });
    }

    template<typename vec_t, typename res_t, DistanceType distanceType>
    void
    IndexSearcher<vec_t, res_t, distanceType>::postlistGraphSearch(const vec_t *query, unsigned int K,
                                                                   unsigned efSearch, unsigned pLook,
                                                                   std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans) {
        vector<float> fQuery(dim);
        for (unsigned i = 0; i < dim; ++i) {
            fQuery[i] = static_cast<float>(query[i]);
        }
        distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier topQuerier(dim, fQuery.data());
        vector<std::pair<float, int> > entries(std::min(efSearch, nGraph));
        for (unsigned i = 0; i < entries.size(); ++i) {
            entries[i].second = graph_to_postlist_offset[i];
            entries[i].first = topQuerier(postlist_centroids.data() + entries[i].second * dim);
        }
        std::priority_queue<std::pair<float, int>, std::vector<std::pair<float, int>>, std::less<std::pair<float, int>>> q;
        GraphSearcher::beamSearch<float, float, DistanceType::l2>(std::max(efSearch, pLook), pLook, out_degree,
                                                                  n_total_postlist, dim, nullptr, topAdj, q,
                                                                  visitedTables[omp_get_thread_num()],
                                                                  postlist_centroids.data(), topQuerier);
        typename distance_utils::QueryDistanceComputer<vec_t, res_t, distanceType>::Querier querier(dim, query);
        vector<unsigned> lookGraphs;
        PRIORITY_QUEUE_TRAVERSE_AND_DELETE(q, ele, {
            lookGraphs.push_back(postlist_to_graph[ele.second]);
        });
        std::sort(lookGraphs.begin(), lookGraphs.end());
        auto it = std::unique(lookGraphs.begin(), lookGraphs.end());
        lookGraphs.resize(std::distance(lookGraphs.begin(), it));
        std::cout << lookGraphs.size() << " ";
        for (auto g: lookGraphs) {
            typename distance_utils::QueryDistanceComputer<vec_t, res_t, distanceType>::Querier querier1(dim, query);
            std::priority_queue<std::pair<res_t, int>, std::vector<std::pair<res_t, int>>, std::less<std::pair<res_t, int>>> qg;
            vector<pair<res_t, int>> etr;
            vector<unsigned> idx(K);
            auto gData = data.data() + (size_t) dim * graph_to_node_offset[g];
            RandomUtils::sampleInteger(idx, graph_to_node_offset[g + 1] - graph_to_node_offset[g], K * 2);
            for (auto x: idx) {
                etr.emplace_back(querier1(gData + dim * x), (int) x);
            }
            GraphSearcher::beamSearch<vec_t, res_t, distanceType>(K, K, out_degree,
                                                                  graph_to_node_offset[g + 1] - graph_to_node_offset[g],
                                                                  dim, &etr, adjs[g], qg,
                                                                  visitedTables[omp_get_thread_num()], gData, querier1);
            unsigned s = graph_to_node_offset[g];
            PRIORITY_QUEUE_TRAVERSE_AND_DELETE(qg, e, {
                if (ans.size() < K) {
                    ans.emplace(e.first, nodes[s + e.second]);
                } else if (ans.top().first > e.first) {
                    ans.pop();
                    ans.emplace(e.first, nodes[s + e.second]);
                }
            });
        }
    }

    template<typename vec_t, typename res_t, DistanceType distanceType>
    void
    IndexSearcher<vec_t, res_t, distanceType>::graphSearch(const vec_t *query, unsigned int K, unsigned int efSearch,
                                                           unsigned int pLook,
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
        if (pLook < nGraph) {
            topDist.resize(pLook);
        }
        vector<int> graph_to_look(nGraph, -1);
        for (unsigned i = 0; i < topDist.size(); ++i) {
            graph_to_look[topDist[i].second] = i;
        }
        auto &visitedTable = visitedTables[omp_get_thread_num()];
//        vector<std::priority_queue<pair<res_t, int>>> cdds(topDist.size());  // 大顶堆
//        vector<std::priority_queue<pair<res_t, int>, vector<pair<res_t, int>>, std::greater<pair<res_t, int>>>> works(
//                topDist.size()); // 小顶堆
        vector<vector<pair<res_t, int>>> works(topDist.size());
        std::priority_queue<pair<res_t, int>> glb_cdd; // 大顶堆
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
            work.reserve(graph_to_postlist_offset[g + 1] - graph_to_postlist_offset[g]);
            const auto *adj = adjs[g].data();
            unsigned s = graph_to_node_offset[g];
            for (unsigned j = graph_to_postlist_offset[g]; j < graph_to_postlist_offset[g + 1]; ++j) {
                unsigned t = postlist_to_node_offset[j]; // global id
                float dst = querier(data.data() + (size_t) dim * t);
                work.emplace_back(dst, t - s);
                visitedTable.set(t);
            }
            {
                unsigned ep;
                if (i == 0) {
                    ep = eps_by_sec_graph[g][scdGraph];
                } else {
                    ep = eps_by_sec_graph[g][fstGraph];
                }
                if (ep < graph_to_node_offset[g + 1] - graph_to_node_offset[g] && !visitedTable.checkAndSet(ep)) {
                    float dst = querier(gData + ep * dim);
                    work.emplace_back(dst,ep);
                }
            }
//            vector<unsigned> idx(K);
//            RandomUtils::sampleInteger(idx, graph_to_node_offset[g + 1] - graph_to_node_offset[g], K * 2);
//            for (auto x: idx) {
//                work.emplace_back(querier(gData +(size_t) dim * x), (int) x);
//            }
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
                auto pa = adj + e.second * out_degree;
                for (unsigned j = 0; j < out_degree; ++j) {
                    auto nb = pa[j];
                    if (nb < 0) { break; }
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
//            std::cout<<cnt<<" ";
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
            auto pa = adjs[g].data() + out_degree * std::get<2>(e);
            for (unsigned j = 0; j < out_degree; ++j) {
                auto nb = pa[j];
                if (nb < 0) { break; }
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