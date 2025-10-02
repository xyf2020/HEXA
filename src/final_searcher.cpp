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
            graphCentroids= (float*)aligned_alloc(64,nGraph*dim*sizeof(float));
            in.read((char *) graphCentroids, sizeof(float) * nGraph*dim);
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
            for(unsigned i=0;i<nGraph;++i){
                float p=0.0;
                for(unsigned j=0;j<dim;++j){
                    p+=graphCentroids[i*dim+j]*graphCentroids[i*dim+j];
                }
                graphCentroidsPower[i]=p;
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
            new(visitedTables + i) VisitedTableUM(maxGraph);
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

        float *fQuery = (float*) aligned_alloc(16,sizeof(float)*dim);
        for (unsigned i = 0; i < dim; ++i) {
            fQuery[i] = static_cast<float>(query[i]);
        }
        distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier topQuerier(dim, fQuery);
        vector<pair<float,int>> topDist(nGraph);
        for(unsigned i=0;i<nGraph;++i){
            __m128 r = _mm_setzero_ps();
            for(unsigned d=0;d<dim;d+=4){
                __m128 v = _mm_load_ps(graphCentroids+i*dim+d);
                r= _mm_fmadd_ps(_mm_load_ps(graphCentroids+i*dim+d), _mm_load_ps(fQuery+d),r);
            }
            r= _mm_hadd_ps(r,r);
            r= _mm_hadd_ps(r,r);
            float t;
            _mm_store_ss(&t,r);
            topDist[i].first = graphCentroidsPower[i]-2*t;
            topDist[i].second=i;
        }
        std::sort(topDist.begin(), topDist.end());
        if (pLook < nGraph) {
            topDist.resize(pLook);
        }
        for (auto e: topDist) {
            auto g = e.second;
            typename distance_utils::QueryDistanceComputer<vec_t, res_t, distanceType>::Querier querier(dim, query);
            std::priority_queue<std::pair<res_t, int>, std::vector<std::pair<res_t, int>>, std::less<std::pair<res_t, int>>> qg;
            vector<pair<res_t, int>> etr;
            vector<unsigned> idx(K);
            auto gData = data.data() + (size_t) dim * graph_to_node_offset[g];
            RandomUtils::sampleInteger(idx, graph_to_node_offset[g + 1] - graph_to_node_offset[g], K * 2);
            for (auto x: idx) {
                etr.emplace_back(querier(gData + dim * x), (int) x);
            }
            GraphSearcher::beamSearch<vec_t, res_t, distanceType>(K, K, out_degree,
                                                                  graph_to_node_offset[g + 1] - graph_to_node_offset[g],
                                                                  dim, &etr, adjs[g], qg,
                                                                  visitedTables[omp_get_thread_num()], gData, querier);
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
        free(fQuery);
    }

    template
    class IndexSearcher<float, float, DistanceType::l2>;
}