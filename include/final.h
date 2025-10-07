//
// Created by xuyifei on 25-9-24.
//

#ifndef BI_INDEX_FINAL_H
#define BI_INDEX_FINAL_H

#include <omp.h>
#include <iostream>
#include <string>
#include <vector>
#include "common_utils.h"
#include "distance_utils.h"

namespace final_ns {
    using std::string, std::vector;

    template<typename vec_t>
    class IndexBuilder {
    public:
        IndexBuilder(const string &dataFilename, unsigned nGraph, unsigned elePerPostList, unsigned out_degree,
                     const vector<unsigned> &dev_list);

        ~IndexBuilder() {
        }

        void buildPQ(unsigned nSubVec);

        void compressAdj();

        void saveIndex(const string &indexFilename);

    protected:
        vector<unsigned> dev_list;
        const string dataFilename;
        unsigned nGraph;
        unsigned elePerPostList;
        unsigned n;
        unsigned dim;
        unsigned out_degree;
        unsigned n_total_postlist;

        vector<float> topCentroids;
//        注意node_of_graph和node_of_postlist里边每个graph的节点id顺序要保持一致，因为这关乎于邻接矩阵的含义
        vector<vector<int>> node_of_graph; // 每个graph包含的节点id.
        vector<vector<vector<int>>> node_of_postlist; // 每个graph 的每个postlist包含哪些节点,里边装的是global id
        vector<vector<float>> postlist_centroids; // 每个graph的postlist中心
        vector<vector<unsigned>> adj_of_graph;
        vector<unsigned> topAdj;
        vector<vector<unsigned>> eps_by_sec_graph; // 每个graph内，如果距离每个graph第二近，推荐的entrypoint。注意这里是graph内的local id
    };

    template<typename vec_t, typename res_t, DistanceType distanceType>
    class IndexSearcher {
    public:
        IndexSearcher(const string &dataFilename, const string &indexFilename);

        ~IndexSearcher() {
            if (visitedTables) {
                for (unsigned i = 0; i < omp_get_max_threads(); ++i) {
                    visitedTables[i].~VisitedTableUM();
                }
                free(visitedTables);
                visitedTables = nullptr;
            }
            if (graphCentroids) {
                free(graphCentroids);
                graphCentroids = 0;
            }
        }

        void postlistSearch(const vec_t *query, unsigned int K, unsigned efSearch, unsigned pLook,
                            std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans);

        void postlistGraphSearch(const vec_t *query, unsigned int K, unsigned efSearch, unsigned pLook,
                                 std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans);

        void graphSearch(const vec_t *query, unsigned int K, unsigned efSearch, unsigned pLook,
                         std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans);

    protected:
        string dataFilename;
        string indexFilename;
        vector<vec_t> data;
        unsigned n;
        unsigned dim;
        unsigned nGraph;
        unsigned align16_nGraph;
        unsigned out_degree;
        unsigned n_total_postlist;
        vector<unsigned> graph_to_postlist_offset;
        vector<unsigned> postlist_to_graph;
        vector<unsigned> postlist_to_node_offset;
        vector<unsigned> graph_to_node_offset;
        vector<unsigned> nodes;
        vector<float> postlist_centroids;
        vector<int> topAdj;
        float *graphCentroids;
        vector<float> graphCentroidsPower;
        vector<vector<int>> adjs;
        VisitedTableUM *visitedTables = 0;
        vector<vector<unsigned>> eps_by_sec_graph; // 每个graph内，如果距离每个graph第二近，推荐的entrypoint。注意这里是graph内的local id
    };
}

#endif //BI_INDEX_FINAL_H
