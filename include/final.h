//
// Created by xuyifei on 25-9-24.
//

#ifndef BI_INDEX_FINAL_H
#define BI_INDEX_FINAL_H

#include <omp.h>
#include <iostream>
#include <string>
#include <vector>
#include <tuple>
#include "common_utils.h"
#include "distance_utils.h"

namespace final_ns {
    using std::string, std::vector;

    template<typename vec_t>
    class IndexBuilder {
    public:
        IndexBuilder(const string &dataFilename, unsigned nGraph, unsigned elePerPostList, unsigned out_degree,
                     const vector<unsigned> &dev_list, float maxAlpha,unsigned ext_degree);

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
        unsigned ext_degree;

        vector<float> topCentroids;
//        注意node_of_graph和node_of_postlist里边每个graph的节点id顺序要保持一致，因为这关乎于邻接矩阵的含义
        vector<vector<unsigned >> node_of_graph; // 每个graph包含的节点id.
        vector<unsigned> n_postlist_per_graph; // 每个graph中有多少个postlist。所有postlist centroids对应的node 就是node_of_graph中的前若干个。并不在意每个postlist包含多少个node
        vector<vector<unsigned>> adjValues;
        vector<vector<unsigned>> adjOffsets;
        vector<vector<unsigned>> extAdj;
        vector<vector<unsigned>> eps_by_sec_graph; // 每个graph内，如果距离每个graph第二近，推荐的entrypoint。注意这里是graph内的local id
        vector<unsigned> eps_by_sec_graph_pst_linear;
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
            if(data){
                free(data);
                data=nullptr;
            }
        }

//        void postlistSearch(const vec_t *query, unsigned int K, unsigned efSearch, unsigned pLook,
//                            std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans);

        void postlistGraphSearch(const vec_t *query, unsigned int K, unsigned gLook, unsigned pLook, unsigned efSearch,
                                 std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans);

        void graphSearch(const vec_t *query, unsigned int K, unsigned efSearch, unsigned gLook,
                         std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans);

    protected:
        string dataFilename;
        string indexFilename;
        vec_t *data;
        unsigned n;
        unsigned dim;
        unsigned nGraph;
        unsigned align16_nGraph;
        unsigned out_degree;
        unsigned n_total_postlist;
        unsigned ext_degree;
        vector<unsigned> n_postlist_per_graph;
        vector<unsigned> graph_to_node_offset;
        vector<unsigned> nodes;
        vector<unsigned> extAdj;
        float *graphCentroids;
        vector<float> graphCentroidsPower;
        vector<vector<unsigned >> adjValues;
        vector<vector<unsigned >> adjOffsets;
        VisitedTableUM *visitedTables = 0;
        vector<unsigned> eps_by_sec_graph; // 尺寸nGraph*nGraph, 每个graph内，如果距离每个graph第二近，推荐的entrypoint。注意这里是graph内的local id
        vector<unsigned> eps_by_sec_graph_pst_linear;
    private:
        // 步骤1：定义判断是否为std::tuple的traits
        template<typename T>
        struct is_tuple : std::false_type {
        }; // 默认：非tuple

// 特化：当T是std::tuple<任意参数>时，标记为true
        template<typename... Args>
        struct is_tuple<std::tuple<Args...>> : std::true_type {
        };

        template<typename Tuple, typename = typename std::enable_if<is_tuple<Tuple>::value>::type>
        struct TupleFirstGreater {
            bool operator()(const Tuple &a, const Tuple &b) const {
                return std::get<0>(a) > std::get<0>(b);
            }
        };
    };
}

#endif //BI_INDEX_FINAL_H
