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
#include <numa.h>
#include <sched.h>
#include <cstdlib>
#include "common_utils.h"
#include "distance_utils.h"
#include "evaluator.h"

namespace final_ns {
    using std::string, std::vector;
    constexpr unsigned N_DIRECT_MAP = 12;
    constexpr unsigned N_SECOND_MAP = 4;
    static_assert(N_DIRECT_MAP <= 16);
// 如果当前HufNode不在直接映射数组中：
    // 如果is_leaf为1，表示已经走到了叶子节点，那么value就是实际的差分
    // 如果is_leaf为0，表示当前节点不是叶子，需要继续向下走。下一个bit如果是0，就走左孩子，反之走右孩子。左孩子就在当前节点的下一个
    struct HufNode {
        uint32_t is_leaf: 1;
        uint32_t value_right: 31;
        // union {
        //     struct {
        //         uint32_t value: 31;
        //     } leaf;
        //     struct {
        //         uint32_t right: 31;
        //     } non_leaf;
        // };
    };
    struct HufDirectNode {
        uint64_t is_leaf: 1;
        uint64_t consume_left: 31;
        uint64_t value_right: 32;
        // union {
        //     struct {
        //         uint64_t consume: 31;
        //         uint64_t value: 32;
        //     } leaf;
        //     struct {
        //         uint64_t left: 31;
        //         uint64_t right: 32;
        //     } non_leaf;
        // };
    };

    template<typename vec_t>
    class IndexBuilder {
    public:
        IndexBuilder(const string &dataFilename, unsigned nGraph, unsigned elePerPostList, unsigned out_degree,
                     const vector<unsigned> &dev_list, float maxAlpha, unsigned limit_n = 0);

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
        vector<vector<unsigned >> node_of_graph; // 每个graph包含的节点id.
        vector<unsigned> n_postlist_per_graph; // 每个graph中有多少个postlist。所有postlist centroids对应的node 就是node_of_graph中的前若干个。并不在意每个postlist包含多少个node
        vector<vector<unsigned>> adjValues;
        vector<vector<unsigned>> adjOffsets;
        vector<vector<unsigned>> eps_by_sec_graph; // 每个graph内，如果距离每个graph第二近，推荐的entrypoint。注意这里是graph内的local id
        vector<unsigned> eps_by_sec_graph_pst_linear;
    };

    class Compressor {
    public:
        Compressor(const string &indexFilename, const vector<unsigned> &dev_list);

        void saveIndex(const string &outFilename);

    protected:
        string indexFilename;
        unsigned n;
        unsigned dim;
        unsigned nGraph;
        unsigned align16_nGraph;
        unsigned out_degree;
        unsigned n_total_postlist;
        vector<unsigned> n_postlist_per_graph;
        vector<unsigned> graph_to_node_offset;
        vector<unsigned> nodes;
        float *graphCentroids;
        vector<float> graphCentroidsPower;
        vector<vector<unsigned >> adjValues;
        vector<vector<unsigned >> adjOffsets;
        vector<unsigned> eps_by_sec_graph; // 尺寸nGraph*nGraph, 每个graph内，如果距离每个graph第二近，推荐的entrypoint。注意这里是graph内的local id
        vector<unsigned> eps_by_sec_graph_pst_linear;
        vector<HufDirectNode> directs;
        vector<HufNode> hufNodes;
        // 下面两个vector为每个graph存储压缩后的邻接表。
        // 邻接表每一行的存储方法为，邻接矩阵的每一行的压缩后的编码都从完整的的一个4byte开始。前4个byte需要特殊处理，这四个byte的高7bit存储这一行的元素个数-1. 假设每一行过的元素个数最大为128，所以通过使用7个bit存储元素个数-1，恰好可以放入全部数据；低25bit构成的非负整数用于存储这一行的第一个元素的值。前4字节之后，紧密排列存储之后元素与其前一个元素的差值的霍夫曼编码。注意每一行元素的值是升序排列的，所以后边一个元素的值一定大于前一个，因此其插值一定为正。因为每一行的开头都强制按照4byte对齐，所以每一行的末尾可能会有空余的bit数目，但空前的个数一定小于等于31
        // compressedOffset中存储的是每一行的起始byte的位置。
        vector<vector<unsigned>> compressedAdj;
        vector<vector<unsigned>> compressedOffset;
    };

    template<typename vec_t, typename res_t, DistanceType distanceType>
    class IndexSearcher {
        static constexpr float eta = 0.0f;
    public:
        IndexSearcher(const string &dataFilename, const string &indexFilename);

        ~IndexSearcher() {
            if (visitedTables) {
                for (unsigned i = 0; i < omp_get_max_threads(); ++i) {
                    visitedTables[i].~VisitedTableNUM();
                }
                free(visitedTables);
                visitedTables = nullptr;
            }
            if (graphCentroids) {
                free(graphCentroids);
                graphCentroids = 0;
            }
            if (data) {
                free(data);
                data = nullptr;
            }
            if (is_compressed) {
                free(glb_directs);
                free(glb_hufNodes);
                glb_directs = 0;
                glb_hufNodes = 0;
                if (numa_available() != -1) {
                    for (unsigned i = 0; i < numa_max_node() + 1; ++i) {
                        numa_free(numa_directs[i], sizeof(HufDirectNode) * directs_size);
                        numa_free(numa_hufNodes[i], sizeof(HufNode) * hufNodes_size);
                    }
                    free(numa_directs);
                    free(numa_hufNodes);
                }
            }
        }

//        void postlistSearch(const vec_t *query, unsigned int K, unsigned efSearch, unsigned pLook,
//                            std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans);

        void postlistGraphSearch(const vec_t *query, unsigned int K, unsigned gLook, unsigned pLook, unsigned efSearch,
                                 std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans,
                                 unsigned reach_limit = 0);

        void graphSearch(const vec_t *query, unsigned int K, unsigned efSearch, unsigned gLook,
                         std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans,
                         unsigned reach_limit = 0);

    protected:
        int is_compressed;
        string dataFilename;
        string indexFilename;
        vec_t *data;
        unsigned n;
        unsigned dim;
        unsigned nGraph;
        unsigned align16_nGraph;
        unsigned out_degree;
        unsigned n_total_postlist;
        vector<unsigned> n_postlist_per_graph;
        vector<unsigned> graph_to_node_offset;
        vector<unsigned> nodes;
//        vector<unsigned> extAdj;
        float *graphCentroids;
        vector<float> graphCentroidsPower;
        vector<vector<unsigned >> adjValues;
        vector<vector<unsigned >> adjOffsets;
        VisitedTableNUM *visitedTables = 0;
        vector<unsigned> eps_by_sec_graph; // 尺寸nGraph*nGraph, 每个graph内，如果距离每个graph第二近，推荐的entrypoint。注意这里是graph内的local id
        vector<unsigned> eps_by_sec_graph_pst_linear;
        HufDirectNode *glb_directs;
        HufNode *glb_hufNodes;
        unsigned directs_size = 0;
        unsigned hufNodes_size = 0;
        HufDirectNode **numa_directs;
        HufNode **numa_hufNodes;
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

        template<bool is_compressed>
        void _postlistGraphSearch(const vec_t *query, unsigned int K, unsigned gLook, unsigned pLook, unsigned efSearch,
                                  std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans,
                                  unsigned reach_limit = 0);

        template<bool is_compressed>
        void _postlistGraphSearchLargeLimit(const vec_t *query, unsigned int K, unsigned gLook, unsigned pLook,
                                            unsigned efSearch,
                                            std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans,
                                            unsigned reach_limit = 0);

        template<bool is_compressed>
        void _graphSearch(const vec_t *query, unsigned int K, unsigned efSearch, unsigned gLook,
                          std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans,
                          unsigned reach_limit = 0);

        template<bool is_compressed>
        void _graphSearchLargeLimit(const vec_t *query, unsigned int K, unsigned efSearch, unsigned gLook,
                                    std::priority_queue<std::pair<res_t, unsigned>, std::vector<std::pair<res_t, unsigned>>, std::less<std::pair<res_t, unsigned>>> &ans,
                                    unsigned reach_limit = 0);

        // 调用的时候首先在函数外部解析第一个邻居，然后把剩下的编码传入
        inline void decode(unsigned start, const unsigned *codes, unsigned n_nb, vector<unsigned> &nb_list,
                           VisitedTableNUM &visited, unsigned graph_offset, const vec_t *gdata,
                           const HufDirectNode *directs, const HufNode *hufNodes) {
            uint64_t cur_word = (reinterpret_cast<uintptr_t>(codes) % 2) ? ((uint64_t) codes[0] |
                                                                            (((uint64_t) codes[1]) << 32u))
                                                                         : (*((uint64_t *) codes));
            unsigned cur_valid_bits = 64;
            unsigned next_word = 2;
            auto next_bit = [&]() {
                uint8_t ans = cur_word & 1;
                cur_word >>= 1;
                if ((--cur_valid_bits) <= 32) [[unlikely]] {
                    cur_word |= ((uint64_t) (codes[next_word++])) << cur_valid_bits;
                    cur_valid_bits += 32;
                }
                return ans;
            };
            for (unsigned i = 0; i < n_nb; ++i) {
                unsigned nb;
                auto dNode = directs[cur_word & ((1 << N_DIRECT_MAP) - 1u)];
                if (dNode.is_leaf) [[likely]] {
                    cur_word = cur_word >> dNode.consume_left;
                    cur_valid_bits -= (dNode.consume_left);
                    if (cur_valid_bits <= 32)[[unlikely]] {
                        cur_word |= ((uint64_t) (codes[next_word++])) << cur_valid_bits;
                        cur_valid_bits += 32;
                    }
                    nb = dNode.value_right;
                } else {
                    unsigned node_idx;
                    if (cur_word & (1 << N_DIRECT_MAP)) {
                        node_idx = dNode.value_right;
                    } else {
                        node_idx = dNode.consume_left;
                    }
                    auto hNode = hufNodes[node_idx];
                    cur_word = cur_word >> (N_DIRECT_MAP + 1);
                    cur_valid_bits -= N_DIRECT_MAP + 1;
                    if (cur_valid_bits <= 32)[[unlikely]] {
                        cur_word |= ((uint64_t) (codes[next_word++])) << cur_valid_bits;
                        cur_valid_bits += 32;
                    }
                    while (!hNode.is_leaf) {
                        node_idx = (cur_word & 1) ? hNode.value_right : (node_idx + 1);
                        cur_word >>= 1;
                        cur_valid_bits--;
                        hNode = hufNodes[node_idx];
                    }
                    if (cur_valid_bits <= 32)[[unlikely]] {
                        cur_word |= ((uint64_t) (codes[next_word++])) << cur_valid_bits;
                        cur_valid_bits += 32;
                    }
                    nb = hNode.value_right;
                }
                nb += start;;
                start = nb;
                if (!visited.checkAndSet(nb + graph_offset)) {
                    nb_list.push_back(nb);
                    if (nb_list.size() < 2)[[unlikely]] {
                        __builtin_prefetch(gdata + (size_t) dim * nb);
                    }
                }
            }
        }
    };

        struct SearchSpace {
            vector<unsigned> efSearchList;
            vector<unsigned> lookGraphList;
            vector<unsigned> reachLimitList;
        };
    template<typename vec_t, typename res_t, DistanceType distanceType>
    class ParameterOptimizer : protected IndexSearcher<vec_t, res_t, distanceType> {
    public:

        ParameterOptimizer(const string &dataFilename, const string &indexFilename, const string &queryFilename,
                           const string gtFilename) : IndexSearcher<vec_t, res_t, distanceType>(dataFilename,
                                                                                                indexFilename) {
            {
                std::ifstream qf(queryFilename, std::ios::binary);
                qf.read((char *) &nq, 4);
                qf.read((char *) &dim, 4);
                query = (vec_t *) std::aligned_alloc(64, nq * dim * sizeof(res_t));
                qf.read((char *) query, nq * dim * sizeof(res_t));
            }
            size_t gtFSize = 0;
            {
                std::ifstream gtF(gtFilename, std::ios::binary);
                unsigned t;
                gtF.read((char *) &t, 4);
                if (t != nq) {
                    std::cerr << "nq not match: " << nq << " " << t << std::endl;
                    nq = std::min(nq, t);
                }
                gtF.read((char *) &Kmax, 4);
                gt = (int *) std::aligned_alloc(64, nq * Kmax * sizeof(int));
                gtF.read((char *) gt, nq * Kmax * sizeof(int));
                gtF.seekg(0, gtF.end);
                gtFSize = gtF.tellg();
            }
            if (gtFSize == 8 + (4 + sizeof(res_t)) * nq * Kmax) {
                evaluator = new RecallDistEvaluator<res_t>(gtFilename);
            } else if (gtFSize == 8 + 4 * nq * Kmax) {
                evaluator = new RecallEvaluator(gtFilename);
            } else {
                std::cerr << "Error file size: " << gtFilename << std::endl;
                std::terminate();
            }
            std::cout<<"load data done"<<std::endl;
        }

        ~ParameterOptimizer() {
            if (query) {
                std::free(query);
                query = 0;
            }
            if (gt) {
                std::free(gt);
                gt = 0;
            }
            if (evaluator) {
                delete evaluator;
                evaluator = 0;
            }
        }

        // tuple: efSearch, lookGraph, reachLimit
        void findParameter(unsigned K, const vector<float> &targetRecalls, const SearchSpace &searchSpace,
                           vector<std::tuple<float,unsigned, unsigned, unsigned>> ans);

        void save(const string &paramFilename);

    protected:
        unsigned dim, nq, Kmax;
        vec_t *query;
        int *gt;
        RecallEvaluatorInterface *evaluator = 0;

        struct State {
            unsigned efSearchIdx, lookGraphIdx, reachLimitIdx;
            float time, recall;

            State() = default;

            State(unsigned efSearchIdx, unsigned lookGraphIdx, unsigned reachLimitIdx)
                    : efSearchIdx(efSearchIdx), lookGraphIdx(lookGraphIdx), reachLimitIdx(reachLimitIdx) {}

            bool isValid(const SearchSpace &space) {
                return efSearchIdx < space.efSearchList.size() && lookGraphIdx < space.lookGraphList.size() &&
                       reachLimitIdx < space.reachLimitList.size();
            }
        };
        // K (recall, efSearch, lookG, reachLimit)
        vector<std::pair<unsigned,vector<std::tuple<float, unsigned int, unsigned int, unsigned int>>>> records;
    };
}

#endif //BI_INDEX_FINAL_H
