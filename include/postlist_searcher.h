//
// Created by xuyifei on 25-6-5.
//

#ifndef BI_INDEX_POSTLIST_SEARCHER_H
#define BI_INDEX_POSTLIST_SEARCHER_H

#include <queue>
#include <omp.h>
#include <fstream>
#include "distance_utils.h"
#include "graph_searcher.h"
#include "reader.h"
#include "file_vector_reader.h"

using reader_ns::RPQPivotReader, reader_ns::PostListReader, distance_utils::QueryDistanceComputer, std::priority_queue, std::pair;

template<typename vec_t, typename res_t, DistanceType distType>
class PostListSearcher
        : public PostListReader,
          public RPQPivotReader<false>,
          public GraphSearcher,
          public QueryDistanceComputer<vec_t, res_t, distType> {
public:
    PostListSearcher(const string &codePostListFilename, const string &rpqPivotsFilename,
                     FileVectorReader<vec_t> &reader) : PostListReader(codePostListFilename),
                                                        RPQPivotReader(rpqPivotsFilename), reader(reader) {
        assert(RPQPivotReader::dim == PostListReader::dim);
        assert(RPQPivotReader::bytePerVec == PostListReader::bytePerVec);
        assert(RPQPivotReader::nCls == PostListReader::nCls);
        assert(n == reader.getN());
        assert(dim == reader.getDim());
        std::cout<<"nPostlist: "<<nPostList<<std::endl;
    }

    void
    searchCpu(int nq, int K, int efSearch, int lookPost, int lookVec, const vec_t *query, vector<vector<int>> &ans) {
        const int bytePerVec = RPQPivotReader::bytePerVec;
        const int subDim = RPQPivotReader::subDim;
        ans.resize(nq);
        for (auto &x: ans) {
            x.clear();
            x.reserve(K);
        }
        vector<float *> fqs(omp_get_max_threads());
        for (int i = 0; i < fqs.size(); ++i) {
            fqs[i] = (float *) std::aligned_alloc(512, sizeof(float) * dim);
        }
        VisitedTablePoolNUM visitedPool(omp_get_max_threads(),nPostList);
#pragma omp parallel for proc_bind(spread)
        for (int iq = 0; iq < nq; ++iq) {
            auto visitedTable=visitedPool.getWrapperNoWait();
            const auto q = query + iq * dim;
            auto fq = fqs[omp_get_thread_num()];
            biindex::typeTransfer<float,vec_t>(fq,q,dim);
            priority_queue<pair<float, int>> pstCentRes; // 大顶堆
            std::function<float(const float *, const float *,
                                int)> distFunc = QueryDistanceComputer<float, float, DistanceType::l2>::l2;
            beamSearch<float, float, std::function<float(const float *, const float *, int)>>(efSearch, lookPost,
                                                                                              mPostList, nPostList, dim,
                                                                                              nullptr,
                                                                                              PostListReader::postGraphAdj,
                                                                                              pstCentRes,
                                                                                              visitedTable,
                                                                                              fq,
                                                                                              postListCentroids,
                                                                                              distFunc);
            priority_queue<pair<float, int>> pqRes;
            vector<int> pids;
            pids.reserve(lookPost);
            PRIORITY_QUEUE_TRAVERSE_AND_DELETE(pstCentRes, x, { pids.emplace_back(x.second); });
            std::sort(pids.begin(), pids.end());
            vector<float> book(bytePerVec * 256);
            auto makeBook = [&book, bytePerVec, subDim](const float *pq, const float *pvt) {
                using Dist = QueryDistanceComputer<float, float, DistanceType::l2>;
                int ib = 0;
                for (int b = 0; b < bytePerVec; ++b) {
                    auto pp = pvt + b * 256ll * subDim;
                    for (int i = 0; i < 256; ++i) {
                        book[ib++] = Dist::l2(pq, pp + i * subDim, subDim);
                    }
                    pq += subDim;
                }
            };
            for (int i = 0; i < pids.size(); ++i) {
                int pid = pids[i];
                if (i == 0 || post2cls[pid] != post2cls[pids[i - 1]]) {
                    makeBook(fq, pivots[post2cls[pid]]);
                }
                int st = post2IndicesOffset[pid];
                int ed = post2IndicesOffset[pid+1];
                for (int j = st; j < ed; ++j) {
                    float sum = 0;
                    const uint8_t *pc = codes.data() + (size_t) bytePerVec * j;
                    for (int b = 0; b < bytePerVec; ++b) {
                        sum += book[b * 256 + pc[b]];
                    }
                    int globalId = allIndices[j];
                    PRIORITY_QUEUE_MAINTAIN_TOP_K(pqRes, (pair<float, int>(sum, globalId)), lookVec);
                }
            }
            std::priority_queue<pair<res_t, int>> vecRes;
            vector<uint32_t> vecIds;
            vecIds.reserve(pqRes.size());
            PRIORITY_QUEUE_TRAVERSE_AND_DELETE(pqRes, x, {
                vecIds.emplace_back(x.second);
            });
            vector<vec_t> vecs(vecIds.size() * dim);
            auto ctx = reader.registerThread();
            reader.readVectors(ctx, vecIds, vecs.data());
            reader.deregisterThread();
            for (int i = 0; i < vecIds.size(); ++i) {
                auto d = QueryDistanceComputer<vec_t, res_t, distType>::dist(q, vecs.data() + (size_t) i * dim, dim);
                auto id = vecIds[i];
                PRIORITY_QUEUE_MAINTAIN_TOP_K(vecRes, (pair<res_t, int>(d, id)), K);
            }
            auto &a = ans[iq];
            PRIORITY_QUEUE_TRAVERSE_AND_DELETE(vecRes, x, {
                a.emplace_back(x.second);
            });
        }
        for (auto p: fqs) {
            std::free(p);
        }
    }

protected:
    FileVectorReader<vec_t> &reader;
    using RPQPivotReader::dim;
    using RPQPivotReader::nCls;
    using RPQPivotReader::bytePerVec;
    int &mPostList = PostListReader::m;
    using PostListReader::n;
    using PostListReader::nPostList;
    using PostListReader::postListCentroids;
    using PostListReader::allIndices;
    using PostListReader::codes;
};

#endif //BI_INDEX_POSTLIST_SEARCHER_H
