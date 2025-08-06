//
// Created by xuyifei on 25-6-23.
//

#ifndef BI_INDEX_IN_MEM_CP_GRAPH_SEARCHER_H
#define BI_INDEX_IN_MEM_CP_GRAPH_SEARCHER_H
#include <omp.h>
#include <string>
#include <vector>
#include "file_vector_reader.h"
#include "distance_utils.h"
#include "graph_searcher.h"
#include "reader.h"

using std::string, std::vector, reader_ns::CompressedClsGraphReader, reader_ns::RPQPivotReader, reader_ns::PostListReader, distance_utils::QueryDistanceComputer;

template<typename vec_t, typename res_t, DistanceType distanceType>
class InMemCPGraphSearcher
        : public GraphSearcher,
          protected CompressedClsGraphReader<false>,
          protected RPQPivotReader<false>,
          protected PostListReader,
          protected QueryDistanceComputer<vec_t, res_t, distanceType> {
public:
    InMemCPGraphSearcher(const string &pivotFilename, const string &codesFilename, const string &cpGraphFilename,
                         FileVectorReader<vec_t> &reader) : reader(reader), CompressedClsGraphReader(cpGraphFilename),
                                                            RPQPivotReader(pivotFilename),
                                                            PostListReader(codesFilename) {
        CompressedClsGraphReader::prepareForEstimate(20);
    }

    ~InMemCPGraphSearcher() {}

    void
    cpuSearch(int K, int lookCls, int lookVec, int nq, int efSearch, const vec_t *query, vector<vector<int>> &ans) {
        vector<float> fQuery(dim *nq);
        vector<float> book((size_t) nq * bytePerVec * 256);
        biindex::typeTransfer<float, vec_t>(fQuery.data(), query, dim * nq);
        constexpr auto l2 = [](const float *px, const float *py, int dim) -> float {
            float dis = 0;
            for (int d = 0; d < dim; ++d) {
                float tmp = px[d] - py[d];
                dis += tmp * tmp;
            }
            return dis;
        };
        ans.clear();
        ans.resize(nq);
        VisitedTablePoolNUM visitedPool(omp_get_max_threads(),maxClsSize+1);
#pragma omp parallel for proc_bind(spread)
        for (int q = 0; q < nq; ++q) {
            auto visitedTable=visitedPool.getWrapperNoWait();
            vector<float> book((size_t) bytePerVec * 256);
            const auto pfq = fQuery.data() + dim * q;
            vector<pair<float, int>> topDis;
            for (int c = 0; c < nCls; ++c) {
                topDis.emplace_back(l2(pfq, topCentroids.data() + c * dim, dim), c);
            }
            std::sort(topDis.begin(), topDis.end());
            if (topDis.size() > lookCls) {
                topDis.resize(lookCls);
            }
            std::priority_queue<pair<float, int>> pqRes; // 都是大顶堆
            for (const auto t: topDis) {
                int c = t.second;
                std::priority_queue<pair<float, int>> graphRes; // 都是大顶堆
                QueryDistanceComputer<vec_t, res_t, distanceType>::makeDistBook(bytePerVec, subDim, pfq,
                                                                                pivots[c], book.data());// make book
                auto neighborGetter = CompressedClsGraphReader::getGraph(c);
                beamSearchWithPQ_NeighborGetter(cls2IndicesOffset[c + 1] - cls2IndicesOffset[c], efSearch, lookVec,
                                                bytePerVec, nullptr, allIndices.data() + cls2IndicesOffset[c],
                                                neighborGetter,
                                                codes.data() + (size_t) bytePerVec * cls2IndicesOffset[c], book.data(),
                                                graphRes, visitedTable);
                PRIORITY_QUEUE_TRAVERSE_AND_DELETE(graphRes, t, PRIORITY_QUEUE_MAINTAIN_TOP_K(pqRes, t, lookVec))
                assert(graphRes.empty());
            }
            //  根据原始向量重拍
            vector<uint32_t> oriIndices(pqRes.size());
            for (int i = 0; i < oriIndices.size(); ++i) {
                oriIndices[i] = pqRes.top().second;
                pqRes.pop();
            }
            vector<vec_t> oriVecs((size_t) dim * oriIndices.size());
            auto ctx = reader.registerThread();
            reader.readVectors(ctx, oriIndices, oriVecs.data());
            std::priority_queue<pair<res_t, int>> finRes;
            auto pq = query + q * dim;
            for (int i = 0; i < oriIndices.size(); ++i) {
                auto po = oriVecs.data() + i * dim;
                res_t dis = QueryDistanceComputer<vec_t, res_t, distanceType>::dist(pq, po, dim);
                if (i >= K) {
                    if (finRes.top().first > dis) {
                        finRes.pop();
                        finRes.emplace(dis, oriIndices[i]);
                    }
                } else {
                    finRes.emplace(dis, oriIndices[i]);
                }
            }
            reader.deregisterThread();
            auto &a = ans[q];
            int t = finRes.size();
            a.resize(t--);
            for (int i = 0; i < a.size(); ++i) {
                a[t - i] = finRes.top().second;
                finRes.pop();
            }
        }
    }

protected:
    FileVectorReader<vec_t> &reader;
    using RPQPivotReader::pivots;
    using RPQPivotReader::bytePerVec;
    using RPQPivotReader::nCls;
    using RPQPivotReader::dim;
    using RPQPivotReader::subDim;
    using RPQPivotReader::topCentroids;
    using PostListReader::n;
    using PostListReader::m;
    using PostListReader::maxClsSize;
    using PostListReader::allIndices;
    using PostListReader::cls2IndicesOffset;
    using PostListReader::codes;
};

#endif //BI_INDEX_IN_MEM_CP_GRAPH_SEARCHER_H
