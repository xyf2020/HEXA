//
// Created by xuyifei on 25-6-1.
//

#ifndef BI_INDEX_IN_MEM_IVF_GRAPH_SEARCHER_CUH
#define BI_INDEX_IN_MEM_IVF_GRAPH_SEARCHER_CUH

#include <string>
#include <vector>
#include "file_vector_reader.h"
#include "distance_utils.h"
#include "graph_searcher.h"

using std::string, std::vector;

template<typename vec_t, typename res_t, DistanceType distanceType>
class InMemIVFGraphSearcher : public GraphSearcher {
public:
    InMemIVFGraphSearcher(const string &pivotFilename, const string &codesFilename, const string &graphFilename,
                          FileVectorReader<vec_t> &reader) : reader(reader) {
        readPivots(pivotFilename);
        readBaseCodes(codesFilename);
        readAdjs(graphFilename);
    }

    ~InMemIVFGraphSearcher() {

    }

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
#pragma omp parallel for
        for (int q = 0; q < nq; ++q) {
            VisitedTable visitedTable(maxGroupsSize);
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
                const auto pvt = pivots[c].data(); // (bytePerVec, 256 , subDim)
                for (int b = 0; b < bytePerVec; ++b) {
                    auto pq = pfq + b * subDim;
                    auto pp = pvt + b * 256 * subDim; // (256,subDim)
                    for (int i = 0; i < 256; ++i) {
                        book[b * 256 + i] = l2(pq, pp + i * subDim, subDim);
                    }
                }
                beamSearchWithPQ(efSearch, lookVec, m, bytePerVec, nullptr, groups[c], adjs[c], groupCodes[c], book,
                                 graphRes, visitedTable);
                // test---------------------------------------
//                while(!graphRes.empty()){
//                    ans[q].emplace_back(graphRes.top().second);
//                    graphRes.pop();
//                }
//                continue;
                // test done----------------------------------
                while (!graphRes.empty()) {
                    auto t = graphRes.top();
                    if (pqRes.size() < lookVec) {
                        pqRes.emplace(t);
                    } else if (t.first < pqRes.top().first) {
                        pqRes.pop();
                        pqRes.emplace(t);
                    }
                    graphRes.pop();
                }
            }
            // test---------------------------------------
//            continue;
            // test done----------------------------------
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
                res_t dis = 0;
                auto po = oriVecs.data() + i * dim;
                for (int d = 0; d < dim; ++d) {
                    if constexpr (std::is_same_v<res_t, vec_t>) {
                        if constexpr (distanceType == DistanceType::l2) {
                            dis += (pq[d] - po[d]) * (pq[d] - po[d]);
                        } else if constexpr (distanceType == DistanceType::cosine) {
                            dis -= pq[d] * po[d];
                        } else {
                            assert(false);
                        }
                    } else {
                        if constexpr (distanceType == DistanceType::l2) {
                            res_t t = static_cast<res_t>(pq[d]) - static_cast<res_t>(po[d]);
                            dis += t * t;
                        } else if constexpr (distanceType == DistanceType::cosine) {
                            dis -= static_cast<res_t>(pq[d]) * static_cast<res_t>(po[d]);
                        } else {
                            assert(false);
                        }
                    }
                }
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
    int n;
    int m;
    int dim;
    int nCls;
    int bytePerVec;
    int subDim;
    int maxGroupsSize;
    vector<vector<int>> groups;
    vector<float> topCentroids;
    vector<vector<float>> pivots;
    vector<vector<uint8_t>> groupCodes;
    vector<vector<int>> adjs;

    FileVectorReader<vec_t> &reader;

    void readAdjs(const string &graphFilename) {
        std::ifstream in(graphFilename, std::ios::binary);
        auto read = [&in](auto &x) { in.read((char *) &x, sizeof(x)); };
        {
            int _nCls;
            read(_nCls);
            assert(_nCls == nCls);
        }
        read(m);
        in.seekg(sizeof(int), in.cur);
        adjs.resize(nCls);
        vector<size_t> graphOffsets(nCls);
        for (int c = 0; c < nCls; ++c) {
            read(graphOffsets[c]);
        }
        for (int c = 0; c < nCls; ++c) {
            in.seekg(graphOffsets[c], in.beg);
            adjs[c].resize((size_t) m * groups[c].size());
            in.read(reinterpret_cast<char *>(adjs[c].data()), sizeof(int) * (size_t) m * groups[c].size());
        }
    }

    void readPivots(const string &pivotsFilename) {
        std::ifstream in(pivotsFilename, std::ios::binary);
        auto read = [&in](auto &x) { in.read((char *) &x, sizeof(x)); };
        read(nCls);
        read(bytePerVec);
        read(subDim);
        read(dim);
        assert(dim == subDim * bytePerVec);
        size_t topCentroidsOffset, pivotsOffset, topCentroidsSize, pivotsSize;
        read(topCentroidsSize);
        read(topCentroidsOffset);
        read(pivotsSize);
        read(pivotsOffset);
        assert(topCentroidsSize == sizeof(float) * nCls * dim);
        in.seekg(topCentroidsOffset, in.beg);
        topCentroids.resize(nCls * dim);
        in.read(reinterpret_cast<char *>(topCentroids.data()), topCentroidsSize);
        auto x = in.tellg();
        in.seekg(pivotsOffset, in.beg);
        assert(in.tellg() >= x);
        pivots.resize(nCls, vector<float>(bytePerVec * 256 * subDim));
        assert(pivotsSize == sizeof(float) * nCls * bytePerVec * 256 * subDim);
        for (int c = 0; c < nCls; ++c) {
            in.read(reinterpret_cast<char *>(pivots[c].data()), sizeof(float) * bytePerVec * 256 * subDim);
        }
    }

    void readBaseCodes(const string &codeFilename) {
        groups.clear();
        groups.resize(nCls);
        groupCodes.clear();
        groupCodes.resize(nCls);
        std::ifstream in(codeFilename, std::ios::binary);
        auto read = [&in](auto &x) { in.read((char *) &x, sizeof(x)); };
        size_t groupOffset, codesOffset;
        read(n);
        {
            int _bpv;
            read(_bpv);
            assert(_bpv == bytePerVec);
        }
        in.seekg(sizeof(size_t), in.cur); // 跳过groupSize
        read(groupOffset);
        read(codesOffset);
        in.seekg(groupOffset, in.beg);
        vector<int> groupSize;
        {
            int _nCls;
            read(_nCls);
            assert(_nCls == nCls);
        }
        // read group size
        for (int c = 0; c < nCls; ++c) {
            int s;
            read(s);
            groupSize.push_back(s);
        }
        assert(std::accumulate(groupSize.begin(), groupSize.end(), 0) == n);
        // read group id
        for (int c = 0; c < nCls; ++c) {
            groups[c].resize(groupSize[c]);
            in.read(reinterpret_cast<char *>(groups[c].data()), sizeof(int) * groupSize[c]);
        }
        in.seekg(codesOffset, in.beg);
        for (int c = 0; c < nCls; ++c) {
            groupCodes[c].resize((size_t) groupSize[c] * bytePerVec * sizeof(uint8_t));
            in.read(reinterpret_cast<char *>(groupCodes[c].data()),
                    (size_t) groupSize[c] * bytePerVec * sizeof(uint8_t));
        }
        maxGroupsSize = *std::max_element(groupSize.begin(), groupSize.end());
    }
};

#endif //BI_INDEX_IN_MEM_IVF_GRAPH_SEARCHER_CUH
