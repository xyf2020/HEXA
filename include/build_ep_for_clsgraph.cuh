//
// Created by xuyifei on 25-7-8.
//

#ifndef BI_INDEX_BUILD_EP_FOR_CLSGRAPH_CUH
#define BI_INDEX_BUILD_EP_FOR_CLSGRAPH_CUH

#include <fstream>
#include <string>
#include "common_utils.h"
#include "reader.h"

using std::string;
using reader_ns::PostListReader;
using distance_utils::QueryDistanceComputer;

class BuildClsgraphEP : public PostListReader, public QueryDistanceComputer<float, float, DistanceType::l2> {
public:
    BuildClsgraphEP(const string &postCodeFilename) : PostListReader(postCodeFilename), eps(nCls) {
#pragma omp parallel for
        for (int c = 0; c < nCls; ++c) {
            const auto vec = postListCentroids + (size_t) dim * cls2postOffset[c];
            auto &ep = eps[c]; // 这里先装的是cls-local postlist id，最后统一翻译为cls-local vector id
            ep.reserve(400);
            int nClsPost = cls2postOffset[c + 1] - cls2postOffset[c];
            ep.emplace_back(0);
            VisitedTableUM visitedTable(nClsPost);
            visitedTable.set(0);
            vector<float> minDis(nClsPost, std::numeric_limits<float>::max());
            while (ep.size() < std::min(400, nClsPost)) {
                const auto x = ep.back();
                for (int i = 0; i < nClsPost; ++i) {
                    if (visitedTable.isSet(i)) {
                        minDis[i] = std::numeric_limits<float>::min();
                    } else {
                        minDis[i] = std::min(minDis[i], dist(vec + (size_t) dim * x, vec + (size_t) dim * i, dim));
                    }
                }
                auto next = std::distance(minDis.begin(), std::max_element(minDis.begin(), minDis.end()));
                assert(minDis[next]>std::numeric_limits<float>::min());
                assert(!visitedTable.isSet(next));
                visitedTable.set(next);
                ep.emplace_back(next);
            }
            for (auto &e: ep) {
                e = post2clsLocalIndices[e+cls2postOffset[c]];
            }
        }
    }

    void store(const string &filename) {
        std::ofstream out(filename, std::ios::binary);
        assert(out.is_open());
        for (int c = 0; c < nCls; ++c) {
            int t = eps[c].size();
            out.write((const char *) (&t), 4);
        }
        for (int c = 0; c < nCls; ++c) {
            out.write((const char *) eps[c].data(), 4 * eps[c].size());
        }
    }

protected:
    vector<vector<int>> eps; // 最内层元素为cls-local 编号，也就是可以直接用于cls-level的graph search
};

#endif //BI_INDEX_BUILD_EP_FOR_CLSGRAPH_CUH
