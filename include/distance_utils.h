//
// Created by xuyifei on 25-5-13.
//

#ifndef BI_INDEX_DISTANCE_UTILS_H
#define BI_INDEX_DISTANCE_UTILS_H
#include <string>
#include <cassert>

enum class DistanceType {
    l2,
    cosine // cosine 要求输入向量模长为1
};

DistanceType getDistanceType(const std::string &str);

namespace distance_utils {
    template<typename vec_t, typename res_t, DistanceType distType>
    void crossDistance(int dim, int nx, int ny, const vec_t *x, const vec_t *y, res_t *dist) {
        assert(nx > 0);
        assert(ny > 0);
        for (int xi = 0; xi < nx; ++xi) {
            auto px = x + (size_t) xi * dim;
            for (int yi = 0; yi < ny; ++yi) {
                vec_t sum = 0;
                auto py = y + (size_t) yi * dim;
                for (int d = 0; d < dim; ++d) {
                    auto xd = static_cast<res_t>(px[d]);
                    auto yd = static_cast<res_t>(py[d]);
                    if constexpr (distType == DistanceType::l2) {
                        sum += (xd - yd) * (xd - yd);
                    } else if constexpr (distType == DistanceType::cosine) {
                        sum += xd * yd;
                    } else {
                        assert(false);
                    }
                }
                dist[(size_t) xi * ny + yi] = sum;
            }
        }
    }
}

#endif //BI_INDEX_DISTANCE_UTILS_H
