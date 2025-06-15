//
// Created by xuyifei on 25-5-13.
//

#ifndef BI_INDEX_DISTANCE_UTILS_H
#define BI_INDEX_DISTANCE_UTILS_H

#include <string>
#include <cassert>
#include <xmmintrin.h>

enum class DistanceType {
    l2,
    cosine // cosine 要求输入向量模长为1
};

DistanceType getDistanceType(const std::string &str);

namespace distance_utils {
    template<typename vec_t, typename res_t, DistanceType distType> requires(!(std::is_same_v<vec_t, float> &&
                                                                               !std::is_same_v<res_t, float>))
    class QueryDistanceComputer {
    public:
        static inline res_t dist(const vec_t *px, const vec_t *py, int dim) {
            if constexpr (distType == DistanceType::l2) {
                if constexpr (std::is_same_v<vec_t, res_t> && std::is_same_v<res_t, float>) {
                    if (dim>=32 && reinterpret_cast<uintptr_t>(px) & 15 == 0 &&
                        reinterpret_cast<uintptr_t>(py) & 15 == 0) {
                        return l2F4(px, py, dim);
                    }
                }
                return l2(px, py, dim);
            } else if constexpr (distType == DistanceType::cosine) {
                return cos(px, py, dim);
            } else {
                assert(false);
            }
        }

        static inline res_t l2(const vec_t *px, const vec_t *py, int dim) {
            res_t sum = 0;
            for (int d = 0; d < dim; ++d) {
                res_t t;
                if constexpr (std::is_same_v<vec_t, res_t>) {
                    t = px[d] - py[d];
                } else {
                    t = static_cast<res_t>(px[d]) - static_cast<res_t>(py[d]);
                }
                sum += t * t;
            }
            return sum;
        }

        static inline res_t cos(const vec_t *px, const vec_t *py, int dim) {
            res_t sum = 0;
            for (int d = 0; d < dim; ++d) {
                if constexpr (std::is_same_v<vec_t, res_t>) {
                    sum += px[d] * py[d];
                } else {
                    sum += static_cast<res_t>(px[d]) * static_cast<res_t>(py[d]);
                }
            }
            return -sum;
        }

        static inline res_t l2F4(const vec_t *px, const vec_t *py, int dim) {
            static_assert(std::is_same_v<res_t, float> && std::is_same_v<vec_t, float>);
            assert(dim % 4 == 0);
            __m128 res128 = _mm_setzero_ps();
            int i=0;
            for (; i < dim-3; i += 4) {
                auto *px4 = reinterpret_cast<const __m128 *>(px + i);
                auto *py4 = reinterpret_cast<const __m128 *>(py + i);
                auto diff = _mm_sub_ps(*px4, *py4);
                res128 = _mm_add_ps(res128, _mm_mul_ps(diff, diff));
            }
            float res[4];
            _mm_store_ps(res, res128);
            res[0] += res[1] + res[2] + res[3];
            for(;i<dim;++i){
                res[0]+=(px[i]-py[i])*(px[i]-py[i]);
            }
            return res[0];
        }

    };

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
