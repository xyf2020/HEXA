//
// Created by xuyifei on 25-5-13.
//

#ifndef BI_INDEX_DISTANCE_UTILS_H
#define BI_INDEX_DISTANCE_UTILS_H
#include <cstdint>
#include <string>
#include <cassert>
#include <xmmintrin.h>
#include <pmmintrin.h>
#include <smmintrin.h>
#include <immintrin.h>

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
        class Querier {
        public:
            Querier(int dim, const res_t *query) : dim(dim), query(query), f(dim % 4 == 0) {
                assert(dim % 4 == 0);
                assert(reinterpret_cast<uintptr_t>(query) % 16 == 0);
            }

            float operator()(const vec_t *px) const {
                res_t res;
                if (f && reinterpret_cast<uintptr_t>(px) % 16 == 0)[[likely]] {
                    if constexpr (std::is_same_v<res_t, float> && std::is_same_v<vec_t, float>) {
                        __m128 res128 = _mm_setzero_ps();
                        for (int d = 0; d < dim; d += 4) {
                            __m128 mq = _mm_load_ps(query + d);
                            __m128 mx = _mm_load_ps(px + d);
                            if constexpr (distType == DistanceType::l2) {
                                mx = _mm_sub_ps(mq, mx);
                                mx = _mm_mul_ps(mx, mx);
                            } else if constexpr (distType == DistanceType::cosine) {
                                mx = _mm_mul_ps(mq, mx);
                            }
                            res128 = _mm_add_ps(res128, mx);
                        }
                        res128 = _mm_hadd_ps(res128, res128);
                        res128 = _mm_hadd_ps(res128, res128);
                        _mm_store_ss(&res, res128);
                    } else if constexpr (std::is_same_v<res_t, int> && std::is_same_v<vec_t, uint8_t>) {
                        __m128i res128 = _mm_setzero_si128();
                        for (int d = 0; d < dim; d += 4) {
                            __m128i mq = _mm_load_si128(query + d);
                            __m128i mx = _mm_loadu_si32(px + d);
                            mx = _mm_cvtepu8_epi32(mx);
                            if constexpr (distType == DistanceType::l2) {
                                mx = _mm_sub_epi32(mq, mx);
                                mx = _mm_mullo_epi32(mx, mx);
                            } else if constexpr (distType == DistanceType::cosine) {
                                mx = _mm_mullo_epi32(mq, mx);
                            }
                            res128 = _mm_add_epi32(res128, mx);
                        }
                        res128 = _mm_hadd_epi32(res128, res128);
                        res128 = _mm_hadd_epi32(res128, res128);
                        _mm_storeu_si32(&res, res128);
                    } else {
                        res = 0;
                        for (int i = 0; i < dim; ++i) {
                            if constexpr (distType == DistanceType::l2) {
                                res_t t = static_cast<res_t>(px[i]) - query[i];
                                res += t * t;
                            } else if constexpr (distType == DistanceType::cosine) {
                                res += static_cast<res_t>(px[i]) * query[i];
                            }
                        }
                    }
                } else {
                    res = 0;
                    for (int i = 0; i < dim; ++i) {
                        if constexpr (distType == DistanceType::l2) {
                            res_t t = static_cast<res_t>(px[i]) - query[i];
                            res += t * t;
                        } else if constexpr (distType == DistanceType::cosine) {
                            res += static_cast<res_t>(px[i]) * query[i];
                        }
                    }
                }
                if constexpr (distType == DistanceType::l2) {
                    return res;
                } else {
                    return -res;
                }
            }

        protected:
            bool f;
            int dim;
            const res_t *query;
        };

        static inline res_t dist(const vec_t *px, const vec_t *py, int dim) {
            if constexpr (distType == DistanceType::l2) {
                if constexpr (std::is_same_v<vec_t, res_t> && std::is_same_v<res_t, float>) {
                    if (dim >= 32 && (reinterpret_cast<uintptr_t>(px) & 15) == 0 &&
                        (reinterpret_cast<uintptr_t>(py) & 15) == 0) {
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
            int i = 0;
            for (; i < dim - 3; i += 4) {
                auto *px4 = reinterpret_cast<const __m128 *>(px + i);
                auto *py4 = reinterpret_cast<const __m128 *>(py + i);
                auto diff = _mm_sub_ps(*px4, *py4);
                res128 = _mm_add_ps(res128, _mm_mul_ps(diff, diff));
            }
            float res;
            _mm_hadd_ps(res128, res128);
            _mm_hadd_ps(res128, res128);
            _mm_store_ps(&res, res128);
            for (; i < dim; ++i) {
                res += (px[i] - py[i]) * (px[i] - py[i]);
            }
            return res;
        }

        // query (bytePerVec,subDim)
        // distBook (bytePerVec,256)
        template<bool transpose = false>
        // transpose=false: pivots (bytePerVce,256, subDim), transpose=true: pivots(bytePerVec,subDim,256)
        static inline void
        makeDistBook(int bytePerVec, int subDim, const float *query, const float *pivots, float *distBook) {
            if (!transpose && subDim == 4) {
                makeDistBookSD4<transpose>(bytePerVec, query, pivots, distBook);
            } else if constexpr (transpose) {
                assert(reinterpret_cast<uintptr_t>(distBook) % 64==0);
                assert(reinterpret_cast<uintptr_t>(pivots) % 64==0);
                for (int b = 0; b < bytePerVec; ++b) {
                    auto q = query + b * subDim; // (subDim,)
                    auto pv = pivots + b * 256 * subDim; // (subDim,256)
                    auto pr = distBook + b * 256; // (256,)
#pragma unroll
                    for (int i = 0; i < 256; i += 16) {
                        __m512 mr = _mm512_setzero_ps();
                        for (int d = 0; d < subDim; ++d) {
                            __m512 m1 = _mm512_load_ps(pv + d * 256 + i);
                            m1 = _mm512_sub_ps(m1, _mm512_set1_ps(q[d]));
                            m1 = _mm512_mul_ps(m1, m1);
                            mr = _mm512_add_ps(m1, mr);
                        }
                        _mm512_store_ps(pr + i, mr);
                    }
                }
            } else {
                for (int b = 0; b < bytePerVec; ++b) {
                    auto q = query + b * subDim;
                    auto pv = pivots + b * 256 * subDim;
                    auto pr = distBook + b * 256;
                    for (int i = 0; i < 256; ++i) {
                        float r = 0;
                        for (int d = 0; d < subDim; ++d) {
                            r += (q[d] - pv[i * subDim + d]) * (q[d] - pv[i * subDim + d]);
                        }
                        pr[i] = r;
                    }
                }
            }
        }

    protected:
        template<bool transpose = false>
        // transpose=false: pivots (bytePerVce,256, subDim), transpose=true: pivots(bytePerVec,subDim,256)
        static inline void
        makeDistBookSD4(int bytePerVec, const float *query, const float *pivots, float *distBook) {
            assert(reinterpret_cast<uintptr_t>(query) % 16 == 0);
            assert(reinterpret_cast<uintptr_t>(pivots) % 16 == 0);
            assert(reinterpret_cast<uintptr_t>(distBook) % 16 == 0);
            __builtin_prefetch(pivots, 0, 1);
            __builtin_prefetch(distBook, 1, 2);
            for (int b = 0; b < bytePerVec; ++b) {
                __m128 mq = _mm_load_ps(query + b * 4);
                auto pv = pivots + b * 256 * 4;
                auto pr = distBook + b * 256;
                if (b != bytePerVec - 1) {
                    __builtin_prefetch(pv + 1024, 0, 3);
                    __builtin_prefetch(pr + 256, 1, 3);
                }
#pragma unroll 4
                for (int i = 0; i < 256; ++i) {
                    __m128 mv = _mm_load_ps(pv + i * 4);
                    auto mr = _mm_sub_ps(mq, mv);
                    mr = _mm_mul_ps(mr, mr);
                    mr = _mm_hadd_ps(mr, mr);
                    mr = _mm_hadd_ps(mr, mr);
                    _mm_store_ss(pr + i, mr);
                }
            }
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
