//
// Created by xuyifei on 25-5-9.
//

#ifndef BI_INDEX_RANDOM_UTILS_H
#define BI_INDEX_RANDOM_UTILS_H

#include <mutex>
#include <random>
#include <algorithm>
#include <vector>
#include <cassert>
#include <unordered_set>
#include "logger.h"

class RandomUtils {
    RandomUtils() = delete;

    ~RandomUtils() = delete;

    static thread_local std::mt19937 generator;
    static std::once_flag init_flag;
    static std::uniform_int_distribution<int> i01_dist;
    static std::uniform_real_distribution<float> f01_dist;
    static std::uniform_real_distribution<float> fn11_dist;

    static void initGenerator() {
        std::random_device rd;
        generator.seed(rd());
    }

public:
    static bool nextBool() {
        std::call_once(init_flag, initGenerator);
        return 1 == i01_dist(generator);
    }

    // [min,max]
    static int nextInt(int min, int max) {
        std::call_once(init_flag, initGenerator);
        std::uniform_int_distribution<int> distribution(min, max);
        return distribution(generator);
    }

    static float nextFloat(float min, float max) {
        std::call_once(init_flag, initGenerator);
        if (max == 1) {
            if (min == 0) {
                return f01_dist(generator);
            } else if (min == -1) {
                return fn11_dist(generator);
            }
        }
        std::uniform_real_distribution<float> distribution(min, max);
        return distribution(generator);
    }

    template<class T>
    static void shuffle(T *arr, size_t n) {
        std::call_once(init_flag, initGenerator);
        std::shuffle(arr, arr + n, generator);
    }


    // 从0到n-1中随机选择k个填入result
    static void sampleInteger(std::vector<uint32_t> &result, uint32_t n, uint32_t k) {
        std::call_once(init_flag, initGenerator);
        if (20 * k < n) {
            std::unordered_set<int> selected;
            std::uniform_int_distribution<int> dist(0, n - 1);
            while (selected.size() < k) {
                selected.insert(dist(generator));
            }
            result.clear();
            result.reserve(k);
            result.assign(selected.begin(), selected.end());
        } else if (k < n) {
            result.resize(n);
            std::iota(result.begin(), result.end(), 0);
            for (int i = 0; i < k; ++i) {
                std::uniform_int_distribution<uint32_t> dist(i, n - 1);
                uint32_t j = dist(generator);
                std::swap(result[i], result[j]);
            }
            result.resize(k);
        } else if (k == n) {
            result.resize(n);
            std::iota(result.begin(), result.end(), 0);
        } else {
            biindex::cerr << "Error! k>n" << std::endl;
        }
    }

    template<typename T>
    static void fullArr(T minVal, T maxVal, T *arr, size_t n) {
        std::call_once(init_flag, initGenerator);
        if constexpr (std::is_same_v<T, int>) {
            std::uniform_int_distribution<int> dist(minVal, maxVal);
            for (size_t i = 0; i < n; i++) {
                arr[i] = dist(generator);
            }
        } else if constexpr (std::is_same_v<T, float>) {
            std::uniform_real_distribution<float> dist(minVal, maxVal);
            for (size_t i = 0; i < n; i++) {
                arr[i] = dist(generator);
            }
        } else if constexpr (std::is_same_v<T, uint8_t>) {
            std::uniform_int_distribution<uint8_t> dist(minVal, maxVal);
            for (size_t i = 0; i < n; i++) {
                arr[i] = static_cast<uint8_t>(dist(generator));
            }
        } else if constexpr (std::is_same_v<T, int8_t>) {
            std::uniform_int_distribution<int8_t> dist(minVal, maxVal);
            for (size_t i = 0; i < n; i++) {
                arr[i] = static_cast<int8_t>(dist(generator));
            }
        } else {
            assert(false);
        }
    }
    static std::vector<std::vector<float>> generateRandomOrthogonalMatrix(int n) {
        // 初始化随机数生成器
        std::random_device rd;
        std::mt19937 gen(rd());
        std::normal_distribution<double> dist(0.0, 1.0);  // 使用double生成随机数

        // 创建并填充随机矩阵（使用double精度）
        std::vector<std::vector<double>> A(n, std::vector<double>(n));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                A[i][j] = dist(gen);
            }
        }

        // Gram-Schmidt正交化过程（使用double精度计算）
        std::vector<std::vector<double>> Q(n, std::vector<double>(n, 0.0));

        for (int j = 0; j < n; ++j) {
            std::vector<double> v = A[j];

            for (int i = 0; i < j; ++i) {
                double dot = 0.0;
                for (int k = 0; k < n; ++k) {
                    dot += Q[i][k] * A[j][k];
                }

                for (int k = 0; k < n; ++k) {
                    v[k] -= dot * Q[i][k];
                }
            }

            double norm = 0.0;
            for (double x : v) {
                norm += x * x;
            }
            norm = std::sqrt(norm);

            for (int k = 0; k < n; ++k) {
                Q[j][k] = v[k] / norm;
            }
        }

        // 转置并转换为float
        std::vector<std::vector<float>> result(n, std::vector<float>(n));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                result[i][j] = static_cast<float>(Q[j][i]);
            }
        }

        return result;
    }
};

#endif //BI_INDEX_RANDOM_UTILS_H
