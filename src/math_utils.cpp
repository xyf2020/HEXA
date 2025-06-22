//
// Created by xuyifei on 25-6-15.
//
#include <iostream>
#include <gsl/gsl_fit.h>
#include <gsl/gsl_statistics.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_multifit_nlin.h>
#include <algorithm>
#include <numeric>
#include "math_utils.h"

using std::vector, std::pair;
namespace regression_ns {
    // 普通最小二乘拟合 y = ax + b
    // return [a,b]
    pair<double, double>
    linearFit(const vector<double> &x, const vector<double> &y, bool verbose) {
        assert(x.size() == y.size());
        assert(x.size() >= 2);
        double c0, c1, cov00, cov01, cov11, sumsq;
        gsl_fit_linear(x.data(), 1, y.data(), 1, x.size(),
                       &c1, &c0, &cov00, &cov01, &cov11, &sumsq);
        if (verbose) {
            using std::cout, std::endl;
            cout << "普通最小二乘拟合结果:" << endl;
            cout << "斜率 a = " << c0 << endl;
            cout << "截距 b = " << c1 << endl;
            cout << "协方差矩阵:" << endl;
            cout << "  cov00 = " << cov00 << " (截距方差)" << endl;
            cout << "  cov01 = " << cov01 << " (协方差)" << endl;
            cout << "  cov11 = " << cov11 << " (斜率方差)" << endl;
            cout << "残差平方和 = " << sumsq << endl;

            // 计算R平方
            double r = gsl_stats_correlation(x.data(), 1, y.data(), 1, x.size());
            cout << "相关系数 R = " << r << endl;
            cout << "R平方 = " << r * r << endl;
        }
        return std::make_pair(c0, c1);
    }

    // 普通最小二乘拟合 y = ax + b
    // 输入[x,y]
    // return [a,b]
    pair<double, double>
    linearFit(const vector<pair<double, double>> &xy, bool verbose) {
        vector<double> x(xy.size()), y(xy.size());
        for (size_t i = 0; i < xy.size(); ++i) {
            x[i] = xy[i].first;
            y[i] = xy[i].second;
        }
        return linearFit(x, y, verbose);
    }

    // 线性拟合但是没有截距，截距=0
    double linearFitNoIntercept(const vector<double> &x, const vector<double> &y, bool verbose) {
        assert(x.size() == y.size());
        assert(x.size() >= 2);
        double c0, cov00, sumsq;
        gsl_fit_mul(x.data(), 1, y.data(), 1, 5, &c0, &cov00, &sumsq);
        if (verbose) {
            printf("拟合结果: y = %.3f x\n", c0);
            printf("斜率方差: cov11=%.3f\n", cov00);
            printf("残差平方和: %.3f\n", sumsq);
        }
        return c0;
    }

    double linearFitNoIntercept(const vector<pair<double, double>> &xy, bool verbose) {
        vector<double> x(xy.size()), y(xy.size());
        for (size_t i = 0; i < xy.size(); ++i) {
            x[i] = xy[i].first;
            y[i] = xy[i].second;
        }
        return linearFitNoIntercept(x, y, verbose);
    }

    namespace logFit_ns {
        struct data {
            int n;
            const double *x;
            const double *y;
        };

        int log_f(const gsl_vector *params, void *data, gsl_vector *f) {
            size_t n = ((struct data *) data)->n;
            const double *x = ((struct data *) data)->x;
            const double *y = ((struct data *) data)->y;

            double a = gsl_vector_get(params, 0);
            double b = gsl_vector_get(params, 1);
            double c = gsl_vector_get(params, 2);

            for (size_t i = 0; i < n; i++) {
                double Yi = a * log(x[i] + b) + c;
                gsl_vector_set(f, i, Yi - y[i]);
            }

            return GSL_SUCCESS;
        }
    }

    // y=a log (x+b)+c
    // return the mse loss
    double logFit(const double *x, const double *y, int n, double &a, double &b, double &c) {
        const gsl_multifit_fdfsolver_type *T = gsl_multifit_fdfsolver_lmsder;
        gsl_multifit_fdfsolver *s;
        int status;
        size_t iter = 0;
        const size_t p = 3;  // number of parameters (a b c)

        gsl_multifit_function_fdf f;
        struct logFit_ns::data d = {n, x, y};

        double params_init[3] = {1.0, 1.0, 1.0};  // initial guess for a and b
        gsl_vector_view params = gsl_vector_view_array(params_init, p);

        f.f = &logFit_ns::log_f;
        f.df = NULL;  // let GSL compute numerical derivatives
        f.n = n;
        f.p = p;
        f.params = &d;

        s = gsl_multifit_fdfsolver_alloc(T, n, p);
        gsl_multifit_fdfsolver_set(s, &f, &params.vector);

        do {
            iter++;
            status = gsl_multifit_fdfsolver_iterate(s);

            if (status)
                break;

            status = gsl_multifit_test_delta(s->dx, s->x, 1e-4, 1e-4);
        } while (status == GSL_CONTINUE && iter < 500);

        a = gsl_vector_get(s->x, 0);
        b = gsl_vector_get(s->x, 1);
        c = gsl_vector_get(s->x, 2);

        gsl_multifit_fdfsolver_free(s);
        double mse = 0.0;
        for (int i = 0; i < n; ++i) {
            double Yi = a * log(x[i] + b) + c;
            mse += (Yi - y[i]) * (Yi - y[i]);
        }
        mse /= n;
        return mse;
    }
}
namespace correlation_ns{

    namespace spearman_ns {
        template<typename T>
        vector<double> computeRanks(const T *data, int n) {
            vector<size_t> indices(n);
            std::iota(indices.begin(), indices.end(), 0); // 填充0,1,2,...,n-1

            // 根据数据值排序索引
            std::sort(indices.begin(), indices.end(),
                 [&data](size_t i1, size_t i2) { return data[i1] < data[i2]; });

            vector<double> ranks(n);
            for (size_t i = 0; i < indices.size();) {
                // 查找相同值的范围
                size_t j = i;
                while (j < indices.size() && data[indices[j]] == data[indices[i]]) {
                    ++j;
                }
                // 计算平均秩次
                double rank = 0.5 * (i + j - 1) + 1; // +1因为秩次通常从1开始
                for (size_t k = i; k < j; ++k) {
                    ranks[indices[k]] = rank;
                }
                i = j;
            }
            return ranks;
        }
    }

    double spearmanCorrelation(const double *x, const double *y, int n) {
        vector<double> rank_x = std::move(spearman_ns::computeRanks(x, n));
        vector<double> rank_y = std::move(spearman_ns::computeRanks(y, n));
        vector<double> diff(rank_x.size());
        for (size_t i = 0; i < diff.size(); ++i) {
            diff[i] = rank_x[i] - rank_y[i];
        }
        double sum_diff_sq = std::accumulate(diff.begin(), diff.end(), 0.0,
                                             [](double s, double x) { return s + x * x; });
        double dn = static_cast<double>(n);
        double correlation = 1.0 - (6.0 * sum_diff_sq) / (dn * (dn * dn - 1.0));
        return correlation;
    }
}