//
// Created by xuyifei on 25-6-15.
//

#ifndef BI_INDEX_MATH_UTILS_H
#define BI_INDEX_MATH_UTILS_H

#include <vector>
#include <cassert>

using std::vector, std::pair;
namespace regression_ns {
    // 普通最小二乘拟合 y = ax + b
    // return [a,b]
    pair<double, double>
    linearFit(const vector<double> &x, const vector<double> &y, bool verbose = false);


    // 普通最小二乘拟合 y = ax + b
    // 输入[x,y]
    // return [a,b]
    pair<double, double>
    linearFit(const vector<pair<double,double>> &xy, bool verbose = false);

    // 线性拟合但是没有截距，截距=0
    double linearFitNoIntercept(const vector<double> &x, const vector<double> &y,  bool verbose = false);
    double linearFitNoIntercept(const vector<pair<double,double>> &xy,  bool verbose = false);

    // y=a log (x+b)+c
    // return mse loss
    double logFit(const double *x, const double *y, int n, double &a, double &b,double &c);

}
namespace correlation_ns{
    double spearmanCorrelation(const double *x, const double *y, int n);
}
#endif //BI_INDEX_MATH_UTILS_H
