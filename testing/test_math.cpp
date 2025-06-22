//
// Created by xuyifei on 25-6-18.
//
#include <iostream>
#include "math_utils.h"
#include "random_utils.h"

int main(){
    const size_t n = 10;
    double x[n] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0};
    double y[n] = {2.1, 2.5, 2.8, 3.0, 3.2, 3.4, 3.6, 3.7, 3.8, 3.9};
    double a, b,c;
    regression_ns::logFit(x,y,n,a,b,c);

    std::cout << "Fitted parameters: a = " << a << ", b = " << b << "c = "<<c<< std::endl;

    double spearman=correlation_ns::spearmanCorrelation(x,y,n);
    std::cout << "spearmanCorrelation: spearman = " << spearman << std::endl;
    RandomUtils::shuffle(x,n);
    spearman=correlation_ns::spearmanCorrelation(x,y,n);
    std::cout << "spearmanCorrelation: spearman = " << spearman << std::endl;
    RandomUtils::shuffle(x,n);
    spearman=correlation_ns::spearmanCorrelation(x,y,n);
    std::cout << "spearmanCorrelation: spearman = " << spearman << std::endl;
    return 0;
}