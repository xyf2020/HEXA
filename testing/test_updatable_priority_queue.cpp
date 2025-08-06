//
// Created by xuyifei on 25-7-23.
//
#include <vector>
#include <iostream>
#include "common_utils.h"
#include "random_utils.h"

using std::vector;

//  812,577,826,536,222,273,54,163,150,601,584,44,894,398,22,218,716,563,842,540,215,692,664,247,95,213,28,586,250,231,258,307,662,40,849,89,991,310,804,968,196,772,665,909,504,318,786,454,468,983,781,205,150,318,254,607,318,406,622,314,623,325,411,644,159,868,128,912,253,476,816,719,716,280,291,462,358,136,687,769,745,693,995,126,151,583,535,161,172,241,208,430,35,140,144,831,164,287,923,917
// 348,831,906,332,552,461,365,504,193,136,799,82,597,560,472,78,905,16,217,935
int main() {
    vector<int> a(100);
    for (int i = 0; i < a.size(); ++i) {
        a[i] = RandomUtils::nextInt(0, 1000);
    }
    int k = 10;
    std::sort(a.begin(), a.end());
    int xk = a[k - 1];
    std::cout << "xk: " << xk << std::endl;
    RandomUtils::shuffle(a.data(), a.size());
//    vector<int> a{348, 831, 906, 332, 552, 461, 365, 504, 193, 136, 799, 82, 597, 560, 472, 78, 905, 16, 217, 935};
//    int xk=461;
//    int k=10;
    updatable_priority_queue<int> q;
    for (auto x: a) {
        std::cout << x << ",";
        q.update(x, k);
    }
    std::cout << std::endl;
    assert(q.top() == xk);
    return 0;
}