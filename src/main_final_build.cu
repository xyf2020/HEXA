//
// Created by xuyifei on 25-9-24.
//
#include <iostream>
#include <string>
#include <vector>
#include "final.h"

using std::string, std::vector;

int main() {
    vector<unsigned> dev_list = {0, 1, 2, 3};
    string dataFilename = "/data1/xuyifei/ann_data/sift100m/base.fbin";
    string vecTypeName = "float";
    unsigned nGraph = 100;
    unsigned elePerPostList = 1000;
    final_ns::IndexBuilder<float> indexBuilder(dataFilename, nGraph, elePerPostList, dev_list);
    return 0;
}