//
// Created by xuyifei on 25-11-2.
//
#include <vector>
#include <string>
#include <iostream>
#include "kmeans.cuh"
#include "file_vector_reader.h"
using std::string,std::vector;
int main(){
    string dataFilename="/data1/xuyifei/ann_data/sift500m/base.500m.u8bin";
//    string dataFilename="/data1/xuyifei/ann_data/spacev1b/spacev1b_base.i8bin";
    FileVectorReader<uint8_t> reader(dataFilename);
    vector<unsigned> dev_list({0, 1, 2, 3});
    LargeKmeans<uint8_t> largeKmeans(400,reader,dev_list);
    largeKmeans.iterate(10);
    return 0;
}