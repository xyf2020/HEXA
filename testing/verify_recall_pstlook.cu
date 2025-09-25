//
// Created by xuyifei on 25-7-19.
//
#include <iostream>
#include <vector>
#include <string>
#include <set>
#include <algorithm>
#include "distance_utils.h"
#include "kmeans.cuh"

using std::string, std::vector, std::pair, std::set;

void run(const vector<float> &data, const vector<float> &query, const vector<int> &gts, const int n, const int dim,
         const int nq,
         const int K, int nCls) {
    vector<float> centroids(nCls * dim);
    vector<int> labels(n);
    vector<set<int>> assign(nCls);
    {
        cublasLtHandle_t handle;
        cublasLtCreate(&handle);
        Kmeans kmeans(n, dim, nCls, data.data(), handle, 0);
        kmeans.iterate(20);
        kmeans.getCentroids(centroids.data());
        kmeans.getAssign(labels.data(), nullptr, nullptr);
        cublasLtDestroy(handle);
    }
    for (int i = 0; i < n; ++i) {
        assign[labels[i]].insert(i);
    }
    vector<int> hit(nq, 0);
#pragma omp parallel for
    for (int i = 0; i < nq; ++i) {
        distance_utils::QueryDistanceComputer<float, float, DistanceType::l2>::Querier querier(dim,
                                                                                               query.data() + i * dim);
        vector<pair<float, int>> dc;
        for (int j = 0; j < nCls; ++j) {
            dc.emplace_back(querier(centroids.data() + j * dim), j);
        }
        std::sort(dc.begin(), dc.end());
        dc.resize(K);
        set<int> gt;
        vector<int> inter;
        for(int j=0;j<100;++j){
            gt.insert(gts[i*100+j]);
        }
        for(auto x:dc){
            int c=x.second;
            inter.clear();
            std::set_intersection(gt.begin(),gt.end(),assign[c].begin(),assign[c].end(),std::back_inserter(inter));
            hit[i]+=inter.size();
        }
    }
    float avg_rec =(double)std::accumulate(hit.begin(),hit.end(),0) / nq;
//    std::cout<<"mean recall: "<<avg_rec<<std::endl;
    std::cout<<"nCls: "<<nCls<<", K: "<<K<<", mean recall: "<<avg_rec<<std::endl;
    for(auto x:hit){
        std::cout<<x<<" ";
    }
    std::cout<<std::endl<<std::endl;
}

int main() {
    const int n = 1'000'000, dim = 128, nq = 10000;
    string baseFilename = "/home/xuyifei/ann_data/sift1m/base.fbin";
    string queryFilename = "/home/xuyifei/ann_data/sift1m/sift1m_query.fbin";
    string gtFilename = "/home/xuyifei/ann_data/sift1m/sift1m_groundtruth.ibin";
    vector<float> data((size_t) n * dim);
    {
        std::ifstream in(baseFilename, std::ios::binary);
        in.seekg(8, in.beg);
        in.read((char *) data.data(), (size_t) n * dim * sizeof(float));
        assert(in.gcount() == (size_t) n * dim * sizeof(float));
    }
    vector<float> query(nq * dim);
    {
        std::ifstream in(queryFilename, std::ios::binary);
        in.seekg(8, in.beg);
        in.read((char *) query.data(), (size_t) nq * dim * sizeof(float));
        assert(in.gcount() == (size_t) nq * dim * sizeof(float));
    }
    vector<int> gts(nq * 100);
    {
        std::ifstream in(gtFilename, std::ios::binary);
        in.seekg(8, in.beg);
        in.read((char *) gts.data(), (size_t) nq * 100 * sizeof(int));
        assert(in.gcount() == (size_t) nq * 100 * sizeof(int));
    }

    run(data,query,gts,n,dim,nq,1,10); // 79
    run(data,query,gts,n,dim,nq,2,10); // 95
    run(data,query,gts,n,dim,nq,3,10); // 99

    run(data,query,gts,n,dim,nq,3,100); // 81
    run(data,query,gts,n,dim,nq,7,100); // 95
    run(data,query,gts,n,dim,nq,15,100); // 99

    run(data,query,gts,n,dim,nq,9,1000); // 81
    run(data,query,gts,n,dim,nq,30,1000); // 97
    run(data,query,gts,n,dim,nq,70,1000); // 99
    return 0;
}