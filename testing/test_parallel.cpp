//
// Created by xuyifei on 26-3-20.
//
#include <vector>
#include <stdint.h>
#include <chrono>
#include <omp.h>
#include "parallel.hpp"

template<typename T>
T single(const uint64_t n){
    uint64_t ans1=0;
    auto start1 = std::chrono::high_resolution_clock::now();
    for(unsigned i=1;i<n;++i){
        uint64_t a=1;
        for(unsigned j=1;j<=i;++j){
            a*=j;
        }
        ans1+=a;
    }
    auto end1 = std::chrono::high_resolution_clock::now();
    auto time1 = std::chrono::duration_cast<std::chrono::milliseconds>(end1 - start1).count();
    std::cout<<ans1<<std::endl;
    return time1;
}

template<typename T>
T parlay(const uint64_t n){
    std::vector<uint64_t> vec;

    vec.resize(32,0);
    uint64_t ans2=0;
    auto start2 = std::chrono::high_resolution_clock::now();
    parallel_ns::parallel_for(1,n,[&](uint64_t x){
        uint64_t t=1;
        for(unsigned i=1;i<=x;++i){
            t*=i;
        }
        vec[parallel_ns::worker_id()]+=t;
    });
    for(auto x:vec){
        ans2+=x;
    }
    auto end2 = std::chrono::high_resolution_clock::now();
    auto time2 = std::chrono::duration_cast<std::chrono::milliseconds >(end2 - start2).count();
    std::cout<<ans2<<std::endl;
    return time2;
}

template<typename T>
T open(const uint64_t n){
    std::vector<uint64_t> vec;

    vec.resize(32,0);
    uint64_t ans2=0;
    auto start2 = std::chrono::high_resolution_clock::now();
#pragma omp parallel for schedule(dynamic,1)
    for(auto x=1;x<n;++x){
        uint64_t t=1;
        for(unsigned i=1;i<=x;++i){
            t*=i;
        }
        vec[omp_get_thread_num()]+=t;
    }
    for(auto x:vec){
        ans2+=x;
    }
    auto end2 = std::chrono::high_resolution_clock::now();
    auto time2 = std::chrono::duration_cast<std::chrono::milliseconds >(end2 - start2).count();
    std::cout<<ans2<<std::endl;
    return time2;
}

int main(){
    const uint64_t n=100000;
    auto time1 = single<long long>(n);
    auto time2 = parlay<long long>(n);
    auto time3= open<long long>(n);
    std::cout<<time1<<" "<<time2<<" "<<time3<<std::endl;
    return 0;
}