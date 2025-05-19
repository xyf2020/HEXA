//
// Created by xuyifei on 25-5-12.
//
#include <vector>
#include <cassert>
#include <cublasLt.h>
#include <cuda.h>
#include "cuda_utils.cuh"
#include "random_utils.h"
#include "distance_utils.h"
#include "gpu_distance_utils.cuh"

template<typename T>
void testDevTranspose() {
    T h[] = {1, 2, 3, 4, 5, 6};
    T *d1, *d2;
    int nRow = 2, nCol = 3;
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&d1, nRow * nCol * sizeof(T)));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&d2, nRow * nCol * sizeof(T)));
    CHECK_CUDA_RETURN_CODE(cudaMemcpy(d1, h, nRow * nCol * sizeof(T), cudaMemcpyHostToDevice));
    cublasLtHandle_t handler;
    CHECK_CUBLAS_STATUS(cublasLtCreate(&handler));
    cudaStream_t stream;
    CHECK_CUDA_RETURN_CODE(cudaStreamCreate(&stream));
    devTranspose<T>(nRow, nCol, d1, d2, handler, stream);
    CHECK_CUDA_RETURN_CODE(cudaMemcpy(h, d2, nRow * nCol * sizeof(T), cudaMemcpyDeviceToHost));
    for(int i=0;i<nRow*nCol;++i){
        std::cout<<(int)h[i]<<" ";
    }
    std::cout<<std::endl;
    assert(h[0] == 1);
    assert(h[1] == 4);
    assert(h[2] == 2);
    assert(h[3] == 5);
    assert(h[4] == 3);
    assert(h[5] == 6);
    CHECK_CUBLAS_STATUS(cublasLtDestroy(handler));
    CUDA_FREE_ALL(d1, d2);
    CUDA_DESTROY_STREAM(stream);
}

void testCrossDistance() {
    int nx = 2, ny = 3, dim = 1;
    std::vector<float> x(nx * dim), y(ny * dim), distCPU(nx * ny), distGPU(nx * ny);
    RandomUtils::fullArr(0.0f, 1.0f, x.data(), x.size());
    RandomUtils::fullArr(0.0f, 1.0f, y.data(), y.size());
    cublasLtHandle_t ltHandler;
    CHECK_CUBLAS_STATUS(cublasLtCreate(&ltHandler));
    gpu_distance_utils::crossDistance<float, float, DistanceType::l2>(dim, nx, ny, x.data(), y.data(), distGPU.data(),
                                                                      ltHandler,0);
    distance_utils::crossDistance<float, float, DistanceType::l2>(dim, nx, ny, x.data(), y.data(), distCPU.data());
    CHECK_CUBLAS_STATUS(cublasLtDestroy(ltHandler));
    for (int i = 0; i < distGPU.size(); ++i) {
        assert(distGPU[i] == distCPU[i]);
    }
}

void test_permute(){
    int a=200,b=300,c=400;
    int nEle=a*b*c;
    int *d1, *d2;
    std::vector<int> h0(nEle),h1(nEle),h2(nEle);
    std::array<int,3> mode={2,1,0};
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&d1, nEle * sizeof(float)));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&d2, nEle * sizeof(float)));
    std::iota(h0.begin(), h0.end(), 0);
    CHECK_CUDA_RETURN_CODE(cudaMemcpy(d1, h0.data(), nEle * sizeof(int), cudaMemcpyHostToDevice));
    std::array<int64_t,3> dims={a,b,c};
    devPermutation<int,int,3>(dims,mode,d1,d2,0);
    CHECK_CUDA_RETURN_CODE(cudaMemcpy(h1.data(), d2, nEle * sizeof(int), cudaMemcpyDeviceToHost));
    for(int i=0;i<a;++i){
        for(int j=0;j<b;++j){
            for(int k=0;k<c;++k){
                h2[i+j*a+k*a*b]=h0[i*b*c+j*c+k];
            }
        }
    }
    for(int i=0;i<nEle;++i){
        assert(h1[i]==h2[i]);
    }
}

int main() {
//    testDevTranspose<uint8_t>();
    testDevTranspose<float>();
    testCrossDistance();
    test_permute();
    return 0;
}