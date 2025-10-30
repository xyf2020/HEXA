//
// Created by xuyifei on 25-5-10.
//
#include "cuda_utils.cuh"
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <iostream>
#include <cassert>
#include <cutensor.h>

void CUDART_CB callback_cuda_free_host(cudaStream_t stream, cudaError_t status, void* userData) {
    CHECK_CUDA_RETURN_CODE(status);
    float* pinnedMem = static_cast<float*>(userData);
    cudaError_t err = cudaFreeHost(pinnedMem);  // 检查释放是否成功
    if (err != cudaSuccess) {
        printf("cudaFreeHost failed: %s\n", cudaGetErrorString(err));
    }
}

void forEachGpu(int nGpu, std::function<void(int)> func) {
    for (int i = 0; i < nGpu; ++i) {
        cudaSetDevice(i);
        func(i);
    }
}

void checkCudaReturnCode(int code, const char *file, int line) {
    auto err = static_cast<cudaError_t>(code);
    if (err != cudaSuccess) {
        std::cerr << "CUDA error at " << file << ":" << line << " - "
                  << cudaGetErrorString(err) << std::endl;
        assert(false);
        exit(EXIT_FAILURE);
    }
}

void checkCudaLastError(const char *file, int line) {
    int prevGpu;
    cudaGetDevice(&prevGpu);
    int ngpu;
    checkCudaReturnCode(cudaGetDeviceCount(&ngpu), file, line);
    forEachGpu(ngpu, [&](int q) {
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cerr << "CUDA error at " << file << ":" << line << " - "
                      << cudaGetErrorString(err) << std::endl;
            // 可以根据需要选择终止程序
            exit(EXIT_FAILURE);
        }
    });
    cudaSetDevice(prevGpu);
}

void checkCudaCurrentLastError(const char *file, int line) {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "CUDA error at " << file << ":" << line << " - "
                  << cudaGetErrorString(err) << std::endl;
        // 可以根据需要选择终止程序
        exit(EXIT_FAILURE);
    }
}

void checkCublasStatus(int code, const char *file, int line) {
    auto stat = static_cast<cublasStatus_t >(code);
    if (stat != CUBLAS_STATUS_SUCCESS) {
        std::cerr << "Cublas Error at" << file << " : " << line << std::endl;
        std::string errInfo;
        switch (stat) {
            case CUBLAS_STATUS_NOT_INITIALIZED:
                errInfo = "CUBLAS_STATUS_NOT_INITIALIZED";
                break;
            case CUBLAS_STATUS_ALLOC_FAILED:
                errInfo = "CUBLAS_STATUS_ALLOC_FAILED";
                break;
            case CUBLAS_STATUS_INVALID_VALUE:
                errInfo = "CUBLAS_STATUS_INVALID_VALUE";
                break;
            case CUBLAS_STATUS_ARCH_MISMATCH:
                errInfo = "CUBLAS_STATUS_ARCH_MISMATCH";
                break;
            case CUBLAS_STATUS_MAPPING_ERROR:
                errInfo = "CUBLAS_STATUS_MAPPING_ERROR";
                break;
            case CUBLAS_STATUS_EXECUTION_FAILED:
                errInfo = "CUBLAS_STATUS_EXECUTION_FAILED";
                break;
            case CUBLAS_STATUS_INTERNAL_ERROR:
                errInfo = "CUBLAS_STATUS_INTERNAL_ERROR";
                break;
            case CUBLAS_STATUS_NOT_SUPPORTED:
                errInfo = "CUBLAS_STATUS_NOT_SUPPORTED";
                break;
            case CUBLAS_STATUS_LICENSE_ERROR:
                errInfo = "CUBLAS_STATUS_LICENSE_ERROR";
                break;
            default:
                errInfo = "unknown err";
        }
        std::cout << errInfo << std::endl;
        assert(false);
        exit(EXIT_FAILURE);
    }
}

void checkCutensorReturnCode(cutensorStatus_t error, const char *file, int line){
    if (error != CUTENSOR_STATUS_SUCCESS) {
        std::cerr << "cuTENSOR Error at " << file << ":" << line << ": ";
        std::cerr<<cutensorGetErrorString(error)<<std::endl;
        exit(EXIT_FAILURE);
    }
}

bool isPinned(void *ptr){
    assert(ptr);
    // 检查内存类型和是否 pinned
#if defined(__CUDA_ARCH__) || defined(__CUDACC__)
    // 主机端判断：
    // - 如果内存类型是 `cudaMemoryTypeHost` 且 `isManaged=0`，可能是 pinned
    // - 更准确的方式是检查 `attributes.type` 和 CUDA 版本
    cudaPointerAttributes attributes;
    cudaError_t err = cudaPointerGetAttributes(&attributes, ptr);
    if(err!=cudaSuccess){
        return false;
    }
    return (attributes.type == cudaMemoryTypeHost);
#else
    // 在设备代码中无法直接判断，通常由主机管理
    return false;
#endif
}