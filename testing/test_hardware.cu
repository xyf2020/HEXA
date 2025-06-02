//
// Created by xuyifei on 25-5-21.
//
#include <iostream>
#include <cuda_runtime.h>

void printGPUProperties() {
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);

    for (int i = 0; i < deviceCount; i++) {
        cudaDeviceProp deviceProp;
        cudaGetDeviceProperties(&deviceProp, i);

        std::cout << "\nDevice " << i << ": " << deviceProp.name << std::endl;
        std::cout << "======================================" << std::endl;

        // 计算能力
        std::cout << "Compute Capability: " << deviceProp.major << "." << deviceProp.minor << std::endl;

        // 显存信息
        std::cout << "Total Global Memory: " << deviceProp.totalGlobalMem / (1024.0 * 1024.0) << " MB" << std::endl;

        // 共享内存信息
        std::cout << "Max Shared Memory per Block: " << deviceProp.sharedMemPerBlock / 1024.0 << " KB" << std::endl;

        // 块和线程信息
        std::cout << "Max Threads per Block: " << deviceProp.maxThreadsPerBlock << std::endl;
        std::cout << "Max Block Dimensions: " << deviceProp.maxThreadsDim[0] << " x "
                  << deviceProp.maxThreadsDim[1] << " x " << deviceProp.maxThreadsDim[2] << std::endl;
        std::cout << "Max Grid Dimensions: " << deviceProp.maxGridSize[0] << " x "
                  << deviceProp.maxGridSize[1] << " x " << deviceProp.maxGridSize[2] << std::endl;

        // warp信息
        std::cout << "Warp Size: " << deviceProp.warpSize << std::endl;

        // 寄存器信息
        std::cout << "Max Registers per Block: " << deviceProp.regsPerBlock << std::endl;

        // 多处理器信息
        std::cout << "Number of Multiprocessors: " << deviceProp.multiProcessorCount << std::endl;

        // 其他特性
        std::cout << "Concurrent Kernels: " << (deviceProp.concurrentKernels ? "Yes" : "No") << std::endl;
        std::cout << "Device Overlap: " << (deviceProp.deviceOverlap ? "Yes" : "No") << std::endl;
        std::cout << "Integrated GPU: " << (deviceProp.integrated ? "Yes" : "No") << std::endl;

        std::cout << "======================================\n" << std::endl;
    }
}

int main() {
    printGPUProperties();
    return 0;
}