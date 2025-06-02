//
// Created by xuyifei on 25-5-13.
//

#ifndef BI_INDEX_GPU_DISTANCE_UTILS_CUH
#define BI_INDEX_GPU_DISTANCE_UTILS_CUH

#include <cublas_v2.h>
#include <cuda.h>
#include "distance_utils.h"
#include "kernels.cuh"
#include "common_utils.h"
#include "cuda_utils.cuh"

namespace gpu_distance_utils {
    // (x,y)->dist
    // x: (nx,dim)row, y:(ny,dim)row, dist:(nx,ny)row
    template<typename vec_t, typename res_t, DistanceType distType>
    void crossDistance(int dim, int nx, int ny, vec_t *x, vec_t *y, res_t *dist, cublasLtHandle_t ltHandler, cudaStream_t stream) {
        assert(nx > 0);
        assert(ny > 0);
        vec_t *devX, *devY;
        res_t *devDist;
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devX, sizeof(vec_t) * dim * std::max(nx, ny)));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devY, sizeof(vec_t) * dim * ny));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devDist, sizeof(res_t) * nx * ny));
        CHECK_CUDA_RETURN_CODE(cudaHostRegister(x, sizeof(vec_t) * dim * nx, cudaHostRegisterDefault));
        if (x != y) { CHECK_CUDA_RETURN_CODE(cudaHostRegister(y, sizeof(vec_t) * dim * ny, cudaHostRegisterDefault)); }
        CHECK_CUDA_RETURN_CODE(cudaHostRegister(dist, sizeof(res_t) * nx * ny, cudaHostRegisterDefault));
        CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(devX, y, sizeof(vec_t) * dim * ny, cudaMemcpyHostToDevice, stream));
        devTranspose(ny, dim, devX, devY, ltHandler,stream);
        CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(devX, x, sizeof(vec_t) * dim * nx, cudaMemcpyHostToDevice, stream));
        const int TILE = 32;
        dim3 gridDim(NUM_ITER(nx, 32), NUM_ITER(ny, 32));
        dim3 blockDim(32);
        kernel_ns::distance_computing::crossDistance<vec_t, res_t, distType, TILE><<<gridDim, blockDim, dim *
                                                                                                        sizeof(vec_t), stream>>>(dim, nx, ny, devX, devY, devDist);
        CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(dist, devDist, sizeof(res_t) * nx * ny, cudaMemcpyDeviceToHost, stream));
        CUDA_SYNC_STREAM(stream);
        if (x != y) {
            CUDA_HOST_UNREGISTER_ALL(x, y, dist);
        } else {
            CUDA_HOST_UNREGISTER_ALL(x, dist);
        }
        CUDA_FREE_ALL(devX, devY, devDist);
    }
}

#endif //BI_INDEX_GPU_DISTANCE_UTILS_CUH
