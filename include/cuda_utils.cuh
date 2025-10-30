//
// Created by xuyifei on 25-5-10.
//

#ifndef BI_INDEX_CUDA_UTILS_CUH
#define BI_INDEX_CUDA_UTILS_CUH

#include <functional>
#include <cassert>
#include <numeric>
#include <cuda.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cutensor.h>
#include "common_utils.h"

#ifndef CHECK_CUDA_LAST_ERROR
#define CHECK_CUDA_RETURN_CODE(x) checkCudaReturnCode((x), __FILE__,__LINE__)
#define CHECK_CUDA_LAST_ERROR() checkCudaLastError(__FILE__, __LINE__)
#define CHECK_CUDA_CURRENT_LAST_ERROR() checkCudaCurrentLastError(__FILE__, __LINE__)
#define CHECK_CUBLAS_STATUS(x) checkCublasStatus(x,__FILE__,__LINE__)
#define CHECK_CUTENSOR(x) checkCutensorReturnCode(x,__FILE__,__LINE__)
#endif

#define CUDA_SYNC_STREAM(stream) CHECK_CUDA_RETURN_CODE(cudaStreamSynchronize(stream))

void forEachGpu(int nGpu, std::function<void(int)> func);

void checkCudaReturnCode(int code, const char *file, int line);

void checkCudaLastError(const char *file, int line);

void checkCudaCurrentLastError(const char *file, int line);

void checkCublasStatus(int code, const char *file, int line);

void checkCutensorReturnCode(cutensorStatus_t error, const char *file, int line);

bool isPinned(void *ptr);

#define CUDA_FREE_ALL(...) \
    do { \
        void* _vars[] = { __VA_ARGS__ }; \
        for (int _i = 0; _i < sizeof(_vars)/sizeof(_vars[0]); _i++) { \
            if(_vars[_i]){CHECK_CUDA_RETURN_CODE(cudaFree(_vars[_i]));_vars[_i]=nullptr;} \
        } \
    } while(0)

#define CUDA_FREE_HOST_ALL(...) \
    do { \
        void* _vars[] = { __VA_ARGS__ }; \
        for (int _i = 0; _i < sizeof(_vars)/sizeof(_vars[0]); _i++) { \
            if(_vars[_i]){CHECK_CUDA_RETURN_CODE(cudaFreeHost(_vars[_i]));_vars[_i]=nullptr;} \
        } \
    } while(0)

#define CUDA_HOST_UNREGISTER_ALL(...) \
    do { \
        void* _vars[] = { __VA_ARGS__ }; \
        for (int _i = 0; _i < sizeof(_vars)/sizeof(_vars[0]); _i++) { \
            CHECK_CUDA_RETURN_CODE(cudaHostUnregister(_vars[_i])); \
        } \
    } while(0)

#define CUDA_MALLOC_ARR(_arr, _n, _size) \
    for(size_t _i=0;_i<(_n);++_i){            \
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&((_arr)[_i]),(_size)));      \
    }

#define CUDA_FREE_VECTOR(_vec) \
    for(auto &_x:_vec){                   \
        if(_x){CHECK_CUDA_RETURN_CODE(cudaFree((_x)));_x=nullptr;}                                      \
    }

#define CUDA_FREE_ARR(_arr, _n) \
     for(size_t _i=0;_i<(_n);++_i){            \
        CHECK_CUDA_RETURN_CODE(cudaFree(((_arr)[_i])));      \
    }

#define CUDA_DESTROY_STREAM(_stream) \
    if(_stream){CHECK_CUDA_RETURN_CODE(cudaStreamDestroy(_stream));}

#define CUDA_GET_DEVICE_COUNT(ngpu) \
    do{ \
        int _ngpu; \
        CHECK_CUDA_RETURN_CODE(cudaGetDeviceCount(&_ngpu)); \
        ngpu=_ngpu; \
    }while(0)


void CUDART_CB callback_cuda_free_host(cudaStream_t stream, cudaError_t status, void* userData);

// 阻塞式
// 行布局转列布局
template<typename T>
requires(std::is_same_v<T, float>)
void devTranspose(int nRow, int nCol, const T *rowDevMat, T *colDevMat, cublasLtHandle_t handler, cudaStream_t stream) {
    cudaDataType_t cudaType;
    if constexpr (std::is_same_v<T, float>) {
        cudaType = CUDA_R_32F;
    } else if constexpr (std::is_same_v<T, int8_t>) {
        cudaType = CUDA_R_8I;
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        cudaType = CUDA_R_8U;
    } else {
        assert(false);
    }
    cublasLtMatrixTransformDesc_t transformDesc;
    cublasLtMatrixTransformDescCreate(&transformDesc, cudaType); // 计算类型（不影响 int8 转置）
    // 设置转置操作（A^T）
    cublasOperation_t opTranspose = CUBLAS_OP_T;
    cublasLtMatrixTransformDescSetAttribute(
            transformDesc,
            CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA,
            &opTranspose,
            sizeof(opTranspose));
    cublasLtMatrixLayout_t inLayout, outLayout;
    cublasLtMatrixLayoutCreate(&inLayout, cudaType, nCol, nRow, nCol);
    cublasLtMatrixLayoutCreate(&outLayout, cudaType, nRow, nCol, nRow);

    // 缩放因子（alpha=1, beta=0）
    const float falpha = 1.0f, fbeta = 0.0f;
    const int ialpha = 1, ibeta = 0;
    const void *pa, *pb;
    if constexpr (std::is_same_v<T, float>) {
        pa = &falpha;
        pb = &fbeta;
    } else if constexpr (std::is_same_v<T, uint8_t> || std::is_same_v<T, int8_t>) {
        pa = &ialpha;
        pb = &ibeta;
    }
    // 执行矩阵变换（input^T → output）
    CHECK_CUBLAS_STATUS(cublasLtMatrixTransform(
            handler,
            transformDesc,
            pa,
            rowDevMat, inLayout,
            pb,
            nullptr, nullptr,     // B: 不使用（设为 nullptr）
            colDevMat, outLayout,  // C: 输出矩阵（rows 是主维度）
            stream));
    CUDA_SYNC_STREAM(stream);
    // 清理资源
    CHECK_CUBLAS_STATUS(cublasLtMatrixTransformDescDestroy(transformDesc));
    CHECK_CUBLAS_STATUS(cublasLtMatrixLayoutDestroy(inLayout));
    CHECK_CUBLAS_STATUS(cublasLtMatrixLayoutDestroy(outLayout));
}

template<typename T>
inline constexpr cutensorDataType_t toCutensorDataType() {
    if constexpr (std::is_same_v<T, float>) {
        return CUTENSOR_R_32F;
    } else if constexpr (std::is_same_v<T, int>) {
        return CUTENSOR_R_32I;
    } else if constexpr (std::is_same_v<T, int8_t>) {
        return CUTENSOR_R_8I;
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        return CUTENSOR_R_8U;
    } else {
        assert(false);
    }
}

// e,g, mode: {1,0,2} 交换前两个维度
template<typename T, int N_DIM>
requires(N_DIM >= 2 && sizeof(T) == 4)
void devPermutation(std::array<int64_t, N_DIM> &dims, std::array<int, N_DIM> &mode, const T *input, T *output,
                    cutensorHandle_t cutHandler, cudaStream_t stream) {
//#pragma message ("WARNING! this function is not recommended!!!")
    std::array<int, N_DIM> inMode;
    std::iota(inMode.begin(), inMode.end(), 0);
    auto &outMode = mode;
    auto &inDims = dims;
    std::array<int64_t, N_DIM> outDims;
    for (int i = 0; i < N_DIM; ++i) {
        outDims[i] = inDims[mode[i]];
    }
    std::array<int64_t, N_DIM> inStrides;
    std::array<int64_t, N_DIM> outStrides;
    inStrides[N_DIM - 1] = 1;
    outStrides[N_DIM - 1] = 1;
    for (int i = N_DIM - 2; i >= 0; --i) {
        inStrides[i] = inStrides[i + 1] * inDims[i + 1];
        outStrides[i] = outStrides[i + 1] * outDims[i + 1];
    }
    auto dataType = CUTENSOR_R_32F;
    cutensorTensorDescriptor_t inDesc, outDesc;
    CHECK_CUTENSOR(
            cutensorCreateTensorDescriptor(cutHandler, &inDesc, N_DIM, inDims.data(), inStrides.data(), dataType, 256));
    CHECK_CUTENSOR(
            cutensorCreateTensorDescriptor(cutHandler, &outDesc, N_DIM, outDims.data(), outStrides.data(), dataType,
                                           256));
    cutensorOperationDescriptor_t opDesc;
    cutensorComputeDescriptor_t const descCompute = CUTENSOR_COMPUTE_DESC_32F;
    CHECK_CUTENSOR(cutensorCreatePermutation(cutHandler, &opDesc, inDesc, inMode.data(), CUTENSOR_OP_IDENTITY, outDesc,
                                             outMode.data(), descCompute));
    cutensorPlanPreference_t planPref;
    CHECK_CUTENSOR(cutensorCreatePlanPreference(cutHandler, &planPref, CUTENSOR_ALGO_DEFAULT, CUTENSOR_JIT_MODE_NONE));
    cutensorPlan_t plan;
    CHECK_CUTENSOR(cutensorCreatePlan(cutHandler, &plan, opDesc, planPref, 0));
    const static float alpha = 1.0f;
    CHECK_CUTENSOR(cutensorPermute(cutHandler, plan, &alpha, input, output, stream));
    CUDA_SYNC_STREAM(stream);
    CHECK_CUTENSOR(cutensorDestroyPlan(plan));
    CHECK_CUTENSOR(cutensorDestroyOperationDescriptor(opDesc));
    CHECK_CUTENSOR(cutensorDestroyPlanPreference(planPref));
    CHECK_CUTENSOR(cutensorDestroyTensorDescriptor(inDesc));
    CHECK_CUTENSOR(cutensorDestroyTensorDescriptor(outDesc));

}

namespace devTranspose_ns {
    namespace kernel_ns {
        // N_DIM<=32
        template<typename T_IN, typename T_OUT, int N_DIM>
        __global__ void
        permute(const T_IN *__restrict__ input, T_OUT *__restrict__ output, const int64_t *__restrict__ inStride,
                const int64_t *__restrict__ outStride, int64_t nEle, int nRepeat) {
            __shared__ int64_t sInStride[N_DIM], sOutStride[N_DIM];
            if(threadIdx.x<N_DIM){
                sInStride[threadIdx.x]=inStride[threadIdx.x];
                sOutStride[threadIdx.x]=outStride[threadIdx.x];
            }
            __syncthreads();
            int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            int64_t nThread = blockDim.x * gridDim.x;
            for (int r = 0; r < nRepeat && idx <= nEle; ++r, idx += nThread) {
                auto reminder = idx;
                uint64_t inIdx = 0;
#pragma unroll
                for (int i = 0; i < N_DIM; ++i) {
                    auto t = sOutStride[i];
                    inIdx += (reminder / t) * sInStride[i];
                    reminder %= t;
                }
                if constexpr (std::is_same_v<T_IN, T_OUT>) {
                    output[idx] = input[inIdx];
                } else {
                    output[idx] = static_cast<T_OUT>(input[inIdx]);
                }
            }
        }
    }
}

template<typename T_IN, typename T_OUT, int N_DIM>
void devPermutation(const std::array<int64_t, N_DIM> &dims, const std::array<int, N_DIM> &mode, const T_IN *input,
                    T_OUT *output, cudaStream_t stream) {
    static_assert(N_DIM >= 2);
    std::array<int64_t, N_DIM> inStrides, outStrides, outDims, inStrides1;
    const std::array<int64_t, N_DIM> &inDims = dims;;
    inStrides[N_DIM - 1] = 1;
    outStrides[N_DIM - 1] = 1;
    int64_t nEle = 1;
    // e.g. mode {1,2,0}  inDims {2,3,4} outDims {3,4,2}
#pragma unroll
    for (int i = 0; i < N_DIM; ++i) {
        outDims[i] = dims[mode[i]];
        nEle *= outDims[i];
    }
#pragma unroll
    for (int i = N_DIM - 2; i >= 0; --i) {
        inStrides[i] = inStrides[i + 1] * inDims[i + 1];
        outStrides[i] = outStrides[i + 1] * outDims[i + 1];
    }
#pragma unroll
    for (int i = 0; i < N_DIM; ++i) {
        inStrides1[i] = inStrides[mode[i]];
    }
    int64_t *devInStrides, *devOutStrides;
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devInStrides, sizeof(int64_t) * N_DIM));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devOutStrides, sizeof(int64_t) * N_DIM));
    CHECK_CUDA_RETURN_CODE(
            cudaMemcpyAsync(devInStrides, inStrides1.data(), N_DIM * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA_RETURN_CODE(
            cudaMemcpyAsync(devOutStrides, outStrides.data(), N_DIM * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
    dim3 gridDim(1);
    int nRepeat = 1;
    if (nEle >= 1024 * 32 * 2) {
        gridDim.x = 1024;
        nRepeat = NUM_ITER(nEle, 1024 * 32);
    } else {
        gridDim.x = NUM_ITER(nEle, 32);
    }
    devTranspose_ns::kernel_ns::permute<T_IN, T_OUT, N_DIM><<<gridDim, 32, 0, stream>>>(input, output, devInStrides, devOutStrides, nEle, nRepeat);
    CUDA_SYNC_STREAM(stream);
    CUDA_FREE_ALL(devInStrides, devOutStrides);
}

#endif //BI_INDEX_CUDA_UTILS_CUH
