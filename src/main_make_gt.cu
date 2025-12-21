#include <boost/program_options.hpp>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cub/cub.cuh>
#include <omp.h>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <queue>
#include <limits>
#include <iostream>

namespace po = boost::program_options;
using std::string, std::vector;

template<typename T>
__global__ void castColToFloatKernel(int rows,int cols,const T* __restrict__ srcCol,float* __restrict__ dstCol);

struct Args {
    string base;
    string query;
    string output;
    string dtype;
    string dist;
    vector<int> gpus;
    int batch_size;
    int limit_n;
    int nq;
};

static vector<int> parse_gpu_list(const string &s) {
    vector<int> r;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == string::npos) j = s.size();
        auto t = s.substr(i, j - i);
        if (!t.empty()) r.emplace_back(std::stoi(t));
        i = j + 1;
    }
    return r;
}

template<typename T>
static void read_bin_header(const string &filename, uint32_t &n, uint32_t &dim) {
    std::ifstream in(filename, std::ios::binary);
    in.read((char *) &n, 4);
    in.read((char *) &dim, 4);
}

template<typename T>
static void load_query(const string &filename, int &nq, int &dim, vector<T> &q) {
    std::ifstream in(filename, std::ios::binary);
    in.read((char *) &nq, 4);
    in.read((char *) &dim, 4);
    q.resize((size_t) nq * dim);
    in.read((char *) q.data(), (size_t) nq * dim * sizeof(T));
}

template<typename T> static inline T inf_val() {
    if constexpr (std::is_same_v<T, float>) return std::numeric_limits<float>::max();
    if constexpr (std::is_same_v<T, int>) return std::numeric_limits<int>::max();
}

static inline void CHECK_CUDA(cudaError_t e){ if(e!=cudaSuccess){ fprintf(stderr,"CUDA Error %d: %s\n",(int)e,cudaGetErrorString(e)); std::terminate(); } }
static inline void CHECK_CUBLAS(cublasStatus_t s){ if(s!=CUBLAS_STATUS_SUCCESS){ fprintf(stderr,"CUBLAS Error %d\n",(int)s); std::terminate(); } }

static inline int choose_grid_1d(int n, int block){ int dev; CHECK_CUDA(cudaGetDevice(&dev)); cudaDeviceProp p; CHECK_CUDA(cudaGetDeviceProperties(&p, dev)); int maxBlocks = p.multiProcessorCount * 8; int needed = (n + block - 1) / block; return needed < maxBlocks ? needed : maxBlocks; }
static inline int choose_grid_1d_heavy(int n, int block){ int dev; CHECK_CUDA(cudaGetDevice(&dev)); cudaDeviceProp p; CHECK_CUDA(cudaGetDeviceProperties(&p, dev)); int maxBlocks = p.multiProcessorCount * 32; int needed = (n + block - 1) / block; return needed < maxBlocks ? needed : maxBlocks; }
static inline int choose_grid_1d_unbound(int n, int block){ int needed = (n + block - 1) / block; return needed; }

template<typename T>
static inline cudaDataType_t CUDA_TYPE(){
    if constexpr (std::is_same_v<T,float>) return CUDA_R_32F;
    if constexpr (std::is_same_v<T,int8_t>) return CUDA_R_8I;
    if constexpr (std::is_same_v<T,uint8_t>) return CUDA_R_8U;
    return CUDA_R_32F;
}

template<typename T>
__global__ static void transposeRowToColKernel(int nRow,int nCol,const T* __restrict__ inRow, T* __restrict__ outCol){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int total = nRow * nCol;
    for(int idx = tid; idx < total; idx += stride){
        int r = idx / nCol;
        int c = idx % nCol;
        outCol[(size_t)c + (size_t)nCol * r] = inRow[(size_t)r * nCol + c];
    }
}

template<typename T>
static void transposeRowToCol(int nRow,int nCol,const T* inRow,T* outCol,cudaStream_t stream){
    int blk = 512;
    int grd = choose_grid_1d_heavy(nRow * nCol, blk);
    transposeRowToColKernel<T><<<grd, blk, 0, stream>>>(nRow, nCol, inRow, outCol);
}

struct BaseReaderRaw {
    std::ifstream in;
    uint32_t n;
    uint32_t dim;
    template<typename T>
    void open(const std::string &filename){ in.open(filename, std::ios::binary); in.read((char*)&n,4); in.read((char*)&dim,4); }
    template<typename T>
    void read(uint64_t start, uint32_t nb, T* buf){ uint64_t off = 8ull + (uint64_t)start * dim * sizeof(T); in.seekg(off, std::ios::beg); in.read((char*)buf, (size_t)nb * dim * sizeof(T)); }
};

template<typename vec_t, typename res_t>
struct DeviceContext {
    int dev_id;
    cudaStream_t stream;
    cublasLtHandle_t lt;
    cublasHandle_t cublas;
    vec_t *devQueryRow;
    vec_t *devQueryCol;
    vec_t *devBaseRow;
    vec_t *devBaseCol;
    vec_t *devBaseColTmp;
    void *devGemmOut;
    float *devX2;
    float *devY2;
    float *devTopkDist;
    int *devTopkIdx;
    int *devIds;
    float *devDist;
    float *devDistSorted;
    int *devIdsSorted;
    int *d_offsets;
    int *d_offsets_begin;
    int *d_offsets_end;
    void *d_temp_storage;
    size_t temp_bytes;
    float *devQueryColF;
    float *devBaseColTmpF;
    float *devGemmOutF;
    int *devX2I;
    int *devY2I;
    int *devDotI;
    int *devDistI;
    int *devDistSortedI;
    int *devTopkDistI;
    float *bufTopDistNewF;
    float *bufTopDistMergedF;
    int *bufTopIdxNew;
    int *bufTopIdxMerged;
    int *bufTopDistNewI;
    int *bufTopDistMergedI;
};

template<typename vec_t, typename res_t>
static void init_device(DeviceContext<vec_t, res_t> &ctx, int dev, int nq, int dim, int batch) {
    CHECK_CUDA(cudaSetDevice(dev));
    ctx.dev_id = dev;
    CHECK_CUDA(cudaStreamCreate(&ctx.stream));
    CHECK_CUBLAS(cublasLtCreate(&ctx.lt));
    CHECK_CUBLAS(cublasCreate(&ctx.cublas));
    CHECK_CUBLAS(cublasSetStream(ctx.cublas, ctx.stream));
    CHECK_CUDA(cudaMalloc(&ctx.devQueryRow, sizeof(vec_t) * (size_t) nq * dim));
    CHECK_CUDA(cudaMalloc(&ctx.devQueryCol, sizeof(vec_t) * (size_t) dim * nq));
    CHECK_CUDA(cudaMalloc(&ctx.devBaseRow, sizeof(vec_t) * (size_t) batch * dim));
    CHECK_CUDA(cudaMalloc(&ctx.devBaseCol, sizeof(vec_t) * (size_t) dim * batch));
    CHECK_CUDA(cudaMalloc(&ctx.devBaseColTmp, sizeof(vec_t) * (size_t) dim * 1024));
    CHECK_CUDA(cudaMalloc(&ctx.devX2, sizeof(float) * (size_t)nq));
    CHECK_CUDA(cudaMalloc(&ctx.devY2, sizeof(float) * 1024));
    CHECK_CUDA(cudaMalloc(&ctx.devTopkDist, sizeof(float) * (size_t)nq * 100));
    CHECK_CUDA(cudaMalloc(&ctx.devTopkIdx, sizeof(int) * (size_t)nq * 100));
    CHECK_CUDA(cudaMemsetAsync(ctx.devTopkIdx, 0xff, sizeof(int) * (size_t)nq * 100, ctx.stream));
    CHECK_CUDA(cudaMemsetAsync(ctx.devTopkDist, 0x7f, sizeof(float) * (size_t)nq * 100, ctx.stream));
    CHECK_CUDA(cudaMalloc(&ctx.devIds, sizeof(int) * (size_t)nq * 1024));
    CHECK_CUDA(cudaMalloc(&ctx.devDist, sizeof(float) * (size_t)nq * 1024));
    CHECK_CUDA(cudaMalloc(&ctx.devDistSorted, sizeof(float) * (size_t)nq * 1024));
    CHECK_CUDA(cudaMalloc(&ctx.devIdsSorted, sizeof(int) * (size_t)nq * 1024));
    CHECK_CUDA(cudaMalloc(&ctx.d_offsets, sizeof(int) * (size_t)(nq + 1)));
    CHECK_CUDA(cudaMalloc(&ctx.d_offsets_begin, sizeof(int) * (size_t)nq));
    CHECK_CUDA(cudaMalloc(&ctx.d_offsets_end, sizeof(int) * (size_t)nq));
    ctx.d_temp_storage = nullptr;
    ctx.temp_bytes = 0;
    CHECK_CUDA(cudaMalloc(&ctx.devQueryColF, sizeof(float) * (size_t)dim * nq));
    CHECK_CUDA(cudaMalloc(&ctx.devBaseColTmpF, sizeof(float) * (size_t)dim * 1024));
    CHECK_CUDA(cudaMalloc(&ctx.devGemmOutF, sizeof(float) * (size_t)nq * 1024));
    CHECK_CUDA(cudaMalloc(&ctx.devX2I, sizeof(int) * (size_t)nq));
    CHECK_CUDA(cudaMalloc(&ctx.devY2I, sizeof(int) * 1024));
    CHECK_CUDA(cudaMalloc(&ctx.devDotI, sizeof(int) * (size_t)nq * 1024));
    CHECK_CUDA(cudaMalloc(&ctx.devDistI, sizeof(int) * (size_t)nq * 1024));
    CHECK_CUDA(cudaMalloc(&ctx.devDistSortedI, sizeof(int) * (size_t)nq * 1024));
    CHECK_CUDA(cudaMalloc(&ctx.devTopkDistI, sizeof(int) * (size_t)nq * 100));
    // preallocate Top-K helper buffers
    CHECK_CUDA(cudaMalloc(&ctx.bufTopDistNewF, sizeof(float) * (size_t)nq * 100));
    CHECK_CUDA(cudaMalloc(&ctx.bufTopDistMergedF, sizeof(float) * (size_t)nq * 100));
    CHECK_CUDA(cudaMalloc(&ctx.bufTopIdxNew, sizeof(int) * (size_t)nq * 100));
    CHECK_CUDA(cudaMalloc(&ctx.bufTopIdxMerged, sizeof(int) * (size_t)nq * 100));
    CHECK_CUDA(cudaMalloc(&ctx.bufTopDistNewI, sizeof(int) * (size_t)nq * 100));
    CHECK_CUDA(cudaMalloc(&ctx.bufTopDistMergedI, sizeof(int) * (size_t)nq * 100));
}

template<typename vec_t, typename res_t>
static void destroy_device(DeviceContext<vec_t, res_t> &ctx) {
    CHECK_CUDA(cudaSetDevice(ctx.dev_id));
    if(ctx.devQueryRow) CHECK_CUDA(cudaFree(ctx.devQueryRow));
    if(ctx.devBaseRow) CHECK_CUDA(cudaFree(ctx.devBaseRow));
    if(ctx.devQueryCol) CHECK_CUDA(cudaFree(ctx.devQueryCol));
    if(ctx.devBaseCol) CHECK_CUDA(cudaFree(ctx.devBaseCol));
    if(ctx.devBaseColTmp) CHECK_CUDA(cudaFree(ctx.devBaseColTmp));
    if(ctx.devGemmOut) CHECK_CUDA(cudaFree(ctx.devGemmOut));
    if(ctx.devX2) CHECK_CUDA(cudaFree(ctx.devX2));
    if(ctx.devY2) CHECK_CUDA(cudaFree(ctx.devY2));
    if(ctx.devTopkDist) CHECK_CUDA(cudaFree(ctx.devTopkDist));
    if(ctx.devTopkIdx) CHECK_CUDA(cudaFree(ctx.devTopkIdx));
    if(ctx.devIds) CHECK_CUDA(cudaFree(ctx.devIds));
    if(ctx.devDist) CHECK_CUDA(cudaFree(ctx.devDist));
    if(ctx.devDistSorted) CHECK_CUDA(cudaFree(ctx.devDistSorted));
    if(ctx.devIdsSorted) CHECK_CUDA(cudaFree(ctx.devIdsSorted));
    if(ctx.d_offsets) CHECK_CUDA(cudaFree(ctx.d_offsets));
    if(ctx.d_offsets_begin) CHECK_CUDA(cudaFree(ctx.d_offsets_begin));
    if(ctx.d_offsets_end) CHECK_CUDA(cudaFree(ctx.d_offsets_end));
    if(ctx.d_temp_storage) CHECK_CUDA(cudaFree(ctx.d_temp_storage));
    if(ctx.devQueryColF) CHECK_CUDA(cudaFree(ctx.devQueryColF));
    if(ctx.devBaseColTmpF) CHECK_CUDA(cudaFree(ctx.devBaseColTmpF));
    if(ctx.devGemmOutF) CHECK_CUDA(cudaFree(ctx.devGemmOutF));
    if(ctx.devX2I) CHECK_CUDA(cudaFree(ctx.devX2I));
    if(ctx.devY2I) CHECK_CUDA(cudaFree(ctx.devY2I));
    if(ctx.devDotI) CHECK_CUDA(cudaFree(ctx.devDotI));
    if(ctx.devDistI) CHECK_CUDA(cudaFree(ctx.devDistI));
    if(ctx.devDistSortedI) CHECK_CUDA(cudaFree(ctx.devDistSortedI));
    if(ctx.devTopkDistI) CHECK_CUDA(cudaFree(ctx.devTopkDistI));
    if(ctx.bufTopDistNewF) CHECK_CUDA(cudaFree(ctx.bufTopDistNewF));
    if(ctx.bufTopDistMergedF) CHECK_CUDA(cudaFree(ctx.bufTopDistMergedF));
    if(ctx.bufTopIdxNew) CHECK_CUDA(cudaFree(ctx.bufTopIdxNew));
    if(ctx.bufTopIdxMerged) CHECK_CUDA(cudaFree(ctx.bufTopIdxMerged));
    if(ctx.bufTopDistNewI) CHECK_CUDA(cudaFree(ctx.bufTopDistNewI));
    if(ctx.bufTopDistMergedI) CHECK_CUDA(cudaFree(ctx.bufTopDistMergedI));
    if(ctx.stream) CHECK_CUDA(cudaStreamDestroy(ctx.stream));
    CHECK_CUBLAS(cublasDestroy(ctx.cublas));
    CHECK_CUBLAS(cublasLtDestroy(ctx.lt));
}

template<typename T>
static void compute_x2_cpu(int nq,int dim,const T* q, std::vector<typename std::conditional<std::is_same_v<T,float>,float,int>::type>& out){
    using R = typename std::conditional<std::is_same_v<T,float>,float,int>::type;
    out.resize(nq);
    for(int i=0;i<nq;++i){ R s=0; const T* pq = q + (size_t)i*dim; for(int d=0; d<dim; ++d){ R v = (R)pq[d]; s += v*v; } out[i]=s; }
}

template<typename T>
static void compute_y2_cpu(int nb,int dim,const T* y, std::vector<typename std::conditional<std::is_same_v<T,float>,float,int>::type>& out){
    using R = typename std::conditional<std::is_same_v<T,float>,float,int>::type;
    out.resize(nb);
    for(int j=0;j<nb;++j){ R s=0; const T* py = y + (size_t)j*dim; for(int d=0; d<dim; ++d){ R v = (R)py[d]; s += v*v; } out[j]=s; }
}

template<typename T>
__global__ static void normsKernel(int n,int dim,const T* data,float* out){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for(int i = tid; i < n; i += stride){
        float s=0;
        const T* p = data + (size_t)i*dim;
        for(int d=0; d<dim; ++d){ s += (float)p[d] * (float)p[d]; }
        out[i]=s;
    }
}

__global__ static void computeDistKernel(int nq,int sub,const float* x2,const float* y2,const float* dot,int ld,float* dist){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int total = nq * sub;
    for(int idx = tid; idx < total; idx += stride){
        int q = idx % nq;
        int j = idx / nq;
        float d = dot[(size_t)j * ld + q];
        float val = x2[q] + y2[j] - 2.0f * d;
        dist[(size_t)q*sub + j] = val;
    }
}

__global__ static void computeDistKernelInt(int nq,int sub,const float* x2,const float* y2,const int* dot,int ld,float* dist){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int total = nq * sub;
    for(int idx = tid; idx < total; idx += stride){
        int q = idx % nq;
        int j = idx / nq;
        float d = (float)dot[(size_t)j * ld + q];
        float val = x2[q] + y2[j] - 2.0f * d;
        dist[(size_t)q*sub + j] = val;
    }
}

template<typename T>
__global__ static void normsKernelInt(int n,int dim,const T* data,int* out){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for(int i = tid; i < n; i += stride){
        int s=0;
        const T* p = data + (size_t)i*dim;
        for(int d=0; d<dim; ++d){ s += (int)p[d] * (int)p[d]; }
        out[i]=s;
    }
}

template<typename T>
__global__ static void crossDotIntKernel(int dim,int nq,int nb,const T* Qrow,const T* Brow,int* out){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int total = nq * nb;
    for(int idx = tid; idx < total; idx += stride){
        int q = idx % nq;
        int j = idx / nq;
        int s=0;
        const T* pq = Qrow + (size_t)q*dim;
        const T* py = Brow + (size_t)j*dim;
        for(int d=0; d<dim; ++d){ s += (int)pq[d] * (int)py[d]; }
        out[(size_t)q*nb + j] = s;
    }
}

__global__ static void computeDistKernelI32(int nq,int sub,const int* x2,const int* y2,const int* dot,int* dist){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int total = nq * sub;
    for(int idx = tid; idx < total; idx += stride){
        int q = idx % nq;
        int j = idx / nq;
        int val = x2[q] + y2[j] - 2 * dot[(size_t)q*sub + j];
        dist[(size_t)q*sub + j] = val;
    }
}

__global__ static void computeDistFillIdsKernel(int nq,int sub,int start,const float* x2,const float* y2,const float* dot,int ld,float* dist,int* ids){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int total = nq * sub;
    for(int idx = tid; idx < total; idx += stride){
        int q = idx % nq;
        int j = idx / nq;
        float d = dot[(size_t)j * ld + q];
        float val = x2[q] + y2[j] - 2.0f * d;
        dist[(size_t)q*sub + j] = val;
        ids[(size_t)q*sub + j] = start + j;
    }
}

__global__ static void computeDistFillIdsKernelI32(int nq,int sub,int start,const int* x2,const int* y2,const int* dot,int* dist,int* ids){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int total = nq * sub;
    for(int idx = tid; idx < total; idx += stride){
        int q = idx % nq;
        int j = idx / nq;
        int val = x2[q] + y2[j] - 2 * dot[(size_t)q*sub + j];
        dist[(size_t)q*sub + j] = val;
        ids[(size_t)q*sub + j] = start + j;
    }
}

__global__ static void copyFirstTopKKernelInt(int nq,int sub,int topk,const int* sortedDist,const int* sortedIdx,int* outDist,int* outIdx){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for(int q = tid; q < nq; q += stride){
        const int* sd = sortedDist + (size_t)q*sub;
        const int* si = sortedIdx + (size_t)q*sub;
        int* od = outDist + (size_t)q*topk;
        int* oi = outIdx + (size_t)q*topk;
        for(int k=0;k<topk;++k){ od[k]=sd[k]; oi[k]=si[k]; }
    }
}

__global__ static void mergeTopKKernelInt(int nq,int topk,const int* aDist,const int* aIdx,const int* bDist,const int* bIdx,int* outDist,int* outIdx){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for(int q = tid; q < nq; q += stride){
        const int* ad = aDist + (size_t)q*topk;
        const int* ai = aIdx + (size_t)q*topk;
        const int* bd = bDist + (size_t)q*topk;
        const int* bi = bIdx + (size_t)q*topk;
        int* od = outDist + (size_t)q*topk;
        int* oi = outIdx + (size_t)q*topk;
        int i=0,j=0,k=0;
        while(k<topk){
            bool takeA;
            if(i<topk && j<topk){
                if(ad[i]<bd[j]) takeA=true; else if(ad[i]>bd[j]) takeA=false; else takeA = (ai[i] <= bi[j]);
            } else if(i<topk){ takeA=true; } else { takeA=false; }
            if(takeA){ od[k]=ad[i]; oi[k]=ai[i]; ++i; } else { od[k]=bd[j]; oi[k]=bi[j]; ++j; }
            ++k;
        }
    }
}

__global__ static void fillIdsKernel(int nq,int sub,int start,int* ids){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int total = nq * sub;
    for(int idx = tid; idx < total; idx += stride){
        int q = idx % nq;
        int j = idx / nq;
        ids[(size_t)q*sub + j] = start + j;
    }
}

__global__ static void copyFirstTopKKernel(int nq,int sub,int topk,const float* sortedDist,const int* sortedIdx,float* outDist,int* outIdx){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for(int q = tid; q < nq; q += stride){
        const float* sd = sortedDist + (size_t)q*sub;
        const int* si = sortedIdx + (size_t)q*sub;
        float* od = outDist + (size_t)q*topk;
        int* oi = outIdx + (size_t)q*topk;
        for(int k=0;k<topk;++k){ od[k]=sd[k]; oi[k]=si[k]; }
    }
}

__global__ static void mergeTopKKernel(int nq,int topk,const float* aDist,const int* aIdx,const float* bDist,const int* bIdx,float* outDist,int* outIdx){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for(int q = tid; q < nq; q += stride){
        const float* ad = aDist + (size_t)q*topk;
        const int* ai = aIdx + (size_t)q*topk;
        const float* bd = bDist + (size_t)q*topk;
        const int* bi = bIdx + (size_t)q*topk;
        float* od = outDist + (size_t)q*topk;
        int* oi = outIdx + (size_t)q*topk;
        int i=0,j=0,k=0;
        while(k<topk){
            bool takeA;
            if(i<topk && j<topk){
                if(ad[i]<bd[j]) takeA=true; else if(ad[i]>bd[j]) takeA=false; else takeA = (ai[i] <= bi[j]);
            } else if(i<topk){ takeA=true; } else { takeA=false; }
            if(takeA){ od[k]=ad[i]; oi[k]=ai[i]; ++i; } else { od[k]=bd[j]; oi[k]=bi[j]; ++j; }
            ++k;
        }
    }
}

template<typename T>
static void transpose_base(int dim,int nbatch,const T* devRow,T* devCol,cublasLtHandle_t lt,cudaStream_t stream){ devTransposeLt<T>(nbatch, dim, devRow, devCol, lt, stream); }

template<typename vec_t, typename res_t>
static void gemm_xy(DeviceContext<vec_t,res_t>& ctx,int dim,int nq,int nb,const vec_t* devQcol,const vec_t* devYcol, void* devOut){
    int m=nq, n=nb, k=dim; const float alphaF=1.0f, betaF=0.0f; const int alphaI=1, betaI=0;
    if constexpr (std::is_same_v<vec_t,float>){
        CHECK_CUBLAS(cublasSgemm(ctx.cublas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alphaF, devQcol, k, devYcol, k, &betaF, (float*)devOut, m));
    } else {
        CHECK_CUBLAS(cublasGemmEx(ctx.cublas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alphaI,
                                  devQcol, CUDA_TYPE<vec_t>(), k,
                                  devYcol, CUDA_TYPE<vec_t>(), k,
                                  &betaI, devOut, CUDA_R_32I, m,
                                  CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
    }
}

template<typename R>
static void update_topk_cpu(int nq,int nb,const R* dist,int idStart, std::vector<std::priority_queue<std::pair<R,int>,std::vector<std::pair<R,int>>,std::less<>>>& heaps,int K){
    for(int q=0;q<nq;++q){ const R* row = dist + (size_t)q*nb; auto &h = heaps[q]; for(int j=0;j<nb;++j){ std::pair<R,int> x{row[j], idStart+j}; if((int)h.size()<K){ h.emplace(x); } else if(h.top().first> x.first){ h.pop(); h.emplace(x);} } }
}

template<typename vec_t>
static void run_make_gt_l2(const Args &args) {
    uint32_t base_n, base_dim;
    uint32_t query_n, query_dim;
    read_bin_header<vec_t>(args.base, base_n, base_dim);
    read_bin_header<vec_t>(args.query, query_n, query_dim);
    if (base_dim != query_dim) {
        fprintf(stderr,"dim mismatch: %u %u\n",base_dim,query_dim); std::terminate();
    }
    int dim = (int) base_dim;
    int nq = (int) query_n;
    vector<vec_t> queryVecs; load_query<vec_t>(args.query, nq, dim, queryVecs);
    if (args.nq > 0 && args.nq < nq) {
        nq = args.nq;
        queryVecs.resize((size_t)nq * dim);
    }
    std::cout << "Actual query vectors: " << nq << std::endl;
    std::vector<typename std::conditional<std::is_same_v<vec_t,float>,float,int>::type> x2; compute_x2_cpu<vec_t>(nq,dim,queryVecs.data(),x2);
    int ngpu_total=0; CHECK_CUDA(cudaGetDeviceCount(&ngpu_total)); vector<int> devs = args.gpus.empty() ? [&](){vector<int> r; for(int i=0;i<ngpu_total;++i) r.emplace_back(i); return r;}() : args.gpus;
    const int topk = 100; int batch = args.batch_size > 0 ? args.batch_size : 131072;
    vector<DeviceContext<vec_t, typename std::conditional<std::is_same_v<vec_t,float>,float,int>::type>> ctxs(devs.size());
    #pragma omp parallel for num_threads( (int)devs.size() )
    for (int i = 0; i < (int)devs.size(); ++i) {
        init_device<vec_t, typename std::conditional<std::is_same_v<vec_t,float>,float,int>::type>(ctxs[i], devs[i], nq, dim, batch);
        CHECK_CUDA(cudaSetDevice(devs[i]));
        CHECK_CUDA(cudaMemcpyAsync(ctxs[i].devQueryRow, queryVecs.data(), sizeof(vec_t) * (size_t) nq * dim, cudaMemcpyHostToDevice, ctxs[i].stream));
        transposeRowToCol<vec_t>(nq, dim, ctxs[i].devQueryRow, ctxs[i].devQueryCol, ctxs[i].stream);
        if constexpr (std::is_same_v<vec_t,float>){
            CHECK_CUDA(cudaMemcpyAsync(ctxs[i].devX2, x2.data(), sizeof(float)*(size_t)nq, cudaMemcpyHostToDevice, ctxs[i].stream));
        } else {
            int blkQ = 512; int grdQ = choose_grid_1d_heavy(nq, blkQ);
            normsKernelInt<vec_t><<<grdQ,blkQ,0,ctxs[i].stream>>>(nq,dim,ctxs[i].devQueryRow,ctxs[i].devX2I);
            int blkCF = 512; int grdCF = choose_grid_1d_heavy(dim * nq, blkCF);
            castColToFloatKernel<vec_t><<<grdCF,blkCF,0,ctxs[i].stream>>>(dim, nq, ctxs[i].devQueryCol, ctxs[i].devQueryColF);
        }
    }
    std::vector<BaseReaderRaw> readers(devs.size());
    for(int i=0;i<(int)devs.size();++i){ readers[i].open<vec_t>(args.base); }
    int64_t processed = 0; int64_t total = ((args.limit_n>0 && args.limit_n < (int)readers[0].n) ? args.limit_n : (int)readers[0].n);
    std::vector<vec_t*> hostBatches(devs.size(), nullptr);
    for(int i=0;i<(int)devs.size();++i){ CHECK_CUDA(cudaMallocHost(&hostBatches[i], sizeof(vec_t) * (size_t) batch * dim)); }
    
    // 设备端维护TopK，每GPU一套；最终回传CPU做跨GPU小规模合并
    while (processed < total) {
        if (processed > 0) std::cout << "Progress: " << processed << " / " << total << " (" << (processed * 100 / total) << "%)" << std::endl;
        int64_t chunk_total = std::min<int64_t>(total - processed, (int64_t) batch * (int64_t) devs.size());
        #pragma omp parallel for num_threads( (int)devs.size() )
        for (int g = 0; g < (int)devs.size(); ++g) {
            int64_t start = processed + (int64_t) g * batch;
            int64_t end = std::min<int64_t>(start + batch, processed + chunk_total);
            int nb = (int) (end - start);
            if (nb <= 0) continue;
            readers[g].read<vec_t>(start, nb, hostBatches[g]);
            CHECK_CUDA(cudaSetDevice(devs[g]));
            CHECK_CUDA(cudaMemcpyAsync(ctxs[g].devBaseRow, hostBatches[g], sizeof(vec_t) * (size_t) nb * dim, cudaMemcpyHostToDevice, ctxs[g].stream));
            if(!ctxs[g].devGemmOut) CHECK_CUDA(cudaMalloc(&ctxs[g].devGemmOut, ((std::is_same_v<vec_t,float>)? sizeof(float):sizeof(int)) * nq * 1024));
            for (int off = 0; off < nb; off += 1024) {
                int sub = std::min(1024, nb - off);
                transposeRowToCol<vec_t>(sub, dim, ctxs[g].devBaseRow + (size_t) off * dim, ctxs[g].devBaseColTmp, ctxs[g].stream);
                if constexpr (std::is_same_v<vec_t,float>){
                    gemm_xy<vec_t, typename std::conditional<std::is_same_v<vec_t,float>,float,int>::type>(ctxs[g], dim, nq, sub, ctxs[g].devQueryCol, ctxs[g].devBaseColTmp, ctxs[g].devGemmOut);
                }else{
                    // uint8/int8路径：转换为float再用SGEMM
                    int blkCF2 = 512; int grdCF2 = choose_grid_1d_heavy(dim * sub, blkCF2);
                    castColToFloatKernel<vec_t><<<grdCF2,blkCF2,0,ctxs[g].stream>>>(dim, sub, ctxs[g].devBaseColTmp, ctxs[g].devBaseColTmpF);
                    const float alpha=1.0f, beta=0.0f;
                    CHECK_CUBLAS(cublasSgemm(ctxs[g].cublas, CUBLAS_OP_T, CUBLAS_OP_N, nq, sub, dim,
                                             &alpha, ctxs[g].devQueryColF, dim,
                                             ctxs[g].devBaseColTmpF, dim,
                                             &beta, ctxs[g].devGemmOutF, nq));
                }
                if constexpr (std::is_same_v<vec_t,float>){
                int blkY = 512; int grdY = choose_grid_1d_unbound(sub, blkY); normsKernel<vec_t><<<grdY,blkY,0,ctxs[g].stream>>>(sub,dim,ctxs[g].devBaseRow + (size_t)off*dim, ctxs[g].devY2);
                int blkD = 512; int grdD = choose_grid_1d_unbound(nq * sub, blkD); computeDistFillIdsKernel<<<grdD,blkD,0,ctxs[g].stream>>>(nq,sub,(int)(start+off),ctxs[g].devX2,ctxs[g].devY2,(float*)ctxs[g].devGemmOut,nq,ctxs[g].devDist,ctxs[g].devIds);
                std::vector<int> h_offsets(nq+1); for(int qi=0; qi<=nq; ++qi) h_offsets[qi]=qi*sub; CHECK_CUDA(cudaMemcpyAsync(ctxs[g].d_offsets,h_offsets.data(),sizeof(int)*(nq+1),cudaMemcpyHostToDevice,ctxs[g].stream));
                if(ctxs[g].temp_bytes==0){ cub::DeviceSegmentedRadixSort::SortPairs(ctxs[g].d_temp_storage,ctxs[g].temp_bytes,ctxs[g].devDist,ctxs[g].devDistSorted,ctxs[g].devIds,ctxs[g].devIdsSorted,nq*sub,nq,ctxs[g].d_offsets,ctxs[g].d_offsets+1,0,32,ctxs[g].stream); CHECK_CUDA(cudaMalloc(&ctxs[g].d_temp_storage, ctxs[g].temp_bytes)); }
                cub::DeviceSegmentedRadixSort::SortPairs(ctxs[g].d_temp_storage,ctxs[g].temp_bytes,ctxs[g].devDist,ctxs[g].devDistSorted,ctxs[g].devIds,ctxs[g].devIdsSorted,nq*sub,nq,ctxs[g].d_offsets,ctxs[g].d_offsets+1,0,32,ctxs[g].stream);
                int topk=100; int blkCopy=256; int grdCopy=choose_grid_1d(nq, blkCopy); copyFirstTopKKernel<<<grdCopy,blkCopy,0,ctxs[g].stream>>>(nq,sub,topk,ctxs[g].devDistSorted,ctxs[g].devIdsSorted,ctxs[g].bufTopDistNewF,ctxs[g].bufTopIdxNew);
                // 设备端归并：首次初始化，否则与新TopK合并
                if(processed==0 && off==0){
                    CHECK_CUDA(cudaMemcpyAsync(ctxs[g].devTopkDist,ctxs[g].bufTopDistNewF,sizeof(float)*(size_t)nq*topk,cudaMemcpyDeviceToDevice,ctxs[g].stream));
                    CHECK_CUDA(cudaMemcpyAsync(ctxs[g].devTopkIdx,ctxs[g].bufTopIdxNew,sizeof(int)*(size_t)nq*topk,cudaMemcpyDeviceToDevice,ctxs[g].stream));
                } else {
                    int blkMerge=256; int grdMerge=choose_grid_1d(nq, blkMerge);
                    mergeTopKKernel<<<grdMerge,blkMerge,0,ctxs[g].stream>>>(nq,topk,ctxs[g].devTopkDist,ctxs[g].devTopkIdx,ctxs[g].bufTopDistNewF,ctxs[g].bufTopIdxNew,ctxs[g].bufTopDistMergedF,ctxs[g].bufTopIdxMerged);
                    CHECK_CUDA(cudaMemcpyAsync(ctxs[g].devTopkDist,ctxs[g].bufTopDistMergedF,sizeof(float)*(size_t)nq*topk,cudaMemcpyDeviceToDevice,ctxs[g].stream));
                    CHECK_CUDA(cudaMemcpyAsync(ctxs[g].devTopkIdx,ctxs[g].bufTopIdxMerged,sizeof(int)*(size_t)nq*topk,cudaMemcpyDeviceToDevice,ctxs[g].stream));
                }
                
                
            } else {
                int blkY2 = 512; int grdY2 = choose_grid_1d_unbound(sub, blkY2); normsKernelInt<vec_t><<<grdY2,blkY2,0,ctxs[g].stream>>>(sub,dim,ctxs[g].devBaseRow + (size_t)off*dim, ctxs[g].devY2I);
                int blk2 = 512; int grd2 = choose_grid_1d_unbound(nq * sub, blk2);
                crossDotIntKernel<vec_t><<<grd2,blk2,0,ctxs[g].stream>>>(dim,nq,sub,ctxs[g].devQueryRow,ctxs[g].devBaseRow + (size_t)off*dim,ctxs[g].devDotI);
                computeDistFillIdsKernelI32<<<grd2,blk2,0,ctxs[g].stream>>>(nq,sub,(int)(start+off),ctxs[g].devX2I,ctxs[g].devY2I,ctxs[g].devDotI,ctxs[g].devDistI,ctxs[g].devIds);
                std::vector<int> h_beg2(nq), h_end2(nq); for(int qi=0; qi<nq; ++qi){ h_beg2[qi]=qi*sub; h_end2[qi]=(qi+1)*sub; }
                CHECK_CUDA(cudaMemcpyAsync(ctxs[g].d_offsets_begin,h_beg2.data(),sizeof(int)*(size_t)nq,cudaMemcpyHostToDevice,ctxs[g].stream));
                CHECK_CUDA(cudaMemcpyAsync(ctxs[g].d_offsets_end,h_end2.data(),sizeof(int)*(size_t)nq,cudaMemcpyHostToDevice,ctxs[g].stream));
                if(ctxs[g].temp_bytes==0){ cub::DeviceSegmentedRadixSort::SortPairs(ctxs[g].d_temp_storage,ctxs[g].temp_bytes,ctxs[g].devDistI,ctxs[g].devDistSortedI,ctxs[g].devIds,ctxs[g].devIdsSorted,nq*sub,nq,ctxs[g].d_offsets_begin,ctxs[g].d_offsets_end,0,32,ctxs[g].stream); CHECK_CUDA(cudaMalloc(&ctxs[g].d_temp_storage, ctxs[g].temp_bytes)); }
                cub::DeviceSegmentedRadixSort::SortPairs(ctxs[g].d_temp_storage,ctxs[g].temp_bytes,ctxs[g].devDistI,ctxs[g].devDistSortedI,ctxs[g].devIds,ctxs[g].devIdsSorted,nq*sub,nq,ctxs[g].d_offsets_begin,ctxs[g].d_offsets_end,0,32,ctxs[g].stream);
                
                    int topk=100; int blkCopy2=256; int grdCopy2=choose_grid_1d(nq, blkCopy2); copyFirstTopKKernelInt<<<grdCopy2,blkCopy2,0,ctxs[g].stream>>>(nq,sub,topk,ctxs[g].devDistSortedI,ctxs[g].devIdsSorted,ctxs[g].bufTopDistNewI,ctxs[g].bufTopIdxNew);
                    if(processed==0 && off==0){
                        CHECK_CUDA(cudaMemcpyAsync(ctxs[g].devTopkDistI,ctxs[g].bufTopDistNewI,sizeof(int)*(size_t)nq*topk,cudaMemcpyDeviceToDevice,ctxs[g].stream));
                        CHECK_CUDA(cudaMemcpyAsync(ctxs[g].devTopkIdx,ctxs[g].bufTopIdxNew,sizeof(int)*(size_t)nq*topk,cudaMemcpyDeviceToDevice,ctxs[g].stream));
                    } else {
                        int blkMerge=256; int grdMerge=choose_grid_1d(nq, blkMerge); mergeTopKKernelInt<<<grdMerge,blkMerge,0,ctxs[g].stream>>>(nq,topk,ctxs[g].devTopkDistI,ctxs[g].devTopkIdx,ctxs[g].bufTopDistNewI,ctxs[g].bufTopIdxNew,ctxs[g].bufTopDistMergedI,ctxs[g].bufTopIdxMerged); CHECK_CUDA(cudaMemcpyAsync(ctxs[g].devTopkDistI,ctxs[g].bufTopDistMergedI,sizeof(int)*(size_t)nq*topk,cudaMemcpyDeviceToDevice,ctxs[g].stream)); CHECK_CUDA(cudaMemcpyAsync(ctxs[g].devTopkIdx,ctxs[g].bufTopIdxMerged,sizeof(int)*(size_t)nq*topk,cudaMemcpyDeviceToDevice,ctxs[g].stream));
                    }
                    
                }
            }
        }
        for (int g = 0; g < (int)devs.size(); ++g) CHECK_CUDA(cudaStreamSynchronize(ctxs[g].stream));
        processed += chunk_total;
    }
    for(int i=0;i<(int)devs.size();++i){ CHECK_CUDA(cudaFreeHost(hostBatches[i])); }
    // CPU端跨GPU小规模合并
    vector<int> finalIdx((size_t) nq * topk);
    if constexpr (std::is_same_v<vec_t,float>){
        vector<vector<float>> gpuTopDist(devs.size());
        vector<vector<int>> gpuTopIdx(devs.size());
        for(int g=0; g<(int)devs.size(); ++g){
            gpuTopDist[g].resize((size_t)nq*topk);
            gpuTopIdx[g].resize((size_t)nq*topk);
            CHECK_CUDA(cudaSetDevice(devs[g]));
            CHECK_CUDA(cudaMemcpy(gpuTopDist[g].data(), ctxs[g].devTopkDist, sizeof(float)*(size_t)nq*topk, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gpuTopIdx[g].data(), ctxs[g].devTopkIdx, sizeof(int)*(size_t)nq*topk, cudaMemcpyDeviceToHost));
        }
        #pragma omp parallel for
        for (int q = 0; q < nq; ++q) {
            vector<std::pair<float,int>> buf; buf.reserve(topk*devs.size());
            for(int g=0; g<(int)devs.size(); ++g){ for(int k=0;k<topk;++k){ buf.emplace_back(gpuTopDist[g][(size_t)q*topk+k], gpuTopIdx[g][(size_t)q*topk+k]); } }
            std::sort(buf.begin(), buf.end(), [](const auto &a, const auto &b){ if(a.first!=b.first) return a.first < b.first; return a.second < b.second; });
            for(int k=0;k<topk;++k){ finalIdx[(size_t)q*topk + k] = buf[k].second; }
        }
    } else {
        vector<vector<int>> gpuTopDist(devs.size());
        vector<vector<int>> gpuTopIdx(devs.size());
        for(int g=0; g<(int)devs.size(); ++g){
            gpuTopDist[g].resize((size_t)nq*topk);
            gpuTopIdx[g].resize((size_t)nq*topk);
            CHECK_CUDA(cudaSetDevice(devs[g]));
            CHECK_CUDA(cudaMemcpy(gpuTopDist[g].data(), ctxs[g].devTopkDistI, sizeof(int)*(size_t)nq*topk, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gpuTopIdx[g].data(), ctxs[g].devTopkIdx, sizeof(int)*(size_t)nq*topk, cudaMemcpyDeviceToHost));
            
        }
        #pragma omp parallel for
        for (int q = 0; q < nq; ++q) {
            vector<std::pair<int,int>> buf; buf.reserve(topk*devs.size());
            for(int g=0; g<(int)devs.size(); ++g){ for(int k=0;k<topk;++k){ buf.emplace_back(gpuTopDist[g][(size_t)q*topk+k], gpuTopIdx[g][(size_t)q*topk+k]); } }
            std::sort(buf.begin(), buf.end(), [](const auto &a, const auto &b){ if(a.first!=b.first) return a.first < b.first; return a.second < b.second; });
            for(int k=0;k<topk;++k){ finalIdx[(size_t)q*topk + k] = buf[k].second; }
            
        }
    }
#if 0
    {
        std::vector<int> verifyQs; int firstN = std::min(10, nq); for(int q=0;q<firstN;++q) verifyQs.push_back(q); int lastStart = std::max(0, nq-10); for(int q=lastStart;q<nq;++q) verifyQs.push_back(q);
        if constexpr (std::is_same_v<vec_t,float>){
            std::vector<vector<float>> vTopDist(devs.size());
            std::vector<vector<int>> vTopIdx(devs.size());
            for(int g=0; g<(int)devs.size(); ++g){ vTopDist[g].resize((size_t)nq*topk); vTopIdx[g].resize((size_t)nq*topk); CHECK_CUDA(cudaSetDevice(devs[g])); CHECK_CUDA(cudaMemcpy(vTopDist[g].data(), ctxs[g].devTopkDist, sizeof(float)*(size_t)nq*topk, cudaMemcpyDeviceToHost)); CHECK_CUDA(cudaMemcpy(vTopIdx[g].data(), ctxs[g].devTopkIdx, sizeof(int)*(size_t)nq*topk, cudaMemcpyDeviceToHost)); }
            std::vector<int> mism(verifyQs.size(),0);
            for(size_t idx=0; idx<verifyQs.size(); ++idx){ int q = verifyQs[idx]; std::vector<std::pair<float,int>> buf; buf.reserve(topk*devs.size()); for(int g=0; g<(int)devs.size(); ++g){ for(int k=0;k<topk;++k){ buf.emplace_back(vTopDist[g][(size_t)q*topk+k], vTopIdx[g][(size_t)q*topk+k]); } } std::sort(buf.begin(), buf.end(), [](const auto &a, const auto &b){ if(a.first!=b.first) return a.first<b.first; return a.second<b.second; }); int m=0; for(int k=0;k<topk; ++k){ if(buf[k].second != finalIdx[(size_t)q*topk + k]) ++m; } mism[idx]=m; }
            std::cerr << "[VERIFY] qs="; for(size_t i=0;i<verifyQs.size();++i){ if(i) std::cerr << ","; std::cerr << verifyQs[i]; } std::cerr << " mismatches="; for(size_t i=0;i<verifyQs.size();++i){ if(i) std::cerr << ","; std::cerr << mism[i]; } std::cerr << std::endl;
        } else {
            std::vector<int> mism(verifyQs.size(),0);
            for(size_t idx=0; idx<verifyQs.size(); ++idx){ int q = verifyQs[idx]; std::vector<std::pair<int,int>> buf; buf.reserve(topk*devs.size()); for(int g=0; g<(int)devs.size(); ++g){ for(int k=0;k<topk;++k){ buf.emplace_back(hostTopDistI[g][(size_t)q*topk+k], hostTopIdxI[g][(size_t)q*topk+k]); } } std::sort(buf.begin(), buf.end(), [](const auto &a, const auto &b){ if(a.first!=b.first) return a.first<b.first; return a.second<b.second; }); int m=0; for(int k=0;k<topk; ++k){ if(buf[k].second != finalIdx[(size_t)q*topk + k]) ++m; } mism[idx]=m; }
            std::cerr << "[VERIFY] qs="; for(size_t i=0;i<verifyQs.size();++i){ if(i) std::cerr << ","; std::cerr << verifyQs[i]; } std::cerr << " mismatches="; for(size_t i=0;i<verifyQs.size();++i){ if(i) std::cerr << ","; std::cerr << mism[i]; } std::cerr << std::endl;
        }
    }
#endif
    for (int g = 0; g < (int)devs.size(); ++g) destroy_device<vec_t, typename std::conditional<std::is_same_v<vec_t,float>,float,int>::type>(ctxs[g]);
    std::ofstream out(args.output, std::ios::binary);
    int32_t nq32 = nq;
    int32_t k32 = topk;
    out.write((char *) &nq32, 4);
    out.write((char *) &k32, 4);
    out.write((char *) finalIdx.data(), sizeof(int32_t) * (size_t) nq * topk);
}

template<typename vec_t>
static void run_make_gt_ip(const Args &args) {
    uint32_t base_n, base_dim;
    uint32_t query_n, query_dim;
    read_bin_header<vec_t>(args.base, base_n, base_dim);
    read_bin_header<vec_t>(args.query, query_n, query_dim);
    if (base_dim != query_dim) { fprintf(stderr,"dim mismatch\n"); std::terminate(); }
    int dim = (int) base_dim; int nq = (int) query_n;
    vector<vec_t> queryVecs; load_query<vec_t>(args.query, nq, dim, queryVecs);
    if (args.nq > 0 && args.nq < nq) {
        nq = args.nq;
        queryVecs.resize((size_t)nq * dim);
    }
    std::cout << "Actual query vectors: " << nq << std::endl;
    int ngpu_total=0; CHECK_CUDA(cudaGetDeviceCount(&ngpu_total)); vector<int> devs = args.gpus.empty() ? [&](){vector<int> r; for(int i=0;i<ngpu_total;++i) r.emplace_back(i); return r;}() : args.gpus;
    const int topk = 100; int batch = args.batch_size > 0 ? args.batch_size : 131072;
    vector<DeviceContext<vec_t, typename std::conditional<std::is_same_v<vec_t,float>,float,int>::type>> ctxs(devs.size());
    for (int i = 0; i < (int)devs.size(); ++i) { init_device<vec_t, typename std::conditional<std::is_same_v<vec_t,float>,float,int>::type>(ctxs[i], devs[i], nq, dim, batch); CHECK_CUDA(cudaSetDevice(devs[i])); CHECK_CUDA(cudaMemcpyAsync(ctxs[i].devQueryRow, queryVecs.data(), sizeof(vec_t) * (size_t) nq * dim, cudaMemcpyHostToDevice, ctxs[i].stream)); transposeRowToCol<vec_t>(nq, dim, ctxs[i].devQueryRow, ctxs[i].devQueryCol, ctxs[i].stream); }
    BaseReaderRaw baseReader; baseReader.open<vec_t>(args.base);
    int64_t processed = 0; int64_t total = ((args.limit_n>0 && args.limit_n < (int)baseReader.n) ? args.limit_n : (int)baseReader.n);
    vec_t *hostBatch; CHECK_CUDA(cudaMallocHost(&hostBatch, sizeof(vec_t) * (size_t) batch * dim));
    while (processed < total) {
        if (processed > 0) std::cout << "Progress: " << processed << " / " << total << " (" << (processed * 100 / total) << "%)" << std::endl;
        int64_t chunk_total = std::min<int64_t>(total - processed, (int64_t) batch * (int64_t) devs.size());
        for (int g = 0; g < (int)devs.size(); ++g) {
            int64_t start = processed + (int64_t) g * batch;
            int64_t end = std::min<int64_t>(start + batch, processed + chunk_total);
            int nb = (int) (end - start);
            if (nb <= 0) continue;
            baseReader.read<vec_t>(start, nb, hostBatch);
            CHECK_CUDA(cudaSetDevice(devs[g]));
            CHECK_CUDA(cudaMemcpyAsync(ctxs[g].devBaseRow, hostBatch, sizeof(vec_t) * (size_t) nb * dim, cudaMemcpyHostToDevice, ctxs[g].stream));
            if(!ctxs[g].devGemmOut) CHECK_CUDA(cudaMalloc(&ctxs[g].devGemmOut, ((std::is_same_v<vec_t,float>)? sizeof(float):sizeof(int)) * nq * 1024));
            for (int off = 0; off < nb; off += 1024) {
                int sub = std::min(1024, nb - off);
                transposeRowToCol<vec_t>(sub, dim, ctxs[g].devBaseRow + (size_t) off * dim, ctxs[g].devBaseColTmp, ctxs[g].stream);
            if constexpr (std::is_same_v<vec_t,float>){
                gemm_xy<vec_t, typename std::conditional<std::is_same_v<vec_t,float>,float,int>::type>(ctxs[g], dim, nq, sub, ctxs[g].devQueryCol, ctxs[g].devBaseColTmp, ctxs[g].devGemmOut);
                int blk = 512; int grd = choose_grid_1d_unbound(nq * sub, blk);
                CHECK_CUDA(cudaMemsetAsync(ctxs[g].devY2, 0, sizeof(float)*sub, ctxs[g].stream));
                CHECK_CUDA(cudaMemsetAsync(ctxs[g].devX2, 0, sizeof(float)*(size_t)nq, ctxs[g].stream));
                computeDistFillIdsKernel<<<grd,blk,0,ctxs[g].stream>>>(nq,sub,(int)(start+off),ctxs[g].devX2,ctxs[g].devY2,(float*)ctxs[g].devGemmOut,nq,ctxs[g].devDist,ctxs[g].devIds);
                std::vector<int> h_offsets(nq+1); for(int qi=0; qi<=nq; ++qi) h_offsets[qi]=qi*sub; CHECK_CUDA(cudaMemcpyAsync(ctxs[g].d_offsets,h_offsets.data(),sizeof(int)*(nq+1),cudaMemcpyHostToDevice,ctxs[g].stream));
                if(ctxs[g].temp_bytes==0){ cub::DeviceSegmentedRadixSort::SortPairs(ctxs[g].d_temp_storage,ctxs[g].temp_bytes,ctxs[g].devDist,ctxs[g].devDistSorted,ctxs[g].devIds,ctxs[g].devIdsSorted,nq*sub,nq,ctxs[g].d_offsets,ctxs[g].d_offsets+1,0,32,ctxs[g].stream); CHECK_CUDA(cudaMalloc(&ctxs[g].d_temp_storage, ctxs[g].temp_bytes)); }
                cub::DeviceSegmentedRadixSort::SortPairs(ctxs[g].d_temp_storage,ctxs[g].temp_bytes,ctxs[g].devDist,ctxs[g].devDistSorted,ctxs[g].devIds,ctxs[g].devIdsSorted,nq*sub,nq,ctxs[g].d_offsets,ctxs[g].d_offsets+1,0,32,ctxs[g].stream);
                int topk=100; int blkCopy=256; int grdCopy=choose_grid_1d(nq, blkCopy); copyFirstTopKKernel<<<grdCopy,blkCopy,0,ctxs[g].stream>>>(nq,sub,topk,ctxs[g].devDistSorted,ctxs[g].devIdsSorted,ctxs[g].bufTopDistNewF,ctxs[g].bufTopIdxNew);
                if(processed==0 && off==0){ CHECK_CUDA(cudaMemcpyAsync(ctxs[g].devTopkDist,ctxs[g].bufTopDistNewF,sizeof(float)*(size_t)nq*topk,cudaMemcpyDeviceToDevice,ctxs[g].stream)); CHECK_CUDA(cudaMemcpyAsync(ctxs[g].devTopkIdx,ctxs[g].bufTopIdxNew,sizeof(int)*(size_t)nq*topk,cudaMemcpyDeviceToDevice,ctxs[g].stream)); } else { int blkMerge=256; int grdMerge=choose_grid_1d(nq, blkMerge); mergeTopKKernel<<<grdMerge,blkMerge,0,ctxs[g].stream>>>(nq,topk,ctxs[g].devTopkDist,ctxs[g].devTopkIdx,ctxs[g].bufTopDistNewF,ctxs[g].bufTopIdxNew,ctxs[g].bufTopDistMergedF,ctxs[g].bufTopIdxMerged); CHECK_CUDA(cudaMemcpyAsync(ctxs[g].devTopkDist,ctxs[g].bufTopDistMergedF,sizeof(float)*(size_t)nq*topk,cudaMemcpyDeviceToDevice,ctxs[g].stream)); CHECK_CUDA(cudaMemcpyAsync(ctxs[g].devTopkIdx,ctxs[g].bufTopIdxMerged,sizeof(int)*(size_t)nq*topk,cudaMemcpyDeviceToDevice,ctxs[g].stream)); }
            } else {
                int blk2 = 512; int grd2 = choose_grid_1d_unbound(nq * sub, blk2);
                crossDotIntKernel<vec_t><<<grd2,blk2,0,ctxs[g].stream>>>(dim,nq,sub,ctxs[g].devQueryRow,ctxs[g].devBaseRow + (size_t)off*dim,ctxs[g].devDotI);
                CHECK_CUDA(cudaMemsetAsync(ctxs[g].devX2I, 0, sizeof(int)*(size_t)nq, ctxs[g].stream));
                CHECK_CUDA(cudaMemsetAsync(ctxs[g].devY2I, 0, sizeof(int)*sub, ctxs[g].stream));
                computeDistFillIdsKernelI32<<<grd2,blk2,0,ctxs[g].stream>>>(nq,sub,(int)(start+off),ctxs[g].devX2I,ctxs[g].devY2I,ctxs[g].devDotI,ctxs[g].devDistI,ctxs[g].devIds);
                std::vector<int> h_offsets2(nq+1); for(int qi=0; qi<=nq; ++qi) h_offsets2[qi]=qi*sub; CHECK_CUDA(cudaMemcpyAsync(ctxs[g].d_offsets,h_offsets2.data(),sizeof(int)*(nq+1),cudaMemcpyHostToDevice,ctxs[g].stream));
                if(ctxs[g].temp_bytes==0){ cub::DeviceSegmentedRadixSort::SortPairs(ctxs[g].d_temp_storage,ctxs[g].temp_bytes,ctxs[g].devDistI,ctxs[g].devDistSortedI,ctxs[g].devIds,ctxs[g].devIdsSorted,nq*sub,nq,ctxs[g].d_offsets,ctxs[g].d_offsets+1,0,32,ctxs[g].stream); CHECK_CUDA(cudaMalloc(&ctxs[g].d_temp_storage, ctxs[g].temp_bytes)); }
                cub::DeviceSegmentedRadixSort::SortPairs(ctxs[g].d_temp_storage,ctxs[g].temp_bytes,ctxs[g].devDistI,ctxs[g].devDistSortedI,ctxs[g].devIds,ctxs[g].devIdsSorted,nq*sub,nq,ctxs[g].d_offsets,ctxs[g].d_offsets+1,0,32,ctxs[g].stream);
                int topk=100; int blkCopy2=256; int grdCopy2=choose_grid_1d(nq, blkCopy2); copyFirstTopKKernelInt<<<grdCopy2,blkCopy2,0,ctxs[g].stream>>>(nq,sub,topk,ctxs[g].devDistSortedI,ctxs[g].devIdsSorted,ctxs[g].bufTopDistNewI,ctxs[g].bufTopIdxNew);
                if(processed==0 && off==0){ CHECK_CUDA(cudaMemcpyAsync(ctxs[g].devTopkDistI,ctxs[g].bufTopDistNewI,sizeof(int)*(size_t)nq*topk,cudaMemcpyDeviceToDevice,ctxs[g].stream)); CHECK_CUDA(cudaMemcpyAsync(ctxs[g].devTopkIdx,ctxs[g].bufTopIdxNew,sizeof(int)*(size_t)nq*topk,cudaMemcpyDeviceToDevice,ctxs[g].stream)); } else { int blkMerge=256; int grdMerge=choose_grid_1d(nq, blkMerge); mergeTopKKernelInt<<<grdMerge,blkMerge,0,ctxs[g].stream>>>(nq,topk,ctxs[g].devTopkDistI,ctxs[g].devTopkIdx,ctxs[g].bufTopDistNewI,ctxs[g].bufTopIdxNew,ctxs[g].bufTopDistMergedI,ctxs[g].bufTopIdxMerged); CHECK_CUDA(cudaMemcpyAsync(ctxs[g].devTopkDistI,ctxs[g].bufTopDistMergedI,sizeof(int)*(size_t)nq*topk,cudaMemcpyDeviceToDevice,ctxs[g].stream)); CHECK_CUDA(cudaMemcpyAsync(ctxs[g].devTopkIdx,ctxs[g].bufTopIdxMerged,sizeof(int)*(size_t)nq*topk,cudaMemcpyDeviceToDevice,ctxs[g].stream)); }
            }
        }
        }
        for (int g = 0; g < (int)devs.size(); ++g) CHECK_CUDA(cudaStreamSynchronize(ctxs[g].stream));
        processed += chunk_total;
    }
    CHECK_CUDA(cudaFreeHost(hostBatch));
    // fetch per-GPU TopK back to CPU and merge across GPUs, consistent with L2 path
    vector<int> finalIdx((size_t) nq * topk);
    if constexpr (std::is_same_v<vec_t,float>){
        vector<vector<float>> gpuTopDist(devs.size());
        vector<vector<int>> gpuTopIdx(devs.size());
        for(int g=0; g<(int)devs.size(); ++g){ gpuTopDist[g].resize((size_t)nq*topk); gpuTopIdx[g].resize((size_t)nq*topk); CHECK_CUDA(cudaSetDevice(devs[g])); CHECK_CUDA(cudaMemcpy(gpuTopDist[g].data(), ctxs[g].devTopkDist, sizeof(float)*(size_t)nq*topk, cudaMemcpyDeviceToHost)); CHECK_CUDA(cudaMemcpy(gpuTopIdx[g].data(), ctxs[g].devTopkIdx, sizeof(int)*(size_t)nq*topk, cudaMemcpyDeviceToHost)); }
        #pragma omp parallel for
        for (int q = 0; q < nq; ++q){ vector<std::pair<float,int>> buf; buf.reserve(topk*devs.size()); for(int g=0; g<(int)devs.size(); ++g){ for(int k=0;k<topk;++k){ buf.emplace_back(gpuTopDist[g][(size_t)q*topk+k], gpuTopIdx[g][(size_t)q*topk+k]); } } std::sort(buf.begin(), buf.end(), [](const auto &a, const auto &b){ if(a.first!=b.first) return a.first < b.first; return a.second < b.second; }); for(int k=0;k<topk;++k){ finalIdx[(size_t)q*topk + k] = buf[k].second; } }
    } else {
        vector<vector<int>> gpuTopDist(devs.size());
        vector<vector<int>> gpuTopIdx(devs.size());
        for(int g=0; g<(int)devs.size(); ++g){ gpuTopDist[g].resize((size_t)nq*topk); gpuTopIdx[g].resize((size_t)nq*topk); CHECK_CUDA(cudaSetDevice(devs[g])); CHECK_CUDA(cudaMemcpy(gpuTopDist[g].data(), ctxs[g].devTopkDistI, sizeof(int)*(size_t)nq*topk, cudaMemcpyDeviceToHost)); CHECK_CUDA(cudaMemcpy(gpuTopIdx[g].data(), ctxs[g].devTopkIdx, sizeof(int)*(size_t)nq*topk, cudaMemcpyDeviceToHost)); }
        #pragma omp parallel for
        for (int q = 0; q < nq; ++q){ vector<std::pair<int,int>> buf; buf.reserve(topk*devs.size()); for(int g=0; g<(int)devs.size(); ++g){ for(int k=0;k<topk;++k){ buf.emplace_back(gpuTopDist[g][(size_t)q*topk+k], gpuTopIdx[g][(size_t)q*topk+k]); } } std::sort(buf.begin(), buf.end(), [](const auto &a, const auto &b){ if(a.first!=b.first) return a.first < b.first; return a.second < b.second; }); for(int k=0;k<topk;++k){ finalIdx[(size_t)q*topk + k] = buf[k].second; } }
    }
    for (int g = 0; g < (int)devs.size(); ++g) destroy_device<vec_t, typename std::conditional<std::is_same_v<vec_t,float>,float,int>::type>(ctxs[g]);
    std::ofstream out(args.output, std::ios::binary); int32_t nq32 = nq; int32_t k32 = topk; out.write((char *) &nq32, 4); out.write((char *) &k32, 4); out.write((char *) finalIdx.data(), sizeof(int32_t) * (size_t) nq * topk);
}

int main(int argc, char **argv) {
    Args args;
    try {
        po::options_description desc("options");
        desc.add_options()
                ("base", po::value<string>()->required(), "base filename")
                ("query", po::value<string>()->required(), "query filename")
                ("output", po::value<string>()->required(), "groundtruth output filename")
                ("dtype", po::value<string>()->required(), "vector dtype: float|int8|uint8")
                ("dist", po::value<string>()->required(), "distance: l2|inner_product")
                ("gpus", po::value<string>()->default_value(""), "gpu list, e.g., 0,1,2")
                ("batch_size", po::value<int>()->default_value(131072), "base batch size")
                ("n", po::value<int>()->default_value(0), "limit base vectors")
                ("nq", po::value<int>()->default_value(0), "limit query vectors (0: use all)");
        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        po::notify(vm);
        args.base = vm["base"].as<string>();
        args.query = vm["query"].as<string>();
        args.output = vm["output"].as<string>();
        args.dtype = vm["dtype"].as<string>();
        args.dist = vm["dist"].as<string>();
        auto gstr = vm["gpus"].as<string>();
        args.gpus = gstr.empty() ? vector<int>{} : parse_gpu_list(gstr);
        args.batch_size = vm["batch_size"].as<int>();
        args.limit_n = vm["n"].as<int>();
        args.nq = vm["nq"].as<int>();
    } catch (std::exception &e) {
        std::cerr << "Error" << e.what() << std::endl;
        return 1;
    }
    for(auto &c:args.dtype){ c=std::tolower(c); }
    for(auto &c:args.dist){ c=std::tolower(c); }
    if (args.dist == "inner_product") {
        if(args.dtype=="float"){ run_make_gt_ip<float>(args); return 0; } else if(args.dtype=="int8"){ run_make_gt_ip<int8_t>(args); return 0; } else if(args.dtype=="uint8"){ run_make_gt_ip<uint8_t>(args); return 0; } else { std::cerr<<"Error wrong dtype"<<std::endl; return 1; }
    } else if (args.dist == "l2") {
        if(args.dtype=="float"){ run_make_gt_l2<float>(args); return 0; } else if(args.dtype=="int8"){ run_make_gt_l2<int8_t>(args); return 0; } else if(args.dtype=="uint8"){ run_make_gt_l2<uint8_t>(args); return 0; } else { std::cerr<<"Error wrong dtype"<<std::endl; return 1; }
    } else {
        std::cerr << "Error wrong dist" << std::endl;
        return 1;
    }
}
template<typename T>
__global__ static void castColToFloatKernel(int rows,int cols,const T* __restrict__ srcCol,float* __restrict__ dstCol){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int total = rows * cols;
    for(int idx = tid; idx < total; idx += stride){
        int r = idx % rows;
        int c = idx / rows;
        dstCol[(size_t)c * rows + r] = static_cast<float>(srcCol[(size_t)c * rows + r]);
    }
}
