#include <boost/program_options.hpp>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cub/cub.cuh>
#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <string>
#include <vector>

namespace po = boost::program_options;
using std::string, std::vector;

struct Args {
    string base;
    string query;
    string output;
    string dtype;
    vector<int> ks;
    vector<int> gpus;
    int batch_size;
    int limit_n;
    int nq;
    float scale_factor;
};

static inline void CHECK_CUDA(cudaError_t e) {
    if (e != cudaSuccess) {
        std::cerr << "CUDA Error " << (int) e << ": " << cudaGetErrorString(e) << std::endl;
        std::terminate();
    }
}

static inline void CHECK_CUBLAS(cublasStatus_t s) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        std::cerr << "CUBLAS Error " << (int) s << std::endl;
        std::terminate();
    }
}

static inline int choose_grid_1d(int n, int block) {
    int dev;
    CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp p;
    CHECK_CUDA(cudaGetDeviceProperties(&p, dev));
    int maxBlocks = p.multiProcessorCount * 8;
    int needed = (n + block - 1) / block;
    return std::min(maxBlocks, std::max(1, needed));
}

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

static vector<int> parse_k_list(const string &s) {
    vector<int> ks;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == string::npos) j = s.size();
        auto t = s.substr(i, j - i);
        if (!t.empty()) ks.emplace_back(std::stoi(t));
        i = j + 1;
    }
    std::sort(ks.begin(), ks.end());
    ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
    return ks;
}

template<typename T>
static void read_bin_header(const string &filename, uint32_t &n, uint32_t &dim) {
    std::ifstream in(filename, std::ios::binary);
    if (!in) {
        throw std::runtime_error("open file failed: " + filename);
    }
    in.read((char *) &n, 4);
    in.read((char *) &dim, 4);
    if (in.fail()) {
        throw std::runtime_error("read header failed: " + filename);
    }
}

template<typename T>
static void load_query(const string &filename, int &nq, int &dim, vector<T> &q) {
    std::ifstream in(filename, std::ios::binary);
    if (!in) {
        throw std::runtime_error("open query failed: " + filename);
    }
    in.read((char *) &nq, 4);
    in.read((char *) &dim, 4);
    if (in.fail()) {
        throw std::runtime_error("read query header failed: " + filename);
    }
    q.resize((size_t) nq * dim);
    in.read((char *) q.data(), (size_t) nq * dim * sizeof(T));
    if (in.fail()) {
        throw std::runtime_error("read query data failed: " + filename);
    }
}

struct BaseReaderRaw {
    std::ifstream in;
    uint32_t n = 0;
    uint32_t dim = 0;
    template<typename T>
    void open(const std::string &filename) {
        in.open(filename, std::ios::binary);
        if (!in) throw std::runtime_error("open base failed: " + filename);
        in.read((char *) &n, 4);
        in.read((char *) &dim, 4);
        if (in.fail()) throw std::runtime_error("read base header failed: " + filename);
    }
    template<typename T>
    void read(uint64_t start, uint32_t nb, T *buf) {
        uint64_t off = 8ull + (uint64_t) start * dim * sizeof(T);
        in.seekg((std::streamoff) off, std::ios::beg);
        in.read((char *) buf, (size_t) nb * dim * sizeof(T));
        if (in.fail()) throw std::runtime_error("read base batch failed");
    }
};

template<typename T>
__global__ static void transposeRowToColKernel(int nRow, int nCol, const T *__restrict__ inRow, T *__restrict__ outCol) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int total = nRow * nCol;
    for (int idx = tid; idx < total; idx += stride) {
        int r = idx / nCol;
        int c = idx % nCol;
        outCol[(size_t) c + (size_t) nCol * r] = inRow[(size_t) r * nCol + c];
    }
}

template<typename T>
static void transposeRowToCol(int nRow, int nCol, const T *inRow, T *outCol, cudaStream_t stream) {
    int blk = 512;
    int grd = choose_grid_1d(nRow * nCol, blk);
    transposeRowToColKernel<T><<<grd, blk, 0, stream>>>(nRow, nCol, inRow, outCol);
}

template<typename T>
__global__ static void castColToFloatKernel(int rows, int cols, const T *__restrict__ srcCol, float *__restrict__ dstCol) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int total = rows * cols;
    for (int idx = tid; idx < total; idx += stride) {
        dstCol[idx] = static_cast<float>(srcCol[idx]);
    }
}

template<typename T>
__global__ static void normsKernel(int n, int dim, const T *data, float *out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = tid; i < n; i += stride) {
        double s = 0.0;
        const T *p = data + (size_t) i * dim;
        for (int d = 0; d < dim; ++d) {
            double v = (double) p[d];
            s += v * v;
        }
        out[i] = (float) s;
    }
}

__global__ static void computeDistFillIdsKernel(int nq, int sub, int start, const float *x2, const float *y2,
                                                const float *dot, int ld, float scale2, float *dist, int *ids) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int total = nq * sub;
    for (int idx = tid; idx < total; idx += stride) {
        int q = idx % nq;
        int j = idx / nq;
        float d = dot[(size_t) j * ld + q];
        float val = (x2[q] + y2[j] - 2.0f * d) * scale2;
        if (val < 0.0f) val = 0.0f;
        dist[(size_t) q * sub + j] = val;
        ids[(size_t) q * sub + j] = start + j;
    }
}

template<typename T>
__global__ static void computeDistDirectFillIdsKernel(int nq, int sub, int dim, int start, const T *qrow, const T *brow,
                                                      float scale2, float *dist, int *ids) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int total = nq * sub;
    for (int idx = tid; idx < total; idx += stride) {
        int q = idx % nq;
        int j = idx / nq;
        const T *pq = qrow + (size_t) q * dim;
        const T *pb = brow + (size_t) j * dim;
        double s = 0.0;
        for (int d = 0; d < dim; ++d) {
            double dv = (double) pq[d] - (double) pb[d];
            s += dv * dv;
        }
        float val = (float) (s * (double) scale2);
        dist[(size_t) q * sub + j] = val;
        ids[(size_t) q * sub + j] = start + j;
    }
}

__global__ static void copyFirstTopKKernel(int nq, int sub, int topk, const float *sortedDist, const int *sortedIdx,
                                           float *outDist, int *outIdx) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int q = tid; q < nq; q += stride) {
        const float *sd = sortedDist + (size_t) q * sub;
        const int *si = sortedIdx + (size_t) q * sub;
        float *od = outDist + (size_t) q * topk;
        int *oi = outIdx + (size_t) q * topk;
        for (int k = 0; k < topk; ++k) {
            if (k < sub) {
                od[k] = sd[k];
                oi[k] = si[k];
            } else {
                od[k] = INFINITY;
                oi[k] = -1;
            }
        }
    }
}

__global__ static void mergeTopKKernel(int nq, int topk, const float *aDist, const int *aIdx, const float *bDist,
                                       const int *bIdx, float *outDist, int *outIdx) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int q = tid; q < nq; q += stride) {
        const float *ad = aDist + (size_t) q * topk;
        const int *ai = aIdx + (size_t) q * topk;
        const float *bd = bDist + (size_t) q * topk;
        const int *bi = bIdx + (size_t) q * topk;
        float *od = outDist + (size_t) q * topk;
        int *oi = outIdx + (size_t) q * topk;
        int i = 0, j = 0, k = 0;
        while (k < topk) {
            bool takeA;
            if (i < topk && j < topk) {
                if (ad[i] < bd[j]) takeA = true;
                else if (ad[i] > bd[j]) takeA = false;
                else takeA = (ai[i] <= bi[j]);
            } else if (i < topk) {
                takeA = true;
            } else {
                takeA = false;
            }
            if (takeA) {
                od[k] = ad[i];
                oi[k] = ai[i];
                ++i;
            } else {
                od[k] = bd[j];
                oi[k] = bi[j];
                ++j;
            }
            ++k;
        }
    }
}

__global__ static void rowSumKernel(int nq, int sub, const float *dist, double *rowSums) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int q = tid; q < nq; q += stride) {
        double s = 0.0;
        const float *row = dist + (size_t) q * sub;
        for (int j = 0; j < sub; ++j) {
            s += (double) row[j];
        }
        rowSums[q] = s;
    }
}

__global__ static void addDoubleKernel(int n, const double *a, double *b) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = tid; i < n; i += stride) {
        b[i] += a[i];
    }
}

struct KahanAccumulator {
    double sum = 0.0;
    double c = 0.0;
    inline void add(double x) {
        double y = x - c;
        double t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
};

template<typename vec_t>
struct DeviceContext {
    int dev_id = -1;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    vec_t *devQueryRow = nullptr;
    vec_t *devQueryCol = nullptr;
    vec_t *devBaseRow = nullptr;
    vec_t *devBaseCol = nullptr;
    float *devQueryColF = nullptr;
    float *devBaseColF = nullptr;
    float *devX2 = nullptr;
    float *devY2 = nullptr;
    float *devDot = nullptr;
    float *devDist = nullptr;
    int *devIds = nullptr;
    float *devDistSorted = nullptr;
    int *devIdsSorted = nullptr;
    int *d_offsets = nullptr;
    void *d_temp_storage = nullptr;
    size_t temp_bytes = 0;
    float *devTopkDist = nullptr;
    int *devTopkIdx = nullptr;
    float *bufTopDistNew = nullptr;
    int *bufTopIdxNew = nullptr;
    float *bufTopDistMerged = nullptr;
    int *bufTopIdxMerged = nullptr;
    double *devBatchRowSum = nullptr;
    double *devRowSum = nullptr;
    bool topk_initialized = false;
};

template<typename vec_t>
static void init_device(DeviceContext<vec_t> &ctx, int dev, int nq, int dim, int batch, int topk) {
    CHECK_CUDA(cudaSetDevice(dev));
    ctx.dev_id = dev;
    CHECK_CUDA(cudaStreamCreate(&ctx.stream));
    CHECK_CUBLAS(cublasCreate(&ctx.cublas));
    CHECK_CUBLAS(cublasSetStream(ctx.cublas, ctx.stream));
    CHECK_CUDA(cudaMalloc(&ctx.devQueryRow, sizeof(vec_t) * (size_t) nq * dim));
    CHECK_CUDA(cudaMalloc(&ctx.devQueryCol, sizeof(vec_t) * (size_t) dim * nq));
    CHECK_CUDA(cudaMalloc(&ctx.devBaseRow, sizeof(vec_t) * (size_t) batch * dim));
    CHECK_CUDA(cudaMalloc(&ctx.devBaseCol, sizeof(vec_t) * (size_t) dim * batch));
    CHECK_CUDA(cudaMalloc(&ctx.devX2, sizeof(float) * (size_t) nq));
    CHECK_CUDA(cudaMalloc(&ctx.devY2, sizeof(float) * (size_t) batch));
    CHECK_CUDA(cudaMalloc(&ctx.devDot, sizeof(float) * (size_t) nq * batch));
    CHECK_CUDA(cudaMalloc(&ctx.devDist, sizeof(float) * (size_t) nq * batch));
    CHECK_CUDA(cudaMalloc(&ctx.devIds, sizeof(int) * (size_t) nq * batch));
    CHECK_CUDA(cudaMalloc(&ctx.devDistSorted, sizeof(float) * (size_t) nq * batch));
    CHECK_CUDA(cudaMalloc(&ctx.devIdsSorted, sizeof(int) * (size_t) nq * batch));
    CHECK_CUDA(cudaMalloc(&ctx.d_offsets, sizeof(int) * (size_t) (nq + 1)));
    CHECK_CUDA(cudaMalloc(&ctx.devTopkDist, sizeof(float) * (size_t) nq * topk));
    CHECK_CUDA(cudaMalloc(&ctx.devTopkIdx, sizeof(int) * (size_t) nq * topk));
    CHECK_CUDA(cudaMalloc(&ctx.bufTopDistNew, sizeof(float) * (size_t) nq * topk));
    CHECK_CUDA(cudaMalloc(&ctx.bufTopIdxNew, sizeof(int) * (size_t) nq * topk));
    CHECK_CUDA(cudaMalloc(&ctx.bufTopDistMerged, sizeof(float) * (size_t) nq * topk));
    CHECK_CUDA(cudaMalloc(&ctx.bufTopIdxMerged, sizeof(int) * (size_t) nq * topk));
    CHECK_CUDA(cudaMalloc(&ctx.devBatchRowSum, sizeof(double) * (size_t) nq));
    CHECK_CUDA(cudaMalloc(&ctx.devRowSum, sizeof(double) * (size_t) nq));
    CHECK_CUDA(cudaMemsetAsync(ctx.devRowSum, 0, sizeof(double) * (size_t) nq, ctx.stream));
    if constexpr (!std::is_same_v<vec_t, float>) {
        CHECK_CUDA(cudaMalloc(&ctx.devQueryColF, sizeof(float) * (size_t) dim * nq));
        CHECK_CUDA(cudaMalloc(&ctx.devBaseColF, sizeof(float) * (size_t) dim * batch));
    }
}

template<typename vec_t>
static void destroy_device(DeviceContext<vec_t> &ctx) {
    CHECK_CUDA(cudaSetDevice(ctx.dev_id));
    if (ctx.devQueryRow) CHECK_CUDA(cudaFree(ctx.devQueryRow));
    if (ctx.devQueryCol) CHECK_CUDA(cudaFree(ctx.devQueryCol));
    if (ctx.devBaseRow) CHECK_CUDA(cudaFree(ctx.devBaseRow));
    if (ctx.devBaseCol) CHECK_CUDA(cudaFree(ctx.devBaseCol));
    if (ctx.devQueryColF) CHECK_CUDA(cudaFree(ctx.devQueryColF));
    if (ctx.devBaseColF) CHECK_CUDA(cudaFree(ctx.devBaseColF));
    if (ctx.devX2) CHECK_CUDA(cudaFree(ctx.devX2));
    if (ctx.devY2) CHECK_CUDA(cudaFree(ctx.devY2));
    if (ctx.devDot) CHECK_CUDA(cudaFree(ctx.devDot));
    if (ctx.devDist) CHECK_CUDA(cudaFree(ctx.devDist));
    if (ctx.devIds) CHECK_CUDA(cudaFree(ctx.devIds));
    if (ctx.devDistSorted) CHECK_CUDA(cudaFree(ctx.devDistSorted));
    if (ctx.devIdsSorted) CHECK_CUDA(cudaFree(ctx.devIdsSorted));
    if (ctx.d_offsets) CHECK_CUDA(cudaFree(ctx.d_offsets));
    if (ctx.d_temp_storage) CHECK_CUDA(cudaFree(ctx.d_temp_storage));
    if (ctx.devTopkDist) CHECK_CUDA(cudaFree(ctx.devTopkDist));
    if (ctx.devTopkIdx) CHECK_CUDA(cudaFree(ctx.devTopkIdx));
    if (ctx.bufTopDistNew) CHECK_CUDA(cudaFree(ctx.bufTopDistNew));
    if (ctx.bufTopIdxNew) CHECK_CUDA(cudaFree(ctx.bufTopIdxNew));
    if (ctx.bufTopDistMerged) CHECK_CUDA(cudaFree(ctx.bufTopDistMerged));
    if (ctx.bufTopIdxMerged) CHECK_CUDA(cudaFree(ctx.bufTopIdxMerged));
    if (ctx.devBatchRowSum) CHECK_CUDA(cudaFree(ctx.devBatchRowSum));
    if (ctx.devRowSum) CHECK_CUDA(cudaFree(ctx.devRowSum));
    if (ctx.stream) CHECK_CUDA(cudaStreamDestroy(ctx.stream));
    if (ctx.cublas) CHECK_CUBLAS(cublasDestroy(ctx.cublas));
}

struct DistStats {
    double mean = 0.0;
    double stddev = 0.0;
    float minv = 0.0f;
    float maxv = 0.0f;
    float p5 = 0.0f;
    float p25 = 0.0f;
    float p50 = 0.0f;
    float p75 = 0.0f;
    float p95 = 0.0f;
};

static DistStats analyze_distribution(const vector<float> &v) {
    DistStats s;
    if (v.empty()) return s;
    double sum = std::accumulate(v.begin(), v.end(), 0.0);
    s.mean = sum / (double) v.size();
    double sq = 0.0;
    for (auto x: v) {
        double d = (double) x - s.mean;
        sq += d * d;
    }
    s.stddev = std::sqrt(sq / (double) v.size());
    auto [mn, mx] = std::minmax_element(v.begin(), v.end());
    s.minv = *mn;
    s.maxv = *mx;
    vector<float> t = v;
    std::sort(t.begin(), t.end());
    auto q = [&](double p) -> float {
        size_t idx = std::min((size_t) std::llround((p / 100.0) * (double) (t.size() - 1)), t.size() - 1);
        return t[idx];
    };
    s.p5 = q(5.0);
    s.p25 = q(25.0);
    s.p50 = q(50.0);
    s.p75 = q(75.0);
    s.p95 = q(95.0);
    return s;
}

static void print_stats(const string &name, int k, const vector<float> &v) {
    auto s = analyze_distribution(v);
    std::cout << name << " @k=" << k
              << " mean=" << s.mean
              << " std=" << s.stddev
              << " p5=" << s.p5
              << " p25=" << s.p25
              << " p50=" << s.p50
              << " p75=" << s.p75
              << " p95=" << s.p95
              << " min=" << s.minv
              << " max=" << s.maxv
              << std::endl;
}

template<typename vec_t>
static void run_lid_lrc(const Args &args) {
    uint32_t base_n0, base_dim, query_n0, query_dim;
    read_bin_header<vec_t>(args.base, base_n0, base_dim);
    read_bin_header<vec_t>(args.query, query_n0, query_dim);
    if (base_dim != query_dim) throw std::runtime_error("base/query dim mismatch");
    int dim = (int) base_dim;
    int base_n = args.limit_n > 0 ? std::min<int>((int) base_n0, args.limit_n) : (int) base_n0;
    int nq_all = (int) query_n0;
    int nq = args.nq > 0 ? std::min(nq_all, args.nq) : nq_all;
    if (nq <= 0 || base_n <= 0) throw std::runtime_error("nq or n invalid");
    if (args.ks.empty()) throw std::runtime_error("k list is empty");
    int max_k = args.ks.back();
    if (max_k > base_n) throw std::runtime_error("max k greater than base n");
    if (args.batch_size <= 0) throw std::runtime_error("batch_size must be positive");

    vector<vec_t> hostQueryAll;
    int nq_file, dim_file;
    load_query<vec_t>(args.query, nq_file, dim_file, hostQueryAll);
    if (dim_file != dim) throw std::runtime_error("query dim mismatch after load");
    vector<vec_t> hostQuery((size_t) nq * dim);
    std::copy(hostQueryAll.begin(), hostQueryAll.begin() + (size_t) nq * dim, hostQuery.begin());
    hostQueryAll.clear();
    hostQueryAll.shrink_to_fit();

    int dev_count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&dev_count));
    if (dev_count <= 0) throw std::runtime_error("no CUDA devices");
    vector<int> devs = args.gpus;
    if (devs.empty()) {
        devs.resize(dev_count);
        std::iota(devs.begin(), devs.end(), 0);
    }
    for (int d: devs) {
        if (d < 0 || d >= dev_count) throw std::runtime_error("invalid gpu id");
    }
    int ngpu = (int) devs.size();
    int batch = args.batch_size;

    vector<DeviceContext<vec_t>> ctxs(ngpu);
    for (int gi = 0; gi < ngpu; ++gi) {
        init_device<vec_t>(ctxs[gi], devs[gi], nq, dim, batch, max_k);
        auto &ctx = ctxs[gi];
        CHECK_CUDA(cudaMemcpyAsync(ctx.devQueryRow, hostQuery.data(), sizeof(vec_t) * (size_t) nq * dim, cudaMemcpyHostToDevice, ctx.stream));
    }

    BaseReaderRaw baseReader;
    baseReader.open<vec_t>(args.base);
    vec_t *hostBatch = nullptr;
    size_t maxChunk = (size_t) batch * ngpu;
    CHECK_CUDA(cudaMallocHost((void **) &hostBatch, sizeof(vec_t) * maxChunk * dim));

    float scale2 = args.scale_factor * args.scale_factor;
    int processed = 0;
    while (processed < base_n) {
        int chunk_total = std::min(base_n - processed, batch * ngpu);
        baseReader.read<vec_t>((uint64_t) processed, (uint32_t) chunk_total, hostBatch);
        for (int gi = 0; gi < ngpu; ++gi) {
            auto &ctx = ctxs[gi];
            int off = gi * batch;
            if (off >= chunk_total) continue;
            int sub = std::min(batch, chunk_total - off);
            CHECK_CUDA(cudaSetDevice(ctx.dev_id));
            const vec_t *hptr = hostBatch + (size_t) off * dim;
            CHECK_CUDA(cudaMemcpyAsync(ctx.devBaseRow, hptr, sizeof(vec_t) * (size_t) sub * dim, cudaMemcpyHostToDevice, ctx.stream));
            int blk = 256;
            int grdDist = choose_grid_1d(nq * sub, blk);
            computeDistDirectFillIdsKernel<vec_t><<<grdDist, blk, 0, ctx.stream>>>(nq, sub, dim, processed + off, ctx.devQueryRow,
                                                                                     ctx.devBaseRow, scale2, ctx.devDist, ctx.devIds);
            int grdRow = choose_grid_1d(nq, blk);
            rowSumKernel<<<grdRow, blk, 0, ctx.stream>>>(nq, sub, ctx.devDist, ctx.devBatchRowSum);
            addDoubleKernel<<<grdRow, blk, 0, ctx.stream>>>(nq, ctx.devBatchRowSum, ctx.devRowSum);
            vector<int> h_offsets((size_t) nq + 1);
            for (int qi = 0; qi <= nq; ++qi) h_offsets[qi] = qi * sub;
            CHECK_CUDA(cudaMemcpyAsync(ctx.d_offsets, h_offsets.data(), sizeof(int) * (size_t) (nq + 1), cudaMemcpyHostToDevice, ctx.stream));
            if (ctx.temp_bytes == 0) {
                cub::DeviceSegmentedRadixSort::SortPairs(
                        ctx.d_temp_storage, ctx.temp_bytes,
                        ctx.devDist, ctx.devDistSorted,
                        ctx.devIds, ctx.devIdsSorted,
                        nq * sub, nq, ctx.d_offsets, ctx.d_offsets + 1, 0, 32, ctx.stream);
                CHECK_CUDA(cudaMalloc(&ctx.d_temp_storage, ctx.temp_bytes));
            }
            cub::DeviceSegmentedRadixSort::SortPairs(
                    ctx.d_temp_storage, ctx.temp_bytes,
                    ctx.devDist, ctx.devDistSorted,
                    ctx.devIds, ctx.devIdsSorted,
                    nq * sub, nq, ctx.d_offsets, ctx.d_offsets + 1, 0, 32, ctx.stream);
            int grdCopy = choose_grid_1d(nq, blk);
            copyFirstTopKKernel<<<grdCopy, blk, 0, ctx.stream>>>(nq, sub, max_k, ctx.devDistSorted, ctx.devIdsSorted,
                                                                  ctx.bufTopDistNew, ctx.bufTopIdxNew);
            if (!ctx.topk_initialized) {
                CHECK_CUDA(cudaMemcpyAsync(ctx.devTopkDist, ctx.bufTopDistNew, sizeof(float) * (size_t) nq * max_k,
                                           cudaMemcpyDeviceToDevice, ctx.stream));
                CHECK_CUDA(cudaMemcpyAsync(ctx.devTopkIdx, ctx.bufTopIdxNew, sizeof(int) * (size_t) nq * max_k,
                                           cudaMemcpyDeviceToDevice, ctx.stream));
                ctx.topk_initialized = true;
            } else {
                int grdMerge = choose_grid_1d(nq, blk);
                mergeTopKKernel<<<grdMerge, blk, 0, ctx.stream>>>(nq, max_k, ctx.devTopkDist, ctx.devTopkIdx,
                                                                   ctx.bufTopDistNew, ctx.bufTopIdxNew,
                                                                   ctx.bufTopDistMerged, ctx.bufTopIdxMerged);
                CHECK_CUDA(cudaMemcpyAsync(ctx.devTopkDist, ctx.bufTopDistMerged, sizeof(float) * (size_t) nq * max_k,
                                           cudaMemcpyDeviceToDevice, ctx.stream));
                CHECK_CUDA(cudaMemcpyAsync(ctx.devTopkIdx, ctx.bufTopIdxMerged, sizeof(int) * (size_t) nq * max_k,
                                           cudaMemcpyDeviceToDevice, ctx.stream));
            }
        }
        processed += chunk_total;
    }

    for (auto &ctx: ctxs) {
        CHECK_CUDA(cudaSetDevice(ctx.dev_id));
        CHECK_CUDA(cudaStreamSynchronize(ctx.stream));
    }

    vector<vector<float>> gpuTopDist(ngpu);
    vector<vector<int>> gpuTopIdx(ngpu);
    vector<char> gpuHasTopk(ngpu, 0);
    vector<vector<double>> gpuRowSums(ngpu, vector<double>((size_t) nq));
    for (int gi = 0; gi < ngpu; ++gi) {
        auto &ctx = ctxs[gi];
        CHECK_CUDA(cudaSetDevice(ctx.dev_id));
        if (ctx.topk_initialized) {
            gpuHasTopk[gi] = 1;
            gpuTopDist[gi].resize((size_t) nq * max_k);
            gpuTopIdx[gi].resize((size_t) nq * max_k);
            CHECK_CUDA(cudaMemcpy(gpuTopDist[gi].data(), ctx.devTopkDist, sizeof(float) * (size_t) nq * max_k, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gpuTopIdx[gi].data(), ctx.devTopkIdx, sizeof(int) * (size_t) nq * max_k, cudaMemcpyDeviceToHost));
        }
        CHECK_CUDA(cudaMemcpy(gpuRowSums[gi].data(), ctx.devRowSum, sizeof(double) * (size_t) nq, cudaMemcpyDeviceToHost));
    }

    vector<float> mergedTopk((size_t) nq * max_k, std::numeric_limits<float>::infinity());
    vector<double> meanDist2((size_t) nq, 0.0);
    for (int q = 0; q < nq; ++q) {
        KahanAccumulator acc;
        for (int gi = 0; gi < ngpu; ++gi) {
            acc.add(gpuRowSums[gi][q]);
        }
        meanDist2[q] = acc.sum / (double) base_n;
        vector<std::pair<float, int>> buf;
        buf.reserve((size_t) ngpu * max_k);
        for (int gi = 0; gi < ngpu; ++gi) {
            if (!gpuHasTopk[gi]) continue;
            const float *pd = gpuTopDist[gi].data() + (size_t) q * max_k;
            const int *pi = gpuTopIdx[gi].data() + (size_t) q * max_k;
            for (int t = 0; t < max_k; ++t) {
                if (pi[t] >= 0) buf.emplace_back(pd[t], pi[t]);
            }
        }
        std::sort(buf.begin(), buf.end(), [](const auto &a, const auto &b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        });
        for (int t = 0; t < max_k && t < (int) buf.size(); ++t) {
            mergedTopk[(size_t) q * max_k + t] = buf[t].first;
        }
    }

    int nk = (int) args.ks.size();
    vector<float> lid_out((size_t) nq * nk, 0.0f);
    vector<float> lrc_out((size_t) nq * nk, 0.0f);
    constexpr float eps = 1e-20f;
    for (int q = 0; q < nq; ++q) {
        const float *row = mergedTopk.data() + (size_t) q * max_k;
        for (int ki = 0; ki < nk; ++ki) {
            int k = args.ks[ki];
            float dist2_k = std::max(row[k - 1], eps);
            double sum_log = 0.0;
            for (int i = 0; i < k; ++i) {
                float dist2_i = std::max(row[i], eps);
                float ratio = std::max(dist2_i / dist2_k, eps);
                sum_log += std::log((double) ratio);
            }
            double denom = -(sum_log / (double) k);
            if (denom < 1e-30) denom = 1e-30;
            float lid = (float) (2.0 / denom);
            float lrc = (float) (meanDist2[q] / (double) dist2_k);
            lid_out[(size_t) q * nk + ki] = lid;
            lrc_out[(size_t) q * nk + ki] = lrc;
        }
    }

    std::ofstream out(args.output, std::ios::binary);
    if (!out) throw std::runtime_error("open output failed: " + args.output);
    int32_t nq32 = nq;
    int32_t nk32 = nk;
    out.write((char *) &nq32, 4);
    out.write((char *) &nk32, 4);
    for (int k: args.ks) {
        int32_t kv = k;
        out.write((char *) &kv, 4);
    }
    out.write((char *) lid_out.data(), sizeof(float) * lid_out.size());
    out.write((char *) lrc_out.data(), sizeof(float) * lrc_out.size());
    if (out.fail()) throw std::runtime_error("write output failed");
    out.close();

    for (int ki = 0; ki < nk; ++ki) {
        vector<float> lid_col((size_t) nq), lrc_col((size_t) nq);
        for (int q = 0; q < nq; ++q) {
            lid_col[q] = lid_out[(size_t) q * nk + ki];
            lrc_col[q] = lrc_out[(size_t) q * nk + ki];
        }
        print_stats("LID", args.ks[ki], lid_col);
        print_stats("LRC", args.ks[ki], lrc_col);
    }

    CHECK_CUDA(cudaFreeHost(hostBatch));
    for (auto &ctx: ctxs) destroy_device(ctx);
}

int main(int argc, char **argv) {
    Args args;
    try {
        po::options_description desc("options");
        desc.add_options()
                ("base", po::value<string>()->required(), "base filename")
                ("query", po::value<string>()->required(), "query filename")
                ("output", po::value<string>()->required(), "output filename")
                ("dtype", po::value<string>()->required(), "vector dtype: float|int8|uint8")
                ("k", po::value<string>()->required(), "k list, e.g. 1,10,100")
                ("gpus", po::value<string>()->default_value(""), "gpu list, e.g. 0,1")
                ("batch_size", po::value<int>()->default_value(65536), "base batch size per gpu")
                ("n", po::value<int>()->default_value(0), "limit base vectors")
                ("nq", po::value<int>()->default_value(0), "limit query vectors")
                ("scale_factor", po::value<float>()->default_value(1.0f), "distance scaling proxy for stability");
        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        po::notify(vm);
        args.base = vm["base"].as<string>();
        args.query = vm["query"].as<string>();
        args.output = vm["output"].as<string>();
        args.dtype = vm["dtype"].as<string>();
        args.ks = parse_k_list(vm["k"].as<string>());
        auto gstr = vm["gpus"].as<string>();
        args.gpus = gstr.empty() ? vector<int>{} : parse_gpu_list(gstr);
        args.batch_size = vm["batch_size"].as<int>();
        args.limit_n = vm["n"].as<int>();
        args.nq = vm["nq"].as<int>();
        args.scale_factor = vm["scale_factor"].as<float>();
    } catch (std::exception &e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    for (auto &c: args.dtype) c = (char) std::tolower((unsigned char) c);
    if (args.scale_factor <= 0.0f) {
        std::cerr << "Error: scale_factor must be positive" << std::endl;
        return 1;
    }
    for (int k: args.ks) {
        if (k <= 0) {
            std::cerr << "Error: all k must be positive" << std::endl;
            return 1;
        }
    }

    try {
        if (args.dtype == "float") {
            run_lid_lrc<float>(args);
        } else if (args.dtype == "int8") {
            run_lid_lrc<int8_t>(args);
        } else if (args.dtype == "uint8") {
            run_lid_lrc<uint8_t>(args);
        } else {
            std::cerr << "Error: wrong dtype, should be float|int8|uint8" << std::endl;
            return 1;
        }
    } catch (const std::exception &e) {
        std::cerr << "Runtime Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
