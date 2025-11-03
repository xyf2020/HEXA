//
// Created by xuyifei on 25-5-13.
//
#include <boost/program_options.hpp>
#include <thrust/pair.h>
#include <iostream>
#include <queue>
#include "file_vector_reader.h"
#include "build_pq.cuh"
#include "common_utils.h"
#include "scan_pq_gpu.cuh"
#include "evaluator.h"
#include "scan_apq_gpu.cuh"

namespace po = boost::program_options;
using std::string;

template<typename vec_t, typename res_t>
void testBuild(int bytePerVec, const string &baseFilename, const string &prefix) {
    FileVectorReader<vec_t> reader(baseFilename.c_str());
//    BuildPQ<vec_t> buildPQ(bytePerVec, 1024, 20, 4, reader);
    BuildPQ<vec_t> buildPQ(bytePerVec, 1024, 20, 1, reader);
    std::cout << "build pq done" << std::endl;
    string pivotFilename = prefix + "_pivots.bin";
    string codeFilename = prefix + "_pq_codes.bin";
    buildPQ.saveCodebook(pivotFilename);
    std::cout << "save pivots done" << std::endl;
    buildPQ.encodeVectors(codeFilename, pivotFilename);
    std::cout << "save code done" << std::endl;
}

void testEncode(const string &prefix) {
    string pivotFilename = prefix + "_pivots.bin";
    GpuPivotsDistance<float> gpuPivots(pivotFilename, 0);
    int n = 2025;
    std::vector<uint8_t> gt(gpuPivots.getBytePerVec() * n);
    std::iota(gt.begin(), gt.end(), 0);
//    RandomUtils::fullArr<uint8_t>(0,255,gt.data(),gt.size());
    std::vector<float> data(gpuPivots.getDim() * n); // (nq, bpv, subDim)
    auto p = gpuPivots.getHstPivots();
    auto dim = gpuPivots.getDim(), subDim = gpuPivots.getSubDim();
    auto bpv = gpuPivots.getBytePerVec();
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < bpv; ++j) {
            memcpy(data.data() + i * dim + j * subDim, p + 256 * subDim * j + subDim * gt[i * bpv + j],
                   subDim * sizeof(float));
        }
    }
    float *devData;
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devData, data.size() * sizeof(float)));
    CHECK_CUDA_RETURN_CODE(cudaMemcpy(devData, data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice));
    uint8_t *devCodesCol, *devCodesRow;
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCodesCol, n * bpv * sizeof(uint8_t)));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCodesRow, n * bpv * sizeof(uint8_t)));
    gpuPivots.encode(n, devData, devCodesCol, 0);
    //devCodes (bytePerVec,n)
    std::vector<uint8_t> ans(n * bpv);
    if (n > 1) {
        cublasLtHandle_t handle;
        CHECK_CUBLAS_STATUS(cublasLtCreate(&handle));
//        devTranspose<uint8_t>(bpv, n, devCodesCol, devCodesRow, handle, 0);
        devPermutation<uint8_t, uint8_t, 2>(std::array<int64_t, 2>({bpv, n}), std::array<int, 2>({1, 0}), devCodesCol,
                                            devCodesRow, 0);
        CHECK_CUDA_RETURN_CODE(cudaMemcpy(ans.data(), devCodesRow, n * bpv * sizeof(uint8_t), cudaMemcpyDeviceToHost));
        CHECK_CUBLAS_STATUS(cublasLtDestroy(handle));
    } else {
        CHECK_CUDA_RETURN_CODE(cudaMemcpy(ans.data(), devCodesCol, n * bpv * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    }
    for (size_t i = 0; i < ans.size(); ++i) {
        assert(ans[i] == gt[i]);
    }

    CUDA_FREE_ALL(devData, devCodesCol, devCodesRow);
}

void testSortQueryCode(const string &prefix) {
    string pivotFilename = prefix + "_pivots.bin";
    GpuPivotsDistance<float> gpuPivots(pivotFilename, 0);
    int dim = gpuPivots.getDim();
    int bytePerVec = gpuPivots.getBytePerVec();
    int subDim = gpuPivots.getSubDim();
    int nq = 256;
    float *devQuery;
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devQuery, nq * dim * sizeof(float)));
    auto p = gpuPivots.getHstPivots();
    vector<float> query(nq * dim);
    for (int i = 0; i < nq; ++i) {
        for (int j = 0; j < bytePerVec; ++j) {
            memcpy(query.data() + i * dim + j * subDim, p + j * 256 * subDim + i * subDim, subDim * sizeof(float));
        }
    }
    // gpuPivots.getHstPivots() (bytePerVec,256,subDim)
    CHECK_CUDA_RETURN_CODE(cudaMemcpy(devQuery, query.data(), nq * dim * sizeof(float), cudaMemcpyHostToDevice));
    uint8_t *devCodesCol;
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCodesCol, nq * bytePerVec * sizeof(uint8_t)));
    gpuPivots.encode(nq, devQuery, devCodesCol, 0);
    // q0: (0,0,...0) q1 (1,1,...1)
    vector<uint8_t> qCodes(nq * bytePerVec);
    CHECK_CUDA_RETURN_CODE(
            cudaMemcpy(qCodes.data(), devCodesCol, nq * bytePerVec * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    for (int i = 0; i < bytePerVec; ++i) {
        for (int j = 0; j < nq; ++j) {
            assert(qCodes[i * nq + j] == (uint8_t) j);
        }
    }
    DevSortedQueryCode devSortedQueryCode(nq, bytePerVec);
    devSortedQueryCode.setData(nq, devCodesCol, 0);
    vector<int> hqid(bytePerVec * nq);
    vector<int> hofs(bytePerVec * 256), hosz(bytePerVec * 256);
    CHECK_CUDA_RETURN_CODE(
            cudaMemcpy(hqid.data(), devSortedQueryCode.devQId, bytePerVec * nq * sizeof(int), cudaMemcpyDeviceToHost));
    CHECK_CUDA_RETURN_CODE(cudaMemcpy(hofs.data(), devSortedQueryCode.devQOffset, bytePerVec * 256 * sizeof(int),
                                      cudaMemcpyDeviceToHost));
    CHECK_CUDA_RETURN_CODE(cudaMemcpy(hosz.data(), devSortedQueryCode.devQSize, bytePerVec * 256 * sizeof(int),
                                      cudaMemcpyDeviceToHost));
    for (int i = 0; i < bytePerVec; ++i) {
        for (int j = 0; j < nq; ++j) {
            assert(hqid[i * nq + j] == j);
        }
        for (int j = 0; j < 256; ++j) {
            assert(hosz[i * 256 + j] == 1);
            assert(hofs[i * 256 + j] == j);
        }
    }

    CUDA_FREE_ALL(devQuery, devCodesCol);
}

template<typename T>
void testSearch(int K, const string &queryFilename, const string &gtFilename, const string &prefix) {
    string pivotFilename = prefix + "_pivots.bin";
    GpuPivotsDistance<T> gpuPivotsDist(pivotFilename, 0);
    int dim = gpuPivotsDist.getDim();
    int bytePerVec = gpuPivotsDist.getBytePerVec();
    int subDim = gpuPivotsDist.getSubDim();
    int qbs = 1000;
    int n;
    int nq;
    int alignedK = static_cast<int>(std::bit_ceil(static_cast<uint32_t>(K)));
    vector<T> queryVecs;
    GpuPQScanner<T> pqScanner(qbs, alignedK, gpuPivotsDist, 0);
    {
        string baseCodeFilename = prefix + "_pq_codes.bin";
        std::ifstream baseCodesIn(baseCodeFilename, std::ios::binary);
        if (!baseCodesIn.is_open()) {
            std::cerr << "open file err" << std::endl;
            std::terminate();
        }
        baseCodesIn.seekg(0, std::ios::end);
        auto s = baseCodesIn.tellg();
        assert(s % bytePerVec == 0);
        baseCodesIn.seekg(0, std::ios::beg);
        n = s / bytePerVec;
        vector<uint8_t> baseCodes((size_t) n * bytePerVec);
        baseCodesIn.seekg(0, std::ios::beg);
        baseCodesIn.read((char *) baseCodes.data(), (size_t) n * bytePerVec * sizeof(uint8_t));
        pqScanner.loadData(n, baseCodes.data());
        std::cout << "load base code done" << std::endl;
    }
    {
        std::ifstream queryIn(queryFilename, std::ios::binary);
        queryIn.read((char *) &nq, 4);
        int _t;
        queryIn.read((char *) &_t, 4);
        assert(_t == dim);
        queryVecs.resize(nq * dim);
        queryIn.read((char *) queryVecs.data(), (size_t) nq * dim * sizeof(T));
        std::cout << "load query done" << std::endl;
    }
    T *devQuery; //(nq,dim)
    uint8_t *devQueryCodesCol; // (bytePerVec,qbs)
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devQuery, sizeof(T) * nq * dim));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devQueryCodesCol, sizeof(uint8_t) * qbs * bytePerVec));
    CHECK_CUDA_RETURN_CODE(cudaMemcpy(devQuery, queryVecs.data(), sizeof(T) * nq * dim, cudaMemcpyHostToDevice));
    int *devAnsIndices; // (nq,K)
    float *devAnsDist; // (nq,K)
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devAnsIndices, sizeof(int) * nq * alignedK));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devAnsDist, sizeof(float) * nq * alignedK));
    DevSortedQueryCode devSortedQueryCode(qbs, bytePerVec);

    FOREACH_BLOCK(start, end, nq, qbs) {
        int bs = end - start;
        gpuPivotsDist.encode(bs, devQuery + (size_t) start * dim, devQueryCodesCol, 0);
        std::cout << "query encode done: [" << start << ", " << end << "]" << std::endl;
        devSortedQueryCode.setData(bs, devQueryCodesCol, 0);
        std::cout << "query code sort done: [" << start << ", " << end << "]" << std::endl;
        pqScanner.search(true, alignedK, devSortedQueryCode, devAnsIndices + (size_t) start * alignedK,
                         devAnsDist + (size_t) start * alignedK);
        std::cout << "query do_search done: [" << start << ", " << end << "]" << std::endl;
    }
    vector<int> ansIndices(nq * alignedK);
    CHECK_CUDA_RETURN_CODE(
            cudaMemcpy(ansIndices.data(), devAnsIndices, nq * alignedK * sizeof(int), cudaMemcpyDeviceToHost));
    vector<vector<int>> ans(nq);
    for (size_t i = 0; i < nq; ++i) {
        for (int j = 0; j < K; ++j) {
            ans[i].push_back(ansIndices[i * alignedK + j]);
        }
    }
    RecallEvaluator recallEvaluator(gtFilename);
    recallEvaluator.evaluate(K, ans);
    CUDA_FREE_ALL(devQuery, devQueryCodesCol, devAnsDist, devAnsIndices);
}

template<typename T>
void test1(const string &queryFilename, const string &gtFilename, const string &prefix) {
    string pivotFilename = prefix + "_pivots.bin";
    GpuPivotsDistance<T> gpuPivots(pivotFilename, 0);
    int dim = gpuPivots.getDim();
    int bytePerVec = gpuPivots.getBytePerVec();
    int subDim = gpuPivots.getSubDim();
    int qbs = 1024;
    int n;
    int nq;
    int topk;
    vector<uint8_t> baseCodes;
    vector<T> queryVecs;
    {
        string baseCodeFilename = prefix + "_pq_codes.bin";
        std::ifstream baseCodesIn(baseCodeFilename, std::ios::binary);
        if (!baseCodesIn.is_open()) {
            std::cerr << "open file err" << std::endl;
            std::terminate();
        }
        baseCodesIn.seekg(0, std::ios::end);
        auto s = baseCodesIn.tellg();
        assert(s % bytePerVec == 0);
        baseCodesIn.seekg(0, std::ios::beg);
        n = s / bytePerVec;
        baseCodesIn.seekg(0, std::ios::beg);
        std::cout << "start read base code" << std::endl;
        baseCodes.resize((size_t) n * bytePerVec);
        baseCodesIn.read((char *) baseCodes.data(), (size_t) n * bytePerVec * sizeof(uint8_t));
        std::cout << "load base code done" << std::endl;
    }
    std::cout.flush();
    {
        std::ifstream queryIn(queryFilename, std::ios::binary);
        queryIn.read((char *) &nq, 4);
        int _t;
        queryIn.read((char *) &_t, 4);
        assert(_t == dim);
        queryVecs.resize((size_t) nq * dim);
        queryIn.read((char *) queryVecs.data(), (size_t) nq * dim * sizeof(T));
        std::cout << "load query done" << std::endl;
    }
    vector<int> gt;
    {
        std::ifstream gtIn(gtFilename, std::ios::binary);
        int _nq;
        gtIn.read((char *) &_nq, 4);
        gtIn.read((char *) &topk, 4);
        assert(_nq == nq);
        gt.resize(nq * topk);
        gtIn.read((char *) gt.data(), (size_t) nq * topk * sizeof(int));
    }
    int look = 1;
    vector<uint8_t> qcode(look * bytePerVec);
    auto pvt = gpuPivots.getHstPivots();
    auto f = [&](const float *x, const float *y) {
        float d = 0;
        for (int i = 0; i < subDim; ++i) {
            d += (x[i] - y[i]) * (x[i] - y[i]);
        }
        return d;
    };
    vector<float> fquery(nq * dim);
#pragma omp parallel for
    for (int i = 0; i < nq * dim; ++i) {
        fquery[i] = static_cast<float>(queryVecs[i]);
    }
    std::cout << "convert query done" << std::endl;
#pragma omp parallel for
    for (int i = 0; i < look; ++i) {
        for (int j = 0; j < bytePerVec; ++j) {
            float d = std::numeric_limits<float>::max();
            int id = -1;
            for (int k = 0; k < 256; ++k) {
                auto t = f(fquery.data() + (size_t) i * dim + (size_t) j * subDim,
                           pvt + (size_t) j * subDim * 256 + (size_t) k * subDim);
                if (t < d) {
                    d = t;
                    id = k;
                }
            }
            qcode[i * bytePerVec + j] = id;
        }
    }
    std::vector<std::vector<int>> ans(look);
    using P = std::pair<float, int>;
    const int ratio = 1;
    auto distBook = gpuPivots.getHstDistances();
    std::cout << "encode query done" << std::endl;
//#pragma omp parallel for
    for (int i = 0; i < look; ++i) {
        std::priority_queue<P, vector<P>, std::less<> > qRes; // 大顶堆
        const auto *pq = qcode.data() + i * bytePerVec;
        const auto *pb = baseCodes.data();
        for (int j = 0; j < n; ++j, pb += bytePerVec) {
            float d = 0;
            for (int k = 0; k < bytePerVec; ++k) {
                d += distBook[(size_t) k * 256 * 256 + (size_t) pq[k] * 256 + pb[k]];
            }
            qRes.emplace(d, j);
            if (qRes.size() > topk * ratio) {
                qRes.pop();
            }
        }
        auto &a = ans[i];
        while (!qRes.empty()) {
            a.emplace_back(qRes.top().second);
            qRes.pop();
        }
    }
    std::cout << "search done" << std::endl;

    RecallEvaluator recallEvaluator(gtFilename);
    recallEvaluator.evaluate(topk, ans);
}

template<typename T>
void testSearchAPQ(int K, const string &queryFilename, const string &gtFilename, const string &prefix) {
    string pivotFilename = prefix + "_pivots.bin";
    GpuPivots<T> gpuPivots(pivotFilename, 0);
    int dim = gpuPivots.getDim();
    int bytePerVec = gpuPivots.getBytePerVec();
    int subDim = gpuPivots.getSubDim();
    int qbs = 1000;
    int n;
    int nq;
    int alignedK = static_cast<int>(std::bit_ceil(static_cast<uint32_t>(K)));
    vector<T> queryVecs;
    GpuAPQScanner<T> apqScanner(qbs, alignedK, gpuPivots, 0);
    {
        string baseCodeFilename = prefix + "_pq_codes.bin";
        std::ifstream baseCodesIn(baseCodeFilename, std::ios::binary);
        if (!baseCodesIn.is_open()) {
            std::cerr << "open file err" << std::endl;
            std::terminate();
        }
        baseCodesIn.seekg(0, std::ios::end);
        auto s = baseCodesIn.tellg();
        assert(s % bytePerVec == 0);
        baseCodesIn.seekg(0, std::ios::beg);
        n = s / bytePerVec;
        vector<uint8_t> baseCodes((size_t) n * bytePerVec);
        baseCodesIn.seekg(0, std::ios::beg);
        baseCodesIn.read((char *) baseCodes.data(), (size_t) n * bytePerVec * sizeof(uint8_t));
        apqScanner.loadData(n, baseCodes.data());
        std::cout << "load base code done" << std::endl;
    }
    {
        std::ifstream queryIn(queryFilename, std::ios::binary);
        queryIn.read((char *) &nq, 4);
        int _t;
        queryIn.read((char *) &_t, 4);
        assert(_t == dim);
        queryVecs.resize(nq * dim);
        queryIn.read((char *) queryVecs.data(), (size_t) nq * dim * sizeof(T));
        std::cout << "load query done" << std::endl;
    }
    T *devQuery; //(nq,dim)
    uint8_t *devQueryCodesCol; // (bytePerVec,qbs)
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devQuery, sizeof(T) * nq * dim));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devQueryCodesCol, sizeof(uint8_t) * qbs * bytePerVec));
    CHECK_CUDA_RETURN_CODE(cudaMemcpy(devQuery, queryVecs.data(), sizeof(T) * nq * dim, cudaMemcpyHostToDevice));
    int *devAnsIndices; // (nq,K)
    float *devAnsDist; // (nq,K)
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devAnsIndices, sizeof(int) * nq * alignedK));
    CHECK_CUDA_RETURN_CODE(cudaMalloc(&devAnsDist, sizeof(float) * nq * alignedK));

    {
        Timer t1;
        Timer::ScopedTimer t2("GPU search APQ " + queryFilename, t1);
        FOREACH_BLOCK(start, end, nq, qbs) {
            int bs = end - start;
            apqScanner.search(true, alignedK, bs, devQuery + (size_t) start * dim,
                              devAnsIndices + (size_t) start * alignedK,
                              devAnsDist + (size_t) start * alignedK);
            std::cout << "query search done: [" << start << ", " << end << "]" << std::endl;
        }
    }
    vector<int> ansIndices(nq * alignedK);
    CHECK_CUDA_RETURN_CODE(
            cudaMemcpy(ansIndices.data(), devAnsIndices, nq * alignedK * sizeof(int), cudaMemcpyDeviceToHost));
    vector<vector<int>> ans(nq);
    for (size_t i = 0; i < nq; ++i) {
        for (int j = 0; j < K; ++j) {
            ans[i].push_back(ansIndices[i * alignedK + j]);
        }
    }
    RecallEvaluator recallEvaluator(gtFilename);
    recallEvaluator.evaluate(K, ans);
    CUDA_FREE_ALL(devQuery, devQueryCodesCol, devAnsDist, devAnsIndices);
}

// cpu apq
template<typename T>
void testSearchAPQCpu(const string &queryFilename, const string &gtFilename, const string &prefix) {
    string pivotFilename = prefix + "_pivots.bin";
    GpuPivotsDistance<T> gpuPivots(pivotFilename, 0);
    int dim = gpuPivots.getDim();
    int bytePerVec = gpuPivots.getBytePerVec();
    int subDim = gpuPivots.getSubDim();
    int qbs = 1024;
    int n;
    int nq;
    int topk;
    vector<uint8_t> baseCodes;
    vector<T> queryVecs;
    {
        string baseCodeFilename = prefix + "_pq_codes.bin";
        std::ifstream baseCodesIn(baseCodeFilename, std::ios::binary);
        if (!baseCodesIn.is_open()) {
            std::cerr << "open file err" << std::endl;
            std::terminate();
        }
        baseCodesIn.seekg(0, std::ios::end);
        auto s = baseCodesIn.tellg();
        assert(s % bytePerVec == 0);
        baseCodesIn.seekg(0, std::ios::beg);
        n = s / bytePerVec;
        baseCodesIn.seekg(0, std::ios::beg);
        std::cout << "start read base code" << std::endl;
        baseCodes.resize((size_t) n * bytePerVec);
        baseCodesIn.read((char *) baseCodes.data(), (size_t) n * bytePerVec * sizeof(uint8_t));
        std::cout << "load base code done" << std::endl;
    }
    std::cout.flush();
    {
        std::ifstream queryIn(queryFilename, std::ios::binary);
        queryIn.read((char *) &nq, 4);
        int _t;
        queryIn.read((char *) &_t, 4);
        assert(_t == dim);
        queryVecs.resize((size_t) nq * dim);
        queryIn.read((char *) queryVecs.data(), (size_t) nq * dim * sizeof(T));
        std::cout << "load query done" << std::endl;
    }
    vector<int> gt;
    {
        std::ifstream gtIn(gtFilename, std::ios::binary);
        int _nq;
        gtIn.read((char *) &_nq, 4);
        gtIn.read((char *) &topk, 4);
        assert(_nq == nq);
        gt.resize(nq * topk);
        gtIn.read((char *) gt.data(), (size_t) nq * topk * sizeof(int));
    }
    int look = nq;
    auto pvt = gpuPivots.getHstPivots(); // (bytePerVec,256,subDim)
    auto f = [&](const float *x, const float *y) {
        float d = 0;
        for (int i = 0; i < subDim; ++i) {
            d += (x[i] - y[i]) * (x[i] - y[i]);
        }
        return d;
    };
    std::vector<std::vector<int>> ans(look);
    {
        Timer t1;
        Timer::ScopedTimer t2("CPU Search APQ " + queryFilename, t1);
        vector<float> fquery(nq * dim);
#pragma omp parallel for
        for (int i = 0; i < nq * dim; ++i) {
            fquery[i] = static_cast<float>(queryVecs[i]);
        }
        std::cout << "convert query done" << std::endl;

        using P = std::pair<float, int>;
        const int ratio = 1;
        auto distBook = gpuPivots.getHstDistances();
#pragma omp parallel for
        for (int i = 0; i < look; ++i) {
            vector<float> book(bytePerVec * 256);
            for (int b = 0; b < bytePerVec; ++b) {
                auto pb = book.data() + b * 256;
                auto pp = pvt + (size_t) b * subDim * 256;
                auto pq = fquery.data() + i * dim + b * subDim;
                for (int j = 0; j < 256; ++j) {
                    pb[j] = f(pp + j * subDim, pq);
                }
            }
            std::priority_queue<P, vector<P>, std::less<> > qRes; // 大顶堆
            const auto *pb = baseCodes.data(); // (n,bytePerVec)
            for (int j = 0; j < n; ++j, pb += bytePerVec) {
                float d = 0;
                for (int k = 0; k < bytePerVec; ++k) {
//                assert((size_t) pq[k] * 256 + pb[k] < 256 * 256);
                    d += book[(size_t) k * 256 + pb[k]];
                }
                if(qRes.size()<topk*ratio || d<qRes.top().first) {
                    qRes.emplace(d, j);
                    if (qRes.size() > topk * ratio) {
                        qRes.pop();
                    }
                }
            }
            auto &a = ans[i];
            while (!qRes.empty()) {
                a.emplace_back(qRes.top().second);
                qRes.pop();
            }
        }
        std::cout << "search done" << std::endl;
    }

    RecallEvaluator recallEvaluator(gtFilename);
    recallEvaluator.evaluate(topk, ans);
}

int main(int argc, char *argv[]) {
    string baseFilename, queryFilename, vecType, indexPrefix, gtFilename;
    int bytePerVec;
    int k;
    DistanceType distType;
    try {
        po::options_description desc("Required options");
        desc.add_options()
                ("help,h", "显示帮助信息")
                ("base,b", po::value<std::string>()->required(), "base vector filename")
                ("query,q", po::value<std::string>()->required(), "query file name")
                ("groundtruth,g", po::value<std::string>()->required(), "groundtruth file name")
                ("base_vector_type", po::value<std::string>(), "data type of vector, (int8, uint8, float)")
                ("distType,d", po::value<std::string>(), "l2, cosine")
                ("byte_per_vec", po::value<int>(), "byte per vector")
                ("index_prefix", po::value<string>(), "index prefix")
                ("topk,k", po::value<int>(), "topk,k");
        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help")) {
            std::cout << desc << "\n";
            return 1;
        }
        po::notify(vm);
        vecType = vm["base_vector_type"].as<string>();
        distType = getDistanceType(vm["distType"].as<string>());
        bytePerVec = vm["byte_per_vec"].as<int>();
        baseFilename = vm["base"].as<string>();
        queryFilename = vm["query"].as<string>();
        gtFilename = vm["groundtruth"].as<string>();
        indexPrefix = vm["index_prefix"].as<string>();
        k = vm["topk"].as<int>();
        biindex::stringToLower(vecType);
        biindex::checkPathPrefix(indexPrefix);
    } catch (std::exception &e) {
        std::cerr << "Error" << e.what() << std::endl;
        return 1;
    }

#define VECTOR_TYPE_RES_TYPE_FUNC(name, vec_t, res_t) \
    if(vecType==name){                                \
        testBuild<vec_t,res_t>(bytePerVec,baseFilename,indexPrefix); \
        testEncode(indexPrefix);\
        testSearchAPQ<vec_t>(k,queryFilename,gtFilename,indexPrefix);\
    }else
//    if(vecType==name){                               \
//        testBuild<vec_t>(bytePerVec,baseFilename,indexPrefix)                                              \
//        testEncode(indexPrefix);\
//        testSortQueryCode(indexPrefix);\
//        testSearch<vec_t>(k,queryFilename,gtFilename,indexPrefix);\
//        test1<vec_t>(queryFilename,gtFilename,indexPrefix);\
//        testSearchAPQ<vec_t>(k,queryFilename,gtFilename,indexPrefix);\
//        testSearchAPQCpu<vec_t>(queryFilename,gtFilename,indexPrefix);\
//    }else
#include "definition_list.h"
#undef  VECTOR_TYPE_RES_TYPE_FUNC
    {
        std::cerr << "Error! wrong parameter base_vector_type" << std::endl;
    }
    return 0;
}