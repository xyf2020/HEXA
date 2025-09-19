//
// Created by xuyifei on 25-5-28.
//

#ifndef BI_INDEX_SCAN_RAPQ_GPU_CUH
#define BI_INDEX_SCAN_RAPQ_GPU_CUH

#include<fstream>
#include <vector>
#include <string>
#include <queue>
#include "cuda_utils.cuh"
#include "reader.h"

using std::vector, std::string, std::pair;
using reader_ns::RPQPivotReader;

template<typename vec_t>
class GpuRAPQScanner:RPQPivotReader<false> {
public:
    GpuRAPQScanner(int queryBatchSize, int maxK, const std::string &pivotsFilename, const std::string &codeFilename)
            : queryBatchSize(queryBatchSize), maxK(maxK),RPQPivotReader<false>(pivotsFilename) {
        assert(std::has_single_bit(static_cast<uint32_t>(maxK)));
//        readPivots(pivotsFilename);
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devTopCentroidsRow, sizeof(float) * nCls * dim));
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&devTopCentroidsCol, sizeof(float) * nCls * dim));
        CHECK_CUDA_RETURN_CODE(cudaMemcpy(devTopCentroidsRow, topCentroids.data(), sizeof(float) * nCls * dim,
                                          cudaMemcpyHostToDevice));
        devPermutation<float, float, 2>(std::array<int64_t, 2>({nCls, dim}), std::array<int, 2>({1, 0}),
                                        devTopCentroidsRow, devTopCentroidsCol, 0);
        float *tmpPivot;
        CHECK_CUDA_RETURN_CODE(cudaMalloc(&tmpPivot, sizeof(float) * bytePerVec * 256 * subDim));
        devPivotList.resize(nCls);
        for (int c = 0; c < nCls; ++c) {
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&(devPivotList[c]), sizeof(float) * bytePerVec * 256 * subDim));
            CHECK_CUDA_RETURN_CODE(cudaMemcpy(tmpPivot, pivots[c], sizeof(float) * bytePerVec * 256 * subDim,
                                              cudaMemcpyHostToDevice));
            devPermutation<float, float, 3>(std::array<int64_t, 3>({bytePerVec, 256, subDim}),
                                            std::array<int, 3>({0, 2, 1}), tmpPivot, devPivotList[c],
                                            0); // (bytePerVec,256,subDim)-> (bytePerVec,subDim,256)
        }
        CUDA_FREE_ALL(tmpPivot);
        readBaseCodes(codeFilename);
        std::cout<<"n: "<<n<<", dim: "<<dim<<", nCls: "<<nCls<<", bytePerVec: "<<bytePerVec<<std::endl;
        std::cout<<"element of each cluster: ";
        for(auto c: groups){
            std::cout<<c.size()<<" ";
        }
        std::cout<<std::endl;
    }

    ~GpuRAPQScanner() {
        CUDA_FREE_ALL(devTopCentroidsRow, devTopCentroidsCol);
    }

    // query (nq,dim)
    void searchCpu(int K, int nq, int lookCls, const vec_t *query, vector<vector<int>> &ans) {
        constexpr auto l2 = [](const float *px, const float *py, int dim) -> float {
            float dis = 0;
            for (int d = 0; d < dim; ++d) {
                float tmp = px[d] - py[d];
                dis += tmp * tmp;
            }
            return dis;
        };
        ans.clear();
        ans.resize(nq);
#pragma omp parallel for
        for (int q = 0; q < nq; ++q) {
            vector<float> fq(dim);
            biindex::typeTransfer<float, vec_t>(fq.data(), query + q * dim, dim);
            vector<pair<float, int>> topDis;
            for (int c = 0; c < nCls; ++c) {
                topDis.emplace_back(l2(fq.data(), topCentroids.data() + c * dim, dim), c);
            }
            std::sort(topDis.begin(), topDis.end());
            if (topDis.size() > lookCls) {
                topDis.resize(lookCls);
            }
            std::priority_queue<pair<float, int>> qres;
            for (const auto t: topDis) {
                int c = t.second;
                const auto pvt = pivots[c]; // (bytePerVec, 256 , subDim)
                // 计算这个query的distbook
                vector<float> book; // (bytePerVec,256)
                book.reserve(bytePerVec * 256);
                for (int b = 0; b < bytePerVec; ++b) {
                    auto pq = fq.data() + b * subDim;
                    auto pp = pvt + b * 256 * subDim; // (256,subDim)
                    for (int i = 0; i < 256; ++i) {
                        book.emplace_back(l2(pq, pp + i * subDim, subDim));
                    }
                }
                // 遍历group中的所有的节点
                const auto &grp = groups[c];
                const auto &grpCode = groupCodes[c];
                int gs = grp.size();
                for (int i = 0; i < gs; ++i) {
                    auto pc = grpCode.data() + (size_t) i * bytePerVec;
                    float dis = 0;
                    for (int b = 0; b < bytePerVec; ++b) {
                        dis += book[b * 256 + pc[b]];
                    }
                    if (qres.size() < K || dis < qres.top().first) {
                        qres.emplace(dis, grp[i]);
                        if (qres.size() > K) {
                            qres.pop();
                        }
                    }
                }
            }
            auto &a = ans[q];
            a.clear();
            a.reserve(K);
            while (!qres.empty()) {
                a.emplace_back(qres.top().second);
                qres.pop();
            }
        }
    }

protected:
    int queryBatchSize;
    int maxK;
//    int nCls;
    int n;
//    int bytePerVec;
//    int dim;
//    int subDim;
    vector<vector<int>> groups;
//    vector<float> topCentroids;
//    vector<vector<float>> pivots; // 一共包括nCls个pivot，每个pivot尺寸为(bytePerVec,256,subDim)
    vector<vector<uint8_t>> groupCodes;
    float *devTopCentroidsRow; // (nCls,dim)
    float *devTopCentroidsCol;// (dim,nCls)
    vector<float *> devPivotList; // nCls element, each is (bytePerVec,subDim,256);

    template<typename T1>
    static void readBinary(std::ifstream &in, T1 &x) {
        in.read(reinterpret_cast<char *>(&x), sizeof(T1));
    }

//    void readPivots(const string &pivotsFilename) {
//        std::ifstream in(pivotsFilename, std::ios::binary);
//        auto read = [&in](auto &x) { readBinary(in, x); };
//        read(nCls);
//        read(bytePerVec);
//        read(subDim);
//        read(dim);
//        assert(dim == subDim * bytePerVec);
//        size_t topCentroidsOffset, pivotsOffset, topCentroidsSize, pivotsSize;
//        read(topCentroidsSize);
//        read(topCentroidsOffset);
//        read(pivotsSize);
//        read(pivotsOffset);
//        assert(topCentroidsSize == sizeof(float) * nCls * dim);
//        in.seekg(topCentroidsOffset, in.beg);
//        topCentroids.resize(nCls * dim);
//        in.read(reinterpret_cast<char *>(topCentroids.data()), topCentroidsSize);
//        auto x = in.tellg();
//        in.seekg(pivotsOffset, in.beg);
//        assert(in.tellg() >= x);
//        pivots.resize(nCls, vector<float>(bytePerVec * 256 * subDim));
//        assert(pivotsSize == sizeof(float) * nCls * bytePerVec * 256 * subDim);
//        for (int c = 0; c < nCls; ++c) {
//            in.read(reinterpret_cast<char *>(pivots[c].data()), sizeof(float) * bytePerVec * 256 * subDim);
//        }
//    }

    void readBaseCodes(const string &codeFilename) {
        groups.clear();
        groups.resize(nCls);
        groupCodes.clear();
        groupCodes.resize(nCls);
        std::ifstream in(codeFilename, std::ios::binary);
        auto read = [&in](auto &x) { readBinary(in, x); };
        size_t groupOffset, codesOffset;
        read(n);
        {
            int _bpv;
            read(_bpv);
            assert(_bpv == bytePerVec);
        }
        in.seekg(sizeof(size_t), in.cur); // 跳过groupSize
        read(groupOffset);
        read(codesOffset);
        in.seekg(groupOffset, in.beg);
        vector<int> groupSize;
        {
            int _nCls;
            read(_nCls);
            assert(_nCls == nCls);
        }
        // read group size
        for (int c = 0; c < nCls; ++c) {
            int s;
            read(s);
            groupSize.push_back(s);
        }
        assert(std::accumulate(groupSize.begin(), groupSize.end(), 0) == n);
        // read group id
        for (int c = 0; c < nCls; ++c) {
            groups[c].resize(groupSize[c]);
            in.read(reinterpret_cast<char *>(groups[c].data()), sizeof(int) * groupSize[c]);
        }
        in.seekg(codesOffset, in.beg);
        for (int c = 0; c < nCls; ++c) {
            groupCodes[c].resize((size_t) groupSize[c] * bytePerVec * sizeof(uint8_t));
            in.read(reinterpret_cast<char *>(groupCodes[c].data()),
                    (size_t) groupSize[c] * bytePerVec * sizeof(uint8_t));
        }
    }
};

#endif //BI_INDEX_SCAN_RAPQ_GPU_CUH
