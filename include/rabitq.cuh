//
// Created by xuyifei on 25-7-27.
//

#ifndef BI_INDEX_RABITQ_CUH
#define BI_INDEX_RABITQ_CUH

#include <vector>
#include <string>
#include <cuda.h>
#include <thrust/device_vector.h>
#include <thrust/transform.h>
#include <cublasLt.h>
#include "file_vector_reader.h"
#include "common_utils.h"
#include "random_utils.h"
#include "kmeans.cuh"
#include "cuda_utils.cuh"
#include "defaults.h"
#include "kernels.cuh"

using std::string, std::vector;

template<bool readCentroids, bool readAssignments, bool readGroups, bool readP, bool readCodes>
class ReadRabitQ {
public:
    ReadRabitQ(const string &filename) {
        std::ifstream in(filename, std::ios::binary);
        in.seekg(0, std::ios::beg);
        readBinary(in, nCls);
        readBinary(in, dim);
        readBinary(in, n);
        readBinary(in, bytePerVec);
        rsd = 1.0f / std::sqrt(dim);
        assert(bytePerVec == NUM_ITER(dim, 8));
        if constexpr (readAssignments) {
            topAssignments.resize(n);
            in.read((char *) topAssignments.data(), n * sizeof(int));
        } else {
            in.seekg(sizeof(int) * n, in.cur);
        }
        if constexpr (readCentroids) {
            topCentroids.resize(nCls * dim);
            in.read((char *) topCentroids.data(), sizeof(float) * nCls * dim);
        } else {
            in.seekg(sizeof(float) * nCls * dim, in.cur);
        }
        if constexpr (readGroups) {
            allIndices.resize(n);
            cls2AllOffset.resize(nCls + 1);
            int t;
            cls2AllOffset[0] = 0;
            for (int c = 0; c < nCls; ++c) {
                readBinary(in, t);
                cls2AllOffset[c + 1] = cls2AllOffset[c] + t;
            }
            assert(cls2AllOffset[nCls] == n);
            in.read(reinterpret_cast<char *>(allIndices.data()), sizeof(int) * n);
        } else {
            in.seekg(sizeof(int) * nCls + sizeof(int) * n, in.cur);
        }
        if constexpr (readP) {
            p.resize(dim * dim);
            pr.resize(dim * dim);
            in.read((char *) p.data(), sizeof(float) * dim * dim);
            for (int i = 0; i < dim; ++i) {
                for (int j = 0; j < dim; ++j) {
                    pr[i * dim + j] = p[j * dim + i];
                }
            }
        } else {
            in.seekg(sizeof(float) * dim * dim, in.cur);
        }
        if constexpr (readCodes) {
            len.resize(n);
            angle.resize(n);
            codes.resize(n * bytePerVec);
            in.read(reinterpret_cast<char *>(codes.data()), sizeof(uint8_t) * n * bytePerVec);
            in.read(reinterpret_cast<char *>(len.data()), sizeof(float) * n);
            in.read(reinterpret_cast<char *>(angle.data()), sizeof(float) * n);
        } else {
            in.seekg(sizeof(uint8_t) * n * bytePerVec + sizeof(float) * n * 2, in.cur);
        }
        assert(!in.eof());
        in.get();
        assert(in.eof());
    }


    class DistanceComputer {
    public:
        friend class ReadRabitQ<readCentroids, readAssignments, readGroups, readP, readCodes>;

    protected:
        DistanceComputer(int B, ReadRabitQ &readRabitQ) : readRabitQ(readRabitQ), q1(readRabitQ.dim),
                                                          q2(readRabitQ.dim), B(B), dim(readRabitQ.dim),
                                                          bytePerVec(readRabitQ.bytePerVec), rsd(readRabitQ.rsd),
                                                          c(-1) {
        }

    public:

        template<typename vec_t>
        void set(int _c, const vec_t *q) {
            const auto &pr = readRabitQ.pr;
            this->c = _c;
            const float *ctr = readRabitQ.topCentroids.data() + c * readRabitQ.dim;
            dqc2 = 0.0;
            // 减去聚类中心
            for (int d = 0; d < readRabitQ.dim; ++d) {
                q1[d] =  static_cast<float>(q[d])-ctr[d];
            }
            //旋转
            dqc2 = 0.0;
            for (int d1 = 0; d1 < dim; ++d1) {
                float f = 0.0;
                for (int d2 = 0; d2 < dim; ++d2) {
                    f += pr[d1 * dim + d2] * q1[d2];
                }
                q2[d1] = f;
                // 计算模长的平方
                dqc2 += f * f;
            }
            dqc = std::sqrt(dqc2);
            // 归一化
            if (dqc > FLOAT_DELTA) {
                for (int d = 0; d < dim; ++d) {
                    q2[d] /= dqc;
                }
            } else {
                dqc = dqc2 = 0.0f;
            }
            // 先不考虑量化的事情
        }

        // x 是cls内部的id
        float compute(int x) {
            assert(x >= 0);
            x += readRabitQ.cls2AllOffset[c];
            assert(x < readRabitQ.cls2AllOffset[c + 1]);
            const uint8_t *cd = readRabitQ.codes.data() + (size_t) x * bytePerVec;
            float ans = 0;
            for (int d = 0; d < dim; ++d) {
                if (cd[d / 8] & (1 << (d % 8))) {
                    ans += q2[d];
                } else {
                    ans -= q2[d];
                }
            }
            float lx = readRabitQ.len[x];
            ans = dqc2 + lx * lx - 2 * dqc * lx * ans * rsd;
            return ans;
        }

        // cluster
        [[nodiscard]] inline int getC() const {
            return c;
        }

        int bytePerVec;
        int dim;
        int B;
        int c;
        float dqc;
        float dqc2;
        float rsd;
        vector<float> q1, q2;
        ReadRabitQ<readCentroids, readAssignments, readGroups, readP, readCodes> &readRabitQ;
    };

    friend class DistanceComputer;

    template<typename=std::enable_if<readCodes && readGroups && readCentroids>>
    DistanceComputer getDistanceComputer() {
        DistanceComputer ans(32, *this);
        return std::move(ans);
    }

#ifdef DEBUG_RABITQ_CUH
    template<typename=std::enable_if<readGroups>>
        const vector<int> &getAllIndices() const {
            return allIndices;
        }
    template<typename=std::enable_if<readGroups>>
        const vector<int> &getCls2AllOffset()const  {
            return cls2AllOffset;
        }
        template<typename=std::enable_if<readCentroids>>
        const vector<float> &getTopCentroids() const {
            return topCentroids;
        }
#endif

protected:
    int nCls;
    int dim;
    int n;
    int bytePerVec;
    float rsd; // 1/sqrt(dim)
    vector<float> topCentroids; // 行布局 (nCls, dim)
    vector<int> topAssignments; // 每个vector属于哪个top聚类
    vector<int> allIndices;
    vector<int> cls2AllOffset;
    vector<float> p;
    vector<float> pr;
    vector<float> len;
    vector<float> angle;
    vector<uint8_t> codes;

    template<typename Tx>
    static void readBinary(std::ifstream &in, Tx &x) {
        in.read((char *) &x, sizeof(Tx));
    }
};

template<typename T>
class BuildRabitQ {
public:
    BuildRabitQ(int nCls, int samplePerCls, int iter, FileVectorReader<T> &reader) : nCls(nCls), dim(reader.getDim()),
                                                                                     reader(reader), n(reader.getN()) {
        topCentroids.resize(nCls * dim);
        topAssignments.resize(n);
        topGroups.resize(nCls);
        CHECK_CUDA_RETURN_CODE(cudaStreamCreate(&stream));
        CHECK_CUBLAS_STATUS(cublasLtCreate(&ltHandle));
        buildTopCls(samplePerCls, iter);
        bytePerVec = NUM_ITER(dim, 8);
    }

    void save(const string &filename) {
        std::ofstream out(filename, std::ios::binary);
        writeBinary(out, nCls);
        writeBinary(out, dim);
        writeBinary(out, n);
        writeBinary(out, bytePerVec);
        out.write((const char *) topAssignments.data(), n * sizeof(int));
        out.write((const char *) topCentroids.data(), sizeof(float) * nCls * dim);
        for (int c = 0; c < nCls; ++c) {
            writeBinary(out, (int) topGroups[c].size());
        }
        for (int c = 0; c < nCls; ++c) {
            out.write((const char *) topGroups[c].data(), topGroups[c].size() * sizeof(int));
        }
        // 下面开始编码
        // 首先生成随机单位正交阵，这里全局共享一个单位正交阵
        vector<float> p; // 行优先布局
        vector<float> pr; // p的逆，也就是p的转置，行优先布局
        p.resize(dim * dim);
        pr.resize(dim * dim);
        {
            auto _p = std::move(RandomUtils::generateRandomOrthogonalMatrix(dim));
            for (int i = 0; i < dim; ++i) {
                for (int j = 0; j < dim; ++j) {
                    pr[j * dim + i] = p[i * dim + j] = _p[i][j];
                }
            }
        }
        // write P
        out.write((const char *) p.data(), sizeof(float) * dim * dim);
        vector<float> len(n); // ||x||^2
        vector<float> angle(n); // cos(code,vec)
        auto ctx = reader.registerThread();
        constexpr int blockSize = 100;
        vector<float> vr; //旋转后的向量 vr = pr * (v-ctr)
        vr.resize(dim);
        for (int c = 0, offset = 0; c < nCls; offset += topGroups[c++].size()) {
            int m = topGroups[c].size();
            assert(m < std::numeric_limits<int>::max() / dim);
            const float *ctr = topCentroids.data() + c * dim;
            vector<float> fvecs;
            fvecs.resize(m * dim);
            vector<uint8_t> codes; // one bit 编码
            codes.resize(m * bytePerVec, 0);
            vector<T> bVecs;
            bVecs.resize(blockSize * dim);
            FOREACH_BLOCK(start, end, m, blockSize) {
                reader.readVectors(ctx, end - start, (const uint32_t *) topGroups[c].data() + start, bVecs.data());
                biindex::typeTransfer<float, T>(fvecs.data() + start * dim, bVecs.data(), (end - start) * dim);
            }
            const float tmp = 1.0 / std::sqrt((float) dim);
#pragma omp parallel for
            for (int i = 0; i < m; ++i) {
                auto v = fvecs.data() + i * dim;
                for (int d = 0; d < dim; ++d) { // 减去中心
                    v[d] = v[d] - ctr[d];
                }
                float sum = 0; // ||x-code|| ^2
                auto cd = codes.data() + i * bytePerVec;
                float a = 0.0; // cos(code,pr(x-c) )
                // 下面开始旋转， pr * v
                for (int d1 = 0; d1 < dim; ++d1) {
                    float t1 = 0;
                    for (int d2 = 0; d2 < dim; ++d2) {
                        t1 += pr[d1 * dim + d2] * v[d2];
                    }
                    vr[d1] = t1;
                    sum += t1 * t1;
                    a += std::abs(t1);
                    if (t1 >= 0) {
                        cd[d1 / 8] |= 1 << (d1 % 8);
                    }
                }
                assert(sum >= 0);
                sum = std::sqrt(sum);
                assert(a>=sum);
                len[offset + i] = sum;
                angle[offset + i] = (sum > FLOAT_DELTA) ? (a / sum * tmp) : 1.0f;
            }
            out.write((const char *) codes.data(), m * bytePerVec);
        }
        reader.deregisterThread();
        out.write((const char *) len.data(), sizeof(float) * n);
        out.write((const char *) angle.data(), sizeof(float) * n);
    }

    ~BuildRabitQ() {
        CHECK_CUDA_RETURN_CODE(cudaStreamDestroy(stream));
        CHECK_CUBLAS_STATUS(cublasLtDestroy(ltHandle));
    }

    struct DevToFloatFunc {
        __device__ float operator()(T x) const {
            return static_cast<float>(x);
        }
    };

protected:
    int nCls;
    int dim;
    int n;
    int bytePerVec;
    FileVectorReader<T> &reader;
    cublasLtHandle_t ltHandle;
    cudaStream_t stream;
    vector<float> topCentroids; // 行布局 (nCls, dim)
    vector<int> topAssignments; // 每个vector属于哪个top聚类
    vector<vector<int>> topGroups; // 每个top聚类的所有vector的索引

    void buildTopCls(int samplePerCls, int iter) {
        size_t nSample = (size_t) nCls * samplePerCls * 256;
        nSample = std::min(nSample, (size_t) n);
        nSample = std::min(nSample, Kmeans::estimateNSample(dim, nCls));
        {
            constexpr size_t blockSize = 1000;
            vector<uint32_t> indices(nSample);
            RandomUtils::sampleInteger(indices, n, nSample);
            std::sort(indices.begin(), indices.end());
            vector<T> originData(blockSize * dim);
            vector<float> kmeansData(nSample * dim);
            int readerCtx = reader.registerThread();
            FOREACH_BLOCK(start, end, nSample, blockSize) {
                reader.readVectors(readerCtx, end - start, indices.data() + start, originData.data());
                biindex::typeTransfer<float, T>(kmeansData.data() + (size_t) start * dim, originData.data(),
                                                (end - start) * dim);
            }
            reader.deregisterThread();
            Kmeans kmeans(nSample, dim, nCls, kmeansData.data(), ltHandle, stream);
            kmeans.iterate(iter);
            CUDA_SYNC_STREAM(stream);
            kmeans.getCentroids(topCentroids.data());
        }
        {// 下一步是把n个点assign到所有的top聚类中
            float *devCentroidsRow; // (nCls,dim)
            float *devCentroidsCol; // (dim,nCls)
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCentroidsRow, nCls * dim * sizeof(float)));
            CHECK_CUDA_RETURN_CODE(cudaMalloc(&devCentroidsCol, dim * nCls * sizeof(float)));
            CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(devCentroidsRow, topCentroids.data(), nCls * dim * sizeof(float),
                                                   cudaMemcpyHostToDevice, stream));
            devTranspose(nCls, dim, devCentroidsRow, devCentroidsCol, ltHandle, stream);
            constexpr int blockSize = 100000;
            std::ifstream in(reader.getFilename(), std::ios::binary);
            in.seekg(8, in.beg);
            vector<T> originBlock(blockSize * dim);
            thrust::device_vector<T> tdBlock(blockSize * dim);
            thrust::device_vector<float> tdFBlock(blockSize * dim);
            thrust::device_vector<int> tdAssign(n);
            FOREACH_BLOCK(start, end, n, blockSize) {
                int bs = end - start;
                in.read((char *) originBlock.data(), sizeof(T) * bs * dim);
                CHECK_CUDA_RETURN_CODE(cudaMemcpyAsync(thrust::raw_pointer_cast(tdBlock.data()), originBlock.data(),
                                                       sizeof(T) * bs * dim, cudaMemcpyHostToDevice,
                                                       stream));
                thrust::transform(thrust::cuda::par.on(stream), tdBlock.begin(), tdBlock.end(),
                                  tdFBlock.begin(),
                                  DevToFloatFunc());
                kernel_ns::distance_computing::getNearest<<<bs, dim3(32,2), dim *
                                                                    sizeof(float), stream>>>(dim, nCls, thrust::raw_pointer_cast(
                        tdFBlock.data()), devCentroidsCol, thrust::raw_pointer_cast(tdAssign.data()) + start, nullptr);
            }
            topAssignments.resize(n);
            CHECK_CUDA_RETURN_CODE(
                    cudaMemcpyAsync(topAssignments.data(), thrust::raw_pointer_cast(tdAssign.data()), sizeof(int) * n,
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_SYNC_STREAM(stream);
            CHECK_CUDA_LAST_ERROR();
            CUDA_FREE_ALL(devCentroidsRow, devCentroidsCol);
        }
        for (int i = 0; i < n; ++i) {
            auto c = topAssignments[i];
            topGroups[c].push_back(i);
        }
        for (auto &g: topGroups) {
            std::sort(g.begin(), g.end());
        }
        assert(std::accumulate(topGroups.begin(), topGroups.end(), 0, [](int sum, auto &x) {
            return sum + x.size();
        }) == n);
    }


    template<typename Tx>
    static inline void writeBinary(std::ofstream &out, const Tx &val) {
        out.write(reinterpret_cast<const char *>(&val), sizeof(Tx));
    }
};

#endif //BI_INDEX_RABITQ_CUH
