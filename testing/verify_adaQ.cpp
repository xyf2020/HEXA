//
// Created by xuyifei on 25-8-3.
//
#include <iostream>
#include <fstream>
#include <algorithm>
#include <string>
#include <vector>
#include <cinttypes>
#include "common_utils.h"
#include "evaluator.h"

using std::string, std::vector;

constexpr bool X_COE = true;
constexpr bool Q_COE = true;

// 返回的是误差，越小越好
float getScore(int dim, const float *x, float vmin, float vmax, int B) {
    float dta = (vmax - vmin) / ((1 << B) - 1);
    float err = 0.0;
    for (int d = 0; d < dim; ++d) {
        float t1 = x[d] - vmin;
        float t2 = std::round(t1 / dta) * dta - t1;
        err += t2 * t2;
    }
    return err;
}

// vmin,vmax
std::pair<float, float> getBestQuant(int dim, const float *x, int B) {
    constexpr int M = 3;
    auto t = std::minmax_element(x, x + dim);
    float vmin = *(t.first);
    float vmax = *(t.second);
    if (vmin == vmax) {
        return std::make_pair(vmin, vmax);
    }
    assert(vmin < vmax);
    int besti = -1;
    int bestj = -1;
    float bestErr = std::numeric_limits<float>::max();
    for (int i = 0; i <= M; ++i) {
        for (int j = 0; j <= M; ++j) {
            float ng = (1 << B) - 1;
            ng += (float) i / M + (float) j / M;
            float dta = (vmax - vmin) / ng;
            float amin = vmin + dta * (float) i / M;
            float amax = vmax - dta * (float) j / M;
            float err = getScore(dim, x, amin, amax, B);
            if (err < bestErr) {
                bestErr = err;
                besti = i;
                bestj = j;
            }
        }
    }
    assert(besti != -1 && bestj != -1);
    float ng = (1 << B) - 1;
    ng += (float) besti / M + (float) bestj / M;
    float dta = (vmax - vmin) / ng;
    return std::make_pair(
            vmin + dta * (float) besti / M,
            vmax - dta * (float) bestj / M
    );
}

int main() {
    string dataname = "/home/xuyifei/ann_data/gist1m/gist1m_base.fbin";
    string queryname = "/home/xuyifei/ann_data/gist1m/gist1m_query.fbin";
    string gtname = "/home/xuyifei/ann_data/gist1m/gist1m_groundtruth.bin";
    int dim;
    int n;
    std::ifstream in(dataname, std::ios::binary);
    in.read((char *) &n, 4);
    in.read((char *) &dim, 4);
    vector<float> data((size_t) n * dim);
    in.read((char *) data.data(), sizeof(float) * n * dim);
    std::cout << "n: " << n << "dim: " << dim << std::endl;
    vector<float> Ax(n); // ||x||^2
    vector<float> Bx(n); // 2\Delta_x * 一个系数
    vector<float> Cx(n); // 2min(x)
    vector<float> Dx(n); // 2E_x^T 1 \Delta_x = \sum(x_i-min(x))
    const int B = 3;
    vector<uint8_t> codes((size_t) dim * n);
    {
        Timer _timer;
        Timer::ScopedTimer timer("encode", _timer);
#pragma omp parallel for
        for (int i = 0; i < n; ++i) {
            vector<float> epsl(dim);
            const float *x = data.data() + (size_t) i * dim;
            auto *code = codes.data() + (size_t) i * dim;
            float s = 0;
            for (int d = 0; d < dim; ++d) {
                s += x[d] * x[d];
            }
            Ax[i] = s;
            auto t = std::minmax_element(x, x + dim);
            float vmin = *(t.first);
            float vmax = *(t.second);
            float dta = (vmax - vmin) / ((float) (1 << B) - 0.5);
            vmin += dta / 4;
            vmax -= dta / 4;
//            auto t = getBestQuant(dim, x, B);
//            float vmin = t.first;
//            float vmax = t.second;
//            float dta = (vmax - vmin) / ((1 << B) - 1);
            assert(vmin <= vmax);
            Cx[i] = 2 * vmin;
            Bx[i] = 2 * dta;
            float se = 0.0f;
            for (int d = 0; d < dim; ++d) {
                float fc = x[d] - vmin;
                se += fc;
                fc = fc / dta;
                int c = std::round(fc);
                c = std::min(c, (1 << B) - 1);
                c = std::max(c, 0);
                code[d] = c;
                epsl[d] = fc - (float) c;
            }
            if constexpr (X_COE) {
                float num = 0, den = 0;
                float e = 0;
                float f = 0;
                for (int d = 0; d < dim; ++d) {
                    e += epsl[d];
                    f += code[d];
                }
                for (int d = 0; d < dim; ++d) {
                    den += code[d] * f;
                    num += code[d] * e;
                }
                Bx[i] *= (1 + num / den);
            }
//        assert(code[t.first - x] == 0);
//        if (vmax > vmin) {
//            assert(code[t.second - x] == (1 << B) - 1);
//        }
            Dx[i] = 2 * se;
        }
        std::cout << "encode done" << std::endl;
    }
    std::ifstream qin(queryname, std::ios::binary);
    int nq;
    qin.read((char *) &nq, 4);
    qin.seekg(4, qin.cur);
    vector<float> query(nq * dim);
    qin.read((char *) query.data(), sizeof(float) * nq * dim);
    RecallEvaluator evaluator(gtname);
    std::cout << "nq: " << nq << std::endl;


    const int lookVec = 100;
    const int Bq = 4;
    vector<vector<int>> pred(nq);
#pragma omp parallel for
    for (int iq = 0; iq < nq; ++iq) {
        const auto *q = query.data() + iq * dim;
        auto t = std::minmax_element(q, q + dim);
        float qmin = *(t.first);
        float qmax = *(t.second);
        float dtaq = (qmax - qmin) / ((float) (1 << Bq) - 0.5);
        qmin += dtaq / 4;
        qmax -= dtaq / 4;
        vector<uint8_t> qc(dim);
        float qs = 0;
        vector<float> epsl(dim);
        for (int d = 0; d < dim; ++d) {
            float fc = (q[d] - qmin) / dtaq;
            int c = std::round(fc);
            c = std::max(c, 0);
            c = std::min(c, (1 << Bq) - 1);
            qc[d] = c;
            qs += q[d];
            epsl[d] = fc - (float) c;
        }
        if constexpr (Q_COE) {
            float num = 0;
            float den = 0;
            float e = 0, f = 0;
            for (int d = 0; d < dim; ++d) {
                e += epsl[d];
                f += qc[d];
            }
            for (int d = 0; d < dim; ++d) {
                num += qc[d] * e;
                den += qc[d] * f;
            }
            dtaq *= (1.0 + num / den);
        }
        std::priority_queue<std::pair<float, int>> res;
        for (int i = 0; i < n; ++i) {
            float dist = Ax[i];
            dist -= Cx[i] * qs + Dx[i] * qmin;
            int is = 0;
            const auto *xc = codes.data() + (size_t) i * dim;
            for (int d = 0; d < dim; ++d) {
                is += xc[d] * qc[d];
            }
            dist -= Bx[i] * dtaq * (float) is;
            auto e = std::make_pair(dist, i);
            PRIORITY_QUEUE_MAINTAIN_TOP_K(res, e, lookVec);
        }
        PRIORITY_QUEUE_TRAVERSE_AND_DELETE(res, e, {
            pred[iq].emplace_back(e.second);
        });
    }
    std::cout << "Bx: " << B << " Bq:" << Bq << std::endl;
    evaluator.evaluate(100, pred);
    for (auto &x: pred) {
        x.clear();
    }
#pragma omp parallel for
    for (int iq = 0; iq < nq; ++iq) {
        const auto *q = query.data() + iq * dim;
        float sq = 0;
        for (int d = 0; d < dim; ++d) {
            sq += q[d];
        }
        std::priority_queue<std::pair<float, int>> res;
        for (int i = 0; i < n; ++i) {
            float dist = Ax[i] - Cx[i] * sq;
            float t = 0;
            const auto *xc = codes.data() + (size_t) i * dim;
            for (int d = 0; d < dim; ++d) {
                t += xc[d] * q[d];
            }
            dist -= t * Bx[i];
            auto e = std::make_pair(dist, i);
            PRIORITY_QUEUE_MAINTAIN_TOP_K(res, e, lookVec);
        }
        PRIORITY_QUEUE_TRAVERSE_AND_DELETE(res, e, {
            pred[iq].emplace_back(e.second);
        });
    }
    std::cout << "Bx: " << B << " Bq: float" << std::endl;
    evaluator.evaluate(100, pred);
    return 0;
}