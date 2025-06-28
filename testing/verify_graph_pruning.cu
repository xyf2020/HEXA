//
// Created by xuyifei on 25-6-25.
//
#include <iostream>
#include <vector>
#include <omp.h>
#include <string>
#include <unordered_map>
#include "graph_builder.cuh"
#include "evaluator.h"
#include "graph_searcher.h"
#include "random_utils.h"
#include "gpu_distance_utils.cuh"

using std::string, std::vector;

void eval(int n, int m, const vector<int> &adj, const float *data) {
    string queryFilename = "/home/xuyifei/ann_data/sift1m/sift1m_query.fbin";
    string gtFilename = "/home/xuyifei/ann_data/sift1m/sift1m_groundtruth.ibin";
    int dim;
    int nq;
    vector<float> queryVecs;
    {
        std::ifstream queryIn(queryFilename, std::ios::binary);
        queryIn.read((char *) &nq, 4);
        queryIn.read((char *) &dim, 4);
        queryVecs.resize(nq * dim);
        queryIn.read((char *) queryVecs.data(), (size_t) nq * dim * sizeof(float));
    }
    std::function<float(const float *, const float *, int)> l2 = [](const float *px, const float *py,
                                                                    int dim) -> float {
        float res = 0;
        for (int i = 0; i < dim; ++i) {
            float t = px[i] - py[i];
            res += t * t;
        }
        return res;
    };
    VisitedTablePoolNUM visitedTablePoolNum(omp_get_max_threads(), n);
    vector<vector<int>> ans(nq);
#pragma omp parallel for proc_bind(spread)
    for (int iq = 0; iq < nq; ++iq) {
        auto visitedTable=visitedTablePoolNum.getWrapperNoWait();
        std::priority_queue<pair<float, int>> res;
        GraphSearcher::beamSearch<float, float, std::function<float(const float *, const float *, int)>>(200, 100, m, n,
                                                                                                         dim, nullptr,
                                                                                                         adj, res,
                                                                                                         visitedTable,
                                                                                                         queryVecs.data() +
                                                                                                         iq * dim,
                                                                                                         data, l2);
        auto &a = ans[iq];
        a.reserve(res.size());
        PRIORITY_QUEUE_TRAVERSE_AND_DELETE(res, ele, { a.emplace_back(ele.second); });
    }
    RecallEvaluator evaluator(gtFilename);
    evaluator.evaluate(100, ans);
}

void
randomPruning(float pruneRatio, int n, int m, const vector<int> &adj, const vector<int> &outDegree, const float *data,
              vector<int> &adjPruned, vector<int> &outDegreePruned) {
#pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        int t = 0;
        const auto p = adj.data() + (size_t) i * m;
        auto pp = adjPruned.data() + (size_t) i * m;
        for (int j = 0; j < outDegree[i]; ++j) {
            if (RandomUtils::nextFloat(0, 1) >= pruneRatio) {
                pp[t++] = p[j];
            }
        }
        outDegreePruned[i] = t;
        for (; t < m; ++t) {
            pp[t] = -1;
        }
    }
}

void
inDegreePruning(int n, int m, const vector<int> &adj, const vector<int> &outDegree,
                const vector<pair<float, int>> &forwardEdge, const vector<vector<pair<float, int>>> &reverseEdge,
                const float *data, vector<int> &adjPruned, vector<int> &outDegreePruned) {
    vector<std::unordered_map<int, float>> newForwardEdges(n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < outDegree[i]; ++j) {
            newForwardEdges[i][forwardEdge[i * m + j].second] = forwardEdge[i * m + j].first;
        }
    }
    vector<std::mutex> mutexes(n);
    for (int i = 0; i < n; ++i) {
        if (reverseEdge[i].size() > m) {
            std::unordered_map<int, float> newReverse; // id:distance
            newReverse[reverseEdge[i][0].second] = reverseEdge[i][0].first;
            for (int j = 1; j < reverseEdge[i].size(); ++j) {
                auto [d, v] = reverseEdge[i][j];
                bool pruneFlag = false;
                for (auto it1: newForwardEdges[v]) {
                    if (it1.second >= d) { continue; }
                    auto it2 = newReverse.find(it1.first);
                    if (it2 != newReverse.end()) {
                        std::cout << ".";
                        if (it2->second < d) {
                            pruneFlag = true;
                            break;
                        }
                    }
                }
                if (!pruneFlag) {
                    newReverse[v] = d;
                } else {
                    newForwardEdges[v].erase(i);
                }
            }
        }
    }
    std::fill(adjPruned.begin(), adjPruned.end(), -1);
    for (int i = 0; i < n; ++i) {
        const auto &newForward = newForwardEdges[i];
        outDegreePruned[i] = newForward.size();
        int j = 0;
        for (auto it: newForward) {
            adjPruned[i * m + j++] = it.first;
        }
    }
}

void
inDegreePruning2(float pruneRatio, int n, int m, const vector<int> &adj, const vector<int> &outDegree,
                 const vector<pair<float, int>> &forwardEdge, const vector<vector<pair<float, int>>> &reverseEdge,
                 const float *data, vector<int> &adjPruned, vector<int> &outDegreePruned) {
    const int startPruningPos = m / 4;
    vector<int> inDegree(n);
    std::fill(adjPruned.begin(), adjPruned.end(), -1);
    for (int i = 0; i < n; ++i) {
        inDegree[i] = reverseEdge[i].size();
    }
    for (int i = 0; i < n; ++i) {
        vector<pair<float, int>> save;
        vector<pair<float, int>> discard;
        save.assign(forwardEdge.data() + (size_t) i * m,
                    forwardEdge.data() + (size_t) i * m + std::min(startPruningPos, outDegree[i]));
        for (int j = std::min(startPruningPos, outDegree[i]); j < outDegree[i]; ++j) {
            const auto &[d, v] = forwardEdge[i * m + j];
            if (inDegree[v] <= m) {
                save.emplace_back(d, v);
            } else if (RandomUtils::nextInt(0, inDegree[v]) > m && RandomUtils::nextFloat(0, 1) < pruneRatio) {
                discard.emplace_back(d, v);
            } else {
                save.emplace_back(d, v);
            }
        }
        for (auto x: discard) {
            inDegree[x.second]--;
        }
        int j = 0;
        for (; j < save.size(); ++j) {
            adjPruned[i * m + j] = save[j].second;
        }
        for (const auto &[d, v]: reverseEdge[i]) {
            if (j == m) { break; }
            if (inDegree[v] < m / 8) {
                auto it = std::find(adjPruned.data() + i * m,
                                    adjPruned.data() + i * m + j,
                                    v);
                if (it == adjPruned.data() + i * m + j && RandomUtils::nextFloat(0, 1) > pruneRatio &&
                    RandomUtils::nextInt(0, m) > inDegree[v]) {
                    adjPruned[i * m + j++] = v;
                    inDegree[v]++;
                }
            }
        }
        outDegreePruned[i] = j;
    }

}

int main() {
    int m = 32, efConstruction = 100;
    string baseFilename = "/home/xuyifei/ann_data/sift1m/base.fbin";
    string tmpFilename = "/home/xuyifei/projects/bi_index/test_data/tmp_graph_sift1m.bin";
    int dim, n;
    FileVectorReader<float> reader(baseFilename);
    dim = reader.getDim();
    n = reader.getN();
    vector<float> data((size_t) n * dim);
    {
        std::ifstream in(baseFilename, std::ios::binary);
        in.seekg(8, in.beg);
        in.read((char *) data.data(), (size_t) n * dim * sizeof(float));
        assert(in.gcount() == (size_t) n * dim * sizeof(float));
    }
    vector<int> value;
    vector<uint32_t> offset;
    offset.reserve(n + 1);
    if (!std::filesystem::exists(tmpFilename)) {
        vector<int> indices(n);
        std::iota(indices.begin(), indices.end(), 0);
        std::cout << "start build graph" << std::endl;
        {
            SingleGraphBuilder<float, float, DistanceType::l2> builder(m, efConstruction, indices, reader, tmpFilename,
                                                                       32);
            std::cout << "build graph done" << std::endl;
            auto &adj = builder.getAdj();
            value.reserve((size_t) n * m / 2);
            for (int i = 0; i < n; ++i) {
                offset.emplace_back(value.size());
                for (int j = 0; j < m; ++j) {
                    auto x = adj[i * m + j];
                    if (x < 0) {
                        break;
                    }
                    value.emplace_back(x);
                }
            }
            offset.emplace_back(value.size());
            if (std::filesystem::exists(tmpFilename)) {
                std::filesystem::remove(tmpFilename);
            }
        }
        {
            std::ofstream out(tmpFilename, std::ios::binary);
            out.write((char *) offset.data(), sizeof(uint32_t) * (n + 1));
            out.write((char *) value.data(), sizeof(int) * value.size());
        }
    } else {
        std::ifstream in(tmpFilename, std::ios::binary);
        offset.resize(n + 1);
        in.read((char *) offset.data(), sizeof(uint32_t) * (n + 1));
        assert(in.gcount() == sizeof(uint32_t) * (n + 1));
        value.resize(offset.back());
        in.read((char *) value.data(), sizeof(int) * value.size());
        assert(in.gcount() == sizeof(int) * value.size());
    }

    std::cout << "#edges: " << value.size() << std::endl;
    std::cout << "total size: " << value.size() * sizeof(int) + offset.size() * sizeof(uint32_t) << std::endl;

    vector<int> adj((size_t) n * m, -1);
    vector<int> outDegree(n, 0);
    vector<int> inDegree(n, 0);
#pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        memcpy(adj.data() + (size_t) i * m, value.data() + offset[i], sizeof(int) * (offset[i + 1] - offset[i]));
        outDegree[i] = offset[i + 1] - offset[i];
    }
#pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < outDegree[i]; ++j) {
            int t = adj[i * m + j];
#pragma omp atomic
            inDegree[t]++;
        }
    }
//    distributionAnalysis_ns::uniform(n, inDegree.data(), m * 10);
//    std::cout << "#indegree>=3*m: " << std::count_if(inDegree.begin(), inDegree.end(), [&](int x) { return x >= 3 * m; });
    std::cout << std::endl << "=========original result=============" << std::endl;
    eval(n, m, adj, data.data());

    // 尝试全图随机裁剪边，
    for (auto pruneRatio: {0.025f, 0.05f, 0.075f, 0.1f, 0.15f}) {
        vector<int> adjPruned((size_t) n * m);
        vector<int> outDegreePruned(n, 0);
        randomPruning(pruneRatio, n, m, adj, outDegree, data.data(), adjPruned, outDegreePruned);
        size_t nEdge = 0;
#pragma omp parallel for reduction(+:nEdge)
        for (int i = 0; i < n; ++i) {
            nEdge += outDegreePruned[i];
        }
        std::cout << std::endl << "====random pruning, pruning ratio: " << 1 - (double) nEdge / value.size() << "====="
                  << std::endl;
        eval(n, m, adjPruned, data.data());
    }

    vector<pair<float, int>> forwardEdge((size_t) n * m);
    vector<vector<pair<float, int>>> reverseEdge(n);
    gpu_distance_utils::makeDistForAdjacency<float, float, DistanceType::l2>(n, m, dim, adj.data(), data.data(),
                                                                             forwardEdge.data(), 0);
#pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        reverseEdge[i].reserve(inDegree[i]);
    }
    {
        vector<std::mutex> mutexes(n);
#pragma omp parallel for
        for (int i = 0; i < n; ++i) {
            std::sort(forwardEdge.data() + (size_t) i * m, forwardEdge.data() + (size_t) i * m + outDegree[i]);
            for (int j = 0; j < outDegree[i]; ++j) {
                int t = forwardEdge[i * m + j].second;
                std::lock_guard<std::mutex> lock(mutexes[t]);
                reverseEdge[t].emplace_back(forwardEdge[i * m + j]);
            }
        }
    }
#pragma omp parallel for
    for (int i = 0; i < n; ++i) {
        std::sort(reverseEdge[i].begin(), reverseEdge[i].end());
    }
    for (auto pruneRatio: {0.25, 0.5, 0.75, 1.0}) {
        vector<int> adjPruned((size_t) n * m);
        vector<int> outDegreePruned(n, 0);
        inDegreePruning2(pruneRatio, n, m, adj, outDegree, forwardEdge, reverseEdge, data.data(), adjPruned,
                         outDegreePruned);
        size_t nEdge = 0;
#pragma omp parallel for reduction(+:nEdge)
        for (int i = 0; i < n; ++i) {
            nEdge += outDegreePruned[i];
        }
        std::cout << std::endl << "====inDegree pruning 2, pruning ratio: " << 1 - (double) nEdge / value.size()
                  << "====="
                  << std::endl;
        eval(n, m, adjPruned, data.data());
//        distributionAnalysis_ns::uniform(n,outDegreePruned.data(),m);
    }

    return 0;
}