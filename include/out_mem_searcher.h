//
// Created by xuyifei on 25-6-15.
//

#ifndef BI_INDEX_OUT_MEM_SEARCHER_H
#define BI_INDEX_OUT_MEM_SEARCHER_H

#include <queue>
#include <omp.h>
#include <string>
#include <map>
#include <atomic>
#include <unordered_map>
#include "evaluator.h"
#include "file_vector_reader.h"
#include "distance_utils.h"
#include "graph_searcher.h"
#include "reader.h"

using std::string, std::vector, std::unordered_map;
using reader_ns::CompressedClsGraphReader, reader_ns::RPQPivotReader, reader_ns::PostListReader, std::priority_queue, distance_utils::QueryDistanceComputer;

template<typename vec_t, typename res_t, DistanceType distType>
class OutMemSearcher
        : protected PhysicalMemoryMonitor,
          public GraphSearcher,
          protected CompressedClsGraphReader,
          protected RPQPivotReader,
          protected PostListReader,
          protected QueryDistanceComputer<vec_t, res_t, distType> {
    using Unit = pair<float, int>;
public:
    OutMemSearcher(int gb, int queryBatchSize, const string &pivotFilename, const string &codesFilename,
                   const string &graphFilename, FileVectorReader<vec_t> &reader
    ) : PhysicalMemoryMonitor(gb * 1024), reader(reader), CompressedClsGraphReader(graphFilename), qbs(queryBatchSize),
        RPQPivotReader(pivotFilename), PostListReader(codesFilename), memConstraint(gb * 1024),
        visitedTablePool(omp_get_max_threads(), std::max(maxClsSize, nPostList) + 1), pqResPerQuery(queryBatchSize),
        largeHeapsPerThread(omp_get_max_threads()), mtxPqResPerQuery(queryBatchSize), distBooks(queryBatchSize),
        freeDistBookPool(queryBatchSize * 4, RPQPivotReader::bytePerVec), localPostTasks(omp_get_max_threads()),clsTasks(RPQPivotReader::nCls,ClsTask(queryBatchSize)){
        if constexpr (!std::is_same_v<vec_t, float>) {
            fQueries = (float *) std::aligned_alloc(std::min(SSD_BLOCK_SIZE, (dim & (-dim))),
                                                    sizeof(float) * dim * qbs);
        }
        int r = PhysicalMemoryMonitor::checkRemainingMem();
        std::cout << "remaining mem after loading data: " << r << "mb" << std::endl;
        CompressedClsGraphReader::prepareForEstimate(std::min(nCls, 30));
#ifdef OUT_MEM_SEARCH_H_DEBUG
        std::cout << "graph load time: " << std::endl;
        for (int c = 0; c < nCls; ++c) {
            size_t s = CompressedClsGraphReader::getLoadSize(c);
            std::cout << "graph " << c << ", graphSize: " << s / 1024 / 1024 << "MB, time: "
                      << CompressedClsGraphReader::estLoadTime[c] << "ms" << std::endl;
        }
#endif
        r = PhysicalMemoryMonitor::checkRemainingMem();
        std::cout << "remaining mem after estimating graph loading speed: " << r << "mb" << std::endl;
        clsWeights.reserve(nCls);
        clsQuery.reserve(nCls);
        for (int c = 0; c < nCls; ++c) {
            clsWeights.emplace_back(std::make_unique<std::atomic<int64_t>>(0));
            clsQuery.emplace_back(vector<int>(), std::make_unique<std::mutex>());
        }
        for (auto x: localPostTasks) {
            x.reserve(std::max((int)x.capacity(), (qbs * 4 / omp_get_max_threads())));
        }
        // 测速
        getGraphSearchVelocity(16, qbs / 2);
        getPQScanVelocity(qbs / 2);
        r = PhysicalMemoryMonitor::checkRemainingMem();
        std::cout << "remaining mem after create visited tables: " << r << "mb" << std::endl;
    }

    ~OutMemSearcher() {
        if constexpr (!std::is_same_v<vec_t, float>) {
            std::free(fQueries);
        }
    }

    void search(int nq, const vec_t *queries, int K, int lookVec, int lookPst, int pstEfSearch, int vecEfSearch,
                vector<priority_queue<pair<res_t, int>>> &result) {
#ifdef OUT_MEM_SEARCH_H_DEBUG
        for (auto &a: result) {
            assert(a.empty());
        }
        assert(nq <= qbs);
        assert(K <= n);
        assert(lookVec >= K);
#endif
        std::for_each(clsWeights.begin(), clsWeights.end(), [](auto &a) { a->store(0); });
        std::for_each(clsQuery.begin(), clsQuery.end(), [](auto &x) {
            x.first.clear();
        });
#pragma omp parallel for schedule(dynamic, 1) proc_bind(spread)
        for (int iq = 0; iq < nq; ++iq) {
            int tid = omp_get_thread_num();
            auto q = queries + dim * iq;
            const float *fq;
            if constexpr (!std::is_same_v<vec_t, float>) {
                biindex::typeTransfer<float, vec_t>(fQueries + dim * iq, q, dim);
                fq = fQueries + dim * iq;
            } else {
                fq = q;
            }
            auto visitedTable = visitedTablePool.getWrapperNoWait();
            visitedTable.reset();
            auto _wrapper1 = largeHeapsPerThread.getWrapperNoWait();
            // 搜索最近的postlist
            std::function<float(const float *, const float *,
                                int)> distFunc = QueryDistanceComputer<float, float, DistanceType::l2>::l2;
            auto &pstCentRes = *_wrapper1.get();
            vector<pair<float, int>> en(std::min(nCls, pstEfSearch)); // graph 搜索的entry points
            for (int i = 0; i < en.size(); ++i) {
                en[i] = {distFunc(fq, postListCentroids + (size_t) dim * postGraphEntries[i], dim),
                         postGraphEntries[i]};
            }
            beamSearch<float, float, std::function<float(const float *, const float *, int)>>(pstEfSearch, lookPst,
                                                                                              PostListReader::m,
                                                                                              nPostList, dim,
                                                                                              &en,
                                                                                              PostListReader::postGraphAdj,
                                                                                              pstCentRes,
                                                                                              visitedTable,
                                                                                              fq,
                                                                                              postListCentroids,
                                                                                              distFunc);
            assert(pstCentRes.size() == lookPst);
            // 遍历搜索结果，映射到cls. 按照postlist id升序排列
            vector<Unit> arr1;
            arr1.reserve(lookPst);
            PRIORITY_QUEUE_TRAVERSE_AND_DELETE(pstCentRes, e, {
                arr1.emplace_back(e);
            });
            std::sort(arr1.begin(), arr1.end(), [](const auto &a, const auto &b) -> bool {
                return a.second < b.second;
            });
            {
                bool flag = true; // globalPostTask是否还有空余空间供插入
                auto &pstTasks = localPostTasks[tid];
                auto assignTaskFunc = [&](PostListTask &&task) {
                    if (task.nCodeOfBackFinished > 2000) { //  todo 简单的指标 之后可以修改
                        clsTasks[task.cls].push(std::move(task));
                    } else {
                        if (flag) {
                            flag = globalPostTasks.push(std::move(task));
                        }
                        if (!flag) {
                            pstTasks.emplace_back(std::move(task));
                        }
                    }
                };
                PostListTask task(iq, post2cls[arr1.front().second]);
                for (int i = 0; i < arr1.size(); ++i) {
                    const auto &e = arr1[i];
                    int c = post2cls[e.second];
                    if (c != task.cls) {
                        assignTaskFunc(std::move(task));
                        assert(task.pids.empty());
                        task.cls = c;
                        task.nCodeOfBackFinished = 0;
                    }
                    task.pids.emplace_back(e.first, e.second - cls2postOffset[c]);
                    task.nCodeOfBackFinished += post2IndicesOffset[e.second + 1] - post2IndicesOffset[e.second];
                }
                assignTaskFunc(std::move(task));
            }
            // 现在已经切分到了每个cls，下面逐一判断每个cls的任务由谁执行
        }

#ifdef OUT_MEM_SEARCH_H_DEBUG
        std::cout << "cls weights: ";
        std::for_each(clsWeights.begin(), clsWeights.end(), [](auto &x) {
            std::cout << x->load() << " ";
        });
        std::cout << std::endl;
#endif
    }

protected:
    size_t memConstraint; // mb
    int qbs;
    FileVectorReader<vec_t> &reader;
    using CompressedClsGraphReader::nCls;
    using RPQPivotReader::bytePerVec;
    using RPQPivotReader::subDim;
    using RPQPivotReader::dim;
    using RPQPivotReader::topCentroids;
    using RPQPivotReader::pivots;
    using PostListReader::n;
    using PostListReader::m;
    using PostListReader::nPostList;
    using PostListReader::maxClsSize;
    using PostListReader::allIndices;
    using PostListReader::postListCentroids;
    using PostListReader::post2cls;

    struct PostListTask {
        /*
         *  每个线程工作的时候，把这个task从队列中取出来。然后每次从后向前取出要扫描的postlist id。完成一个就pop_back一下。
         *  如果还没来得及完成扫描vector的最后一个postlist就就被迫中止，nCodeOfBackFinished记录了这个postlist中已经完成了多少个code的扫描任务
         *  每次开始扫描之前，需要检查nCodeOfBackFinished，从nCodeOfBackFinished的位置开始扫描，避免重复扫描。
         * */
        int qid;
        int cls;
        int nCodeOfBackFinished;
        int totalCodes; // 下面所有postlist的长度之和
        vector<std::pair<float, int>> pids; // float为query到postlist centroid的距离，int为postlist在cls内部的id
        PostListTask():qid(-1),cls(-1),nCodeOfBackFinished(0){}
        PostListTask(int qid, int cls) : qid(qid), cls(cls), nCodeOfBackFinished(0) {}
    };

    // push支持并发安全，但是没有提供并发安全的读取方法
    struct alignas(64) ClsTask {
        std::atomic<int> count;
        vector<PostListTask> postTasks;

        explicit ClsTask(int qbs) : postTasks(qbs) {}

        ClsTask(const ClsTask & other){
            postTasks.assign(other.postTasks.begin(),other.postTasks.end());
            count.store(other.count.load());
        }

        ClsTask(ClsTask && other):postTasks(std::move(other.postTasks)){
            count.store(other.count.load());
        }

        void push(PostListTask &&task) {
            int pos = count.fetch_add(1, std::memory_order_relaxed);
            assert(pos < postTasks.size());
            postTasks[pos] = std::move(task);
        }

        void push(const PostListTask &task) {
            int pos = count.fetch_add(1, std::memory_order_relaxed);
            assert(pos < postTasks.size());
            postTasks[pos] = task;
        }
    };

    static int constexpr globalPostTaskSize = 256;
    vector<ClsTask> clsTasks;
    VisitedTablePoolNUM visitedTablePool;
    NumaAwarePool<priority_queue<Unit>> largeHeapsPerThread;
    vector<priority_queue<Unit>> pqResPerQuery; // 每个query的pq结果
    vector<std::mutex> mtxPqResPerQuery; // 访问pqResPerQuery的锁
//    boost::lockfree::queue<PostListTask> globalPostTasks;
    NontrivialConcurrentQueue<PostListTask,globalPostTaskSize,64> globalPostTasks;
    vector<vector<PostListTask>> localPostTasks;// 每个线程自己的，减少并发度

    DistTablePool<2> freeDistBookPool;
    vector<unordered_map<int, float *>> distBooks; // 每个query对应一个map，key是cls，value是distbook，尺寸为bytePerVec*256

    vector<std::unique_ptr<std::atomic<int64_t>>> clsWeights;
    vector<pair<vector<int>, std::unique_ptr<std::mutex>>> clsQuery; // 每个cls包含哪些query


    float *fQueries = nullptr;

    struct {
        // 给定nVec的向量，使用pq进行scan，返回预计的时间，单位ms
        inline float getPQScanMS(size_t nVec) const {
            return nVec / pqScanVecPerMS;
        }

        // 使用beamSearch+PQ在图中搜索，在nThread并发的情况下，预计针对规模为clsSize的图的搜索请求需要多长时间完成
        // clsSize 单位kb，返回值单位ms
        inline float getBSPerMSPerThread(int nThread, int clsSize) const {
            int t = 31 - __builtin_clz(nThread);
            if (t < graphCoes.size() - 1 && nThread > (1 << t)) {
                float ft = 1.0f / (std::get<1>(graphCoes[t]) * clsSize + std::get<2>(graphCoes[t]));
                float ft1 = 1.0f / (std::get<1>(graphCoes[t + 1]) * clsSize + std::get<2>(graphCoes[t + 1]));
                return ft + (ft1 - ft) / ((float) (1 << t)) * (nThread - (1 << t));
            } else {
                auto ans = 1.0f / (std::get<1>(graphCoes[t]) * clsSize + std::get<2>(graphCoes[t]));
                return ans;
            }
        }

        float pqScanVecPerMS; // 每秒可以scan多少个pq，包括向priorityQueue中插入的时间
        vector<std::tuple<int, float, float>> graphCoes;

    } speed;

    void getGraphSearchVelocity(int nGraph, int nQuery) {
        assert(nQuery >= omp_get_max_threads());
        assert(nGraph >= 1 && nQuery >= 1);
        nGraph = std::min(nCls, nGraph);
        vector<uint32_t> graphs(nGraph);
        RandomUtils::sampleInteger(graphs, nCls, nGraph);
        RandomUtils::shuffle(graphs.data(), nGraph);
        vector<vector<float>> books(nGraph); // 每个的尺寸都是 (nQuery, bytePerVec, 256)
        vector<vector<uint32_t>> gts(nGraph);
        vector<vector<float>> searchPerThreadPerTime(nGraph);
        speed.graphCoes.clear();
#pragma omp parallel for num_threads(std::min(nGraph, omp_get_max_threads()))
        for (int g = 0; g < nGraph; ++g) {
            int c = graphs[g];
            auto ctx = reader.registerThread();
            auto &book = books[g];
            vector<uint32_t> &iqs = gts[g];
            book.resize((size_t) nQuery * bytePerVec * 256);
            for (int i = 0; i < nQuery; ++i) {
                int iq = RandomUtils::nextInt(PostListReader::cls2IndicesOffset[c],
                                              PostListReader::cls2IndicesOffset[c + 1] - 1);
                iq = allIndices[iq];
                iqs.emplace_back(iq);
            }
            vector<vec_t> ori(dim * nQuery);
            reader.readVectors(ctx, iqs, ori.data());
            reader.deregisterThread();
            vector<float> fqs(dim * nQuery);
            biindex::typeTransfer<float, vec_t>(fqs.data(), ori.data(), dim * nQuery);
            for (int i = 0; i < nQuery; ++i) {
                QueryDistanceComputer<vec_t, res_t, distType>::makeDistBook(bytePerVec, subDim, fqs.data() + i * dim,
                                                                            pivots[c], book.data() +
                                                                                       (size_t) i * bytePerVec * 256);
            }
        }
        for (int nt = 1; nt <= omp_get_max_threads() && nt <= nQuery; nt += nt) {
            for (int g = 0; g < nGraph; ++g) {
                const auto &gt = gts[g]; // 大小就是nQuery，我们只考虑recall@1
                int c = graphs[g];
                auto &book = books[g];
                auto nbDecoder = CompressedClsGraphReader::getGraph(c);
                std::atomic<int> hitCount;
                hitCount.store(0);
                Timer timer;
                timer.start();
#pragma omp parallel for num_threads(nt) schedule(dynamic, 1) proc_bind(spread)
                for (int q = 0; q < nQuery; ++q) {
                    int tid = omp_get_thread_num();
                    auto visitedTable = visitedTablePool.getWrapperNoWait();
                    auto largeHeapWrapper = largeHeapsPerThread.getWrapperNoWait();
                    auto &largeHeap = *largeHeapWrapper.get();
                    CLEAR_PRIORITY_QUEUE(largeHeap);
                    visitedTable.reset();
                    beamSearchWithPQ_NeighborGetter(getClsSize(c), 200, 100, bytePerVec, nullptr,
                                                    allIndices.data() + cls2IndicesOffset[c], nbDecoder,
                                                    codes.data() + (size_t) bytePerVec * cls2IndicesOffset[c],
                                                    book.data() + (size_t) q * bytePerVec * 256,
                                                    largeHeap, visitedTable);
                    bool hit = false;
                    PRIORITY_QUEUE_TRAVERSE_AND_DELETE(largeHeap, e, {
                        if (e.second == gt[q]) {
                            hit = true;
                            break;
                        }
                    })
                    assert(largeHeap.empty());
                    if (hit) {
                        hitCount.fetch_add(1);
                    }
                }
                timer.stop();
                CompressedClsGraphReader::releaseGraph(c);
#ifdef OUT_MEM_SEARCH_H_DEBUG
                std::cout << "graph: " << c << ", recall@1: " << (float) hitCount.load() / nQuery << ", nThreads: "
                          << nt
                          << ", time: " << timer.elapsed_milliseconds() << "ms, #graphEdge: "
                          << std::round(((double) (CompressedClsGraphReader::getLoadSize(c) / 1024)) / 1024) << "M"
                          << ", search/time(ms)/thread: "
                          << (double) nQuery / timer.elapsed_microseconds() * 1000 / nt << ", search/time(ms): "
                          << (double) nQuery / timer.elapsed_microseconds() * 1000 << std::endl;
#endif
                searchPerThreadPerTime[g].emplace_back((float) nQuery / timer.elapsed_microseconds() * 1000 / nt);
            }
        }
        largeHeapsPerThread.foreach([](auto &x) {
            CLEAR_PRIORITY_QUEUE(x);
        });
        visitedTablePool.forceResetAll();
#ifdef OUT_MEM_SEARCH_H_DEBUG
        std::cout
                << "---------------------------------graph search time summary: -------------------------------------------"
                << std::endl;
#endif
        for (int nt = 1, i = 0; nt <= omp_get_max_threads() && nt <= nQuery; nt += nt, ++i) {
            vector<double> graphSize;
            vector<double> searchPTPT;
            for (int g = 0; g < nGraph; ++g) {
                int c = graphs[g];
                graphSize.emplace_back((double) CompressedClsGraphReader::getLoadSize(c) / 1024); // 单位k
                searchPTPT.emplace_back(searchPerThreadPerTime[g][i]);
            }
#ifdef OUT_MEM_SEARCH_H_DEBUG
            double spearman = correlation_ns::spearmanCorrelation(graphSize.data(), searchPTPT.data(), nGraph);
            std::cout << "nThread: " << nt << ", spearman of graphSize  and search time: " << spearman << std::endl;
#endif
            /*
             * 这里x是graph size，单位kb，也就是所有边存储的空间，searchPTPT是search time单位/ms/thread
             * */
            auto [a, b] = regression_ns::linearFit(graphSize, searchPTPT);
            std::cout << "graph search " << nt << "threads parallel, " << "linear fit: t=ax+b, a: " << a << ", b: " << b
                      << std::endl;
            for (int c = 0; c < nCls; ++c) {
                assert(a * CompressedClsGraphReader::getLoadSize(c) / 1024 + b > 0);
                std::cout << a * CompressedClsGraphReader::getLoadSize(c) / 1024 + b << " ";
            }
            std::cout << std::endl;
            speed.graphCoes.emplace_back(std::make_tuple(nt, a, b));
        }
#ifdef OUT_MEM_SEARCH_H_DEBUG
        std::cout << "-----------------------------------------end---------------------------------------------------"
                  << std::endl;
#endif
        assert(speed.graphCoes.size() == 32 - __builtin_clz(omp_get_max_threads()));
        // 测试graph search时间估计功能
        std::cout << "=====test graph search time estimate=====" << std::endl;
        for (int t = 1; t <= omp_get_max_threads(); ++t) {
            int c = RandomUtils::nextInt(0, nCls - 1);
            std::cout << "thread parallel: " << t << ", cls: " << c << ", clsSize: "
                      << CompressedClsGraphReader::getLoadSize(c) / 1024 << "KB, time: "
                      << speed.getBSPerMSPerThread(t, CompressedClsGraphReader::getLoadSize(c) / 1024)
                      << "ms/search/thread" << std::endl;
        }
    }

    // 对pq scan测速，nSample是要看多少个postlist
    void getPQScanVelocity(int nSample) {
        std::cout << std::endl;
        nSample = std::min(nSample, nPostList);
        vector<uint32_t> pids;
        RandomUtils::sampleInteger(pids, nPostList, nSample);
        std::sort(pids.begin(), pids.end());
        // warm up
        for (int nt = 1; nt <= omp_get_max_threads() && nt <= nSample; nt += std::min(nt, 8)) {
            std::mutex mtx;
            vector<pair<int, int64_t>> timeRes; // (postlistSize,time / ms)
#pragma omp parallel for
            for (int i = 0; i < nSample; ++i) {
                int tid = omp_get_thread_num();
                int iq = pids[i];
                const auto fq = postListCentroids + (size_t) iq * dim;
                vector<float> book(bytePerVec * 256);
                QueryDistanceComputer<vec_t, res_t, distType>::makeDistBook(bytePerVec, subDim, fq,
                                                                            pivots[post2cls[iq]],
                                                                            book.data());
                auto _wrapper = largeHeapsPerThread.getWrapperNoWait();
                auto &res = *_wrapper.get();
                CLEAR_PRIORITY_QUEUE(res);
                Timer timer;
                timer.start();
                for (auto j = post2IndicesOffset[iq]; j < post2IndicesOffset[iq + 1]; ++j) {
                    auto code = codes.data() + (size_t) j * bytePerVec;
                    float sum = 0;
                    for (int b = 0; b < bytePerVec; ++b) {
                        sum += book[b * 256 + code[b]];
                    }
                    auto t = std::make_pair(sum, allIndices[j]);
                    PRIORITY_QUEUE_MAINTAIN_TOP_K(res, t, 200);
                }
                timer.stop();
                {
                    std::lock_guard lock(mtx);
                    timeRes.emplace_back(getPostListSize(iq), timer.elapsed_microseconds());
                }
            }
        }
        vector<double> ans;
        // 用postlist centroid作为query去scan
        for (int nt = 1; nt <= omp_get_max_threads() && nt <= nSample; nt += std::min(nt, 8)) {
            std::mutex mtx;
            vector<pair<int, int64_t>> timeRes; // (postlistSize,time / ms)
#pragma omp parallel for
            for (int i = 0; i < nSample; ++i) {
                int tid = omp_get_thread_num();
                int iq = pids[i];
                const auto fq = postListCentroids + (size_t) iq * dim;
                vector<float> book(bytePerVec * 256);
                QueryDistanceComputer<vec_t, res_t, distType>::makeDistBook(bytePerVec, subDim, fq,
                                                                            pivots[post2cls[iq]],
                                                                            book.data());
                auto _wrapper = largeHeapsPerThread.getWrapperNoWait();
                auto &res = *_wrapper.get();
                CLEAR_PRIORITY_QUEUE(res);
                Timer timer;
                timer.start();
                for (auto j = post2IndicesOffset[iq]; j < post2IndicesOffset[iq + 1]; ++j) {
                    auto code = codes.data() + (size_t) j * bytePerVec;
                    float sum = 0;
                    for (int b = 0; b < bytePerVec; ++b) {
                        sum += book[b * 256 + code[b]];
                    }
                    auto t = std::make_pair(sum, allIndices[j]);
                    PRIORITY_QUEUE_MAINTAIN_TOP_K(res, t, 200);
                }
                timer.stop();
                {
                    std::lock_guard lock(mtx);
                    timeRes.emplace_back(getPostListSize(iq), timer.elapsed_microseconds());
                }
            }
#ifdef OUT_MEM_SEARCH_H_DEBUG
            std::cout << "thread: " << nt << std::endl;
            std::cout << "postlistSize: ";
            std::for_each(timeRes.begin(), timeRes.end(), [](const auto &x) {
                std::cout << x.first << " ";
            });
            std::cout << std::endl;
            std::cout << "time (miu sec): ";
            std::for_each(timeRes.begin(), timeRes.end(), [](const auto &x) {
                std::cout << x.second << " ";
            });
            std::cout << std::endl;
#endif
            double totalTime = 0, totalSize = 0;
            std::for_each(timeRes.begin(), timeRes.end(), [&](const auto &x) {
                totalTime += x.second;
                totalSize += x.first;
            });
            std::cout << nt << "threads parallel, PQ scan: average code/time(ms)"
                      << (double) totalSize / totalTime * 1000 << std::endl;
            ans.emplace_back((double) totalSize / totalTime * 1000);
        }
        largeHeapsPerThread.foreach([](auto &x) {
            CLEAR_PRIORITY_QUEUE(x);
        });
        speed.pqScanVecPerMS = (float) std::accumulate(ans.begin(), ans.end(), 0.0) / ans.size();
        std::cout << "pq scan vec per ms: " << speed.pqScanVecPerMS << std::endl << std::endl;
    }
};

#endif //BI_INDEX_OUT_MEM_SEARCHER_H
