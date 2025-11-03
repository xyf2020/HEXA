//
// Created by xuyifei on 25-6-15.
//

#ifndef BI_INDEX_OUT_MEM_SEARCHER_H
#define BI_INDEX_OUT_MEM_SEARCHER_H

#include <condition_variable>
#include <queue>
#include <omp.h>
#include <string>
#include <map>
#include <thread>
#include <pthread.h>
#include <atomic>
#include <unordered_map>
#include <boost/container/static_vector.hpp>
#include "evaluator.h"
#include "file_vector_reader.h"
#include "distance_utils.h"
#include "graph_searcher.h"
#include "reader.h"
#include "reusable_thread.h"

using std::string, std::vector, std::unordered_map;
using reader_ns::CompressedClsGraphReader, reader_ns::RPQPivotReader, reader_ns::PostListReader, std::priority_queue, distance_utils::QueryDistanceComputer, reader_ns::ClsGraphEPReader;
using boost::container::static_vector;

template<typename vec_t, typename res_t, DistanceType distType>
class OutMemSearcher
        : protected PhysicalMemoryMonitor,
          public GraphSearcher,
          protected CompressedClsGraphReader<true>,
          protected RPQPivotReader<true>,
          protected PostListReader,
          protected QueryDistanceComputer<vec_t, res_t, distType>,
          protected ReusableThreadPool {
    using Unit = pair<float, int>;
public:
    OutMemSearcher(int gb, int queryBatchSize, const string &pivotFilename, const string &codesFilename,
                   const string &graphFilename, const string &clsGraphEPFilename, FileVectorReader<vec_t> &reader
    ) : PhysicalMemoryMonitor(gb * 1024), reader(reader), CompressedClsGraphReader(graphFilename),
        qbs(queryBatchSize), RPQPivotReader(pivotFilename), PostListReader(codesFilename), memConstraint(gb * 1024),
        visitedTablePool(omp_get_max_threads(), std::max(maxClsSize, nPostList) + 1), pqResPerQuery(queryBatchSize),
        largeHeapsPerThread(omp_get_max_threads() * 2),
        mtxPqResPerQuery(queryBatchSize),
        distBooks(getNCPUs() * 2), // 这里先这么设置
        freeDistBookPool(queryBatchSize * 4, RPQPivotReader::bytePerVec), localPostTasks(omp_get_max_threads()),
        clsTasks(RPQPivotReader::nCls, ClsTask(queryBatchSize)), nCPUs(getNCPUs()),
        worstPQRes(queryBatchSize, std::numeric_limits<float>::max()),
        ReusableThreadPool(getNCPUs()) {
        std::cout << "nPostlist: " << nPostList << std::endl;
        int r = PhysicalMemoryMonitor::checkRemainingMem();
        std::cout << "memory remaining at the beginning " << r << "mb" << std::endl;
        assert(r > 0);
        CompressedClsGraphReader::setTotalMemory(r * 1024ull * 1024ull);
        assert(queryBatchSize <= std::numeric_limits<uint16_t>::max());
        omp_set_num_threads(nCPUs);
        workerThreadParams = (WorkerThreadParam *) malloc(sizeof(WorkerThreadParam) * nCPUs);
        workerThreadParamPtr.resize(nCPUs);
        assert(workerThreadParams);
        for (int i = 0; i < nCPUs; ++i) {
            new(&workerThreadParams[i])WorkerThreadParam(i, this);
            workerThreadParamPtr[i] = &(workerThreadParams[i]);
        }
        assert(omp_get_max_threads() == nCPUs);
        r = PhysicalMemoryMonitor::checkRemainingMem();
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
        if constexpr (!std::is_same_v<vec_t, float>) {
            fQueries = (float *) aligned_alloc(512, sizeof(float) * dim * qbs);
            if constexpr (std::is_same_v<res_t, float>) {
                rQueries = fQueries;
            } else {
                rQueries = (res_t *) aligned_alloc(512, sizeof(res_t) * dim * qbs);
            }
        }
        clsSearchFinishSignal.init(nCls);
        for (auto x: localPostTasks) {
            x.reserve(std::max((int) x.capacity(), (qbs * 4 / omp_get_max_threads())));
        }
        // 测速
        getGraphSearchVelocity(16, qbs / 2);
        getPQScanVelocity(qbs / 2);
        r = PhysicalMemoryMonitor::checkRemainingMem();
        std::cout << "remaining mem after create visited tables: " << r << "mb" << std::endl;
        //用于测试，将部分graph load到内存
        {
            CompressedClsGraphReader::randomLoadFully();
            int cnt = 0;
            for (int c = 0; c < nCls; ++c) {
                if (CompressedClsGraphReader::isLoaded(c)) {
                    CompressedClsGraphReader::fakeReleaseGraph(c);
                    ++cnt;
                }
            }
            std::cout << "preload " << cnt << "/" << nCls << " graphs" << std::endl;
            r = PhysicalMemoryMonitor::checkRemainingMem();
            std::cout << "remaining mem after load all graph: " << r << "mb" << std::endl;
        }
        if (!reader.batchRegister(omp_get_max_threads())) {
            assert(false && "batch register for vector reader failed");
        }
    }

    ~OutMemSearcher() {
        reader.batchDeregister();
        if (workerThreadParams) {
            for (int i = 0; i < nCPUs; ++i) {
                workerThreadParams[i].~WorkerThreadParam();
            }
            free(workerThreadParams);
            workerThreadParams = nullptr;
        }
        if constexpr (!std::is_same_v<vec_t, float>) {
            if (fQueries) {
                free(const_cast<float *>(fQueries));
                fQueries = nullptr;
            }
            if constexpr (std::is_same_v<res_t, float>) {
                rQueries = nullptr;
            } else if (rQueries) {
                free(const_cast<res_t *>(rQueries));
                rQueries = 0;
            }
        }
        clsSearchFinishSignal.release();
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
        this->lookVec = lookVec;
        this->vecEfSearch = vecEfSearch;
        vQueries = queries;
        if constexpr (std::is_same_v<vec_t, float>) {
            static_assert(std::is_same_v<res_t, float>);
            fQueries = queries;
            rQueries = queries;
        } else if constexpr (std::is_same_v<res_t, float>) {
            rQueries = queries;
        }
        using largeHeap_t = decltype(largeHeapsPerThread)::value_type;
        ReusableThreadPool::submitTasks<true, std::tuple<VisitedTable *, largeHeap_t *>>(
                nq,
                [queries, pstEfSearch, lookPst, this](int iq, int tid,
                                                      std::tuple<VisitedTable *, largeHeap_t *> *args) {
                    auto fq = fQueries + dim * iq;
                    if constexpr (!std::is_same_v<vec_t, float>) {
                        biindex::typeTransfer<float, vec_t>(const_cast<float *>(fq), queries + dim * iq, dim);
                        if constexpr (!std::is_same_v<float, res_t>) {
                            biindex::typeTransfer<res_t, vec_t>(const_cast<res_t *>(rQueries + dim * iq),
                                                                queries + dim * iq, dim);
                        }
                    }// 现在fQueries，vQueries，rQueries都可以正常访问
                    VisitedTable &visitedTable = *std::get<0>(*args);
                    visitedTable.reset();
                    // 搜索最近的postlist
                    QueryDistanceComputer<float, float, DistanceType::l2>::Querier querier(dim, fq);
                    auto &pstCentRes = *std::get<1>(*args);
                    vector<pair<float, int>> en(std::min(nCls, pstEfSearch)); // graph 搜索的entry points
                    {
                        auto pnext = postListCentroids + (size_t) dim * postGraphEntries[0];
                        __builtin_prefetch(pnext, 0, 3);
                        for (int i = 0; i < en.size() - 1; ++i) {
                            auto p = pnext;
                            pnext = postListCentroids + (size_t) dim * postGraphEntries[i + 1];
                            __builtin_prefetch(pnext, 0, 2);
                            en[i] = {querier(p), postGraphEntries[i]};
                        }
                        en[en.size() - 1] = {querier(pnext), postGraphEntries[en.size() - 1]};
                    }
                    beamSearch<float, float, DistanceType::l2>(pstEfSearch, lookPst, PostListReader::m, nPostList, dim,
                                                               &en,
                                                               PostListReader::postGraphAdj, pstCentRes, visitedTable,
                                                               postListCentroids, querier);
                    // 遍历搜索结果，映射到cls. 按照postlist id升序排列
                    vector<int> arr1;
                    arr1.reserve(pstCentRes.size() + 1);
                    float bestDist = std::numeric_limits<float>::max();
                    int bestPst = -1;
                    PRIORITY_QUEUE_TRAVERSE_AND_DELETE(pstCentRes, e, {
                        if (e.first < bestDist) {
                            bestDist = e.first;
                            bestPst = e.second;
                        }
                        arr1.emplace_back(e.second);
                    });
                    std::sort(arr1.begin(), arr1.end());
                    {
                        bool flag = true; // globalPostTask是否还有空余空间供插入
                        auto &pstTasks = localPostTasks[tid];
                        auto assignTaskFunc = [&](PostListTask &&task) {
                            if (task.totalCodes > 2000) { //  todo 简单的指标 之后可以修改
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
                        PostListTask task(iq, post2cls[arr1.front()]);
                        for (int i = 0; i < arr1.size(); ++i) {
                            const auto &e = arr1[i];
                            int c = post2cls[e];
                            if (c != task.cls) {
                                assignTaskFunc(std::move(task));
                                task.cls = c;
                                task.totalCodes = 0;
                                task.isContainBestPst = false;
                            }
                            task.pids.emplace_back(e); // global postlist id
                            task.totalCodes += post2IndicesOffset[e + 1] - post2IndicesOffset[e];
                            task.isContainBestPst |= (e == bestPst);
                        }
                        assignTaskFunc(std::move(task));
                    }
                },
                std::make_optional([this](int threadId, std::tuple<VisitedTable *, largeHeap_t *> *args) -> void {
                    std::get<0>(*args) = visitedTablePool.getNoWait();
                    std::get<1>(*args) = largeHeapsPerThread.getNoWait();
                }),
                std::make_optional([this](int threadId, std::tuple<VisitedTable *, largeHeap_t *> *args) {
                    visitedTablePool.release(std::get<0>(*args));
                    largeHeapsPerThread.release(std::get<1>(*args));
                })
        );
        ReusableThreadPool::syncAll();
#ifdef OUT_MEM_SEARCH_H_DEBUG
        std::cout << "#cls do_search task being submitted: "
                  << std::accumulate(clsTasks.begin(), clsTasks.end(), 0, [](int acc, auto &x) -> int {
                      return x.size() + acc;
                  }) << std::endl;
#endif
        controlThread.execute(controlThreadFunc, this);
        ReusableThreadPool::submitAll(nCPUs, workerThreadFunc, workerThreadParamPtr.data());
        controlThread.sync();
        ReusableThreadPool::syncAll();
        // 下面开始精排，pq结果保存在pqResPerQuery
        using Querier = QueryDistanceComputer<vec_t, res_t, distType>::Querier;
//#pragma omp parallel
//        {
//            vector<vec_t> vecs(lookVec * dim);
//            vector<uint32_t> vecIds;
//            vecIds.reserve(lookVec);
//            for (int iq = omp_get_thread_num(); iq < nq; iq += omp_get_num_threads()) {
//                const auto ctx = omp_get_thread_num();
//                vecIds.clear();
//                const vec_t *vq = vQueries + dim * iq;
//                auto &pqRes = pqResPerQuery[iq];
//                auto &res = result[iq];
//                assert(res.empty());
//                PRIORITY_QUEUE_REVERSED_TRAVERSE_AND_DELETE(pqRes, e, {
//                    vecIds.emplace_back(e.second);
//                });
//                reader.readVectors(ctx, vecIds, vecs.data());
//                Querier qer(dim, rQueries + dim * iq);
//                for (int i = 0; i < vecIds.size(); ++i) {
//                    auto r = std::make_pair(qer(vecs.data() + dim * i), vecIds[i]);
//                    PRIORITY_QUEUE_MAINTAIN_TOP_K(res, r, K);
//                }
//                worstPQRes[iq] = std::numeric_limits<float>::max();
//            }
//        }
        ReusableThreadPool::submitTasks<true, std::tuple<vector<vec_t> *, vector<uint32_t> *>>(
                nq,
                [this, lookVec, pres = result.data(), K](int iq, int threadId,
                                                         std::tuple<vector<vec_t> *, vector<uint32_t> *> *args) {
                    vector<vec_t> &vecs = *std::get<0>(*args);
                    vector<uint32_t> &vecIds = *std::get<1>(*args);
                    vecIds.clear();
                    const vec_t *vq = vQueries + dim * iq;
                    auto &pqRes = pqResPerQuery[iq];
                    auto &res = pres[iq];
                    assert(res.empty());
                    PRIORITY_QUEUE_REVERSED_TRAVERSE_AND_DELETE(pqRes, e, {
                        vecIds.emplace_back(e.second);
                    });
                    reader.readVectors(threadId, vecIds, vecs.data());
                    Querier qer(dim, rQueries + dim * iq);
                    for (int i = 0; i < vecIds.size(); ++i) {
                        auto r = std::make_pair(qer(vecs.data() + dim * i), vecIds[i]);
                        PRIORITY_QUEUE_MAINTAIN_TOP_K(res, r, K);
                    }
                    worstPQRes[iq] = std::numeric_limits<float>::max();
                },
                [lookVec, this](int threadId, std::tuple<vector<vec_t> *, vector<uint32_t> *> *args) {
                    std::get<0>(*args) = new vector<vec_t>;
                    std::get<0>(*args)->resize(lookVec * dim);
                    std::get<1>(*args) = new vector<uint32_t>;
                    std::get<1>(*args)->reserve(lookVec);
                },
                [](int threadId, std::tuple<vector<vec_t> *, vector<uint32_t> *> *args) {
                    delete std::get<0>(*args);
                    delete std::get<1>(*args);
                }
        );
        ReusableThreadPool::syncAll();
    }

protected:
    int qbs;
    int lookVec;
    int vecEfSearch;
    size_t memConstraint; // mb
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

    const vec_t *vQueries = 0;
    const res_t *rQueries = 0;
    const float *fQueries = 0;

    struct PostListTask {
        /*
         *  每个线程工作的时候，把这个task从队列中取出来。然后每次从后向前取出要扫描的postlist id。完成一个就pop_back一下。
         *  如果还没来得及完成扫描vector的最后一个postlist就就被迫中止，nCodeOfBackFinished记录了这个postlist中已经完成了多少个code的扫描任务
         *  每次开始扫描之前，需要检查nCodeOfBackFinished，从nCodeOfBackFinished的位置开始扫描，避免重复扫描。
         * */
        bool isContainBestPst;
        bool endSignal;
        uint16_t qid;
        int cls;
        int totalCodes; // 下面所有postlist的长度之和
        vector<int> pids; // int为postlist的全局id，范围是0到nPostlist-1
        PostListTask() : qid(-1), cls(-1), totalCodes(0), isContainBestPst(false),
                         endSignal(false) {}

        PostListTask(int qid, int cls) : qid(qid), cls(cls), totalCodes(0),
                                         isContainBestPst(false), endSignal(false) {}

        static PostListTask getEndSignal() {
            PostListTask ans(-1, -1);
            ans.endSignal = true;
            return std::move(ans);
        }

        inline bool isEndSignal() const {
            return endSignal;
        }
    };

    // push支持并发安全，但是没有提供并发安全的读取方法
    struct alignas(64) ClsTask {
        std::atomic<int> count;
        vector<PostListTask> postTasks;

        explicit ClsTask(int qbs) : postTasks(qbs) {}

        ClsTask(const ClsTask &other) {
            postTasks.assign(other.postTasks.begin(), other.postTasks.end());
            count.store(other.count.load());
        }

        ClsTask(ClsTask &&other) : postTasks(std::move(other.postTasks)) {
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

        [[nodiscard]] int size() const {
            return count.load(std::memory_order_relaxed);
        }

        [[nodiscard]] bool empty() const {
            return count.load(std::memory_order_relaxed);
        }
    };

    struct WorkerThreadParam {
        int tid;
        OutMemSearcher *obj;
        NontrivialSPSCQueue<PostListTask, 256> graphSearchMessages;
//        struct {
//            bool finishFlag = false;
//            std::mutex mtx;
//            std::condition_variable cv; // 条件是graphSearchMessage不为空 || finishFlag || postlist task不为空
//        } awake;

        WorkerThreadParam(int tid, OutMemSearcher *obj) : tid(tid), obj(obj) {}

    };

    struct {
//        std::mutex mtx;
//        std::condition_variable cv; // cv和mtx配合用于work线程向control线程通知某个cls已经完全计算完了,同时确保对下面finishedCls的并发访问安全

        struct alignas(64) AlignedCount {
            std::atomic<int> val;

            AlignedCount() : val(0) {}
        };

        AlignedCount *counts;
//        vector<int> finishedCls;

        void init(int nCls) {
            counts = (AlignedCount *) aligned_alloc(sizeof(AlignedCount), sizeof(AlignedCount) * nCls);
            for (int c = 0; c < nCls; ++c) {
                new(counts + c) AlignedCount();
            }
        }

        void release() {
            free(counts);
        }

    } clsSearchFinishSignal;


    static void controlThreadFunc(void *_obj) {
        std::cout << "control thread func start" << std::endl;
        auto &obj = *(OutMemSearcher *) _obj;
        auto &clsSearchFinishSignal = obj.clsSearchFinishSignal;
        int cnt = 0;
        vector<pair<int, int>> arr1;// 第一个是相对时间提升，单位ms，第二个是cls
        arr1.reserve(obj.nCls / 2);
        int nSearchTaskDone = 0;
        // 遍历所有的cls，看是不是已经被load进来了
        for (int c = 0; c < obj.nCls; ++c) {
            int s = obj.clsTasks[c].size();
            if (s) {
                clsSearchFinishSignal.counts[c].val.store(s);
                auto &clsTask = obj.clsTasks[c];
                if (obj.CompressedClsGraphReader::isLoadOrCached(c)) {
                    obj.CompressedClsGraphReader::getGraph(c);
                    for (int i = 0; i < s; ++i) {
                        auto &x = clsTask.postTasks[i];
                        bool r = obj.workerThreadParams[cnt++].graphSearchMessages.push(std::move(x));
                        assert(r);
                        if (cnt == obj.nCPUs) { cnt = 0; }
                        clsTask.count.store(0); // 清空
                    }
                    clsTask.count.store(0, std::memory_order_relaxed);
                    ++nSearchTaskDone;
                } else {
                    int nScan = 0;
                    int nSearch = clsTask.count.load(std::memory_order_relaxed);
                    for (int i = 0; i < nSearch; ++i) {
                        auto &t = clsTask.postTasks[i];
                        if (t.isContainBestPst) {
                            nScan += clsTask.postTasks[i].totalCodes * 2;
                        } else {
                            nScan += clsTask.postTasks[i].totalCodes;
                        }
                    }
                    // 得到了nScan和nSearch，下面计算相对提升
                    // todo 目前先进行简单的近似，直接把nScan/1024当作搜索的代价
                    arr1.emplace_back(nScan / 1024, c);
                }
            }
        }
        {
            // 处理arr1 的内容
            std::sort(arr1.begin(), arr1.end(), [](const auto &x, const auto &y) -> bool {
                return x.first > y.first;
            }); // 按照first也就是提升时间降序排列
            int iArr1 = 0;
            std::mutex mtx;
            std::condition_variable cv;
            while (iArr1 < arr1.size()) {
                int c = arr1[iArr1++].second;
                {
                    if (obj.CompressedClsGraphReader::loadAsync(c, &mtx, &cv) == nullptr) {
                        // 这里考虑是否添加
                        if (obj.globalPostTasks.empty()) {
                            int cnt = 0;
                            {
                                while (arr1.size() > iArr1 && cnt < obj.nCPUs) {
                                    int c1 = arr1.back().second;
                                    arr1.pop_back();
                                    auto &clsTask = obj.clsTasks[c1];
                                    int s = clsTask.count.load();
                                    cnt += s;
                                    for (int i = 0; i < s; ++i) {
                                        obj.globalPostTasks.push(std::move(clsTask.postTasks[i]));
                                    }
                                    clsTask.count = 0;
                                }
                            }
                        }
                        std::unique_lock l(mtx);
                        if (!obj.CompressedClsGraphReader::isLoaded(c)) {
                            cv.wait(l, [&]() -> bool {
                                return obj.CompressedClsGraphReader::isLoaded(c);
                            });
                        }
                    }
                }
                if (arr1.size() > iArr1) {
                    obj.CompressedClsGraphReader::loadAsync(arr1[iArr1].second, nullptr, nullptr);
                }
                // assign task
                int s = obj.clsTasks[c].size();
                clsSearchFinishSignal.counts[c].val.store(s);
                auto &clsTask = obj.clsTasks[c];
                for (int i = 0; i < s; ++i) {
                    auto &x = clsTask.postTasks[i];
                    bool r = obj.workerThreadParams[cnt++].graphSearchMessages.push(std::move(x));
                    assert(r);
                    if (cnt == obj.nCPUs) { cnt = 0; }
                    clsTask.count.store(0); // 清空
                }
                clsTask.count.store(0, std::memory_order_relaxed);
                ++nSearchTaskDone;
            }
        }

        // 给所有工作线程标记终结
        for (int i = 0; i < obj.nCPUs; ++i) {
            bool r = obj.workerThreadParams[i].graphSearchMessages.push(std::move(PostListTask::getEndSignal()));
            assert(r);
        }
        std::cout << "control thread func end! total " << nSearchTaskDone << "cls use graph do_search" << std::endl;
    }

    WorkerThreadParam *workerThreadParams = nullptr;
    vector<WorkerThreadParam *> workerThreadParamPtr;

//    friend void workerThreadFunc(WorkerThreadParam *);
    static void workerThreadFunc(void *param) {
        OutMemSearcher &obj = *(((WorkerThreadParam *) param)->obj);
        const auto &lookVec = obj.lookVec;
        const auto &efSearch = obj.vecEfSearch;
        auto &clsSearchFinishedSignal = obj.clsSearchFinishSignal;
        const int tid = ((WorkerThreadParam *) param)->tid;
        auto &searchTaskQueue = ((WorkerThreadParam *) param)->graphSearchMessages;
        auto &localPostTasks = obj.localPostTasks[tid];
        auto &globalPostTasks = obj.globalPostTasks;
        const auto &bytePerVec = obj.bytePerVec;
        const int bytePerVecMid = bytePerVec * 3 / 4;
        vector<pair<float, int>> entries;
        entries.reserve(efSearch);
        auto visitedTable = obj.visitedTablePool.getWrapperNoWait();
        auto _wrapper1 = obj.largeHeapsPerThread.getWrapperNoWait();
        auto &largeHeap = *_wrapper1.get(); // graph search 用的
        auto _wrapper2 = obj.largeHeapsPerThread.getWrapperNoWait();
        auto &scanHeap = *_wrapper2.get(); // postlist scan用的
        auto &worstPQRes = obj.worstPQRes;
        PostListTask searchTask;
        PostListTask scanTask;
        if (!localPostTasks.empty()) {
            std::move(localPostTasks.back());
            localPostTasks.pop_back();
        }
        auto scanDistbook = obj.freeDistBookPool.getNoWait();
        auto pqDistFunc = [&](const int globalVecId, const float *distbook) {
            const auto co = obj.codes.data() + (size_t) bytePerVec * globalVecId;
            float ans = 0.0;
            for (int b = 0; b < bytePerVec; ++b) {
                ans += distbook[b * 256 + co[b]];
            }
            return ans;
        };
        // 如果结果超过阈值，就直接返回阈值就行
        auto pqDistFuncWithThreshold = [&](const float &threshold, const int globalVecId, const float *distbook) {
            const auto co = obj.codes.data() + (size_t) bytePerVec * globalVecId;
            float ans = 0.0;
            int b = 0;
            for (; b < bytePerVecMid; ++b) {
                ans += distbook[b * 256 + co[b]];
            }
            if (ans >= threshold) {
                return ans;
            }
            for (; b < bytePerVec; ++b) {
                ans += distbook[b * 256 + co[b]];
            }
            return ans;
        };
        bool searchTaskEndFlag = false;
        while (true) {
            if (searchTaskEndFlag || !searchTaskQueue.pop(searchTask)) {
                if (scanTask.pids.empty()) { // 上一个scan任务已经结束了,下面创建下一个任务
                    if (localPostTasks.empty()) {
                        if (!globalPostTasks.pop(scanTask)) {
                            if (searchTaskEndFlag) { break; }// 创建失败，所有scan任务都已经完成
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                            continue;
                        }
                    } else {
                        scanTask = std::move(localPostTasks.back());
                        localPostTasks.pop_back();
                    }
                    auto p = obj.pivots[scanTask.cls];
                    __builtin_prefetch(p, 0, 3);
                    assert(!scanTask.pids.empty());
                    obj.QueryDistanceComputer<vec_t, res_t, distType>::template makeDistBook<true>(bytePerVec,
                                                                                                   obj.subDim,
                                                                                                   obj.fQueries +
                                                                                                   scanTask.qid *
                                                                                                   obj.dim,
                                                                                                   p,
                                                                                                   scanDistbook);
                } else {
                    auto pid = scanTask.pids.back();
                    scanTask.pids.pop_back();
                    // 下面执行scan
                    auto threshold = obj.worstPQRes[scanTask.qid];
                    if (threshold == std::numeric_limits<float>::max()) {
                        int i = obj.post2IndicesOffset[pid];
                        int t = std::min(i + lookVec - (int) scanHeap.size(), obj.post2IndicesOffset[pid + 1]);
                        for (; i < t; ++i) {
                            scanHeap.emplace(pqDistFunc(i, scanDistbook), obj.allIndices[i]);
                        }
                        t = obj.post2IndicesOffset[pid + 1];
                        for (; i < t; ++i) {
                            float d = pqDistFuncWithThreshold(scanHeap.top().first, i, scanDistbook);
                            if (d < scanHeap.top().first) {
                                scanHeap.pop();
                                scanHeap.emplace(d, obj.allIndices[i]);
                            }
                        }
                    } else {
                        if (scanHeap.size() >= lookVec) {
                            threshold = std::min(scanHeap.top().first, threshold);
                        }
                        for (int i = obj.post2IndicesOffset[pid]; i < obj.post2IndicesOffset[pid + 1]; ++i) {
                            float d = pqDistFuncWithThreshold(threshold, i, scanDistbook);
                            if (scanHeap.size() < lookVec) {
                                if (d < threshold) {
                                    scanHeap.emplace(std::make_pair(d, obj.allIndices[i]));
                                }
                            } else if (scanHeap.top().first > d) {
                                scanHeap.pop();
                                scanHeap.emplace(std::make_pair(d, obj.allIndices[i]));
                                threshold = std::min(threshold, scanHeap.top().first);
                            }
                        }
                    }
                    if (scanTask.pids.empty() && !scanHeap.empty()) { // 当前cls中的所有scan任务已经完成 需要写回
                        obj.updatePQResAndClear(scanTask.qid, lookVec, scanHeap);
                    }
                }
                continue;
            }
            if (searchTask.isEndSignal()) {
                searchTaskEndFlag = true;
                continue;
            }
            { // 执行graph search
                // 第一步，计算distbook
                auto distbook = obj.freeDistBookPool.getNoWait();
                const auto &c = searchTask.cls;
                assert(distbook);
                obj.template QueryDistanceComputer<vec_t, res_t, distType>::template makeDistBook<true>(bytePerVec,
                                                                                                        obj.subDim,
                                                                                                        obj.fQueries +
                                                                                                        searchTask.qid *
                                                                                                        obj.dim,
                                                                                                        obj.pivots[c],
                                                                                                        distbook);
                visitedTable.reset();
                auto nbGetter = obj.CompressedClsGraphReader::getGraph(c);
                assert(largeHeap.empty());
                entries.clear();
//                 searchTask.pids 里边是global的post list编码，需要转化成cls内的node编码; e.first是距离虚拟的中心的距离，需要转化为距离pq code的距离
                if (searchTask.pids.size() < efSearch) {
                    for (const auto &e: searchTask.pids) {
                        entries.emplace_back(pqDistFunc(obj.post2IndicesOffset[e], distbook),
                                             obj.post2clsLocalIndices[e]);
                        visitedTable.set(entries.back().second);
                    }
                    visitedTable.reset();
                } else {
                    for (const auto &e: searchTask.pids) {
                        entries.emplace_back(pqDistFunc(obj.post2IndicesOffset[e], distbook),
                                             obj.post2clsLocalIndices[e]);
                    }
                }
                if (searchTask.isContainBestPst || worstPQRes[searchTask.qid] == std::numeric_limits<float>::max()) {
                    obj.beamSearchWithPQ_NeighborGetter<false, false>(obj.getClsSize(c), efSearch, lookVec, bytePerVec,
                                                                      &entries,
                                                                      obj.allIndices.data() + obj.cls2IndicesOffset[c],
                                                                      nbGetter,
                                                                      obj.codes.data() +
                                                                      (size_t) bytePerVec * obj.cls2IndicesOffset[c],
                                                                      distbook, largeHeap, visitedTable);
                } else {
                    obj.beamSearchWithPQ_NeighborGetter<true, false>(obj.getClsSize(c), efSearch, lookVec, bytePerVec,
                                                                     &entries,
                                                                     obj.allIndices.data() + obj.cls2IndicesOffset[c],
                                                                     nbGetter,
                                                                     obj.codes.data() +
                                                                     (size_t) bytePerVec * obj.cls2IndicesOffset[c],
                                                                     distbook, largeHeap, visitedTable,
                                                                     worstPQRes[searchTask.qid]);
                }
                obj.updatePQResAndClear(searchTask.qid, lookVec, largeHeap);
                obj.freeDistBookPool.release(distbook);
                auto r = clsSearchFinishedSignal.counts[c].val.fetch_sub(1, std::memory_order_relaxed);
                if (r == 1) {
                    obj.CompressedClsGraphReader::fakeReleaseGraph(c);
                }
            }
        }
        obj.freeDistBookPool.release(scanDistbook);
    }

    static int constexpr globalPostTaskSize = 512;
    const int nCPUs;
    vector<ClsTask> clsTasks;
    VisitedTablePoolNUM visitedTablePool;
    NumaAwarePool<priority_queue<Unit, vector<Unit>, PairFirstLessCmp>> largeHeapsPerThread;
    vector<float> worstPQRes; // 和pqResQuery配合使用，记录最差的那一个
    vector<priority_queue<Unit, vector<Unit>, PairFirstLessCmp>> pqResPerQuery; // 每个query的pq结果！！！ 这里的结果是原始向量的编码，而不是pq编码中的次序
    vector<std::mutex> mtxPqResPerQuery; // 访问pqResPerQuery的锁
    NontrivialConcurrentQueue<PostListTask, globalPostTaskSize, 64> globalPostTasks;
    vector<vector<PostListTask>> localPostTasks;// 每个线程自己的，减少并发度

    DistTablePool<2> freeDistBookPool;
    vector<unordered_map<int, float *>> distBooks; // 每个query对应一个map，key是cls，value是distbook，尺寸为bytePerVec*256

    ReusableThread controlThread;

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

    // 更新pqRes并清空data
    void updatePQResAndClear(int iq, int lookVec, decltype(pqResPerQuery)::value_type &data) {
        auto &res = pqResPerQuery[iq];
        {
            std::lock_guard lock(mtxPqResPerQuery[iq]);
            if (res.empty() && data.size() >= lookVec) {
                worstPQRes[iq] = data.top().first;
            } else if (!res.empty() && res.size() + data.size() >= lookVec) {
                worstPQRes[iq] = std::min(worstPQRes[iq], data.top().first);
            }
            if (res.empty() && data.size() <= lookVec) {
                std::swap(res, data);
            } else {
                PRIORITY_QUEUE_TRAVERSE_AND_DELETE(data, e, {
                    PRIORITY_QUEUE_MAINTAIN_TOP_K(res, e, lookVec);
                });
                worstPQRes[iq] = res.top().first;
            }
        }
        if (!data.empty()) { CLEAR_PRIORITY_QUEUE(data); }
    }

    void getGraphSearchVelocity(int nGraph, int nQuery) {
        assert(nQuery >= omp_get_max_threads());
        assert(nGraph >= 1 && nQuery >= 1);
        nGraph = std::min(nCls, nGraph);
        vector<uint32_t> graphs(nGraph);
        RandomUtils::sampleInteger(graphs, nCls, nGraph);
        RandomUtils::shuffle(graphs.data(), nGraph);
        vector<float *> books(nGraph); // 每个的尺寸都是 (nQuery, bytePerVec, 256)
        for (int i = 0; i < nGraph; ++i) {
            books[i] = (float *) aligned_alloc(256, (size_t) nQuery * bytePerVec * 256 * sizeof(float));
            assert(books[i]);
        }
        vector<vector<uint32_t>> gts(nGraph);
        vector<vector<float>> searchPerThreadPerTime(nGraph);
        speed.graphCoes.clear();
//#pragma omp parallel for num_threads(std::min(nGraph, omp_get_max_threads()))
        for (int g = 0; g < nGraph; ++g) {
            int c = graphs[g];
            auto ctx = reader.registerThread();
            float *const book = books[g];
            vector<uint32_t> &iqs = gts[g];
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
                QueryDistanceComputer<vec_t, res_t, distType>::template makeDistBook<true>(bytePerVec, subDim,
                                                                                           fqs.data() + i * dim,
                                                                                           pivots[c], book +
                                                                                                      (size_t) i *
                                                                                                      bytePerVec * 256);
            }
        }
        for (int nt = 1; nt <= omp_get_max_threads() && nt <= nQuery; nt += nt) {
            for (int g = 0; g < nGraph; ++g) {
                const auto &gt = gts[g]; // 大小就是nQuery，我们只考虑recall@1
                int c = graphs[g];
                float *const book = books[g];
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
                                                    book + (size_t) q * bytePerVec * 256,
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
                          << ", do_search/time(ms)/thread: "
                          << (double) nQuery / timer.elapsed_microseconds() * 1000 / nt << ", do_search/time(ms): "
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
                << "---------------------------------graph do_search time summary: -------------------------------------------"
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
            /*
             * 这里x是graph size，单位kb，也就是所有边存储的空间，searchPTPT是search time单位/ms/thread
             * */
            auto [a, b] = regression_ns::linearFit(graphSize, searchPTPT);
            std::cout << "graph do_search " << nt << "threads parallel, " << "linear fit: t=ax+b, a: " << a << ", b: " << b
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
        std::cout << "=====test graph do_search time estimate=====" << std::endl;
        for (int t = 1; t <= omp_get_max_threads(); ++t) {
            int c = RandomUtils::nextInt(0, nCls - 1);
            std::cout << "thread parallel: " << t << ", cls: " << c << ", clsSize: "
                      << CompressedClsGraphReader::getLoadSize(c) / 1024 << "KB, time: "
                      << speed.getBSPerMSPerThread(t, CompressedClsGraphReader::getLoadSize(c) / 1024)
                      << "ms/do_search/thread" << std::endl;
        }

        for (int i = 0; i < nGraph; ++i) {
            free(books[i]);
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
                float *book = (float *) aligned_alloc(64, bytePerVec * 256 * sizeof(float));
                assert(book);
                assert(reinterpret_cast<intptr_t>(book) % 64 == 0);
                QueryDistanceComputer<vec_t, res_t, distType>::template makeDistBook<true>(bytePerVec, subDim, fq,
                                                                                           pivots[post2cls[iq]], book);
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
                free(book);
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
                float *book = (float *) aligned_alloc(64, bytePerVec * 256 * sizeof(float));
                QueryDistanceComputer<vec_t, res_t, distType>::template makeDistBook<true>(bytePerVec, subDim, fq,
                                                                                           pivots[post2cls[iq]], book);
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
                free(book);
            }
#ifdef OUT_MEM_SEARCH_H_DEBUG
//            std::cout << "thread: " << nt << std::endl;
//            std::cout << "postlistSize: ";
//            std::for_each(timeRes.begin(), timeRes.end(), [](const auto &x) {
//                std::cout << x.first << " ";
//            });
//            std::cout << std::endl;
//            std::cout << "time (miu sec): ";
//            std::for_each(timeRes.begin(), timeRes.end(), [](const auto &x) {
//                std::cout << x.second << " ";
//            });
//            std::cout << std::endl;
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
