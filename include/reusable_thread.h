//
// Created by xuyifei on 25-7-16.
//

#ifndef BI_INDEX_REUSABLE_THREAD_POOL_H
#define BI_INDEX_REUSABLE_THREAD_POOL_H

#include <vector>
#include <cassert>
#include <iostream>
#include <optional>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <pthread.h>
#include <sched.h>
#include <numeric>

class ReusableThreadPool;

class alignas(256) ReusableThread {
public:
    friend class ReusableThreadPool;

    ReusableThread() : thread(&ReusableThread::worker, this), isWorking(false), terminalFlag(false) {}

    ReusableThread(int iCPU) : thread(&ReusableThread::worker, this), isWorking(false), terminalFlag(false) {
        std::call_once(initFlag, [&]() {
            ReusableThread::nCPU = std::thread::hardware_concurrency();
            assert(nCPU > 0);
        });
        assert(iCPU < ReusableThread::nCPU && iCPU >= 0);
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(iCPU, &cpuset);
        pthread_t native_handle = thread.native_handle();
        int rc = pthread_setaffinity_np(native_handle, sizeof(cpu_set_t), &cpuset);
        if (rc != 0) {
            std::cerr << "Error setting thread affinity: " << rc << std::endl;
        }
    }

    ~ReusableThread() {
        {
            std::unique_lock lock(__mtx);
            terminalFlag = true;
        }
        cv.notify_all();
        thread.join();
    }

    void execute(std::function<void(void *)> _func, void *param = nullptr) {
        std::unique_lock lock(__mtx);
        if (isWorking) {
            cv.wait(lock, [this]() {
                return !this->isWorking;
            });
        }
        this->func = std::move(_func);
        this->param = param;
        isWorking = true;
        this->outerCV = nullptr;
        this->outerCounter = nullptr;
        cv.notify_all();
    }

    void sync() {
        std::unique_lock lock(__mtx);
        if (!this->isWorking) {
            return;
        }
        cv.wait(lock, [this]() -> bool {
            return !this->isWorking;
        });
    }

    void setTerminal() {
        terminalFlag = true;
    }

protected:

    void execute(std::function<void(void *)> _func, void *param, std::atomic<int> *outerCounter,
                 std::condition_variable *outerCV) {
        std::unique_lock lock(__mtx);
        cv.wait(lock, [this]() {
            return !this->isWorking;
        });
        this->func = std::move(_func);
        this->param = param;
        this->outerCV = outerCV;
        this->outerCounter = outerCounter;
        isWorking = true;
        cv.notify_all();
    }

    void worker() {
        while (true) {
            std::function<void(void *)> task;
            {
                std::unique_lock lock(__mtx);
                cv.wait(lock, [this]() -> bool {
                    return this->isWorking || this->terminalFlag;
                });
                if (terminalFlag) {
                    return;
                }
            }
            task = std::move(func);
            task(param);
            {
                std::unique_lock lock(__mtx);
                isWorking = false;
                cv.notify_all();
            }
            if (outerCV && outerCounter) {
                int r = outerCounter->fetch_sub(1, std::memory_order_relaxed);
                assert(r >= 1);
                if (r == 1) {
                    outerCV->notify_all();
                }
            }
        }
    }

private:
    bool isWorking;
    bool terminalFlag;
    static uint32_t nCPU;
    static std::once_flag initFlag;
    void *param;
    std::thread thread;
    std::mutex __mtx;
    std::function<void(void *)> func;
    std::condition_variable cv;
    // 下面是当计数为0通知外部
    std::atomic<int> *outerCounter = nullptr;
    std::condition_variable *outerCV = nullptr;
};

class ReusableThreadPool {
public:
    ReusableThreadPool(int nThread) : nThread(nThread) {
        assert(nThread > 0);
        nCPU = std::thread::hardware_concurrency();
        assert(nCPU > 0);
        threads = (ReusableThread *) aligned_alloc(sizeof(ReusableThread), sizeof(ReusableThread) * nThread);
        assert(threads);
        for (int i = 0; i < nThread; ++i) {
            new(threads + i) ReusableThread(i % nCPU);
        }
        numbers.resize(nThread);
        std::iota(numbers.begin(), numbers.end(), 0);
    }

    ~ReusableThreadPool() {
        for (int i = 0; i < nThread; ++i) {
            threads[i].setTerminal();
        }
        for (int i = 0; i < nThread; ++i) {
            threads[i].~ReusableThread();
        }
        free(threads);
        threads = nullptr;
    }

    // 向任意nCalled个线程提交工作函数
    template<class T>
    void submitAll(int nCalled, std::function<void(void *)> func, T **params) {
        assert(funcCounter.load() == 0);
        assert(nCalled <= nThread);
        assert(nCalled > 0);
        funcCounter.store(nCalled);
        for (int i = 0; i < nCalled; ++i) {
            threads[i].execute(func, params[i], &funcCounter, &cv);
        }
    }

    void syncAll() {
        if (funcCounter.load() == 0) { return; }
        std::unique_lock lock(mtx);
        if (funcCounter.load() == 0) { return; }
        cv.wait(lock, [this]() -> bool {
            return funcCounter.load() == 0;
        });
    }

    // Function两个参数，第一个参数是任务id，范围是0到Task-1，第二个参数为线程id，范围是0到nThread-1
    template<bool preAndPost = false, typename ArgsTuple,class Function>
    void submitTasks(int nTask, Function _func,
                     std::optional<std::function<void(int,ArgsTuple*)>> preFunc = std::nullopt,
                     std::optional<std::function<void(int, ArgsTuple*)>> postFunc = std::nullopt) {
        static_assert(!preAndPost ||  std::tuple_size<ArgsTuple>::value > 0);
        assert(funcCounter == 0);
        assert(nTask > 0);
        if (preAndPost) {
            assert(preFunc.has_value());
        } else {
            assert(!preFunc.has_value());
            assert(!postFunc.has_value());
        }
        if (nTask <= nCPU) {
            auto f = [_func, preFunc, postFunc](void *param) { // 传入指向线程id的指针
                int tid = *((int *) param);
                if constexpr (preAndPost) {
                    ArgsTuple args;
                    preFunc.value()(tid,&args);
                    _func(tid,tid,&args);
                    if(postFunc.has_value()){
                        postFunc.value()(tid,&args);
                    }
                } else {
                    _func(tid, tid);
                }
            };
            funcCounter.store(nTask);
            for (int i = 0; i < nTask; ++i) {
                threads[i].execute(f, numbers.data() + i, &funcCounter, &cv);
            }
        } else {
            auto f = [preFunc, postFunc, _func, tmp = &taskCounter](void *param) {
                auto &taskCounter = *tmp;
                int threadId = *reinterpret_cast<int *>(param);
                if constexpr (preAndPost) {
                    ArgsTuple args;
                    preFunc.value()(threadId,&args);
                    _func(threadId,threadId,&args);
                    while (true) {
                        int id = taskCounter.first.fetch_add(1, std::memory_order_relaxed);
                        if (id >= taskCounter.second) { break; }
                        _func(id,threadId,&args);
                    }
                    if(postFunc.has_value()){
                        postFunc.value()(threadId,&args);
                    }
                } else {
                    _func(threadId, threadId);
                    while (true) {
                        int id = taskCounter.first.fetch_add(1, std::memory_order_relaxed);
                        if (id >= taskCounter.second) { break; }
                        _func(id, threadId);
                    }
                }
            };
            funcCounter.store(nThread);
            taskCounter.first.store(nCPU);
            taskCounter.second = nTask;
            for (int i = 0; i < nThread; ++i) {
                threads[i].execute(f, numbers.data() + i, &funcCounter, &cv);
            }
        }
    }

private:
    int nCPU;
    int nThread;
    ReusableThread *threads;
    std::vector<int> numbers;
    std::atomic<int> funcCounter;
    std::pair<std::atomic<int>, int> taskCounter; // id，total number
    std::mutex mtx;
    std::condition_variable cv;
};

#endif //BI_INDEX_REUSABLE_THREAD_POOL_H
