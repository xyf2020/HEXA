//
// Created by xuyifei on 25-7-16.
//

#ifndef BI_INDEX_REUSABLE_THREAD_POOL_H
#define BI_INDEX_REUSABLE_THREAD_POOL_H

#include <vector>
#include <cassert>
#include <iostream>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <pthread.h>
#include <sched.h>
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
    ~ReusableThread(){
        {
            std::unique_lock lock(mtx);
            terminalFlag=true;
        }
        cv.notify_all();
        thread.join();
    }

    void execute(std::function<void(void *)> _func, void *param = nullptr) {
        std::unique_lock lock(mtx);
        cv.wait(lock, [this]() {
            return !this->isWorking;
        });
        this->func = std::move(_func);
        this->param = param;
        isWorking = true;
        this->outerCV=nullptr;
        this->outerMtx=nullptr;
        this->outerCounter=nullptr;
        cv.notify_all();
    }

    void sync() {
        std::unique_lock lock(mtx);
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

    void execute(std::function<void(void *)> _func, void *param,std::atomic<int> *outerCounter, std::condition_variable *outerCV,std::mutex* outerMtx) {
        std::unique_lock lock(mtx);
        cv.wait(lock, [this]() {
            return !this->isWorking;
        });
        this->func = std::move(_func);
        this->param = param;
        this->outerCV=outerCV;
        this->outerMtx=outerMtx;
        this->outerCounter=outerCounter;
        isWorking = true;
        cv.notify_all();
    }

    void worker() {
        while (true) {
            std::function<void(void *)> task;
            {
                std::unique_lock lock(mtx);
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
                std::unique_lock lock(mtx);
                isWorking = false;
                cv.notify_all();
            }
            if(outerCV && outerCounter && outerMtx){
                int r = outerCounter->fetch_sub(1,std::memory_order_relaxed);
                assert(r>=1);
                if(r==1){
                    std::unique_lock lock(*outerMtx);
                    outerCV->notify_all();
                }
            }
        }
    }

    bool isWorking;
    bool terminalFlag;
    static uint32_t nCPU;
    static std::once_flag initFlag;
    void *param;
    std::thread thread;
    std::mutex mtx;
    std::function<void(void *)> func;
    std::condition_variable cv;
    // 下面是当计数为0通知外部
    std::atomic<int> *outerCounter=nullptr;
    std::condition_variable *outerCV=nullptr;
    std::mutex *outerMtx=nullptr;
};

class ReusableThreadPool {
public:
    ReusableThreadPool(int nThread):nThread(nThread) {
        assert(nThread>0);
        nCPU = std::thread::hardware_concurrency();
        assert(nCPU > 0);
        threads = (ReusableThread *) aligned_alloc(sizeof(ReusableThread), sizeof(ReusableThread) * nThread);
        assert(threads);
        for (int i = 0; i < nThread; ++i) {
            new(threads+i) ReusableThread(i%nCPU);
        }
    }
    ~ReusableThreadPool(){
        for(int i=0;i<nThread;++i){
            threads[i].setTerminal();
        }
        for(int i=0;i<nThread;++i){
            threads[i].~ReusableThread();
        }
        free(threads);
        threads= nullptr;
    }

    template<class T>
    void submitAll(int nCalled, std::function<void(void*)>func, T **params){
        assert(counter.load()==0);
        assert(nCalled<=nThread);
        assert(nCalled>0);
        counter.store(nCalled);
        for(int i=0;i<nCalled;++i){
            threads[i].execute(func,params[i],&counter,&cv,&mtx);
        }
    }
    void syncAll(){
        if(counter.load()==0){ return;}
        std::unique_lock lock(mtx);
        if(counter.load()==0){ return;}
        cv.wait(lock,[this]()->bool{
            return counter.load()==0;
        });
    }

protected:
    int nCPU;
    int nThread;
    ReusableThread *threads;
    std::atomic<int> counter;
    std::mutex mtx;
    std::condition_variable cv;
};

#endif //BI_INDEX_REUSABLE_THREAD_POOL_H
