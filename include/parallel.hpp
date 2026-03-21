//
// Created by xuyifei on 26-3-20.
//

#ifndef BI_INDEX_PARALLEL_HPP
#define BI_INDEX_PARALLEL_HPP

#include <iostream>
#include <vector>
#include <thread>
#include <atomic>
#include <functional>
#include <chrono>
#include <array>
#include <cassert>
#include <utility>
#define STANDALONE_ENABLE_CPU_BIND
#ifdef STANDALONE_ENABLE_CPU_BIND
#include <sched.h>
#include <unistd.h>
#include <sys/syscall.h>
#endif

// ============================================================================
//                         Work-Stealing Deque 实现
// ============================================================================

namespace parallel_ns {

// 无锁的双端队列，支持：
// - push_bottom: 只有拥有者线程可以调用
// - pop_bottom:  只有拥有者线程可以调用
// - pop_top:     其他线程可以调用（窃取）
    template <typename Job>
    struct Deque {
        using qidx = unsigned int;
        using tag_t = unsigned int;

        // 使用 std::atomic<age_t> 进行原子访问
        // 注意：需要显式对齐以确保 Clang 内联原子加载
        struct alignas(int64_t) age_t {
            tag_t tag;
            qidx top;
        };

        // 对齐以避免伪共享
        struct alignas(64) padded_job {
            std::atomic<Job*> job;
        };

        static constexpr int q_size = 1000;
        std::atomic<qidx> bot;
        std::atomic<age_t> age;
        std::array<padded_job, q_size> deq;

        Deque() : bot(0), age(age_t{0, 0}) {}

        // 向队列底部添加新任务（只有拥有者线程可以调用）
        bool push_bottom(Job* job) {
            auto local_bot = bot.load(std::memory_order_acquire);
            deq[local_bot].job.store(job, std::memory_order_release);
            local_bot += 1;
            if (local_bot == q_size) {
                std::cerr << "Error: scheduler queue overflow\n";
                std::abort();
            }
            bot.store(local_bot, std::memory_order_seq_cst);
            return (local_bot == 1);
        }

        // 从队列顶部弹出任务（其他线程可以调用，用于窃取）
        std::pair<Job*, bool> pop_top() {
            auto old_age = age.load(std::memory_order_acquire);
            auto local_bot = bot.load(std::memory_order_acquire);
            if (local_bot > old_age.top) {
                auto job = deq[old_age.top].job.load(std::memory_order_acquire);
                auto new_age = old_age;
                new_age.top = new_age.top + 1;
                if (age.compare_exchange_strong(old_age, new_age))
                    return {job, (local_bot == old_age.top + 1)};
                else
                    return {nullptr, (local_bot == old_age.top + 1)};
            }
            return {nullptr, true};
        }

        // 从队列底部弹出任务（只有拥有者线程可以调用）
        Job* pop_bottom() {
            Job* result = nullptr;
            auto local_bot = bot.load(std::memory_order_acquire);
            if (local_bot != 0) {
                local_bot--;
                bot.store(local_bot, std::memory_order_release);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                auto job = deq[local_bot].job.load(std::memory_order_acquire);
                auto old_age = age.load(std::memory_order_acquire);
                if (local_bot > old_age.top) {
                    result = job;
                } else {
                    age_t new_age = {old_age.tag + 1, local_bot};
                    if ((local_bot == old_age.top) &&
                        age.compare_exchange_strong(old_age, new_age))
                        result = job;
                    else {
                        bot.store(local_bot + 1, std::memory_order_relaxed);
                    }
                }
            }
            return result;
        }
    };

// ============================================================================
//                         Work-Stealing Job 实现
// ============================================================================

// 任务基类
    struct WorkStealingJob {
        WorkStealingJob() : done{false} {}
        virtual ~WorkStealingJob() = default;

        void operator()() {
            assert(done.load(std::memory_order_relaxed) == false);
            execute();
            done.store(true, std::memory_order_release);
        }

        [[nodiscard]] bool finished() const noexcept {
            return done.load(std::memory_order_acquire);
        }

        void wait() const noexcept {
            while (!finished())
                std::this_thread::yield();
        }

    protected:
        virtual void execute() = 0;
        std::atomic<bool> done;
    };

// 类型特定的任务实现
    template<typename F>
    struct JobImpl : WorkStealingJob {
        static_assert(std::is_invocable_v<F&>);
        explicit JobImpl(F& _f) : WorkStealingJob(), f(_f) {}
        void execute() override {
            f();
        }
    private:
        F& f;
    };

    template<typename F>
    JobImpl<F> make_job(F& f) { return JobImpl(f); }

// ============================================================================
//                         Scheduler 实现
// ============================================================================

    template <typename Job>
    struct scheduler {
        using worker_id_type = unsigned int;

    private:
        struct workerInfo {
            static constexpr worker_id_type UNINITIALIZED = std::numeric_limits<worker_id_type>::max();
            worker_id_type worker_id;
            scheduler* my_scheduler;

            workerInfo() : worker_id(UNINITIALIZED), my_scheduler(nullptr) {}
            workerInfo(std::size_t worker_id_, scheduler* s) : worker_id(worker_id_), my_scheduler(s) {}

            workerInfo& operator=(const workerInfo&) = delete;
            workerInfo(const workerInfo&) = delete;

            workerInfo& operator=(workerInfo&& w) noexcept {
                if (this != &w) {
                    worker_id = std::exchange(w.worker_id, UNINITIALIZED);
                    my_scheduler = std::exchange(w.my_scheduler, nullptr);
                }
                return *this;
            }

            workerInfo(workerInfo&& w) noexcept { *this = std::move(w); }
        };

        // 失败窃取次数后，线程会短暂休眠
        constexpr static size_t YIELD_FACTOR = 200;
        constexpr static size_t SLEEP_FACTOR = 200;

        static inline thread_local workerInfo worker_info{};

    public:
        const worker_id_type num_threads;

        static scheduler* get_current_scheduler() {
            return worker_info.my_scheduler;
        }

        explicit scheduler(size_t num_workers)
                : num_threads(num_workers),
                  num_deques(num_threads),
                  parent_worker_info(std::exchange(worker_info, workerInfo{0, this})),
                  deques(num_deques),
                  attempts(num_deques),
                  spawned_threads(),
                  finished_flag(false) {

            // 启动 num_threads 个工作线程
            for (worker_id_type i = 1; i < num_threads; ++i) {
#ifdef STANDALONE_ENABLE_CPU_BIND
                spawned_threads.emplace_back([&, i]() {
                worker_info = {i, this};
                bind_to_cpu(i);
                worker();
            });
#else
                spawned_threads.emplace_back([&, i]() {
                    worker_info = {i, this};
                    worker();
                });
#endif
            }
        }

        ~scheduler() {
            shutdown();
            worker_info = std::move(parent_worker_info);
        }

        // 将任务推入本地栈
        void spawn(Job* job) {
            int id = worker_id();
            deques[id].push_bottom(job);
        }

        // 等待条件满足
        template <typename F>
        void wait_until(F&& done, bool conservative = false) {
            if (conservative) {
                while (!done())
                    std::this_thread::yield();
            } else {
                do_work_until(std::forward<F>(done));
            }
        }

        // 从本地栈弹出任务
        Job* get_own_job() {
            auto id = worker_id();
            return deques[id].pop_bottom();
        }

        worker_id_type num_workers() { return num_threads; }
        worker_id_type worker_id() { return worker_info.worker_id; }

        bool finished() const noexcept {
            return finished_flag.load(std::memory_order_acquire);
        }

    private:
        // 对齐以避免伪共享
        struct alignas(128) attempt {
            size_t val;
        };

        int num_deques;
        workerInfo parent_worker_info;
        std::vector<Deque<Job>> deques;
        std::vector<attempt> attempts;
        std::vector<std::thread> spawned_threads;
        std::atomic<bool> finished_flag;

#ifdef STANDALONE_ENABLE_CPU_BIND
        void bind_to_cpu(int cpu_id) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(cpu_id, &mask);
        if (sched_setaffinity(0, sizeof(mask), &mask) == -1) {
            std::cerr << "Warning: Failed to bind thread to CPU " << cpu_id << std::endl;
        }
    }
#endif

        // 工作线程的主循环
        void worker() {
            while (!finished()) {
                Job* job = get_job([&]() { return finished(); });
                if (job) (*job)();
            }
            assert(finished());
        }

        // 执行任务直到条件满足
        template <typename F>
        void do_work_until(F&& done) {
            while (true) {
                Job* job = get_job(done);
                if (!job) return;
                (*job)();
            }
            assert(done());
        }

        // 获取任务：先尝试本地栈，然后随机窃取
        template <typename F>
        Job* get_job(F&& break_early) {
            if (break_early()) return nullptr;
            Job* job = get_own_job();
            if (job) return job;
            else job = steal_job(std::forward<F>(break_early));
            return job;
        }

        // 通过随机窃取获取任务
        template<typename F>
        Job* steal_job(F&& break_early) {
            size_t id = worker_id();
            do {
                for (size_t i = 0; i <= YIELD_FACTOR * num_deques; i++) {
                    if (break_early()) return nullptr;
                    Job* job = try_steal(id);
                    if (job) return job;
                }
                std::this_thread::sleep_for(std::chrono::nanoseconds(num_deques * 100));
            } while (!break_early());
            return nullptr;
        }

        Job* try_steal(size_t id) {
            // 使用哈希获取"随机"目标
            size_t target = (hash(id) + hash(attempts[id].val)) % num_deques;
            attempts[id].val++;
            auto [job, empty] = deques[target].pop_top();
            return job;
        }

        size_t hash(size_t x) {
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9;
            x = (x ^ (x >> 27)) * 0x94d049bb133111eb;
            return x ^ (x >> 31);
        }

        void shutdown() {
            finished_flag.store(true, std::memory_order_release);
            for (auto& t : spawned_threads) {
                if (t.joinable()) t.join();
            }
        }
    };

// ============================================================================
//                         parallel_for 实现
// ============================================================================

    class fork_join_scheduler {
        using Job = WorkStealingJob;
        using scheduler_t = scheduler<Job>;

    public:
        // 并行执行两个任务
        template <typename L, typename R>
        static void pardo(scheduler_t& sched, L&& left, R&& right, bool conservative = false) {
            auto execute_right = [&]() { std::forward<R>(right)(); };
            auto right_job = make_job(execute_right);
            sched.spawn(&right_job);
            std::forward<L>(left)();
            if (Job* job = sched.get_own_job(); job != nullptr) {
                assert(job == &right_job);
                execute_right();
            }
            else {
                auto done = [&]() { return right_job.finished(); };
                sched.wait_until(done, conservative);
                assert(right_job.finished());
            }
        }

        // 并行循环
        template <typename F>
        static void parfor(scheduler_t& sched, size_t start, size_t end, F&& f,
                           size_t granularity = 0, bool conservative = false) {
            if (end <= start) return;
            if (granularity == 0) {
                size_t done = get_granularity(start, end, f);
                granularity = std::max(done, (end - start) / static_cast<size_t>(128 * sched.num_threads));
                start += done;
            }
            parfor_(sched, start, end, f, granularity, conservative);
        }

    private:
        // 自动计算粒度
        template <typename F>
        static size_t get_granularity(size_t start, size_t end, F& f) {
            size_t done = 0;
            size_t sz = 1;
            unsigned long long int ticks = 0;
            do {
                sz = std::min(sz, end - (start + done));
                auto tstart = std::chrono::steady_clock::now();
                for (size_t i = 0; i < sz; i++) f(start + done + i);
                auto tstop = std::chrono::steady_clock::now();
                ticks = static_cast<unsigned long long int>(std::chrono::duration_cast<
                        std::chrono::nanoseconds>(tstop - tstart).count());
                done += sz;
                sz *= 2;
            } while (ticks < 1000 && done < (end - start));
            return done;
        }

        // 递归分治实现
        template <typename F>
        static void parfor_(scheduler_t& sched, size_t start, size_t end, F& f,
                            size_t granularity, bool conservative) {
            if ((end - start) <= granularity)
                for (size_t i = start; i < end; i++) f(i);
            else {
                size_t n = end - start;
                // 使用 9/16 分割，避免 2 的幂次导致的缓存冲突
                size_t mid = (start + (9 * (n + 1)) / 16);
                pardo(sched,
                      [&]() { parfor_(sched, start, mid, f, granularity, conservative); },
                      [&]() { parfor_(sched, mid, end, f, granularity, conservative); },
                      conservative);
            }
        }
    };

// 初始化工作线程数
    inline unsigned int init_num_workers() {
        if (const auto env_p = std::getenv("PARLAY_NUM_THREADS")) {
            return std::stoi(env_p);
        } else {
            return std::thread::hardware_concurrency();
        }
    }

// 前向声明
    inline scheduler<WorkStealingJob>& get_current_scheduler();

// 获取当前调度器
    inline scheduler<WorkStealingJob>* get_scheduler_ptr() {
        return scheduler<WorkStealingJob>::get_current_scheduler();
    }

    inline size_t num_workers() {
        auto* sched = get_scheduler_ptr();
        if (sched == nullptr) {
            static thread_local scheduler<WorkStealingJob> local_scheduler(init_num_workers());
            return local_scheduler.num_workers();
        }
        return sched->num_workers();
    }

    inline size_t worker_id() {
        auto* sched = get_scheduler_ptr();
        if (sched == nullptr) {
            return 0;
        }
        return sched->worker_id();
    }

// parallel_for 主接口
    template <typename F>
    inline void parallel_for(size_t start, size_t end, F&& f, long granularity = 0,
                             bool conservative = false) {
        static_assert(std::is_invocable_v<F&, size_t>);

        if (start + 1 == end) {
            f(start);
        }
        else if ((end - start) <= static_cast<size_t>(granularity)) {
            for (size_t i = start; i < end; i++) f(i);
        }
        else if (end > start) {
            auto* sched = get_scheduler_ptr();
            if (sched == nullptr) {
                static thread_local scheduler<WorkStealingJob> local_scheduler(init_num_workers());
                sched = &local_scheduler;
            }
            fork_join_scheduler::parfor(*sched, start, end,
                                        std::forward<F>(f), static_cast<size_t>(granularity), conservative);
        }
    }

} // namespace parallel_ns

#endif //BI_INDEX_PARALLEL_HPP
