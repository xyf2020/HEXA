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
#include <cstdint>
#include <climits>
#include <type_traits>

#define STANDALONE_ENABLE_CPU_BIND

#ifdef STANDALONE_ENABLE_CPU_BIND
#include <sched.h>
#include <unistd.h>
#include <sys/syscall.h>
#endif

#ifndef STANDALONE_INLINE
#if defined(__GNUC__) || defined(__clang__)
#define STANDALONE_INLINE inline __attribute__((__always_inline__))
#elif defined(_MSC_VER)
#define STANDALONE_INLINE __forceinline
#else
#define STANDALONE_INLINE inline
#endif
#endif

// ============================================================================
//                         配置选项
// ============================================================================

#ifndef STANDALONE_ELASTIC_PARALLELISM
#define STANDALONE_ELASTIC_PARALLELISM true
#endif

#ifndef STANDALONE_ELASTIC_STEAL_TIMEOUT
#define STANDALONE_ELASTIC_STEAL_TIMEOUT 20000
#endif

// ============================================================================
//                         原子等待实现（带 Contention Table）
// ============================================================================

#if defined(__linux__) && !defined(__NO_FUTEX)

#include <unistd.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <time.h>

namespace parallel_ns {
    namespace internal {

        struct alignas(64) contended_t {
            int waiters = 0;
            std::int32_t version = 0;
        };

        inline contended_t* __contention(volatile void const* p) {
            static contended_t contention[256];
            return contention + ((uintptr_t)p & 255);
        }

        template <class Tp>
        void atomic_wait(const std::atomic<Tp>* a, Tp val) {
            if (__builtin_expect(a->load(std::memory_order_acquire) != val, 1))
                return;

            for (int i = 0; i < 16; ++i) {
                if (a->load(std::memory_order_acquire) != val)
                    return;
                if (i < 12) {
#if defined(__x86_64__)
                    __asm__ volatile("pause" ::: "memory");
#elif defined(__aarch64__)
                    __asm__ volatile("yield" ::: "memory");
#endif
                } else {
                    std::this_thread::yield();
                }
            }

            while (a->load(std::memory_order_acquire) == val) {
                auto* const c = __contention(a);
                __atomic_fetch_add(&c->waiters, 1, __ATOMIC_RELAXED);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                auto const version = __atomic_load_n(&c->version, __ATOMIC_RELAXED);
                if (a->load(std::memory_order_acquire) == val) {
                    constexpr timespec timeout = {2, 0};
                    syscall(SYS_futex, &c->version, FUTEX_WAIT_PRIVATE, version, &timeout, 0, 0);
                }
                __atomic_fetch_sub(&c->waiters, 1, __ATOMIC_RELAXED);
            }
        }

        template <class Tp>
        void atomic_notify_one(std::atomic<Tp>* a) {
            auto* const c = __contention(a);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (0 != __atomic_load_n(&c->waiters, __ATOMIC_RELAXED)) {
                __atomic_fetch_add(&c->version, 1, __ATOMIC_RELAXED);
                syscall(SYS_futex, &c->version, FUTEX_WAKE_PRIVATE, 1, 0, 0, 0);
            }
        }

        template <class Tp>
        void atomic_notify_all(std::atomic<Tp>* a) {
            auto* const c = __contention(a);
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (0 != __atomic_load_n(&c->waiters, __ATOMIC_RELAXED)) {
                __atomic_fetch_add(&c->version, 1, __ATOMIC_RELAXED);
                syscall(SYS_futex, &c->version, FUTEX_WAKE_PRIVATE, INT_MAX, 0, 0, 0);
            }
        }

    } // namespace internal
} // namespace parallel_ns

#else

namespace parallel_ns {
namespace internal {

template <class Tp>
void atomic_wait(const std::atomic<Tp>* a, Tp val) {
    while (a->load(std::memory_order_acquire) == val) {
        std::this_thread::yield();
    }
}

template <class Tp>
void atomic_notify_one(std::atomic<Tp>*) {}

template <class Tp>
void atomic_notify_all(std::atomic<Tp>*) {}

} // namespace internal
} // namespace parallel_ns

#endif

// ============================================================================
//                         Work-Stealing Deque 实现
// ============================================================================

namespace parallel_ns {

    template <typename Job>
    struct Deque {
        using qidx = unsigned int;
        using tag_t = unsigned int;

        struct alignas(int64_t) age_t {
            tag_t tag;
            qidx top;
        };

        struct alignas(64) padded_job {
            std::atomic<Job*> job;
        };

        static constexpr int q_size = 1000;
        std::atomic<qidx> bot;
        std::atomic<age_t> age;
        std::array<padded_job, q_size> deq;

        Deque() : bot(0), age(age_t{0, 0}) {}

        bool push_bottom(Job* job) {
            auto local_bot = bot.load(std::memory_order_acquire);
            deq[local_bot].job.store(job, std::memory_order_release);
            local_bot += 1;
            if (local_bot == q_size) {
                std::cerr << "internal error: scheduler queue overflow\n";
                std::abort();
            }
            bot.store(local_bot, std::memory_order_seq_cst);
            return (local_bot == 1);
        }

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

        Job* pop_bottom() {
            Job* result = nullptr;
            auto local_bot = bot.load(std::memory_order_acquire);
            if (local_bot != 0) {
                local_bot--;
                bot.store(local_bot, std::memory_order_release);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                auto job = deq[local_bot].job.load(std::memory_order_acquire);
                auto old_age = age.load(std::memory_order_acquire);
                if (local_bot > old_age.top)
                    result = job;
                else {
                    bot.store(0, std::memory_order_release);
                    auto new_age = age_t{old_age.tag + 1, 0};
                    if ((local_bot == old_age.top) &&
                        age.compare_exchange_strong(old_age, new_age))
                        result = job;
                    else {
                        age.store(new_age, std::memory_order_seq_cst);
                        result = nullptr;
                    }
                }
            }
            return result;
        }
    };

// ============================================================================
//                         Work-Stealing Job 实现
// ============================================================================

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

    template<typename F>
    struct JobImpl : WorkStealingJob {
        static_assert(std::is_invocable_v<F&>);
        explicit JobImpl(F& _f) : WorkStealingJob(), f(_f) {}
        void execute() override { f(); }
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

        constexpr static size_t YIELD_FACTOR = 200;
        constexpr static size_t SLEEP_FACTOR = 200;
        constexpr static std::chrono::microseconds STEAL_TIMEOUT{STANDALONE_ELASTIC_STEAL_TIMEOUT};

        static inline thread_local workerInfo worker_info{};

    public:
        const worker_id_type num_threads;

        static scheduler* get_current_scheduler() {
            return worker_info.my_scheduler;
        }

        explicit scheduler(size_t num_workers)
                : num_threads(num_workers),
                  num_deques(num_threads),
#if STANDALONE_ELASTIC_PARALLELISM
                  num_awake_workers(num_threads),
#endif
                  parent_worker_info(std::exchange(worker_info, workerInfo{0, this})),
                  deques(num_deques),
                  attempts(num_deques),
                  spawned_threads(),
                  finished_flag(false) {

#ifdef STANDALONE_ENABLE_CPU_BIND
            bind_to_cpu(0);
#endif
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

        void spawn(Job* job) {
            int id = worker_id();
            [[maybe_unused]] bool first = deques[id].push_bottom(job);
#if STANDALONE_ELASTIC_PARALLELISM
            if (first) wake_up_a_worker();
#endif
        }

        template <typename F>
        void wait_until(F&& done, bool conservative = false) {
            if (conservative) {
                while (!done())
                    std::this_thread::yield();
            } else {
                do_work_until(std::forward<F>(done));
            }
        }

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
        struct alignas(128) attempt {
            size_t val;
        };

        int num_deques;
#if STANDALONE_ELASTIC_PARALLELISM
        std::atomic<size_t> num_awake_workers;
#endif
        workerInfo parent_worker_info;
        std::vector<Deque<Job>> deques;
        std::vector<attempt> attempts;
        std::vector<std::thread> spawned_threads;
        std::atomic<int> finished_flag;

#if STANDALONE_ELASTIC_PARALLELISM
        std::atomic<std::int32_t> wake_up_counter{0};
        std::atomic<size_t> num_finished_workers{0};
#endif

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

        void worker() {
#if STANDALONE_ELASTIC_PARALLELISM
            wait_for_work();
#endif
            while (!finished()) {
                Job* job = get_job([&]() { return finished(); }, STANDALONE_ELASTIC_PARALLELISM);
                if (job) (*job)();
#if STANDALONE_ELASTIC_PARALLELISM
                else if (!finished()) {
                    wait_for_work();
                }
#endif
            }
            assert(finished());
#if STANDALONE_ELASTIC_PARALLELISM
            num_finished_workers.fetch_add(1);
#endif
        }

        template <typename F>
        void do_work_until(F&& done) {
            while (true) {
                Job* job = get_job(done, false);
                if (!job) return;
                (*job)();
            }
            assert(done());
        }

        template <typename F>
        Job* get_job(F&& break_early, bool timeout) {
            if (break_early()) return nullptr;
            Job* job = get_own_job();
            if (job) return job;
            else job = steal_job(std::forward<F>(break_early), timeout);
            return job;
        }

        template<typename F>
        Job* steal_job(F&& break_early, bool timeout) {
            size_t id = worker_id();
            const auto start_time = std::chrono::steady_clock::now();
            do {
                for (size_t i = 0; i <= YIELD_FACTOR * num_deques; i++) {
                    if (break_early()) return nullptr;
                    Job* job = try_steal(id);
                    if (job) return job;
                }
                std::this_thread::sleep_for(std::chrono::nanoseconds(num_deques * 100));
            } while (!timeout || std::chrono::steady_clock::now() - start_time < STEAL_TIMEOUT);
            return nullptr;
        }

        Job* try_steal(size_t id) {
            size_t target = (hash(id) + hash(attempts[id].val)) % num_deques;
            attempts[id].val++;
            auto [job, empty] = deques[target].pop_top();
#if STANDALONE_ELASTIC_PARALLELISM
            if (!empty) wake_up_a_worker();
#endif
            return job;
        }

#if STANDALONE_ELASTIC_PARALLELISM
        void wake_up_a_worker() {
            if (num_awake_workers.load(std::memory_order_acquire) < num_threads) {
                wake_up_counter.fetch_add(1);
                internal::atomic_notify_one(&wake_up_counter);
            }
        }

        void wake_up_all_workers() {
            if (num_awake_workers.load(std::memory_order_acquire) < num_threads) {
                wake_up_counter.fetch_add(1);
                internal::atomic_notify_all(&wake_up_counter);
            }
        }

        void wait_for_work() {
            num_awake_workers.fetch_sub(1);
            internal::atomic_wait(&wake_up_counter, wake_up_counter.load());
            num_awake_workers.fetch_add(1);
        }
#endif

        size_t hash(uint64_t x) {
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            x = x ^ (x >> 31);
            return static_cast<size_t>(x);
        }

        void shutdown() {
            finished_flag.store(true, std::memory_order_release);
#if STANDALONE_ELASTIC_PARALLELISM
            while (num_finished_workers.load() < num_threads - 1) {
                wake_up_all_workers();
                std::this_thread::yield();
            }
#endif
            for (worker_id_type i = 1; i < num_threads; ++i) {
                spawned_threads[i - 1].join();
            }
        }
    };

// ============================================================================
//                         fork_join_scheduler 实现
// ============================================================================

    class fork_join_scheduler {
        using Job = WorkStealingJob;
        using scheduler_t = scheduler<Job>;

    public:
        template <typename L, typename R>
        STANDALONE_INLINE static void pardo(scheduler_t& sched, L&& left, R&& right, bool conservative = false) {
            auto right_job = make_job(right);
            sched.spawn(&right_job);
            std::forward<L>(left)();
            if (const Job* job = sched.get_own_job(); job != nullptr) {
                assert(job == &right_job);
                right();
            }
            else {
                auto done = [&]() { return right_job.finished(); };
                sched.wait_until(done, conservative);
                assert(right_job.finished());
            }
        }

        template <typename F>
        STANDALONE_INLINE static void parfor(scheduler_t& sched, size_t start, size_t end, F&& f,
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

        template <typename F>
        static void parfor_(scheduler_t& sched, size_t start, size_t end, F& f,
                            size_t granularity, bool conservative) {
            if ((end - start) <= granularity)
                for (size_t i = start; i < end; i++) f(i);
            else {
                size_t n = end - start;
                size_t mid = (start + (9 * (n + 1)) / 16);
                pardo(sched,
                      [&]() { parfor_(sched, start, mid, f, granularity, conservative); },
                      [&]() { parfor_(sched, mid, end, f, granularity, conservative); },
                      conservative);
            }
        }
    };

// ============================================================================
//                         parallel_for 接口
// ============================================================================

    STANDALONE_INLINE unsigned int init_num_workers() {
        if (const auto env_p = std::getenv("PARLAY_NUM_THREADS")) {
            return std::stoi(env_p);
        } else {
            return std::thread::hardware_concurrency();
        }
    }

    using scheduler_type = scheduler<WorkStealingJob>;

    extern inline scheduler_type& get_current_scheduler() {
        auto current_scheduler = scheduler_type::get_current_scheduler();
        if (current_scheduler == nullptr) {
            static thread_local scheduler_type local_scheduler(init_num_workers());
            return local_scheduler;
        }
        return *current_scheduler;
    }

    STANDALONE_INLINE size_t num_workers() {
        return get_current_scheduler().num_workers();
    }

    STANDALONE_INLINE size_t worker_id() {
        return get_current_scheduler().worker_id();
    }

    template <typename F>
    STANDALONE_INLINE void parallel_for(size_t start, size_t end, F&& f, long granularity = 0,
                                        bool conservative = false) {
        static_assert(std::is_invocable_v<F&, size_t>);

        if (start + 1 == end) {
            f(start);
        }
        else if ((end - start) <= static_cast<size_t>(granularity)) {
            for (size_t i = start; i < end; i++) f(i);
        }
        else if (end > start) {
            fork_join_scheduler::parfor(get_current_scheduler(), start, end,
                                        std::forward<F>(f), static_cast<size_t>(granularity), conservative);
        }
    }

    template <typename Lf, typename Rf>
    inline void par_do(Lf&& left, Rf&& right, bool conservative = false) {
        static_assert(std::is_invocable_v<Lf&&>);
        static_assert(std::is_invocable_v<Rf&&>);
        return fork_join_scheduler::pardo(get_current_scheduler(),
                                          std::forward<Lf>(left), std::forward<Rf>(right), conservative);
    }

} // namespace parallel_ns

#endif //BI_INDEX_PARALLEL_HPP
