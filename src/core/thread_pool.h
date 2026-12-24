#pragma once
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <immintrin.h>
#ifdef _WIN32
#include <windows.h>
#endif

namespace fnx {
    namespace detail {

        // Persistent worker pool. Threads are created once and reused for every
        // parallel region. Dispatch = bump generation + notify; completion = atomic
        // countdown. Bounded spin first (FNX_POOL_SPIN), then condvar sleep.
        class WorkPool {
        public:
            WorkPool() = default;
            ~WorkPool() { shutdown(); }
            WorkPool(const WorkPool&) = delete;
            WorkPool& operator=(const WorkPool&) = delete;

            void ensure(int n) {
                if (n <= n_) return;
                shutdown();
                start(n);
            }

            // P11-G5: keep workers polling until now+us instead of parking on
            // the condvar after the fixed PAUSE budget. Strata's expert pool
            // stays hot across the whole decode loop (pool.cpp spins between
            // layers); our fixed 20000-pause budget (~150 us) cannot cover the
            // 1-2 ms inter-layer gap, so every layer paid a 2-20 ms wake
            // (the "pool: slow wake" log line, 46 ms/token measured).
            // Callers re-arm it per service call; when the loop stops the
            // hold expires and workers park normally - idle stays free.
            void keep_hot(int64_t us) {
                if (n_ == 0) return;
                const int64_t t = now_ns() + us * 1000;
                if (t > hot_ns_.load(std::memory_order_relaxed))
                    hot_ns_.store(t, std::memory_order_relaxed);
            }

            template <class F>
            void run(int nth, F& f) {
                if (nth <= 0) return;
                if (n_ == 0 || in_worker()) {
                    for (int i = 0; i < nth; ++i) f(i, nth);
                    return;
                }
                if (nth > n_) ensure(nth);

                std::function<void(int, int)> target = [&](int tid, int nn) { f(tid, nn); };
                fn_ = &target;
                nth_ = nth;
                const int64_t t_disp = now_ns();
                {
                    std::lock_guard<std::mutex> lk(m_);
                    remaining_.store(n_, std::memory_order_relaxed);
                    // MUST precede the gen bump. A spinning worker observes gen_ within
                    // ns and would otherwise read the previous region's disp_ns_ (or 0
                    // at startup, giving a "wake" equal to system uptime). The release
                    // on gen_ orders this store for every acquire-loader.
                    disp_ns_.store(t_disp, std::memory_order_relaxed);
                    gen_.fetch_add(1, std::memory_order_release);
                }
                cv_work_.notify_all();

                const int kspin = spin_count();
                int spins = 0;
                while (remaining_.load(std::memory_order_acquire) != 0) {
                    if (++spins < kspin) { _mm_pause(); continue; }
                    std::unique_lock<std::mutex> lk(m_);
                    cv_done_.wait(lk, [&] {
                        return remaining_.load(std::memory_order_acquire) == 0;
                        });
                    break;
                }
                fn_ = nullptr;

                // Wake-latency probe: how long the SLOWEST worker took to start.
                // Only prints on a tail event, rate-limited, to stderr (captured by
                // the > run.out.txt 2>&1 redirect). 2 ms is ~4x a normal region.
                int64_t w = 0;
                for (int i = 0; i < nth && i < 64; ++i) {
                    const int64_t v = wake_[i * 8].load(std::memory_order_relaxed);
                    if (v > w) w = v;
                }
                const int64_t region_ns = now_ns() - t_disp;
                if (w > region_ns) w = region_ns;   // a wake cannot exceed its own region
                if (w > 2000000) {
                    static std::atomic<int> nrep{ 0 };
                    if (nrep.fetch_add(1) < 60)
                        fprintf(stderr, "pool: slow wake %.2f ms (nth=%d spin=%d region=%.2f ms)\n",
                            (double)w / 1e6, nth, kspin,
                            (double)(now_ns() - t_disp) / 1e6);
                }
            }

        private:
            // kSpin=0 was measured 2026-11-22 on an UNPINNED pool, where idle spin stole
            // boost/bandwidth from the main thread. With CORE-PIN each worker owns a
            // logical CPU and the host owns core 0, so that premise no longer holds.
            // Default stays 0 for A/B; FNX_POOL_SPIN=N re-measures it.
            static int spin_count() {
                static int v = -1;
                if (v < 0) {
                    const char* e = getenv("FNX_POOL_SPIN");
                    // MEASURED 2026-12-13, 32 decode steps x 4 arms, same model:
                    //   spin      wakes  wall mean  median  dense   t/s
                    //   0           7      76.3     75.8    25.6   13.10
                    //   2000        6      74.0     73.7    26.3   13.52
                    //   20000       2      71.3     69.3    26.1   14.04   <- default
                    //   200000      0      71.3     71.4    26.5   14.02
                    // 2000 (~15 us) only bridged phaseA->phaseB; the pool serves
                    // many more regions than MoE, so workers parked between them
                    // and the slowest wake reached 16.4 ms. 20000 (~150 us)
                    // covers the inter-region gaps. 200000 clears the last two
                    // wakes (2.4 / 3.1 ms) but costs +0.4 ms dense on EVERY
                    // step, cancelling the gain. FNX_POOL_SPIN=N re-measures.
                    int n = (e && *e) ? atoi(e) : 20000;
                    if (n < 0) n = 0;
                    if (n > 200000) n = 200000;
                    v = n;
                }
                return v;
            }

            static int64_t now_ns() {
                return std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count();
            }

            static bool& worker_flag() { thread_local bool v = false; return v; }
            static bool  in_worker() { return worker_flag(); }

#ifdef _WIN32
            // One logical processor per physical core; core 0 left for the caller.
            // <=64 logical CPUs => single processor group, GroupMask[0] is enough.
            static std::vector<DWORD_PTR> core_masks() {
                std::vector<DWORD_PTR> out;
                DWORD len = 0;
                GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
                if (!len) return out;
                std::vector<char> buf(len);
                if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
                    (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data(), &len))
                    return out;
                size_t off = 0;
                while (off < len) {
                    auto* p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
                    if (p->Relationship == RelationProcessorCore) {
                        const KAFFINITY m = p->Processor.GroupMask[0].Mask;
                        if (m) out.push_back(m & (~(m - 1)));       // lowest set bit
                    }
                    off += p->Size;
                }
                // Reserve the LAST core for the host: host_mask(mode 2/3) picks the same
                // one. Previously workers took cores 1..N-1 and the host took core N-1
                // too, so host and worker N-2 shared a physical core -- which is why
                // POOL_SPIN>0 cost +2.9 ms on dense. 12 cores -> workers 0..10, host 11.
                if (!out.empty()) out.pop_back();
                return out;
            }
            // FNX_HOST_CORE: off (default) | first | last | sibling
            // MEASURED 2026-11-24: 'first' (core 0, one logical CPU) cost +22 ms/token
            // on dense -- h2d, launch and d2h all rose. Core 0 carries the Windows
            // timer/DPC load and a 1-CPU hard mask cannot migrate off it.
            // 'last'    = highest-indexed core, one logical CPU (Strata HOST_CORE=last)
            // 'sibling' = BOTH logical CPUs of the highest core, so the host can use
            //             the other SMT thread when one is busy.
            static int host_core_mode() {
                const char* e = getenv("FNX_HOST_CORE");
                // MEASURED: 'first' (core 0, 1 logical CPU) cost +22 ms/token on dense.
                // 'last' == 'off' on calm wall, 0 storm steps. Default 'last'.
                if (!e || !*e) return 2;
                if (!strcmp(e, "off"))     return 0;
                if (!strcmp(e, "first"))   return 1;
                if (!strcmp(e, "last"))    return 2;
                if (!strcmp(e, "sibling")) return 3;
                return 0;
            }
            static DWORD_PTR host_mask(int mode) {
                if (mode == 0) return 0;
                DWORD len = 0;
                GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
                if (!len) return 0;
                std::vector<char> buf(len);
                if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
                    (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data(), &len))
                    return 0;
                DWORD_PTR first = 0, last = 0, lastfull = 0;
                size_t off = 0;
                while (off < len) {
                    auto* p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
                    if (p->Relationship == RelationProcessorCore) {
                        const KAFFINITY m = p->Processor.GroupMask[0].Mask;
                        if (m) {
                            if (!first) first = m & (~(m - 1));
                            last = m & (~(m - 1));
                            lastfull = (DWORD_PTR)m;
                        }
                    }
                    off += p->Size;
                }
                if (mode == 1) return first;
                if (mode == 2) return last;
                return lastfull;
            }
            static bool core_pin_wanted() {
                const char* e = getenv("FNX_CORE_PIN");
                return !(e && e[0] == '0');
            }
#endif
            void start(int n) {
                n_ = n;
                stop_.store(false, std::memory_order_relaxed);
                gen_.store(0, std::memory_order_relaxed);
                remaining_.store(0, std::memory_order_relaxed);
                fn_ = nullptr;
                nth_ = 0;
                th_.reserve((size_t)n);
#ifdef _WIN32
                const bool pin = core_pin_wanted();
                if (pin) {
                    const DWORD_PTR hm = host_mask(host_core_mode());
                    if (hm) SetThreadAffinityMask(GetCurrentThread(), hm);
                }
                const std::vector<DWORD_PTR> cm = pin ? core_masks()
                    : std::vector<DWORD_PTR>{};
                for (int i = 0; i < n; ++i) th_.emplace_back([this, i, cm] {
                    if (i < (int)cm.size())
                        SetThreadAffinityMask(GetCurrentThread(), cm[i]);
                    worker(i);
                    });
#else
                for (int i = 0; i < n; ++i) th_.emplace_back([this, i] { worker(i); });
#endif
            }

            void shutdown() {
                if (n_ == 0) { th_.clear(); return; }
                {
                    std::lock_guard<std::mutex> lk(m_);
                    stop_.store(true, std::memory_order_relaxed);
                    gen_.fetch_add(1, std::memory_order_release);
                }
                cv_work_.notify_all();
                for (auto& t : th_) if (t.joinable()) t.join();
                th_.clear();
                n_ = 0;
                fn_ = nullptr;
                nth_ = 0;
            }

            void worker(int tid) {
                worker_flag() = true;
                const int kspin = spin_count();
                uint64_t seen = 0;
                for (;;) {
                    uint64_t g = gen_.load(std::memory_order_acquire);
                    int spins = 0;
                    while (g == seen && !stop_.load(std::memory_order_relaxed)) {
                        if (++spins < kspin) {
                            // Pure PAUSE only. yield() = SwitchToThread() = a kernel
                            // transition; 1900 of them per worker per region x 96
                            // regions x 11 workers = ~2M syscalls/token. Measured
                            // 2026-11-28: cpu/step 200->900 ms, MoE 27->34 ms,
                            // decode 14.5->12.0 t/s. 2000 pauses ~15 us covers the
                            // phaseA->phaseB gap; longer gaps park on the condvar.
                            _mm_pause();
                            g = gen_.load(std::memory_order_acquire);
                        }
                        else if (now_ns() < hot_ns_.load(std::memory_order_acquire)) {
                            // Hot hold armed by a client (see keep_hot): poll
                            // instead of parking. PAUSE only, see above.
                            _mm_pause();
                            g = gen_.load(std::memory_order_acquire);
                        }
                        else {
                            std::unique_lock<std::mutex> lk(m_);
                            cv_work_.wait(lk, [&] {
                                return gen_.load(std::memory_order_acquire) != seen
                                    || stop_.load(std::memory_order_relaxed);
                                });
                            g = gen_.load(std::memory_order_acquire);
                        }
                    }
                    if (stop_.load(std::memory_order_relaxed)) return;
                    seen = g;

                    if (tid < 64)   // dispatch -> this worker started; own cache line
                        wake_[tid * 8].store(
                            now_ns() - disp_ns_.load(std::memory_order_relaxed),
                            std::memory_order_relaxed);

                    auto* f = fn_;
                    const int nn = nth_;
                    if (f && tid < nn) (*f)(tid, nn);

                    if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard<std::mutex> lk(m_);
                        cv_done_.notify_one();
                    }
                }
            }

            int n_ = 0;
            int nth_ = 0;
            std::vector<std::thread> th_;
            std::function<void(int, int)>* fn_ = nullptr;
            std::atomic<uint64_t> gen_{ 0 };
            std::atomic<int>      remaining_{ 0 };
            std::atomic<bool>     stop_{ false };
            std::atomic<int64_t>  disp_ns_{ 0 };
            std::atomic<int64_t>  hot_ns_{ 0 };
            // One 64-byte line per worker: plain stores, no CAS, no shared-line storm
            // next to gen_/remaining_/stop_.
            alignas(64) std::atomic<int64_t> wake_[64 * 8]{};
            std::mutex m_;
            std::condition_variable cv_work_, cv_done_;
        };

        inline WorkPool& work_pool() { static WorkPool p; return p; }

    } // namespace detail

    template <class F>
    inline void parallel_for(int nth, F&& f) {
        if (nth <= 0) return;
        if (nth == 1) { f(0, 1); return; }
        detail::work_pool().ensure(nth);
        detail::work_pool().run(nth, f);
    }

    // Arm the hot hold for the shared pool (see WorkPool::keep_hot).
    inline void pool_keep_hot(int64_t us) { detail::work_pool().keep_hot(us); }

} // namespace fnx