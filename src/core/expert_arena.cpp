#include "expert_arena.h"
#include "log.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <string>

#pragma comment(lib, "psapi.lib")

// expert_arena.cpp is plain C++ but the project links cudart. Set
// FNX_HAVE_CUDA=0 in the preprocessor definitions if this file ever lands
// in a target that does not.
#ifndef FNX_HAVE_CUDA
#define FNX_HAVE_CUDA 1
#endif
#if FNX_HAVE_CUDA
#include <cuda_runtime.h>
// Declares fnx::cuda::native_available() (gemv_quant.cuh:23). The header uses
// cudaStream_t but includes only cstdint/cstddef/mma.h, so it must follow
// cuda_runtime.h. Same relative spelling as forward.cpp:8.
#include "../cuda/gemv_quant.cuh"
#endif

// MUST be after the #ifndef FNX_HAVE_CUDA block above: an undefined macro in
// #if evaluates to 0, so guarding this include earlier silently skipped it
// while the function body below still compiled -> C2065 on every DXGI type.
// windows.h is already included above, which dxgi1_4.h requires.
#if FNX_HAVE_CUDA && defined(_WIN32)
#include <dxgi1_4.h>
#endif

namespace fnx {

    // ---------------- env helpers ----------------
    static int env_int(const char* k, int def) {
        const char* e = getenv(k);
        return (e && *e) ? atoi(e) : def;
    }
    static bool arena_lock_wanted() {
        static int v = -1;
        // Measured 2026-11-24: locking all 48 GiB gives +14.7% CPU expert
        // bandwidth for ~25 tokens, then -39% and 127-156 ms tokens, because
        // Windows trims everything else instead (d2h +1.19 ms, 31/32 steps).
        // MEASURED again: decode faults +32/token, ws flat, in every arm. Nothing to
        // protect. Locking 48 GiB cost +22 ms via host placement, 6 GiB was neutral.
        if (v < 0) v = env_int("FNX_ARENA_LOCK", 0);
        return v != 0;
    }
    // GiB of the arena to lock when FNX_ARENA_LOCK=1. 0 = all (old behaviour).
    static size_t arena_lock_budget() {
        const int gib = env_int("FNX_ARENA_LOCK_GIB", 0);
        return gib <= 0 ? 0 : (size_t)gib * 1024ull * 1024 * 1024;
    }
    static bool arena_large_wanted() {
        static int v = -1;
        if (v < 0) v = env_int("FNX_ARENA_LARGE_PAGES", 0);
        return v != 0;
    }
    static size_t arena_slice_bytes() {
        int mib = env_int("FNX_ARENA_SLICE_MIB", 64);
        if (mib < 4)    mib = 4;
        if (mib > 1024) mib = 1024;
        return (size_t)mib * 1024 * 1024;
    }
    static size_t arena_reg_budget() {
        // DEFAULT 9 GiB. MEASURED ladder, same binary: 6356 / 8412 / 9856 /
        // 10818 MB all give resident=3.51 GB and KL 0.052471 (identical to
        // unpinned). Every run with reg_fails=1 lost ALL later device
        // allocation -- one refused registration poisons WDDM (Strata #243).
        // 9 GiB stays under the observed 11.6-14 GiB refusal point.
        // getenv, not env_int: an explicit =0 must still disable.
        int gib = 10;
        if (const char* e = getenv("FNX_ARENA_PIN_GIB")) {
            const int v = atoi(e);
            if (v >= 0 && v <= 64) gib = v;
        }
        if (gib <= 0) return 0;
        return (size_t)gib * 1024 * 1024 * 1024;
    }

#if FNX_HAVE_CUDA && defined(_WIN32)
    // The WDDM NON-LOCAL (shared) segment budget for THIS adapter, matched by
    // the CUDA device's LUID. Page-locked host memory the GPU maps is charged
    // here -- NOT against ullAvailPhys. Transcribed from Strata
    // platform/memory.cpp::gpu_shared_memory_budget.
    static bool wddm_shared_budget(uint64_t& budget, uint64_t& usage, std::string& why) {
        budget = usage = 0;
        int dev = 0;
        cudaDeviceProp p{};
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            why = "no CUDA device properties";
            return false;
        }
        HMODULE dxgi = LoadLibraryA("dxgi.dll");
        if (!dxgi) { why = "dxgi.dll not found"; return false; }
        using CreateFactory = HRESULT(WINAPI*)(REFIID, void**);
        const auto create = (CreateFactory)(void*)GetProcAddress(dxgi, "CreateDXGIFactory1");
        IDXGIFactory1* factory = nullptr;
        if (!create || FAILED(create(__uuidof(IDXGIFactory1), (void**)&factory)) || !factory) {
            why = "CreateDXGIFactory1 failed";
            FreeLibrary(dxgi);
            return false;
        }
        bool ok = false;
        why = "no DXGI adapter has the CUDA device's LUID";
        for (UINT i = 0; ; ++i) {
            IDXGIAdapter1* a = nullptr;
            if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND || !a) break;
            DXGI_ADAPTER_DESC1 d{};
            if (SUCCEEDED(a->GetDesc1(&d)) &&
                std::memcmp(&d.AdapterLuid, p.luid, sizeof d.AdapterLuid) == 0) {
                IDXGIAdapter3* a3 = nullptr;
                DXGI_QUERY_VIDEO_MEMORY_INFO info{};
                if (SUCCEEDED(a->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&a3)) && a3 &&
                    SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &info))) {
                    budget = info.Budget;
                    usage = info.CurrentUsage;
                    ok = budget > 0;
                    why = ok ? "" : "adapter reports no shared-memory budget";
                }
                else why = "QueryVideoMemoryInfo failed";
                if (a3) a3->Release();
                a->Release();
                break;
            }
            a->Release();
        }
        factory->Release();
        FreeLibrary(dxgi);
        return ok;
    }
#endif

    // How much of the arena may be registered. MEASURED 2026-12-03: the old
    // cap was `availPhys - 2 GB`, which is RAM, not the segment pinned pages
    // are charged to. Registering 8960 MB against it left the WDDM shared
    // segment full; moe_cache_build then took "1 on upload error", the
    // self-check returned 1e30 and the cache was DISABLED (97 residents
    // instead of 1565, decode gpu=0 on every step).
    // Strata's sliced_pin_limit: budget - usage - 4 GiB, fallback RAM/2 - 8 GiB.
    static size_t arena_pin_cap_bytes(size_t span) {
        const uint64_t GiB = 1ull << 30;
#if FNX_HAVE_CUDA && defined(_WIN32)
        uint64_t budget = 0, usage = 0;
        std::string why;
        if (wddm_shared_budget(budget, usage, why)) {
            // DIAGNOSTIC ONLY. This budget is the driver's theoretical
            // ceiling, NOT what is attainable once the arena is resident:
            // it reported 50.64 GB while availPhys was 11.24 GB. Acting on
            // it authorised 44 GB of pinning and froze the desktop.
            LOGI("arena pin: WDDM shared budget %.2f GB, in use %.2f GB (informational)",
                (double)budget / 1e9, (double)usage / 1e9);
        }
        (void)cudaGetLastError();
        if (why.empty()) {
            LOGI("arena pin: WDDM budget is informational only; capping by physical RAM");
        }
        else {
            LOGI("arena pin: WDDM budget unavailable (%s), falling back to RAM/2 - 8 GiB", why.c_str());
        }
#endif
        // Cap by the ARENA SPAN minus a headroom reserve, not by availPhys.
        // MEASURED twice: pinning 5248 MB and 5650 MB each cost 0.13 GB of
        // availPhys (~43:1) -- page-locking resident memory does not allocate
        // it again, so a free-RAM clamp guards a cost that does not exist.
        // Strata holds 800 MiB for what is allocated after the arena.
        // The old availPhys-4GiB clamp capped us at ~5.5 GB of a 48 GiB arena.
        uint64_t reserve = 800ull << 20;
        if (const char* e = getenv("FNX_PIN_RESERVE_MIB")) {
            const long v = atol(e);
            if (v >= 0 && v <= 16384) reserve = (uint64_t)v << 20;
        }
        uint64_t lim = span > reserve ? (uint64_t)span - reserve : 0;
        // MEASURED ceiling, finalize-time whole-tensor registration on this box:
        // 10818 MB works; 12137 MB (40 slices) and 14162 MB (46 slices) both kill
        // CUDA init with 0 failed on the registration itself. Cap below the
        // failure point with margin, independent of availPhys -- a quieter box
        // reports more free RAM and would otherwise authorise a fatal budget.
        // FNX_PIN_CEILING_MIB overrides the measured ceiling for experiments;
        // 0 = no ceiling. The 10500 MB default is the proven-good point, but it
        // also MASKS any test of whether a change raises the driver's own limit:
        // the ple44 run released 101.71 GiB of views and still stopped at
        // 10112 MB because THIS cap bound first, not the driver.
        // Update: 8 GiB. The pin spends WDDM budget that device allocation also needs,
        // so a host-RAM governor (availPhys - 1 GiB) made decode depend on the
        // desktop's free RAM. MEASURED with the MoE cache resident:
        //   8156 MB -> vramFree 0.62 GB, pcie 25.59 GB/s, fallback 0, dense 25.6 ms
        //   8412 MB -> vramFree 0.67 GB, pcie 25.33 GB/s, fallback 0
        //   8862 MB -> vramFree 0.00 GB, pcie 0.00, fallback 2, dense 5945 ms ok=0
        // +450 MB of registration cost ~670 MB of device budget. Cache hits outrank
        // pinned bytes, so the cache side wins the budget. Fixed cap = deterministic.
        uint64_t measured_ceiling = 8192ull << 20;    // 8 GiB
        if (const char* c = getenv("FNX_PIN_CEILING_MIB")) {
            const long v = atol(c);
            if (v >= 0) measured_ceiling = (uint64_t)v << 20;
        }
        if (measured_ceiling && lim > measured_ceiling) lim = measured_ceiling;
        // Physical headroom IS a cap, not a floor. MEASURED on this box:
        // 5.5 GB pinned -> dense resident 3.51 GB, OK. 16.2 GB pinned ->
        // 0 GB dedicated VRAM, every cudaMalloc failed, all 48 layers on CPU.
        // Removing this clamp caused that. Default 4 GiB reproduces the
        // known-good cap; step it down with FNX_PIN_HEADROOM_GIB to find the
        // real ceiling by measurement rather than by assertion.
        // MEASURED ladder, same binary: 5650/6356/8412/9856/10818 MB all give
        // resident=3.51 GB and KL 0.052471 (identical to unpinned). 16187 MB
        // loses dedicated VRAM entirely -- resident= absent, tables_init
        // failed on all 48 layers. Ceiling is between 10.8 and 16.2 GB.
        // 1 GiB headroom pins 9856 MB vs 10818 at 0: 9% less for an OS margin.
        // 0: the measured_ceiling above is the governor, not availPhys.
        // MEASURED 3 runs/arm: registered 8156/9118/9375 MB gave moe medians
        // 1839.6/1728.4/1689.3 with every tail lock err=0 and total coverage
        // constant at 47.9 GB. availPhys at finalize is 10.9-11.0 GB, so a
        // 1 GiB headroom was leaving ~750 MB of proven-good pinning unused.
        // 1 GiB. MEASURED cliff, 3 runs per arm: at 9375 MB registered the tail
        // locks 38528 MiB (err=0) and wall median is 7063. At 10112 MB the lock
        // collapses to 1920-4096 MiB with err=1450, leaving ~34 GB pageable,
        // and wall rises to 7554 (+7%) with moe also worse. The extra 737 MB of
        // pinning costs ~35 GB of lock quota: registered+locked is constant
        // only BELOW the cliff. Do not raise this to chase pinned bytes.
        uint64_t head = 1 * GiB;
        if (const char* h = getenv("FNX_PIN_HEADROOM_GIB")) {
            const long v = atol(h);
            if (v >= 0 && v <= 32) head = (uint64_t)v * GiB;
        }
        // FNX_PIN_HEADROOM_GIB=-1 skips the physical clamp so the budget can be
        // bisected above availPhys. MEASURED: pinning 10.8 GB cost 0.13 GB of
        // availPhys (~80:1), so the clamp guards a cost that is largely not
        // there -- but removing it blindly reached 16.2 GB and killed CUDA.
        // Negative is an A/B knob only; the default stays 1 GiB.
        bool clamp_phys = true;
        if (const char* h2 = getenv("FNX_PIN_HEADROOM_GIB"))
            if (atol(h2) < 0) clamp_phys = false;
        MEMORYSTATUSEX ma{}; ma.dwLength = sizeof ma;
        if (clamp_phys && GlobalMemoryStatusEx(&ma)) {
            const uint64_t av = (uint64_t)ma.ullAvailPhys;
            const uint64_t phys_lim = av > head ? av - head : 0;
            if (lim > phys_lim) lim = phys_lim;
        }
        LOGI("arena pin: cap %.2f GB (span %.2f GB - %llu MiB reserve, "
            "availPhys - %llu GiB headroom)",
            (double)lim / 1e9, (double)span / 1e9,
            (unsigned long long)(reserve >> 20),
            (unsigned long long)(head / GiB));
        return (size_t)lim;
    }

    // ---------------- process helpers ----------------
    double avail_phys_gb() {
        MEMORYSTATUSEX s; s.dwLength = sizeof(s);
        if (GlobalMemoryStatusEx(&s)) return (double)s.ullAvailPhys / 1e9;
        return 0.0;
    }

    unsigned long proc_page_faults() {
        PROCESS_MEMORY_COUNTERS c; c.cb = sizeof(c);
        if (GetProcessMemoryInfo(GetCurrentProcess(), &c, sizeof(c)))
            return c.PageFaultCount;
        return 0UL;
    }

    static size_t page_size() {
        SYSTEM_INFO si; GetSystemInfo(&si);
        return (size_t)si.dwPageSize;
    }

    // ---------------- shared pin / unpin ----------------
    void host_pin_range(void* p, size_t bytes, bool want_cuda, HostPinStats& st) {
        if (!p || !bytes) return;
        ++st.lock_calls;
        if (VirtualLock(p, bytes)) {
            st.lock_bytes += bytes;
        }
        else {
            ++st.lock_fails;
            if (!st.first_lock_err) st.first_lock_err = GetLastError();
        }
#if FNX_HAVE_CUDA
        if (want_cuda) {
            ++st.reg_calls;
            // Strata register_range uses Portable|Mapped, not Default.
            cudaError_t e = cudaHostRegister(p, bytes,
                cudaHostRegisterPortable | cudaHostRegisterMapped);
            if (e == cudaSuccess || e == cudaErrorHostMemoryAlreadyRegistered) {
                st.reg_bytes += bytes;
            }
            else {
                ++st.reg_fails;
                if (!st.first_reg_err) st.first_reg_err = (int)e;
                cudaGetLastError();   // clear the sticky error
            }
        }
#else
        (void)want_cuda;
#endif
    }

    void host_unpin_range(void* p, size_t bytes, bool was_registered) {
        if (!p || !bytes) return;
#if FNX_HAVE_CUDA
        if (was_registered) cudaHostUnregister(p);
#else
        (void)was_registered;
#endif
        VirtualUnlock(p, bytes);
    }

    void log_host_pin_stats(const char* tag, const HostPinStats& st) {
        LOGI("%s: VirtualLock=%zu MB (%d slices, %d failed, err=%lu) "
            "cudaHostRegister=%zu MB (%d slices, %d failed, err=%d) availPhys=%.2f GB",
            tag ? tag : "host pin",
            st.lock_bytes >> 20, st.lock_calls, st.lock_fails,
            st.first_lock_err,
            st.reg_bytes >> 20, st.reg_calls, st.reg_fails, st.first_reg_err,
            avail_phys_gb());
    }

    // ---------------- large-page privilege ----------------
    static bool enable_lock_privilege() {
        HANDLE tok = nullptr;
        if (!OpenProcessToken(GetCurrentProcess(),
            TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok))
            return false;
        LUID luid;
        if (!LookupPrivilegeValueW(nullptr, SE_LOCK_MEMORY_NAME, &luid)) {
            CloseHandle(tok); return false;
        }
        TOKEN_PRIVILEGES tp;
        tp.PrivilegeCount = 1;
        tp.Privileges[0].Luid = luid;
        tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        AdjustTokenPrivileges(tok, FALSE, &tp, sizeof(tp), nullptr, nullptr);
        const DWORD err = GetLastError();
        CloseHandle(tok);
        return err == ERROR_SUCCESS;   // ERROR_NOT_ALL_ASSIGNED => policy not granted
    }

    // ---------------- pinned-memory headroom ----------------
    // WDDM page-locking is a budget. The arena pins until the driver refuses,
    // which leaves nothing for what allocates AFTER it -- measured here as
    // nat_init OOM with 47.63 GB of RAM free. Hold a reserve before the first
    // registration and hand it back once the arena is placed.
    static void* g_pin_soft = nullptr; static size_t g_pin_soft_n = 0;
    static void* g_pin_hard = nullptr; static size_t g_pin_hard_n = 0;
    static bool     g_pin_taken = false;

    static void pin_reserve_take() {
        if (g_pin_taken) return;
        g_pin_taken = true;
        size_t soft_mib = 640;
        if (const char* e = getenv("FNX_PIN_RESERVE_MIB")) {
            const long v = atol(e);
            if (v >= 0 && v <= 8192) soft_mib = (size_t)v;
        }
        if (soft_mib == 0) return;
        const size_t hard_mib = soft_mib / 4 > 64 ? soft_mib / 4 : 64;
#if FNX_HAVE_CUDA
        auto take = [](void*& p, size_t& got, size_t mib) {
            for (; mib >= 16; mib /= 2) {          // shrink, never fail a start
                void* q = nullptr;
                if (cudaHostAlloc(&q, mib << 20, cudaHostAllocPortable) == cudaSuccess) {
                    p = q; got = mib << 20; return;
                }
                (void)cudaGetLastError();
            }
            };
        take(g_pin_hard, g_pin_hard_n, hard_mib);   // hard first: its absence ends a load
        take(g_pin_soft, g_pin_soft_n, soft_mib);
#endif
        LOGI("arena pin: headroom holding %zu MiB (soft %zu, hard %zu)",
            (g_pin_soft_n + g_pin_hard_n) >> 20, g_pin_soft_n >> 20, g_pin_hard_n >> 20);
    }
    static void arena_pin_release_soft() {
#if FNX_HAVE_CUDA
        if (g_pin_soft) { cudaFreeHost(g_pin_soft); g_pin_soft = nullptr; g_pin_soft_n = 0; }
#endif
    }
    static void arena_pin_release_hard() {
#if FNX_HAVE_CUDA
        if (g_pin_hard) { cudaFreeHost(g_pin_hard); g_pin_hard = nullptr; g_pin_hard_n = 0; }
#endif
    }

    // ---------------- ExpertArena ----------------
    ExpertArena::~ExpertArena() { shutdown(); }

    bool ExpertArena::init(size_t capacity_bytes) {
        if (m_data) return true;
        if (capacity_bytes == 0) return false;

        const double phys0 = avail_phys_gb();
        const unsigned long pf0 = proc_page_faults();

        // Raise the working-set minimum so Windows keeps the arena hot and so
        // sliced VirtualLock has quota. Policy hint, not a synchronous prefault.
        SIZE_T ws_min = 0, ws_max = 0;
        GetProcessWorkingSetSize(GetCurrentProcess(), &ws_min, &ws_max);
        SIZE_T want_min = (SIZE_T)capacity_bytes + (SIZE_T)(2ULL * 1024 * 1024 * 1024);
        SIZE_T want_max = (SIZE_T)(64ULL * 1024 * 1024 * 1024);
        if (want_min < ws_min) want_min = ws_min;
        if (want_max < want_min) want_max = want_min;
        const BOOL ws_ok = SetProcessWorkingSetSize(GetCurrentProcess(), want_min, want_max);

        // --- try 2 MB large pages first (opt-in) ---
        if (arena_large_wanted()) {
            const SIZE_T lp = GetLargePageMinimum();
            if (lp) {
                const bool priv = enable_lock_privilege();
                const size_t rounded = ((capacity_bytes + lp - 1) / lp) * lp;
                m_data = VirtualAlloc(nullptr, rounded,
                    MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
                    PAGE_READWRITE);
                if (m_data) {
                    m_capacity = rounded;
                    m_large = true;
                }
                else {
                    LOGI("ExpertArena: large pages refused (priv=%s, err=%lu) -> 4 KB pages",
                        priv ? "yes" : "NO", GetLastError());
                }
            }
        }

        // --- regular 4 KB pages ---
        if (!m_data) {
            m_data = VirtualAlloc(nullptr, capacity_bytes,
                MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            if (!m_data) {
                LOGI("ExpertArena: VirtualAlloc(%zu) failed (error %lu)",
                    capacity_bytes, GetLastError());
                return false;
            }
            m_capacity = capacity_bytes;
            m_large = false;
        }
        m_used = 0;
        m_final = false;
        m_pin = HostPinStats{};
        m_slices.clear();

        LOGI("ExpertArena: VirtualAlloc %zu bytes OK (%s pages), working-set %s, "
            "lock=%s after load, availPhys=%.2f GB faults=%lu",
            m_capacity, m_large ? "2 MB LARGE" : "4 KB",
            ws_ok ? "raised" : "FAILED",
            m_large ? "implicit" : (arena_lock_wanted() ? "sliced" : "OFF"),
            phys0, pf0);
        return true;
    }

    uint8_t* ExpertArena::alloc(size_t bytes) {
        if (!m_data) return nullptr;
        // Page-align, not 64-byte-align: every tensor becomes its own
        // registration range in finalize(), and those ranges must start on a
        // page boundary. 4 KB pages, 2 MB when large pages took. Costs under
        // one page per tensor (144 tensors) and still satisfies AVX2.
        const size_t align = m_large ? (size_t)2 * 1024 * 1024 : (size_t)4096;
        const size_t aligned = (bytes + align - 1) & ~(align - 1);
        if (m_used + aligned > m_capacity) return nullptr;
        uint8_t* p = (uint8_t*)m_data + m_used;

        // Register BEFORE the caller writes. cudaHostRegister pins what is
        // resident NOW (Strata pinned.cu:795), so an untouched range costs
        // almost nothing and its pages lock as the loader fills them.
        // MEASURED: registering after the load faced ~10.7 GB availPhys
        // against a 50 GB arena; a 16 GB pin then starved every cudaMalloc
        // (dedicated VRAM 0, tables_init failed on all 48 layers).
        if (!m_reg_set) {
            m_reg_set = true;
            // runtime.cpp:544-547 releases the shard mappings and trims the
            // working set BEFORE its pinning phase; this path did neither and
            // registered while spec: held 101.71 GiB of GGUF file views live.
            // Trim first so the file views' resident pages are given back.
            SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
#if FNX_HAVE_CUDA
            // Device memory BEFORE any host registration. nat_xy allocates
            // ~1 MB with cudaMalloc (gemv_quant.cu:812,819). MEASURED: after
            // 13.4 GB of mapped registration that 1 MB fails, and nat_init's
            // one-shot g_nat_tried latch then fails all 48 layers. Warming it
            // here spends the WDDM budget while it is still free.
            (void)cuda::native_available();
#endif
            pin_reserve_take();
            // Only compute (and LOG) a budget when alloc-time registration is
            // enabled. With it off this was dead work that printed a second,
            // misleading "arena pin: cap" from m_capacity instead of the used
            // span -- three duplicated lines per run.
            const char* areg0 = getenv("FNX_ARENA_REG_AT_ALLOC");
            if (areg0 && areg0[0] == '1') {
                const size_t b = arena_reg_budget();
                const size_t cap = arena_pin_cap_bytes(m_capacity);
                m_reg_budget = b < cap ? b : cap;
            }
        }
        bool reg = false;
#if FNX_HAVE_CUDA
        // Re-check physical headroom EVERY tensor. Caching the cap at first
        // alloc (availPhys 60.9 GB) authorised 50.7 GB and drove the pin into a
        // refusal. After ONE refusal this WDDM refuses every later device
        // allocation -- Strata #243, and measured here: reg_fails=0 always
        // works, reg_fails=1 always loses all device memory. Stop before the
        // refusal, never after it.
        size_t live_cap = m_reg_budget;
        {
            MEMORYSTATUSEX ml{}; ml.dwLength = sizeof ml;
            if (GlobalMemoryStatusEx(&ml)) {
                const uint64_t av = (uint64_t)ml.ullAvailPhys;
                const uint64_t head = 1ull << 30;
                const uint64_t phys = av > head ? av - head : 0;
                if (live_cap > phys) live_cap = (size_t)phys;
            }
        }
        // OFF by default. model_spec.cpp:809 records that pinning BEFORE the
        // dense upload starved WDDM: 2026-11-21 22:45, resident=0.00 GB,
        // fallback=33816, 6.5 s/token. register_pinned_arena() runs AFTER the
        // 641 dense tensors are resident for exactly that reason. This
        // alloc-time path violates that order; keep it only as an A/B.
        const char* areg = getenv("FNX_ARENA_REG_AT_ALLOC");
        const bool alloc_reg = areg && areg[0] == '1';
        if (alloc_reg && !m_large && m_pin.reg_fails == 0 &&
            m_pin.reg_bytes + aligned <= live_cap) {
            ++m_pin.reg_calls;

            cudaError_t e = cudaHostRegister(p, aligned,
                cudaHostRegisterPortable | cudaHostRegisterMapped);

            if (e == cudaSuccess || e == cudaErrorHostMemoryAlreadyRegistered) {
                m_pin.reg_bytes += aligned;
                reg = true;
            }
            else {
                ++m_pin.reg_fails;
                if (!m_pin.first_reg_err) m_pin.first_reg_err = (int)e;
                MEMORYSTATUSEX mc{}; mc.dwLength = sizeof mc;
                if (GlobalMemoryStatusEx(&mc))
                    LOGW("arena pin: refused at %.2f GiB (%s) -- commit %.2f of %.2f GiB left, "
                        "phys %.2f GiB, tensor %zu of %zu",
                        (double)m_pin.reg_bytes / 1e9, cudaGetErrorString(e),
                        (double)mc.ullAvailPageFile / 1e9, (double)mc.ullTotalPageFile / 1e9,
                        (double)mc.ullAvailPhys / 1e9, m_spans.size(), (size_t)144);
                cudaGetLastError();   // never retry a refused page-lock
            }
        }
#endif
        // Own the Slice ONLY when we actually registered. Pushing unregistered
        // slices made finalize() believe alloc had done the pinning and skip
        // its own registration -- measured: cudaHostRegister=0 MB in both arms
        // of an A/B that was supposed to compare 9 GiB against 0.
        if (reg) m_slices.push_back(Slice{ p, aligned, reg });
        m_spans.push_back(Span{ m_used, aligned });
        m_used += aligned;
        return p;
    }

    void ExpertArena::finalize() {
        if (!m_data || m_final) return;
        m_final = true;

        const unsigned long pf0 = proc_page_faults();
        const double phys0 = avail_phys_gb();

        // Round the used span up to a whole page so the last slice is legal.
        const size_t pg = page_size();
        size_t span = ((m_used + pg - 1) / pg) * pg;
        if (span > m_capacity) span = m_capacity;
        if (span == 0) {
            LOGI("ExpertArena: finalize skipped, arena empty");
            return;
        }

        // alloc() already registered each tensor before the loader touched it,
        // and owns those Slice entries. Do not register or push again.
        // Ownership is "did alloc REGISTER anything", not "did it push slices".
        const bool alloc_owned = m_pin.reg_bytes > 0;
        size_t reg_budget = alloc_owned ? 0 : arena_reg_budget();
        if (reg_budget > span) reg_budget = span;
        if (reg_budget) {
            const size_t cap_b = arena_pin_cap_bytes(span);
            if (reg_budget > cap_b) {
                LOGI("ExpertArena: cudaHostRegister budget clamped %zu -> %zu MB "
                    "(physical headroom; policy named in the cap line above)",
                    reg_budget >> 20, cap_b >> 20);
                reg_budget = cap_b;
            }
        }

        const bool do_lock = m_large ? false : arena_lock_wanted();
        size_t lock_span = span;
        if (do_lock) {
            const size_t b = arena_lock_budget();
            if (b && b < span) {
                lock_span = b;
                LOGI("ExpertArena: lock budget %zu MB of %zu MB span",
                    lock_span >> 20, span >> 20);
            }
        }
        const size_t slice = arena_slice_bytes();
        uint8_t* base = (uint8_t*)m_data;
        // STOP ON THE FIRST REFUSAL. Strata's sliced loop breaks; ours did
        // not. MEASURED 2026-12-03: with the cap raised, this made 691
        // attempts of which 482 were consecutive refusals, each a WDDM
        // shared-segment allocation. dwm.exe died with 0xc00001ad
        // (STATUS_FATAL_MEMORY_EXHAUSTION), Explorer with 0xc000027b, and the
        // desktop froze. The compositor draws from that SAME segment.
        // A refused page-lock is never retried.
        bool reg_stopped = false;

        // si walks m_spans; bend is the end of the tensor `off` sits in.
        // A slice never crosses bend, so no registration splits a blob.
        // `step` is declared outside the loop because the body has `continue`
        // paths -- the for-increment must still see the assigned stride.
        size_t si = 0;
        size_t step = 0;
        for (size_t off = 0; off < span; off += step) {
            while (si < m_spans.size() && m_spans[si].off + m_spans[si].n <= off) ++si;
            const bool have_span = si < m_spans.size();
            const size_t bend = have_span
                ? (std::min)(m_spans[si].off + m_spans[si].n, span) : span;
            // ONE registration per whole tensor. A tensor holds 512 expert
            // blobs; sub-slicing it at 64 MiB puts a driver memobj boundary
            // inside the tensor, and any blob straddling that line is rejected
            // with invalid argument. MEASURED: all 5 failing copies crossed
            // 67,108,864 or 134,217,728 exactly. Tensors here are 225-450 MB,
            // below Strata's ~980 MB slices, so one call each is within range.
            step = have_span ? (bend - off) : (std::min)(slice, span - off);
            const size_t n = step;
            void* p = base + off;
            // Whole-tensor budget test: registering only part of a tensor
            // would leave a blob straddling the registered/pageable edge.
            const bool fits = have_span
                ? (m_spans[si].off + m_spans[si].n <= reg_budget)
                : (off + n <= reg_budget);
            const bool want_cuda = !reg_stopped && fits;

            if (m_large) {
                // Large pages are non-pageable already; only register.
                if (want_cuda) {
                    HostPinStats one;
                    host_pin_range(nullptr, 0, false, one);   // no-op, keeps shape
#if FNX_HAVE_CUDA
                    ++m_pin.reg_calls;
                    cudaError_t e = cudaHostRegister(p, n,
                        cudaHostRegisterPortable | cudaHostRegisterMapped);
                    if (e == cudaSuccess || e == cudaErrorHostMemoryAlreadyRegistered)
                        m_pin.reg_bytes += n;
                    else {
                        ++m_pin.reg_fails;
                        if (!m_pin.first_reg_err) m_pin.first_reg_err = (int)e;
                        cudaGetLastError();
                        reg_stopped = true;   // never retry a refused page-lock
                    }
#endif
                }
                if (!alloc_owned)
                    m_slices.push_back(Slice{ p, n, want_cuda && m_pin.reg_bytes > 0 });
                continue;
            }

            if (!do_lock && !want_cuda) continue;

            const size_t before_lock = m_pin.lock_bytes;
            const size_t before_reg = m_pin.reg_bytes;
            if (do_lock && off < lock_span) {
                host_pin_range(p, n, want_cuda, m_pin);
            }
            else if (want_cuda) {
                // registration only, no VirtualLock requested
                HostPinStats tmp;
                host_pin_range(nullptr, 0, false, tmp);
#if FNX_HAVE_CUDA
                ++m_pin.reg_calls;
                cudaError_t e = cudaHostRegister(p, n,
                    cudaHostRegisterPortable | cudaHostRegisterMapped);
                if (e == cudaSuccess || e == cudaErrorHostMemoryAlreadyRegistered)
                    m_pin.reg_bytes += n;
                else {
                    ++m_pin.reg_fails;
                    if (!m_pin.first_reg_err) m_pin.first_reg_err = (int)e;
                    cudaGetLastError();
                    reg_stopped = true;   // never retry a refused page-lock
                }
#endif
            }
            if (!alloc_owned)
                m_slices.push_back(Slice{
                    p, n, m_pin.reg_bytes > before_reg });
            (void)before_lock;
        }

        if (m_large) m_pin.lock_bytes = span;   // resident by construction

        // Lock the UNREGISTERED tail resident, as Strata does after its sliced
        // loop: lock_resident(base + registered_bytes, bytes - registered_bytes).
        // Ours reported VirtualLock=0 MB on every run, so Windows could trim the
        // ~36 GiB the driver refused to register. init() already raised the
        // working-set minimum to capacity + 2 GiB, so there is quota for this.
        // Partial success is normal -- Strata's own log locks 2365 MiB of a
        // 46.84 GiB arena -- so stop at the first refusal, never retry.
        if (!m_large && m_pin.reg_bytes < span) {
            uint8_t* tail = (uint8_t*)m_data + m_pin.reg_bytes;
            const size_t tn = span - m_pin.reg_bytes;
            const size_t CH = 64ull << 20;
            size_t got = 0;
            for (size_t o = 0; o + CH <= tn; o += CH) {
                if (!VirtualLock(tail + o, CH)) break;
                got += CH;
            }
            m_pin.lock_bytes += got;
            LOGI("ExpertArena: tail locked %zu MiB of %zu MiB unregistered (err=%lu)",
                got >> 20, tn >> 20, got < tn ? GetLastError() : 0UL);
        }

        log_host_pin_stats("ExpertArena: pinned", m_pin);
        LOGI("ExpertArena: finalize span=%zu MB slice<=%zu MB tensors=%zu (blob-aligned), "
            "availPhys %.2f -> %.2f GB, page faults +%lu",
            span >> 20, slice >> 20, m_spans.size(), phys0, avail_phys_gb(),
            proc_page_faults() - pf0);
        arena_pin_release_soft();        // arena placed: hand the soft reserve back
        if (m_pin.reg_bytes == 0 && arena_reg_budget() == 0)
            LOGI("ExpertArena: cudaHostRegister OFF (set FNX_ARENA_PIN_GIB=N to A/B)");
    }

    void ExpertArena::shutdown() {
        arena_pin_release_hard();
        if (!m_data) return;
        for (size_t i = m_slices.size(); i-- > 0; ) {
            const Slice& s = m_slices[i];
            if (m_large) {
#if FNX_HAVE_CUDA
                if (s.reg) cudaHostUnregister(s.p);
#endif
            }
            else {
                host_unpin_range(s.p, s.n, s.reg);
            }
        }
        m_slices.clear();
        m_spans.clear();
        VirtualFree(m_data, 0, MEM_RELEASE);
        m_data = nullptr;
        m_capacity = 0;
        m_used = 0;
        m_large = false;
        m_final = false;
        m_pin = HostPinStats{};
    }

} // namespace fnx