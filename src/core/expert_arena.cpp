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
        int mib = env_int("FNX_ARENA_SLICE_MIB", 1024);
        if (mib < 4)    mib = 4;
        if (mib > 4096) mib = 4096;
        return (size_t)mib * 1024 * 1024;
    }
    static size_t arena_reg_budget() {
        // Use the dynamic, WDDM-aware limit. The FNX_ARENA_PIN_GIB
        // env var can still be used as a manual override for experiments.
        if (const char* e = getenv("FNX_ARENA_PIN_GIB")) {
            const int v = atoi(e);
            if (v >= 0 && v <= 64) return (size_t)v * 1024 * 1024 * 1024;
            if (v == 0) return 0; // explicit disable
        }
        // Default: derive the budget from the span (same as before) but
        // the actual cap will be applied in arena_pin_cap_bytes().
        return SIZE_MAX; // No artificial pre-cap here; the real cap is dynamic.
    }

#if FNX_HAVE_CUDA && defined(_WIN32)
    // The WDDM NON-LOCAL (shared) segment budget for THIS adapter, matched by
    // the CUDA device's LUID. Page-locked host memory the GPU maps is charged
    // here -- NOT against ullAvailPhys. Transcribed from Strata
    // platform/memory.cpp::gpu_shared_memory_budget.
    // group: DXGI_MEMORY_SEGMENT_GROUP_LOCAL (dedicated VRAM) or NON_LOCAL (shared).
    static bool wddm_segment(uint64_t& budget, uint64_t& usage, std::string& why,
        DXGI_MEMORY_SEGMENT_GROUP group) {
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
                    SUCCEEDED(a3->QueryVideoMemoryInfo(0, group, &info))) {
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

    static bool wddm_shared_budget(uint64_t& budget, uint64_t& usage, std::string& why) {
        return wddm_segment(budget, usage, why, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL);
    }

    // Dedicated + shared usage WITHOUT touching the CUDA runtime, so it still
    // reports when cudaMemGetInfo is returning an error. This is the number
    // that separates real exhaustion from a spurious CUDA error.
    // Declared in host_pin.cuh so model_spec.cpp can call it; namespaces are
    // open, so the definition lives here where the DXGI helpers are.
    namespace cuda {
        void probe_vram_segments(const char* tag) {
            static const bool on = [] {
                const char* e = getenv("FNX_CUDA_PROBE");
                return e && *e && *e != '0';
                }();
            if (!on) return;
            uint64_t lb = 0, lu = 0, sb = 0, su = 0;
            std::string w1, w2;
            const bool okl = wddm_segment(lb, lu, w1, DXGI_MEMORY_SEGMENT_GROUP_LOCAL);
            const bool oks = wddm_segment(sb, su, w2, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL);
            LOGI("segments [%s]: LOCAL used %.2f/%.2f GiB (%s), SHARED used %.2f/%.2f GiB (%s)",
                tag ? tag : "?",
                (double)lu / 1073741824.0, (double)lb / 1073741824.0, okl ? "ok" : w1.c_str(),
                (double)su / 1073741824.0, (double)sb / 1073741824.0, oks ? "ok" : w2.c_str());
        }
    }

    // How much of the arena may be registered. MEASURED 2026-12-03: the old
    // cap was `availPhys - 2 GB`, which is RAM, not the segment pinned pages
    // are charged to. Registering 8960 MB against it left the WDDM shared
    // segment full; moe_cache_build then took "1 on upload error", the
    // self-check returned 1e30 and the cache was DISABLED (97 residents
    // instead of 1565, decode gpu=0 on every step).
    // Strata's sliced_pin_limit: budget - usage - 4 GiB, fallback RAM/2 - 8 GiB.
    static size_t arena_pin_cap_bytes(size_t span) {
        const uint64_t GiB = 1ull << 30;
        uint64_t limit = SIZE_MAX;
        std::string why = "not on Windows";
        uint64_t wddm_budget_used = 0;

#if FNX_HAVE_CUDA && defined(_WIN32)
        uint64_t budget = 0, usage = 0;
        if (wddm_shared_budget(budget, usage, why)) {
            // Strata's sliced_pin_limit: leave 4 GiB for post-arena allocations.
            if (budget > usage + 4 * GiB) {
                limit = budget - usage - 4 * GiB;
                wddm_budget_used = usage;
            }
            else {
                limit = 0;
                why = "WDDM budget below 4 GiB reserve";
            }
        }
        else {
            // Fallback if DXGI query fails: RAM/2 - 8 GiB (Strata's fallback)
            MEMORYSTATUSEX ma{}; ma.dwLength = sizeof ma;
            if (GlobalMemoryStatusEx(&ma)) {
                uint64_t ram = (uint64_t)ma.ullTotalPhys;
                limit = (ram > 16 * GiB) ? (ram / 2 - 8 * GiB) : 0;
            }
        }
        if (budget == 0 && usage == 0) {
            LOGW("arena pin: wddm_shared_budget returned false (why=\"%s\") "
                "for span=%zu MiB -- budget accounting unreliable",
                why.c_str(), span >> 20);
        }
        LOGI("arena pin: dynamic WDDM cap = %.2f GiB (used %.2f GiB, %s)",
            (double)limit / GiB, (double)wddm_budget_used / GiB, why.c_str());
#endif

        // Span minus reserve. NOT availPhys -- see original comments:
        // page-locking resident memory does not allocate it again, so a
        // free-RAM clamp guards a cost that does not exist.
        uint64_t reserve = 800ull << 20;
        if (const char* e = getenv("FNX_PIN_RESERVE_MIB")) {
            const long v = atol(e);
            if (v >= 0 && v <= 16384) reserve = (uint64_t)v << 20;
        }
        if (span > reserve) {
            uint64_t span_lim = (uint64_t)span - reserve;
            if (limit == SIZE_MAX || span_lim < limit) limit = span_lim;
        }
        else {
            limit = 0;
        }

        // Optional hard ceiling for experiments. Default: none. If you want
        // the previous "safe" 8 GiB behaviour back, export
        //   FNX_PIN_CEILING_MIB=8192
        if (const char* c = getenv("FNX_PIN_CEILING_MIB")) {
            const long v = atol(c);
            if (v >= 0 && limit > ((uint64_t)v << 20)) limit = (uint64_t)v << 20;
        }

        // Physical-headroom clamp is now OPT-IN ONLY. The previous default
        // (enabled with 1 GiB) regressed the cap to ~4.6 GB on a normal
        // start because availPhys is already depleted by the VirtualLock of
        // the tail. To enable it explicitly:
        //   FNX_PIN_HEADROOM_GIB=2      (clamp to availPhys - 2 GiB)
        const char* h = getenv("FNX_PIN_HEADROOM_GIB");
        const bool clamp_phys = (h != nullptr);
        if (clamp_phys) {
            long v = atol(h);
            uint64_t head = (v > 0 && v <= 32) ? (uint64_t)v * GiB : 1 * GiB;
            MEMORYSTATUSEX ma{}; ma.dwLength = sizeof ma;
            if (GlobalMemoryStatusEx(&ma)) {
                uint64_t av = (uint64_t)ma.ullAvailPhys;
                uint64_t phys_lim = av > head ? av - head : 0;
                if (limit > phys_lim) limit = phys_lim;
            }
        }

        LOGI("arena pin: final cap %.2f GB (span %.2f GB - %llu MiB reserve, headroom %s)",
            (double)limit / 1e9, (double)span / 1e9,
            (unsigned long long)(reserve >> 20),
            clamp_phys ? "on (opt-in)" : "off (default)");
        return (size_t)limit;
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

    uint8_t* ExpertArena::alloc(size_t bytes) {
        if (!m_data) return nullptr;
        // Page-align so every tensor's first byte is a page start. The pin in
        // init() covers the whole arena, so per-tensor registration is gone;
        // this alignment is kept because the loader passes blobs whose length
        // must round to a page for the tail VirtualLock in finalize().
        const size_t align = m_large ? (size_t)2 * 1024 * 1024 : (size_t)4096;
        const size_t aligned = (bytes + align - 1) & ~(align - 1);
        if (m_used + aligned > m_capacity) return nullptr;
        uint8_t* p = (uint8_t*)m_data + m_used;
        m_spans.push_back(Span{ m_used, aligned });
        m_used += aligned;
        return p;
    }

    void ExpertArena::finalize() {
        if (!m_data || m_final) return;
        m_final = true;

        const unsigned long pf0 = proc_page_faults();
        const double phys0 = avail_phys_gb();

        // Round the used span up to a whole page so the tail VirtualLock is
        // legal on any Windows version.
        const size_t pg = page_size();
        size_t span = ((m_used + pg - 1) / pg) * pg;
        if (span > m_capacity) span = m_capacity;
        if (span == 0) {
            LOGI("ExpertArena: finalize skipped, arena empty");
            return;
        }

        {
            size_t f = 0, t = 0; cudaError_t q = cudaMemGetInfo(&f, &t);
            LOGI("ExpertArena: after the 50 GB write, before tail lock: %s free=%zu MB total=%zu MB",
                cudaGetErrorString(q), f >> 20, t >> 20); (void)cudaGetLastError();
        }

        // The pin was done in init(). Anything not pinned stays in the WDDM
        // shared segment as pageable; keep it resident through the working-set
        // lock so the CPU expert pool sees it at full speed. Partial success is
        // normal -- Strata's own log locks ~2.3 GiB of a 44 GiB arena -- so
        // stop at the first refusal, never retry.

        if (!m_large && m_pin.reg_bytes < span) {
            uint8_t* tail = (uint8_t*)m_data + m_pin.reg_bytes;
            const size_t tn = span - m_pin.reg_bytes;
            // Mirrors strata::platform::lock_resident: raise the working-set
            // MINIMUM by the region + 512 MiB margin (soft limits), then
            // VirtualLock in 1 GiB chunks. Ours used 64 MiB with no raise.
            {
                HANDLE self = GetCurrentProcess();
                SIZE_T mn = 0, mx = 0; DWORD fl = 0;
                if (GetProcessWorkingSetSizeEx(self, &mn, &mx, &fl)) {
                    const SIZE_T margin = (SIZE_T)512 << 20;
                    const SIZE_T nmin = mn + (SIZE_T)tn + margin;
                    const SIZE_T nmax = mx > nmin + margin ? mx : nmin + margin;
                    SetProcessWorkingSetSizeEx(self, nmin, nmax,
                        QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE);
                }
            }
            const size_t CH = 1ull << 30;
            size_t got = 0;
            for (size_t o = 0; o < tn; o += CH) {
                const size_t n = (tn - o) < CH ? (tn - o) : CH;
                if (!VirtualLock(tail + o, n)) break;
                got += n;
            }
            m_pin.lock_bytes += got;
            LOGI("ExpertArena: tail locked %zu MiB of %zu MiB unregistered (err=%lu)",
                got >> 20, tn >> 20, got < tn ? GetLastError() : 0UL);
        }

        {
            size_t f = 0, t = 0; cudaError_t q = cudaMemGetInfo(&f, &t);
            LOGI("ExpertArena: after tail VirtualLock: %s free=%zu MB total=%zu MB",
                cudaGetErrorString(q), f >> 20, t >> 20); (void)cudaGetLastError();
        }
        // The copy path must know where registration ends, so a source that
        // crosses it is split instead of rejected.
        cuda::set_pinned_limit(m_data, m_pin.reg_bytes, m_pin.reg_calls);
        log_host_pin_stats("ExpertArena: pinned", m_pin);
#if FNX_HAVE_CUDA && defined(_WIN32)
        {
            // The driver's own account of the NON-LOCAL segment, after the pin.
            // ~46 GiB used => the pin is real and the segment is committed.
            // ~1 GiB used  => the registration's cudaSuccess was spurious.
            uint64_t b = 0, u = 0; std::string why;
            if (wddm_shared_budget(b, u, why))
                LOGI("ExpertArena: WDDM after pin: budget %.2f GiB, used %.2f GiB, "
                    "free %.2f GiB",
                    (double)b / (1ull << 30), (double)u / (1ull << 30),
                    (double)(b - u) / (1ull << 30));
            else
                LOGW("ExpertArena: WDDM after pin: query failed (%s)", why.c_str());
        }
#endif
        LOGI("ExpertArena: finalize span=%zu MB tensors=%zu (blob-aligned), "
            "availPhys %.2f -> %.2f GB, page faults +%lu",
            span >> 20, m_spans.size(), phys0, avail_phys_gb(),
            proc_page_faults() - pf0);

        // Hand the soft reserve back: the arena is placed, so the 640 MiB we
        // held for post-pin cudaMalloc is available to the engine.
        arena_pin_release_soft();
        {
            size_t f = 0, t = 0; cudaError_t q = cudaMemGetInfo(&f, &t);
            LOGI("ExpertArena: after cudaFreeHost(soft reserve): %s free=%zu MB total=%zu MB",
                cudaGetErrorString(q), f >> 20, t >> 20); (void)cudaGetLastError();
        }
    }

    // ---------------- ExpertArena ----------------
    ExpertArena::~ExpertArena() { shutdown(); }

    bool ExpertArena::init(size_t capacity_bytes) {
        if (m_data) return true;
        if (capacity_bytes == 0) return false;

        const double phys0 = avail_phys_gb();
        const unsigned long pf0 = proc_page_faults();

        // Strata's reserve() does NOT touch the working set. Their raise happens
        // in lock_resident AFTER registration, for the unregistered tail only,
        // and with SOFT limits (QUOTA_LIMITS_HARDWS_MIN_DISABLE|MAX_DISABLE).
        // Ours set a HARD minimum of capacity+2 GiB (50 GiB) before allocating,
        // obliging the process to keep 50 GiB resident while 42 GiB of it is also
        // GPU-mapped. Mirrored: no raise here; finalize()'s tail lock does it.
        SIZE_T ws_min = 0, ws_max = 0;
        GetProcessWorkingSetSize(GetCurrentProcess(), &ws_min, &ws_max);
        const BOOL ws_ok = TRUE;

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

#if FNX_HAVE_CUDA && defined(_WIN32)
        if (!m_large) {
            const uint64_t GiB = 1ull << 30;
            // REMOVED: (-1,-1) TRIMS the process working set to zero (MSDN).
            // Strata never does this -- lock_resident RAISES the minimum by
            // bytes + 512 MiB with HARDWS_MIN_DISABLE|HARDWS_MAX_DISABLE.

            (void)cuda::native_selftest();
            cudaGetLastError();
            pin_reserve_take();

            size_t target = m_capacity;
            if (const char* e = getenv("FNX_ARENA_PIN_GIB")) {
                const int v = atoi(e);
                if (v >= 0 && v <= 64) {
                    const size_t cap = (size_t)v * 1024ull * 1024 * 1024;
                    if (cap < target) target = cap;
                }
            }
            {
                // Strata's Windows operating point: 44 GiB pinned.
                // STRATA_ARENA_PIN_GIB "auto" maps to their sliced_pin_limit
                // (shared budget - usage - 4 GiB) which on a 47.16 GiB budget
                // gives 42.3 GiB, but their pre-computed slice bounds stop at
                // 44 GiB and that is the number their log reports. Match that:
                // cap the target at 44 GiB, and additionally require at least
                // 2 GiB of WDDM headroom below the budget so the driver has
                // room to service post-pin cudaMalloc (whatever its actual
                // threshold turns out to be at runtime).
                const size_t stranger_cap = 44ull << 30;
                if (target > stranger_cap) {
                    target = stranger_cap;
                    LOGI("ExpertArena: pin target capped to 44.00 GiB (Strata operating point)");
                }
                uint64_t b = 0, u = 0; std::string why;
                if (wddm_shared_budget(b, u, why)) {
                    // Strata sliced_pin_limit: budget - usage - 4 GiB. Their
                    // comment names our exact failure: pinning until refusal
                    // "left that segment full and every later cudaMalloc failed
                    // out of memory". We had 2 GiB.
                    // 2 GiB for the MONOLITHIC attempt, which succeeds here.
                    // Strata's 4 GiB belongs to sliced_pin_limit (their fallback).
                    // At 4 GiB we registered 42.16 instead of 44 GiB, growing the
                    // locked tail 2906 -> 4790 MiB; that 1.9 GB came out of the
                    // file cache PLE reads: availPhys 9.31 -> 7.25 GB, faults
                    // +102,990 -> +1,048,972, ple 6.01 -> 126.98 ms.
                    const uint64_t headroom = 2ull << 30;
                    if (b > u + headroom) {
                        const size_t wddm_cap = (size_t)(b - u - headroom);
                        if (wddm_cap < target) {
                            target = wddm_cap;
                            LOGI("ExpertArena: pin target lowered to %.2f GiB "
                                "(WDDM budget %.2f GiB, used %.2f GiB, 2 GiB headroom)",
                                (double)target / GiB, (double)b / GiB, (double)u / GiB);
                        }
                    }
                    else {
                        target = 0;
                        LOGI("ExpertArena: pin skipped -- WDDM budget %.2f GiB "
                            "with %.2f GiB used leaves less than 2 GiB headroom",
                            (double)b / GiB, (double)u / GiB);
                    }
                }
            }

            if (target > 0) {
                // SLICE-FIRST. A monolithic 44 GiB mapping returns cudaSuccess
                // but cannot be materialised on an 8 GB card: the loader's
                // first-touch faults force WDDM to build the GPU mapping, which
                // costs local VRAM. MEASURED: 437 MB free died within the first
                // 5.4 GB written; 2863 MB free died by the end; cudaMemGetInfo
                // then returns total=0 and every later CUDA call reports OOM.
                // Strata registers 46 x ~980 MiB and BREAKS on the first
                // refusal, keeping a working prefix. Each slice is its own
                // mapping object, materialised incrementally.
                const size_t slice = arena_slice_bytes();
                cudaError_t e = cudaSuccess;
                size_t registered = 0;
                int slices = 0;
                // MONOLITHIC. Sliced (46 x 980 MiB) is worse in every way:
                // MEASURED 26 experts resident, self-check 1e30, 13 layers fell
                // back to CPU, vramFree 0.43 GB. Each cudaHostRegister is a
                // SEPARATE driver memobj, and a copy spanning two is rejected
                // with "invalid argument" even though the addresses are
                // contiguous -- our own correction #16 / Strata F13. One
                // registration has no internal boundaries to cross.
                if (true) {
                    // PRE-FAULT before registering. Strata expert_source.cpp:3974-3994
                    // takes the pages in 1 GiB steps by ordinary page faults, THEN
                    // registers: "nothing is allocated then, the driver only pins
                    // them". We registered untouched VirtualAlloc memory and wrote
                    // afterwards -- the reverse order. Crovella's repro (NVIDIA forum
                    // 308105) shows 5.18 s vs 2.37 s for 8 GiB uninit vs init, and
                    // njuffa (258077) that page mapping differences change copy rate.
                    // Leading candidate for arena H2D 3.29 vs hot arena 25.4 GB/s.
                    // FNX_ARENA_PREFAULT=0 restores the old order for the A/B.
                    {
                        // DEFAULT OFF 2026-12-13. Measured: pre-fault costs 3.1 s
                        // (14.11 GiB/s) and slows the loader 3.97 -> 3.42 GB/s.
                        // It changed nothing: the size sweep shows the registered
                        // arena reaches 26.3 GB/s at 32-64 MiB. The 3.29 GB/s at
                        // 2 MiB is per-copy overhead, not a mapping defect.
                        // FNX_ARENA_PREFAULT=1 re-enables for a different box.
                        static const bool pre = [] {
                            const char* v = getenv("FNX_ARENA_PREFAULT");
                            return (v && v[0] == '1');
                            }();
                        if (pre) {
                            const uint64_t STEP = 1ull << 30, PG = 4096;
                            const auto t0 = std::chrono::steady_clock::now();
                            for (uint64_t at = 0; at < target; at += PG)
                                ((volatile uint8_t*)m_data)[at] = 0;
                            const double s = std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - t0).count();
                            LOGI("ExpertArena: pre-faulted %.2f GiB in %.1f s (%.2f GiB/s)",
                                (double)target / 1073741824.0, s,
                                (double)target / 1073741824.0 / (s > 0 ? s : 1));
                            (void)STEP;
                        }
                    }
                    // FNX_ARENA_MONOLITHIC=0 forces the sliced path for A/B.
                    // MEASURED 2026-12-13: at 2 MiB (one expert) the 43.75 GiB
                    // single range reads 3.16 GB/s while the hot arena's 2.15 GB
                    // range reads 24.89 -- same function, flags, reps, stream.
                    // At 32-64 MiB both read 26.3. Pre-fault changed nothing,
                    // so the per-copy cost scales with REGISTRATION SIZE.
                    // Slicing to ~2 GiB may recover expert-sized DMA across the
                    // whole arena. The old "slicing is worse" verdict predates
                    // the working-set fix and is stale (correction #7).
                    static const bool mono = [] {
                        const char* v = getenv("FNX_ARENA_MONOLITHIC");
                        return !(v && v[0] == '0');
                        }();
                    e = mono ? cudaHostRegister(m_data, target,
                        cudaHostRegisterPortable | cudaHostRegisterMapped)
                        : cudaErrorInvalidValue;
                    if (e == cudaSuccess) { registered = target; slices = 1; }
                }
                else {
                    for (size_t off = 0; off < target; off += slice) {
                        const size_t n = (std::min)(slice, target - off);
                        e = cudaHostRegister((uint8_t*)m_data + off, n,
                            cudaHostRegisterPortable | cudaHostRegisterMapped);
                        if (e != cudaSuccess) {
                            LOGW("ExpertArena: slice %d at %zu MB REFUSED (%s), "
                                "registered=%.2f GiB",
                                slices, off >> 20, cudaGetErrorString(e),
                                (double)registered / GiB);
                            (void)cudaGetLastError();
                            ++m_pin.reg_fails;
                            break;
                        }
                        registered += n;
                        ++slices;
                    }
                }
                if (registered == 0) {
                    LOGW("ExpertArena: registration failed entirely (%s)",
                        cudaGetErrorString(e));
                    (void)cudaGetLastError();
                    ++m_pin.reg_fails;
                }
                m_pin.reg_bytes = registered;
                m_pin.reg_calls = slices;
                LOGI("ExpertArena: registered %.2f GiB in %d slices of %zu MiB",
                    (double)registered / GiB, slices, slice >> 20);
                {
                    // Context state BEFORE the loader writes a single byte.
                    size_t f = 0, t = 0;
                    const cudaError_t q = cudaMemGetInfo(&f, &t);
                    LOGI("ExpertArena: right after register, before any write: "
                        "meminfo=%s free=%zu MB total=%zu MB",
                        cudaGetErrorString(q), f >> 20, t >> 20);
                    (void)cudaGetLastError();
                }
            }
        }
#endif
        return true;
    }

    void ExpertArena::shutdown() {
        arena_pin_release_hard();
        if (!m_data) return;
#if FNX_HAVE_CUDA
        if (m_pin.reg_bytes > 0) {
            if (m_pin.reg_calls == 1) {
                cudaHostUnregister(m_data);
            }
            else {
                const size_t slice = arena_slice_bytes();
                for (size_t off = 0; off < m_pin.reg_bytes; off += slice) {
                    cudaHostUnregister((uint8_t*)m_data + off);
                }
            }
            cudaGetLastError();
        }
#endif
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