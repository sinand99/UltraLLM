#include "forward.h"
#include "quant_ref.h"
#include "log.h"
#include "thread_pool.h"
#include "fnx_conv.h"
#include "../cuda/moe_stream.cuh"
#include "expert_arena.h"   // ExpertArena is only forward-declared via model_spec.h
#include "../cuda/gpu_mat.cuh"
#include "../cuda/gemv_quant.cuh"
#include "../cuda/graph_step.cuh"   // D2 combine kernel (hc_combine_dev, D1)
#include "../cuda/moe_graph.cuh"    // P11-G graph-resident MoE (device tables)
#include "../cuda/gdn_ab.cuh"       // P11-D D9 device alpha/beta dots
#include "qsa_pool.h"

// P10a: CUDA Graph capture/replay infrastructure
#include "graph_capture.h"
#include "host_graph_launch.hpp"  // P11-D D10b: WDDM-safe graph launch (Strata)
#include <memory>

// Set to 0 if src/cpu/vec_dot_avx2.cpp is not in the project yet.
#ifndef FNX_USE_FUSED_VDOT
#define FNX_USE_FUSED_VDOT 1
#endif
#if FNX_USE_FUSED_VDOT
#include "../cpu/vec_dot_avx2.h"
#endif

#include <cmath>
#include <cstring>
#include <functional>
#include <algorithm>
#include <numeric>
#include <thread>
#include <atomic>
#include <unordered_map>
#include <unordered_set>
#include <cuda_runtime.h>
#include "../cuda/hc_fused.cuh"
#include "../cuda/host_pin.cuh"   // P3c: cuda::h2d_bandwidth PCIe probe
// R1.3 A3: the ported rule headers (row 1.3; verbatim ports, tested in
// ktest prefill_rules{,2}_selftest). The auto-chunk scan (fit_out), the
// switch-point floor and the small-card rule are consumed by the planner
// itself (chunk_plan.cpp); this file keeps only what its own paths use:
// the equal cut and the floor default.
#include "prefill/chunk_plan.hpp"
#include "prefill/equal_cut_rule.hpp"
#include "prefill/stream_floor_rule.hpp"
#include <immintrin.h>
#include <chrono>
#include <cstdlib>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")

namespace fnx {
// FNX_MG_VERIFY v3 fingerprint helper (deterministic 64-bit FNV-1a).
static uint64_t fnv64(const void* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const unsigned char* b = (const unsigned char*)p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
static std::atomic<bool> g_mgSvcDbg{ false };
// P11-G2 measured-only graph-service stats (cumulative; log_diag prints the
// per-step delta on its own line): arrive wait, total service work, the
// split staged-memcpy vs fused_dot rows, and tier composition counts.
static std::atomic<int64_t> g_mgSvcArrNS{ 0 };
static std::atomic<int64_t> g_mgSvcWorkNS{ 0 };
static std::atomic<int64_t> g_mgSvcStgNS{ 0 };
static std::atomic<int64_t> g_mgSvcRowsNS{ 0 };
static std::atomic<int64_t> g_mgSvcRes{ 0 }, g_mgSvcStg{ 0 }, g_mgSvcCpu{ 0 };
// ---- FNX_TRACE=1: enter/exit markers on the graph/service/QSA path.
// A hang then shows up as a "> name" line with no matching "< name" line.
// (User rule 2026-12-21: instrument suspects; the CUDA API alone cannot
// tell a blocked host from a blocked device.) Also every graph/CUDA error
// on that path is LOGE-named at its call site. Off by default = no cost.
bool fnx_trc_on() {
    static const bool v = [] { const char* e = getenv("FNX_TRACE"); return e && e[0] == '1'; }();
    return v;
}
inline void fnx_trc(const char* s) { if (fnx_trc_on()) fprintf(stderr, "[TRC] %s\n", s); }
struct FnxTrc {
    const char* n; bool on;
    explicit FnxTrc(const char* name, bool enable) : n(name), on(enable) {
        if (on) fprintf(stderr, "[TRC] > %s\n", n);
    }
    ~FnxTrc() { if (on) fprintf(stderr, "[TRC] < %s\n", n); }
};

    // P10a.4: defined in infer_context.cpp, which is CUDA-free. Registered in
    // gpu_reserve_all once the GDN device workspace exists.
    extern void (*gdn_park_pull)(const InferContext*);
    extern void (*gdn_park_push)(const InferContext*);

    // ---------------- per-pass memory / fault diagnostic ----------------
    // The 100-180 ms decode outliers show CPU expert bandwidth collapsing
    // (24 -> 7 GB/s) while gemv d2h jumps. Two possible causes: Windows is
    // trimming this process, or WDDM is paging VRAM. PageFaultCount +
    // WorkingSet + availPhys + VRAM-free, per pass, separates them.
    // Cost: 2 syscalls + 1 cudaMemGetInfo, a few microseconds, main thread.
    struct MemSnap {
        DWORD     faults = 0;
        SIZE_T    ws = 0, peak = 0;
        ULONGLONG avail = 0;
        ULONGLONG cpu100ns = 0;   // process kernel+user CPU time
        bool      valid = false;
    };
    static MemSnap g_mem_prev;

    static MemSnap mem_take() {
        MemSnap s;
        PROCESS_MEMORY_COUNTERS pmc{};
        pmc.cb = sizeof pmc;
        if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) {
            s.faults = pmc.PageFaultCount;
            s.ws = pmc.WorkingSetSize;
            s.peak = pmc.PeakWorkingSetSize;
        }
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof ms;
        if (GlobalMemoryStatusEx(&ms)) s.avail = ms.ullAvailPhys;
        FILETIME tc, te, tk, tu;
        if (GetProcessTimes(GetCurrentProcess(), &tc, &te, &tk, &tu)) {
            ULARGE_INTEGER kk, uu;
            kk.LowPart = tk.dwLowDateTime; kk.HighPart = tk.dwHighDateTime;
            uu.LowPart = tu.dwLowDateTime; uu.HighPart = tu.dwHighDateTime;
            s.cpu100ns = kk.QuadPart + uu.QuadPart;
        }
        s.valid = true;
        return s;
    }

    // Delta covers one whole pass INCLUDING the sampler and log write that
    // main.cpp does between passes, because the previous snapshot was taken
    // at the end of the previous pass.
    static void mem_log_pass() {
        const MemSnap cur = mem_take();
        const DWORD df = g_mem_prev.valid ? (cur.faults - g_mem_prev.faults) : 0;
        const double dws = g_mem_prev.valid
            ? ((double)cur.ws - (double)g_mem_prev.ws) / 1e6 : 0.0;
        size_t vfree = 0, vtot = 0;
        cuda::native_mem_info(vfree, vtot);
        const double dcpu = g_mem_prev.valid
            ? (double)(cur.cpu100ns - g_mem_prev.cpu100ns) / 1e4 : 0.0;
        LOGI("fwd: mem: faults=%lu (+%lu) ws=%.0f MB (%+.0f) peak=%.0f MB "
            "availPhys=%.2f GB vramFree=%.2f GB cpu=%.1f ms",
            (unsigned long)cur.faults, (unsigned long)df,
            (double)cur.ws / 1e6, dws, (double)cur.peak / 1e6,
            (double)cur.avail / 1e9, (double)vfree / 1e9, dcpu);
        // Residency watchdog. WDDM evicts our allocations when a desktop client
        // allocates against a near-full card; the signature is a decode round
        // several times its usual time at full utilisation (measured elsewhere:
        // Flash-Next 90 -> 4.6 tok/s at a 1 GiB headroom with a browser open).
        // MEASURED here: vramFree 0.54-0.60 GB at reserve 768 with a
        // GPU-accelerated browser, and NO collapse -- so this warns rather than
        // shrinks the cache. 512 MB is below every observed healthy value.
        if (vfree < (size_t)512 * 1024 * 1024)
            LOGW("fwd: VRAM residency risk: %.2f GB free -- a desktop client "
                "allocating now can evict model pages (WDDM paging)",
                (double)vfree / 1e9);
        g_mem_prev = cur;
    }

    // ---- phase timing (nanoseconds, accumulated per forward pass) ----
    static std::atomic<int64_t> g_ns_dense{ 0 };
    static std::atomic<int64_t> g_ns_moe{ 0 };
    static std::atomic<int64_t> g_ns_gdn{ 0 };
    static std::atomic<int64_t> g_ns_head{ 0 };
    // P11-D gap attribution. A ScopedNs window marks the host as inside a
    // phase. g_ns_covered accumulates ONLY the outermost window's time, so
    //   in-loop unaccounted host time = g_ns_layerloop - g_ns_covered
    // exactly (nested windows add to their phase bucket but not to covered).
    // The counter is not thread_local on purpose: every pool lambda that
    // opens a window runs INSIDE an enclosing main-thread window and joins
    // before it closes (checked: parallel_for bodies contain only SubNs),
    // so a single counter models the nesting correctly.
    static int g_span_depth = 0;                 // main-thread nesting
    static std::atomic<int64_t> g_ns_covered{ 0 };
    struct ScopedNs {
        std::atomic<int64_t>& acc;
        std::chrono::steady_clock::time_point t0;
        explicit ScopedNs(std::atomic<int64_t>& a)
            : acc(a), t0(std::chrono::steady_clock::now()) { ++g_span_depth; }
        ~ScopedNs() {
            const int64_t el = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count();
            acc.fetch_add(el);
            if (--g_span_depth == 0) g_ns_covered.fetch_add(el);
        }
    };

    // ---- sub-phase timing: attribute the untimed gap and split MoE ----
    enum SubPhase {
        P_WEIGHTS = 0,   // constant-vector dequant (cached after first call)
        P_HC_NORM,       // hc_mix: 4x rms_norm + weight scale
        P_HC_COMB,       // hc_mix: sigmoid combine + inv_hc scale
        P_HC_INJ,        // hc_combine: res += blk * w
        P_MOE_A,         // gate + up + SwiGLU
        P_MOE_B,         // down projection
        P_MOE_REDUCE,    // NU x E weighted reduction
        P_GDN_AB,        // alpha/beta fp64 mat_vec
        P_GDN_CONV,      // conv taps + silu
        P_GDN_EPI,       // per-head rms_norm + gate (gemv excluded)
        P_QSA_ATT,       // scores + softmax + value accumulation
        P_MOE_PLAN,      // bucket/active build + split/cr loops
        P_MOE_SUBMIT,    // moe_gu_batch_submit (host submission only)
        P_MOE_WAIT,      // moe_gu_batch_finish + async shexp collect (stream waits)
        P_SHEXP,         // post-reduce shared-expert block (gate/silu/GEMV now elsewhere)
        // P5-pre: the gap was called "~2.4 ms unattributed". It is not: the
        // per-step diagnostics run INSIDE the measured wall (6 LOGI + a 200-rep
        // cpu probe + cudaMemGetInfo, ~2.5 ms by the verbose A/B's 0.36 ms/line).
        // These three name the remaining host work so P5a can be sized against
        // real model work rather than against our own instrumentation.
        P_ROUTER,        // softmax(NX) + partial_sort top-NU, per layer
        P_EMBED,         // token_embd dequant + res broadcast
        P_PLE,           // the one PLE layer
        // ---- gap attribution (instrumentation only, no behaviour change) ----
        P_ALLOC,     // Act::alloc / alloc_nz : resize + assign-zero, ALL sites
        P_COPY,      // acc -> blk copy loop after the MoE reduce
        P_NORM,      // GDN l2_norm(qn,kn) loop
        P_ROPE,      // QSA freq table + rope loops
        P_IDXMASK,   // P6a selection-mask build (score_pick + fill_mask)
        P_KVWRITE,   // QSA K/V cache write copies
        P_COUNT
    };
    static std::atomic<int64_t> g_ns_sub[P_COUNT] = {};
    struct SubNs {
        int idx;
        std::chrono::steady_clock::time_point t0;
        explicit SubNs(int i) : idx(i), t0(std::chrono::steady_clock::now()) {}
        ~SubNs() {
            g_ns_sub[idx].fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count());
        }
    };

    // ================================================================== P1a variants
    // Formula-variant selector, read from the environment at the top of EVERY
    // forward_run (never a static init) so fnx_fwd --sweep can change it between
    // passes. Read-only for the rest of the pass, including worker threads.
    //
    // Deliberately reads the env directly rather than ref::Variant's fields, so
    // this file depends on no spellings inside fnx_refmath.h. The env contract is
    // the one main.cpp's clear_ref_env() writes and ref::describe() prints.
    //
    // hc_low : 0 silu(d/hc)   1 silu(d)/hc     2 silu(d)
    // hc_rd  : 0 mean(xn*sig) 1 sum(xn*sig)   2 mean(xn)*mean(sig)
    // hc_wr  : 0 2*sig(inj/hc) 1 2*sig(inj)  2 sig(inj/hc)  3 2*silu(inj/hc)
    // ple_sc : 0 1/sqrt(E)    1 none          2 1/sqrt(E*hc) 3 1/E
    // ple_sh : 0 signed sqrt, floor 1e-6      1 no floor     2 plain  3 sqrt(|s|)
    // hmap   : 0 consecutive (h/grp)          1 strided (h%Hk)   <- 1 VERIFIED
    // qsplit : 0 per-head interleaved         1 two halves
    // gdn_gate / qsa_gate : 0 sigmoid         1 silu
    // rope   : 0 neox split-half              1 gpt-j interleaved
    struct RefSel {
        bool on = false;
        int hc_low = 0, hc_rd = 0, hc_wr = 0;
        int ple_sc = 0, ple_sh = 0;
        int hmap = 1, qsplit = 0;
        int gdn_gate = 0, qsa_gate = 0, rope = 0;
        // ---- round 2: ORDER-of-operations variants (all 0 = today) ----
        int gdn_normord = 0;   // 0 norm(o)*w*sig(z)   1 norm(o*sig(z))*w
        int hc_src = 0;   // 0 gated mean of xn   1 gated mean of raw x
        int hc_inj = 0;   // 0 inject reads xn    1 inject reads raw x
        int ple_add = 0;   // 0 gated+cout         1 cout only   2 gated only
        int gdn_qsc = 0;   // 0 1/sqrt(Sk)         1 none
        int qsa_sc = 0;   // 0 1/sqrt(Dh)         1 1/sqrt(nr)  2 none
        int qsa_knorm = 0; // 0 rms_norm_w(Kf,nk) 1 raw copy
        int gdn_dec = 0;   // 0 decay before prediction 1 decay in update only
        int qsa_hmap = 0;  // 0 tiled h/grp 1 strided h%Hkv
    };
    static RefSel g_ref;


    // ---- P9a: host FWHT-256, orthonormal, in place ------------------------
    // Element index = i*32 + lane, so flat strides 1..16 are the GPU kernel's
    // shfl_xor stages and 32..128 are its register stages: SAME pair order,
    // same association. Scale 1/16 on LOAD, exactly as fwht256_kernel does.
    // Host because k/v/ao are host arrays here; a GPU round-trip per layer
    // would cost more than the transform at T=1.
    static void fwht256_host_inplace(float* a) {
        for (int j = 0; j < 256; ++j) a[j] *= 0.0625f;
        for (int h = 1; h < 256; h *= 2)
            for (int j = 0; j < 256; j += 2 * h)
                for (int k = 0; k < h; ++k) {
                    const float x = a[j + k], y = a[j + k + h];
                    a[j + k] = x + y;
                    a[j + k + h] = x - y;
                }
    }
    // Rotate every head slice of one row. Dh must be 256.
    static void fwht256_row(float* row, int64_t n_heads) {
        for (int64_t h = 0; h < n_heads; ++h) fwht256_host_inplace(row + h * 256);
    }

    // ---- P9a: one KV row slice as F32 -----------------------------------
    // F32 storage: return the cache pointer, no copy (path unchanged).
    // Q8 storage: dequantize ONLY the requested head slice. off is hk*Dh and
    // Dh=256, a multiple of the 32-value block, so the boundary is exact and
    // we touch Dh/32 blocks rather than kv_dim/32 -- half the work.
    // Separate K and V scratch so a caller may hold one of each.
    static const float* kv_row_f32(const fnx::InferContext* c, int qidx, bool is_v,
        int64_t pos, int64_t kv_dim, int64_t off, int64_t n) {
        if (!c->kv_q8) {
            const auto& vv = is_v ? c->qsa_v : c->qsa_k;
            return vv[(size_t)qidx].data() + (size_t)(pos * kv_dim) + off;
        }
        static thread_local std::vector<float> sk, sv;
        std::vector<float>& sc = is_v ? sv : sk;
        if (sc.size() < (size_t)n) sc.resize((size_t)n);
        const auto& vv = is_v ? c->qsa_v8 : c->qsa_k8;
        fnx::q8_dequant_row(vv[(size_t)qidx].data()
            + (size_t)pos * c->kv_row_bytes() + (size_t)(off / 32) * 34,
            sc.data(), n);
        return sc.data();
    }

    static int ref_env(const char* k, int def) {
        const char* e = getenv(k);
        return (e && *e) ? atoi(e) : def;
    }
    static void ref_load() {
        g_ref.on = ref_env("FNX_REF_MATH", 0) != 0;
        g_ref.hc_low = ref_env("FNX_REF_HC_LOW", 0);
        g_ref.hc_rd = ref_env("FNX_REF_HC_READ", 0);
        g_ref.hc_wr = ref_env("FNX_REF_HC_WRITE", 0);
        g_ref.ple_sc = ref_env("FNX_REF_PLE_SCALE", 0);
        g_ref.ple_sh = ref_env("FNX_REF_PLE_SHAPE", 0);
        g_ref.hmap = ref_env("FNX_REF_HEADMAP", 1);
        g_ref.qsplit = ref_env("FNX_REF_QSPLIT", 0);
        g_ref.gdn_gate = ref_env("FNX_REF_GDN_GATE", 0);
        g_ref.qsa_gate = ref_env("FNX_REF_QSA_GATE", 0);
        g_ref.rope = ref_env("FNX_REF_ROPE", 0);
        g_ref.gdn_normord = ref_env("FNX_REF_GDN_NORMORD", 0);
        g_ref.hc_src = ref_env("FNX_REF_HC_SRC", 0);
        g_ref.hc_inj = ref_env("FNX_REF_HC_INJ", 0);
        g_ref.ple_add = ref_env("FNX_REF_PLE_ADD", 0);
        g_ref.gdn_qsc = ref_env("FNX_REF_GDN_QSC", 0);
        g_ref.qsa_sc = ref_env("FNX_REF_QSA_SC", 0);
        g_ref.qsa_knorm = ref_env("FNX_REF_QSA_KNORM", 0);
        g_ref.gdn_dec = ref_env("FNX_REF_GDN_DEC", 0);
        g_ref.qsa_hmap = ref_env("FNX_REF_QSA_HMAP", 0);
    }

    // ================================================================== switches
    // IQ4_NL MoE GPU kernel is validated but streaming ~900 KB/expert from pageable
    // file-backed mmap costs more than the compute it replaces. Re-enable at P5
    // (pinned arena + resident VRAM expert cache).
    static constexpr bool MOE_GPU_DOWN = false;

    // fp32 accumulation. The fp64 default bought bit-parity with the scalar
    // reference, nothing else -- the state update was already fp32 FMA.
    // Strata and llama.cpp both accumulate fp32; matching them is the target.
    // FNX_DOT_FP32=0 restores the fp64 arm for A/B.
#define FNX_DOT_FP32 1

// ================================================================== small math
    static inline float sig(float x) { return 1.0f / (1.0f + expf(-x)); }
    static inline float silu(float x) { return x * sig(x); }
    static inline float splus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

    // llama.cpp defaults cparams.type_k/type_v to GGML_TYPE_F16; our QSA KV is F32.
    // F16 carries ~2.4e-4 RMS relative error per stored K/V value vs 6e-8 for F32.
    // Emulate the reference's storage rounding to test whether that is the P1a
    // residual. Default OFF; ids may move, so this is gated, not shipped.
    static bool kv_f16_wanted() {
        static int v = -1;
        if (v < 0) { const char* e = getenv("FNX_KV_F16"); v = (e && e[0] == '1') ? 1 : 0; }
        return v != 0;
    }

    // F32 -> F16 (round-to-nearest-even) -> F32. Integer only: MSVC 14.52 does
    // not expose _cvtss_sh / _cvtsh_ss here, and this needs no header.
    // Matches ggml's F32->F16 KV storage rounding bit-for-bit.
    static inline float f16_round(float f) {
        uint32_t x; std::memcpy(&x, &f, 4);
        // F32 sign is bit 31. Taking (x>>16)&0x8000 yields the F16 sign width
        // and, OR'd into an F32 pattern, corrupts a mantissa bit instead:
        // -1.0f became +1.00390625. Measured 26988/54272 bound violations.
        const uint32_t sg = x & 0x80000000u;
        const uint32_t re = (x >> 23) & 0xFFu;
        uint32_t mt = x & 0x7FFFFFu;
        int      e = (int)re - 112;              // unbiased - 127 + 15
        uint32_t m;
        if (re == 0xFFu) {                        // Inf / NaN
            e = 31; m = 0x400u | (mt ? 0x200u : 0u);
        }
        else if (e >= 31) {                     // overflow -> Inf
            e = 31; m = 0x400u;
        }
        else if (e <= 0) {                      // half subnormal or zero
            if (e < -10) { e = 0; m = 0; }
            else {
                mt |= 0x800000u;                  // restore implicit 1
                const uint32_t sh = (uint32_t)(14 - e);
                m = mt >> sh;
                const uint32_t rem = mt & ((1u << sh) - 1u);
                const uint32_t hf = 1u << (sh - 1);
                if (rem > hf || (rem == hf && (m & 1u))) ++m;
                e = 0;
                if (m >= 0x400u) { e = 1; m = 0; }   // carried into smallest normal
            }
        }
        else {                                  // half normal
            m = mt >> 13;
            const uint32_t rem = mt & 0x1FFFu;
            if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) ++m;
            if (m >= 0x400u) { m = 0; ++e; }
            if (e >= 31) { e = 31; m = 0x400u; }
        }
        const uint32_t hm = m & 0x3FFu;
        uint32_t out;
        if (e == 0) {
            if (hm == 0) out = sg;
            else {
                int k = -1; uint32_t v = hm;
                do { v <<= 1; ++k; } while (!(v & 0x400u));
                out = sg | ((uint32_t)(112 - k) << 23) | ((v & 0x3FFu) << 13);
            }
        }
        else if (e == 31) {
            out = sg | 0x7F800000u | (hm << 13);
        }
        else {
            out = sg | ((uint32_t)(e + 112) << 23) | (hm << 13);
        }
        float r; std::memcpy(&r, &out, 4);
        return r;
    }

#if FNX_DOT_FP32
    static inline double dot(const float* a, const float* b, int64_t n) {
        int64_t i = 0;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        for (; i + 16 <= n; i += 16) {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        }
        for (; i + 8 <= n; i += 8)
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        __m256 s = _mm256_add_ps(s0, s1);
        __m128 t = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        t = _mm_hadd_ps(t, t); t = _mm_hadd_ps(t, t);
        double r = (double)_mm_cvtss_f32(t);
        for (; i < n; ++i) r += (double)a[i] * (double)b[i];
        return r;
    }
#else
    static inline double dot(const float* a, const float* b, int64_t n) {
        int64_t i = 0;
        __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
        __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
        for (; i + 16 <= n; i += 16) {
            const __m256 va0 = _mm256_loadu_ps(a + i), vb0 = _mm256_loadu_ps(b + i);
            const __m256 va1 = _mm256_loadu_ps(a + i + 8), vb1 = _mm256_loadu_ps(b + i + 8);
            s0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(va0)),
                _mm256_cvtps_pd(_mm256_castps256_ps128(vb0)), s0);
            s1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(va0, 1)),
                _mm256_cvtps_pd(_mm256_extractf128_ps(vb0, 1)), s1);
            s2 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(va1)),
                _mm256_cvtps_pd(_mm256_castps256_ps128(vb1)), s2);
            s3 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(va1, 1)),
                _mm256_cvtps_pd(_mm256_extractf128_ps(vb1, 1)), s3);
        }
        for (; i + 4 <= n; i += 4)
            s0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(a + i)),
                _mm256_cvtps_pd(_mm_loadu_ps(b + i)), s0);
        const __m256d s = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
        const __m128d t = _mm_add_pd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd(s, 1));
        double r = _mm_cvtsd_f64(t) + _mm_cvtsd_f64(_mm_unpackhi_pd(t, t));
        for (; i < n; ++i) r += (double)a[i] * (double)b[i];
        return r;
    }
#endif

    // ---- P9b: QSA score dot, fp32 option ----
    // Scoped to the QSA KQ score loop ONLY. GDN recurrence, alpha/beta, PLE
    // gate, shexp router and the head fallback all keep the fp64 dot().
    // cpu_probe_ns() also keeps dot(), so the clock yardstick stays
    // comparable across arms.
    //
    // The fp32 body below is a verbatim copy of the FNX_DOT_FP32=1 branch of
    // dot() above: same two accumulators, same 16/8/scalar loop structure,
    // same hsum tree, same double tail. So this is exactly "the global fp32
    // switch, applied to one call site".
    //
    // NOT bit-exact vs fp64: each product rounds to 24 bits instead of being
    // exact in double. Default OFF; gate on 32/32 ids + KL.
    //
    // Thread-safe init: function-local static const with an IIFE is
    // guaranteed initialised once by C++11. The `static int v=-1` pattern
    // used elsewhere in this file races when called from pool workers.
    static inline bool qsa_fp32_wanted() {
        static const bool v = [] {
            const char* e = getenv("FNX_QSA_FP32");
            return (e && e[0] == '1');
            }();
        return v;
    }

    static inline double qsa_dot(const float* a, const float* b, int64_t n) {
        if (!qsa_fp32_wanted()) return dot(a, b, n);
        int64_t i = 0;
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        for (; i + 16 <= n; i += 16) {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        }
        for (; i + 8 <= n; i += 8)
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        const __m256 s = _mm256_add_ps(s0, s1);
        __m128 t = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        t = _mm_hadd_ps(t, t); t = _mm_hadd_ps(t, t);
        double r = (double)_mm_cvtss_f32(t);
        for (; i < n; ++i) r += (double)a[i] * (double)b[i];
        return r;
    }

    // CPU rate yardstick. PBO2 + Curve Optimizer pulls clocks continuously under
    // AVX2 load, so a probe taken BEFORE the work misses it. Called at entry and
    // at exit; the EXIT number reflects the clock the pass actually ran at.
    static double cpu_probe_ns() {
        const int NP = 4096;
        std::vector<float> pa(NP), pb(NP);
        for (int i = 0; i < NP; ++i) {
            pa[i] = (float)(i % 97) * 0.01f;
            pb[i] = (float)(i % 89) * 0.01f;
        }
        volatile double sink = 0.0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 200; ++rep) sink += dot(pa.data(), pb.data(), NP);
        return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0).count() / 200.0;
    }

    // fp32 sum, four lanes. Same formula as Strata's norm_sum + rsqrtf:
    // scale = 1/sqrt(mean(x^2) + eps). 1/sqrtf is correctly rounded where
    // rsqrtf is ~2 ulp; the delta is ~1e-7 relative, far under the KL gate.
    static inline float sq_sum_f32(const float* x, int64_t n) {
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        int64_t i = 0;
        for (; i + 16 <= n; i += 16) {
            const __m256 v0 = _mm256_loadu_ps(x + i);
            const __m256 v1 = _mm256_loadu_ps(x + i + 8);
            a0 = _mm256_fmadd_ps(v0, v0, a0);
            a1 = _mm256_fmadd_ps(v1, v1, a1);
        }
        __m256 s = _mm256_add_ps(a0, a1);
        __m128 t4 = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        t4 = _mm_hadd_ps(t4, t4);
        t4 = _mm_hadd_ps(t4, t4);
        float acc = _mm_cvtss_f32(t4);
        for (; i < n; ++i) acc += x[i] * x[i];
        return acc;
    }
    static void rms_norm(const float* x, float* y, int64_t n, float eps) {
        const float sc = 1.0f / sqrtf(sq_sum_f32(x, n) / (float)n + eps);
        for (int64_t i = 0; i < n; ++i) y[i] = x[i] * sc;
    }
    static void rms_norm_w(const float* x, float* y, int64_t n, float eps, const float* w) {
        rms_norm(x, y, n, eps);
        for (int64_t i = 0; i < n; ++i) y[i] *= w[i];
    }
    static void l2_norm(const float* x, float* y, int64_t n, float eps) {
        const float sc = 1.0f / sqrtf(sq_sum_f32(x, n) + eps);
        for (int64_t i = 0; i < n; ++i) y[i] = x[i] * sc;
    }
    static void softmax(float* v, int64_t n) {
        float mx = v[0];
        for (int64_t i = 1; i < n; ++i) mx = std::max(mx, v[i]);
        float s = 0.0f;
        for (int64_t i = 0; i < n; ++i) { v[i] = expf(v[i] - mx); s += v[i]; }
        const float inv = 1.0f / s;
        for (int64_t i = 0; i < n; ++i) v[i] *= inv;
    }

    // Default ON. Measured 2026-11-22: fwd logprob RMS 0.845685 and top20 17/20
    // UNCHANGED vs MSVC expf; all 8 generated ids identical across three runs.
    // Individual logprobs move <=1.3e-5. FNX_FAST_SIG=0 restores the scalar path.
    static bool fast_sig() {
        static int v = -1;
        if (v < 0) { const char* e = getenv("FNX_FAST_SIG"); v = (e && e[0] == '0') ? 0 : 1; }
        return v != 0;
    }

    // D3b-1: on the T=1 device path the GDN chain graph does NOT need a host
    // sync after launch. Its endpoints live in per-layer pinned slots and every
    // real consumer (ssm GEMV) reads the device side on the same stream, so a
    // deferred launch removes one host round-trip per GDN layer per token.
    // FNX_GDN_SYNC=1 restores the old synchronous per-layer behavior.
    static bool gdn_chain_deferred() {
        static int v = -1;
        if (v < 0) { const char* e = getenv("FNX_GDN_SYNC"); v = (e && e[0] == '1') ? 0 : 1; }
        return v != 0;
    }

    // P11-D D9: device alpha/beta dots. DEFAULT ON; FNX_GDN_AB_DEV=0 restores
    // the host dots (bit-exact fallback arm for A/B).
    static bool gdn_ab_dev_wanted() {
        static int v = -1;
        if (v < 0) { const char* e = getenv("FNX_GDN_AB_DEV"); v = (e && e[0] == '0') ? 0 : 1; }
        return v != 0;
    }

    // e^x, x clamped to [-87,88]. That range maps to k in [-126,127], so 2^k is
    // always a normal float and the result stays in [1.6e-38, 2.4e38] — no overflow,
    // no subnormal intermediate. Saturation is correct at both ends.
    static inline __m256 exp_ps256(__m256 x) {
        x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(88.0f));
        const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        // two-step ln2 reduction keeps f accurate to ~1e-9
        __m256 f = _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693145752f), x);
        f = _mm256_fnmadd_ps(kf, _mm256_set1_ps(1.42860682e-6f), f);
        __m256 p = _mm256_set1_ps(1.9875691500E-4f);
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.3981999507E-3f));
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(8.3334519073E-3f));
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(4.1665795894E-2f));
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.6666665459E-1f));
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(5.0000001201E-1f));
        p = _mm256_fmadd_ps(_mm256_mul_ps(p, f), f, _mm256_add_ps(f, _mm256_set1_ps(1.0f)));
        const __m256i e = _mm256_slli_epi32(
            _mm256_add_epi32(_mm256_cvtps_epi32(kf), _mm256_set1_epi32(127)), 23);
        return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
    }

    static inline __m256 sig_ps256(__m256 x) {
        const __m256 nx = _mm256_xor_ps(x, _mm256_set1_ps(-0.0f));   // -x
        return _mm256_div_ps(_mm256_set1_ps(1.0f),
            _mm256_add_ps(_mm256_set1_ps(1.0f), exp_ps256(nx)));
    }

    // v[i] = v[i] * sig(v[i])
    static void silu_inplace(float* v, int64_t n) {
        int64_t i = 0;
        if (fast_sig()) {
            for (; i + 8 <= n; i += 8) {
                const __m256 x = _mm256_loadu_ps(v + i);
                _mm256_storeu_ps(v + i, _mm256_mul_ps(x, sig_ps256(x)));
            }
        }
        for (; i < n; ++i) v[i] = silu(v[i]);
    }

    // dst[i] = (g[i] * sig(g[i])) * u[i]   — same order as silu(g)*u
    static void swiglu_block(float* dst, const float* g, const float* u, int64_t n) {
        int64_t i = 0;
        if (fast_sig()) {
            for (; i + 8 <= n; i += 8) {
                const __m256 gv = _mm256_loadu_ps(g + i);
                const __m256 s = _mm256_mul_ps(gv, sig_ps256(gv));
                _mm256_storeu_ps(dst + i, _mm256_mul_ps(s, _mm256_loadu_ps(u + i)));
            }
        }
        for (; i < n; ++i) dst[i] = silu(g[i]) * u[i];
    }

    // ================================================================== host matrix
    struct Mat {
        int64_t rows = 0, cols = 0;
        std::vector<float> w;
        float* row(int64_t r) { return w.data() + (size_t)r * cols; }
        const float* row(int64_t r) const { return w.data() + (size_t)r * cols; }
        void alloc(int64_t r, int64_t c) { rows = r; cols = c; w.resize((size_t)r * c); }
    };

    static bool mat_load(const ModelSpec& m, const char* name, Mat& M, std::string& err,
        int64_t slice = 0) {
        const ModelSpec::Tensor* t = m.find(name);
        if (!t) { err = std::string("missing tensor ") + name; return false; }
        M.alloc(t->ne[1], t->ne[0]);
        for (int64_t r = 0; r < M.rows; ++r) {
            const uint8_t* p = m.row(*t, r, slice);
            if (!p) { err = std::string("row out of range ") + name; return false; }
            if (!dequantize_row(t->type, p, M.row(r), M.cols)) {
                err = std::string("dequant failed ") + name; return false;
            }
        }
        return true;
    }
    static bool vec_load(const ModelSpec& m, const char* name, std::vector<float>& v,
        std::string& err) {
        const ModelSpec::Tensor* t = m.find(name);
        if (!t) { err = std::string("missing tensor ") + name; return false; }
        v.resize((size_t)t->ne[0]);
        return dequantize_row(t->type, m.row(*t, 0, 0), v.data(), t->ne[0]);
    }
    static bool flat_load(const ModelSpec& m, const char* name, std::vector<float>& v,
        std::string& err) {
        const ModelSpec::Tensor* t = m.find(name);
        if (!t) { err = std::string("missing tensor ") + name; return false; }
        v.resize((size_t)t->nelem);
        const int64_t n2 = (t->n_dims >= 3) ? t->ne[2] : 1;
        for (int64_t i2 = 0; i2 < n2; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                const uint8_t* p = m.row(*t, i1, i2);
                if (!p) { err = std::string("row out of range ") + name; return false; }
                float* dst = v.data() + ((size_t)i2 * (size_t)t->ne[1] + (size_t)i1) * (size_t)t->ne[0];
                if (!dequantize_row(t->type, p, dst, t->ne[0])) {
                    err = std::string("dequant failed ") + name; return false;
                }
            }
        }
        return true;
    }

    // Per-layer CONSTANT vectors (hc norms, ssm_conv1d, ssm_dt/a/norm, q/k norms,
    // shexp router, PLE norms/conv). These were re-dequantized EVERY token:
    // ~2.7M floats = 10.7 MB of alloc + memcpy across ~230 std::vector allocations,
    // 132 of them >16 KB (NT heap, not LFH). Dequantize once, keep forever.
    // Same bytes, same dequantize_row -> bit-identical values.
    static std::unordered_map<std::string, std::vector<float>> g_vec_cache;
    static std::unordered_map<std::string, std::vector<float>> g_flat_cache;

    static const std::vector<float>* cached_vec(const ModelSpec& m, const std::string& name,
        std::string& err) {
        SubNs _t(P_WEIGHTS);
        auto it = g_vec_cache.find(name);
        if (it != g_vec_cache.end()) return &it->second;
        std::vector<float> v;
        if (!vec_load(m, name.c_str(), v, err)) return nullptr;
        it = g_vec_cache.emplace(name, std::move(v)).first;
        return &it->second;
    }
    static const std::vector<float>* cached_flat(const ModelSpec& m, const std::string& name,
        std::string& err) {
        SubNs _t(P_WEIGHTS);
        auto it = g_flat_cache.find(name);
        if (it != g_flat_cache.end()) return &it->second;
        std::vector<float> v;
        if (!flat_load(m, name.c_str(), v, err)) return nullptr;
        it = g_flat_cache.emplace(name, std::move(v)).first;
        return &it->second;
    }

    // ssm_conv1d / ple_conv1d arrive as [C][K] from flat_load. The channel-major
    // scalar loop reads K source rows at a C*4-byte stride. Transposing to
    // [K][C] ONCE makes the inner loop K contiguous 8-wide mul+adds.
    // fnx_convtest: mul+add is bit-exact vs the compiled scalar loop; FMA is not
    // (MSVC did not contract). use_fma=false always.
    static std::unordered_map<std::string, std::vector<float>> g_convT_cache;
    static const std::vector<float>* cached_convT(const ModelSpec& m, const std::string& name,
        int64_t C, int64_t K, std::string& err) {
        auto it = g_convT_cache.find(name);
        if (it != g_convT_cache.end()) return &it->second;
        const std::vector<float>* w = cached_flat(m, name, err);
        if (!w) return nullptr;
        if (w->size() != (size_t)(C * K)) { err = "conv size mismatch " + name; return nullptr; }
        std::vector<float> t((size_t)(C * K));
        for (int64_t k = 0; k < K; ++k)
            for (int64_t c = 0; c < C; ++c)
                t[(size_t)k * C + c] = (*w)[(size_t)c * K + k];
        it = g_convT_cache.emplace(name, std::move(t)).first;
        return &it->second;
    }

    static inline void mat_vec(const Mat& M, const float* x, float* y) {
        for (int64_t r = 0; r < M.rows; ++r) y[r] = (float)dot(M.row(r), x, M.cols);
    }
    // Per-layer constant small matrices (ssm_alpha / ssm_beta: BF16 [48 x 2560]).
    // mat_load() every token cost 36 layers x 2 x 491 KB = 35 MB of alloc + memset
    // + dequant per token. Dequantize once, keep forever. Values bit-identical.
    static std::unordered_map<std::string, Mat> g_small_mat_cache;
    static const Mat* small_mat(const ModelSpec& m, const std::string& name, std::string& err) {
        auto it = g_small_mat_cache.find(name);
        if (it == g_small_mat_cache.end()) {
            Mat tmp;
            if (!mat_load(m, name.c_str(), tmp, err)) return nullptr;
            it = g_small_mat_cache.emplace(name, std::move(tmp)).first;
        }
        return &it->second;
    }

    static std::string L_name(uint32_t L, const char* sfx) {
        return "blk." + std::to_string(L) + "." + sfx;
    }

    // ================================================================== fused helpers
    static inline bool fused_ok(uint32_t type, int64_t n) {
#if FNX_USE_FUSED_VDOT
        return vec_dot_fused_supported(type, n);
#else
        (void)type; (void)n; return false;
#endif
    }
    static inline bool fused_dot(uint32_t type, const uint8_t* row, const float* x,
        int64_t n, float& out) {
#if FNX_USE_FUSED_VDOT
        return vec_dot_fused(type, row, x, n, out);
#else
        (void)type; (void)row; (void)x; (void)n; out = 0.0f; return false;
#endif
    }

    // ================================================================== GPU caches
    static std::unordered_map<std::string, cuda::GpuMat> g_gpu_cache;
    static size_t g_gpu_bytes = 0;
    static const size_t GPU_BUDGET_BYTES = (size_t)6 * 1024 * 1024 * 1024
        + (size_t)800 * 1024 * 1024; // 6.8 GB

    static std::atomic<int64_t> g_gpu_ok_count{ 0 };
    static std::atomic<int64_t> g_gpu_fail_count{ 0 };
    static std::atomic<int64_t> g_gpu_upload_count{ 0 };

    static std::atomic<int64_t> g_moe_upload_count{ 0 };
    static std::atomic<int64_t> g_moe_gpu_count{ 0 };
    // GAP LOCALISER: wall inside the per-layer loop, measured between
    // consecutive iteration heads (covers NL-1 of NL). Answers whether the
    // unattributed prefill gap is inside the loop or in setup/teardown.
    static std::atomic<int64_t> g_ns_layerloop{ 0 };
    static std::atomic<int64_t> g_moe_fused_count{ 0 };
    static std::atomic<int64_t> g_moe_cpu_count{ 0 };
    // Compulsory CPU expert weight traffic. Counts each distinct (layer,expert)
    // ONCE: rows sharing an expert re-read the same bytes, and phase A/B keep a
    // thread's row slice L2-resident. Lower bound on actual DRAM traffic.
    static std::atomic<int64_t> g_moe_cpu_bytes{ 0 };

    // Native-format dense cache: weights stay quantized in VRAM, dequant in-kernel.
    struct NativeEntry { int slot; int kind; int64_t rows, cols; };
    static std::unordered_map<std::string, NativeEntry> g_native_cache;
    static int g_native_next_slot = 0;
    static std::atomic<int64_t> g_native_upload_count{ 0 };
    static std::atomic<int64_t> g_native_ok_count{ 0 };

    // Which formats still take the FP32 upload path (diagnostic).
    static std::unordered_map<uint32_t, std::pair<int, size_t>> g_fp32_by_type;

    // kind: 0=Q6_K 1=BF16 2=Q4_K 3=IQ4_XS 4=Q5_K
    static bool native_upload(int kind, int slot, const uint8_t* raw, int64_t rows, int64_t cols) {
        switch (kind) {
        case 0:  return cuda::q6k_upload(slot, raw, rows, cols);
        case 1:  return cuda::bf16_upload(slot, raw, rows, cols);
        case 2:  return cuda::q4k_upload(slot, raw, rows, cols);
        case 3:  return cuda::iq4xs_upload(slot, raw, rows, cols);
        case 4:  return cuda::q5k_upload(slot, raw, rows, cols);
        case 5:  return cuda::q8_0_upload(slot, raw, rows, cols);
        case 6:  return cuda::iq4nl_upload(slot, raw, rows, cols);
        default: return false;
        }
    }
    static bool native_gemv(int kind, int slot, const float* x, float* y, int64_t rows, int64_t cols) {
        switch (kind) {
        case 0:  return cuda::q6k_gemv(slot, x, y, rows, cols);
        case 1:  return cuda::bf16_gemv(slot, x, y, rows, cols);
        case 2:  return cuda::q4k_gemv(slot, x, y, rows, cols);
        case 3:  return cuda::iq4xs_gemv(slot, x, y, rows, cols);
        case 4:  return cuda::q5k_gemv(slot, x, y, rows, cols);
        case 5:  return cuda::q8_0_gemv(slot, x, y, rows, cols);
        case 6:  return cuda::iq4nl_gemv(slot, x, y, rows, cols);
        default: return false;
        }
    }

    // Defined below; gemv_gpu_group falls back to it.
    static void gemv_gpu(const ModelSpec& m, const std::string& name,
        const float* x, float* y, std::string& err);

    static int resolve_kind(const ModelSpec::Tensor* t, const std::string& name) {
        (void)name;
        const int64_t cols = t->ne[0];
        const int64_t rb = (int64_t)t->row_bytes;
        // Return the ACTUAL on-disk format. Do NOT force Q8_0 here: the HC Q8_0
        // conversion happens in native_resolve / gemv_gpu AFTER the data is
        // quantized. Forcing kind=5 here would skip the quantization (which only
        // runs when kind==1) and upload raw BF16 bytes labeled as Q8_0 -> garbage.
        if (t->type == 14 && cuda::q6k_row_bytes(cols) == rb) return 0;
        if (t->type == 30 && cuda::bf16_row_bytes(cols) == rb) return 1;
        if (t->type == 12 && cuda::q4k_row_bytes(cols) == rb) return 2;
        if (t->type == 23 && cuda::iq4xs_row_bytes(cols) == rb) return 3;
        if (t->type == 13 && cuda::q5k_row_bytes(cols) == rb) return 4;
        if (t->type == 8 && cuda::q8_0_row_bytes(cols) == rb) return 5;
        if (t->type == 20 && cuda::iq4nl_row_bytes(cols) == rb) return 6;
        return -1;
    }

    // ================================================================== P3e: HC Q8_0 requantization
    // ggml's block_q8_0 uses an FP16 scale (2 bytes) + 32 int8 quants = 34 bytes.
    struct block_q8_0_ggml { uint16_t d; int8_t qs[32]; };

    static inline uint16_t float_to_half_bits(float f) {
        uint32_t x; std::memcpy(&x, &f, 4);
        uint32_t sg = (x >> 16) & 0x8000u;
        uint32_t re = (x >> 23) & 0xFFu;
        uint32_t mt = x & 0x7FFFFFu;
        int e = (int)re - 112;
        uint16_t m;
        if (re == 0xFFu) {
            return (uint16_t)(sg | 0x7C00u | (mt ? 0x0200u : 0u));
        }
        else if (e >= 31) {
            return (uint16_t)(sg | 0x7C00u);
        }
        else if (e <= 0) {
            if (e < -10) return (uint16_t)sg;
            mt |= 0x800000u;
            uint32_t sh = (uint32_t)(14 - e);
            m = (uint16_t)(mt >> sh);
            uint32_t rem = mt & ((1u << sh) - 1u);
            uint32_t hf = 1u << (sh - 1);
            if (rem > hf || (rem == hf && (m & 1u))) ++m;
            if (m >= 0x400u) { e = 1; m = 0; }
            else { e = 0; }
        }
        else {
            m = (uint16_t)(mt >> 13);
            uint32_t rem = mt & 0x1FFFu;
            if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) ++m;
            if (m >= 0x400u) { m = 0; ++e; }
            if (e >= 31) return (uint16_t)(sg | 0x7C00u);
        }
        return (uint16_t)(sg | (e << 10) | (m & 0x3FFu));
    }

    static void quantize_bf16_to_q8_0(const uint8_t* src_bf16, std::vector<uint8_t>& dst_q8_0, int64_t rows, int64_t cols) {
        const uint16_t* bf16 = (const uint16_t*)src_bf16;
        size_t row_bytes = (cols / 32) * sizeof(block_q8_0_ggml); // 34 bytes per block
        dst_q8_0.resize(rows * row_bytes);
        block_q8_0_ggml* y = (block_q8_0_ggml*)dst_q8_0.data();
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; c += 32) {
                float amax = 0.0f;
                float vals[32];
                for (int j = 0; j < 32; ++j) {
                    uint32_t bits = (uint32_t)bf16[r * cols + c + j] << 16;
                    float v; std::memcpy(&v, &bits, 4);
                    vals[j] = v;
                    float av = fabsf(v);
                    if (av > amax) amax = av;
                }
                float d = amax / 127.0f;
                float id = d ? 1.0f / d : 0.0f;
                y->d = float_to_half_bits(d);
                for (int j = 0; j < 32; ++j) {
                    int q = (int)roundf(vals[j] * id);
                    if (q > 127) q = 127;
                    if (q < -128) q = -128;
                    y->qs[j] = (int8_t)q;
                }
                y++;
            }
        }
    }

    static bool hc_q8_wanted() {
        static int v = -1;
        // CHANGED: Default to 1 (ON) now that the KL gate is passed
        if (v < 0) { const char* e = getenv("FNX_HC_Q8"); v = (e && e[0] == '0') ? 0 : 1; }
        return v != 0;
    }

    static bool is_hc_tensor(const std::string& name) {
        return name.find("hc_attn") != std::string::npos ||
            name.find("hc_ffn") != std::string::npos ||
            name.find("output_hc") != std::string::npos;
    }
    // 290 requant lines per run drowned the log. Print the first 3, count the
    // rest, report the total once in the VRAM census. FNX_VERBOSE=1 restores all.
    static int    g_requant_n = 0;
    static double g_requant_mb = 0.0;
    static void log_requant(const std::string& name, double mb) {
        ++g_requant_n; g_requant_mb += mb;
        static int verbose = -1;
        if (verbose < 0) { const char* e = getenv("FNX_VERBOSE"); verbose = (e && e[0] == '1') ? 1 : 0; }
        if (verbose || g_requant_n <= 3)
            LOGI("native: requant %s BF16->Q8_0 (%.2f MB)", name.c_str(), mb);
        if (!verbose && g_requant_n == 3)
            LOGI("native: requant ... (rest suppressed; total in vram census)");
    }


    // Resolve a tensor to a resident native slot, admitting on first use.
    // false => it must take the FP32/CPU path. Same admission rules as gemv_gpu.
    static bool native_resolve(const ModelSpec& m, const std::string& name, NativeEntry& out) {
        auto it = g_native_cache.find(name);
        if (it != g_native_cache.end()) { out = it->second; return true; }
        const ModelSpec::Tensor* t = m.find(name);
        if (!t || t->n_dims > 2) return false;
        if (g_native_next_slot >= cuda::NATIVE_MAX_SLOTS || !cuda::native_available()) return false;
        // 1D weights (ffn_gate_inp_shexp is stored as ne=[n_embd]) are exactly
        // a single row - the graph path needs them as 1-row GEMVs.
        const int64_t rows = t->n_dims >= 2 ? t->ne[1] : 1, cols = t->ne[0];
        int kind = resolve_kind(t, name);
        if (kind < 0) return false;

        // P3e: Force HC tensors to Q8_0
        bool hc_forced_q8 = false;
        std::vector<uint8_t> hc_q8_buf;
        if (hc_q8_wanted() && kind == 1 && is_hc_tensor(name) && (cols % 32 == 0)) {
            quantize_bf16_to_q8_0(m.row(*t, 0, 0), hc_q8_buf, rows, cols);
            kind = 5; // Q8_0
            hc_forced_q8 = true;
        }

        const size_t bytes = hc_forced_q8 ? hc_q8_buf.size() : (size_t)rows * (size_t)t->row_bytes;
        if (g_gpu_bytes + bytes > GPU_BUDGET_BYTES) return false;
        // m.row() bounds-checks i1 against ne[1], which is unset (0) for the
        // 1D weights - take the single row straight from the mapped base.
        const uint8_t* raw = hc_forced_q8 ? hc_q8_buf.data()
            : (t->n_dims >= 2 ? m.row(*t, 0, 0) : t->data);
        if (!raw) return false;
        const int slot = g_native_next_slot;
        if (!native_upload(kind, slot, raw, rows, cols)) return false;
        g_gpu_bytes += bytes;
        ++g_native_next_slot;
        out = NativeEntry{ slot, kind, rows, cols };
        g_native_cache.emplace(name, out);
        g_native_upload_count.fetch_add(1);
        if (hc_forced_q8) log_requant(name, (double)bytes / 1e6);
        return true;
    }

    // N projections sharing ONE input x -> one upload, one wait. If any tensor is
    // not native-resident, fall back to N separate gemv_gpu calls. Bit-identical
    // either way: same kernels, same per-row accumulation.
    static void gemv_gpu_group(const ModelSpec& m, const std::string* names, int n,
        const float* x, float* const* ys, std::string& err) {
        if (n <= 1 || n > 8) {
            for (int i = 0; i < n; ++i) gemv_gpu(m, names[i], x, ys[i], err);
            return;
        }
        NativeEntry e[8];
        int slots[8], kinds[8];
        int64_t rows[8], cols[8];
        for (int i = 0; i < n; ++i) {
            if (!native_resolve(m, names[i], e[i])) {
                for (int j = 0; j < n; ++j) gemv_gpu(m, names[j], x, ys[j], err);
                return;
            }
            slots[i] = e[i].slot; kinds[i] = e[i].kind;
            rows[i] = e[i].rows; cols[i] = e[i].cols;
        }
        bool ok;
        { ScopedNs _t(g_ns_dense); ok = cuda::native_gemv_group(n, slots, kinds, rows, cols, x, ys); }
        if (ok) { g_native_ok_count.fetch_add(n); return; }
        for (int j = 0; j < n; ++j) gemv_gpu(m, names[j], x, ys[j], err);
    }

    // P6d: T columns, one weight read per tile. Falls back to the per-token
    // path on any refusal. Bit-identical either way.
    static void gemv_gpu_group_t(const ModelSpec& m, const std::string* names, int n,
        const float* xs, int64_t xstride, float* const* ys, const int64_t* ystride,
        int T, std::string& err) {
        if (T <= 0 || n <= 0) return;
        // T==1 must keep the ORIGINAL group path: one H2D, one P4c-merged
        // launch, one D2H, one sync. Falling through to the per-tensor loop
        // cost QSA 2 extra round-trips x 12 layers per decode token.
        if (T == 1) { gemv_gpu_group(m, names, n, xs, ys, err); return; }
        NativeEntry e[8];
        int slots[8], kinds[8]; int64_t rows[8], cols[8];
        bool rok = (n <= 8);
        for (int i = 0; rok && i < n; ++i) {
            if (!native_resolve(m, names[i], e[i])) { rok = false; break; }
            slots[i] = e[i].slot; kinds[i] = e[i].kind;
            rows[i] = e[i].rows;  cols[i] = e[i].cols;
        }
        if (rok && T > 1) {
            ScopedNs _t(g_ns_dense);
            // P6e: dequant->FP16 + one cuBLAS GEMM per tensor over all T
            // columns. NOT bit-exact. FNX_GEMM_T=1 enables; on refusal or
            // when disabled we fall through to the bit-exact multi_t path.
            if (cuda::native_gemm_t(n, slots, kinds, rows, cols,
                xs, xstride, ys, T)) {
                g_native_ok_count.fetch_add((int64_t)n * T);
                return;
            }
            if (cuda::native_gemv_multi_t(n, slots, kinds, rows, cols,
                xs, xstride, ys, T)) {
                g_native_ok_count.fetch_add((int64_t)n * T);
                return;
            }
        }
        for (int t = 0; t < T; ++t) {
            float* yv[8];
            for (int i = 0; i < n; ++i) yv[i] = ys[i] + (size_t)t * ystride[i];
            gemv_gpu_group(m, names, n, xs + (size_t)t * xstride, yv, err);
        }
    }

    // Bit-exact tiled path ONLY. Identical to gemv_gpu_group_t minus the
    // native_gemm_t (FP16 + cuBLAS) attempt. Needed for sites where FP16
    // was measured and REJECTED: ssm_out gave 30/32 top-1 and KL 0.013157
    // vs 0.007455, because its input `o` is the unbounded GDN readout.
    // multi_t keeps fp32 x and the per-column kernel order, so it is
    // bit-identical to T separate gemv_gpu calls; the win is one
    // H2D/D2H/sync per TILE instead of per token.
    static void gemv_gpu_multi_t(const ModelSpec& m, const std::string* names, int n,
        const float* xs, int64_t xstride, float* const* ys, const int64_t* ystride,
        int T, std::string& err) {
        if (T <= 0 || n <= 0) return;
        if (T == 1) { gemv_gpu_group(m, names, n, xs, ys, err); return; }
        NativeEntry e[8];
        int slots[8], kinds[8];
        int64_t rows[8], cols[8];
        bool rok = (n <= 8);
        for (int i = 0; rok && i < n; ++i) {
            if (!native_resolve(m, names[i], e[i])) { rok = false; break; }
            slots[i] = e[i].slot; kinds[i] = e[i].kind;
            rows[i] = e[i].rows;  cols[i] = e[i].cols;
        }
        if (rok) {
            ScopedNs _t(g_ns_dense);
            if (cuda::native_gemv_multi_t(n, slots, kinds, rows, cols,
                xs, xstride, ys, T)) {
                g_native_ok_count.fetch_add((int64_t)n * T);
                return;
            }
        }
        for (int t = 0; t < T; ++t) {
            float* yv[8];
            for (int i = 0; i < n; ++i) yv[i] = ys[i] + (size_t)t * ystride[i];
            gemv_gpu_group(m, names, n, xs + (size_t)t * xstride, yv, err);
        }
    }

    // P6e spike driver. native_resolve gives the REAL slot and kind, so we do
    // not guess slot 0 and do not invent a NatSlot::kind member.
    bool spike_dense_gemm_report(const ModelSpec& m, const char* name,
        int T, std::string& err) {
        NativeEntry e;
        if (!native_resolve(m, name, e)) {
            err = std::string("spike: cannot resolve ") + name;
            return false;
        }
        const int64_t rows = e.rows, cols = e.cols;
        LOGI("spike: %s slot=%d kind=%d rows=%lld cols=%lld T=%d",
            name, e.slot, e.kind, (long long)rows, (long long)cols, T);
        if (e.kind != 0) { err = "spike: tensor is not Q6_K"; return false; }
        if (T <= 0 || rows <= 0 || cols <= 0) { err = "spike: bad shape"; return false; }

        // Deterministic non-trivial inputs. A one-hot would exercise one lane
        // and hide both the FP16 rounding and the GEMM's real cost.
        std::vector<float> xs((size_t)T * (size_t)cols);
        std::vector<float> ys((size_t)T * (size_t)rows, 0.0f);
        uint32_t st = 12345u;
        for (size_t i = 0; i < xs.size(); ++i) {
            st = st * 1664525u + 1013904223u;
            xs[i] = ((float)(st >> 8) / 8388608.0f) - 1.0f;   // [-1,1)
        }
        double rep[7];
        if (!cuda::spike_dense_gemm(e.slot, e.kind, rows, cols,
            xs.data(), T, ys.data(), rep)) {
            err = "spike: cuda path refused";
            return false;
        }
        LOGI("spike: dequant=%.2f x-cvt=%.2f gemm=%.2f d2h=%.2f | spike total=%.2f ms",
            rep[0], rep[1], rep[2], rep[3], rep[4]);
        LOGI("spike: baseline %d native GEMVs = %.2f ms | speedup %.2fx | max|diff|=%.6g",
            T, rep[5], rep[5] / (rep[4] > 0.0 ? rep[4] : 1.0), rep[6]);
        return true;
    }

    static void gemv_gpu(const ModelSpec& m, const std::string& name,
        const float* x, float* y, std::string& err) {
        ScopedNs _timer(g_ns_dense);
        // ---- 1) native hit ----
        auto nit = g_native_cache.find(name);
        if (nit != g_native_cache.end()) {
            const NativeEntry e = nit->second;
            if (native_gemv(e.kind, e.slot, x, y, e.rows, e.cols)) {
                g_native_ok_count.fetch_add(1);
                return;
            }
            Mat M;
            if (mat_load(m, name.c_str(), M, err)) mat_vec(M, x, y);
            g_gpu_fail_count.fetch_add(1);
            return;
        }
        // ---- 2) native admit ----
        {
            const ModelSpec::Tensor* t = m.find(name);
            if (t && t->n_dims <= 2 && g_native_next_slot < cuda::NATIVE_MAX_SLOTS
                && cuda::native_available()) {
                const int64_t rows = t->ne[1], cols = t->ne[0];
                int kind = resolve_kind(t, name);
                if (kind >= 0) {
                    // P3e: Force HC tensors to Q8_0
                    bool hc_forced_q8 = false;
                    std::vector<uint8_t> hc_q8_buf;
                    if (hc_q8_wanted() && kind == 1 && is_hc_tensor(name) && (cols % 32 == 0)) {
                        quantize_bf16_to_q8_0(m.row(*t, 0, 0), hc_q8_buf, rows, cols);
                        kind = 5;
                        hc_forced_q8 = true;
                    }

                    const size_t bytes = hc_forced_q8 ? hc_q8_buf.size() : (size_t)rows * (size_t)t->row_bytes;
                    if (g_gpu_bytes + bytes <= GPU_BUDGET_BYTES) {
                        const uint8_t* raw = hc_forced_q8 ? hc_q8_buf.data() : m.row(*t, 0, 0);
                        const int slot = g_native_next_slot;
                        if (raw && native_upload(kind, slot, raw, rows, cols)) {
                            g_gpu_bytes += bytes;
                            ++g_native_next_slot;
                            g_native_cache.emplace(name, NativeEntry{ slot, kind, rows, cols });
                            g_native_upload_count.fetch_add(1);
                            if (hc_forced_q8) log_requant(name, (double)bytes / 1e6);
                            if (native_gemv(kind, slot, x, y, rows, cols)) {
                                g_native_ok_count.fetch_add(1);
                                return;
                            }
                            Mat M;
                            if (mat_load(m, name.c_str(), M, err)) mat_vec(M, x, y);
                            g_gpu_fail_count.fetch_add(1);
                            return;
                        }
                    }
                }
            }
        }
        // ---- 3) FP32 upload path (F32 / Q5_K / anything not yet native) ----
        auto it = g_gpu_cache.find(name);
        if (it == g_gpu_cache.end()) {
            Mat M;
            if (!mat_load(m, name.c_str(), M, err)) { g_gpu_fail_count.fetch_add(1); return; }
            const size_t tensor_bytes = (size_t)M.rows * (size_t)M.cols * sizeof(float);
            if (g_gpu_bytes + tensor_bytes > GPU_BUDGET_BYTES) {
                mat_vec(M, x, y);
                g_gpu_fail_count.fetch_add(1);
                return;
            }
            cuda::GpuMat gm;
            if (gm.upload(M.w.data(), M.rows, M.cols)) {
                g_gpu_bytes += tensor_bytes;
                it = g_gpu_cache.emplace(name, std::move(gm)).first;
                g_gpu_upload_count.fetch_add(1);
                if (const ModelSpec::Tensor* tt = m.find(name)) {
                    auto& e = g_fp32_by_type[tt->type];
                    e.first += 1; e.second += tensor_bytes;
                }
            }
            else {
                mat_vec(M, x, y);
                g_gpu_fail_count.fetch_add(1);
                return;
            }
        }
        if (!it->second.gemv(x, y)) {
            Mat M;
            if (mat_load(m, name.c_str(), M, err)) mat_vec(M, x, y);
            g_gpu_fail_count.fetch_add(1);
        }
        else {
            g_gpu_ok_count.fetch_add(1);
        }
    }

    // ================================================================== output head on GPU
    // output.weight is Q6_K [E x V] = 248320 x 2560, row_bytes 2100 -> 521 MB.
    // Residency turns a per-token 521 MB HOST mmap read into a VRAM read.
    //
    // Native-only by design: on ANY failure return false and let the caller use
    // the parallel CPU fused path. We must NEVER mat_load() here — that would
    // allocate V*E*4 = 2.54 GB of host RAM on top of the locked 48 GiB arena.
    // P10-T4 gate: device greedy argmax rides the head GEMV (default on).
    // g_top1_dead flips off permanently if the one-time self-check disagrees
    // with the host scan (fail-closed, same pattern as multi_decide).
    static bool g_top1_dead = false;
    static int top1_wanted() {
        static int v = -1;
        if (v < 0) { const char* e = getenv("FNX_TOP1"); v = (e && e[0] == '0') ? 0 : 1; }
        return v && !g_top1_dead;
    }
    static bool head_gpu(const ModelSpec& m, const float* x, float* y, std::string& err,
                         int32_t* top1 = nullptr) {
        (void)err;
        const ModelSpec::Tensor* t = m.find("output.weight");
        if (!t || t->n_dims != 2 || t->type != 14) return false;   // Q6_K only
        const int64_t rows = t->ne[1], cols = t->ne[0];
        if (rows <= 0 || cols <= 0) return false;
        if (cuda::q6k_row_bytes(cols) != (int64_t)t->row_bytes) return false;

        auto it = g_native_cache.find("output.weight");
        if (it == g_native_cache.end()) {
            if (!cuda::native_available()) return false;
            if (g_native_next_slot >= cuda::NATIVE_MAX_SLOTS) return false;
            const size_t bytes = (size_t)rows * (size_t)t->row_bytes;
            if (g_gpu_bytes + bytes > GPU_BUDGET_BYTES) return false;
            const uint8_t* raw = m.row(*t, 0, 0);
            if (!raw) return false;
            const int slot = g_native_next_slot;
            if (!cuda::q6k_upload(slot, raw, rows, cols)) return false;
            g_gpu_bytes += bytes;
            ++g_native_next_slot;
            g_native_cache.emplace("output.weight", NativeEntry{ slot, 0, rows, cols });
            g_native_upload_count.fetch_add(1);
            it = g_native_cache.find("output.weight");
        }
        const NativeEntry e = it->second;
        if (e.kind != 0 || e.rows != rows || e.cols != cols) return false;
        // P10-T4: with top1 requested the kernel also reduces the greedy id
        // device-side into 4-byte pinned memory; the caller skips its own
        // 248320-float host scan.
        if (top1) { if (!cuda::q6k_gemv_top1(e.slot, x, y, rows, cols, top1)) return false; }
        else if (!cuda::q6k_gemv(e.slot, x, y, rows, cols)) return false;
        // One-time identity check against the host scan. Runs once (the first
        // decode head); every later call trusts the device id.
        static bool checked = false;
        if (top1 && !checked) {
            checked = true;
            int32_t hb = 0; float bv = y[0];
            for (int64_t j = 1; j < rows; ++j)
                if (y[j] > bv) { bv = y[j]; hb = (int32_t)j; }
            if (*top1 >= 0 && *top1 != hb) {
                LOGE("top1 self-check: device %d != host %d -- device path disabled",
                     *top1, hb);
                g_top1_dead = true;
                *top1 = hb;   // keep this token correct on the host answer
            }
        }
        g_native_ok_count.fetch_add(1);
        return true;
    }

    // Admit every dense 2D weight BEFORE the arena pin. 665 tensors / 3.55 GB,
    // all previously uploaded lazily inside the layer loop -- i.e. after the
    // pin, which is why the FIRST failure was a 3 MB dense tensor, not MoE.
    static int dense_prewarm(const ModelSpec& m) {
        int n = 0; size_t tot = 0;
        for (const auto& t : m.tensors) {
            if (t.n_dims != 2) continue;
            if (t.name.find("_exps.") != std::string::npos) continue;
            if (t.name == "output.weight") continue;
            if (t.name == "token_embd.weight") continue;
            if (t.name == "per_layer_token_embd.weight") continue;
            // conv1d weights are read by cached_flat/cached_convT on the HOST
            // (forward.cpp 2802/2911), never by gemv_gpu. Admitting them burned
            // 36 of the 700 slots, truncated the dense tail (2.90 vs 3.03 GB)
            // and left none for the head: "head_preload: no free native slot".
            if (t.name.find("_conv1d.weight") != std::string::npos) continue;
            if (g_native_cache.count(t.name)) continue;
            // The head is a fixed requirement: never consume its slot.
            if (g_native_next_slot >= cuda::NATIVE_MAX_SLOTS - 1) {
                LOGW("dense_prewarm: slot ceiling at %d -- remaining tensors "
                    "would upload lazily AFTER the pin", g_native_next_slot);
                break;
            }
            const int64_t rows = t.ne[1], cols = t.ne[0];
            if (rows <= 0 || cols <= 0) continue;
            int kind = resolve_kind(&t, t.name);
            if (kind < 0) continue;
            std::vector<uint8_t> q8; bool forced = false;
            if (hc_q8_wanted() && kind == 1 && is_hc_tensor(t.name) && (cols % 32 == 0)) {
                quantize_bf16_to_q8_0(m.row(t, 0, 0), q8, rows, cols);
                kind = 5; forced = true;
            }
            const size_t nb = forced ? q8.size() : (size_t)rows * (size_t)t.row_bytes;
            if (g_gpu_bytes + nb > GPU_BUDGET_BYTES) continue;
            const uint8_t* raw = forced ? q8.data() : m.row(t, 0, 0);
            if (!raw) continue;
            const int slot = g_native_next_slot;
            if (!native_upload(kind, slot, raw, rows, cols)) {
                LOGW("dense_prewarm: upload failed %s (%.2f MB)",
                    t.name.c_str(), (double)nb / 1e6);
                continue;
            }
            g_gpu_bytes += nb;
            ++g_native_next_slot;
            g_native_cache.emplace(t.name, NativeEntry{ slot, kind, rows, cols });
            g_native_upload_count.fetch_add(1);
            if (forced) log_requant(t.name, (double)nb / 1e6);
            ++n; tot += nb;
        }
        LOGI("dense_prewarm: %d tensors, %.2f GB resident before the pin",
            n, (double)tot / 1e9);
        return n;
    }

    // The head is a FIXED requirement: weights fixed, head fixed, cache maximal,
    // everything after it shrinkable. Upload it BEFORE the MoE slab so it gets
    // one contiguous block while VRAM is unfragmented, and do NOT let the soft
    // GPU_BUDGET_BYTES accounting veto it -- that check silently rejected the
    // 521 MB head and cost 5.4 s/token on the CPU fallback. Every failure names
    // itself and the VRAM state.
    static bool head_preload(const ModelSpec& m, std::string& err) {
        if (g_native_cache.count("output.weight")) return true;
        const ModelSpec::Tensor* t = m.find("output.weight");
        if (!t || t->n_dims != 2 || t->type != 14) {
            err = "head_preload: output.weight missing, not 2D, or not Q6_K"; return false;
        }
        const int64_t rows = t->ne[1], cols = t->ne[0];
        if (rows <= 0 || cols <= 0 ||
            cuda::q6k_row_bytes(cols) != (int64_t)t->row_bytes) {
            err = "head_preload: bad head geometry or Q6_K row_bytes"; return false;
        }
        if (!cuda::native_available()) { err = "head_preload: CUDA unavailable"; return false; }
        if (g_native_next_slot >= cuda::NATIVE_MAX_SLOTS) {
            err = "head_preload: no free native slot"; return false;
        }
        const uint8_t* raw = m.row(*t, 0, 0);
        if (!raw) { err = "head_preload: no source rows"; return false; }
        const size_t bytes = (size_t)rows * (size_t)t->row_bytes;
        size_t fb = 0, tb = 0;
        cuda::native_mem_info(fb, tb);
        const int slot = g_native_next_slot;
        if (!cuda::q6k_upload(slot, raw, rows, cols)) {
            err = "head_preload: q6k_upload failed (" + std::to_string(bytes >> 20) +
                " MiB needed, " + std::to_string(fb >> 20) + " MiB VRAM free)";
            return false;
        }
        g_gpu_bytes += bytes;
        ++g_native_next_slot;
        g_native_cache.emplace("output.weight", NativeEntry{ slot, 0, rows, cols });
        g_native_upload_count.fetch_add(1);
        LOGI("head: resident %zu MiB in VRAM (slot %d), %zu MiB free before upload",
            bytes >> 20, slot, fb >> 20);
        return true;
    }

    // Single ordered reservation point for every tool. Order is fixed by the
    // VRAM loading plan: weights -> head -> MoE workspaces -> (caller pins).
    // P11-B: the chunk rung is chosen here, once, before anything is pinned;
    // forward_run consumes it through planned_chunk() and never sizes T-scaled
    // workspaces from live free VRAM mid-run.
    static int g_planned_chunk = 512;
    static int planned_chunk() { return g_planned_chunk; }
    // A3 fallback signal: a chunk child's ws_region_acquire failed (the
    // slab could not serve the plan - should not happen, the planner's
    // price IS the runtime carve). The child returns false BEFORE it has
    // touched the context; the split loop re-chunks the remaining tokens
    // at the reserved 512 geometry, the ws that is actually in effect.
    static bool g_pf_region_fail = false;
    // R1.3 A3: the small-card prompt path (small_card_rule.hpp = Strata's
    // sm120_series.hpp rule; gate generate.cpp:11695). Set once by the
    // gpu_reserve_all auto arm below. fused_off is ALREADY our only prompt
    // layout (the grouped MMQ pipeline = Strata's unfused prompt layout),
    // so the flag only records the decision; g_pf_layer_major is consumed
    // by task B's layer-major walk when it lands.
    static int g_pf_small_path = 0;
    static int g_pf_layer_major = 0;
    static bool pf_small_path() { return g_pf_small_path != 0; }
    // Defined with the HC helpers below; admits every _norm.weight the run
    // will touch into the device norm cache before the ws window closes.
    static bool hc_norm_prearm(const ModelSpec& m, int& ok, int& fail);

    // P11-G prototypes (defined with the graph/MoE sections below).
    static bool step_graph_wanted();
    static bool graph_moe_wanted();
    // Defined with the T6 lend helpers below (~2065): exact per-pair blob
    // bytes, the same source the runtime lend walk prices slots with.
    static bool moe_blob_sizes(const ModelSpec& m, uint32_t L, int32_t e,
        int64_t& bg, int64_t& bu, int64_t& bd);
    // T6 C1 -> STARTUP (Strata parity, owner 2026-12-31): their engine fills
    // the resident cache from the calibration profile at load ("the profile
    // fill", generate.cpp:9091-9125) - the serve path NEVER sees an empty
    // cache, and the #2090 fit-to-lend scan prices against a filled one.
    // gpu_reserve_all does the same here; forward declarations (definitions
    // live below in the MoE cache section).
    static bool moe_profile_load(const ModelSpec& m,
        std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots,
        std::string& err);
    static void moe_cache_build(const ModelSpec& m);

    // The max_ctx the auto-chunk scan priced against. The runtime loan
    // (forward_run lend + ws_region_acquire) MUST use the same value the
    // scan used: ws_region_bytes includes the FA2 dense-mask plane, whose
    // size is a function of max_kv (clamped >= 32768). A mismatch would
    // make the plan's guarantee (price == carve) false.
    static int64_t g_reserve_max_ctx = 0;

    bool gpu_reserve_all(const ModelSpec& m, int max_core_chunk,
        int64_t max_ctx_for_reserve, std::string& err) {
        g_reserve_max_ctx = max_ctx_for_reserve;
        if (!cuda::native_available()) { err = "gpu_reserve_all: CUDA unavailable"; return false; }
        cuda::vram_mark("gpu_reserve_all entry");
        const int nd = dense_prewarm(m);
        if (nd == 0) { err = "gpu_reserve_all: no dense tensor admitted"; return false; }
        cuda::vram_mark("after dense_prewarm");
        if (!head_preload(m, err)) return false;
        cuda::vram_mark("after head_preload");
        // FNX_STAGE=1: the GDN stage-fingerprint staging must come from the
        // reserve phase (pre-pin rule) so BOTH the eager and graph arms have it.
        if (!cuda::mg_stage_reserve(err)) { LOGW("stage: %s", err.c_str()); err.clear(); }
        // qsa score/top-k scratch: post-pin growth is REFUSED (ws_mark_pinned),
        // which silently pushed qsa scoring to CPU on long prompts (2026-12-28).
        if (!cuda::qsa_reserve(max_core_chunk, max_ctx_for_reserve,
                (uint32_t)m.hp.idx_heads, (uint32_t)m.hp.idx_head_dim,
                m.hp.idx_top_pool()))
            LOGW("qsa: scratch reserve failed - qsa scoring will fall to CPU");

        size_t fb = 0, tb = 0;
        if (!cuda::native_mem_info(fb, tb)) { err = "gpu_reserve_all: mem_info"; return false; }
        // Grouped pool scales ~253 KB/token (MEASURED 44.7 MiB @53, 330.5 MiB @1368).
        const size_t pool = (size_t)max_core_chunk * 262144 + (16ull << 20);
        // The RESERVE floor: same meaning as in moe_cache_build -- what
        // Windows 11 (DWM + desktop) needs so it cannot evict our segments.
        // Owner 2026-12-27: FIXED constant at 600 MB (was 768); NOT an
        // env-tunable variable. Change only with owner approval.
        const size_t floor_b = 600ull << 20;
        const size_t SEG = 256ull << 20;
        if (fb <= pool + floor_b + SEG) {
            err = "gpu_reserve_all: VRAM too small for pool + floor + one segment";
            return false;
        }

        // ---- P2 rework (rows 1.2/1.3): chunk planning via the cache lend.
        // MAIN_PLAN §6.4: the chunk is the LARGEST 256-grid size whose
        // buffers the expert cache can lend (Strata generate.cpp:11581-
        // 11663). Guards ported from their fits_one: the cache keeps
        // g_lend_keep=128 slots (FNX_MOE_MIN_SLOTS) and never lends more
        // than kAutoLendPct=85% of itself (our pinned_share < 0.9). The
        // price is the two COUNT MIRRORS (ws_bytes_needed +
        // moe_mmq_borrow_bytes; ktest proves count == real allocation),
        // so the plan needs no probing: pick once, reserve once, and the
        // pointers never move afterwards (graphs capture final addresses).
        // FNX_CORE_CHUNK forces a rung knowingly (fixed-chunk A/B tests).
        static int chunk_fixed = -2;               // -2 = not read yet, -1 = unset
        if (chunk_fixed == -2) {
            const char* e = getenv("FNX_CORE_CHUNK");
            chunk_fixed = (e && *e) ? atoi(e) : -1;
            if (chunk_fixed < 0 && e) chunk_fixed = 0;   // explicit 0 = single pass
        }
        long long min_slots = 128;
        if (const char* e = getenv("FNX_MOE_MIN_SLOTS")) {
            const long v = atol(e);
            if (v >= 0 && v <= 4096) min_slots = v;
        }
        const size_t slab_min = (size_t)min_slots * 2100000u;   // ~2.05 MB/expert [M]

        // P11-G: the token-graph geometry (staged-slot capacity, plan and
        // mailbox sizes) and the graph-only native slots are admitted HERE,
        // before any rung: reserve_workspaces() does every allocation
        // pre-pin (docs/Lazy_Allocs.md).
        cuda::MgInit mi0;
        bool mg_have = false;
        if (graph_moe_wanted()) {
            int mge_ok = 0, mge_bad = 0;
            const char* mge_nm[5] = { "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
                "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight" };
            int64_t mg_bg = 0, mg_bu = 0, mg_bd = 0;
            for (uint32_t L = 0; L < m.hp.n_layers; ++L) {
                for (int i = 0; i < 5; ++i) {
                    NativeEntry en;
                    if (native_resolve(m, L_name(L, mge_nm[i]), en)) {
                        cuda::gemv_dev_prereg(en.slot, en.kind, en.rows, en.cols);
                        ++mge_ok;
                    }
                    else ++mge_bad;
                }
                const ModelSpec::Tensor* tg = m.find(L_name(L, "ffn_gate_exps.weight"));
                const ModelSpec::Tensor* tu = m.find(L_name(L, "ffn_up_exps.weight"));
                const ModelSpec::Tensor* td = m.find(L_name(L, "ffn_down_exps.weight"));
                if (tg && tg->n_dims >= 3) mg_bg = (mg_bg < (int64_t)tg->row_bytes * tg->ne[1]) ? (int64_t)tg->row_bytes * tg->ne[1] : mg_bg;
                if (tu && tu->n_dims >= 3) mg_bu = (mg_bu < (int64_t)tu->row_bytes * tu->ne[1]) ? (int64_t)tu->row_bytes * tu->ne[1] : mg_bu;
                if (td && td->n_dims >= 3) mg_bd = (mg_bd < (int64_t)td->row_bytes * td->ne[1]) ? (int64_t)td->row_bytes * td->ne[1] : mg_bd;
            }
            if (mge_bad == 0 && mg_bg && mg_bu && mg_bd) {
                mi0.NL = (int)m.hp.n_layers; mi0.NX = (int)m.hp.n_expert;
                mi0.NU = (int)m.hp.n_expert_used;
                mi0.E = (int64_t)m.hp.n_embd; mi0.FE = (int64_t)m.hp.n_ff_exp;
                mi0.FSH = (int64_t)m.hp.n_ff_shexp;
                mi0.bytesG = mg_bg; mi0.bytesU = mg_bu; mi0.bytesD = mg_bd;
                mi0.HCn = (int)m.hp.hc_count;
                mg_have = true;
            }
            LOGI("gpu_reserve_all: graph-moe native prearm ok=%d failed=%d staged=%lld/%lld/%lld B",
                mge_ok, mge_bad, (long long)mg_bg, (long long)mg_bu, (long long)mg_bd);
            // any failure: the graph body's own resolve refuses -> capture
            // declines -> eager path (fail-closed), no flag needed.
        }


        // One rung: grow every workspace, then size the slab.
        // slab_mode: 0 = CEIL from entry-free (the fixed/default 512 arm,
        // p10d2-bit-identical); 2 = leftover after the REAL ws reserve,
        // floor = min_slots only (the planner arm - the cache shrink was
        // already priced on the mirrors in fits(), not re-guarded here).
        auto reserve_rung = [&](int T, int slab_mode, size_t& slab_out) -> bool {
            if (!cuda::reserve_workspaces(m.hp.n_embd, m.hp.n_ff_exp,
                m.hp.n_expert_used, T, max_ctx_for_reserve,
                mg_have ? &mi0 : nullptr)) return false;
            // P10a.4: GDN device chain workspace (~124 MB at this geometry).
            {
                const int Sk = (int)m.hp.ssm_state;
                const int Hk = (int)m.hp.ssm_groups;
                const int inner = (int)m.hp.ssm_inner;
                const int qkvD = (int)m.hp.gdn_qkv();
                const int kern = (int)m.hp.ssm_conv;
                const int Hv = (int)m.hp.ssm_dt_rank;   // matches InferContext::allocate
                const int n_gdn = (int)m.hp.n_layers - (int)m.hp.n_full_attn();
                if (Sk && Hk && inner && qkvD && kern >= 2 && Hv > 0 && n_gdn > 0) {
                    if (!cuda::gdn_dev_reserve(n_gdn, Hv, Hk, Sk, qkvD, inner, kern,
                        T > 0 ? T : 1, (int)m.hp.n_embd)) return false;
                }
            }
            // Reduce buffers: na = T*E floats, ns = T*NU (gemv_quant.cu 5224-5227).
            // rd_host also cudaHostAlloc's na*4 -- both must be pre-pin.
            {
                const size_t na = (size_t)T * (size_t)m.hp.n_embd;
                const size_t ns = (size_t)T * (size_t)m.hp.n_expert_used;
                if (!cuda::rd_buf_reserve(na, ns)) return false;
            }
            if (slab_mode == 2) {
                // Planner arm: the slab is what remains for the cache AFTER
                // the real ws reserve at the planned chunk. The keep/85%
                // guards were priced on the mirrors in fits(); only the
                // hard floors apply here.
                size_t fb2 = 0;
                if (!cuda::native_mem_info(fb2, tb)) return false;
                const size_t avail = fb2 > floor_b ? fb2 - floor_b : 0;
                size_t nseg = avail / SEG;                    // ROUND DOWN
                // HARD CAP 10 segs (2684 MB), 2026-12-28: 11 segs = WDDM
                // thrash hang; 10 is the known-good geometry (f05188a).
                if (nseg > 10) nseg = 10;
                if ((size_t)nseg * SEG < slab_min) return false;
                slab_out = (size_t)nseg * SEG;
            } else {
                // CEIL, matching moe_down_init's nseg (p10d2 baseline arm).
                // P6c borrow: the grouped pool is taken FROM the slab, so
                // the pool is NOT subtracted.
                // 10-seg HARD CAP applies here too (see mode-2 comment:
                // 11 segs = WDDM thrash hang, 2026-12-28).
                size_t avail2 = fb > floor_b ? fb - floor_b : 0;
                size_t nseg2 = (avail2 + SEG - 1) / SEG;      // CEIL as before
                if (nseg2 > 10) nseg2 = 10;
                slab_out = nseg2 * SEG;
            }
            return true;
        };

        size_t slab = 0;
        if (chunk_fixed >= 0) {
            // Operator-forced rung (0 = single pass): old known-good arm,
            // slab CEILed from entry-free; the cache hit is knowing.
            const int T = chunk_fixed > 0 ? chunk_fixed
                : (max_core_chunk > 0 ? max_core_chunk : 512);
            if (!reserve_rung(T, 0, slab)) {
                err = "gpu_reserve_all: reserve_workspaces"; return false;
            }
            g_planned_chunk = chunk_fixed >= 0 ? chunk_fixed : T;
        } else {
            // ---- Default arm: the auto-chunk LEND scan (row 1.3 A3) ----
            // The rule itself and its full documentation now live in
            // prefill/chunk_plan.{hpp,cpp} (owner refactor 2026-12-30:
            // planner code in its own file). Summary: the planned chunk
            // is the largest one the expert cache can LEND (§6.4), and
            // the scan prices it with the EXACT mirrors the runtime lend
            // uses - so an accepted plan guarantees the runtime lend.
            // The 512 arm is reserved first (it also sizes the cache
            // slab); the scan can only RAISE the planned chunk.
            if (!reserve_rung(512, 0, slab)) {
                err = "gpu_reserve_all: reserve_workspaces"; return false;
            }
            g_planned_chunk = 512; // the fallback arm; the scan may raise it
            const int64_t E = (int64_t)m.hp.n_embd, FE = (int64_t)m.hp.n_ff_exp;
            const int64_t NU = (int64_t)m.hp.n_expert_used;
            // Exact per-pair bytes, 256-rounded as the runtime lend walk
            // rounds them - the budget chunk_plan prices against.
            const int64_t guard = (int64_t)cuda::moe_mmq_slot_guard();
            int64_t bg = 0, bu = 0, bd = 0;
            size_t slot_bytes = 0;
            if (moe_blob_sizes(m, 0, 0, bg, bu, bd))
                slot_bytes = (size_t)((bg + bu + bd + guard + 255) &
                                      ~(int64_t)255);
            const prefill::ChunkPlan cp = prefill::plan_auto_chunk(
                (int64_t)slab, slot_bytes, E, FE, NU, max_ctx_for_reserve);
            if (cp.chunk > 512) g_planned_chunk = cp.chunk;
            if (cp.small_path) {
                g_pf_small_path = 1;
                g_pf_layer_major = cp.layer_major ? 1 : 0;
            }
        }
        // QSA planes to the PLANNED chunk (the early call above sized the
        // DECODE shape and cached the geometry for ws_bytes_needed; the
        // prefill shape is T x nv). Grow-only; still before the ws-pin gate.
        {
            int pt = g_planned_chunk;
            if (pt <= 0)
                pt = (int)(max_ctx_for_reserve > 0 ? max_ctx_for_reserve : 512);
            if (pt > max_core_chunk) {
                if (!cuda::qsa_reserve(pt, max_ctx_for_reserve,
                        (uint32_t)m.hp.idx_heads, (uint32_t)m.hp.idx_head_dim,
                        m.hp.idx_top_pool()))
                    LOGW("qsa plan-size reserve failed - qsa may fall to CPU");
            }
        }
        // P2.4b: grow the PINNED host staging (ht_host, fa_host, GDN pins)
        // to the PLANNED chunk - the region borrow covers the device side,
        // pinned memory has no region twin. Sized to the plan, never the
        // ladder ceiling: at the ceiling it ate 0.42 GB of the WDDM pin
        // budget, dropped the arena pin 43.97 -> 43.55 GiB and cost 7%
        // prefill (measured 2026-12-29). Must run before the arena
        // cudaHostRegister - this whole function runs before it.
        {
            int rows = g_planned_chunk;
            if (chunk_fixed == 0) rows = (int)max_ctx_for_reserve;  // explicit single pass: T = whole prompt
            if (rows > 0 && !cuda::reserve_pinned_staging((int64_t)m.hp.n_embd, rows)) {
                err = "gpu_reserve_all: pinned staging for planned chunk"; return false;
            }
            if (rows > 0) LOGI("pinned staging: sized to planned chunk %d rows", rows);
        }
        cuda::vram_mark("after rung reserve");

        // P10a.4: park/reset hand-off. Captureless lambdas -> function pointers.
        // The const_cast is a cache refresh, not a mutation of logical state:
        // the device is authoritative and the host vectors are its snapshot.
        gdn_park_pull = [](const InferContext* c) {
            if (!c || !cuda::gdn_dev_ready()) return;
            InferContext* m = const_cast<InferContext*>(c);
            const size_t n = m->gdn_state.size() < m->gdn_conv.size()
                ? m->gdn_state.size() : m->gdn_conv.size();
            for (size_t i = 0; i < n; ++i)
                cuda::gdn_dev_mirror((int)i, m->gdn_state[i].data(), m->gdn_conv[i].data());
            };
        gdn_park_push = [](const InferContext*) {
            if (cuda::gdn_dev_ready()) cuda::gdn_dev_invalidate();
            };
        // MAXIMAL cache for the chosen chunk, per the VRAM order: weights ->
        // head -> MoE cache as large as possible -> everything else shrinks
        // to fit. In the auto arm the slab was already cut to the leftover
        // after the rung's workspaces; in a fixed-chunk run this is the
        // p10d2 ceil formula, unchanged.
        if (!cuda::moe_down_init(slab)) { err = "gpu_reserve_all: moe slab"; return false; }
        cuda::vram_mark("after moe_down_init");
        if (!cuda::gl_pool_reserve(pool)) { err = "gpu_reserve_all: gl_pool"; return false; }
        cuda::vram_mark("after gl_pool_reserve");

        // P11-D (docs/Lazy_Allocs.md): lazy device allocations that used to
        // happen inside the FIRST decode step (hd_norm_dev per layer, and any
        // T/n_kv-scaled grow branch) would page-fault the pinned arena and
        // dangle graph-captured pointers. Pre-admit the norm weights, then
        // CLOSE the window: every grow branch in gemv refuses from here on.
        int hc_ok = 0, hc_bad = 0;
        if (!hc_norm_prearm(m, hc_ok, hc_bad))
            LOGW("gpu_reserve_all: hd_norm prearm admitted=%d failed=%d", hc_ok, hc_bad);
        else
            LOGI("gpu_reserve_all: hd_norm prearm admitted=%d", hc_ok);
        cuda::ws_mark_pinned();

        LOGI("gpu_reserve_all: dense=%d head=OK pool=%.0f MB slab=%.0f MB (free was %.0f MB)",
            nd, (double)pool / 1e6, (double)slab / 1e6, (double)fb / 1e6);
        // T6 C1 -> STARTUP (Strata parity, generate.cpp:9091 "the profile
        // fill"): with a calibration profile the resident cache is filled
        // HERE, before any request - exactly like their engine. The serve
        // path's #2090 fit-to-lend scan then prices against a populated
        // cache (their p.first_now/need_p loop always has one). Without a
        // profile nothing is built early: the prompt-histogram build at the
        // last chunk stays (a chunk-0 histogram build is worse than
        // nothing, T6 finding).
        {
            std::vector<std::pair<int32_t, int32_t>> pr;
            int64_t sl = 0; std::string perr;
            if (moe_profile_load(m, pr, sl, perr)) moe_cache_build(m);
            else LOGI("gpu_reserve_all: no calibration profile (%s) - cache "
                      "builds at the last chunk as before", perr.c_str());
        }
        return true;
    }

    // ================================================================== MoE down VRAM cache
    // Residency is chosen ONCE from the prefill routing profile and never evicted,
    // so the same prompt always produces the same GPU/CPU split -> reproducible.
    // ===== resident expert VRAM cache (gate+up+down), profile-ranked, no eviction
    struct MoeRes { int g = -1, u = -1, d = -1; };
    static std::unordered_map<uint64_t, MoeRes> g_moe_res;

    // PCIe miss-tier ring. 16 slots x (gate,up,down), carved from the slab
    // BEFORE the resident cache fills it. Sized for the largest expert class
    // (IQ4_XS gate/up 640x1360, IQ4_NL down 2560x360) = 2.66 MB/slot, 42.6 MB.
    // Reused every layer: moe_gu_batch_finish() syncs before the next layer,
    // so 16 slots is far more than the ~3 streamed per layer.
    // PCIe miss-tier ring, PER SIZE CLASS. The hot arena stores gate|up|down
    // contiguously; a max-stride ring did not, which forced 3 copies per expert
    // (267 cudaMemcpyAsync/token at ~13.5 us of host submission = 3.6 ms, which
    // ate the 2.9 ms of CPU savings). With exact per-class sizes the bump
    // allocator lays g|u|d contiguously (all rows*row_bytes are 256-multiples),
    // verified via moe_down_offset, so ONE copy per expert suffices.
    struct RingSlot { int g = -1, u = -1, d = -1; bool contig = false; };
    struct RingClass {
        int64_t gb = 0, ub = 0, db = 0;
        RingSlot s[4];
        int used = 0;
    };
    static std::vector<RingClass> g_ring_cls;
    static bool g_ring_ok = false;
    static std::atomic<int64_t> g_moe_stream_count{ 0 };

    // ---- P3d: Adaptive admission ----
    // Accumulates decode routing frequencies. Every 64 steps, decays by 0.97 and
    // swaps the coldest resident experts for the hottest non-resident ones that
    // are present in the hot arena. Eviction frees slab slots to the free-list;
    // admission allocates from it and copies synchronously at the step boundary.
    static std::vector<double> g_adapt_cnt;
    static int g_adapt_step = 0;
    static bool adapt_wanted() {
        static int v = -1;
        if (v < 0) { const char* e = getenv("FNX_ADAPT"); v = (e && e[0] == '0') ? 0 : 1; }
        return v != 0;
    }
    // Defaults = Strata's machine-tuned values for this PC (strata-iq3_s.json:
    // --adapt-every 1, --adapt-swaps 160, --adapt-decay 0.97). Do not drift
    // from them without a measurement. FNX_ADAPT_* are A/B seams only.
    static int adapt_interval() {
        static int v = -1;
        if (v < 0) { const char* e = getenv("FNX_ADAPT_INTERVAL"); v = (e && *e) ? atoi(e) : 1; if (v < 1) v = 1; }
        return v;
    }
    static int adapt_swaps() {
        static int v = -1;
        if (v < 0) { const char* e = getenv("FNX_ADAPT_SWAPS"); v = (e && *e) ? atoi(e) : 160; if (v < 0) v = 0; }
        return v;
    }
    static double adapt_decay() {
        static double v = -1.0;
        if (v < 0.0) { const char* e = getenv("FNX_ADAPT_DECAY"); v = (e && *e) ? atof(e) : 0.97; if (v <= 0.0 || v >= 1.0) v = 0.97; }
        return v;
    }
    static std::atomic<int64_t> g_moe_stream_bytes{ 0 };

    // ---- P3c: PCIe split-fraction autotune ----
    // P11-C measurement: per-fwd tier census. Counted at the PLAN site, one
    // unit per (layer, expert) route, independent of what the batch submit
    // later does. resident = served straight from g_moe_res slots; stream =
    // PCIe miss-tier ring (g_moe_stream_count); cpu = the remainder. These
    // counters gate every P11-C cache-policy change: hit-rate must move, ids
    // must not.
    static std::atomic<int64_t> g_moe_route_count{ 0 };
    static std::atomic<int64_t> g_moe_resident_count{ 0 };
    // k = f * (misses) experts stream over PCIe; the rest run on CPU. CPU expert
    // dots are arithmetic-bound and DMA is an independent resource, so the optimal
    // split equalises the two legs:
    //     t_cpu = (1-f)*bytes/cpu_bw ; t_pcie = f*bytes/pcie_bw
    //     =>  f = pcie_bw / (cpu_bw + pcie_bw)
    // pcie_bw is probed once from the pinned hot arena at cache-build; cpu_bw is
    // measured over the first 24 decode steps (g_f_warmup_left); f is then
    // fixed. FNX_PCIE_F=<v> forces a constant f (A/B) and skips autotuning.
    //
    // STRATA'S RULE for this share (include/strata/core/pcie_share_rule.hpp,
    // PcieAuto -- read it before changing anything here):
    //   raw   = link / (link + k(r) * r)
    //           r    = CPU pool rate in GB/s of expert bytes
    //           link = nominal PCIe GB/s
    //   k(r)  = 1.85 for r >= 30; 0.8 for r <= 12; linear between (k_rule)
    //   share = min(ceiling, max(0.10, round(raw * 20) / 20))
    //   ceiling = 0.95 (discrete GPU) / 0.60 (shipped integrated)
    // The 0.05-grid QUANTIZATION is the load-bearing part for us: streamed
    // (GPU) and CPU expert dots are NOT bit-identical, so an unquantized
    // share lets probe/pool jitter move which experts stream, and near-tie
    // greedy ids flip between runs of the same build. Rounding puts jitter
    // in the same grid cell -> stable expert->tier assignment. We keep our
    // measured link (hot-arena H2D probe) and measured r inputs, but apply
    // the same clamp [0.10,0.90] + 0.05-round below (autotune site).
    // DEFAULT: pinned 0.35 by pcie_f_override() (Strata's tuned value on
    // this box). Autotune ONLY runs when FNX_PCIE_F=-1 is set explicitly.
    // The old 0.523 naive-balance seed is retired (p11d6 A/B: 0.35 wins).
    static double g_pcie_f = 0.35;  // active split fraction (seed)
    static double g_pcie_bw_gbs = 0.0;    // probed H2D bandwidth
    static double g_cpu_bw_gbs = 0.0;    // measured CPU expert bandwidth
    static bool   g_f_tuned = false;
    static int    g_f_warmup_left = 0;      // decode steps still accumulating
    // Per-step CPU rates for a MEDIAN. Aggregate bytes/ns is dominated by the
    // slowest step: one 15 ms pool wake inside a 2-step window measured
    // cpu=10.9 GB/s instead of ~20 and pinned f=0.701 for the whole session
    // (02:31 and 04:23 runs). Six samples + median reject up to two outliers.
    static std::vector<double> g_tune_rates;

    // pcie_share_rule.hpp pcie_pool_k(): pool-rate factor. 1.85 at
    // R >= 30 GB/s (pool reads compete with the H2D copies for DRAM),
    // falling linearly to 0.8 at R <= 12 (a weak pool is compute-bound).
    static double strata_pool_k(double r) {
        if (r >= 30.0) return 1.85;
        if (r <= 12.0) return 0.8;
        return 0.8 + (r - 12.0) / 18.0 * (1.85 - 0.8);
    }

    static double pcie_f_override() {
        static double v = -2.0;
        if (v < -1.5) {
            const char* e = getenv("FNX_PCIE_F");
            // PINNED DEFAULT 0.35 = Strata's hand-tuned value for this exact
            // box (strata-iq3_s.json --pcie-frac 0.35). p11d6 A/B, 32 decode
            // steps: 0.35 beat the old 0.523 seed (trimmed wall 79.7 vs
            // 81.8 ms, split 19.4/45.2 vs 30.6/34.0), ids identical in all
            // arms. Autotune is biased HIGH (R = bytes/moe-wall measures
            // throughput, not pool rate -> k(13.2)=0.87 -> f=0.70), so it
            // stays off until R is measured their way (windowed pool time
            // per missed expert, <=3 refinements).
            // FNX_PCIE_F=<v> pins v; FNX_PCIE_F=-1 re-enables autotune.
            v = (e && *e) ? atof(e) : 0.35;
        }
        return v;
    }

    static bool pcie_tier_wanted() {
        static int v = -1;
        // MEASURED 2026-12-13, two interleaved pairs, 32 steps, 53 ctx:
        //   tier ON  75.6 / 74.11 ms      tier OFF 72.6 / 72.31 ms
        //   ids identical in both arms; OFF also yields 1326 vs 1295 experts.
        // DIAGNOSIS (not a verdict on the design): streaming removes ~120 MB of CPU
        // traffic (~6.7 ms at 18 GB/s) but only 1.2 ms reaches the wall. Overhead:
        // submit +0.14, wait +1.4, rest +2.2. f_eff 0.08-0.33 throughout because the
        // hot arena covers 40.1% of non-resident routes.
        // ACTION: raise coverage (PadMap hot-set placement) and cut ring `rest`
        // bookkeeping. Do NOT disable the tier; do NOT skip the hot arena.
        // The OFF arm is retained as a diagnostic reference only.
        if (v < 0) { const char* e = getenv("FNX_PCIE_TIER"); v = (e && e[0] == '0') ? 0 : 1; }
        return v != 0;
    }
    static std::vector<uint32_t> g_moe_route;
    static bool g_moe_built = false;
    static bool g_moe_on = false;
    // The equal-cut floor guard: facts collected once the cache is built
    // (link probe, resident pairs, slab bytes); the rule + logging live
    // in prefill/chunk_plan.cpp (equal_cut_floor). Until the facts exist
    // it is kStreamFloorDefault, as in Strata before its sizing runs.
    static int64_t pf_stream_floor(const ModelSpec& m) {
        static int64_t s_floor = prefill::kStreamFloorDefault;
        static bool s_done = false;
        if (!s_done && g_moe_built && g_pcie_bw_gbs > 1.0) {
            s_done = true;
            s_floor = prefill::equal_cut_floor(
                (int64_t)g_moe_res.size(),
                (int64_t)m.hp.n_layers * (int64_t)m.hp.n_expert,
                g_pcie_bw_gbs, (int64_t)cuda::moe_down_capacity());
        }
        return s_floor;
    }

    // Resident expert cache (gate+up+down), profile-ranked, no eviction.
    // MEASURED 2026-11-24, 32 decode steps each, threads=11, 4K ctx:
    //   OFF: phase sum 74.4 ms, moe 40.3, cpu traffic 982.3 MB/token, ~12.0 t/s
    //   ON : phase sum 61.6 ms, moe 28.5, cpu traffic 425-722 MB,     ~14.3 t/s
    //   => -12.8 ms/token (-17%).
    // The earlier "+5 ms/token" note was the DOWN-ONLY cache (2595 slices,
    // 48 extra round-trips/token). This is the full-expert cache: ONE async
    // submit before the CPU phases and ONE finish after, so the GPU work
    // overlaps the CPU experts instead of serialising against them.
    // Default ON. FNX_MOE_GPU=0 disables for A/B.
    // Skipped if free VRAM < reserve+64MB; disabled if the 3-spike self-check
    // against the CPU fused path exceeds 2e-5.
    // fnx_fwd passes ctx=nullptr so moe_cache_build() never runs there --
    // the parity/dumpcmp baseline is independent of this default.
    static bool moe_gpu_wanted() {
        static int v = -1;
        if (v < 0) { const char* e = getenv("FNX_MOE_GPU"); v = (e && e[0] == '0') ? 0 : 1; }
        return v != 0;
    }
    // Which routed-expert projections use the fused fp32 SIMD dot.
    // Bit 1 = gate, 2 = up, 4 = down. Default 7 = all fused (today).
    // Clearing a bit forces mat_load + mat_vec, i.e. fp64 accumulation over
    // dequantised weights — the path that produced Strata-identical greedy
    // tokens on 2026-11-21 23:13 and 2026-11-22 01:36.
    //
    // MEMORY: each cleared bit allocates ncr x 6.55 MB of fp32 weights per
    // layer (freed at layer end). ncr = 530 in prefill, 480 in decode with
    // FNX_MOE_GPU=0. One bit ~3.4 GB, all three ~10.4 GB on top of the 48 GiB
    // arena. Test ONE bit at a time.
    static int moe_fused_mask() {
        static int v = -1;
        if (v < 0) { const char* e = getenv("FNX_MOE_FUSED"); v = (e && *e) ? atoi(e) : 7; }
        return v;
    }

    static inline uint64_t moe_key(uint32_t L, int32_t e) {
        return ((uint64_t)L << 32) | (uint32_t)e;
    }
    // gu kinds: 0 IQ3_XXS(18), 1 IQ2_S(22), 2 IQ3_S(21), 3 IQ4_XS(23).
    // kind 3 exists because the RCO allocation puts IQ4_XS on blk.47's
    // gate/up experts; the decode MoE kernels grew an IQ4_XS branch for it.
    static inline int moe_gu_kind(uint32_t t) {
        return t == 18 ? 0 : (t == 22 ? 1 : (t == 21 ? 2 : (t == 23 ? 3 : -1)));
    }
    static inline int moe_dn_kind(uint32_t t) {
        return t == 20 ? 0 : (t == 42 ? 1 : -1);
    }
    static inline const MoeRes* moe_lookup(uint32_t L, int32_t e) {
        auto it = g_moe_res.find(moe_key(L, e));
        return it == g_moe_res.end() ? nullptr : &it->second;
    }
    // ---- T6 (row 1.2 item 6): the prompt LOAN + REFILL (Strata) ----------
    // Strata: "the prompt path borrows the top expert-cache slots for its
    // buffers and refills them after the prompt (default)" (generate.cpp:977,
    // lend/refill 18304-18470; keep g_lend_keep=128 slots, <=85% lend). Our
    // counterpart of their slot table is the slab bump: a LENT expert keeps
    // its slot ids and addresses (g_moe_off is never touched), only the host
    // residency map and the DEVICE residency tables drop it, and
    // cuda::moe_slab_rollback makes the freed tail borrowable for the MMQ
    // regions (mark-based rewind, ktest moe_lend_selftest). REFILL restores
    // the CONTENTS (the regions overwrote them) into the SAME slots and
    // re-publishes the tables - graph-MoE address tables never move.
    struct LentRes { uint32_t L; int32_t e; int sg, su, sd; };
    static std::vector<LentRes> g_moe_lent;
    // Blob sizes for one expert pair - the SAME source order as the adaptive
    // tier: hot arena entry first, else the GGUF tensor row bytes.
    static bool moe_blob_sizes(const ModelSpec& m, uint32_t L, int32_t e,
        int64_t& bg, int64_t& bu, int64_t& bd) {
        const ModelSpec::HotEntry* he = m.hot_find(L, e);
        if (he) { bg = he->gb; bu = he->ub; bd = he->db; return true; }
        const ModelSpec::Tensor* tg = m.find(L_name(L, "ffn_gate_exps.weight").c_str());
        const ModelSpec::Tensor* tu = m.find(L_name(L, "ffn_up_exps.weight").c_str());
        const ModelSpec::Tensor* td = m.find(L_name(L, "ffn_down_exps.weight").c_str());
        if (!tg || !tu || !td) return false;
        bg = (int64_t)m.hp.n_ff_exp * tg->row_bytes;
        bu = (int64_t)m.hp.n_ff_exp * tu->row_bytes;
        bd = (int64_t)m.hp.n_embd * td->row_bytes;
        return true;
    }
    // Publish the DEVICE residency tables (their res_upload). Full-table: the
    // lend/refill happen ONCE per prompt; the patch queue is the adaptive
    // tier's per-step path and must not be reused for a bulk change.
    static void moe_res_publish(const ModelSpec& m, const char* why) {
        if (!cuda::mg_armed()) return;
        const auto& hp = m.hp;
        std::vector<uint64_t> hG((size_t)hp.n_layers * hp.n_expert, 0),
            hU((size_t)hp.n_layers * hp.n_expert, 0),
            hD((size_t)hp.n_layers * hp.n_expert, 0);
        for (uint32_t L = 0; L < hp.n_layers; ++L)
            for (int32_t e = 0; e < (int32_t)hp.n_expert; ++e) {
                const MoeRes* r = moe_lookup(L, e);
                if (!r) continue;
                const size_t i = (size_t)L * hp.n_expert + (size_t)e;
                hG[i] = (uint64_t)cuda::moe_down_offset(r->g);
                hU[i] = (uint64_t)cuda::moe_down_offset(r->u);
                hD[i] = (uint64_t)cuda::moe_down_offset(r->d);
            }
        std::string err;
        if (!cuda::mg_res_upload(hG.data(), hU.data(), hD.data(), err))
            LOGW("moe res publish (%s): FAILED %s", why, err.c_str());
    }
    // T6 C3: the refill (their refill_issue/refill_wait). The MMQ regions
    // were handed back (moe_scratch_reset -> rewind to the borrow mark)
    // BEFORE this call; slot addresses are intact, so refill = re-upload
    // blob contents from the pinned arena, re-admit to the host map, and
    // publish the tables ONCE. Decode then sees the FULL cache again - the
    // no-shrink rule holds across prompts (the owner's "large chunk, no
    // cache shrink" design).
    static void moe_cache_refill(const ModelSpec& m) {
        if (g_moe_lent.empty()) return;
        const auto t0 = std::chrono::steady_clock::now();
        size_t done = 0, failed = 0;
        for (auto& x : g_moe_lent) {
            int64_t bg = 0, bu = 0, bd = 0;
            if (!moe_blob_sizes(m, x.L, x.e, bg, bu, bd)) { ++failed; continue; }
            // Strata's refill (generate.cpp:18304+): the copies are QUEUED
            // (fill_slot_queued) and waited ONCE (sync_queued) - one wait
            // for the whole loan, not one per 2 MB blob.
            bool ok;
            const ModelSpec::HotEntry* he = m.hot_find(x.L, x.e);
            if (he) {   // hot arena keeps [g|u|d] contiguous, pinned
                ok = cuda::moe_down_upload_async(x.sg, m.hot_base() + he->off, bg + bu + bd);
            } else {
                const ModelSpec::Tensor* tg = m.find(L_name(x.L, "ffn_gate_exps.weight").c_str());
                const ModelSpec::Tensor* tu = m.find(L_name(x.L, "ffn_up_exps.weight").c_str());
                const ModelSpec::Tensor* td = m.find(L_name(x.L, "ffn_down_exps.weight").c_str());
                const uint8_t* pg = tg ? m.row(*tg, 0, x.e) : nullptr;
                const uint8_t* pu = tu ? m.row(*tu, 0, x.e) : nullptr;
                const uint8_t* pd = td ? m.row(*td, 0, x.e) : nullptr;
                ok = pg && pu && pd
                    && cuda::moe_down_upload_async(x.sg, pg, bg)
                    && cuda::moe_down_upload_async(x.su, pu, bu)
                    && cuda::moe_down_upload_async(x.sd, pd, bd);
            }
            if (!ok) { ++failed; continue; }
            g_moe_res[moe_key(x.L, x.e)] = MoeRes{ x.sg, x.su, x.sd };
            ++done;
        }
        // The wait belongs to the WHOLE batch (their sync_queued). A copy
        // that fails at wait time leaves its slot stale; the res map was
        // already updated, so log the count - it must stay 0.
        if (!cuda::moe_down_uploads_sync()) {
            LOGW("moe refill: stream sync FAILED - %zu slots may be stale", done);
        }
        g_moe_lent.clear();
        cuda::moe_slab_unmark();
        moe_res_publish(m, "refill");
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        LOGI("moe refill: %zu slots restored in %.1f ms%s", done, ms,
            failed ? " (FAILED some - see res map size below)" : "");
    }

    // ---- P3g: external expert calibration profile (Strata STRP v1) ---------
    // Layout READ from expert_cache.cpp:177-245 and confirmed against the
    // shipped file's bytes: 24-byte header, uint16 pairs (file order = rank
    // order), then an int32 reverse table we do not need.
    // Shipped: 48x512, all 24576 pairs ranked, 196632 B. Rank 0 = (28,288).
    // This is CALIBRATION data. g_moe_route is the current prompt's prefill
    // routing, which at 3416 tokens covers 20858 of 24576 pairs -- near-uniform
    // and carries almost no signal about decode. That is the placement bug.
    static bool moe_profile_load(const ModelSpec& m,
        std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err) {
        // Resolution order: explicit env, then the project file next to the
        // exe (bin\.. and x64\Release\.. are two dirs up; a colocated exe finds
        // it one dir up), then cwd. Measured 2026-12-20, 256-token decode:
        // resident 13.3% -> 24.5%, CPU 237 -> 192, wall -4.5%. Strata uses a
        // fixed offline profile (tools/make_profile.py) the same way; only
        // --serve saves learned counts. Missing file -> old histogram path.
        const char* e = getenv("FNX_EXPERT_PROFILE");
        std::vector<std::string> cand;
        if (e && e[0]) cand.push_back(e);
        else {
            char exe[MAX_PATH] = { 0 };
            if (GetModuleFileNameA(nullptr, exe, MAX_PATH) > 0) {
                std::string d = exe;
                size_t sl = d.find_last_of('\\');
                if (sl != std::string::npos) d = d.substr(0, sl);
                cand.push_back(d + "\\..\\..\\data\\expert-profile.bin");
                cand.push_back(d + "\\..\\data\\expert-profile.bin");
            }
            cand.push_back("data\\expert-profile.bin");
        }
        std::string path; FILE* f = nullptr;
        for (const auto& c : cand) { f = fopen(c.c_str(), "rb"); if (f) { path = c; break; } }
        if (!f) { err = "no profile at FNX_EXPERT_PROFILE or data\\expert-profile.bin"; return false; }
        LOGI("moe cache: expert profile: %s", path.c_str());
        char magic[4] = { 0,0,0,0 };
        uint32_t hdr[5] = { 0,0,0,0,0 };
        if (fread(magic, 1, 4, f) != 4 || fread(hdr, 4, 5, f) != 5) {
            fclose(f); err = path + ": short header"; return false;
        }
        if (memcmp(magic, "STRP", 4) != 0) { fclose(f); err = path + ": not STRP"; return false; }
        if (hdr[0] != 1u) { fclose(f); err = path + ": version != 1"; return false; }
        if ((int64_t)hdr[1] != (int64_t)m.hp.n_layers ||
            (int64_t)hdr[2] != (int64_t)m.hp.n_expert) {
            fclose(f); err = path + ": layout mismatch"; return false;
        }
        const uint32_t want = hdr[3], nr = hdr[4];
        if (nr > want) { fclose(f); err = path + ": n_ranked > slots"; return false; }
        std::vector<uint16_t> raw((size_t)nr * 2);
        if (nr && fread(raw.data(), 2, (size_t)nr * 2, f) != (size_t)nr * 2) {
            fclose(f); err = path + ": truncated ranked list"; return false;
        }
        fclose(f);
        ranked.resize(nr);
        for (uint32_t i = 0; i < nr; ++i) {
            const int32_t l = (int32_t)raw[(size_t)i * 2];
            const int32_t ex = (int32_t)raw[(size_t)i * 2 + 1];
            if (l < 0 || l >= (int32_t)m.hp.n_layers ||
                ex < 0 || ex >= (int32_t)m.hp.n_expert) {
                ranked.clear(); err = path + ": pair out of range"; return false;
            }
            ranked[i] = { l, ex };
        }
        slots = (int64_t)want;
        return true;
    }

    // P11-G: graph-resident MoE. The expert GEMVs of a decoded token run
    // INSIDE the step graph from device address tables (moe_graph.cu); no
    // host service loop, no wait nodes. Meaningful only with the step graph;
    // FNX_GRAPH_MOE=0 restores the host-served walk (eager path unchanged
    // either way).
    static bool step_graph_wanted();    // defined with the step-graph block
    static bool graph_moe_env_on() {
        static int v = -1;
        if (v < 0) { const char* e = getenv("FNX_GRAPH_MOE"); v = (e && e[0] == '0') ? 0 : 1; }
        return v == 1;
    }
    static bool graph_moe_wanted() { return graph_moe_env_on() && step_graph_wanted(); }

    static void moe_cache_build(const ModelSpec& m) {
        if (g_moe_built) return;
        // T6 (2026-12-29): g_moe_built is set ONLY once the attempt is real
        // (ranking source decided, fill starting) - see below. An early return
        // (no ranking source yet, VRAM too low, slab refused) stays RETRYABLE.
        // MEASURED failure of the old entry-set: the C1 entry build found no
        // routes table (they accumulate only during chunks), returned at the
        // old routes pre-check AFTER carving the 26.78 MB KV stage from the
        // slab, and the flag then blocked every later attempt: cache never
        // built, and chunk 7's MMQ re-borrow hit the leftover slot ->
        // "re-borrow REFUSED" -> FATAL (log 2026-12-29 22:44).
        // REMOVED 2026-11-24: pinning a main-arena prefix here locked 3.96 GB of
        // the 5.45 GB physical available. The 2.15 GB slab's cudaMalloc succeeded
        // but its uploads and moe_pin_ensure's cudaHostAlloc then failed:
        // 684 experts / 1.39 GB, self-check 1e30, cache disabled, +14 ms/token.
        // The prefix was also useless -- tensor order means it covers layers 0-3,
        // ~8% of misses. It already gave us the bandwidth number (pinned 26.30 vs
        // pageable 15.07 GB/s). The HOT arena below is the ranked one that matters.
        if (!moe_gpu_wanted()) { LOGI("moe cache: disabled by FNX_MOE_GPU=0"); return; }

        size_t fb = 0, tb = 0;
        if (!cuda::native_mem_info(fb, tb)) return;
        // Windows RESIDENCY floor, not a head allowance. head_preload() has
        // already taken the 521 MB head, so this is purely what WDDM needs so a
        // desktop client (browser, DWM) cannot evict our allocations.
        // EVIDENCE: DXGI docs -- CurrentUsage > Budget causes "stuttering or
        // performance penalties due to background activity by the OS". A
        // Flash-Next Windows measurement: 1 GiB headroom + browser open = 4.6
        // tok/s; 1.5 GiB = 90.0; 4 GiB = 79.6 (less cache). Pinned mapped host
        // memory AMPLIFIES the collapse, and we hold ~9 GB of it.
        // Owner 2026-12-27: FIXED at 600 MB (was 768) -- this is the
        // Windows 11 desktop (DWM) residency floor, NOT a flexible runtime
        // variable. Same value as the floor in gpu_reserve_all; change
        // only with owner approval.
        const size_t reserve = 600ull * 1024 * 1024;
        // The slab may ALREADY be reserved by gpu_reserve_all(), before the arena
        // pin. Free VRAM afterwards is small by design, so re-deriving a budget
        // from it refused a slab that was sitting empty: MEASURED "skipped, free
        // VRAM 0.51 GB too low" with 2416 MB / 9 segs already allocated, cache
        // empty, hot arena absent, gpu=0 on every decode step (95 ms vs 64 ms).
        if (cuda::moe_scratch_live()) {
            LOGW("moe cache: REFUSED, prefill borrow still live -- hand back first");
            return;
        }
        // P11-G: the ring classes are NOT reserved in the graph arm (their
        // consumers do not exist there). The 12-segment cap itself stays --
        // owner 2026-12-24: revisit only after the graph system is complete.
        const size_t pre = cuda::moe_down_valid() ? cuda::moe_down_capacity() : 0;
        if (!pre && fb <= reserve + (size_t)64 * 1024 * 1024) {
            LOGI("moe cache: skipped, free VRAM %.2f GB too low", (double)fb / 1e9); return;
        }
        if (pre) LOGI("moe cache: using pre-reserved slab %.2f MB (free VRAM %.2f GB)",
            (double)pre / 1e6, (double)fb / 1e9);

        // BISECT 2026-12-05: floor rule reverted. It produced an identical slab
        // (2684.35 MB) but vramFree fell 0.60 -> 0.00 GB, head GEMV went to CPU
        // (9.8 -> 435 ms) and fallback=2 appeared. budget feeds more than nseg,
        // and which consumer changed the outcome is not yet known.
        // 10-seg (2684 MB) hard cap, 2026-12-28: 11 segs overruns the WDDM
        // working set with the 44 GB arena pinned (hang in first dense GEMV,
        // reproduced twice). pre is already capped upstream; this guards the
        // no-pre fallback so it can never reintroduce 11 segs.
        size_t budget = pre ? pre : fb - reserve;
        { const size_t slab_max = 10ull << 28;   // 10 x 256 MiB
          if (budget > slab_max) budget = slab_max; }
        // P11-G: with the graph MoE the streaming ring has no consumer (its
        // slots feed the host path's misses only), and the user's budget
        // order is explicit: experts get as much of the slab as possible.
        // Skip the ring reservation so those MB go to resident experts.
        const bool ring_wanted = pcie_tier_wanted() && !graph_moe_wanted();
        // P3e: raised from 2200 to 2800 MiB to absorb the ~600 MB freed by
        // HC Q8_0 requantization. 2800 MiB / 2.05 MB per expert ≈ 1400 experts.
        // 3072 MiB = exactly 12 x 256 MiB segments, so allocation == budget with
        // no rounding overshoot (2800 rounded up to 11 segs = 2816 MiB).
        // +268.44 MB of slab over the previous 2952.79 MB -> ~134 more experts.
        // The old "41.73 MB slab left" was an accounting artifact: it subtracted
        // only the experts from the REQUESTED budget, ignoring the 56.9 MB ring
        // and the segment rounding. Real free space was 1.61 MB -- the slab was
        // full, not fragmented, so there is nothing to squeeze there.
        const size_t cap = (size_t)3072 * 1024 * 1024;
        if (budget > cap) budget = cap;
        // We could not tell whether the cap or the VRAM reserve was binding: the
        // log printed only the resulting budget. Print both, plus what the head
        // upload will consume afterwards, so the resident-cache ceiling is a
        // measured number instead of an inference from "requested 2936.01 MB".
        LOGI("moe cache: VRAM free %.2f GB, reserve %.2f GB, cap %.2f GB -> budget %.2f GB (%s binds)",
            (double)fb / 1e9, (double)reserve / 1e9, (double)cap / 1e9,
            (double)budget / 1e9, (budget == cap) ? "cap" : "VRAM reserve");
        {
            MEMORYSTATUSEX m0{}; m0.dwLength = sizeof m0;
            ULONGLONG a0 = 0; if (GlobalMemoryStatusEx(&m0)) a0 = m0.ullAvailPhys;
            const bool ok_init = cuda::moe_down_init(budget);
            MEMORYSTATUSEX m1{}; m1.dwLength = sizeof m1;
            ULONGLONG a1 = 0; if (GlobalMemoryStatusEx(&m1)) a1 = m1.ullAvailPhys;
            LOGI("moe slab: host availPhys %.2f -> %.2f GB (delta %.2f GB) for %.2f GB of VRAM",
                (double)a0 / 1e9, (double)a1 / 1e9,
                ((double)a0 - (double)a1) / 1e9, (double)budget / 1e9);
            if (!ok_init) { LOGI("moe cache: slab alloc failed"); return; }
        }

        // Ring first, so the resident cache fills what remains. One class per
        // distinct (gate,up,down) byte triple; 4 slots each. ~1.9 experts stream
        // per layer, so 4 per class is ample; overflow stays on CPU.
        //
        // P11-G fix (2026-12-24): the class table is ALSO the pairing table of
        // the P3d adaptive-admission tick (cls_of). Graph mode skips the ring
        // slots but must keep the classes, or the tick silently admits nothing
        // ("0 classes, 2326 unclassed"). Registration is therefore unconditional;
        // only the ring slot allocation stays behind ring_wanted.
        for (uint32_t L = 0; L < m.hp.n_layers; ++L) {
            const ModelSpec::Tensor* tg = m.find(L_name(L, "ffn_gate_exps.weight").c_str());
            const ModelSpec::Tensor* tu = m.find(L_name(L, "ffn_up_exps.weight").c_str());
            const ModelSpec::Tensor* td = m.find(L_name(L, "ffn_down_exps.weight").c_str());
            if (!tg || !tu || !td) continue;
            const int64_t gb = (int64_t)tg->ne[1] * tg->row_bytes;
            const int64_t ub = (int64_t)tu->ne[1] * tu->row_bytes;
            const int64_t db = (int64_t)td->ne[1] * td->row_bytes;
            bool found = false;
            for (const auto& c : g_ring_cls)
                if (c.gb == gb && c.ub == ub && c.db == db) { found = true; break; }
            if (found) continue;
            RingClass c; c.gb = gb; c.ub = ub; c.db = db;
            g_ring_cls.push_back(c);
        }
        // Retry guard: a skipped attempt already carved these slots; never
        // carve them twice (the KV-stage borrow below has the same guard).
        if (ring_wanted && !g_ring_ok) {
            size_t ring_bytes = 0; int nslot = 0, ncontig = 0;
            g_ring_ok = !g_ring_cls.empty();
            for (auto& c : g_ring_cls) {
                for (int j = 0; j < 4; ++j) {
                    RingSlot& s = c.s[j];
                    s.g = cuda::moe_down_alloc(c.gb);
                    s.u = cuda::moe_down_alloc(c.ub);
                    s.d = cuda::moe_down_alloc(c.db);
                    if (s.g < 0 || s.u < 0 || s.d < 0) { g_ring_ok = false; break; }
                    const int64_t og = cuda::moe_down_offset(s.g);
                    const int64_t ou = cuda::moe_down_offset(s.u);
                    const int64_t od = cuda::moe_down_offset(s.d);
                    s.contig = (og >= 0 && ou == og + c.gb && od == ou + c.ub);
                    if (s.contig) ++ncontig;
                    ring_bytes += (size_t)(c.gb + c.ub + c.db);
                    ++nslot;
                }
                if (!g_ring_ok) break;
            }
            LOGI("moe ring: %s, %zu classes, %d slots (%d contiguous), %.1f MB of slab",
                g_ring_ok ? "ok" : "FAILED", g_ring_cls.size(), nslot, ncontig,
                (double)ring_bytes / 1e6);
        }
        else {
            LOGI("moe ring: disabled (%s) - all slab for experts",
                graph_moe_wanted() ? "graph MoE" : "FNX_PCIE_TIER=0");
        }
        // P9c: KV selected-cell stage, borrowed from the slab BEFORE the
        // resident cache fills it -- same point and discipline as the ring.
        // Sized for MAX VERIFY WIDTH (12 x 2051 cells), constant at any
        // context. Fail-closed: without it fa2_decode_sel refuses and the
        // compact CPU path runs.
        {
            const bool kvb = cuda::kv_stage_borrow();
            LOGI("kv stage: %s, %.2f MB of slab (12 x 2051 cells x 544 B x 2)",
                kvb ? "borrowed" : "FAILED -- staged decode disabled",
                (double)cuda::kv_stage_bytes() / 1e6);
        }

        const int64_t NX = m.hp.n_expert, E = m.hp.n_embd, FE = m.hp.n_ff_exp;
        // T6 C1: the calibration profile is the PRIMARY ranking source and
        // needs NO prompt routing histogram - the cache is built BEFORE the
        // first chunk (Strata "pre-fills 491 of 491 slots" at startup). The
        // routes table only exists once chunk 1 accumulated it, so the old
        // pre-check here made the entry build always skip. The histogram
        // fallback keeps its requirement, checked where it is used.
        struct Cand { uint32_t cnt; uint32_t L; int32_t e; };
        std::vector<Cand> c;
        // Kept for the hot arena too (P11-C-2): ranking ONLY the VRAM fill by
        // the profile left the miss tier on the prompt histogram - the
        // adaptive tier and the PCIe ring could only ever serve what the
        // current prompt guessed, capping stream coverage at ~35%.
        std::vector<std::pair<int32_t, int32_t>> prof;
        {
            int64_t pslots = 0; std::string perr;
            if (moe_profile_load(m, prof, pslots, perr)) {
                // File order IS rank order -- no sort. cnt is synthetic so the
                // rest of the fill (capacity skip, ring, adaptive) is unchanged.
                c.reserve(prof.size());
                for (size_t r = 0; r < prof.size(); ++r)
                    c.push_back(Cand{ (uint32_t)(prof.size() - r),
                        (uint32_t)prof[r].first, prof[r].second });
                LOGI("moe cache: calibration profile %zu pairs, %lld slots",
                    prof.size(), (long long)pslots);
            }
            else if (g_moe_route.size() != (size_t)(m.hp.n_layers * NX)) {
                LOGI("moe cache: no ranking source yet (no profile, no prompt histogram) -> skipped");
                return;
            }
            else {
                for (uint32_t L = 0; L < m.hp.n_layers; ++L)
                    for (int32_t e = 0; e < NX; ++e) {
                        const uint32_t n = g_moe_route[(size_t)L * NX + e];
                        if (n) c.push_back(Cand{ n, L, e });
                    }
                std::sort(c.begin(), c.end(), [](const Cand& a, const Cand& b) {
                    if (a.cnt != b.cnt) return a.cnt > b.cnt;
                    if (a.L != b.L)     return a.L < b.L;
                    return a.e < b.e;
                    });
                LOGI("moe cache: no calibration profile (%s) -- prompt histogram", perr.c_str());
            }
        }

        // The attempt is real from here on (ranking decided, fill starting):
        // mark built so a successful or upload-failed fill is never retried,
        // while the pre-ranking returns above stay retryable.
        g_moe_built = true;
        int ok = 0; size_t used = 0;
        // P3f: a capacity miss on ONE expert must not abort the whole fill.
        // Experts come in 7 size classes; a large one that no longer fits used to
        // break out and leave every smaller candidate behind it unadmitted.
        int skip_cap = 0, skip_err = 0;
        for (const auto& x : c) {
            const ModelSpec::Tensor* tg = m.find(L_name(x.L, "ffn_gate_exps.weight").c_str());
            const ModelSpec::Tensor* tu = m.find(L_name(x.L, "ffn_up_exps.weight").c_str());
            const ModelSpec::Tensor* td = m.find(L_name(x.L, "ffn_down_exps.weight").c_str());
            if (!tg || !tu || !td) continue;
            if (tg->n_dims < 3 || tu->n_dims < 3 || td->n_dims < 3) continue;
            if (tg->ne[0] != E || tg->ne[1] != FE) continue;
            if (tu->ne[0] != E || tu->ne[1] != FE) continue;
            if (td->ne[0] != FE || td->ne[1] != E) continue;
            if (tg->type != tu->type) continue;
            const int guk = moe_gu_kind(tg->type), dk = moe_dn_kind(td->type);
            if (guk < 0 || dk < 0) continue;
            if (cuda::moe_down_slice_bytes(dk, E, FE) != (int64_t)td->row_bytes * E) continue;

            const size_t bg = (size_t)FE * tg->row_bytes;
            const size_t bu = (size_t)FE * tu->row_bytes;
            const size_t bd = (size_t)E * td->row_bytes;
            const uint8_t* pg = m.row(*tg, 0, x.e);
            const uint8_t* pu = m.row(*tu, 0, x.e);
            const uint8_t* pd = m.row(*td, 0, x.e);
            if (!pg || !pu || !pd) continue;

            // T4 (row 1.2 item 4): each resident expert is ONE contiguous
            // [gate | up | down] blob plus the FNX_MQ_DIRECT slot guard
            // (Strata ExpertCache::slot_stride, expert_cache.hpp:136). The
            // three slot ids stay consecutive (su=sg+1, sd=sg+2), so every
            // existing consumer (batch GEMV, graph tables, uploads) is
            // unchanged; the blob lets the prefill MMQ read the expert IN
            // PLACE (pointer-table MMQ) with zero gather / zero PCIe.
            int sg = -1, su = -1, sd = -1;
            if (cuda::moe_down_alloc3((int64_t)bg, (int64_t)bu, (int64_t)bd,
                (int64_t)cuda::moe_mmq_slot_guard(), &sg, &su, &sd) != 0) {
                ++skip_cap; continue;
            }
            // Upload failure is an ERROR, not a capacity miss: stop, as before.
            if (!cuda::moe_down_upload(sg, pg, (int64_t)bg)) { ++skip_err; break; }
            if (!cuda::moe_down_upload(su, pu, (int64_t)bu)) { ++skip_err; break; }
            if (!cuda::moe_down_upload(sd, pd, (int64_t)bd)) { ++skip_err; break; }
            g_moe_res[moe_key(x.L, x.e)] = MoeRes{ sg, su, sd };
            used += bg + bu + bd; ++ok;
        }
        g_moe_on = ok > 0;
        LOGI("moe cache: %d experts resident (gate+up+down), %.2f GB of %.2f GB (%zu candidates)",
            ok, (double)used / 1e9, (double)budget / 1e9, c.size());
        // T4: the manifest line of Strata prefill.cpp:2089-2092 - which layers
        // the prompt MMQ may read in place (FNX_MQ_DIRECT=1 + pointer-table
        // eligibility, per-pair check cached in moe_mmq_layer.cu).
        if (g_moe_on) {
            int nd = 0; uint64_t nlayers = 0;
            for (uint32_t L2 = 0; L2 < m.hp.n_layers; ++L2) {
                const ModelSpec::Tensor* tg2 = m.find(L_name(L2, "ffn_gate_exps.weight").c_str());
                const ModelSpec::Tensor* td2 = m.find(L_name(L2, "ffn_down_exps.weight").c_str());
                if (!tg2 || !td2) continue;
                ++nlayers;
                if (cuda::moe_mmq_supported((int)tg2->type, (int)td2->type, E, FE) &&
                    cuda::moe_mmq_direct_eligible((int)tg2->type, (int)td2->type, E, FE))
                    nd++;
            }
            LOGI("prompt MMQ reads resident experts in place (FNX_MQ_DIRECT=1): "
                "%d of %llu layers", nd, (unsigned long long)nlayers);
        }
        // Was "budget - used ... slab left", which overstated free space by the
        // ring (56.9 MB) plus segment rounding. Measured: 2952.79 allocated
        // - 2894.28 experts - 56.9 ring = 1.61 MB truly free. Report only what is
        // locally known and say what is excluded, rather than implying headroom.
        LOGI("moe cache fill: skipped %d on capacity, %d on upload error | experts %.2f MB of %.2f MB budget (ring + 256 MiB segment rounding excluded)",
            skip_cap, skip_err, (double)used / 1e6, (double)budget / 1e6);
        if (!g_moe_on) { cuda::moe_down_shutdown(); return; }

        // P3d: arm adaptive admission
        if (adapt_wanted()) {
            g_adapt_cnt.assign((size_t)m.hp.n_layers * m.hp.n_expert, 0.0);
            g_adapt_step = 0;
            LOGI("moe cache: adaptive admission armed (interval=%d, swaps=%d, decay=%.2f)", adapt_interval(), adapt_swaps(), adapt_decay());
        }

        // Probe an ADMITTED expert, not c[0]. c[0] is the top CANDIDATE, and the
        // fill loop skips layers whose gate/up or down format has no GPU kernel
        // (moe_gu_kind/moe_dn_kind < 0 -- 7 ring size classes, not all computable).
        // When c[0] fell in such a layer, operator[] default-constructed
        // MoeRes{-1,-1,-1}, submit failed, worst=1e30, and the whole cache was
        // disabled despite 1575 good uploads. MEASURED 2026-12-02, prof_full.
        size_t probe_i = 0;
        while (probe_i < c.size() &&
            !g_moe_res.count(moe_key(c[probe_i].L, c[probe_i].e))) ++probe_i;
        if (probe_i == c.size()) {
            LOGI("moe cache: self-check SKIPPED, no admitted candidate");
            g_moe_on = false; g_moe_res.clear(); cuda::moe_down_shutdown();
            return;
        }
        const Cand& x = c[probe_i];
        const MoeRes r = g_moe_res.at(moe_key(x.L, x.e));
        const ModelSpec::Tensor* tg = m.find(L_name(x.L, "ffn_gate_exps.weight").c_str());
        const ModelSpec::Tensor* tu = m.find(L_name(x.L, "ffn_up_exps.weight").c_str());
        const ModelSpec::Tensor* td = m.find(L_name(x.L, "ffn_down_exps.weight").c_str());
        const int guk = moe_gu_kind(tg->type), dk = moe_dn_kind(td->type);
        std::vector<float> xx((size_t)E, 0.f), yg((size_t)E, 0.f);
        std::vector<float> g((size_t)FE), u((size_t)FE), h((size_t)FE);
        double worst = 0.0;
        for (int64_t j = 0; j < E; j += 811) {
            std::fill(xx.begin(), xx.end(), 0.f);
            xx[(size_t)j] = 1.f;
            if (!cuda::moe_gu_batch_submit(guk, dk, &r.g, &r.u, &r.d, 1, E, FE,
                xx.data(), yg.data()) ||
                !cuda::moe_gu_batch_finish()) {
                worst = 1e30; break;
            }
            for (int64_t q = 0; q < FE; ++q) {
                float s = 0.f;
                if (!fused_dot(tg->type, m.row(*tg, q, x.e), xx.data(), E, s)) { worst = 1e30; break; }
                g[(size_t)q] = s;
            }
            for (int64_t q = 0; q < FE; ++q) {
                float s = 0.f;
                if (!fused_dot(tu->type, m.row(*tu, q, x.e), xx.data(), E, s)) { worst = 1e30; break; }
                u[(size_t)q] = s;
            }
            for (int64_t q = 0; q < FE; ++q) h[(size_t)q] = silu(g[(size_t)q]) * u[(size_t)q];
            for (int64_t q = 0; q < E; q += 211) {
                float s = 0.f;
                if (!fused_dot(td->type, m.row(*td, q, x.e), h.data(), FE, s)) { worst = 1e30; break; }
                worst = std::max(worst, (double)fabsf(yg[(size_t)q] - s));
            }
            if (worst >= 1e30) break;
        }
        if (worst > 2e-5) {
            LOGI("moe cache: SELF-CHECK FAILED worst_abs=%.3e -> disabling", worst);
            g_moe_on = false; g_moe_res.clear(); cuda::moe_down_shutdown();
        }
        else {
            LOGI("moe cache: self-check worst_abs=%.3e OK", worst);
        }

        // ---- P11-G: graph-MoE token-graph infrastructure ----------------------
        // The token graph's per-layer nodes read the residency ADDRESS tables,
        // the pinned mailbox and the staged slots (the reference engine's
        // token graph; the mechanism is documented in moe_graph.cuh). The
        // tables upload from the cache just built: ABSOLUTE device addresses
        // for admitted pairs, 0 for the rest - a non-resident pick takes the
        // mailbox path on that layer (host plan -> staged slots -> CPU rows).
        // Fail-closed at every step: an init refusal, a table upload failure,
        // or a self-check that is not byte-identical to the proven host path
        // leaves graph MoE off; capture then declines and the run stays eager.
        if (g_moe_on && graph_moe_wanted()) {
            std::string mgerr;
            std::vector<uint64_t> hG((size_t)m.hp.n_layers * (size_t)NX, 0ull),
                hU((size_t)m.hp.n_layers * (size_t)NX, 0ull),
                hD((size_t)m.hp.n_layers * (size_t)NX, 0ull);
            int64_t bg = 0, bu = 0, bd = 0; int nres = 0;
            bool addr_ok = true;
            const char* addr_why = ""; uint32_t addr_L = 0;
            for (uint32_t L = 0; L < m.hp.n_layers && addr_ok; ++L) {
                const ModelSpec::Tensor* tg = m.find(L_name(L, "ffn_gate_exps.weight").c_str());
                const ModelSpec::Tensor* tu = m.find(L_name(L, "ffn_up_exps.weight").c_str());
                const ModelSpec::Tensor* td = m.find(L_name(L, "ffn_down_exps.weight").c_str());
                if (!tg || !tu || !td) { addr_ok = false; addr_why = "missing tensor"; addr_L = L; break; }
                if (tg->n_dims < 3 || tu->n_dims < 3 || td->n_dims < 3) { addr_ok = false; addr_why = "n_dims<3"; addr_L = L; break; }
                if (tg->ne[0] != E || tg->ne[1] != FE) { addr_ok = false; addr_why = "gate ne"; addr_L = L; break; }
                if (tu->ne[0] != E || tu->ne[1] != FE) { addr_ok = false; addr_why = "up ne"; addr_L = L; break; }
                if (td->ne[0] != FE || td->ne[1] != E) { addr_ok = false; addr_why = "down ne"; addr_L = L; break; }
                if (tg->type != tu->type) { addr_ok = false; addr_why = "gate/up type differ"; addr_L = L; break; }
                const int guk2 = moe_gu_kind(tg->type), dk2 = moe_dn_kind(td->type);
                if (guk2 < 0 || dk2 < 0) { addr_ok = false; addr_why = "kind unsupported"; addr_L = L; break; }
                if (cuda::moe_down_slice_bytes(dk2, E, FE) != (int64_t)td->row_bytes * E) { addr_ok = false; addr_why = "down slice bytes"; addr_L = L; break; }
                // staged-slot capacity: the largest class across the model.
                bg = std::max(bg, (int64_t)tg->row_bytes * FE);
                bu = std::max(bu, (int64_t)tu->row_bytes * FE);
                bd = std::max(bd, (int64_t)td->row_bytes * E);
                for (int32_t e = 0; e < NX; ++e) {
                    const MoeRes* r = moe_lookup(L, e);
                    if (!r) continue;   // not resident: the mailbox path serves it
                    const size_t i = (size_t)L * (size_t)NX + (size_t)e;
                    const int64_t ag = cuda::moe_down_offset(r->g),
                        au = cuda::moe_down_offset(r->u),
                        ad = cuda::moe_down_offset(r->d);
                    if (ag < 0 || au < 0 || ad < 0) { addr_ok = false; addr_why = "down offset"; addr_L = L; break; }
                    hG[i] = (uint64_t)ag; hU[i] = (uint64_t)au; hD[i] = (uint64_t)ad;
                    ++nres;
                }
            }
            if (!addr_ok) {
                LOGI("moe-graph: layer %u not graph-addressable (%s) - graph MoE off",
                    (unsigned)addr_L, addr_why);
            }
            else {
                cuda::MgInit mi;
                mi.NL = (int)m.hp.n_layers; mi.NX = (int)NX;
                mi.NU = (int)m.hp.n_expert_used;
                mi.E = E; mi.FE = FE; mi.FSH = (int64_t)m.hp.n_ff_shexp;
                mi.bytesG = bg; mi.bytesU = bu; mi.bytesD = bd;
                mi.HCn = (int)m.hp.hc_count;
                if (!cuda::mg_init(mi, mgerr)) {
                    LOGI("moe-graph: init refused (%s) - graph MoE off", mgerr.c_str());
                }
                else if (!cuda::mg_res_upload(hG.data(), hU.data(), hD.data(), mgerr)) {
                    LOGI("moe-graph: table upload refused (%s) - graph MoE off", mgerr.c_str());
                }
                else {
                    // Plan-path self-check: the top-ranked resident pair,
                    // once through the proven host-address path
                    // (moe_gu_batch_submit) and once through the DEVICE plan
                    // + the graph's bounded GEMV launch (mg_selftest_pair).
                    // Identical kernels and grids, so the rows MUST be
                    // byte-identical; any table or plan error breaks it.
                    bool self_tried = false, self_ok = false;
                    int self_L = -1, self_e = -1;
                    for (const auto& x2 : c) {
                        const MoeRes* r = moe_lookup(x2.L, x2.e);
                        if (!r) continue;
                        const ModelSpec::Tensor* tg = m.find(L_name(x2.L, "ffn_gate_exps.weight").c_str());
                        const ModelSpec::Tensor* td = m.find(L_name(x2.L, "ffn_down_exps.weight").c_str());
                        if (!tg || !td) continue;
                        const int guk2 = moe_gu_kind(tg->type), dk2 = moe_dn_kind(td->type);
                        if (guk2 < 0 || dk2 < 0) continue;
                        self_tried = true;
                        std::vector<float> hx((size_t)E, 0.f), hy((size_t)E, 0.f), gy;
                        hx[3] = 1.f;   // same one-hot input as the cache self-check
                        std::string serr;
                        if (!cuda::moe_gu_batch_submit(guk2, dk2, &r->g, &r->u, &r->d,
                            1, E, FE, hx.data(), hy.data()) || !cuda::moe_gu_batch_finish()) {
                            LOGI("moe-graph: self-check host path failed - graph MoE off");
                            break;
                        }
                        if (!cuda::mg_selftest_pair((int)x2.L, x2.e, guk2, dk2, gy, serr)
                            || gy.size() != (size_t)E
                            || memcmp(hy.data(), gy.data(), (size_t)E * 4) != 0) {
                            LOGI("moe-graph: SELF-CHECK MISMATCH (%s) - graph MoE off", serr.c_str());
                            break;
                        }
                        self_ok = true; self_L = (int)x2.L; self_e = (int)x2.e;
                        break;   // one verified pair proves the addressing
                    }
                    if (!self_tried) LOGI("moe-graph: no resident pair to self-check - graph MoE off");
                    else if (self_ok) {
                        LOGI("moe-graph: SELF-CHECK exact (L%d e%d) - graph MoE armed (%d resident pairs)",
                            self_L, self_e, nres);
                    }
                    else cuda::mg_disarm();
                }
            }
        }

        // Ranked hot-miss arena. Everything VRAM-resident is excluded; the rest
        // is ranked by the prefill routing profile and copied into a small
        // page-locked buffer the PCIe tier can stream from.
        // P6c: skipped on a lend-restore. It is 2.15 GB of HOST memory, does
        // not compete with VRAM, and the frozen profile plus the same budget
        // produce the same resident set, hence the same miss vector. Rebuilding
        // it would cost ~0.5 s and churn 2.15 GB of pinned pages for nothing.
        if (!m.hot_base()) {
            const int64_t NXh = m.hp.n_expert;
            std::vector<uint32_t> miss((size_t)(m.hp.n_layers * NXh), 0u);
            static const bool hot_prof_wanted =
                !getenv("FNX_HOT_PROFILE") || getenv("FNX_HOT_PROFILE")[0] != '0';
            if (!prof.empty() && hot_prof_wanted) {
                // Same file order as the VRAM fill (descending synthetic
                // counts; every non-resident pair gets a unique rank > 0).
                const uint32_t base = (uint32_t)prof.size();
                for (size_t r = 0; r < prof.size(); ++r) {
                    const uint32_t L = (uint32_t)prof[r].first;
                    const uint32_t e = (uint32_t)prof[r].second;
                    if (moe_lookup(L, (int32_t)e)) continue;    // resident -> not a miss
                    miss[(size_t)L * NXh + e] = base - (uint32_t)r;
                }
                LOGI("hot arena: ranked by calibration profile (%zu pairs)", prof.size());
            }
            else {
                for (uint32_t L = 0; L < m.hp.n_layers; ++L)
                    for (int32_t e = 0; e < m.hp.n_expert; ++e) {
                        if (moe_lookup(L, e)) continue;         // resident -> not a miss
                        miss[(size_t)L * NXh + e] =
                            g_moe_route[(size_t)L * NXh + e];
                    }
            }
            const_cast<ModelSpec&>(m).build_hot_arena(miss);
        }

        // P3c: probe H2D bandwidth from the pinned hot arena (the ring's DMA
        // source) and arm the CPU-rate warmup, unless FNX_PCIE_F forces f.
        if (pcie_tier_wanted() && m.hot_base()) {
            // MEASURED 2026-11-28, Sweep A (fixed arena 3.5 GiB, 32 decode steps each):
            //   f=0.00 -> 75.2 ms   f=0.30 -> 63.9   f=0.45 -> 64.0   f=0.55 -> 69.9
            // The equalise-the-legs formula f = pcie/(cpu+pcie) predicts 0.55-0.63 and
            // is structurally wrong here: it ignores `wait` (GPU compute for streamed
            // experts + DMA on the critical path), which grows ~100 us per streamed
            // expert. Sweep B then showed arena size 2.0-3.5 GiB is neutral at f=0.30,
            // because 40% coverage already exceeds the 30% the split asks for.
            // Ship the measured constant. FNX_PCIE_F still overrides;
            // FNX_PCIE_AUTOTUNE=1 restores probe+median for a different machine.
            double forced = pcie_f_override();
            // ALWAYS probe. Forcing f must not blind the gate metric:
            // every log read pcie_bw=0.0 because the probe sat in the
            // autotune-only branch. 64 MB of copies, ~3 ms, once.
            const size_t PROBE = 2ull * 1024 * 1024;   // ~ one expert's g|u|d
            g_pcie_bw_gbs = cuda::h2d_bandwidth(m.hot_base(), PROBE, 32);
            // Is the MAIN arena as fast a DMA source as the hot arena? The
            // finalize-time probe read 3.29 GB/s at 2 MiB but 26.3 at 32/64 MiB;
            // its own comment says a small probe into a freshly grown device
            // buffer measures the DESTINATION's first touch, not the link.
            // Re-probe HERE: same size, reps and warm destination as the hot
            // probe above, so the two numbers are directly comparable.
            if (m.arena_ptr) {
                ExpertArena* ar = m.arena_ptr;
                const uint8_t* ab = ar->base();
                const size_t reg = ar->pin_stats().reg_bytes;
                if (ab && reg >= 2 * PROBE) {
                    const double vb = cuda::h2d_bandwidth(ab, PROBE, 32);
                    const double vt = cuda::h2d_bandwidth(ab + reg - PROBE, PROBE, 32);
                    LOGI("pcie tier: main arena 2MB x32 base %.2f | reg-tail %.2f GB/s (hot %.2f)",
                        vb, vt, g_pcie_bw_gbs);
                }
            }
            if (forced >= 0.0) {
                g_pcie_f = std::max(0.0, std::min(1.0, forced));
                g_f_tuned = true;
                g_f_warmup_left = 0;
                LOGI("pcie tier: f=%.3f (%s), autotune skipped, H2D %.2f GB/s",
                    g_pcie_f, getenv("FNX_PCIE_F") ? "FNX_PCIE_F" : "code default",
                    g_pcie_bw_gbs);
            }
            else {
                // MEASURED: the first 6 decode steps are the slowest of the run
                // (8.9, 6.6, 12.9, 12.0, 13.3, 13.2 -> median 12.9) while steady
                // state is ~17.7. Pool wake is billed to P_MOE_A/B (wake 56.66 ms
                // -> A=75.2, cpu_now 4.9; wake 51.65 -> B=65.9, cpu_now 7.6), so a
                // short median tunes f against cold-start and wake cost.
                g_f_warmup_left = 24;
                LOGI("pcie tier: probed H2D %.2f GB/s (2 MB x32) from hot arena", g_pcie_bw_gbs);
            }
        }

        // P3b gate: fault-injection self-test (FNX_MOE_GATE_TEST=1). Does not
        // alter the live cache; restores state before returning.
        if (getenv("FNX_MOE_GATE_TEST")) {
            const bool gt = cuda::moe_down_gate_test();
            LOGI("moe cache: gate self-test %s, cache still valid=%d",
                gt ? "PASS" : "FAIL", (int)cuda::moe_down_valid());
        }
    }

    // P6e expert spike driver. Resolves one (L,e), builds K synthetic token
    // vectors, runs dequant-once + cuBLAS, compares against the CPU fused
    // path for the SAME expert. Measurement only; exits before prefill.
    bool spike_moe_expert_report(const ModelSpec& m, uint32_t L, int32_t e,
        int K, std::string& err) {
        const int64_t E = m.hp.n_embd, FE = m.hp.n_ff_exp;
        const ModelSpec::Tensor* tg = m.find(L_name(L, "ffn_gate_exps.weight").c_str());
        const ModelSpec::Tensor* tu = m.find(L_name(L, "ffn_up_exps.weight").c_str());
        const ModelSpec::Tensor* td = m.find(L_name(L, "ffn_down_exps.weight").c_str());
        if (!tg || !tu || !td) { err = "spike: expert tensors missing"; return false; }
        if (tg->type != tu->type) { err = "spike: gate/up type mismatch"; return false; }
        const int gu = moe_gu_kind(tg->type), dn = moe_dn_kind(td->type);
        if (gu < 0 || dn < 0) { err = "spike: unsupported expert format"; return false; }
        const int dfmt = (dn == 0) ? 3 : 4;
        const int64_t gb = (int64_t)FE * tg->row_bytes;
        const int64_t ub = (int64_t)FE * tu->row_bytes;
        const int64_t db = (int64_t)E * td->row_bytes;
        const uint8_t* qg = m.row(*tg, 0, e);
        const uint8_t* qu = m.row(*tu, 0, e);
        const uint8_t* qd = m.row(*td, 0, e);
        if (!qg || !qu || !qd) { err = "spike: expert row null"; return false; }

        std::vector<float> xs((size_t)K * E), ys((size_t)K * E, 0.f);
        for (size_t i = 0; i < xs.size(); ++i)
            xs[i] = (float)((int)(i * 2654435761u % 2003u) - 1001) * 0.001f;

        double rep[8] = { 0,0,0,0,0,0,0,0 };
        LOGI("spike moe: L%u e%d gu_type=%u dn_type=%u E=%lld FE=%lld K=%d bytes=%.2f MB",
            L, e, (unsigned)tg->type, (unsigned)td->type,
            (long long)E, (long long)FE, K, (double)(gb + ub + db) / 1e6);
        if (!cuda::spike_moe_gemm(gu, dfmt, E, FE, qg, qu, qd, gb, ub, db,
                xs.data(), K, ys.data(), rep)) {
            err = "spike: spike_moe_gemm failed"; return false;
        }
        LOGI("spike moe: upload=%.3f dequant=%.3f xcvt=%.3f gemm_gu=%.3f "
            "swiglu=%.3f gemm_dn=%.3f d2h=%.3f | total=%.3f ms",
            rep[0], rep[1], rep[2], rep[3], rep[4], rep[5], rep[6], rep[7]);

        const auto c0 = std::chrono::steady_clock::now();
        std::vector<float> h((size_t)FE);
        double worst = 0.0;
        for (int k = 0; k < K; ++k) {
            const float* x = xs.data() + (size_t)k * E;
            for (int64_t r = 0; r < FE; ++r) {
                float g = 0.f, u = 0.f;
                if (!fused_dot(tg->type, m.row(*tg, r, e), x, E, g) ||
                    !fused_dot(tu->type, m.row(*tu, r, e), x, E, u)) {
                    err = "spike: CPU gate/up failed"; return false;
                }
                h[(size_t)r] = silu(g) * u;
            }
            for (int64_t r = 0; r < E; ++r) {
                float s = 0.f;
                if (!fused_dot(td->type, m.row(*td, r, e), h.data(), FE, s)) {
                    err = "spike: CPU down failed"; return false;
                }
                worst = std::max(worst, (double)fabsf(ys[(size_t)k * E + r] - s));
            }
        }
        const double cms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - c0).count();
        LOGI("spike moe: CPU %d tokens = %.3f ms | speedup %.2fx | max|diff|=%.6g",
            K, cms, cms / (rep[7] > 0 ? rep[7] : 1), worst);
        return true;
    }



    // Scan every layer, run the spike once per distinct (gu,dn) type pair.
    // One run covers all five formats. spike_moe_grouped_report is declared
    // in forward.h, so no forward declaration is needed here.
    bool spike_moe_grouped_scan(const ModelSpec& m, int NG, int K, std::string& err) {
        bool seen[64][64] = {};
        int done = 0;
        for (uint32_t L = 0; L < m.hp.n_layers; ++L) {
            const ModelSpec::Tensor* tg = m.find(L_name(L, "ffn_gate_exps.weight").c_str());
            const ModelSpec::Tensor* td = m.find(L_name(L, "ffn_down_exps.weight").c_str());
            if (!tg || !td || tg->type >= 64 || td->type >= 64) continue;
            if (seen[tg->type][td->type]) continue;
            seen[tg->type][td->type] = true;
            LOGI("spike scan: first layer with gu=%u dn=%u is L%u",
                (unsigned)tg->type, (unsigned)td->type, L);
            if (!spike_moe_grouped_report(m, L, NG, K, err)) return false;
            ++done;
        }
        LOGI("spike scan: %d distinct type pairs exercised", done);
        return true;
    }

    bool spike_moe_grouped_report(const ModelSpec& m, uint32_t L, int NG, int K,
        std::string& err) {
        const int64_t E = m.hp.n_embd, FE = m.hp.n_ff_exp;
        const ModelSpec::Tensor* tg = m.find(L_name(L, "ffn_gate_exps.weight").c_str());
        const ModelSpec::Tensor* tu = m.find(L_name(L, "ffn_up_exps.weight").c_str());
        const ModelSpec::Tensor* td = m.find(L_name(L, "ffn_down_exps.weight").c_str());
        if (!tg || !tu || !td) { err = "spike grp: tensors missing"; return false; }
        if (tg->type != tu->type) { err = "spike grp: gate/up type mismatch"; return false; }
        if (NG > (int)tg->ne[2]) NG = (int)tg->ne[2];
        const size_t rows = (size_t)NG * K;
        std::vector<float> xs(rows * (size_t)E), yd(rows * (size_t)E, 0.f);
        for (size_t i = 0; i < xs.size(); ++i)
            xs[i] = (float)((int)(i * 2654435761u % 2003u) - 1001) * 0.001f;
        double rep[7] = { 0,0,0,0,0,0,0 };
        LOGI("spike grp: L%u gu_type=%u dn_type=%u NG=%d K=%d rows=%zu E=%lld FE=%lld",
            L, (unsigned)tg->type, (unsigned)td->type, NG, K, rows,
            (long long)E, (long long)FE);
        if (!cuda::spike_moe_grouped((int)tg->type, (int)td->type, E, FE,
            m.row(*tg, 0, 0), m.row(*tu, 0, 0), m.row(*td, 0, 0),
            NG, K, xs.data(), yd.data(), rep)) {
            err = "spike grp: kernel failed"; return false;
        }
        LOGI("spike grp: upload=%.3f xcvt=%.3f gemm_gu=%.3f swiglu=%.3f "
            "gemm_dn=%.3f d2h=%.3f | total=%.3f ms",
            rep[0], rep[1], rep[2], rep[3], rep[4], rep[5], rep[6]);
        const auto c0 = std::chrono::steady_clock::now();
        std::vector<float> h((size_t)FE);
        double worst = 0.0;
        for (int e = 0; e < NG; ++e)
            for (int k = 0; k < K; ++k) {
                const size_t r = (size_t)e * K + k;
                const float* x = xs.data() + r * (size_t)E;
                for (int64_t q = 0; q < FE; ++q) {
                    float g = 0.f, u = 0.f;
                    if (!fused_dot(tg->type, m.row(*tg, q, e), x, E, g) ||
                        !fused_dot(tu->type, m.row(*tu, q, e), x, E, u)) {
                        err = "spike grp: CPU gu failed"; return false;
                    }
                    h[(size_t)q] = silu(g) * u;
                }
                for (int64_t q = 0; q < E; ++q) {
                    float s = 0.f;
                    if (!fused_dot(td->type, m.row(*td, q, e), h.data(), FE, s)) {
                        err = "spike grp: CPU down failed"; return false;
                    }
                    worst = std::max(worst, (double)fabsf(yd[r * (size_t)E + q] - s));
                }
            }
        const double cms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - c0).count();
        LOGI("spike grp: CPU %zu rows = %.3f ms | speedup %.2fx | max|diff|=%.6g",
            rows, cms, cms / (rep[6] > 0 ? rep[6] : 1), worst);
        return true;
    }

    bool spike_fa2_report(const ModelSpec& m, int T, int n_kv, int masked,
        std::string& err) {
        const int64_t Dh = m.hp.head_dim, Hq = m.hp.n_head, Hkv = m.hp.n_head_kv;
        const int64_t kv_dim = Hkv * Dh, qd = Hq * Dh;
        if (Dh != 256 || Hq != Hkv * 12) { err = "spike fa2: geometry"; return false; }
        const int64_t pos_start = n_kv - T;
        if (pos_start < 0) { err = "spike fa2: n_kv < T"; return false; }
        const float kqsc = 1.0f / sqrtf((float)Dh);
        std::vector<float> q((size_t)T * qd), K((size_t)n_kv * kv_dim),
            V((size_t)n_kv * kv_dim), got((size_t)T * qd, 0.f);
        auto rnd = [](size_t i, uint32_t s) {
            return (float)((int)((i * 2654435761u + s) % 2003u) - 1001) * 0.001f;
            };
        for (size_t i = 0; i < q.size(); ++i) q[i] = rnd(i, 11u);
        for (size_t i = 0; i < K.size(); ++i) K[i] = rnd(i, 23u);
        for (size_t i = 0; i < V.size(); ++i) V[i] = rnd(i, 37u);
        std::vector<uint8_t> mk;
        if (masked) {
            mk.resize((size_t)T * n_kv);
            for (int64_t t = 0; t < T; ++t)
                for (int64_t s = 0; s < n_kv; ++s)
                    mk[(size_t)t * n_kv + s] = (s <= pos_start + t && ((s * 7 + t * 3) % 5) != 0) ? 1 : 0;
            // guarantee at least one visible cell per row (the query itself)
            for (int64_t t = 0; t < T; ++t) mk[(size_t)t * n_kv + (pos_start + t)] = 1;
        }
        double rep[4] = { 0,0,0,0 };
        LOGI("spike fa2: T=%d n_kv=%d Hq=%lld Hkv=%lld Dh=%lld masked=%d",
            T, n_kv, (long long)Hq, (long long)Hkv, (long long)Dh, masked);
        if (!cuda::spike_fa2(q.data(), K.data(), V.data(),
            masked ? mk.data() : nullptr, T, n_kv, (int)Hq, (int)Hkv, (int)Dh,
            pos_start, kqsc, got.data(), rep)) {
            err = "spike fa2: kernel failed"; return false;
        }
        LOGI("spike fa2: upload=%.3f kernel=%.3f d2h=%.3f | total=%.3f ms",
            rep[0], rep[1], rep[2], rep[3]);
        // CPU reference: the SAME qsa_dot / softmax / mul-then-add order the
        // forward pass uses, per head, s ascending.
        const auto c0 = std::chrono::steady_clock::now();
        std::vector<float> sc((size_t)n_kv), ref((size_t)qd);
        double worst = 0.0, rel = 0.0;
        const int64_t grp = Hq / Hkv;
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t h = 0; h < Hq; ++h) {
                const int64_t hk = h / grp;
                const int64_t lim = pos_start + t;
                for (int64_t s = 0; s < n_kv; ++s) {
                    if (s > lim) sc[(size_t)s] = -1e9f;
                    else if (masked && !mk[(size_t)t * n_kv + s]) sc[(size_t)s] = -1e9f;
                    else sc[(size_t)s] = (float)qsa_dot(q.data() + (size_t)t * qd + h * Dh,
                        K.data() + (size_t)s * kv_dim + hk * Dh, Dh) * kqsc;
                }
                softmax(sc.data(), n_kv);
                std::fill(ref.begin(), ref.end(), 0.0f);
                for (int64_t s = 0; s < n_kv; ++s) {
                    const float p = sc[(size_t)s];
                    if (p == 0.0f) continue;
                    const float* vv = V.data() + (size_t)s * kv_dim + hk * Dh;
                    for (int64_t d = 0; d < Dh; ++d) ref[(size_t)d] += p * vv[d];
                }
                for (int64_t d = 0; d < Dh; ++d) {
                    const size_t o = (size_t)t * qd + h * Dh + d;
                    const double e = fabs((double)got[o] - ref[(size_t)d]);
                    worst = std::max(worst, e);
                    const double mg = std::max(fabs((double)ref[(size_t)d]), 1e-6);
                    rel = std::max(rel, e / mg);
                }
            }
        }
        const double cms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - c0).count();
        LOGI("spike fa2: CPU %.3f ms | speedup %.2fx | max|diff|=%.6g max_rel=%.6g",
            cms, cms / (rep[3] > 0 ? rep[3] : 1), worst, rel);

        // ---- P9b: split-K decode, parity against the prefill kernel -------
        // Same q/K/V/mk. `got` is the verified prefill output, so a difference
        // here is the split/merge association ONLY -- the Q8 dequant and the
        // d=lane+=32 score order are copied verbatim.
        // nsplit=1: same cell order; the merge divides where prefill
        //           multiplies by 1/l, so expect fp32 round-off, not zero.
        // nsplit=24: the sum is reordered across splits; bounded, not exact.
        // Q8 image of the same K/V, built with the production quantizer so the
        // decode kernel reads exactly the bytes forward.cpp stores (3607/3609).
        const size_t krb = (size_t)(kv_dim / 32) * 34;
        std::vector<uint8_t> K8((size_t)n_kv * krb), V8((size_t)n_kv * krb);
        for (int64_t s = 0; s < n_kv; ++s) {
            fnx::q8_quant_row(K.data() + (size_t)s * kv_dim,
                K8.data() + (size_t)s * krb, kv_dim);
            fnx::q8_quant_row(V.data() + (size_t)s * kv_dim,
                V8.data() + (size_t)s * krb, kv_dim);
        }
        for (int ns : { 1, 24 }) {
            std::vector<float> gd((size_t)T * qd, 0.f);
            double rp[4] = { 0,0,0,0 };
            const auto d0 = std::chrono::steady_clock::now();
            const bool dok = cuda::fa2_decode(q.data(), K.data(), V.data(),
                nullptr, nullptr, 0, masked ? mk.data() : nullptr,
                T, n_kv, (int)Hq, (int)Hkv, (int)Dh, pos_start, kqsc,
                ns, gd.data(), rp);
            const auto d1 = std::chrono::steady_clock::now();
            if (!dok) { err = "spike fa2: decode kernel failed"; return false; }
            const double dms = std::chrono::duration<double, std::milli>(d1 - d0).count();
            double dw = 0.0, dr = 0.0;
            for (size_t i = 0; i < gd.size(); ++i) {
                const double e = fabs((double)gd[i] - (double)got[i]);
                dw = std::max(dw, e);
                dr = std::max(dr, e / std::max(fabs((double)got[i]), 1e-6));
            }
            LOGI("spike fa2 decode: nsplit=%d %.3f ms (up %.3f kern %.3f m+d %.3f) "
                "| vs prefill max|diff|=%.6g max_rel=%.6g | vs CPU %.2fx",
                ns, dms, rp[0], rp[1], rp[2], dw, dr, cms / (dms > 0 ? dms : 1));
            // Q8 arm: 3.76x fewer KV bytes. Parity is vs the fp32 prefill
            // output, so this shows the QUANTIZATION error, not a kernel bug.
            std::vector<float> g8((size_t)T * qd, 0.f);
            double r8[4] = { 0,0,0,0 };
            const auto e0 = std::chrono::steady_clock::now();
            const bool ok8 = cuda::fa2_decode(q.data(), nullptr, nullptr,
                K8.data(), V8.data(), (int)krb, masked ? mk.data() : nullptr,
                T, n_kv, (int)Hq, (int)Hkv, (int)Dh, pos_start, kqsc,
                ns, g8.data(), r8);
            const auto e1 = std::chrono::steady_clock::now();
            if (!ok8) { err = "spike fa2: Q8 decode failed"; return false; }
            const double e8 = std::chrono::duration<double, std::milli>(e1 - e0).count();
            double qw = 0.0;
            for (size_t i = 0; i < g8.size(); ++i)
                qw = std::max(qw, fabs((double)g8[i] - (double)got[i]));
            LOGI("spike fa2 decode Q8: nsplit=%d %.3f ms (up %.3f kern %.3f m+d %.3f) "
                "| vs fp32 max|diff|=%.6g | vs CPU %.2fx",
                ns, e8, r8[0], r8[1], r8[2], qw, cms / (e8 > 0 ? e8 : 1));
        }
        return true;
    }


    bool spike_qsa_score_report(const ModelSpec& m, int n_vis, int np,
        std::string& err) {
        const uint32_t IH = (uint32_t)m.hp.idx_heads;
        const uint32_t ID = (uint32_t)m.hp.idx_head_dim;
        if (IH < 1 || ID < 1) { err = "spike qsa: no indexer geometry"; return false; }
        if (n_vis < 1 || np < 1 || np > n_vis) { err = "spike qsa: need 1 <= np <= n_vis"; return false; }
        // Same scale expression as score_pick, computed here so host and device
        // use the identical value.
        const float scale = 1.0f / std::sqrt((float)ID);
        std::vector<float> q((size_t)IH * ID), pooled((size_t)n_vis * ID);
        auto rnd = [](size_t i, uint32_t s) {
            return (float)((int)((i * 2654435761u + s) % 2003u) - 1001) * 0.001f;
            };
        for (size_t i = 0; i < q.size(); ++i) q[i] = rnd(i, 5u);
        for (size_t i = 0; i < pooled.size(); ++i) pooled[i] = rnd(i, 17u);

        std::vector<float> sg((size_t)n_vis, 0.f);
        double rep[4] = { 0,0,0,0 };
        LOGI("spike qsa: n_vis=%d np=%d IH=%u ID=%u", n_vis, np, IH, ID);
        if (!cuda::spike_qsa_score(q.data(), pooled.data(), (int64_t)n_vis,
            IH, ID, scale, sg.data(), rep)) {
            err = "spike qsa: kernel failed"; return false;
        }
        LOGI("spike qsa: upload=%.3f kernel=%.3f d2h=%.3f | total=%.3f ms",
            rep[0], rep[1], rep[2], rep[3]);

        // Sort the GPU scores with score_pick's EXACT comparator (total order:
        // score desc, index asc). Same scores in => same selection out.
        const auto c0 = std::chrono::steady_clock::now();
        std::vector<uint32_t> idx((size_t)n_vis);
        for (int i = 0; i < n_vis; ++i) idx[(size_t)i] = (uint32_t)i;
        std::partial_sort(idx.begin(), idx.begin() + np, idx.end(),
            [&](uint32_t a, uint32_t b) {
                const float sa = sg[(size_t)a], sb = sg[(size_t)b];
                if (sa != sb) return sa > sb;
                return a < b;
            });
        const double gsort = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - c0).count();

        // CPU reference: the real score_pick, unchanged.
        const auto r0 = std::chrono::steady_clock::now();
        qsa::ScoreScratch sc;
        std::vector<uint32_t> pr((size_t)np, 0xffffffffu);
        qsa::score_pick(q.data(), pooled.data(), (int64_t)n_vis, IH, ID,
            (uint32_t)np, pr.data(), sc);
        const double cms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - r0).count();

        double worst = 0.0; int ndiff = 0, firstbad = -1;
        for (int p = 0; p < n_vis; ++p)
            worst = std::max(worst, (double)fabsf(sg[(size_t)p] - sc.s[(size_t)p]));
        for (int i = 0; i < np; ++i)
            if (idx[(size_t)i] != pr[(size_t)i]) {
                ++ndiff;
                if (firstbad < 0) firstbad = i;
            }
        LOGI("spike qsa: CPU score_pick %.3f ms | GPU %.3f + sort %.3f = %.3f ms "
            "| speedup %.2fx", cms, rep[3], gsort, rep[3] + gsort,
            cms / ((rep[3] + gsort) > 0 ? (rep[3] + gsort) : 1));
        LOGI("spike qsa: score max|diff|=%.6g | pick differing=%d/%d%s",
            worst, ndiff, np,
            firstbad >= 0 ? " (FIRST MISMATCH)" : "");
        if (ndiff == 0) LOGI("spike qsa: SELECTION IDENTICAL");
        cuda::qsa_score_free();
        return true;
    }

    bool spike_qsa_score_T_report(const ModelSpec& m, int T, int n_vis, int np,
        std::string& err) {
        const uint32_t IH = (uint32_t)m.hp.idx_heads;
        const uint32_t ID = (uint32_t)m.hp.idx_head_dim;
        if (IH < 1 || ID < 1) { err = "spike qsaT: no indexer geometry"; return false; }
        if (T < 1 || n_vis < 1 || np < 1 || np > n_vis) {
            err = "spike qsaT: need T>=1 and 1 <= np <= n_vis"; return false;
        }
        const float scale = 1.0f / std::sqrt((float)ID);
        std::vector<float> q((size_t)T * IH * ID), pooled((size_t)n_vis * ID);
        auto rnd = [](size_t i, uint32_t s) {
            return (float)((int)((i * 2654435761u + s) % 2003u) - 1001) * 0.001f;
            };
        for (size_t i = 0; i < q.size(); ++i) q[i] = rnd(i, 5u);
        for (size_t i = 0; i < pooled.size(); ++i) pooled[i] = rnd(i, 17u);
        std::vector<float> sg((size_t)T * (size_t)n_vis, 0.f);
        double rep[4] = { 0,0,0,0 };
        LOGI("spike qsaT: T=%d n_vis=%d np=%d IH=%u ID=%u", T, n_vis, np, IH, ID);
        if (!cuda::spike_qsa_score_T(q.data(), pooled.data(), T, (int64_t)n_vis,
            IH, ID, scale, sg.data(), rep)) {
            err = "spike qsaT: kernel failed"; return false;
        }
        LOGI("spike qsaT: upload=%.3f kernel=%.3f d2h=%.3f | gpu_total=%.3f ms",
            rep[0], rep[1], rep[2], rep[3]);

        // T sorts on CPU, score_pick's exact comparator. Serial here so the
        // sort cost is visible on its own.
        const auto s0 = std::chrono::steady_clock::now();
        std::vector<uint32_t> pg((size_t)T * np, 0xffffffffu);
        std::vector<uint32_t> idx((size_t)n_vis);
        for (int t = 0; t < T; ++t) {
            const float* sr = sg.data() + (size_t)t * n_vis;
            for (int i = 0; i < n_vis; ++i) idx[(size_t)i] = (uint32_t)i;
            std::partial_sort(idx.begin(), idx.begin() + np, idx.end(),
                [&](uint32_t a, uint32_t b) {
                    const float sa = sr[(size_t)a], sb = sr[(size_t)b];
                    if (sa != sb) return sa > sb;
                    return a < b;
                });
            for (int i = 0; i < np; ++i) pg[(size_t)t * np + i] = idx[(size_t)i];
        }
        const double sms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - s0).count();

        // Reference: T real score_pick calls, exactly what the forward path does.
        const auto r0 = std::chrono::steady_clock::now();
        qsa::ScoreScratch sc;
        std::vector<uint32_t> pr((size_t)np, 0xffffffffu);
        double worst = 0.0; int ndiff = 0;
        for (int t = 0; t < T; ++t) {
            qsa::score_pick(q.data() + (size_t)t * IH * ID, pooled.data(),
                (int64_t)n_vis, IH, ID, (uint32_t)np, pr.data(), sc);
            for (int p = 0; p < n_vis; ++p)
                worst = std::max(worst,
                    (double)fabsf(sg[(size_t)t * n_vis + p] - sc.s[(size_t)p]));
            for (int i = 0; i < np; ++i)
                if (pg[(size_t)t * np + i] != pr[(size_t)i]) ++ndiff;
        }
        const double cms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - r0).count();
        const double gtot = rep[3] + sms;
        LOGI("spike qsaT: CPU %d score_pick = %.3f ms | GPU %.3f + sort %.3f = %.3f ms "
            "| speedup %.2fx | per-token CPU %.4f GPU %.4f ms",
            T, cms, rep[3], sms, gtot, cms / (gtot > 0 ? gtot : 1),
            cms / T, gtot / T);
        LOGI("spike qsaT: score max|diff|=%.6g | pick differing=%d/%d",
            worst, ndiff, T * np);
        if (ndiff == 0 && worst == 0.0) LOGI("spike qsaT: SELECTION IDENTICAL, SCORES EXACT");
        cuda::qsa_score_free();
        return true;
    }

    // ple_rows is defined LATER in this file. Static forward declaration so
    // the probe can build the real n-gram trace without moving anything.
    static void ple_rows(const ModelSpec& m, const std::vector<int32_t>& tok,
        int64_t start, int64_t count, std::vector<int32_t>& rows);

    bool ple_lru_probe_report(const ModelSpec& m, double gib, int64_t count,
        const char* tokpath, std::string& err) {
        std::vector<int32_t> tok;
        bool real = false;
        if (tokpath && tokpath[0]) {
            FILE* f = fopen(tokpath, "rb");
            if (f) {
                int v;
                while (fscanf(f, "%d", &v) == 1) tok.push_back((int32_t)v);
                fclose(f);
                real = !tok.empty();
            }
        }
        if (!real) {
            const int64_t n = std::min<int64_t>(count, 65536);
            tok.resize((size_t)n);
            for (int64_t i = 0; i < n; ++i) tok[(size_t)i] = (int32_t)(i % 200000);
        }
        if (count > 0 && (int64_t)tok.size() > count) tok.resize((size_t)count);
        LOGI("ple lru: tokens %zu (%s)", tok.size(),
            real ? "REAL ids file" : "SYNTHETIC counter -- adversarial for n-grams");
        std::vector<int32_t> rows;
        ple_rows(m, tok, 0, (int64_t)tok.size(), rows);
        return ple_lru_probe(m, rows, gib, err);
    }

    bool ple_io_probe_report(const ModelSpec& m, int qd, int64_t count,
        std::string& err) {
        const ModelSpec::Tensor* pt = m.find("per_layer_token_embd.weight");
        if (!pt) { err = "ple probe: table missing"; return false; }
        const int64_t n = std::min<int64_t>(count, 65536);
        std::vector<int32_t> tok((size_t)n);
        for (int64_t i = 0; i < n; ++i) tok[(size_t)i] = (int32_t)(i % 200000);
        std::vector<int32_t> rows;
        ple_rows(m, tok, 0, n, rows);
        return ple_io_probe(m, rows, qd, err);
    }

    // ---- P6c elastic lending: REMOVED 2026-12-12 --------------------------
    // It cudaFree'd the expert slab mid-prefill and re-created it afterwards.
    // After cudaHostRegister maps 44 GiB, WDDM has no budget for a post-pin
    // cudaMalloc, so the re-create died: MEASURED 3416 tokens, "moe grp: pool
    // 346556160 B failed", vramFree 0.00, 132 s single-core fallback.
    //
    // Strata never frees a device buffer. Its rules (tests/program/
    // stage_reserve_test.cpp, tests/prefill/loan_rules_test.cpp) are:
    //   1. book EVERY later consumer in the reserve up front -- prompt
    //      buffers, pipeline windows, even the drafter's 1000 MiB -- then
    //      size the cache from fb - reserve;
    //   2. one grow-only workspace, reused when big enough (reuse_ok),
    //      grown at most once (next_tail). Never shrunk, never freed.
    // gpu_reserve_all() implements (1); gl_pool and rd_buf already
    // implement (2). Swapping is now CONTENTS (evict/admit inside the
    // slab), not the allocation itself.

    // ================================================================== activations
    // FNX_ACT_PINNED=1 page-locks activation buffers so cudaMemcpyAsync H2D/D2H are
    // truly async. A pageable D2H returns only after the copy completes, so every
    // GEMV pays a WDDM fence poll: 641 calls x ~27 us = the 17.7 ms d2h we measure.
    // Registering the caller's buffer removes the per-copy poll; only the stream
    // sync waits. DEFAULT OFF -- the 32-id gate must pass before this is trusted.
    // Ranges are never unregistered: heap blocks can share a page, and unpinning
    // one would unpin its neighbour. A 64 MB cap bounds the accumulation.
    static bool act_pinned_wanted() {
        static int v = -1;
        // DEFAULT OFF 2026-11-26. Bisect A/B/C/D: pinning ON corrupts generation
        // from the SECOND forward_run call onward (greedy step 1 -> 'OUS'/'OME',
        // tf 1/16). OFF is correct in all four arms. Cause: heap-owned ranges are
        // registered and never unregistered; Act growth reallocates and frees the
        // old block while its registration persists; the heap reuses it (S_local
        // is 3.1 MB x 36 layers per cacheless call); and AlreadyRegistered is
        // treated as success, which it is not. The -1.3 ms was measured only in
        // fnx_infer (ctx ON, T=1, stable sizes) where the hazard does not fire.
        // Rebuild as a dedicated pinned scratch arena, or restrict to T==1, before
        // this is ever defaulted on again.
        if (v < 0) { const char* e = getenv("FNX_ACT_PINNED"); v = (e && e[0] == '1') ? 1 : 0; }
        return v != 0;
    }
    static void act_pin(const float* p, size_t n) {
        if (!act_pinned_wanted() || !p || !n) return;
        static std::unordered_set<const void*> seen;
        static size_t bytes = 0;
        if (!seen.insert(p).second) return;          // already registered, no driver call
        if (bytes > 64ull * 1024 * 1024) { seen.erase(p); return; }
        cudaError_t e = cudaHostRegister((void*)p, n * sizeof(float), cudaHostRegisterDefault);
        if (e == cudaSuccess || e == cudaErrorHostMemoryAlreadyRegistered)
            bytes += n * sizeof(float);
        else { cudaGetLastError(); seen.erase(p); }
    }
    struct Act {
        int64_t T = 0, D = 0;
        std::vector<float> v;
        void alloc(int64_t t, int64_t d) {
            SubNs _a(P_ALLOC);
            T = t; D = d; v.assign((size_t)t * d, 0.0f); act_pin(v.data(), v.size());
        }
        // Grow-only, NOT zeroed. Only for buffers where every element read was
        // written first in this pass (MoE part/hb). accumulators must use alloc().
        void alloc_nz(int64_t t, int64_t d) {
            SubNs _a(P_ALLOC);
            T = t; D = d;
            const size_t n = (size_t)t * d;
            if (v.size() < n) v.resize(n);
            act_pin(v.data(), v.size());
        }
        float* at(int64_t t) { return v.data() + (size_t)t * D; }
        const float* at(int64_t t) const { return v.data() + (size_t)t * D; }
    };

    // ================================================================== HC
    struct HcW {
        const std::vector<float>* norm = nullptr;
        bool have_inject = false;
    };
    static bool hc_load(const ModelSpec& m, const std::string& pfx, HcW& W, bool inj,
        std::string& err) {
        W.norm = cached_vec(m, pfx + "_norm.weight", err);
        if (!W.norm) return false;
        W.have_inject = inj;
        return true;
    }
    // Every native_hc_mix/_T call admits pfx+"_norm" into hd_norm_dev on
    // first use (a device cudaMalloc + pageable H2D mid-decode). Keys here
    // must match the pfx.c_str() the mix call sites pass, exactly.
    static bool hc_norm_prearm(const ModelSpec& m, int& ok, int& fail) {
        ok = 0; fail = 0;
        std::string lerr;
        for (uint32_t L = 0; L < m.hp.n_layers; ++L) {
            const char* sfxs[2] = { "hc_attn", "hc_ffn" };
            for (const char* sfx : sfxs) {
                const std::string pfx = L_name(L, sfx);
                HcW w;
                if (!hc_load(m, pfx, w, false, lerr) || !w.norm) { ++fail; continue; }
                if (cuda::hc_norm_admit(pfx.c_str(), w.norm->data(),
                    (int64_t)w.norm->size())) ++ok;
                else ++fail;
            }
        }
        {
            const std::string pfx = "output_hc";
            HcW w;
            if (hc_load(m, pfx, w, false, lerr) && w.norm &&
                cuda::hc_norm_admit(pfx.c_str(), w.norm->data(),
                    (int64_t)w.norm->size())) ++ok;
            else ++fail;
        }
        return fail == 0;
    }

    // VERIFIED 2026-11-25 vs the matched 53-token Strata capture. gpt-j
    // interleaved beats neox split-half on six metrics: greedy 8/8 vs divergence
    // at step 2; tf 15/16 vs 14/16; tf RMS 0.159 vs 0.209; tf KL 0.0142 vs
    // 0.0215; top-20 RMS 0.8197 vs 0.8697; fit a 0.9882 vs 0.9596.
    // Partial-rotary scope unchanged: both pairings stay inside [0, rope_dims).
    // Independent of g_ref so the recorded sweep baselines stay valid.
    static bool rope_gptj_wanted() {
        static int v = -1;
        // DEFAULT NEOX 2026-11-26. ours(neox) reproduces the stock llama.cpp
        // release's greedy 16/16 EXACTLY; ours(gpt-j) matches Strata only
        // through position 9. The earlier flip to gpt-j came from inferring
        // IMROPE=interleaved from Strata's FORK source, which the user warned
        // may differ from the release. The 0.8697->0.8197 "gain" vs Strata was
        // movement toward a different engine's numerics, not toward correctness.
        if (v < 0) { const char* e = getenv("FNX_ROPE_GPTJ"); v = (e && e[0] == '1') ? 1 : 0; }
        return v != 0;
    }

    // FNX_HC_FUSED=1 collapses down+inject+silu+up into one round trip.
    // NOT bit-exact: device expf != MSVC expf (<=2 ulp on lo). Gate on the ids.
    static bool hc_fused_wanted() {
        static int v = -1;
        // MEASURED 2026-11-25: 8160/8160 calls fused, dense -1.30, SUM -1.39,
        // 32/32 ids identical. Device expf != MSVC expf, so NOT bit-exact.
        if (v < 0) { const char* e = getenv("FNX_HC_FUSED"); v = (e && e[0] == '0') ? 0 : 1; }
        return v != 0;
    }
    static bool gemv_gpu_hc_fused(const ModelSpec& m, const std::string& pfx,
        const float* xn, float* lo, float* inj, float* gate,
        int64_t lr, int64_t W, int64_t hc, float inv_hc, std::string& err) {
        NativeEntry a, b, c;
        if (!native_resolve(m, pfx + "_down.weight", a)) return false;
        if (!native_resolve(m, pfx + "_inject.weight", b)) return false;
        if (!native_resolve(m, pfx + "_up.weight", c)) return false;
        // P3e: Q8_0 (kind=5) IS supported by the fused path. launch_kind has
        // case 5 -> gemv_q8_0_kernel, and nat_kind_cols_ok accepts kind 5 when
        // cols % 32 == 0 (W=10240 and lr=320 both qualify). The earlier guard
        // that forced an unfused fallback was based on a false assumption and
        // has been removed. Data is quantized to Q8_0 in native_resolve BEFORE
        // this call, so the kernel reads correctly-formatted bytes.
        ScopedNs _t(g_ns_dense);   // same bucket as gemv_gpu / gemv_gpu_group
        return cuda::native_hc_fused(a.slot, a.kind, b.slot, b.kind, c.slot, c.kind,
            xn, lo, inj, gate, lr, W, hc, inv_hc);
    }

    // P5a: whole HC mix on device behind ONE graph launch. Default OFF -- the
    // sign is not established. Measured launch cost is 7.9 us (launch=4.69 ms over
    // ~594 launches/step) while hc_norm is 8.2 us/call and hc_comb 5.2 us/call, so
    // separate launches would be a wash; only the captured chain can win. It also
    // keeps xn and gate on device, returning 10 KB instead of 42 KB per call.
    // FNX_HC_DEV=1 enables. FNX_HC_DEV_GRAPH=0 runs the chain un-captured, which
    // isolates the launch-cost question in the same build.
    static bool hc_dev_wanted() {
        static int v = -1;
        // DEFAULT ON 2026-11-29. Three-arm A/B, one session: off 83.3 ms mean,
        // graph 65.8, direct 112.4 raw / 65.3 with three external stalls removed.
        // Graph and direct tie on wall (launch -2.9 ms, sync +3.1 ms -- conserved),
        // but graph is the right shape for P10a's whole-step capture. The win is
        // eliminating 97 host-side interludes/token that let the pool park, not the
        // 1.5 ms of moved arithmetic. FNX_HC_DEV=0 restores the host path.
        if (v < 0) { const char* e = getenv("FNX_HC_DEV"); v = (e && e[0] == '0') ? 0 : 1; }
        return v != 0;
    }
    static bool hc_dev_graph_wanted() {
        static int v = -1;
        if (v < 0) { const char* e = getenv("FNX_HC_DEV_GRAPH"); v = (e && e[0] == '0') ? 0 : 1; }
        return v != 0;
    }
    static void hc_mix(const HcW& W, const std::string& pfx, const ModelSpec& m,
        const float* x, float* out, float* inject_out,
        int64_t E, int64_t hc, float eps,
        std::vector<float>& xn, std::vector<float>& lo, std::vector<float>& gate,
        std::string& err, bool chain = false, bool* chain_out = nullptr) {
        const float inv_hc = 1.0f / (float)hc;
        // P5a: try the fully device-side chain first. On success `out` and
        // `inject_out` are already final and we return before any host norm/comb.
        // On any refusal we fall through to the unchanged host path.
        // P11-D D2: `chain` additionally attaches the graph to the permanent
        // device residual (`x` aliases res). On refusal the device chain is
        // authoritative, so the host mirror is refreshed before the host path.
        if (hc_dev_wanted() && !g_ref.on && inject_out && W.have_inject) {
            NativeEntry a, b, c;
            if (native_resolve(m, pfx + "_down.weight", a) &&
                native_resolve(m, pfx + "_inject.weight", b) &&
                native_resolve(m, pfx + "_up.weight", c)) {
                bool ok;
                {
                    ScopedNs _t(g_ns_dense);
                    ok = chain
                        ? cuda::native_hc_mix_dev(a.slot, a.kind, b.slot, b.kind, c.slot, c.kind,
                            pfx.c_str(), W.norm->data(),
                            x, out, inject_out,
                            (int64_t)lo.size(), (int64_t)gate.size(), E, hc,
                            eps, inv_hc, hc_dev_graph_wanted())
                        : cuda::native_hc_mix(a.slot, a.kind, b.slot, b.kind, c.slot, c.kind,
                            pfx.c_str(), W.norm->data(),
                            x, out, inject_out,
                            (int64_t)lo.size(), (int64_t)gate.size(), E, hc,
                            eps, inv_hc, hc_dev_graph_wanted());
                }
                if (ok) { if (chain_out) *chain_out = true; g_native_ok_count.fetch_add(3); return; }
            }
            if (chain && cuda::rc_chain_ok())
                cuda::rc_res_download(const_cast<float*>(x), (int64_t)gate.size());
        }
        {
            SubNs _t(P_HC_NORM);
            for (int64_t h = 0; h < hc; ++h) {
                const float* xs = x + h * E;
                float* ys = xn.data() + h * E;
                rms_norm(xs, ys, E, eps);
                const float* g = W.norm->data() + h * E;
                for (int64_t i = 0; i < E; ++i) ys[i] *= g[i];
            }
        }
        bool fused = false;
        if (hc_fused_wanted() && !g_ref.on && inject_out && W.have_inject) {
            fused = gemv_gpu_hc_fused(m, pfx, xn.data(), lo.data(), inject_out,
                gate.data(), (int64_t)lo.size(), (int64_t)gate.size(),
                hc, inv_hc, err);
        }
        if (!fused) {
            if (g_ref.on && g_ref.hc_inj == 1 && inject_out && W.have_inject) {
                gemv_gpu(m, pfx + "_down.weight", xn.data(), lo.data(), err);
                gemv_gpu(m, pfx + "_inject.weight", x, inject_out, err);
            }
            else if (inject_out && W.have_inject) {
                const std::string hn[2] = { pfx + "_down.weight", pfx + "_inject.weight" };
                float* hy[2] = { lo.data(), inject_out };
                gemv_gpu_group(m, hn, 2, xn.data(), hy, err);
            }
            else {
                gemv_gpu(m, pfx + "_down.weight", xn.data(), lo.data(), err);
            }
            if (!g_ref.on || g_ref.hc_low == 0) {
                for (int64_t i = 0; i < (int64_t)lo.size(); ++i) lo[i] = silu(lo[i] * inv_hc);
            }
            else {
                const double s = 1.0 / (double)hc;
                for (int64_t i = 0; i < (int64_t)lo.size(); ++i) {
                    const double d = (double)lo[i];
                    const double sl = d / (1.0 + exp(-d));
                    lo[i] = (float)(g_ref.hc_low == 1 ? sl * s : sl);
                }
            }
            gemv_gpu(m, pfx + "_up.weight", lo.data(), gate.data(), err);
        }
        {
            SubNs _t(P_HC_COMB);
            std::fill(out, out + E, 0.0f);
            if (g_ref.on && g_ref.hc_src == 1) {
                const double s = 1.0 / (double)hc;
                for (int64_t i = 0; i < E; ++i) {
                    double a = 0.0;
                    for (int64_t h = 0; h < hc; ++h) {
                        const double gv = (double)gate[(size_t)h * E + i];
                        a += (double)x[(size_t)h * E + i] * (1.0 / (1.0 + exp(-gv)));
                    }
                    out[i] = (float)(a * s);
                }
            }
            else if (g_ref.on && g_ref.hc_rd == 2) {
                const double s = 1.0 / (double)hc;
                for (int64_t i = 0; i < E; ++i) {
                    double mx = 0.0, mg = 0.0;
                    for (int64_t h = 0; h < hc; ++h) {
                        mx += (double)xn[(size_t)h * E + i];
                        mg += 1.0 / (1.0 + exp(-(double)gate[(size_t)h * E + i]));
                    }
                    out[i] = (float)((mx * s) * (mg * s));
                }
            }
            else {
                const bool fs = fast_sig() && !g_ref.on;
            for (int64_t h = 0; h < hc; ++h) {
                const float* xs = xn.data() + h * E;
                const float* gs = gate.data() + h * E;
                int64_t i = 0;
                if (fs) {
                    for (; i + 8 <= E; i += 8) {
                        const __m256 s = sig_ps256(_mm256_loadu_ps(gs + i));
                        const __m256 o = _mm256_loadu_ps(out + i);
                        _mm256_storeu_ps(out + i,
                            _mm256_add_ps(o, _mm256_mul_ps(_mm256_loadu_ps(xs + i), s)));
                    }
                }
                for (; i < E; ++i) out[i] += xs[i] * sig(gs[i]);
            }
            if (!g_ref.on || g_ref.hc_rd == 0) {
                const __m256 vh = _mm256_set1_ps(inv_hc);
                int64_t i = 0;
                for (; i + 8 <= E; i += 8)
                    _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(out + i), vh));
                for (; i < E; ++i) out[i] *= inv_hc;
            }
            }
        }
        // inject was computed above, batched with down (shared xn).
    }

    // P5b: T-batched HC mix. MEASURED motivation: 327,936 graph replays x
    // 45.00 us = 14.76 s, 88% of the dense launch term; cudaGraphUpload was
    // neutral and CUDA 13.4 already has constant-time launch, so the count is
    // the only lever. Falls back to the per-token loop on any refusal.

    // ---- P11-H B2: window (verify-width) decode support -----------------
    // A window call runs the whole decode step for T rows (2/4/8) inside
    // the graph walk. g_vwWin mirrors the active width (0 = none): the
    // walk branches on it at every device stage. The window walk never
    // mutates persistent state: GDN state/conv history advance only
    // through the commit graph (native_gdn_commit_w reads the accepted
    // count from the mapped g_rdev_pin() int); KV/indexer/PLE rows are
    // written at positions ahead of the current one and self-heal when
    // the real run reaches them. Width graph families: g_sgW (below).
    static int g_vwWin = 0;
    static int vw_idx(int T) { return T == 2 ? 0 : T == 4 ? 1 : T == 8 ? 2 : -1; }
    static bool vw_active() { return g_vwWin >= 2 && g_vwWin <= 8; }
    static bool vw_active_width(int w) { return w >= 2 && w <= 8; }
    static void hc_mix_T(const HcW& W, const std::string& pfx, const ModelSpec& m,
        Act& res, Act& cur, Act& inj, int64_t T,
        int64_t E, int64_t hc, float eps,
        std::vector<float>& xn, std::vector<float>& lo, std::vector<float>& gate,
        std::string& err, bool chain = false, bool* chain_out = nullptr) {
        const float inv_hc = 1.0f / (float)hc;
        // P11-D D2: T=1 chain decode takes the single-token device path; the
        // T-batched paths never see chain (resdev is T==1 only).
        if (chain && T == 1) {
            hc_mix(W, pfx, m, res.at(0), cur.at(0), inj.at(0), E, hc, eps,
                xn, lo, gate, err, true, chain_out);
            return;
        }
        // P11-H: window rows run the SAME device chain mix per row
        // (rowoff = row index into the staged rc rows). All rows or none:
        // the walk refuses on any refusal (device-graph-only discipline).
        if (chain && T >= 2 && T <= 8 && vw_active() && g_vwWin == (int)T &&
            hc_dev_wanted() && !g_ref.on && W.have_inject && cuda::rc_chain_ok()) {
            NativeEntry a, b, c;
            bool all = false;
            if (native_resolve(m, pfx + "_down.weight", a) &&
                native_resolve(m, pfx + "_inject.weight", b) &&
                native_resolve(m, pfx + "_up.weight", c)) {
                all = true;
                for (int64_t t = 0; t < T && all; ++t) {
                    bool ok;
                    {
                        ScopedNs _t(g_ns_dense);
                        ok = cuda::native_hc_mix_dev(a.slot, a.kind, b.slot, b.kind,
                            c.slot, c.kind, pfx.c_str(), W.norm->data(),
                            nullptr, nullptr, nullptr,
                            (int64_t)lo.size(), (int64_t)gate.size(), E, hc,
                            eps, inv_hc, hc_dev_graph_wanted(), (int)t);
                    }
                    if (ok) g_native_ok_count.fetch_add(3);
                    else { cudaGetLastError(); all = false; }
                }
                if (all) { if (chain_out) *chain_out = true; return; }
            }
        }
        static const bool want = [] {
            const char* e = getenv("FNX_HC_T");
            return !(e && e[0] == '0');
            }();
        // P11-A: HC mix through the dense TC path at T>1. This is the host
        // fallback below with the three projections moved to dequant->FP16 +
        // cuBLAS groups: down/inject share cols (hc*E), up reads the silu'd
        // low-rank activation. norm, silu and the combine arithmetic stay
        // host-side and per-token, identical to the fallback.
        // FNX_GEMM_T_HC=0 keeps the SIMT device chain (native_hc_mix_T).
        static const bool hc_tc = [] {
            const char* e = getenv("FNX_GEMM_T_HC");
            return !(e && e[0] == '0');
            }();
        if (hc_tc && want && T > 1 && !g_ref.on && W.have_inject) {
            NativeEntry da, ib, uc;
            const int64_t WC = E * hc;
            const int64_t lr = (int64_t)lo.size();
            if (native_resolve(m, pfx + "_down.weight", da) &&
                native_resolve(m, pfx + "_inject.weight", ib) &&
                native_resolve(m, pfx + "_up.weight", uc)) {
                static Act xnT, loT, gateT;
                xnT.alloc_nz(T, WC); loT.alloc_nz(T, lr); gateT.alloc_nz(T, WC);
                {
                    SubNs _t(P_HC_NORM);
                    for (int64_t t = 0; t < T; ++t) {
                        float* ys = xnT.at(t);
                        for (int64_t h = 0; h < hc; ++h) {
                            rms_norm(res.at(t) + h * E, ys + h * E, E, eps);
                            const float* g = W.norm->data() + h * E;
                            for (int64_t i = 0; i < E; ++i) ys[h * E + i] *= g[i];
                        }
                    }
                }
                {
                    // down and inject BOTH read the normalized xn - matching all
                    // three existing HC paths (host default, native_hc_fused,
                    // native_hc_mix_T's ki stage reads the normalized copy).
                    const std::string hn[2] = { pfx + "_down.weight", pfx + "_inject.weight" };
                    float* hy[2] = { loT.at(0), inj.at(0) };
                    const int64_t hstr[2] = { lr, hc };
                    gemv_gpu_group_t(m, hn, 2, xnT.at(0), WC, hy, hstr, (int)T, err);
                }
                for (int64_t t = 0; t < T; ++t) {
                    float* lp = loT.at(t);
                    for (int64_t i = 0; i < lr; ++i) lp[i] = silu(lp[i] * inv_hc);
                }
                {
                    const std::string un = pfx + "_up.weight";
                    float* uys[1] = { gateT.at(0) };
                    const int64_t ustr[1] = { WC };
                    gemv_gpu_group_t(m, &un, 1, loT.at(0), lr, uys, ustr, (int)T, err);
                }
                {
                    SubNs _t(P_HC_COMB);
                    const bool fs = fast_sig();
                    for (int64_t t = 0; t < T; ++t) {
                        float* out = cur.at(t);
                        const float* xn = xnT.at(t);
                        const float* gs = gateT.at(t);
                        std::fill(out, out + E, 0.0f);
                        for (int64_t h = 0; h < hc; ++h) {
                            const float* xs = xn + h * E;
                            const float* gg = gs + h * E;
                            int64_t i = 0;
                            if (fs) {
                                for (; i + 8 <= E; i += 8) {
                                    const __m256 s = sig_ps256(_mm256_loadu_ps(gg + i));
                                    const __m256 o = _mm256_loadu_ps(out + i);
                                    _mm256_storeu_ps(out + i,
                                        _mm256_add_ps(o, _mm256_mul_ps(_mm256_loadu_ps(xs + i), s)));
                                }
                            }
                            for (; i < E; ++i) out[i] += xs[i] * sig(gg[i]);
                        }
                        const __m256 vh = _mm256_set1_ps(inv_hc);
                        int64_t i = 0;
                        for (; i + 8 <= E; i += 8)
                            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(out + i), vh));
                        for (; i < E; ++i) out[i] *= inv_hc;
                    }
                }
                return;
            }
        }
        if (want && T > 1 && hc_dev_wanted() && !g_ref.on && W.have_inject) {
            NativeEntry a, b, c;
            if (native_resolve(m, pfx + "_down.weight", a) &&
                native_resolve(m, pfx + "_inject.weight", b) &&
                native_resolve(m, pfx + "_up.weight", c)) {
                bool ok;
                {
                    ScopedNs _t(g_ns_dense);
                    ok = cuda::native_hc_mix_T(a.slot, a.kind, b.slot, b.kind,
                        c.slot, c.kind, pfx.c_str(), W.norm->data(),
                        res.at(0), cur.at(0), inj.at(0),
                        (int64_t)lo.size(), (int64_t)gate.size(), E, hc,
                        eps, inv_hc, (int)T);
                }
                if (ok) {
                    g_native_ok_count.fetch_add(3 * T);
                    // One-shot parity: recompute via the per-token path into
                    // scratch and memcmp. FNX_HC_T_CHECK=1 only -- it doubles
                    // this call's cost, so it is a diagnostic, not a default.
                    static bool checked = false;
                    if (!checked && getenv("FNX_HC_T_CHECK")) {
                        checked = true;
                        const int64_t Wr = (int64_t)gate.size();
                        static Act co, io;
                        co.alloc_nz(T, E); io.alloc_nz(T, hc);
                        for (int64_t t = 0; t < T; ++t)
                            std::copy(cur.at(t), cur.at(t) + E, co.at(t));
                        std::copy(inj.at(0), inj.at(0) + T * hc, io.at(0));
                        for (int64_t t = 0; t < T; ++t)
                            hc_mix(W, pfx, m, res.at(t), co.at(t), io.at(t),
                                E, hc, eps, xn, lo, gate, err);
                        const size_t nb = (size_t)T * E * 4, ni = (size_t)T * hc * 4;
                        const int bad_o = memcmp(cur.at(0), co.at(0), nb) != 0;
                        const int bad_i = memcmp(inj.at(0), io.at(0), ni) != 0;
                        LOGI("hc_T parity: out %s, inj %s (T=%lld E=%lld hc=%lld)",
                            bad_o ? "DIFFER" : "identical",
                            bad_i ? "DIFFER" : "identical",
                            (long long)T, (long long)E, (long long)hc);
                        // restore the T-path results; the check overwrote nothing
                        // in cur/inj, co/io are scratch.
                    }
                    return;
                }
            }
        }
        for (int64_t t = 0; t < T; ++t)
            hc_mix(W, pfx, m, res.at(t), cur.at(t), inj.at(t), E, hc, eps, xn, lo, gate, err);
    }

    static void hc_combine(float* res, const float* blk, const float* inj, int64_t E, int64_t hc) {
        SubNs _t(P_HC_INJ);
        for (int64_t h = 0; h < hc; ++h) {
            float w;
            if (!g_ref.on || g_ref.hc_wr == 0) {
                w = 2.0f * sig(inj[h] * (1.0f / (float)hc));
            }
            else {
                const double a = (double)inj[h];
                const double s = 1.0 / (double)hc;
                const double sg = 1.0 / (1.0 + exp(-a));
                const double sh = 1.0 / (1.0 + exp(-(a * s)));
                if (g_ref.hc_wr == 1)      w = (float)(2.0 * sg);
                else if (g_ref.hc_wr == 2) w = (float)sh;
                else                       w = (float)(2.0 * (a * s) * sh);
            }
            float* r = res + h * E;
            for (int64_t i = 0; i < E; ++i) r[i] += blk[i] * w;
        }
    }

    // ================================================================== PLE
    // P6a: QSA indexer. Required for correctness above 2051 cells -- below that,
    // top-k keeps every visible pool and dense attention IS the model, so the
    // mask is not even built and the score loop is unchanged.
    // FNX_QSA_IDX=0 disables (parity/A-B). FNX_IDX_F16=0 skips the two cache
    // roundings; default ON because llama_context_default_params sets
    // type_k=GGML_TYPE_F16 and the indexer cache forwards it unchanged.
    static bool qsa_idx_wanted() {
        static int v = -1;
        // DEFAULT ON 2026-11-30. tf KL 0.0116 @3416 vs band 0.022-0.058.
        // Sub-ceiling A/B: IDX=0 and IDX=1 give identical 32 ids, so the
        // eager pool path is inert below 2051. FNX_QSA_IDX=0 restores dense.
        if (v < 0) { const char* e = getenv("FNX_QSA_IDX"); v = (e && e[0] == '0') ? 0 : 1; }
        return v != 0;
    }
    static bool idx_f16_wanted() {
        static int v = -1;
        if (v < 0) { const char* e = getenv("FNX_IDX_F16"); v = (e && e[0] == '0') ? 0 : 1; }
        return v != 0;
    }
    // P11-D D10a-1: device pool mirror. ON by default; refuse = H2D arm.
    static bool qsa_pool_wanted() {
        static int v = -1;
        if (v < 0) { const char* e = getenv("FNX_QSA_POOL"); v = (e && e[0] == '0') ? 0 : 1; }
        return v != 0;
    }
    static void ple_rows(const ModelSpec& m, const std::vector<int32_t>& tok,
        int64_t start, int64_t count, std::vector<int32_t>& rows) {
        const auto& hp = m.hp;
        const int64_t ng = hp.ple_ngram, nh = hp.ple_n_heads, pg = hp.ple_heads_per_ngram;
        rows.resize((size_t)(count * nh));

        // Bounds-safe absolute lookup. `tok` MUST be the full history when
        // start > 0. Out-of-range degrades to EOS instead of reading garbage.
        auto at = [&](int64_t idx) -> int64_t {
            if (idx < 0 || (size_t)idx >= tok.size()) return (int64_t)hp.ple_eos;
            return (int64_t)tok[(size_t)idx];
            };

        for (int64_t t = 0; t < count; ++t) {
            const int64_t i = start + t;
            int64_t ctx[16];
            ctx[0] = at(i);
            bool cut = false;
            for (int64_t s = 1; s < ng && s < 16; ++s) {
                const int64_t prev = cut ? -1 : at(i - s);
                cut = cut || prev < 0 || prev == (int64_t)hp.ple_eos;
                ctx[s] = cut ? (int64_t)hp.ple_eos : prev;
            }
            for (int64_t n = 2; n <= ng; ++n) {
                uint64_t mixed = (uint64_t)ctx[0] * hp.ple_mult[0];
                for (int64_t j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * hp.ple_mult[j];
                const int64_t base = (n - 2) * pg;
                for (int64_t g = 0; g < pg; ++g) {
                    const int64_t h = base + g;
                    rows[(size_t)(t * nh + h)] =
                        (int32_t)(mixed % hp.ple_vocab[h] + hp.ple_offsets[h]);
                }
            }
        }
    }

    // P4d: overlap the GDN qkv/gate GPU group with the CPU alpha/beta fp64 dots.
    // Both read cur.at(t); outputs are disjoint (qkv/z vs al/be). Decode only (T==1):
    // one group in flight, and prefill's T group calls keep the blocking path.
    // FNX_GDN_OVERLAP=0 restores the strictly sequential order for A/B.
    static bool gdn_overlap_wanted() {
        static int v = -1;
        if (v < 0) { const char* e = getenv("FNX_GDN_OVERLAP"); v = (e && e[0] == '0') ? 0 : 1; }
        return v != 0;
    }

    // ================================================================== forward
    // ---------- P11-D D10b (C3b): whole-step decode graph ---------------------
    // v8 plan SS.2d D10b/D10.2/D10.6: one graph per (Decode,T=1) shape. The layer
    // loop is walked once under stream capture; every later decode token replays
    // it. P11-G: the graph carries the FULL token, MoE included - the walk records
    // the device-table expert GEMVs (src/cuda/moe_graph.cu); there is NO host
    // service loop and NO wait node. The reference engine's window design
    // (verify.cpp / ARCHITECTURE_ANALYSIS sec.7) with the CPU-pool tier
    // replaced by pinned-host reads inside the GEMVs.
    // Capture failure is STICKY (one retry at most, none here): the run falls
    // back to the eager arm and the reason is logged (v8 D10.6).
    struct SgState {
        cudaGraphExec_t exec = nullptr;
        bool tried = false, refused = false;
        size_t nodes = 0;
        long long replays = 0;
    };
    static SgState g_sgA, g_sgB;
    // P11-H: per-width verification-window graphs (T=2/4/8 -> slot 0/1/2;
    // [0]=segment A, [1]=segment B, same split as g_sgA/g_sgB).
    static SgState g_sgW[3][2];
    // Half-capture guard: a refused walk must leave NO graph behind.
    // Replaying segment A alone would park the service loop at a boundary
    // whose second half does not exist - the go flag nobody publishes
    // again = the 10:53 run-F hang. Destroy any partial exec, stay eager.
    static void step_graph_clear(SgState& sg) {
        if (sg.exec) { cudaGraphExecDestroy(sg.exec); sg.exec = nullptr; }
        sg.nodes = 0;
    }
    static bool step_graph_wanted() {
        static int v = -1;
        // P11-G: default ON (graph is correct first-try); =0 opts out.
        if (v < 0) { const char* e = getenv("FNX_GRAPH_DECODE"); v = (e && e[0] == '0') ? 0 : 1; }
        // P11-G: FNX_GRAPH_MOE=0 means the graph must not run AT ALL - the
        // token graph has no host-MoE path, so "graph without MoE" falls
        // back to the fully eager pipeline (named in the log, not a crash).
        if (v == 1 && !graph_moe_env_on()) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                LOGW("graph-step: FNX_GRAPH_MOE=0 -> whole-step graph disabled, eager pipeline");
            }
            return false;
        }
        return v == 1;
    }
    // FNX_RESDUMP=1 (diagnostic): append every decode token's per-layer
    // output residual to logs/resdump_eager.bin. Pairs with the graph
    // side's resdump_graph.bin (written by the FNX_MG_VERIFY report) to
    // diff eager vs graph execution layer-by-layer on the SAME token.
    // FNX_STAGE: which layer's GDN chain to fingerprint (default L0).
    static const int g_stgLayer = [] {
        const char* e = getenv("FNX_STAGE_LAYER"); return e ? atoi(e) : 0;
    }();
    static const int MG_ST_NSLOTS = 13;   // must match MG_ST_NSLOT in moe_graph.cu
    static void resdump_row(const float* row, int64_t n) {
        static const bool want = [] {
            const char* e = getenv("FNX_RESDUMP");
            return e && e[0] == '1';
        }();
        if (!want || n <= 0) return;
        static FILE* fd = nullptr;
        if (!fd) {
            fd = fopen("logs/resdump_eager.bin", "wb");
            if (!fd) return;
        }
        fwrite(row, 4, (size_t)n, fd);
    }
    static bool step_graph_capture(const std::function<bool()>& walk, SgState& sg, std::string& err) {
        if (!cuda::step_go_init() || !cuda::step_service_stream()) { err = "go/service stream init"; return false; }
        if (cudaStreamSynchronize(cuda::native_stream()) != cudaSuccess) {
            cudaGetLastError(); err = "pre-capture drain failed"; return false;
        }
        cudaGetLastError();   // clear any stale flag before capture
        cudaStream_t s = cuda::native_stream();
        if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            cudaGetLastError(); err = "BeginCapture failed"; return false;
        }
        cuda::step_capture_begin();
        const bool walk_ok = walk();
        cuda::step_capture_end();
        cudaGraph_t gr = nullptr;
        const cudaError_t ceEnd = cudaStreamEndCapture(s, &gr);
        if (!walk_ok || ceEnd != cudaSuccess || !gr) {
            if (gr) cudaGraphDestroy(gr);
            cudaGetLastError();
            err = walk_ok ? "capture invalidated (illegal op in walk)" : "walk aborted";
            return false;
        }
        size_t nn = 0;
        cudaGraphGetNodes(gr, nullptr, &nn);
        if (nn == 0) { cudaGraphDestroy(gr); err = "zero-node graph"; return false; }
        if (cudaGraphInstantiate(&sg.exec, gr, 0) != cudaSuccess) {
            cudaGraphDestroy(gr); cudaGetLastError(); sg.exec = nullptr;
            err = "instantiate failed"; return false;
        }
        cudaGraphDestroy(gr);
        // Upload once now (their graph.cpp discipline): first replay pays nothing.
        if (cudaGraphUpload(sg.exec, s) != cudaSuccess) {
            cudaGetLastError();
            cudaGraphExecDestroy(sg.exec); sg.exec = nullptr;
            err = "graph upload failed"; return false;
        }
        sg.nodes = nn;
        return true;
    }

    // ================================================================== forward
    bool forward_run(const ModelSpec& m, const std::vector<int32_t>& tokens,
        const FwdConfig& cfg, FwdOutput& out, std::string& err,
        InferContext* ctx) {


        // ---- core prefill chunking ------------------------------------------
        // One pass allocates res[T, hc*E] = T*10240*4 bytes: T=3416 is 140 MB,
        // T=262144 would be 10.7 GB. Splitting here bounds every per-pass scratch
        // to core_chunk rows, so a long prompt cannot OOM the activation arena.
        //
        // CACHED runs only. A cacheless call has no history: splitting it would
        // restart GDN/PLE state and re-position every chunk at 0. Partial-layer
        // and dump-layer runs stay single-pass (diagnostics must see one pass).
        //
        // FNX_CORE_CHUNK=0 disables. NOTE: with this ON, main.cpp's --chunk 0 is
        // no longer a single-pass control; use FNX_CORE_CHUNK=0 for that arm.
            {
                // ---- P11-B: startup-chosen plan ------------------------------
                // The rung was picked by gpu_reserve_all BEFORE the arena was
                // pinned, against the real workspaces -- no 270 KB/tok model,
                // no free-VRAM probe. The P6c probe read state before the
                // expert cache existed and re-chunked across recursive
                // entries (picked 2048, then 512s; MEASURED 2026-12-03).
                static int core_chunk_env = -1;
                if (core_chunk_env < 0) {
                    const char* e = getenv("FNX_CORE_CHUNK");
                    core_chunk_env = (e && *e) ? atoi(e) : -1;
                    if (core_chunk_env < 0 && e) core_chunk_env = 0;
                }
                int effective_chunk = core_chunk_env >= 0
                    ? core_chunk_env : planned_chunk();
                const int64_t Tn = (int64_t)tokens.size();
                const bool full = (cfg.n_layers < 0) ||
                    ((int64_t)cfg.n_layers == (int64_t)m.hp.n_layers);

                // The equal cut (equal_cut_rule.hpp = Strata's
                // equal_cut_rule; gate generate.cpp:10453-10466): the
                // segment is read in n = ceil(Tn / chunk) EQUAL chunks -
                // same chunk count, no sub-floor remainder that costs a
                // near-full extra pass (0.923-1.001 of today's time at
                // 14K-32K tokens; see the header's rule text).
                // Default ON for one GPU (their DEFAULT CUDA build,
                // no llama.cpp MMQ); FNX_PREFILL_EQUAL=0 = today's
                // full-chunks-then-remainder cut. `floor` = the
                // switch-point floor (their stream_all_min_tokens
                // argument to the same call); it only guards the last
                // chunk.
                static const prefill::equal_cut::Cut eqcut =
                    prefill::equal_cut::pick(getenv("FNX_PREFILL_EQUAL"),
                                             true);
                // ---- #2090 fit-to-lend (generate.cpp:18475) ----------------
                // The chunk THIS REQUEST runs is the largest one whose single
                // loan (MQ regions + plan ws region - exactly what the first
                // child lends and carves) fits the slots that CAN be lent
                // (keep-128 and the 85% caps, the same limits the child's
                // lend applies). The need is NOT monotonic in the chunk
                // (#2090), so the reference halves the chunk on the 256 grid
                // until it fits; only a chunk of 256 that still cannot be
                // lent is fatal. Ported verbatim: the runtime never runs a
                // chunk the loan cannot serve, so "MQ may refuse" cannot
                // happen on the planned path. `want` starts as the chunk the
                // equal cut WOULD run for this request (its largest part),
                // not the plan cap - the child lends for exactly that.
                int64_t want = Tn;
                if (effective_chunk > 0 && Tn > (int64_t)effective_chunk)
                    want = prefill::equal_cut::chunk(
                        eqcut, Tn, effective_chunk, pf_stream_floor(m));
                // Strata prices this ONCE per request - where it picks the
                // chunk and takes the borrow (generate.cpp:18398). Later
                // chunks of the SAME prompt cycle run inside the layout
                // that borrow already carved: re-pricing them against the
                // now-empty lendable tail would refuse a chunk that fits
                // by construction. So: only before the cycle borrowed.
                if (effective_chunk > 0 && ctx != nullptr && full &&
                    cfg.dump_layer < 0 && want > 512 &&
                    g_moe_lent.empty() && !cuda::ws_region_active()) {
                    const int64_t E = m.hp.n_embd, FE = m.hp.n_ff_exp;
                    const int64_t NUX = m.hp.n_expert_used;
                    // A3 one-layout: ONE price = the whole chunk layout
                    // (ws + MMQ group buffers) - ws_region_bytes counts what
                    // ws_region_acquire carves, the taker included.
                    auto need_at = [&](int64_t w) {
                        return cuda::ws_region_bytes((int)w, E, FE, NUX,
                                                     g_reserve_max_ctx);
                    };
                    // The lendable tail bytes under the SAME caps as the
                    // child's lend block (keep-128, 85%): sizes vary per
                    // layer (GSQ), so the bound is the real pair sum.
                    std::vector<std::pair<uint64_t, uint64_t>> v;
                    for (const auto& kv : g_moe_res) {
                        const int64_t a = cuda::moe_down_offset(kv.second.g);
                        if (a > 0) v.push_back({ (uint64_t)a, kv.first });
                    }
                    std::sort(v.begin(), v.end(),
                        [](const std::pair<uint64_t, uint64_t>& a,
                           const std::pair<uint64_t, uint64_t>& b)
                        { return a.first > b.first; });
                    const size_t total = v.size();
                    const size_t max_take = total > 128
                        ? (std::min)(total - 128, (total * 85) / 100) : 0;
                    const int64_t guard = (int64_t)cuda::moe_mmq_slot_guard();
                    size_t lendable = 0;
                    for (size_t i = 0; i < max_take; ++i) {
                        const uint32_t L = (uint32_t)(v[i].second >> 32);
                        const int32_t e = (int32_t)(uint32_t)v[i].second;
                        int64_t bg = 0, bu = 0, bd = 0;
                        if (!moe_blob_sizes(m, L, e, bg, bu, bd)) break;
                        lendable += (size_t)((bg + bu + bd + guard + 255) & ~(int64_t)255);
                    }
                    const int64_t want_cut = want;
                    size_t need = need_at(want);
                    while (need > lendable && want > 256) {
                        want = std::max<int64_t>(256, want / 2 / 256 * 256);
                        need = need_at(want);
                    }
                    if (need > lendable) {
                        err = "prefill: no chunk of this request fits the "
                              "slots that can be lent (#2090)";
                        return false;
                    }
                    if (want != want_cut)
                        LOGI("fwd: prompt chunk %lld -> %lld tokens for this "
                             "request: its buffers do not fit the slots that "
                             "can be lent (#2090)",
                             (long long)want_cut, (long long)want);
                    if (want < (int64_t)effective_chunk)
                        effective_chunk = (int)want;   // the split obeys it
                }

                if (effective_chunk > 0 && ctx != nullptr && full &&
                    cfg.dump_layer < 0 && Tn >(int64_t)effective_chunk) {
                    // The cut rule and its static (see above): the plan cap
                    // here is already the #2090-fitted one (`want`), so the
                    // parts the scan priced are the parts that run.
                    const int64_t per = prefill::equal_cut::chunk(
                        eqcut, Tn, effective_chunk, pf_stream_floor(m));
                    LOGI("fwd: core chunk %lld tokens in %lld chunks of %lld "
                        "(%s)%s", (long long)Tn,
                        (long long)(Tn / per + (Tn % per != 0)),
                        (long long)per,
                        per == (int64_t)effective_chunk ? "today's cut"
                                                       : "equal cut",
                        core_chunk_env >= 0 ? " (FNX_CORE_CHUNK)" : " (planned)");
                        // Safety net (A3): if a chunk child fails midway, the
                        // region it acquired must not outlive the prompt. The
                        // last chunk releases it in its own epilogue; this
                        // guard only fires on the early-return paths and is a
                        // strict no-op when nothing is active.
                        struct WsParentScope {
                            ~WsParentScope() {
                                if (cuda::ws_region_active())
                                    cuda::ws_region_release();
                            }
                        } ws_net;
                        g_pf_region_fail = false;   // stale signal guard (A3)
                        for (int64_t off = 0; off < Tn; off += per) {
                        const int64_t n = std::min<int64_t>(per, Tn - off);
                        const bool is_last = (off + n == Tn);
                        // No lend/restore: every device buffer was reserved
                        // before the pin and stays allocated. The expert cache
                        // fills the reserved slab on the final chunk, after
                        // moe_grouped_free()/fa2_free() inside forward_run.
                        const std::vector<int32_t> part(tokens.begin() + off,
                            tokens.begin() + off + n);
                        FwdConfig sub = cfg;
                        sub.need_logits = is_last;
                        if (!forward_run(m, part, sub, out, err, ctx)) {
                            if (!g_pf_region_fail) return false;
                            // A3 fallback (see g_pf_region_fail): the failed
                            // chunk touched nothing; re-run it and everything
                            // after it in 512-row chunks - the reserved ws
                            // geometry. The lend (already taken) stays: the
                            // MMQ regions fit the tail at any chunk size.
                            g_pf_region_fail = false;
                            LOGE("prefill region: re-chunking the remaining "
                                "%lld tokens at 512", (long long)(Tn - off));
                            for (int64_t off2 = off; off2 < Tn; off2 += 512) {
                                const int64_t n2 = std::min<int64_t>(512, Tn - off2);
                                const bool last2 = (off2 + n2 == Tn);
                                const std::vector<int32_t> part2(
                                    tokens.begin() + off2,
                                    tokens.begin() + off2 + n2);
                                FwdConfig sub2 = cfg;
                                sub2.need_logits = last2;
                                if (!forward_run(m, part2, sub2, out, err, ctx))
                                    return false;
                                if (last2) cuda::native_site_report("prefill");
                            }
                            break;
                        }
                        if (is_last) cuda::native_site_report("prefill");
                    }
                    return true;
                }
            }
            static bool stack_limit_set = false;
            if (!stack_limit_set) {
                // MOVED PRE-PIN: reserve_workspaces() sets cudaLimitStackSize=0
                // before the arena registration. A post-pin cudaDeviceSetLimit is a
                // driver reallocation that can fail and latch a sticky error --
                // MEASURED 2026-12-13: it returned "out of memory" and every later
                // CUDA check reported the same. Nothing to do here.
                stack_limit_set = true;
            }
        const auto& hp = m.hp;
        const int64_t E = hp.n_embd;
        const int64_t HC = hp.hc_count;
        const int64_t W = hp.hc_width();
        const int64_t T = (int64_t)tokens.size();
        const int64_t NL = cfg.n_layers < 0 ? (int64_t)hp.n_layers
            : std::min<int64_t>(cfg.n_layers, hp.n_layers);
        const float eps = hp.rms_eps;
        const auto _fwd_t0 = std::chrono::steady_clock::now();
        ref_load();
        if (g_ref.on)
            LOGI("fwd: ref math ON hc_low=%d hc_rd=%d hc_wr=%d ple_sc=%d ple_sh=%d hmap=%d qsplit=%d gdn_gate=%d qsa_gate=%d rope=%d",
                g_ref.hc_low, g_ref.hc_rd, g_ref.hc_wr, g_ref.ple_sc, g_ref.ple_sh,
                g_ref.hmap, g_ref.qsplit, g_ref.gdn_gate, g_ref.qsa_gate, g_ref.rope);
        if (T == 0) { err = "empty token list"; return false; }

        const bool use_cache = (ctx != nullptr);
        const int64_t pos_start = use_cache ? ctx->n_ctx : 0;

        // P10: resolve the phase ONCE, here. Auto reproduces the legacy
        // inference exactly, so no existing caller changes behaviour.
        const FwdPhase ph = (cfg.phase != FwdPhase::Auto) ? cfg.phase
            : (T > 1 ? FwdPhase::Prefill : FwdPhase::Decode);
        // P11-H: a window call is Decode with T rows (2..8). g_vwWin tells
        // the helpers above (hc_mix_T) and the walk below; cleared on every
        // return path by the scope guard.
        // GATED OFF (2026-12-25): the verify-window rows do not yet match
        // sequential decode (see Progress.md P11-H). FNX_VW_ENABLE=1 opts
        // back into the path for further work; default builds never run it.
        static const bool vwGate = getenv("FNX_VW_ENABLE")
            && getenv("FNX_VW_ENABLE")[0] == '1';
        const bool vwWin = vwGate && vw_active_width(cfg.window_win) &&
            use_cache &&
            (int64_t)cfg.window_win == T && ph == FwdPhase::Decode;
        g_vwWin = vwWin ? (int)T : 0;
        struct VwScope { ~VwScope() { g_vwWin = 0; } } vwScope;
        LOG_STAGE(ph == FwdPhase::Prefill ? "PREFILL"
            : ph == FwdPhase::Verify ? "VERIFY" : "DECODE");

        // T6 C1 MOVED to gpu_reserve_all (Strata startup parity, owner
        // 2026-12-31): the profile fill happens at load, like their engine
        // ("the profile fill", generate.cpp:9091-9125). By any prefill call
        // the cache is already built; the no-profile histogram build at the
        // last chunk is unchanged.
        // T6 C2 (replaces the P6c full-clear LEND, 2026-12-13 design): the
        // prompt LOANS the cache's TAIL slots for its MMQ regions instead of
        // dropping the whole cache (Strata generate.cpp:18304+: keep
        // g_lend_keep=128 slots, lend <=85%). The rest of the cache stays
        // resident all prompt - FNX_MQ_DIRECT reads it in place (row 1.2
        // item 4), and the post-prompt REFILL (C3) restores the loaned
        // contents into the SAME slots, so decode always sees the full
        // cache ("no cache shrink" - owner design). moe_slab_rollback +
        // mark-based rewind is ktest-proven (moe_lend_selftest).
        // ONE lend per prompt cycle; Decode and Verify never lend.
        if (ph == FwdPhase::Prefill && g_moe_built && g_moe_lent.empty()) {
            const int64_t E = (int64_t)hp.n_embd, FE = (int64_t)hp.n_ff_exp;
            const int64_t NUX = (int64_t)hp.n_expert_used;
            // A3 (row 1.3, §6.4): ONE loan covers BOTH the MQ regions and
            // the prefill region (the chunk's ws buffers) - exactly like
            // Strata handing Prefill one borrow of the tail slots from
            // which init/relayout carves everything (generate.cpp:12165,
            // 18496). walkT = the biggest chunk this prompt will run:
            // the planner's, and in a split call the child sees its own
            // chunk (equal-cut: all equal), so T is already the chunk.
            const int64_t planT = planned_chunk();
            const int64_t walkT = (T > 0 && T < planT) ? T : planT;
            // Both terms are sized for walkT, the chunk that ACTUALLY runs
            // (Strata sizes need_p from the chosen chunk in the serve path,
            // generate.cpp:18398 - never from a larger plan). A 53-token
            // prompt must not evict experts for a 2304-row MQ pipeline it
            // will never build; the short-prompt cache stays intact.
            // A3 one-layout: ONE price = the whole chunk layout (ws + MMQ
            // group buffers) - exactly what the region acquire carves from
            // the lent tail (Strata's single need_p, sized from the chunk
            // that actually runs).
            const size_t need =
                cuda::ws_region_bytes((int)walkT, E, FE, NUX,
                                      g_reserve_max_ctx);
            // Loan order = highest device address first (allocation order =
            // profile rank order, so the tail = least-used experts - their
            // keep-top-128 rule). Sizes are per-entry (expert quant type
            // varies per layer, GSQ).
            std::vector<std::pair<uint64_t, uint64_t>> v;   // (addr, key)
            v.reserve(g_moe_res.size());
            for (const auto& kv : g_moe_res) {
                const int64_t a = cuda::moe_down_offset(kv.second.g);
                if (a > 0) v.push_back({ (uint64_t)a, kv.first });
            }
            std::sort(v.begin(), v.end(),
                [](const std::pair<uint64_t, uint64_t>& a,
                   const std::pair<uint64_t, uint64_t>& b) { return a.first > b.first; });
            // Both Strata limits, exactly as their serve path applies them:
            // the loan must leave g_lend_keep=128 slots (generate.cpp:18398
            // `need_p + g_lend_keep > p.cache->slots()` rejects), and the
            // auto-lend cap PREFILL_LEND_PCT=85% (18419 / the scan's
            // `k * 100 <= kAutoLendPct * slots`). The 85% cap alone breaks
            // keep-128 for any cache under ~853 pairs.
            const size_t total = v.size();
            const size_t max_take = total > 128
                ? (std::min)(total - 128, (total * 85) / 100) : 0;
            const int64_t guard = (int64_t)cuda::moe_mmq_slot_guard();
            size_t take = 0, acc = 0;
            while (take < max_take && acc < need) {
                const uint32_t L = (uint32_t)(v[take].second >> 32);
                const int32_t e = (int32_t)(uint32_t)v[take].second;
                int64_t bg = 0, bu = 0, bd = 0;
                if (!moe_blob_sizes(m, L, e, bg, bu, bd)) break;
                acc += (size_t)((bg + bu + bd + guard + 255) & ~(int64_t)255);
                ++take;
            }
            if (take > 0 && acc >= need) {
                const uint64_t floor_addr = v[take - 1].first;  // lowest loaned address
                for (size_t i = 0; i < take; ++i) {
                    const uint32_t L = (uint32_t)(v[i].second >> 32);
                    const int32_t e = (int32_t)(uint32_t)v[i].second;
                    const MoeRes* r = moe_lookup(L, e);
                    if (!r) continue;
                    g_moe_lent.push_back({ L, e, r->g, r->u, r->d });
                    g_moe_res.erase(moe_key(L, e));   // non-resident during the prompt
                }
                if (!cuda::moe_slab_rollback(floor_addr)) {
                    // Should be impossible (floor_addr came from a live slot).
                    // Undo the loan: contents were never overwritten yet.
                    for (auto& x : g_moe_lent)
                        g_moe_res[moe_key(x.L, x.e)] = MoeRes{ x.sg, x.su, x.sd };
                    g_moe_lent.clear();
                    LOGE("moe lend: rollback FAILED - cache stays full, prompt may refuse MMQ");
                } else {
                    moe_res_publish(m, "lend");
                    // A3 debug: the pool state the region acquire inherits.
                    size_t pu = 0, pc = 0;
                    cuda::moe_scratch_pool(pu, pc);
                    LOGI("moe lend: %zu pairs loaned (%.0f MB needed %.0f MB) keep %zu; "
                        "slab now %.0f of %.0f MB - direct serves the rest",
                        take, (double)acc / 1e6, (double)need / 1e6, total - take,
                        (double)pu / 1e6, (double)pc / 1e6);
                }
            } else {
                g_moe_lent.clear();
                LOGW("moe lend: MMQ needs %.0f MB but keep-128/85%% caps at %.0f MB - NO loan, prompt runs full-cache (MMQ may refuse; P3.4 loan rule is row 1.3)",
                    (double)need / 1e6, (double)acc / 1e6);
            }
        }
        // P2 prefill region (row 1.3 A3): the plan's chunk buffers are
        // carved from the loan above and swapped in for the duration of the
        // prompt (Strata's Prefill::init/relayout carves from the same
        // borrow; generate.cpp:12165). Order matters: the acquire runs
        // AFTER moe_slab_rollback so the region lands just above the
        // borrow mark, and the per-chunk MQ re-borrow rewinds only to the
        // region's low-water (moe_scratch_reset). The first chunk of the
        // prompt acquires; later chunks see it live and continue. The
        // last chunk's epilogue hands it back BEFORE the refill re-admits
        // the lent experts. At the default 512 arm every buffer already
        // fits and the acquire is a strict no-op - the P11-B invariant
        // (pointers final before the pin) is untouched there.
        if (ph == FwdPhase::Prefill && !cuda::ws_region_active()) {
            const int64_t planT = planned_chunk();
            const int64_t walkT = (T > 0 && T < planT) ? T : planT;
            if (walkT > 512 && !cuda::ws_region_acquire((int)walkT, E,
                    (int64_t)hp.n_ff_exp, (int64_t)hp.n_expert_used,
                    g_reserve_max_ctx)) {
                LOGE("prefill region: acquire T=%lld FAILED (slab full) - "
                    "the remaining tokens fall back to the reserved 512 "
                    "geometry", (long long)walkT);
                g_pf_region_fail = true;
                return false;   // the split loop re-chunks at 512; nothing
            }                   // of the context was touched yet
        }
        // P9c: the device KV window belongs to ONE context and ONE KV history.
        // A new context, a switched context, or a park restore all invalidate
        // it. Fail-closed: kv_dev_ready then refuses until the rows are
        // re-mirrored, and the bulk path stays in use.
        {
            static const fnx::InferContext* s_kvctx = nullptr;
            static uint64_t s_kvep = 0;
            const uint64_t ep = ctx ? ctx->kv_epoch : 0;
            if (ctx != s_kvctx || ep != s_kvep) {
                cuda::kv_dev_reset();
                s_kvctx = ctx; s_kvep = ep;
            }
        }
        if (use_cache)
            ctx->tok_hist.insert(ctx->tok_hist.end(), tokens.begin(), tokens.end());
        const int nt = std::max(1, cfg.threads);

        g_gpu_ok_count.store(0);
        g_gpu_fail_count.store(0);
        g_gpu_upload_count.store(0);
        g_moe_upload_count.store(0);
        g_moe_gpu_count.store(0);
        cuda::moe_grp_reset();
        g_ns_layerloop.store(0);
        g_ns_covered.store(0);
        g_span_depth = 0;
        cuda::db_reset_counters();
        cuda::moe_grp_reset();
        g_moe_fused_count.store(0);
        g_moe_cpu_count.store(0);
        g_moe_cpu_bytes.store(0);
        g_moe_stream_count.store(0);
        g_moe_stream_bytes.store(0);
        g_moe_route_count.store(0);
        g_moe_resident_count.store(0);
        g_native_upload_count.store(0);
        g_native_ok_count.store(0);
        g_fp32_by_type.clear();
        g_ns_dense.store(0);
        g_ns_moe.store(0);
        g_ns_gdn.store(0);
        g_ns_head.store(0);
        for (int i = 0; i < P_COUNT; ++i) g_ns_sub[i].store(0);
        // Baseline before the FIRST pass, so prefill's faults are counted too
        // (194602 stalled 4 s in prefill; we want that number).
        if (!g_mem_prev.valid) g_mem_prev = mem_take();

        LOGI("fwd: T=%lld E=%lld hc=%lld W=%lld layers=%lld threads=%d gdn_bcast=%s cache=%s pos_start=%lld",
            (long long)T, (long long)E, (long long)HC, (long long)W, (long long)NL,
            cfg.threads, cfg.gdn_tiled ? "tiled" : "interleaved",
            use_cache ? "ON" : "OFF", (long long)pos_start);

        {
            static bool probed = false;
            if (!probed) { probed = true; LOGI("cpu probe: %.0f ns (entry)", cpu_probe_ns()); }
        }

        // ---- embeddings ----
        Act emb; emb.alloc(T, E);
        {
            SubNs _em(P_EMBED);   // CPU dequant only; no GEMV in this scope
            const ModelSpec::Tensor* te = m.find("token_embd.weight");
            if (!te) { err = "token_embd.weight missing"; return false; }
            for (int64_t t = 0; t < T; ++t) {
                const uint8_t* p = m.row(*te, tokens[(size_t)t], 0);
                if (!p) { err = "token id out of range"; return false; }
                dequantize_row(te->type, p, emb.at(t), E);
            }
        }
        Act res; res.alloc(T, W);
        for (int64_t t = 0; t < T; ++t)
            for (int64_t h = 0; h < HC; ++h)
                std::copy(emb.at(t), emb.at(t) + E, res.at(t) + h * E);

        // ---- P11-D D2: device-resident residual chain (T=1 decode) ----
        // Once seeded, the DEVICE copy of res is authoritative for every
        // HC mix and both combines until a host island (PLE, head, dump)
        // or a device failure flushes it back. Host res stays a mirror.
        static const bool resdev_want = [] {
            const char* e = getenv("FNX_RES_DEV");
            return !(e && e[0] == '0');
            }();
        bool resdev = resdev_want && (T == 1 || vwWin) && !g_ref.on &&
            hc_dev_wanted() && cuda::rc_chain_ok();
        if (resdev) {
            // P11-H: window calls seed ALL rows (rowoff = row index).
            for (int64_t t = 0; t < T; ++t)
                if (!cuda::rc_res_upload(res.at(t), W, (int)t)) {
                    resdev = false;
                    break;
                }
        }
        if (resdev) { static bool said = false; if (!said) { said = true;
            LOGI("fwd: D2 device residual chain active (T=1)"); } }

        // ---- PLE embeddings ----
        Act ple_emb;
        std::vector<int32_t> ple_idx;
        bool have_ple = hp.ple_n_heads > 0 && !hp.ple_layers.empty();
        if (have_ple) {
            const ModelSpec::Tensor* pt = m.find("per_layer_token_embd.weight");
            if (!pt) { err = "per_layer_token_embd.weight missing"; return false; }
            // P7a: DirectIO + sector LRU only above a context threshold.
            // MEASURED at 3416 tokens: 4701 misses x 107 us = 0.50 s via the
            // store vs ~11 ms through the cached mmap. The store's value is
            // bounding PLE's footprint at 262K, not speed at short context.
            {
                static int64_t io_ctx = -1;
                if (io_ctx < 0) {
                    const char* e = getenv("FNX_PLE_IO_CTX");
                    io_ctx = (e && *e) ? _atoi64(e) : 32768;
                }
                static double io_gib = -1.0;
                if (io_gib < 0) {
                    const char* e = getenv("FNX_PLE_GIB");
                    io_gib = (e && *e) ? atof(e) : 1.5;
                }
                const int64_t span = use_cache ? ctx->n_max_ctx : T;
                if (io_ctx > 0 && io_gib > 0.0 && span >= io_ctx && !m.ple_io_active()) {
                    if (!m.ple_store_open(io_gib))
                        LOGW("ple store: open failed, staying on mmap");
                }
            }
            const std::vector<int32_t>& ptok = use_cache ? ctx->tok_hist : tokens;
            ple_rows(m, ptok, pos_start, T, ple_idx);
            ple_emb.alloc(T, (int64_t)hp.n_embd_ple* hp.ple_n_heads);
            // P7a: the gather was untimed -- P_PLE covered only the layer's
            // conv+silu, so `ple=` in the log was NOT the PLE cost. Fold the
            // gather into the same counter; the difference against the
            // previously measured 63.34 ms/chunk is the gather.
            SubNs _pg(P_PLE);
            for (int64_t t = 0; t < T; ++t)
                for (int64_t h = 0; h < hp.ple_n_heads; ++h) {
                    const int32_t r = ple_idx[(size_t)(t * hp.ple_n_heads + h)];
                    if (m.ple_io_active()) {
                        static std::vector<uint8_t> rb;
                        rb.resize((size_t)pt->row_bytes);
                        if (!m.ple_row_copy(*pt, r, rb.data())) {
                            err = "ple store: row copy failed"; return false;
                        }
                        dequantize_row(pt->type, rb.data(),
                            ple_emb.at(t) + h * hp.n_embd_ple, hp.n_embd_ple);
                    }
                    else {
                        dequantize_row(pt->type, m.row(*pt, r, 0),
                            ple_emb.at(t) + h * hp.n_embd_ple, hp.n_embd_ple);
                    }
                }
        }

        // ---- scratch ----
        std::vector<float> xn((size_t)W), lo((size_t)hp.hc_low_rank), gate((size_t)W);
        Act cur; cur.alloc(T, E);
        Act inj; inj.alloc(T, HC);
        Act blk; blk.alloc(T, E);

        // FAIL FAST. nat_init's g_nat_tried and moe_tables_init's g_moe_tab_ok
        // both latch on first failure, so one CUDA OOM makes all 48 layers fall
        // back to CPU: MEASURED 11-13 s/layer at T=53, ~9 minutes of apparent
        // hang before anything actionable is printed. Probe once here instead.
        // The CPU path remains available for unsupported geometry; this only
        // rejects a CUDA context that cannot initialise at all.
        if (!cuda::native_selftest()) {
            const char* slow = getenv("FNX_ALLOW_CPU_FALLBACK");
            if (!(slow && slow[0] == '1')) {
                err = "CUDA init failed (native stream or MoE constant tables: out of memory). "
                    "Lower FNX_ARENA_PIN_GIB or set it to 0. "
                    "FNX_ALLOW_CPU_FALLBACK=1 runs the ~9-minute CPU path instead.";
                return false;
            }
            LOGW("fwd: CUDA init failed; FNX_ALLOW_CPU_FALLBACK=1 -- running CPU path");
        }

            // P11-D C3a: the whole service block is a lambda so the whole-step
            // graph (C3b) can run it per MoE boundary from its replay service
            // loop. The eager path calls it inline, byte-identical behavior.
            auto moe_service = [&](uint32_t L) -> bool {
                const int64_t NX = hp.n_expert, NU = hp.n_expert_used, FE = hp.n_ff_exp;
                const int64_t FS = hp.n_ff_shexp;
                // FNX_TRACE: enter/exit marker for the whole expert service
                // path (router -> expert dispatch -> wait). The hang suspect.
                // ALL modes now (2026-12-30): the DIRECT=0 hang sits between
                // the GDN capture and the first walk; T==1-only hid that.
                FnxTrc _trc("moe_service", fnx_trc_on());
                const std::vector<float>* prsh = cached_vec(m, L_name(L, "ffn_gate_inp_shexp.weight"), err);
                if (!prsh) return false;
                const std::vector<float>& rsh = *prsh;

                std::vector<int32_t> sel((size_t)(T * NU));
                std::vector<float>   sw((size_t)(T * NU));
                std::vector<float>   pr((size_t)NX);
                // router + shared-expert gate/up all read cur -> one upload, ONE D2H.
                // Their outputs are consumed later by the shared-expert block below.
                Act shg; shg.alloc(T, FS);
                Act shu; shu.alloc(T, FS);
                // P5b: the three router tensors all read cur, so batch them
                // over T. Same kernels via multi_t (BF16 now has a T-loop),
                // one H2D/D2H/sync per tile instead of per token. The CPU
                // softmax/top-10 below is unchanged and still per token.
                static const bool rt_batch = [] {
                    const char* e = getenv("FNX_ROUTER_T");
                    return !(e && e[0] == '0');
                    }();
                // P11-A: TC path for router + shared-expert gate/up as one group
                // (single input cur, all tensors resident). FNX_GEMM_T_RT=0 keeps
                // the bit-exact multi_t tile path.
                static const bool rt_tc = [] {
                    const char* e = getenv("FNX_GEMM_T_RT");
                    return !(e && e[0] == '0');
                    }();
                static Act prb;
                if (rt_batch && T > 1) {
                    prb.alloc_nz(T, NX);
                    const std::string mn[3] = { L_name(L, "ffn_gate_inp.weight"),
                        L_name(L, "ffn_gate_shexp.weight"),
                        L_name(L, "ffn_up_shexp.weight") };
                    float* my[3] = { prb.at(0), shg.at(0), shu.at(0) };
                    const int64_t ys[3] = { NX, FS, FS };
                    if (rt_tc) gemv_gpu_group_t(m, mn, 3, cur.at(0), E, my, ys, (int)T, err);
                    else       gemv_gpu_multi_t(m, mn, 3, cur.at(0), E, my, ys, (int)T, err);
                    if (fnx_trc_on()) fprintf(stderr, "[TRC] moe_service rt done L%u\n", L);
                }
                for (int64_t t = 0; t < T; ++t) {
                    float* prv = pr.data();
                    if (rt_batch && T > 1) {
                        prv = prb.at(t);
                    }
                    else {
                        const std::string mn[3] = { L_name(L, "ffn_gate_inp.weight"),
                        L_name(L, "ffn_gate_shexp.weight"),
                        L_name(L, "ffn_up_shexp.weight") };
                        float* my[3] = { pr.data(), shg.at(t), shu.at(t) };
                        gemv_gpu_group(m, mn, 3, cur.at(t), my, err);
                    }
                    {
                        SubNs _rt(P_ROUTER);
                        float* const pr = prv;   // shadows the outer vector; body unchanged
                        // P5a: device router path
                        // Bit-exact to the CPU path below (same softmax, same argsort).
                        // GPU-native by default: the router runs on device unless
                        // explicitly disabled. FNX_DEV_ROUTER=0 restores the CPU
                        // softmax+partial_sort path for A/B only.
                        static const bool dev_rt = []() {
                            const char* e = getenv("FNX_DEV_ROUTER");
                            return !(e && e[0] == '0');
                            }();
                        bool rt_done = false;
                        if (dev_rt && T == 1 && NX == 512 && NU == 10) {
                            rt_done = cuda::native_router_top10(pr, sel.data(), sw.data());
                        }
                        if (!rt_done) {
                            softmax(pr, NX);
                            std::vector<int32_t> idx((size_t)NX);
                            std::iota(idx.begin(), idx.end(), 0);
                            std::partial_sort(idx.begin(), idx.begin() + NU, idx.end(),
                                [&](int32_t a, int32_t b) { return pr[a] > pr[b]; });
                            double sum = 0.0;
                            for (int64_t j = 0; j < NU; ++j) sum += pr[idx[j]];
                            const float inv = (float)(1.0 / std::max(sum, (double)6.103515625e-5f));
                            for (int64_t j = 0; j < NU; ++j) {
                                sel[(size_t)(t * NU + j)] = idx[j];
                                sw[(size_t)(t * NU + j)] = pr[idx[j]] * inv;
                            }
                        }
                    }   // SubNs(P_ROUTER)
                }

                // ---- shared expert: h now, down GEMV async on g_natS ----
                // shg/shu came from the router group above (already synced). Same scalar
                // silu expression, same kernel, same stream -> bit-identical to the sync path.
                std::vector<float> sh_h, sh_o;
                bool sh_async = false;
                struct ShAsyncGuard {
                    bool* on;
                    ~ShAsyncGuard() { if (*on) cuda::native_gemv_finish(); }
                } sh_guard{ &sh_async };
                // D10b: the async submit's finish() syncs subm_stream, which is
                // illegal inside the step capture. During the walk run the
                // capture-aware sync path instead (records nodes, no sync).
                if (T == 1 && !cuda::step_capture_active()) {
                    ScopedNs _t(g_ns_dense);
                    sh_h.resize((size_t)FS); sh_o.resize((size_t)E);
                    for (int64_t j = 0; j < FS; ++j) sh_h[(size_t)j] = silu(shg.at(0)[j]) * shu.at(0)[j];
                    NativeEntry she;
                    if (native_resolve(m, L_name(L, "ffn_down_shexp.weight"), she))
                        sh_async = cuda::native_gemv_submit(she.slot, she.kind,
                            sh_h.data(), sh_o.data(), she.rows, she.cols);
                    if (sh_async) g_native_ok_count.fetch_add(1);   // submit bypasses gemv_gpu's counter
                }
                struct MoeTask { int32_t t; float w; int32_t slot; };
                std::vector<std::vector<MoeTask>> bucket((size_t)NX);
                std::vector<int32_t> active;
                {
                    SubNs _t(P_MOE_PLAN);
                    for (int64_t t = 0; t < T; ++t)
                        for (int64_t j = 0; j < NU; ++j)
                            bucket[sel[(size_t)(t * NU + j)]].push_back(
                                MoeTask{ (int32_t)t, sw[(size_t)(t * NU + j)], (int32_t)j });
                    for (int64_t e = 0; e < NX; ++e) if (!bucket[e].empty()) active.push_back((int32_t)e);
                }

                if (use_cache && !g_moe_built) {
                    if (g_moe_route.size() != (size_t)(hp.n_layers * NX))
                        g_moe_route.assign((size_t)(hp.n_layers * NX), 0u);
                    for (int32_t e : active)
                        g_moe_route[(size_t)L * NX + e] += (uint32_t)bucket[e].size();
                }

                // P3d: accumulate decode routing counts for adaptive admission
                if (use_cache && T == 1 && !g_adapt_cnt.empty()) {
                    for (int32_t e : active)
                        g_adapt_cnt[(size_t)L * NX + e] += 1.0;
                }

                const auto _moe_t0 = std::chrono::steady_clock::now();
                ++g_span_depth;   // covered accounting for this manual window
                Act acc; acc.alloc(T, E);                 // accumulator: MUST be zeroed
                static Act part; part.alloc_nz(T* NU, E); // fully overwritten (phase B / GPU)
                std::atomic<bool> bad{ false };
                std::string terr;

                const ModelSpec::Tensor* tg = m.find(L_name(L, "ffn_gate_exps.weight").c_str());
                const ModelSpec::Tensor* tu = m.find(L_name(L, "ffn_up_exps.weight").c_str());
                const ModelSpec::Tensor* tdn = m.find(L_name(L, "ffn_down_exps.weight").c_str());
                const int mf = moe_fused_mask();
                const bool fused_g = (mf & 1) && tg && tg->ne[0] == E && tg->ne[1] == FE && fused_ok(tg->type, tg->ne[0]);
                const bool fused_u = (mf & 2) && tu && tu->ne[0] == E && tu->ne[1] == FE && fused_ok(tu->type, tu->ne[0]);
                const bool fused_d = (mf & 4) && tdn && tdn->ne[0] == FE && tdn->ne[1] == E && fused_ok(tdn->type, tdn->ne[0]);

                // ---- resident experts -> GPU (decode only: shared input cur.at(0)) ----
                // part layout: rows [0,ngpu) = GPU batch results (D2H lands here
                // directly), rows [ngpu,ngpu+ncr) = CPU results. rowmap restores
                // router-slot order for the reduction. Removes ~101 MB/token of
                // collect memcpy. Same values, same summation order.
                std::vector<int32_t> active_cpu;
                std::vector<int> gs, us, ds;
                std::vector<size_t> gslot;                       // batch idx -> router slot (fallback only)
                std::vector<int> gtok;                             // batch idx -> x row (ts for the submit)
                std::vector<size_t> rowmap((size_t)(T* NU), 0);
                int guk = -1, dk = -1;
                // P6e gate (was declared at the P6e block; hoisted 2026-12-29
                // because the classification below must see it).
                static const bool pf_want = [] {
                    const char* e = getenv("FNX_MOE_PF_GPU");
                    return !(e && e[0] == '0');
                    }();
                // T6 (row 1.2 items 4+5): while the prompt runs, the cache IS
                // live (C1 pre-fill). This DECODE/verify batch classification
                // must not split resident rows out of cr then: the MMQ driver
                // owns ALL prefill rows (item 5) and reads resident experts IN
                // PLACE via FNX_MQ_DIRECT (item 4). MEASURED 2026-12-29 23:26
                // without this: resident rows vanished from cr and the walk
                // died on "token 0 routed 9 != NU=10". Verify (T>1 windows)
                // keeps the batch path; pf_want excludes it.
                const bool mmq_prefill = pf_want && ph != FwdPhase::Verify && T > 1;
                // P10d: the batch API takes ts[i] (x row per pair) and nx, so
                // the resident cache serves k verify rows, not just T=1.
                if (g_moe_on && !mmq_prefill && tg && tu && tdn && tg->type == tu->type) {
                    guk = moe_gu_kind(tg->type);
                    dk = moe_dn_kind(tdn->type);
                }
                {
                    SubNs _t(P_MOE_PLAN);
                    g_moe_route_count.fetch_add((int64_t)active.size());
                    for (int32_t e : active) {
                        const MoeRes* r = (guk >= 0 && dk >= 0) ? moe_lookup(L, e) : nullptr;
                        // MOE_MAX_BATCH caps PAIRS, not experts. At k>=24 a layer
                        // has T*NU pairs and the resident share exceeds 64, so the
                        // submit was refused AFTER rowmap had already assigned those
                        // rows to GPU -- they then took the slow gslot per-row
                        // fallback. MEASURED: moe 1338 -> 5114 ms at k=64.
                        // Assign whole experts only while they fit; the overflow
                        // stays in active_cpu and takes the fast cr path.
                        if (!r || gs.size() + bucket[e].size() > (size_t)cuda::MOE_MAX_BATCH) {
                            active_cpu.push_back(e); continue;
                        }
                        g_moe_resident_count.fetch_add(1);
                        for (auto& tw : bucket[e]) {
                            const size_t sl = (size_t)tw.t * NU + tw.slot;
                            rowmap[sl] = gs.size();
                            gslot.push_back(sl);
                            gtok.push_back((int)(sl / (size_t)NU));
                            gs.push_back(r->g); us.push_back(r->u); ds.push_back(r->d);
                        }
                    }
                }
                if (fnx_trc_on()) fprintf(stderr, "[TRC] moe_service topk+shexp done L%u\n", L);
                // ---- PCIe miss tier ----
                // The i-quant CPU is arithmetic-bound (~24 GB/s) and leaves RAM
                // bandwidth free; pinned DMA runs 26.30 GB/s measured. They are
                // independent resources, so splitting the misses makes the MoE
                // phase max(CPU, DMA) instead of their sum.
                //   k = m * 26.3/(24+26.3) = 0.523*m, capped at the streamable set.
                // Deterministic in (m, s): same prompt -> same split.
                // NOT bit-exact vs the CPU path (fp32 accumulation order differs);
                // gate on KL and greedy ids. fnx_fwd passes ctx=nullptr so the
                // parity baseline never sees this.
                // P3c STREAM PRIORITY: the HOT ARENA is the intended DMA source --
                // a page-locked copy of the hottest non-resident experts, ranked
                // by the prefill routing profile. It is consulted FIRST.
                //
                // The MAIN arena (registered, 44 GiB, one slice, 25.6 GB/s) is a
                // FALLBACK ONLY, for experts the hot arena does not hold. Because
                // the main arena stores experts in TENSOR ORDER (not contiguous),
                // a fallback expert needs three DMA copies (gate, up, down)
                // instead of one packed copy.
                //
                // FNX_MAIN_STREAM=0 disables the fallback (hot-arena-only).
                static const bool main_stream_wanted = [] {
                    const char* e = getenv("FNX_MAIN_STREAM");
                    return !(e && e[0] == '0');
                    }();

                if (g_ring_ok && guk >= 0 && dk >= 0 && (m.hot_base() || m.arena_ptr)) {
                    for (auto& c : g_ring_cls) c.used = 0;
                    std::vector<int32_t> hot, cold;
                    struct Src {
                        bool from_hot;
                        const uint8_t* src;                 // hot arena packed source
                        const uint8_t* gp; const uint8_t* up; const uint8_t* dp;  // main arena
                        int64_t total;                      // hot arena packed total
                        int64_t gb, ub, db;                 // ring-class match sizes
                    };
                    std::vector<Src> srcs;
                    srcs.reserve(active_cpu.size());

                    const auto* tg = m.blk(L, "ffn_gate_exps.weight");
                    const auto* tu = m.blk(L, "ffn_up_exps.weight");
                    const auto* td = m.blk(L, "ffn_down_exps.weight");
                    ExpertArena* ar = m.arena_ptr;
                    const uint8_t* ab = ar ? ar->base() : nullptr;
                    const size_t reg = ar ? ar->pin_stats().reg_bytes : 0;
                    auto dma_ok = [&](const uint8_t* p, size_t n) {
                        return ab && p >= ab && (size_t)(p - ab) + n <= reg;
                        };

                    for (int32_t e : active_cpu) {
                        // 1) HOT ARENA FIRST: hottest experts win the ring slots.
                        const ModelSpec::HotEntry* he = m.hot_find(L, e);
                        if (he) {
                            bool ok = false;
                            for (const auto& c : g_ring_cls)
                                if (c.gb == (int64_t)he->gb && c.ub == (int64_t)he->ub &&
                                    c.db == (int64_t)he->db) {
                                    ok = true; break;
                                }
                            if (ok) {
                                hot.push_back(e);
                                srcs.push_back({ true, m.hot_base() + he->off,
                                    nullptr, nullptr, nullptr,
                                    (int64_t)he->gb + (int64_t)he->ub + (int64_t)he->db,
                                    (int64_t)he->gb, (int64_t)he->ub, (int64_t)he->db });
                                continue;
                            }
                        }
                        // 2) MAIN ARENA FALLBACK: only if the hot arena missed.
                        if (!main_stream_wanted || !tg || !tu || !td) { cold.push_back(e); continue; }
                        const uint8_t* gp = m.row(*tg, 0, e);
                        const uint8_t* up = m.row(*tu, 0, e);
                        const uint8_t* dp = m.row(*td, 0, e);
                        if (!gp || !up || !dp) { cold.push_back(e); continue; }
                        const size_t gb = (size_t)tg->row_bytes * (size_t)tg->ne[1];
                        const size_t ub = (size_t)tu->row_bytes * (size_t)tu->ne[1];
                        const size_t db = (size_t)td->row_bytes * (size_t)td->ne[1];
                        if (!dma_ok(gp, gb) || !dma_ok(up, ub) || !dma_ok(dp, db)) {
                            cold.push_back(e); continue;
                        }
                        bool ok2 = false;
                        for (const auto& c : g_ring_cls)
                            if (c.gb == (int64_t)gb && c.ub == (int64_t)ub &&
                                c.db == (int64_t)db) {
                                ok2 = true; break;
                            }
                        if (ok2) {
                            hot.push_back(e);
                            srcs.push_back({ false, nullptr, gp, up, dp, 0,
                                (int64_t)gb, (int64_t)ub, (int64_t)db });
                        }
                        else cold.push_back(e);
                    }
                    const int mc = (int)active_cpu.size();
                    const int sc = (int)hot.size();
                    // P3c: autotuned (or forced) split. During warmup g_f_tuned is
                    // false and g_pcie_f stays at the 0.523 seed.
                    int k = (int)((double)mc * g_pcie_f + 0.5);
                    if (k > sc) k = sc;

                    std::vector<int32_t> streamed;
                    for (int i = 0; i < k; ++i) {
                        const Src& S = srcs[i];
                        RingClass* pc = nullptr;
                        for (auto& c : g_ring_cls)
                            if (c.gb == S.gb && c.ub == S.ub && c.db == S.db) {
                                pc = &c; break;
                            }
                        if (!pc || pc->used >= 4) continue;
                        RingSlot& s = pc->s[pc->used];
                        if (!s.contig) continue;
                        if (S.from_hot) {
                            // ONE packed copy from the hot arena.
                            if (!cuda::moe_down_upload_async(s.g, S.src, S.total)) continue;
                        }
                        else {
                            // Three copies from the main arena's three tensors.
                            if (!cuda::moe_down_upload_async(s.g, S.gp, S.gb)) continue;
                            if (!cuda::moe_down_upload_async(s.u, S.up, S.ub)) continue;
                            if (!cuda::moe_down_upload_async(s.d, S.dp, S.db)) continue;
                        }
                        ++pc->used;
                        g_moe_stream_bytes.fetch_add((int64_t)(S.gb + S.ub + S.db));
                        for (auto& tw : bucket[hot[i]]) {
                            const size_t sl = (size_t)tw.t * NU + tw.slot;
                            rowmap[sl] = gs.size();
                            gslot.push_back(sl);
                            gtok.push_back((int)(sl / (size_t)NU));
                            gs.push_back(s.g); us.push_back(s.u); ds.push_back(s.d);
                        }
                        streamed.push_back(hot[i]);
                    }
                    if (!streamed.empty()) {
                        g_moe_stream_count.fetch_add((int64_t)streamed.size());
                        std::vector<int32_t> rest;
                        for (int32_t e : cold) rest.push_back(e);
                        for (int32_t e : hot) {
                            bool done = false;
                            for (int32_t s2 : streamed) if (s2 == e) { done = true; break; }
                            if (!done) rest.push_back(e);
                        }
                        active_cpu.swap(rest);
                    }
                }

                const int ngpu = (int)gs.size();

                struct CpuRow { int32_t e; int32_t t; int32_t slot; size_t row; };
                std::vector<CpuRow> cr;
                {
                    SubNs _t(P_MOE_PLAN);
                    for (int32_t e : active_cpu)
                        for (auto& tw : bucket[e]) {
                            const size_t sl = (size_t)tw.t * NU + tw.slot;
                            const size_t row = (size_t)ngpu + cr.size();
                            rowmap[sl] = row;
                            cr.push_back(CpuRow{ e, tw.t, tw.slot, row });
                        }
                }
                const int64_t ncr = (int64_t)cr.size();
                // Bytes the CPU WOULD read. Not counted here: this ran before the
                // grouped path decided, so 25440 GPU rows were billed to the CPU
                // (13.6 GB), biasing g_tune_rates -> g_cpu_bw_gbs -> the live
                // PCIe split f. Added below, only when phase B runs on the CPU.
                int64_t moe_by = 0;
                for (int32_t e : active_cpu) {
                    (void)e;
                    if (tg)  moe_by += (int64_t)FE * (int64_t)tg->row_bytes;
                    if (tu)  moe_by += (int64_t)FE * (int64_t)tu->row_bytes;
                    if (tdn) moe_by += (int64_t)E * (int64_t)tdn->row_bytes;
                }

                bool gpu_ok = false;
                if (ngpu > 0 && ngpu <= cuda::MOE_MAX_BATCH) {
                    SubNs _t(P_MOE_SUBMIT);
                    // T==1 passes the exact old defaults (ts=nullptr, nx=1),
                    // so decode stays bit-identical. T>1 stages all T x rows
                    // and ts selects per pair. cur is contiguous T*E -- the
                    // grouped driver already memcpy's T*E*4 from cur.at(0).
                    gpu_ok = cuda::moe_gu_batch_submit(guk, dk,
                        gs.data(), us.data(), ds.data(),
                        ngpu, E, FE, cur.at(0), part.at(0),
                        T == 1 ? nullptr : gtok.data(), T);
                }

                static Act hb; if (ncr) hb.alloc_nz((int)ncr, FE);   // indexed by CPU row

                // Non-fused types: dequantize once per expert-token before the phases.
                // Never taken for this model (all gate/up/down formats are fused).
                std::vector<Mat> Mg, Mu, Md;
                if (ncr && (!fused_g || !fused_u || !fused_d)) {
                    if (!fused_g) Mg.resize((size_t)ncr);
                    if (!fused_u) Mu.resize((size_t)ncr);
                    if (!fused_d) Md.resize((size_t)ncr);
                    for (int64_t k = 0; k < ncr; ++k) {
                        const int32_t e = cr[(size_t)k].e;
                        if (!fused_g && !mat_load(m, L_name(L, "ffn_gate_exps.weight").c_str(), Mg[(size_t)k], terr, e)) { err = terr; return false; }
                        if (!fused_u && !mat_load(m, L_name(L, "ffn_up_exps.weight").c_str(), Mu[(size_t)k], terr, e)) { err = terr; return false; }
                        if (!fused_d && !mat_load(m, L_name(L, "ffn_down_exps.weight").c_str(), Md[(size_t)k], terr, e)) { err = terr; return false; }
                    }
                }

                // ---- P6e: GPU MoE at T>1 in the lent scratch slab ----
                // moe_gu_batch_submit takes ONE x for all n pairs, so it can
                // only express a shared input. Per token, its NU experts DO
                // share cur.at(t) -- exactly the decode case. So loop tokens
                // and submit NU pairs each. This does NOT remove the per-pair
                // dequant redundancy; it moves the work off the CPU. The
                // per-pair-x kernel is the follow-up if round-trip overhead
                // dominates.
                //
                // DEFAULT ON. Gated on the frozen 53-token parity, both arms:
                //   off  top1 MATCH  18/20  KL 0.051815  mass 99.9440%  PASS
                //   on   top1 MATCH  18/20  KL 0.052471  mass 99.9440%  PASS
                // KL +0.000656 (+1.3%), gate 0.060. NOT bit-exact -- fp32
                // order differs from the CPU path, so this ships on the KL
                // yardstick, never on a bit-identity claim.
                // The lent-window precondition was dropped 2026-12-04: the
                // grouped driver owns its pool. FNX_MOE_PF_GPU=0 restores CPU.
                // (pf_want itself moved ABOVE the classification - 2026-12-29.)
                bool pf_done = false;
                // g_moe_lent dropped 2026-12-04: the grouped driver owns its
                // pool and needs neither the slab, the cache nor the profile,
                // so chunks 0 and 6 can use it too. MEASURED: they were the
                // last two CPU chunks at 7483 and 5171 ms.
                // Verify keeps the cache resident, so the slab has ~0.67 MB
                // free and the grouped borrow cannot fit. Skip it instead of
                // failing 48 borrows and logging 48 lines per window.
                if (pf_want && ph != FwdPhase::Verify && T > 1 && ncr > 0 &&
                    tg && tu && tdn && tg->type == tu->type &&
                    tg->ne[0] == E && tg->ne[1] == FE &&
                    tu->ne[0] == E && tu->ne[1] == FE &&
                    tdn->ne[0] == FE && tdn->ne[1] == E &&
                    (int64_t)(T * NU) <= 0x7fffffff) {
                    // pk/pdk are KIND indices (0/1/2) for moe_gu_batch_submit
                    // and are still used by the dead per-token block below.
                    // moe_grouped_layer / gr_rb dispatch on RAW GGUF types
                    // (18/22/21/23 gate/up, 20/42 down). Passing the kind index
                    // made gr_rb return 0 and the call fail silently at its
                    // row-bytes guard: every layer logged alloc=1 then fell back.
                    // gu_ok admits 23 (IQ4_XS, L47) which moe_gu_kind rejects.
                    const int pk = moe_gu_kind(tg->type);
                    const int pdk = moe_dn_kind(tdn->type);
                    const int gty = (int)tg->type, dty = (int)tdn->type;
                    const bool gu_ok = gty == 18 || gty == 22 || gty == 21 || gty == 23;
                    const bool dn_ok = dty == 20 || dty == 42;
                    if (gu_ok && dn_ok && pdk >= 0 &&
                        cuda::moe_down_slice_bytes(pdk, E, FE)
                        == (int64_t)tdn->row_bytes * E &&
                        true) {   // slab unused: the grouped driver owns its pool
                        struct PfSlot { int g = -1, u = -1, d = -1; size_t bg = 0, bu = 0, bd = 0; };
                        std::vector<PfSlot> pfs((size_t)NX);
                        std::vector<int32_t> uploaded;
                        uploaded.reserve(active.size());
                        bool alloc_ok = true;
                        const size_t bg = (size_t)FE * tg->row_bytes;
                        const size_t bu = (size_t)FE * tu->row_bytes;
                        const size_t bd = (size_t)E * tdn->row_bytes;
                        {
                            // DISABLED 2026-12-04. This loop uploaded all ~333
                            // experts into the scratch slab, and moe_grouped_layer
                            // then uploaded the SAME 34 GB again into its own pool.
                            // MEASURED: moe plan 3354 ms/chunk of pure redundant
                            // PCIe, and nothing ever read the slab copy.
                            // The grouped driver owns its uploads.
                            SubNs _t(P_MOE_PLAN);
                            for (int32_t e : active) if (false) {
                                const uint8_t* pg = m.row(*tg, 0, e);
                                const uint8_t* pu = m.row(*tu, 0, e);
                                const uint8_t* pd = m.row(*tdn, 0, e);
                                if (!pg || !pu || !pd) { alloc_ok = false; break; }
                                PfSlot s; s.bg = bg; s.bu = bu; s.bd = bd;
                                s.g = cuda::moe_down_alloc((int64_t)bg);
                                if (s.g < 0) { alloc_ok = false; break; }
                                s.u = cuda::moe_down_alloc((int64_t)bu);
                                if (s.u < 0) {
                                    cuda::moe_down_free(s.g, (int64_t)bg);
                                    alloc_ok = false; break;
                                }
                                s.d = cuda::moe_down_alloc((int64_t)bd);
                                if (s.d < 0) {
                                    cuda::moe_down_free(s.g, (int64_t)bg);
                                    cuda::moe_down_free(s.u, (int64_t)bu);
                                    alloc_ok = false; break;
                                }
                                if (!cuda::moe_down_upload(s.g, pg, (int64_t)bg) ||
                                    !cuda::moe_down_upload(s.u, pu, (int64_t)bu) ||
                                    !cuda::moe_down_upload(s.d, pd, (int64_t)bd)) {
                                    cuda::moe_down_free(s.g, (int64_t)bg);
                                    cuda::moe_down_free(s.u, (int64_t)bu);
                                    cuda::moe_down_free(s.d, (int64_t)bd);
                                    alloc_ok = false; break;
                                }
                                pfs[(size_t)e] = s;
                                uploaded.push_back(e);
                            }
                        }
                        // ONE submit for the whole layer. Pair p IS router
                        // slot p: expert = sel[p], token = p/NU. So x is the
                        // entire cur block (nx=T rows) and ts[p]=p/NU.
                        // MEASURED with per-token submits: 24,576 round
                        // trips/chunk cost ~8.6 s of pure overhead and made
                        // the GPU path 1.8x SLOWER than CPU. This is 48.
                        // Grouped WMMA replaces the per-token submit path.
                        // cr is expert-major and ngpu==0 while lent, so
                        // cr[k].row == k and part is already in cr order.
                        bool run_ok = alloc_ok;
                        if (run_ok) {
                            std::vector<int32_t> ex((size_t)active.size());
                            std::vector<int32_t> cs((size_t)active.size() + 1);
                            std::vector<int32_t> tk((size_t)ncr);
                            for (size_t j = 0; j < active.size(); ++j) ex[j] = active[j];
                            cs[0] = 0;
                            for (size_t j = 0; j < active.size(); ++j)
                                cs[j + 1] = cs[j] + (int32_t)bucket[active[j]].size();
                            for (int64_t k = 0; k < ncr; ++k) tk[(size_t)k] = cr[(size_t)k].t;
                            // §23 row 1.2: the MMQ path REPLACES the grouped WMMA path
                            // completely (owner rule 2026-12-28): WMMA must not run at
                            // all, and a prefill-MoE failure is FATAL - no silent CPU
                            // fallback (it hides the bug and prints plausible tokens).
                            const bool mq_ok = cuda::moe_mmq_supported(gty, dty, E, FE);
                            if (!mq_ok) {
                                fprintf(stderr, "FATAL: prefill MoE (%d/%d) not MMQ-capable - "
                                        "WMMA path is disabled (row 1.2)\n", gty, dty);
                                fflush(stderr);
                                abort();
                            }
                            if (fnx_trc_on())
                                fprintf(stderr, "[TRC] moe_service walk-call L%u active=%d\n",
                                    L, (int)active.size());
                            // T4: per-expert resident-blob table for the MMQ
                            // (resb[e] = device address of the resident
                            // [gate|up|down] blob = the gate slot's address;
                            // 0 = not resident). Pure host map walk.
                            std::vector<uint64_t> resb;
                            if (g_moe_on) {
                                resb.assign((size_t)m.hp.n_expert, 0ull);
                                for (int32_t e = 0; e < (int32_t)m.hp.n_expert; ++e) {
                                    const MoeRes* r = moe_lookup((uint32_t)L, e);
                                    if (!r) continue;
                                    const int64_t og = cuda::moe_down_offset(r->g);
                                    if (og > 0) resb[(size_t)e] = (uint64_t)og;
                                }
                            }
                            if (fnx_trc_on())
                                fprintf(stderr, "[TRC] resb done n=%d calling mmq\n", (int)resb.size());
                            run_ok = cuda::moe_mmq_layer(gty, dty, E, FE,
                                m.row(*tg, 0, 0), m.row(*tu, 0, 0), m.row(*tdn, 0, 0),
                                (int64_t)FE * tg->row_bytes, (int64_t)FE * tu->row_bytes,
                                (int64_t)E * tdn->row_bytes,
                                ex.data(), (int)ex.size(), cs.data(),
                                resb.empty() ? nullptr : resb.data(),
                                cur.at(0), (int)T, tk.data(), ncr, part.at(0),
                                rowmap.data(), sw.data(), NU, acc.at(0));
                            if (!run_ok) {
                                cuda::moe_mmq_free();  // drop stale borrow
                                fprintf(stderr, "FATAL: moe_mmq_layer failed (T=%d ncr=%lld) - "
                                        "prefill MoE has no fallback (row 1.2)\n", T, (long long)ncr);
                                fflush(stderr);
                                abort();
                            }
                        }
                        if (false) {
                            const int64_t np = T * NU;
                            static std::vector<float> tmp;
                            static std::vector<int> gs2, us2, ds2, ts2;
                            if ((int64_t)tmp.size() < np * E) tmp.resize((size_t)(np * E));
                            if ((int64_t)gs2.size() < np) {
                                gs2.resize((size_t)np); us2.resize((size_t)np);
                                ds2.resize((size_t)np); ts2.resize((size_t)np);
                            }
                            for (int64_t p = 0; p < np; ++p) {
                                const int32_t e = sel[(size_t)p];
                                const PfSlot& s = pfs[(size_t)e];
                                gs2[(size_t)p] = s.g;
                                us2[(size_t)p] = s.u;
                                ds2[(size_t)p] = s.d;
                                ts2[(size_t)p] = (int)(p / NU);
                            }
                            {
                                SubNs _t(P_MOE_SUBMIT);
                                if (!cuda::moe_gu_batch_submit(pk, pdk,
                                    gs2.data(), us2.data(), ds2.data(), (int)np,
                                    E, FE, cur.at(0), tmp.data(),
                                    ts2.data(), T)) run_ok = false;
                            }
                            if (run_ok) {
                                SubNs _t(P_MOE_WAIT);
                                if (!cuda::moe_gu_batch_finish()) run_ok = false;
                            }
                            if (run_ok) {
                                for (int64_t p = 0; p < np; ++p) {
                                    float* dst = part.at(rowmap[(size_t)p]);
                                    const float* src = tmp.data() + (size_t)p * E;
                                    std::copy(src, src + E, dst);
                                }
                            }
                        }
                        // Free EVERY expert admitted this layer, including on
                        // partial failure, so the next layer starts clean.
                        for (int32_t e : uploaded) {
                            const PfSlot& s = pfs[(size_t)e];
                            cuda::moe_down_free(s.g, (int64_t)s.bg);
                            cuda::moe_down_free(s.u, (int64_t)s.bu);
                            cuda::moe_down_free(s.d, (int64_t)s.bd);
                        }
                        pf_done = run_ok;
                        if (pf_done) g_moe_gpu_count.fetch_add(ncr);
                        else LOGI("moe pf: L%u fell back to CPU (alloc=%d)", L, (int)alloc_ok);
                    }
                }

                // P6e-cpu: cr is built per expert, so consecutive rows share c.e.
                // At T=512 there are ~15 tokens per expert, so runs of 4 are the norm.
                // At T=1 every run is length 1 and this path is inert.
                //
                // DEFAULT ON 2026-12-03. Runtime bit-pattern self-check OK
                // (type=18), and tf KL 0.007455 / RMS 0.050234 / 32-32 top-1
                // are IDENTICAL to six digits with x4 off -- bit-exact
                // end-to-end, not just on the probe. moe A 12529 -> 5629 ms
                // (2.23x), moe total -42.2%, prefill 224.9 -> 179.2 s.
                // Process CPU time -68.7 s confirms real work removed.
                // FNX_MOE_X4=0 restores the single-x path.
                static const bool x4want = [] {
                    const char* e = getenv("FNX_MOE_X4");
                    return !(e && e[0] == '0');
                    }();
                // !pf_done REQUIRED (like b4on below): with the MMQ path (row 1.2)
                // the prefill CPU MoE phases never run, so the x4 verify would
                // just read weights and log for nothing.
                bool x4on = x4want && !pf_done && fused_g && fused_u && ncr >= 4 &&
                    vec_dot_fused_x4_supported(tg->type, E) &&
                    vec_dot_fused_x4_supported(tu->type, E);
                if (x4on) {
                    // ONE-TIME bit-pattern verify on real weights and real activations.
                    // Main thread only, before parallel_for. Same discipline as r_verify_exact.
                    // KEYED BY TYPE: 18/21/22 share iq8_x4 but each has its own
                    // index math transcribed separately, so a single flag would
                    // verify IQ3_XXS on layer 0 and trust it for IQ3_S layers.
                    static int  aver[64];
                    static bool aver_init = false;
                    if (!aver_init) {
                        aver_init = true;
                        for (int i = 0; i < 64; ++i) aver[i] = -1;
                    }
                    const int at = (tg->type < 64u) ? (int)tg->type : 63;
                    if (aver[at] < 0) {
                        aver[at] = 0;
                        for (int64_t k = 0; k + 4 <= ncr; ++k) {
                            if (cr[k].e != cr[k + 1].e || cr[k].e != cr[k + 2].e ||
                                cr[k].e != cr[k + 3].e) continue;
                            const float* xs[4] = { cur.at(cr[k].t), cur.at(cr[k + 1].t),
                                                   cur.at(cr[k + 2].t), cur.at(cr[k + 3].t) };
                            bool ok = true;
                            for (int64_t r = 0; r < FE && ok; r += 37) {
                                float a[4] = { 0,0,0,0 }, b4[4] = { 0,0,0,0 };
                                for (int j = 0; j < 4; ++j)
                                    ok = ok && fused_dot(tg->type, m.row(*tg, r, cr[k + j].e), xs[j], E, a[j]);
                                ok = ok && vec_dot_fused_x4(tg->type, m.row(*tg, r, cr[k].e),
                                    xs[0], xs[1], xs[2], xs[3], E, b4);
                                for (int j = 0; j < 4 && ok; ++j) {
                                    uint32_t ba = 0, bb = 0;
                                    std::memcpy(&ba, &a[j], 4); std::memcpy(&bb, &b4[j], 4);
                                    if (ba != bb) ok = false;
                                }
                            }
                            aver[at] = ok ? 1 : 0;
                            LOGI("moe x4: bit-exact self-check %s (type=%u)",
                                ok ? "OK" : "FAILED -> disabled", (unsigned)tg->type);
                            break;
                        }
                    }
                    if (aver[at] != 1) x4on = false;
                }
                // Phase A: gate + up + SwiGLU. Contiguous row block per thread.
                auto phaseA = [&](int tid, int nth) {
                    const int64_t r0 = (FE * tid) / nth, r1 = (FE * (tid + 1)) / nth;
                    if (r0 >= r1) return;
                    const int64_t nb = r1 - r0;
                    // 4 columns' worth of per-thread scratch; single path uses slot 0.
                    std::vector<float> gb((size_t)nb * 4), ub((size_t)nb * 4);
                    int64_t k = 0;
                    while (k < ncr) {
                        if (bad.load(std::memory_order_relaxed)) return;
                        int64_t ke = k + 1;
                        while (ke < ncr && cr[(size_t)ke].e == cr[(size_t)k].e) ++ke;
                        if (x4on) {
                            for (; k + 4 <= ke; k += 4) {
                                const float* xs[4] = { cur.at(cr[(size_t)k].t),     cur.at(cr[(size_t)k + 1].t),
                                                       cur.at(cr[(size_t)k + 2].t), cur.at(cr[(size_t)k + 3].t) };
                                const int32_t e0 = cr[(size_t)k].e;
                                for (int64_t r = r0; r < r1; ++r) {
                                    const int64_t j = r - r0;
                                    float g4[4] = { 0,0,0,0 }, u4[4] = { 0,0,0,0 };
                                    if (!vec_dot_fused_x4(tg->type, m.row(*tg, r, e0),
                                        xs[0], xs[1], xs[2], xs[3], E, g4) ||
                                        !vec_dot_fused_x4(tu->type, m.row(*tu, r, e0),
                                            xs[0], xs[1], xs[2], xs[3], E, u4)) {
                                        bad.store(true); return;
                                    }
                                    for (int q = 0; q < 4; ++q) {
                                        gb[(size_t)q * nb + j] = g4[q];
                                        ub[(size_t)q * nb + j] = u4[q];
                                    }
                                }
                                for (int q = 0; q < 4; ++q)
                                    swiglu_block(hb.at(k + q) + r0,
                                        gb.data() + (size_t)q * nb,
                                        ub.data() + (size_t)q * nb, nb);
                            }
                        }
                        for (; k < ke; ++k) {
                            if (bad.load(std::memory_order_relaxed)) return;
                            const CpuRow& c = cr[(size_t)k];
                            const float* x = cur.at(c.t);
                            float* hv = hb.at(k);
                            for (int64_t r = r0; r < r1; ++r) {
                                const int64_t j = r - r0;
                                float g = 0.f, u = 0.f;
                                bool ok = true;
                                if (fused_g) ok = fused_dot(tg->type, m.row(*tg, r, c.e), x, E, g);
                                else         g = (float)dot(Mg[(size_t)k].row(r), x, E);
                                if (ok) {
                                    if (fused_u) ok = fused_dot(tu->type, m.row(*tu, r, c.e), x, E, u);
                                    else         u = (float)dot(Mu[(size_t)k].row(r), x, E);
                                }
                                if (!ok) { bad.store(true); return; }
                                gb[(size_t)j] = g;
                                ub[(size_t)j] = u;
                            }
                            swiglu_block(hv + r0, gb.data(), ub.data(), nb);
                        }
                    }
                    };
                if (!pf_done) { SubNs _t(P_MOE_A); if (ncr) parallel_for(nt, phaseA); }
                if (bad.load()) { err = "moe gate/up row failed"; return false; }

                // ---- P6e-cpu phase B: one down-row decode, four hv vectors ----
                // cr is built per expert, so consecutive rows share c.e --
                // the same property phase A uses. hb was fully written by
                // phase A above. Formats here are IQ4_NL (20) and Q2_0 (42):
                // two DIFFERENT kernels, so the verify is keyed BY TYPE.
                // DEFAULT ON 2026-12-03. Per-type bit-pattern self-checks OK
                // for BOTH down kernels (20 IQ4_NL, 42 Q2_0). tf 32/32,
                // RMS 0.050234, KL 0.007455 identical to six digits with
                // dn4 off. moe B 4029.6 -> 1933.7 ms (2.08x); process CPU
                // -22.6 s vs 2.096 s x 11 threads = 23.05 s (ratio 0.98).
                // FNX_MOE_DN4=0 restores the single-x down path.
                static const bool b4want = [] {
                    const char* e = getenv("FNX_MOE_DN4");
                    return !(e && e[0] == '0');
                    }();
                bool b4on = b4want && !pf_done && fused_d && ncr >= 4 &&
                    vec_dot_fused_dn4_supported(tdn->type, FE);
                // !pf_done is REQUIRED: the verify reads hb.at(k), which only
                // phase A writes. With the GPU path replacing phase A, hb is
                // uninitialised and the compare would fail spuriously and
                // disable dn4 for the whole process.
                if (b4on) {
                    static int  bver[64];
                    static bool bver_init = false;
                    if (!bver_init) {
                        bver_init = true;
                        for (int i = 0; i < 64; ++i) bver[i] = -1;
                    }
                    const int tt = (tdn->type < 64u) ? (int)tdn->type : 63;
                    if (bver[tt] < 0) {
                        bver[tt] = 0;
                        for (int64_t k = 0; k + 4 <= ncr; ++k) {
                            if (cr[(size_t)k].e != cr[(size_t)k + 1].e ||
                                cr[(size_t)k].e != cr[(size_t)k + 2].e ||
                                cr[(size_t)k].e != cr[(size_t)k + 3].e) continue;
                            const float* hs[4] = { hb.at(k),     hb.at(k + 1),
                                                   hb.at(k + 2), hb.at(k + 3) };
                            bool ok = true;
                            for (int64_t r = 0; r < E && ok; r += 211) {
                                float a[4] = { 0,0,0,0 }, b4[4] = { 0,0,0,0 };
                                for (int j = 0; j < 4; ++j)
                                    ok = ok && fused_dot(tdn->type,
                                        m.row(*tdn, r, cr[(size_t)k + j].e),
                                        hs[j], FE, a[j]);
                                ok = ok && vec_dot_fused_dn4(tdn->type,
                                    m.row(*tdn, r, cr[(size_t)k].e),
                                    hs[0], hs[1], hs[2], hs[3], FE, b4);
                                for (int j = 0; j < 4 && ok; ++j) {
                                    uint32_t ba = 0, bb = 0;
                                    std::memcpy(&ba, &a[j], 4);
                                    std::memcpy(&bb, &b4[j], 4);
                                    if (ba != bb) ok = false;
                                }
                            }
                            bver[tt] = ok ? 1 : 0;
                            LOGI("moe dn4: bit-exact self-check %s (type=%u)",
                                ok ? "OK" : "FAILED -> disabled",
                                (unsigned)tdn->type);
                            break;
                        }
                    }
                    if (bver[tt] != 1) b4on = false;
                }
                // Phase B: down projection straight into the slot's output row.
                auto phaseB = [&](int tid, int nth) {
                    const int64_t r0 = (E * tid) / nth, r1 = (E * (tid + 1)) / nth;
                    if (r0 >= r1) return;
                    int64_t k = 0;
                    while (k < ncr) {
                        if (bad.load(std::memory_order_relaxed)) return;
                        int64_t ke = k + 1;
                        while (ke < ncr && cr[(size_t)ke].e == cr[(size_t)k].e) ++ke;
                        if (b4on) {
                            for (; k + 4 <= ke; k += 4) {
                                const float* hs[4] = { hb.at(k),     hb.at(k + 1),
                                                       hb.at(k + 2), hb.at(k + 3) };
                                float* pv[4] = {
                                    part.at(cr[(size_t)k].row),
                                    part.at(cr[(size_t)k + 1].row),
                                    part.at(cr[(size_t)k + 2].row),
                                    part.at(cr[(size_t)k + 3].row) };
                                const int32_t e0 = cr[(size_t)k].e;
                                for (int64_t r = r0; r < r1; ++r) {
                                    float s4[4] = { 0,0,0,0 };
                                    if (!vec_dot_fused_dn4(tdn->type,
                                        m.row(*tdn, r, e0),
                                        hs[0], hs[1], hs[2], hs[3], FE, s4)) {
                                        bad.store(true); return;
                                    }
                                    pv[0][r] = s4[0]; pv[1][r] = s4[1];
                                    pv[2][r] = s4[2]; pv[3][r] = s4[3];
                                }
                            }
                        }
                        for (; k < ke; ++k) {
                            if (bad.load(std::memory_order_relaxed)) return;
                            const CpuRow& c = cr[(size_t)k];
                            const float* hv = hb.at(k);
                            float* pv = part.at(c.row);
                            for (int64_t r = r0; r < r1; ++r) {
                                float s = 0.f;
                                bool ok = true;
                                if (fused_d) ok = fused_dot(tdn->type, m.row(*tdn, r, c.e), hv, FE, s);
                                else         s = (float)dot(Md[(size_t)k].row(r), hv, FE);
                                if (!ok) { bad.store(true); return; }
                                pv[r] = s;
                            }
                        }
                    }
                    };
                if (!pf_done) {
                    SubNs _t(P_MOE_B);
                    if (ncr) parallel_for(nt, phaseB);
                    // CPU-executed work only. Residual bias: experts the PCIe
                    // tier streamed are still in active_cpu, so this overcounts
                    // by the streamed set at T=1.
                    g_moe_cpu_bytes.fetch_add(moe_by);
                }
                if (bad.load()) { err = "moe down row failed"; return false; }
                if (fused_d) g_moe_fused_count.fetch_add(ncr);
                else         g_moe_cpu_count.fetch_add(ncr);

                // ---- collect the GPU batch (ran concurrently with phases A/B) ----
                if (ngpu > 0) {
                    {
                        SubNs _t(P_MOE_WAIT);
                        if (!cuda::moe_gu_batch_finish()) gpu_ok = false;
                    }
                    if (gpu_ok) {
                        // already in place: D2H wrote part rows [0,ngpu)
                        g_moe_gpu_count.fetch_add(ngpu);
                    }
                    else {
                        for (int i = 0; i < ngpu && !bad.load(); ++i) {
                            const size_t row = gslot[i];
                            const int32_t t = (int32_t)(row / NU), sl = (int32_t)(row % NU);
                            const int32_t e = sel[(size_t)t * NU + sl];
                            const float* x = cur.at(t);
                            std::vector<float> h((size_t)FE);
                            for (int64_t r = 0; r < FE; ++r) {
                                float g = 0.f, u = 0.f;
                                if (!fused_dot(tg->type, m.row(*tg, r, e), x, E, g)) { bad.store(true); break; }
                                if (!fused_dot(tu->type, m.row(*tu, r, e), x, E, u)) { bad.store(true); break; }
                                h[(size_t)r] = silu(g) * u;
                            }
                            float* a = part.at((size_t)i);
                            for (int64_t r = 0; r < E && !bad.load(); ++r) {
                                float s = 0.f;
                                if (!fused_dot(tdn->type, m.row(*tdn, r, e), h.data(), FE, s)) { bad.store(true); break; }
                                a[r] = s;
                            }
                            g_moe_cpu_count.fetch_add(1);
                        }
                        if (bad.load()) { err = "moe GPU fallback failed"; return false; }
                    }
                }

                // collect the async shared-expert GEMV (awaited by the batch sync when
                // ngpu > 0; otherwise this does the stream wait itself)
                {
                    SubNs _t(P_MOE_WAIT);
                    if (sh_async && !cuda::native_gemv_finish()) sh_async = false;
                }
                // fixed-order reduction over router slots (deterministic)
                {
                    SubNs _t(P_MOE_REDUCE);
                    // BIT-EXACT: each t owns acc.at(t) exclusively, part/sw/rowmap
                    // are read-only, and each row's k-ascending then j-ascending
                    // order is untouched. Only the t partition changes.
                    // MEASURED single-threaded: reduce 293.5 ms/chunk, ~1.9 s of
                    // prefill. T>=64 guard keeps decode (T=1, 0.7 ms) inline --
                    // a pool dispatch there costs more than the work.
                    auto reduce_rows = [&](int tid, int nth) {
                        const int64_t t0 = (T * tid) / nth, t1 = (T * (tid + 1)) / nth;
                        for (int64_t t = t0; t < t1; ++t) {
                            float* dst = acc.at(t);
                            for (int64_t k = 0; k < NU; ++k) {
                                const float* src = part.at(rowmap[(size_t)t * NU + k]);
                                const float  w = sw[(size_t)(t * NU + k)];
                                for (int64_t j = 0; j < E; ++j) dst[j] += w * src[j];
                            }
                        }
                        };
                    // pf_done => moe_grouped_layer already reduced on device,
                    // bit-exactly, and wrote acc directly.
                    if (!pf_done) {
                        if (T >= 64) parallel_for(nt, reduce_rows);
                        else reduce_rows(0, 1);
                    }
                }
                {
                    const int64_t _mel = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - _moe_t0).count();
                    g_ns_moe.fetch_add(_mel);
                    if (--g_span_depth == 0) g_ns_covered.fetch_add(_mel);
                }

                // shared expert (main thread only: gemv_gpu shared scratch)
                {
                    SubNs _t(P_SHEXP);
                    // P6e: batch the down projection over T. Kind 6 (IQ4_NL) has
                    // no T-kernel, so multi_t uses the per-column launch_kind_r
                    // fallback -- the SAME kernel and order nat_run uses. The
                    // saving is one H2D/D2H/sync per tile instead of per token.
                    // T==1 keeps the measured async submit path untouched.
                    static int shexp_mt = -1;
                    if (shexp_mt < 0) {
                        const char* e = getenv("FNX_SHEXP_MT");
                        // DEFAULT ON 2026-12-03. Bit-exact: 32/32, RMS 0.050234,
                        // KL 0.007455 identical. groups +3072 = 48x64.
                        // shexp sub-timer 1557.6 -> 893.9 ms (-42.6%),
                        // dense 9124.7 -> 8409.9 (-7.8%), prefill -> 139.7 s.
                        // FNX_SHEXP_MT=0 restores the per-token path.
                        shexp_mt = (e && e[0] == '0') ? 0 : 1;
                    }
                    const bool sh_batch = (T > 1 && !sh_async && shexp_mt);
                    static Act sh_hb, sh_ob;   // grow-only; every element written first
                    std::vector<float> h((size_t)FS), o((size_t)E);
                    if (sh_batch) {
                        sh_hb.alloc_nz(T, FS);
                        sh_ob.alloc_nz(T, E);
                        // REVERTED 2026-12-04. Measured gain only 18.5 ms/chunk
                        // (not the 87 estimated), and the dispatch wakes a pool
                        // that slept through the ~3.5 s GPU MoE. See the
                        // moe-reduce note: wake cost exceeded work saved.
                        for (int64_t t = 0; t < T; ++t) {
                            const float* gp = shg.at(t);
                            const float* up = shu.at(t);
                            float* hp2 = sh_hb.at(t);
                            for (int64_t j = 0; j < FS; ++j) hp2[j] = silu(gp[j]) * up[j];
                        }
                        const std::string dn = L_name(L, "ffn_down_shexp.weight");
                        float* dy = sh_ob.at(0);
                        const int64_t dys = E;
                        // P6d coverage: this site never attempted the FP16
                        // cuBLAS GEMM -- only 2 of 6 dense sites do, hence
                        // gemm_t 120 calls vs multi_t 61488 tiles at T=2048.
                        // shexp down is a plain projection into the residual
                        // (no selection depends on it), so it is the safest
                        // first candidate. DEFAULT OFF; gate on KL + top-1.
                        // DEFAULT ON 2026-12-13. Clean A/B, chunk 2048, 3416 tok:
                        //   dense 44488.6 -> 40493.2 ms (-9.0%)
                        //   prefill wall 67254.4 -> 63363.5 ms (-5.8%), 50.8 -> 53.9 t/s
                        //   multi_t tiles 61488 -> 40992 (-33%); gemm_t 120 -> 216
                        //   greedy ids IDENTICAL (1596 1144 4087 1156 579 3296 25 328)
                        // shexp down is a plain projection into the residual -- no
                        // selection depends on it. FNX_GEMM_T_SHEXP=0 restores.
                        static int gt_sh = -1;
                        if (gt_sh < 0) {
                            const char* e = getenv("FNX_GEMM_T_SHEXP");
                            gt_sh = (e && e[0] == '0') ? 0 : 1;
                        }
                        if (gt_sh && T > 1)
                            gemv_gpu_group_t(m, &dn, 1, sh_hb.at(0), FS, &dy, &dys, (int)T, err);
                        else
                            gemv_gpu_multi_t(m, &dn, 1, sh_hb.at(0), FS, &dy, &dys, (int)T, err);
                    }
                    for (int64_t t = 0; t < T; ++t) {
                        const float* op;
                        if (sh_async) {
                            op = sh_o.data();   // T==1: already ran async, collected above
                        }
                        else if (sh_batch) {
                            op = sh_ob.at(t);
                        }
                        else {
                            const float* gp = shg.at(t);
                            const float* up = shu.at(t);
                            for (int64_t j = 0; j < FS; ++j) h[j] = silu(gp[j]) * up[j];
                            gemv_gpu(m, L_name(L, "ffn_down_shexp.weight"), h.data(), o.data(), err);
                            op = o.data();
                        }
                        const float sg = sig((float)dot(rsh.data(), cur.at(t), E));
                        for (int64_t j = 0; j < E; ++j) acc.at(t)[j] += sg * op[j];
                    }
                }
                {
                    SubNs _c(P_COPY);
                    for (int64_t t = 0; t < T; ++t) std::copy(acc.at(t), acc.at(t) + E, blk.at(t));
                }
                if (cfg.verbose)
                    LOGI("fwd: L%u %s  moe experts=%zu/%lld gpu=%d cpu=%lld", L,
                hp.is_full_attn(L) ? "QSA" : "GDN",
                        active.size(), (long long)NX, ngpu, (long long)ncr);
                return true;
            };
        // P11-D D10b (C3b): the layer loop is also the whole-step graph's capture
        // walk. Wrapping it in a lambda keeps ONE copy of the loop for the eager
        // path, the capture walk, and (recorded) the replay. A `return false`
        // inside aborts the walk/step exactly as before.
        // D10b diagnostics: during the capture walk a forbidden op poisons the
        // stream capture; the first later launch reports the stale error far
        // from its cause. Check the flag at every stage boundary while
        // capturing so the refusal names the exact stage and layer.
        auto capchk = [&](const char* stage, uint32_t L) -> bool {
            if (!cuda::step_capture_active()) return true;
            // D10b diagnostics: a sticky flag only surfaces at the NEXT call,
            // far from the call that invalidated the capture. Query the capture
            // itself so the stage check right after the illegal op names it.
            const cudaError_t ce = cudaGetLastError();
            cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
            unsigned long long cid = 0;
            const cudaError_t qe = cudaStreamGetCaptureInfo(
                cuda::native_stream(), &cst, &cid);
            if (ce != cudaSuccess) {
                err = "capture sticky at L" + std::to_string((int)L) + " " + stage
                    + ": " + cudaGetErrorName(ce)
                    + " (capture state=" + std::to_string((int)cst) + ")";
                return false;
            }
            if (qe != cudaSuccess || cst != cudaStreamCaptureStatusActive) {
                err = "capture INVALIDATED at L" + std::to_string((int)L) + " " + stage
                    + ": q=" + cudaGetErrorName(qe)
                    + " state=" + std::to_string((int)cst);
                LOGE("capchk FAIL at L%u stage=%s state=%d lasterr=%s", L,
                    stage, (int)cst, cudaGetErrorName(ce));
                return false;
            }
            if (L == 0) LOGI("capchk ok: %s L0", stage);
            return true;
        };
        // P11-G: the MoE half INSIDE the graph - the token-graph form of the
        // reference engine's per-layer graph (session_run_token). Router +
        // shared-expert projections come from the same batched group GEMV the
        // host path uses (ffn_gate_inp_shexp's host dot(rsh,cur) becomes a
        // 1-row GEMV); the device plan kernel decides tiers from the residency
        // tables, the doorbell publishes the picks, and the tier nodes run
        // resident GEMVs, staged-slot GEMVs and CPU-mailbox rows in order.
        // All-resident layers never wake the host; anything else is served
        // through the pinned mailbox (see mg_service below).
        auto moe_graph_body = [&](uint32_t L) -> bool {
            const int64_t E = hp.n_embd;
            if (!cuda::mg_armed()) {
                err = "graph-moe: device tables not armed (moe cache not built)";
                return false;
            }
            const float* d_cur = cuda::rc_cur_dev();
            if (!d_cur) {
                err = "graph-moe: no device cur row L" + std::to_string((int)L);
                return false;
            }
            const int64_t NX = hp.n_expert, FSH = hp.n_ff_shexp;
            int sl[4], kd[4]; int64_t rr[4], cc[4];
            const int64_t want_rows[4] = { NX, 1, FSH, FSH };
            const char* nm[4] = { "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
                "ffn_gate_shexp.weight", "ffn_up_shexp.weight" };
            float* dys[4] = { cuda::mg_logits(), cuda::mg_shlogit(),
                cuda::mg_shg(), cuda::mg_shu() };
            for (int i = 0; i < 4; ++i) {
                NativeEntry ne;
                if (!native_resolve(m, L_name(L, nm[i]), ne)) {
                    err = std::string("graph-moe: cannot resolve ") + nm[i]
                        + " L" + std::to_string((int)L);
                    return false;
                }
                sl[i] = ne.slot; kd[i] = ne.kind; rr[i] = ne.rows; cc[i] = ne.cols;
                if (rr[i] != want_rows[i] || cc[i] != hp.n_embd) {
                    err = std::string("graph-moe: shape mismatch on ") + nm[i]
                        + " L" + std::to_string((int)L);
                    return false;
                }
            }
            if (vwWin) {
                // P11-H: window MoE body. Same node ORDER as the T=1 body
                // (plan+doorbell, shared chain, wait(A)/plan/stage, resident
                // GEMVs, staged GEMVs, CPU-row copies, combine); every row
                // slice lives in moe_graph's window scratch, so all pointers
                // baked at capture stay valid at replay.
                const int64_t NXw = hp.n_expert;
                const int64_t NUw = hp.n_expert_used;
                const int64_t FEw = hp.n_ff_exp;
                if (!cuda::mg_w_ready()) {
                    err = "moe-w: window scratch not armed L" + std::to_string((int)L);
                    return false;
                }
                for (int64_t r = 0; r < T; ++r) {
                    float* dyw[4] = {
                        cuda::mg_w_logits() + (size_t)r * (size_t)NXw,
                        cuda::mg_w_shlogit() + r,
                        cuda::mg_w_shg() + (size_t)r * (size_t)FEw,
                        cuda::mg_w_shu() + (size_t)r * (size_t)FEw };
                    if (!cuda::native_gemv_group_dev(4, sl, kd, rr, cc,
                            d_cur + (size_t)r * (size_t)E, dyw)) {
                        err = "moe-w: router/shared GEMV refused L" + std::to_string((int)L);
                        return false;
                    }
                    if (!cuda::native_router_top10_row(dyw[0],
                            cuda::mg_w_ids_i() + (size_t)r * (size_t)NUw,
                            cuda::mg_w_w() + (size_t)r * (size_t)NUw)) {
                        err = "moe-w: device router refused L" + std::to_string((int)L);
                        return false;
                    }
                }
                if (!cuda::mg_w_plan((int)L, d_cur, (int)T)) {
                    err = "moe-w: window plan refused L" + std::to_string((int)L);
                    return false;
                }
                if (!cuda::mg_w_sh_swiglu((int)T)) {
                    err = "moe-w: shared swiglu refused L" + std::to_string((int)L);
                    return false;
                }
                NativeEntry ne2w;
                if (!native_resolve(m, L_name(L, "ffn_down_shexp.weight"), ne2w) ||
                    ne2w.rows != E || ne2w.cols != FSH) {
                    err = "moe-w: ffn_down_shexp shape L" + std::to_string((int)L);
                    return false;
                }
                {
                    int sl1w[1] = { ne2w.slot }; int kd1w[1] = { ne2w.kind };
                    int64_t rr1w[1] = { ne2w.rows }, cc1w[1] = { ne2w.cols };
                    for (int64_t r = 0; r < T; ++r) {
                        float* dys1w[1] = { cuda::mg_w_sho() + (size_t)r * (size_t)E };
                        if (!cuda::native_gemv_group_dev(1, sl1w, kd1w, rr1w, cc1w,
                                cuda::mg_w_shh() + (size_t)r * (size_t)FEw, dys1w)) {
                            err = "moe-w: down_shexp GEMV refused L" + std::to_string((int)L);
                            return false;
                        }
                    }
                    const ModelSpec::Tensor* tgw =
                        m.find(L_name(L, "ffn_gate_exps.weight").c_str());
                    const ModelSpec::Tensor* tuw = m.find(L_name(L, "ffn_up_exps.weight").c_str());
                    const ModelSpec::Tensor* tdw =
                        m.find(L_name(L, "ffn_down_exps.weight").c_str());
                    const int gukw = (tgw && tuw) ? moe_gu_kind(tuw->type) : -1;
                    const int mokw = tdw ? moe_dn_kind(tdw->type) : -1;
                    if (!tgw || !tuw || !tdw || gukw < 0 || mokw < 0) {
                        err = "moe-w: expert tensor kinds L" + std::to_string((int)L);
                        return false;
                    }
                    if (!cuda::mg_w_tiers((int)L, d_cur, gukw, mokw, (int)T)) {
                        err = "moe-w: tier nodes refused L" + std::to_string((int)L);
                        return false;
                    }
                    for (int64_t r = 0; r < T; ++r) {
                        if (!cuda::mg_w_combine((int)r,
                                cuda::rc_blk_dev() + (size_t)r * (size_t)E,
                                cuda::mg_w_w() + (size_t)r * (size_t)NUw)) {
                            err = "moe-w: combine write refused L" + std::to_string((int)L);
                            return false;
                        }
                    }
                    if (!capchk("after moe-graph-w", L)) return false;
                    return true;
                }
            }
            if (cuda::mg_verify_on() && !cuda::mg_record_xpre((int)L, d_cur, 0)) {
                err = "graph-moe: x0 record refused"; return false;
            }
            if (!cuda::native_gemv_group_dev(4, sl, kd, rr, cc, d_cur, dys)) {
                err = "graph-moe: router/shared group GEMV refused L" + std::to_string((int)L);
                return false;
            }
            if (cuda::mg_verify_on() && !cuda::mg_record_xpre((int)L, d_cur, 1)) {
                err = "graph-moe: x1 record refused"; return false;
            }
            if (!cuda::native_router_top10_dev(cuda::mg_logits())) {
                err = "graph-moe: device router refused L" + std::to_string((int)L);
                return false;
            }
            const ModelSpec::Tensor* tg = m.find(L_name(L, "ffn_gate_exps.weight").c_str());
            const ModelSpec::Tensor* tu = m.find(L_name(L, "ffn_up_exps.weight").c_str());
            const ModelSpec::Tensor* td = m.find(L_name(L, "ffn_down_exps.weight").c_str());
            if (!tg || !tu || !td || tg->type != tu->type) {
                err = "graph-moe: expert tensors unresolved L" + std::to_string((int)L);
                return false;
            }
            const int guk = moe_gu_kind(tg->type), mok = moe_dn_kind(td->type);
            if (guk < 0 || mok < 0) {
                err = "graph-moe: expert type not graph-capable L" + std::to_string((int)L);
                return false;
            }
            // device plan + doorbell (all-resident layers never wake the
            // host; the rest publish ids/x to the pinned mailbox now, so the
            // CPU tier starts while the shared chain still runs below).
            if (!cuda::mg_resplan_pub((int)L, d_cur)) {
                err = "graph-moe: plan/doorbell refused L" + std::to_string((int)L);
                return false;
            }
            if (cuda::mg_verify_on() && !cuda::mg_record_xpre((int)L, d_cur, 2)) {
                err = "graph-moe: xpre record refused";
                return false;
            }
            cuda::mg_arm_dbhash((int)L);
            if (!cuda::mg_step_sh_swiglu()) {
                err = "graph-moe: shared swiglu refused L" + std::to_string((int)L);
                return false;
            }
            NativeEntry ne2;
            if (!native_resolve(m, L_name(L, "ffn_down_shexp.weight"), ne2)) {
                err = "graph-moe: cannot resolve ffn_down_shexp L" + std::to_string((int)L);
                return false;
            }
            if (ne2.rows != E || ne2.cols != FSH) {
                err = "graph-moe: ffn_down_shexp shape L" + std::to_string((int)L);
                return false;
            }
            {
                int sl1[1] = { ne2.slot }; int kd1[1] = { ne2.kind };
                int64_t rr1[1] = { ne2.rows }, cc1[1] = { ne2.cols };
                float* dys1[1] = { cuda::mg_sho() };
                if (!cuda::native_gemv_group_dev(1, sl1, kd1, rr1, cc1, cuda::mg_shh(), dys1)) {
                    err = "graph-moe: down_shexp GEMV refused L" + std::to_string((int)L);
                    return false;
                }
            }
            // MoE tiers, in-graph and plan-bounded: wait(flagA)+plan copy,
            // resident GEMVs, wait(flagB), staged GEMVs, wait(flagR), CPU
            // row copy. Every wait is bounded and fails closed via flagE.
            if (!cuda::mg_moe_tiers((int)L, d_cur, guk, mok)) {
                err = "graph-moe: tier nodes refused L" + std::to_string((int)L);
                return false;
            }
            if (!cuda::mg_step_combine(cuda::rc_blk_dev(),
                (const float*)cuda::native_router_dev_weights())) {
                err = "graph-moe: combine write refused L" + std::to_string((int)L);
                return false;
            }
            // FNX_MG_VERIFY: record this layer's inputs/outputs for the
            // one-shot host cross-check (no-op unless armed; moe_graph.cuh).
            if (cuda::mg_verify_on()
                && !cuda::mg_record_capture((int)L, d_cur, cuda::rc_blk_dev(), err)) {
                err += " L" + std::to_string((int)L);
                return false;
            }
            if (!capchk("after moe-graph", L)) return false;
            return true;
        };
        // P11-G: the host half of the token graph (Strata session_run_token's
        // pool_fn / expert_pool_dispatch, in our mechanism's shapes): for a
        // serviced layer, classify picks with the SAME residency tables the
        // device used, fill the mailbox plan, upload the staged share
        // (pcie-frac policy, hot-arena-first source order), compute the CPU
        // rows through the proven fused-dot path, and raise the flags in
        // order. The graph's wait nodes order everything against the GPU.
        auto mg_service = [&](int L, std::string& serr) -> bool {
            // P11-G5 (Strata pool.cpp keeps its expert pool hot between
            // layers): re-arm the pool hot-hold every layer so the CPU-row
            // jobs never pay a condvar wake (2-20 ms/layer measured). The
            // hold must exceed the INTER-WINDOW gap, not just the window's
            // own jobs: a window starts ~1.5 ms (arrive) + its own work
            // (~1-3 ms) after the previous arm, so a 3 ms deadline expired
            // just before each next window and workers parked every layer
            // (measured work=1.6 ms/window vs ~0.4 ms of actual row jobs).
            // 20 ms covers normal gaps and jitter, continuous decode stays
            // hot across token boundaries; idle decode parks after 20 ms.
            pool_keep_hot(20000);
            const int64_t NXl = hp.n_expert;
            const int K = (int)hp.n_expert_used;
            const int64_t FSH = hp.n_ff_shexp;
            (void)FSH;
            const ModelSpec::Tensor* tg = m.find(L_name((uint32_t)L, "ffn_gate_exps.weight").c_str());
            const ModelSpec::Tensor* tu = m.find(L_name((uint32_t)L, "ffn_up_exps.weight").c_str());
            const ModelSpec::Tensor* td = m.find(L_name((uint32_t)L, "ffn_down_exps.weight").c_str());
            const int guk = tg ? moe_gu_kind(tg->type) : -1;
            const int gdk = td ? moe_dn_kind(td->type) : -1;
            if (!tg || !tu || !td || guk < 0 || gdk < 0) {
                serr = "graph-svc: expert tensors L" + std::to_string(L);
                return false;
            }
            const auto tSvc0 = std::chrono::steady_clock::now();
            const int rc = cuda::mg_svc_arrive(L, serr);
            const auto tSvc1 = std::chrono::steady_clock::now();
            g_mgSvcArrNS.fetch_add(
                (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                    tSvc1 - tSvc0).count(), std::memory_order_relaxed);
            if (rc < 0) return false;
            if (cuda::mg_verify_on()) g_mgSvcDbg.store(true, std::memory_order_relaxed);
            if (rc == 0) {
                const double waitMs = std::chrono::duration<double, std::milli>(
                    tSvc1 - tSvc0).count();
                if (waitMs > 500.0)
                    LOGI("graph-svc: layer %d device-SKIPPED but arrive waited %.1f ms",
                        L, waitMs);
                return true;
            }   // all-resident: the device decided it
            // SNAPSHOT the mailbox payload (2026-12-24): the graph races
            // ahead through resident/skipped layers, and the NEXT layer's
            // doorbell overwrites mb->ids/mb->x while this thread is still
            // classifying and running fused_dot on them (device pinned
            // writes have no ordering vs host reads). That tore x mid-row
            // and shifted the CPU-tier rows by ~1e-3 (mg-verify tier
            // attribution: cpu rows the ONLY wrong tier). Copy once, use
            // the copy.
            int32_t idsL[16];   // MG_MAXK
            static thread_local std::vector<float> xL;   // host scratch, no CUDA alloc
            const int32_t* ids = cuda::mg_svc_ids();
            memcpy(idsL, ids, sizeof(int32_t) * (size_t)K);
            ids = idsL;
            if (xL.size() < (size_t)hp.n_embd) xL.resize((size_t)hp.n_embd);
            memcpy(xL.data(), cuda::mg_svc_x(), sizeof(float) * (size_t)hp.n_embd);
            // P3d counting (graph path): the eager MoE walk never runs in a
            // graph decode step, so the service is the one that sees every
            // pick. Count them with the same semantics as the eager walk
            // (per pick, per layer); the adaptive-admission tick at the end
            // of forward_run consumes these counts.
            if (use_cache && !g_adapt_cnt.empty()) {
                for (int j = 0; j < K; ++j) {
                    const int32_t e = ids[j];
                    if (e >= 0 && e < NXl)
                        g_adapt_cnt[(size_t)L * (size_t)NXl + (size_t)e] += 1.0;
                }
            }
            cuda::MgPlan* pl = cuda::mg_plan_host();
            memset(pl, 0, sizeof(*pl));
            // tier 1: resident. tier 3 candidates first, then the pcie share
            // of them moves to tier 2 (same policy as the eager path).
            int nres = 0;
            int32_t cpu_pick[16]; int ncpu = 0;
            for (int j = 0; j < K; ++j) {
                const int32_t e = ids[j];
                if (e < 0 || e >= NXl) { serr = "graph-svc: bad pick"; return false; }
                const MoeRes* r = moe_lookup((uint32_t)L, e);
                if (r) {
                    pl->pr[nres] = (uint64_t)cuda::moe_down_offset(r->g);
                    pl->pu[nres] = (uint64_t)cuda::moe_down_offset(r->u);
                    pl->pd[nres] = (uint64_t)cuda::moe_down_offset(r->d);
                    pl->dres[nres] = j;
                    pl->isgpu[j] = 1;
                    ++nres;
                }
                else cpu_pick[ncpu++] = j;
            }
            pl->nres = nres;
            // tier 2: staged share of the misses, published to PINNED mirror
            // slots with plain memcpy (Strata shape: no cudaMemcpyAsync in
            // the service; the graph's mg_stagecopy_kernel moves them after
            // the single flag). Hot arena first, main arena fallback.
            // Strata pool() shape: EVERY per-pick job (staged-plane memcpy,
            // fused_dot row) is an independent unit, resolved single-threaded
            // here and run on the engine's worker pool below. The graph still
            // gets ONE flagA, raised only after the pool join. Bit-exactness:
            // each job writes only its own pinned mirror slot or mailbox row;
            // per-row dot order is untouched.
            struct SvcJob {
                int kind;                          // 0 = stage memcpy, 1 = row
                int j; int32_t e; int hot;
                const uint8_t* pg; const uint8_t* pu; const uint8_t* pd;
                char* hg; char* hu; char* hd;      // kind 0 dst (pinned mirrors)
                size_t bg, bu, bd;
            };
            SvcJob jobs[32];
            int njob = 0;
            int nstg = 0;
            // Strata fetch_on order (expert_source.cpp:5061-5077, the
            // ADAPT_FETCH=2 path the owner configures): the staged share is
            // the MOST-ROUTED misses (usage counters, stable-sorted desc),
            // not the routing-order tail. The same blobs the tick admits, so
            // PCIe traffic and admission agree.
            // P11-D close-out (owner 2026-12-25): NO CPU rows at graph decode -
            // every non-resident pick is staged (pinned mirror -> device slot ->
            // GPU GEMV). The CPU tier stays only as the fallback for picks the
            // slots cannot take. FNX_PCIE_F still forces the old split for A/B.
            static const bool pfForced = getenv("FNX_PCIE_F") != nullptr;
            const int want_stg = pfForced
                ? (int)((double)ncpu * g_pcie_f + 0.5) : ncpu;
            int miss_ord[16];
            for (int q = 0; q < ncpu; ++q) miss_ord[q] = q;
            const double* usage = g_adapt_cnt.empty() ? nullptr
                : g_adapt_cnt.data() + (size_t)L * (size_t)NXl;
            if (usage) {
                std::stable_sort(miss_ord, miss_ord + ncpu,
                    [&](int a, int b) {
                        return usage[ids[cpu_pick[a]]] > usage[ids[cpu_pick[b]]];
                    });
            }
            // P11-E (Strata d_ptrs / "read by the GPU over PCIe"): the staged
            // blobs live in the cudaHostRegister'ed arenas (hot + expert), so
            // the GEMV nodes can read them DIRECTLY over PCIe: the service
            // publishes source pointers in the plan (plan.sdir bit per slot),
            // no mirror memcpy job, no stage copy, no device slot. Both shapes
            // feed the kernel the SAME bytes, so outputs are bit-identical;
            // only the transfer path differs. FNX_MG_STAGECOPY=1 restores the
            // copy-then-compute shape for A/B.
            static const bool stagecopyMode = getenv("FNX_MG_STAGECOPY")
                && getenv("FNX_MG_STAGECOPY")[0] == '1';
            // FNX_MG_DIRECT: which sources may be read directly (default off -
            // our direct-read attempts fault cudaErrorIllegalAddress; the code
            // is buggy, Strata does this fine). hot / arena / gemv / all / off.
            static const char* mgDirect = getenv("FNX_MG_DIRECT")
                ? getenv("FNX_MG_DIRECT") : "off";
            for (int q = 0; q < ncpu && nstg < want_stg; ++q) {
                const int32_t j = cpu_pick[miss_ord[q]];
                const int32_t e = ids[j];
                size_t gb = 0, ub = 0, db = 0;
                const uint8_t* sg = nullptr; const uint8_t* su = nullptr; const uint8_t* sd = nullptr;
                const ModelSpec::HotEntry* he = m.hot_find((uint32_t)L, e);
                int hot = 0;
                if (he) {   // tier 2a: HOT arena (packed), one walk
                    const uint8_t* src = m.hot_base() + he->off;
                    gb = (size_t)he->gb; ub = (size_t)he->ub; db = (size_t)he->db;
                    sg = src; su = src + gb; sd = src + gb + ub;
                    hot = 1;
                }
                else {   // tier 2b: main arena / mmap view, three reads
                    sg = m.row(*tg, 0, e);
                    su = m.row(*tu, 0, e);
                    sd = m.row(*td, 0, e);
                    if (!sg || !su || !sd) break;
                    gb = (size_t)tg->row_bytes * (size_t)tu->ne[1];
                    ub = (size_t)tu->row_bytes * (size_t)tu->ne[1];
                    db = (size_t)td->row_bytes * (size_t)td->ne[1];
                }
                // direct only when every plane lies inside a cudaHostRegister'd
                // range (the GEMV nodes then read it over PCIe, UVA). Sources
                // outside the registered prefix keep the memcpy-to-mirror path.
                bool direct = !stagecopyMode && nstg < 32;   // sdir = 32 bits
                static bool directLogged[32] = { false };
                if (direct) {
                    if (hot) {
                        direct = !strcmp(mgDirect, "all") || !strcmp(mgDirect, "hot");
                        if (direct) direct = m.hot_reg(sg, gb + ub + db);
                    }
                    else {
                        direct = !strcmp(mgDirect, "all") || !strcmp(mgDirect, "arena");
                        if (direct) direct = m.arena_reg(sg, gb) && m.arena_reg(su, ub)
                            && m.arena_reg(sd, db);
                    }
                }
                // Strata shape (expert_source.cpp:3957, "read by the GPU over
                // PCIe ... and copied by DMA"): the GPU pulls the blob from the
                // registered arena into its device slot (in-graph stage copy,
                // one hop, zero host memcpys); the expert GEMVs then read the
                // VRAM slot. FNX_MG_DIRECT=gemv makes the GEMVs read the arena
                // directly (sdir) - experiment, it faults on this driver.
                static const bool gemvDirect = !strcmp(mgDirect, "gemv");
                if (direct && !gemvDirect) {
                    const uint64_t dg = cuda::mg_stage_addr(nstg, 0),
                        du = cuda::mg_stage_addr(nstg, 1), dd = cuda::mg_stage_addr(nstg, 2);
                    if (!dg || !du || !dd) break;   // staged slots unavailable
                    pl->sr[nstg] = dg; pl->su[nstg] = du; pl->sd[nstg] = dd;
                    pl->gh[nstg] = (uint64_t)(uintptr_t)sg;
                    pl->uh[nstg] = (uint64_t)(uintptr_t)su;
                    pl->dh[nstg] = (uint64_t)(uintptr_t)sd;
                }
                else if (direct) {
                    if (!directLogged[L & 31]) {
                        directLogged[L & 31] = true;
                        LOGI("graph-svc: direct-gemv first L%d src=%s ptr=%p n=%zu",
                            (int)L, hot ? "hot" : "arena", (const void*)sg, gb);
                    }
                    pl->sr[nstg] = (uint64_t)(uintptr_t)sg;
                    pl->su[nstg] = (uint64_t)(uintptr_t)su;
                    pl->sd[nstg] = (uint64_t)(uintptr_t)sd;
                    pl->gh[nstg] = pl->uh[nstg] = pl->dh[nstg] = 0;
                    pl->sdir |= (1u << nstg);
                }
                if (!direct) {
                    char* hg = nullptr; char* hu = nullptr; char* hd = nullptr;
                    const uint64_t dg = cuda::mg_stage_addr(nstg, 0),
                        du = cuda::mg_stage_addr(nstg, 1), dd = cuda::mg_stage_addr(nstg, 2);
                    if (!dg || !du || !dd) break;   // staged slots unavailable
                    if (cuda::mg_stage_hbuf(nstg, 0, &hg) || cuda::mg_stage_hbuf(nstg, 1, &hu)
                        || cuda::mg_stage_hbuf(nstg, 2, &hd)) break;
                    jobs[njob++] = { 0, j, e, hot, sg, su, sd, hg, hu, hd, gb, ub, db };
                    pl->sr[nstg] = dg; pl->su[nstg] = du; pl->sd[nstg] = dd;
                    pl->gh[nstg] = (uint64_t)(uintptr_t)hg;
                    pl->uh[nstg] = (uint64_t)(uintptr_t)hu;
                    pl->dh[nstg] = (uint64_t)(uintptr_t)hd;
                }
                pl->bG = (uint32_t)gb; pl->bU = (uint32_t)ub; pl->bD = (uint32_t)db;
                pl->dstg[nstg] = j;
                pl->isgpu[j] = 1;
                ++nstg;
            }
            pl->nstg = nstg;
            g_mgSvcRes.fetch_add(nres, std::memory_order_relaxed);
            g_mgSvcStg.fetch_add(nstg, std::memory_order_relaxed);
            g_mgSvcCpu.fetch_add(ncpu, std::memory_order_relaxed);
            const auto tStg = std::chrono::steady_clock::now();
            // tier 3: CPU rows for the rest (proven fused-dot path,
            // hot arena read FIRST). x = the arrival snapshot above.
            static thread_local std::vector<float> hbuf;
            const float* x = xL.data();
            // FNX_MG_VERIFY v3: fingerprint the EXACT inputs the service is
            // using (x bytes, row bytes, first g/u values) for the first
            // served token only, so the verifier report can pin which input
            // differs. Pure logging; no behavior change.
            const bool dbg = g_mgSvcDbg.load(std::memory_order_relaxed) && ((L & 7) == 0);
            for (int q = nstg; q < ncpu; ++q) {
                const int32_t j = cpu_pick[q];
                const int32_t e = ids[j];
                const uint8_t *pg = nullptr, *pu = nullptr, *pd = nullptr;
                const ModelSpec::HotEntry* he = m.hot_find((uint32_t)L, e);
                int hot = 0;
                if (he) {
                    const uint8_t* base = m.hot_base() + he->off;
                    pg = base; pu = base + he->gb; pd = pu + he->ub;
                    hot = 1;
                }
                else {
                    pg = m.row(*tg, 0, e); pu = m.row(*tu, 0, e); pd = m.row(*td, 0, e);
                }
                if (!pg || !pu || !pd) { serr = "graph-svc: no row L" + std::to_string(L); return false; }
                jobs[njob++] = { 1, j, e, hot, pg, pu, pd, nullptr, nullptr, nullptr,
                    (size_t)tg->row_bytes, (size_t)tu->row_bytes, (size_t)td->row_bytes };
            }
            // P11-G4: ggml_vec_dot_iq3_xxs_q8_K ported VERBATIM from Strata's
            // pinned ggml (verified vs vec_dot_fused(18) in the ktest
            // selftest). ktest port-bench on real row shapes: gate/up
            // IQ3_XXS 2560-col rows 0.38 -> 0.21 us (1.80x), IQ3_S 1.43x;
            // IQ4_NL down rows show NO gain (both ~5.6 GB/s, memory-bound at
            // 18 B/32 values), so down stays on the FP32 fused kernel.
            // xq8 (q8_K activation) is quantized ONCE per layer-token here;
            // read-only for the workers.
            const bool q8run = njob > 0 &&
                vdf_q8_dot_supported(tg->type, (int64_t)hp.n_embd) &&
                vdf_q8_dot_supported(tu->type, (int64_t)hp.n_embd);
            static thread_local std::vector<uint8_t> xq8;
            if (q8run) {
                static bool q8logged = false;
                if (!q8logged) {
                    q8logged = true;
                    LOGI("graph-svc: q8_K integer gate/up path armed (type %d, n=%lld)",
                        (int)tg->type, (long long)hp.n_embd);
                }
                xq8.resize(vdf_q8_bytes(hp.n_embd));
                vdf_q8_quant(x, hp.n_embd, xq8.data());
            }
            const uint8_t* xq8p = q8run ? xq8.data() : nullptr;
            std::atomic<bool> jbad{ false };
            auto svc_body = [&](int tid, int nth) {
                static thread_local std::vector<float> hb;   // grow-only, per worker
                int64_t accS = 0, accR = 0;
                for (int i = tid; i < njob && !jbad.load(std::memory_order_relaxed); i += nth) {
                    const SvcJob& jb = jobs[i];
                    const auto j0 = std::chrono::steady_clock::now();
                    if (jb.kind == 0) {
                        memcpy(jb.hg, jb.pg, jb.bg);
                        memcpy(jb.hu, jb.pu, jb.bu);
                        memcpy(jb.hd, jb.pd, jb.bd);
                        accS += (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - j0).count();
                        continue;
                    }
                    if (hb.size() < (size_t)hp.n_ff_exp) hb.resize((size_t)hp.n_ff_exp);
                    bool ok = true;
                    float g0 = 0.f, u0 = 0.f;
                    for (int64_t r = 0; r < hp.n_ff_exp && ok; ++r) {
                        float g = 0.f, u = 0.f;
                        ok = q8run
                            ? vdf_q8_dot(tg->type, jb.pg + (size_t)r * jb.bg, (int64_t)hp.n_embd, xq8p, g)
                              && vdf_q8_dot(tu->type, jb.pu + (size_t)r * jb.bu, (int64_t)hp.n_embd, xq8p, u)
                            : fused_dot(tg->type, jb.pg + (size_t)r * jb.bg, x, (int64_t)hp.n_embd, g)
                              && fused_dot(tu->type, jb.pu + (size_t)r * jb.bu, x, (int64_t)hp.n_embd, u);
                        hb[(size_t)r] = g * (1.0f / (1.0f + expf(-g))) * u;
                        if (r == 0) { g0 = g; u0 = u; }
                    }
                    if (dbg) {
                        uint64_t hx = fnv64(x, sizeof(float) * (size_t)hp.n_embd);
                        uint64_t hg = fnv64(jb.pg, jb.bg * 4), hu = fnv64(jb.pu, jb.bu * 4);
                        LOGI("mg-svcdbg L%d j%d e%d src=%s x=%016llx g=%016llx u=%016llx g0=%.6f u0=%.6f "
                            "seq=%u ring=%u db=%u vseq=%u vring=%u vx=%016llx",
                            (int)L, jb.j, jb.e, jb.hot ? "hot" : "arena", (unsigned long long)hx,
                            (unsigned long long)hg, (unsigned long long)hu, g0, u0,
                            cuda::mg_seq_now(), cuda::mg_ring((int)L), cuda::mg_mb_db(),
                            cuda::mg_v_seq((int)L), cuda::mg_v_ring((int)L),
                            (unsigned long long)fnv64(cuda::mg_v_x((int)L),
                                sizeof(float) * (size_t)hp.n_embd));
                    }
                    float* out = cuda::mg_svc_row(jb.j);
                    for (int64_t r = 0; r < hp.n_embd && ok; ++r) {
                        float s = 0.f;
                        ok = fused_dot(td->type, jb.pd + (size_t)r * jb.bd, hb.data(), (int64_t)hp.n_ff_exp, s);
                        out[r] = s;
                    }
                    if (!ok) jbad.store(true, std::memory_order_relaxed);
                    accR += (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - j0).count();
                }
                if (accS) g_mgSvcStgNS.fetch_add(accS, std::memory_order_relaxed);
                if (accR) g_mgSvcRowsNS.fetch_add(accR, std::memory_order_relaxed);
            };
            if (njob > 0) parallel_for(std::min(nt, njob), svc_body);
            if (jbad.load()) { serr = "graph-svc: fused_dot refused L" + std::to_string(L); return false; }
            const auto tCpu = std::chrono::steady_clock::now();
            g_mgSvcWorkNS.fetch_add(
                (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                    tCpu - tSvc1).count(), std::memory_order_relaxed);
            {
                const double stgMs = std::chrono::duration<double, std::milli>(tStg - tSvc1).count();
                const double cpuMs = std::chrono::duration<double, std::milli>(tCpu - tStg).count();
                if (stgMs > 15.0 || cpuMs > 15.0)
                    LOGI("graph-svc: phases L%d classify+stage=%.1f ms cpu-rows=%.1f ms",
                        L, stgMs, cpuMs);
            }
            // ONE flag per layer (session_run_token): plan, staged planes and
            // CPU rows are all published above before this single release.
            if (!cuda::mg_svc_raise(L, cuda::MG_A, serr)) return false;
            const double waitMs = std::chrono::duration<double, std::milli>(
                tSvc1 - tSvc0).count();
            const double workMs = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tSvc1).count();
            if (waitMs > 50.0 || workMs > 30.0)
                LOGI("graph-svc: slow L%d arrive=%.1f ms work=%.1f ms "
                    "(res=%d stg=%d cpu=%d jobs=%d pool=%d)",
                    L, waitMs, workMs, nres, nstg, ncpu - nstg, njob,
                    njob > 0 ? std::min(nt, njob) : 0);
            return true;
        };
        // P11-H: window half of the host graph service. Same Strata-shape
        // job split as mg_service (stage-memcpy jobs + fused-dot row jobs,
        // one parallel_for, ONE flagA after the join) - over the T*K picks
        // of a verification window. pick p belongs to window row p/K; the
        // plan's dtsr/dstg carry that row index so the batched resident /
        // staged GEMVs read the right x row. Classification uses the SAME
        // residency tables as the device (moe_lookup), exactly like T=1.
        auto mg_w_service = [&](int L, std::string& serr) -> bool {
            pool_keep_hot(20000);
            const int64_t NXl = hp.n_expert;
            const int K = (int)hp.n_expert_used;
            const int TK = K * (int)T;
            const ModelSpec::Tensor* tg = m.find(L_name((uint32_t)L, "ffn_gate_exps.weight").c_str());
            const ModelSpec::Tensor* tu = m.find(L_name((uint32_t)L, "ffn_up_exps.weight").c_str());
            const ModelSpec::Tensor* td = m.find(L_name((uint32_t)L, "ffn_down_exps.weight").c_str());
            const int guk = tg ? moe_gu_kind(tg->type) : -1;
            const int gdk = td ? moe_dn_kind(td->type) : -1;
            if (!tg || !tu || !td || guk < 0 || gdk < 0) {
                serr = "graph-svcW: expert tensors L" + std::to_string(L);
                return false;
            }
            // P11-H debug: WHO is slow in the window service - the graph
            // (arrive) or the CPU rows (jobs)?
            const auto tSv0 = std::chrono::steady_clock::now();
            auto svMs = [](std::chrono::steady_clock::time_point t0) {
                return std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
            };
            const int rc = cuda::mg_w_svc_arrive(L, serr);
            const double tArr = svMs(tSv0);
            if (rc < 0) return false;
            if (rc == 0) {   // all-resident: the device planned it
                if (tArr > 50.0) LOGI("svcW L=%d SKIP arrive=%.1f ms", L, tArr);
                return true;
            }
            // Snapshot the mailbox payload (same torn-read discipline as
            // mg_service: pinned device writes have no ordering vs host).
            // NOT thread_local: the workers in svcW_body run on pool threads
            // and must see THESE buffers (a thread_local copy there is empty:
            // measured "stage=2" failures - xq8p/x resolved to garbage).
            std::vector<int32_t> idsS;
            std::vector<float> xS;   // T rows, contiguous
            idsS.assign((size_t)TK, 0);
            std::memcpy(idsS.data(), cuda::mg_w_svc_ids(), sizeof(int32_t) * (size_t)TK);
            xS.resize((size_t)TK > 0 ? (size_t)T * (size_t)hp.n_embd : 0);
            for (int r = 0; r < (int)T; ++r)
                std::memcpy(xS.data() + (size_t)r * (size_t)hp.n_embd,
                    cuda::mg_w_svc_x(r), sizeof(float) * (size_t)hp.n_embd);
            const int32_t* ids = idsS.data();
            if (!g_adapt_cnt.empty())
                for (int p = 0; p < TK; ++p) {
                    const int32_t e = ids[p];
                    if (e >= 0 && e < NXl)
                        g_adapt_cnt[(size_t)L * (size_t)NXl + (size_t)e] += 1;
                }
            cuda::MgPlanW* pl = cuda::mg_w_plan_host();
            std::memset(pl, 0, sizeof(*pl));
            int nres = 0;
            int32_t cpu_pick[128];
            int ncpu = 0;
            for (int p = 0; p < TK; ++p) {
                const int32_t e = ids[p];
                if (e < 0 || e >= NXl) { serr = "graph-svcW: bad pick"; return false; }
                const MoeRes* r = moe_lookup((uint32_t)L, e);
                if (r) {
                    pl->pr[nres] = (uint64_t)cuda::moe_down_offset(r->g);
                    pl->pu[nres] = (uint64_t)cuda::moe_down_offset(r->u);
                    pl->pd[nres] = (uint64_t)cuda::moe_down_offset(r->d);
                    pl->dtsr[nres] = p / K;
                    pl->dres[nres] = p;
                    pl->isgpu[p] = 1;
                    ++nres;
                }
                else cpu_pick[ncpu++] = p;
            }
            pl->nres = nres;
            // Staged share of the misses (same usage-ordered policy as
            // mg_service; the misses of ALL window rows share the stage).
            struct WJob {
                int32_t p; int32_t e; int hot;
                const uint8_t *pg, *pu, *pd;
                char *hg, *hu, *hd;
                size_t bg, bu, bd;
            };
            WJob jobs[128];
            int njob = 0;
            int nstg = 0;
            // P11-D close-out (owner 2026-12-25): NO CPU rows at graph decode -
            // every non-resident pick is staged (pinned mirror -> device slot ->
            // GPU GEMV). The CPU tier stays only as the fallback for picks the
            // slots cannot take. FNX_PCIE_F still forces the old split for A/B.
            static const bool pfForced = getenv("FNX_PCIE_F") != nullptr;
            const int want_stg = pfForced
                ? (int)((double)ncpu * g_pcie_f + 0.5) : ncpu;
            int miss_ord[128];
            for (int q = 0; q < ncpu; ++q) miss_ord[q] = q;
            const double* usage = g_adapt_cnt.empty() ? nullptr
                : g_adapt_cnt.data() + (size_t)L * (size_t)NXl;
            if (usage)
                std::stable_sort(miss_ord, miss_ord + ncpu,
                    [&](int a, int b) {
                        return usage[ids[cpu_pick[a]]] > usage[ids[cpu_pick[b]]];
                    });
            for (int q = 0; q < ncpu && nstg < want_stg; ++q) {
                const int32_t p = cpu_pick[miss_ord[q]];
                const int32_t e = ids[p];
                const uint64_t dg = cuda::mg_stage_addr(nstg, 0),
                    du = cuda::mg_stage_addr(nstg, 1), dd = cuda::mg_stage_addr(nstg, 2);
                if (!dg || !du || !dd) break;
                char* hg = nullptr; char* hu = nullptr; char* hd = nullptr;
                if (cuda::mg_stage_hbuf(nstg, 0, &hg) || cuda::mg_stage_hbuf(nstg, 1, &hu)
                    || cuda::mg_stage_hbuf(nstg, 2, &hd)) break;
                size_t gb = 0, ub = 0, db = 0;
                const uint8_t *sg = nullptr, *su = nullptr, *sd = nullptr;
                int hot = 0;
                const ModelSpec::HotEntry* he = m.hot_find((uint32_t)L, e);
                if (he) {
                    const uint8_t* src = m.hot_base() + he->off;
                    gb = (size_t)he->gb; ub = (size_t)he->ub; db = (size_t)he->db;
                    sg = src; su = src + gb; sd = src + gb + ub;
                    hot = 1;
                }
                else {
                    sg = m.row(*tg, 0, e);
                    su = m.row(*tu, 0, e);
                    sd = m.row(*td, 0, e);
                    if (!sg || !su || !sd) break;
                    gb = (size_t)tg->row_bytes * (size_t)tu->ne[1];
                    ub = (size_t)tu->row_bytes * (size_t)tu->ne[1];
                    db = (size_t)td->row_bytes * (size_t)td->ne[1];
                }
                jobs[njob++] = { p, e, hot, sg, su, sd, hg, hu, hd, gb, ub, db };
                pl->sr[nstg] = dg; pl->su[nstg] = du; pl->sd[nstg] = dd;
                pl->gh[nstg] = (uint64_t)(uintptr_t)hg;
                pl->uh[nstg] = (uint64_t)(uintptr_t)hu;
                pl->dh[nstg] = (uint64_t)(uintptr_t)hd;
                pl->bG = (uint32_t)gb; pl->bU = (uint32_t)ub; pl->bD = (uint32_t)db;
                pl->dstg[nstg] = p;
                ++nstg;
            }
            pl->nstg = nstg;
            // CPU rows for the remaining misses (proven fused-dot path).
            for (int q = nstg; q < ncpu; ++q) {
                const int32_t p = cpu_pick[miss_ord[q]];
                const int32_t e = ids[p];
                const uint8_t *pg = nullptr, *pu = nullptr, *pd = nullptr;
                int hot = 0;
                const ModelSpec::HotEntry* he = m.hot_find((uint32_t)L, e);
                if (he) {
                    const uint8_t* base = m.hot_base() + he->off;
                    pg = base; pu = base + he->gb; pd = pu + he->ub;
                    hot = 1;
                }
                else {
                    pg = m.row(*tg, 0, e); pu = m.row(*tu, 0, e); pd = m.row(*td, 0, e);
                }
                if (!pg || !pu || !pd) { serr = "graph-svcW: no row L" + std::to_string(L); return false; }
                jobs[njob++] = { p, e, hot, pg, pu, pd, nullptr, nullptr, nullptr,
                    (size_t)tg->row_bytes, (size_t)tu->row_bytes, (size_t)td->row_bytes };
            }
            // q8 integer path: one quantized x per window row.
            const bool q8run = njob > 0 &&
                vdf_q8_dot_supported(tg->type, (int64_t)hp.n_embd) &&
                vdf_q8_dot_supported(tu->type, (int64_t)hp.n_embd);
            std::vector<uint8_t> q8S;   // shared: quantized here, read by workers
            static thread_local std::vector<float> hbS;   // per-worker scratch
            if (q8run) {
                q8S.resize((size_t)T * vdf_q8_bytes(hp.n_embd));
                for (int r = 0; r < (int)T; ++r)
                    vdf_q8_quant(xS.data() + (size_t)r * (size_t)hp.n_embd,
                        hp.n_embd, q8S.data() + (size_t)r * vdf_q8_bytes(hp.n_embd));
            }
            const size_t q8row = q8run ? vdf_q8_bytes(hp.n_embd) : 0;
            std::atomic<bool> jbad{ false };
            std::atomic<int> badp{ -1 }, bade{ -1 }, bstage{ -1 };
            auto svcW_body = [&](int t, int nth) {
                for (int i = t; i < njob && !jbad.load(std::memory_order_relaxed); i += nth) {
                    const WJob& jb = jobs[i];
                    // P11-H debug: name the job that eats seconds (the 20 s
                    // in-graph wait caps mask WHERE the stall happens).
                    const auto tJ0 = std::chrono::steady_clock::now();
                    const int row = jb.p / K;
                    const float* x = xS.data() + (size_t)row * (size_t)hp.n_embd;
                    const uint8_t* xq8p = q8run ? q8S.data() + (size_t)row * q8row : nullptr;
                    if (jb.hg || jb.hu || jb.hd) {   // stage memcpy job
                        if (jb.hg) std::memcpy(jb.hg, jb.pg, jb.bg);
                        if (jb.hu) std::memcpy(jb.hu, jb.pu, jb.bu);
                        if (jb.hd) std::memcpy(jb.hd, jb.pd, jb.bd);
                        continue;
                    }
                    if (hbS.size() < (size_t)hp.n_ff_exp) hbS.resize((size_t)hp.n_ff_exp);
                    bool ok = true;
                    int stage = 0;
                    for (int64_t r = 0; r < hp.n_ff_exp && ok; ++r) {
                        float g = 0.f, u = 0.f;
                        bool g_ok = q8run
                            ? vdf_q8_dot(tg->type, jb.pg + (size_t)r * jb.bg, (int64_t)hp.n_embd, xq8p, g)
                              : fused_dot(tg->type, jb.pg + (size_t)r * jb.bg, x, (int64_t)hp.n_embd, g);
                        if (!g_ok) { stage = 1; ok = false; }
                        bool u_ok = q8run
                            ? vdf_q8_dot(tu->type, jb.pu + (size_t)r * jb.bu, (int64_t)hp.n_embd, xq8p, u)
                            : fused_dot(tu->type, jb.pu + (size_t)r * jb.bu, x, (int64_t)hp.n_embd, u);
                        if (!u_ok) { stage = 2; ok = false; }
                        hbS[(size_t)r] = g * (1.0f / (1.0f + std::exp(-g))) * u;
                    }
                    float* out = cuda::mg_w_svc_row(jb.p);
                    for (int64_t r = 0; r < hp.n_embd && ok; ++r) {
                        float s = 0.f;
                        ok = fused_dot(td->type, jb.pd + (size_t)r * jb.bd, hbS.data(), (int64_t)hp.n_ff_exp, s);
                        if (!ok) stage = 3;
                        out[r] = s;
                    }
                    if (!ok) {
                        int expect = -1;
                        badp.compare_exchange_strong(expect, jb.p,
                            std::memory_order_relaxed);
                        bade.compare_exchange_strong(expect, jb.e,
                            std::memory_order_relaxed);
                        int se = -1;
                        bstage.compare_exchange_strong(se, stage, std::memory_order_relaxed);
                        jbad.store(true, std::memory_order_relaxed);
                        fprintf(stderr, "  svcW job fail: p=%d e=%d stage=%d q8=%d hot=%d "
                            "pg=%d pu=%d pd=%d bg=%zu bu=%zu bd=%zu\n",
                            jb.p, jb.e, stage, (int)q8run, jb.hot,
                            jb.pg != nullptr, jb.pu != nullptr, jb.pd != nullptr,
                            jb.bg, jb.bu, jb.bd);
                    }
                    const double tJ = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tJ0).count();
                    if (tJ > 50.0) {
                        static std::atomic<int> nslow{ 0 };
                        if (nslow.fetch_add(1) < 24)
                            fprintf(stderr, "  svcW slow job: L=%d p=%d e=%d hot=%d "
                                "stage=%d %.1f ms\n", L, jb.p, jb.e, jb.hot, 0, tJ);
                    }
                }
            };
            // P11-H debug: heartbeat BEFORE the jobs - a stalled pool join
            // would never reach the post-raise log (blind spot measured:
            // the W>=4 20 s stalls printed nothing at the stuck layer).
            LOGI("svcW L=%d arrive=%.1f ms START jobs njob=%d nstg=%d nres=%d",
                L, tArr, njob, nstg, (int)pl->nres);
            if (njob > 0) parallel_for(std::min(nt, njob), svcW_body);
            if (jbad.load()) {
                serr = "graph-svcW: row job failed L" + std::to_string(L) +
                    " p=" + std::to_string(badp.load()) +
                    " e=" + std::to_string(bade.load()) +
                    " q8=" + std::to_string((int)q8run) +
                    " njob=" + std::to_string(njob) + " nstg=" + std::to_string(nstg) +
                    " nres=" + std::to_string(pl->nres);
                return false;
            }
            if (!cuda::mg_w_svc_raise(L, serr)) return false;
            const double tJobs = svMs(tSv0) - tArr;
            if (L < 3 || tArr > 50.0 || tJobs > 50.0)
                LOGI("svcW L=%d arrive=%.1f jobs=%.1f ms (njob=%d nstg=%d nres=%d)",
                    L, tArr, tJobs, njob, nstg, (int)pl->nres);
            return true;
        };
        // D10b segmented capture: PLE is a host island (Strata keeps PLE
        // host-side as well and graphs around it). run_layers takes a range:
        //   mode 0 = normal; mode 1 = skip the PLE island (segment-B capture:
        //   PLE already ran eagerly between the two graph segments);
        //   mode 2 = ONLY the PLE island (eager between segments, never captured).
        auto run_layers = [&](int L0, int L1, int mode) -> bool {
            // FNX_TRACE=1 prints per-layer markers in EVERY mode: the
            // decode default, but prefill lines are what pinned the
            // DIRECT=0 hang (2026-12-30) - 48 lines/chunk only when asked.
            const bool trc_on = fnx_trc_on();
            if (trc_on) fprintf(stderr, "[TRC] > run_layers L=%d..%d mode=%d cap=%d\n",
                L0, L1, mode, (int)cuda::step_capture_active());
            // CPROF (row 1.2 debug): wall of this call + slowest single layer.
            const auto _rl_t0 = std::chrono::steady_clock::now();
            double _rl_max = -1.0; uint32_t _rl_maxL = 0;
        // ---- layer loop ----
        int64_t _ll_prev = 0;
        for (uint32_t L = (uint32_t)L0; L < (uint32_t)L1; ++L) {
            const int64_t _ll_now = (int64_t)std::chrono::duration_cast<
                std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count();
            if (_ll_prev) {
                g_ns_layerloop.fetch_add(_ll_now - _ll_prev);
                const double _ll_d = (double)(_ll_now - _ll_prev) / 1e6;
                if (_ll_d > _rl_max) { _rl_max = _ll_d; _rl_maxL = L - 1; }
            }
            _ll_prev = _ll_now;
            const bool full = hp.is_full_attn(L);
            if (trc_on) fprintf(stderr, "[TRC] layer %u\n", L);
            if (!capchk("layer entry", L)) return false;
            // P11-H debug: layer-entry res row + post-mixA cur row hashes
            // (regions 5/6, slot = L) to bisect window divergence that
            // already appears at the layer-0 GEMM inputs.
            static bool ghashOn2 = getenv("FNX_VW_DUMP")
                && (getenv("FNX_VW_DUMP")[0] == '1'
                 || getenv("FNX_VW_DUMP")[0] == '2');
            if (ghashOn2 && cuda::gdnh_pin() && resdev)
                for (int64_t t = 0; t < T && t < 8 && (int)L < 64; ++t)
                    if (!cuda::gdnh_rec((int)L, (int)t, 5,
                        cuda::rc_res_dev((int)t),
                        cuda::native_stream())) break;

            // ---------- PLE ----------
            if (have_ple && hp.has_ple(L) && mode != 1) {
                // Host island: PLE's query reads res (rms_norm_w below) and
                // the block adds into res, so the device copy is flushed to
                // host first and re-seeded at the end of the block.
                if (resdev) {
                    // P11-H: window rows flush one by one (the island runs
                    // the unchanged host code over all T rows).
                    for (int64_t t = 0; t < T; ++t)
                        if (!cuda::rc_res_download(res.at(t), W, (int)t)) {
                            resdev = false;
                            break;
                        }
                }
                const std::vector<float>* pnk = cached_vec(m, L_name(L, "ple_norm_key.weight"), err);
                const std::vector<float>* pnq = cached_vec(m, L_name(L, "ple_norm_query.weight"), err);
                const std::vector<float>* pnc = cached_vec(m, L_name(L, "ple_norm_conv.weight"), err);
                const std::vector<float>* pwc = cached_flat(m, L_name(L, "ple_conv1d.weight"), err);
                if (!pnk || !pnq || !pnc || !pwc) return false;
                const std::vector<float>& nk = *pnk;  const std::vector<float>& nq = *pnq;
                const std::vector<float>& nc = *pnc;  const std::vector<float>& wconv = *pwc;

                const int64_t kern = hp.ple_conv, dil = hp.ple_ngram;
                const int64_t hist = (kern - 1) * dil;

                Act keyn, val, gated, normed, cout;
                keyn.alloc(T, W); val.alloc(T, E); gated.alloc(T, W);
                normed.alloc(T, W); cout.alloc(T, W);
                std::vector<float> tmpk((size_t)W), tmpq((size_t)W);
                const float inv_sqrtE = 1.0f / sqrtf((float)E);

                for (int64_t t = 0; t < T; ++t) {
                    const std::string pln[2] = { L_name(L, "ple_key.weight"), L_name(L, "ple_value.weight") };
                    float* ply[2] = { tmpk.data(), val.at(t) };
                    gemv_gpu_group(m, pln, 2, ple_emb.at(t), ply, err);
                    for (int64_t h = 0; h < HC; ++h) {
                        rms_norm_w(tmpk.data() + h * E, keyn.at(t) + h * E, E, eps, nk.data() + h * E);
                        rms_norm_w(res.at(t) + h * E, tmpq.data() + h * E, E, eps, nq.data() + h * E);
                    }
                    for (int64_t h = 0; h < HC; ++h) {
                        float g;
                        if (!g_ref.on) {
                            const float s = (float)dot(keyn.at(t) + h * E, tmpq.data() + h * E, E) * inv_sqrtE;
                            const float mag = sqrtf(std::max(fabsf(s), 1e-6f));
                            g = sig((s < 0.0f ? -1.0f : (s > 0.0f ? 1.0f : 0.0f)) * mag);
                        }
                        else {
                            const double d = dot(keyn.at(t) + h * E, tmpq.data() + h * E, E);
                            double sc;
                            if (g_ref.ple_sc == 1)      sc = 1.0;
                            else if (g_ref.ple_sc == 2) sc = 1.0 / sqrt((double)E * (double)HC);
                            else if (g_ref.ple_sc == 3) sc = 1.0 / (double)E;
                            else                        sc = 1.0 / sqrt((double)E);
                            const double s = d * sc;
                            const double a = fabs(s);
                            const double sn = (s < 0.0) ? -1.0 : ((s > 0.0) ? 1.0 : 0.0);
                            double arg;
                            if (g_ref.ple_sh == 1)      arg = sn * sqrt(a);
                            else if (g_ref.ple_sh == 2) arg = s;
                            else if (g_ref.ple_sh == 3) arg = sqrt(a);
                            else                        arg = sn * sqrt(a > 1e-6 ? a : 1e-6);
                            g = (float)(1.0 / (1.0 + exp(-arg)));
                        }
                        for (int64_t i = 0; i < E; ++i) gated.at(t)[h * E + i] = val.at(t)[i] * g;
                    }
                    for (int64_t h = 0; h < HC; ++h)
                        rms_norm_w(gated.at(t) + h * E, normed.at(t) + h * E, E, eps, nc.data() + h * E);
                }

                const std::vector<float>* pwcT = cached_convT(m, L_name(L, "ple_conv1d.weight"),
                    W, kern, err);
                if (!pwcT) return false;
                SubNs _ple(P_PLE);   // conv taps + W-wide scalar silu, no GEMV
                for (int64_t t = 0; t < T; ++t) {
                    const float* srcs[16];
                    for (int64_t k = 0; k < kern && k < 16; ++k) {
                        const int64_t src = t - (kern - 1 - k) * dil;
                        if (src >= 0) srcs[k] = normed.at(src);
                        else {
                            const int64_t hi2 = hist + src;
                            srcs[k] = (use_cache && hi2 >= 0)
                                ? ctx->ple_conv.data() + (size_t)(hi2 * W)
                                : nullptr;
                        }
                    }
                    conv::rows_avx2(pwcT->data(), W, kern, srcs, cout.at(t), false);
                    // scalar silu: the original wrote silu(acc) per element with
                    // MSVC expf. silu_inplace() uses the AVX2 exp approximation
                    // and moved logits by 1.35e-5. PLE is ONE layer; keep it exact.
                    for (int64_t c = 0; c < W; ++c) cout.at(t)[c] = silu(cout.at(t)[c]);
                }

                if (use_cache) {
                    for (int64_t i = 0; i < hist - T && i < hist; ++i)
                        std::copy(ctx->ple_conv.begin() + (size_t)((i + T) * W),
                            ctx->ple_conv.begin() + (size_t)((i + T + 1) * W),
                            ctx->ple_conv.begin() + (size_t)(i * W));
                    const int64_t cc = std::min(T, hist);
                    for (int64_t i = 0; i < cc; ++i)
                        std::copy(normed.at(T - cc + i), normed.at(T - cc + i) + W,
                            ctx->ple_conv.begin() + (size_t)((hist - cc + i) * W));
                }

                for (int64_t t = 0; t < T; ++t)
                    for (int64_t c = 0; c < W; ++c) {
                        if (g_ref.on && g_ref.ple_add == 1)      res.at(t)[c] += cout.at(t)[c];
                        else if (g_ref.on && g_ref.ple_add == 2) res.at(t)[c] += gated.at(t)[c];
                        else res.at(t)[c] += gated.at(t)[c] + cout.at(t)[c];
                    }
                // Graph mode (the replay's island call, mode == 2): segment
                // B's captured nodes read the DEVICE residual. The island ran
                // on the host, so re-inject the updated res and restore
                // device authority. Without this, every graph token lost the
                // PLE contribution in L>=sgP AND the next token was seeded
                // from a residual missing all of segment B (root cause of
                // the graph-mode token corruption, 2026-12-24). In the
                // pure-eager walk the host mirror stays authoritative and
                // the old rule applies.
                if (mode == 2) {
                    bool upok = true;
                    for (int64_t t = 0; t < T; ++t)
                        if (!cuda::rc_res_upload(res.at(t), W, (int)t)) {
                            upok = false;
                            break;
                        }
                    if (!upok) {
                        err = "graph-step: PLE re-seed upload failed";
                        return false;
                    }
                    resdev = true;
                }
                else if (resdev) {
                    for (int64_t t = 0; t < T; ++t)
                        if (!cuda::rc_res_upload(res.at(t), W, (int)t)) {
                            resdev = false;
                            break;
                        }
                }
                if (cfg.verbose) LOGI("fwd: L%u PLE done", L);
            }
            if (mode == 2) return true;   // PLE-island-only walk ends here

            // ---------- HC mix (attn) ----------
            HcW ha;
            if (!hc_load(m, L_name(L, "hc_attn"), ha, true, err)) return false;
            bool mixA_chain = false;
            // D3b-2: set when the whole attention body ran as one graph
            // (chain + ssm_out GEMV + combine); the host paths between the
            // chain call and the combine are then skipped. Declared at the
            // mix so the combine site can see it too.
            bool attnBody = false;
            hc_mix_T(ha, L_name(L, "hc_attn"), m, res, cur, inj, T,
                E, HC, eps, xn, lo, gate, err, resdev, &mixA_chain);
            if (!capchk("after mix A", L)) return false;
            if (ghashOn2 && cuda::gdnh_pin() && resdev)
                for (int64_t t = 0; t < T && t < 8 && (int)L < 64; ++t)
                    if (!cuda::gdnh_rec((int)L, (int)t, 6,
                        cuda::rc_cur_dev() + (vwWin ? (size_t)t * (size_t)E : 0),
                        cuda::native_stream())) break;

            // ---------- token mixer ----------
            if (!full) {
                // ===== GDN =====
                const int64_t Sk = hp.ssm_state, Hk = hp.ssm_groups, Hv = hp.ssm_dt_rank;
                const int64_t qkvD = hp.gdn_qkv(), inner = hp.ssm_inner;
                const std::vector<float>* pdt = cached_vec(m, L_name(L, "ssm_dt.bias"), err);
                const std::vector<float>* psa = cached_vec(m, L_name(L, "ssm_a"), err);
                const std::vector<float>* psn = cached_vec(m, L_name(L, "ssm_norm.weight"), err);
                const std::vector<float>* pwc = cached_flat(m, L_name(L, "ssm_conv1d.weight"), err);
                if (!pdt || !psa || !psn || !pwc) return false;
                const std::vector<float>& dt = *pdt;  const std::vector<float>& sa = *psa;
                const std::vector<float>& sn = *psn;  const std::vector<float>& wconv = *pwc;

                // Every element of these is written before it is read in this
                // pass, so grow-only (no memset) is safe. ~12 MB/token of
                // alloc+zero removed across GDN+QSA.
                static Act qkv, z, al, be, gg, gdnC, qn, kn, o;  // gdnC: was 'conv' (namespace clash)
                qkv.alloc_nz(T, qkvD); z.alloc_nz(T, inner); al.alloc_nz(T, Hv); be.alloc_nz(T, Hv);
                gg.alloc_nz(T, Hv); gdnC.alloc_nz(T, qkvD); qn.alloc_nz(T, Hk* Sk); kn.alloc_nz(T, Hk* Sk);
                o.alloc_nz(T, inner);

                const Mat* Wa = small_mat(m, L_name(L, "ssm_alpha.weight"), err);
                const Mat* Wb = small_mat(m, L_name(L, "ssm_beta.weight"), err);
                if (!Wa || !Wb) return false;

                // P10a.4: device GDN chain. T=1, cached, default arithmetic only.
                // qkv/gate land in DEVICE buffers; conv/l2/step/epi run on device
                // after the alpha/beta dots; only o returns to the host.
                // Device state is authoritative once this runs; park_gather mirrors
                // it back and scatter/reset invalidate it via the registered hooks.
                bool gdn_dev = false;
                bool abdev = false;   // D9: dots ran on device, al/be awaiting D2H
                bool gatedev = false; // D9-B: dots AND sig/splus ran on device
                int gdn_gidx = -1;
                {
                    // DEFAULT ON 2026-12-18. Whole GDN chain on device + graphed,
                    // T=1 and T>1. Gates: gdn selftest RMS 1.016e-08, gdnT selftest
                    // RMS 1.197e-08 at the production v_stride=10240, and prefill
                    // logits BIT-IDENTICAL to the CPU path on the 3416 prompt
                    // (248320 values, differing=0, worst_rel_rms=0).
                    // prefill 65.45 -> 59.97 s (52.2 -> 57.0 t/s); gdn/chunk
                    // 279 -> 107 ms, conv 79 -> 0, epi 168 -> 0.
                    // decode 87.68 -> 81.17 ms (T=1 chain + graph).
                    // Park/reset hand-off registered in gpu_reserve_all.
                    // FNX_GDN_DEV=0 restores the CPU chain.
                    static const bool want = [] {
                        const char* e = getenv("FNX_GDN_DEV");
                        return !(e && e[0] == '0');
                        }();
                    if (want && use_cache && ctx && !g_ref.on &&
                        Sk == 128 && hp.ssm_conv == 4 && cuda::gdn_dev_verified() &&
                        T <= (int64_t)cuda::gdn_dev_maxT()) {
                        const int gi = ctx->gdn_layer_idx[L];
                        NativeEntry e0, e1;
                        if (gi >= 0 &&
                            native_resolve(m, L_name(L, "attn_qkv.weight"), e0) &&
                            native_resolve(m, L_name(L, "attn_gate.weight"), e1) &&
                            e0.cols == E && e1.cols == E &&
                            e0.rows == qkvD && e1.rows == inner) {
                            const int sl[2] = { e0.slot, e1.slot };
                            const int kd[2] = { e0.kind, e1.kind };
                            const int64_t rr[2] = { e0.rows, e1.rows };
                            const int64_t cc[2] = { e0.cols, e1.cols };
                            float* dy[2] = { cuda::gdn_dev_qkv(), cuda::gdn_dev_z() };
                            // D2: when the attn mix ran on the chain, cur is
                            // already device-resident - read it directly.
                            float* dx = mixA_chain ? cuda::rc_cur_dev() : cuda::gdn_dev_x();
                            // cur is a contiguous T x E block. T=1 uses the GEMV
                            // group; T>1 uses the device-output GEMM (one weight
                            // read per chunk, cuBLAS writes straight to d_ys).
                            if (dx && dy[0] && dy[1] &&
                                (mixA_chain || cudaMemcpyAsync(dx, cur.at(0), (size_t)(T * E) * 4,
                                    cudaMemcpyHostToDevice, cuda::native_stream()) == cudaSuccess)) {
                                // P11-D D9 phase A: alpha/beta dots on device,
                                // queued BEFORE the qkv/gate GEMV group (dots only
                                // read cur; the GEMV output is not their input).
                                // gdn_ab.cu replicates dot() BIT-EXACTLY (ktest
                                // gate "dot bit-exact over 10 lengths"), so ids/KL
                                // cannot move. expf/log1pf are NOT bit-identical
                                // on device (ktest math probe 475k/2.1M sig
                                // mismatches), so sig/splus stay on the host and
                                // only the raw 2*Hv dots come back - the host
                                // still overlaps them with the GEMV execution via
                                // the event in gdn_dev_ab_fetch/wait.
                                // FNX_GDN_AB_DEV=0 restores the host dots.
                                if ((T == 1 || vwWin) && gdn_ab_dev_wanted() &&
                                    cuda::gdn_dev_ab_ready() && gi >= 0 &&
                                    (int)Wa->cols == cuda::gdn_dev_ab_cols() &&
                                    (int)Wa->rows == Hv && (int)Wb->rows == Hv) {
                                    // STRATA RULE: keep the whole per-token head
                                    // (dots, sigmoid, softplus) on device; the
                                    // host only launches. pair_submit leaves raw
                                    // alpha in ab_out and raw beta in dbe; the
                                    // gate kernels are captured as the first
                                    // nodes of the chain/body graph, so this
                                    // block adds no extra per-layer launches.
                                    // FNX_GDN_GATE_DEV=0 restores the A-phase
                                    // dot round-trip.
                                    const bool gdev = cuda::gdn_gate_dev_wanted();
                                    float* abo = cuda::gdn_dev_ab_out();
                                    float* dgg = cuda::gdn_dev_gg();
                                    float* dbe = cuda::gdn_dev_be();
                                    bool pairok = false;
                                    if (abo && dgg && dbe &&
                                        (!gdev || cuda::gdn_dev_load_gate(gi, &dt[0], &sa[0])) &&
                                        (cuda::gdn_dev_ab_bound(gi) ||
                                            cuda::gdn_dev_ab_bind(gi, Wa->row(0), Wb->row(0)))) {
                                        if (T == 1) {
                                            pairok = cuda::gdn_ab_pair_submit(
                                                cuda::native_stream(),
                                                cuda::gdn_dev_ab_wa(gi),
                                                cuda::gdn_dev_ab_wb(gi),
                                                dx, abo, gdev ? dbe : abo + Hv,
                                                (int)Hv, (int)Wa->cols);
                                        }
                                        else {
                                            // P11-H: one raw dot pair per window
                                            // row. alpha rows go to the window
                                            // alpha region; beta rows straight
                                            // into the beta stage (the chain_w
                                            // gate nodes read both in-graph).
                                            float* aboW = cuda::gdn_dev_ab_out_w();
                                            pairok = aboW != nullptr;
                                            for (int64_t t = 0; t < T && pairok; ++t)
                                                pairok = cuda::gdn_ab_pair_submit(
                                                    cuda::native_stream(),
                                                    cuda::gdn_dev_ab_wa(gi),
                                                    cuda::gdn_dev_ab_wb(gi),
                                                    dx + (size_t)t * E,
                                                    aboW + (size_t)t * Hv,
                                                    dbe + (size_t)t * Hv,
                                                    (int)Hv, (int)Wa->cols);
                                        }
                                    }
                                    if (pairok && !capchk("gdn: post-pair", L)) return false;
                                    if (pairok) {
                                        abdev = true;
                                        gatedev = gdev;
                                        if (!gdev &&
                                            !cuda::gdn_dev_ab_fetch(cuda::native_stream(),
                                                al.at(0), be.at(0), (int)Hv)) {
                                            abdev = false; gatedev = false;
                                        }
                                    }
                                    else { abdev = false; gatedev = false; cudaGetLastError(); }
                                }
                                ScopedNs _t(g_ns_dense);
                                gdn_dev = (T == 1)
                                    ? cuda::native_gemv_group_dev(2, sl, kd, rr, cc, dx, dy)
                                    : cuda::native_gemm_t_dev(2, sl, kd, rr, cc, dx, E, dy, (int)T);
                            }
                            if (gdn_dev) { gdn_gidx = gi; g_native_ok_count.fetch_add(2); }
                            else {
                                // Device GEMV refused: the graph head would have
                                // no qkv to read and the host arrays were never
                                // filled. Re-open the host path fully.
                                cudaGetLastError();
                                if (gatedev) { gatedev = false; abdev = false; }
                            }
                            if (!capchk("gdn: post-gemm", L)) return false;
                            // P11-H debug: hash the staged qkv/z rows (chain
                            // inputs) for every row, both T=1 and window.
                            static bool ghashOn = getenv("FNX_VW_DUMP")
                                && (getenv("FNX_VW_DUMP")[0] == '1'
                                 || getenv("FNX_VW_DUMP")[0] == '2');
                            if (gdn_dev && ghashOn && cuda::gdnh_pin())
                                for (int64_t t = 0; t < T; ++t) {
                                    if (gi < 64 && t < 8) {
                                        if (!cuda::gdnh_rec(gi, (int)t, 0,
                                            cuda::gdn_dev_qkv() + (size_t)t * qkvD,
                                            cuda::native_stream())) gdn_dev = false;
                                        if (gdn_dev && !cuda::gdnh_rec(gi, (int)t, 4,
                                            cuda::gdn_dev_z() + (size_t)t * inner,
                                            cuda::native_stream())) gdn_dev = false;
                                    }
                                }
                            if (ghashOn && !capchk("gdn: post-stagehash", L))
                                return false;
                        }
                    }
                }

                // P4d: submit the qkv/gate group async, then run the CPU alpha/beta dots
                // inside its GPU execution window. Falls back to the blocking path if the
                // submit is refused for any reason.
                bool gdn_async = false;
                if (!gdn_dev && T == 1 && gdn_overlap_wanted() &&
                    !cuda::step_capture_active()) {
                    NativeEntry e0, e1;
                    if (native_resolve(m, L_name(L, "attn_qkv.weight"), e0) &&
                        native_resolve(m, L_name(L, "attn_gate.weight"), e1)) {
                        const int sl[2] = { e0.slot, e1.slot };
                        const int kd[2] = { e0.kind, e1.kind };
                        const int64_t rr[2] = { e0.rows, e1.rows };
                        const int64_t cc[2] = { e0.cols, e1.cols };
                        float* yy[2] = { qkv.at(0), z.at(0) };
                        ScopedNs _t(g_ns_dense);
                        gdn_async = cuda::native_gemv_group_submit(2, sl, kd, rr, cc, cur.at(0), yy);
                        if (gdn_async) g_native_ok_count.fetch_add(2);   // submit bypasses gemv_gpu_group's counter
                    }
                }
                if (!gdn_async && !gdn_dev) {
                    const std::string gn[2] = { L_name(L, "attn_qkv.weight"), L_name(L, "attn_gate.weight") };
                    float* gy[2] = { qkv.at(0), z.at(0) };
                    const int64_t ys2[2] = { qkvD, inner };
                    gemv_gpu_group_t(m, gn, 2, cur.at(0), E, gy, ys2, (int)T, err);
                }
                // 2 x [2560 x 48] fp64 dots per token were SERIAL: 8.85M MACs per
                // token on one thread (~2.2 ms). Rows are independent, so a block
                // partition over the 96 rows gives identical values.
                // D9: wait for the dot D2H by EVENT only (recorded in
                // gdn_dev_ab_fetch after the copies). The qkv/gate GEMV that was
                // queued after the dots stays in flight while the host runs the
                // sig/splus transform. On wait failure fall back to the host
                // dots (recompute is idempotent and row-independent).
                if (abdev && !gatedev && !cuda::gdn_dev_ab_wait()) abdev = false;
                if (!abdev && !gatedev) {
                    SubNs _t(P_GDN_AB);
                    const int64_t tot = 2 * Hv;
                    // P11-Q.5: this is GLUE, not compute. 2*Hv row-vectors cost
                    // ~2.2 ms serial at T=1; pool wake measures 2-16 ms on this
                    // box (pool header comment, "pool: slow wake" lines). Below
                    // this many row-vectors the single-thread schedule is the
                    // FASTER one, not a fallback. partition(nth=1) covers every
                    // row on the caller; dots are row-independent -> identical
                    // bits at any split.
                    const int pnt = (tot * T <= 128) ? 1 : nt;
                    parallel_for(pnt, [&](int tid, int nth) {
                        const int64_t j0 = (tot * tid) / nth, j1 = (tot * (tid + 1)) / nth;
                        for (int64_t t = 0; t < T; ++t) {
                            const float* x = cur.at(t);
                            for (int64_t j = j0; j < j1; ++j) {
                                if (j < Hv) al.at(t)[j] = (float)dot(Wa->row(j), x, Wa->cols);
                                else        be.at(t)[j - Hv] = (float)dot(Wb->row(j - Hv), x, Wb->cols);
                            }
                        }
                        });
                }
                // P4d: collect the async qkv/gate group. On failure, recompute synchronously
                // so qkv/z are always valid before the conv reads them.
                if (gdn_async) {
                    bool ok;
                    { ScopedNs _t(g_ns_dense); ok = cuda::native_gemv_group_finish(); }
                    if (!ok) {
                        for (int64_t t = 0; t < T; ++t) {
                            const std::string gn[2] = { L_name(L, "attn_qkv.weight"), L_name(L, "attn_gate.weight") };
                            float* gy[2] = { qkv.at(t), z.at(t) };
                            gemv_gpu_group(m, gn, 2, cur.at(t), gy, err);
                        }
                    }
                }
                // D9-B: with the gate chain on device, gg/be live in dgg/dbe;
                // the host arrays stay stale and must not be read or rewritten.
                if (!gatedev)
                    for (int64_t t = 0; t < T; ++t)
                        for (int64_t h = 0; h < Hv; ++h) {
                            be.at(t)[h] = sig(be.at(t)[h]);
                            gg.at(t)[h] = splus(al.at(t)[h] + dt[h]) * sa[h];
                        }

                const int64_t kern = hp.ssm_conv;
                const int64_t conv_hist = kern - 1;
                const std::vector<float>* pwT = cached_convT(m, L_name(L, "ssm_conv1d.weight"),
                    qkvD, kern, err);
                if (!pwT) return false;
                if (gdn_dev) {
                    float* dgg = cuda::gdn_dev_gg();
                    float* dbe = cuda::gdn_dev_be();
                    float* dq = cuda::gdn_dev_qn();
                    float* dk = cuda::gdn_dev_kn();
                    float* dc = cuda::gdn_dev_conv();
                    float* dov = cuda::gdn_dev_o();
                    float* dst = cuda::gdn_dev_state(gdn_gidx);
                    float* dhi = cuda::gdn_dev_hist(gdn_gidx);
                    float* dwt = cuda::gdn_dev_wT(gdn_gidx);
                    float* dsn = cuda::gdn_dev_sn(gdn_gidx);
                    cudaStream_t s = cuda::native_stream();
                    bool ok = dgg && dbe && dq && dk && dc && dov && dst && dhi && dwt && dsn;
                    if (ok) ok = cuda::gdn_dev_acquire(gdn_gidx,
                        ctx->gdn_state[gdn_gidx].data(), ctx->gdn_conv[gdn_gidx].data());
                    if (!capchk("gdn: post-acquire", L)) return false;
                    if (ok) ok = cuda::gdn_dev_load(gdn_gidx, pwT->data(), pwT->size(),
                        sn.data(), &dt[0], &sa[0]);
                    if (!capchk("gdn: post-load", L)) return false;
                    ScopedNs _gd(g_ns_gdn);
                    // D3b-2: with the device residual AND the mix chain both
                    // live, the chain + ssm_out GEMV + combine go into ONE
                    // graph per layer: blk is written straight into the device
                    // rc blk and combined there. No D2H of o or blk, no sync,
                    // no uploads. Refuses (chain-only path) on any miss.
                    static int gbOn = -1;
                    if (gbOn < 0) { const char* e = getenv("FNX_GDN_BODY"); gbOn = (e && e[0] == '0') ? 0 : 1; }
                    if (ok && gbOn && T == 1 && resdev && mixA_chain) {
                        NativeEntry esB;
                        if (native_resolve(m, L_name(L, "ssm_out.weight"), esB) &&
                            esB.cols == inner && esB.rows == E) {
                            if (cuda::native_gdn_body(gdn_gidx,
                                (int)Hk, (int)Hv, (int)Sk, (int)qkvD, (int)inner,
                                eps, 1.0f / sqrtf((float)Sk), cfg.gdn_tiled ? 1 : 0,
                                gatedev ? nullptr : gg.at(0), gatedev ? nullptr : be.at(0),
                                inj.at(0),
                                esB.slot, esB.kind, esB.rows, esB.cols, (int)HC)) {
                                attnBody = true;
                            } else cudaGetLastError();
                            if (L == 0)
                                LOGI("gdn: body taken=%d attnBody=%d L0", 1, (int)attnBody);
                            if (attnBody && !capchk("gdn: post-body", L)) return false;
                        } else if (cuda::step_capture_active()) {
                            cudaGetLastError();
                            err = "walk: ssm_out native resolve failed L" + std::to_string((int)L);
                            return false;
                        } else cudaGetLastError();
                    }
                    if (vwWin) {
                        // P11-H: window chain. The raw alpha/beta staged by
                        // the per-row pair loop feeds the gate nodes IN the
                        // graph (ab_dev=1), same shape as the T=1 chain.
                        ok = gatedev && gdn_dev && cuda::native_gdn_chain_w(
                            gdn_gidx,
                            (int)Hk, (int)Hv, (int)Sk, (int)qkvD, (int)inner, (int)T,
                            eps, 1.0f / sqrtf((float)Sk), cfg.gdn_tiled ? 1 : 0,
                            nullptr, nullptr, nullptr, 1);
                        if (!ok) {
                            err = "walk window: gdn chain_w refused L"
                                + std::to_string((int)L);
                            return false;
                        }
                    }
                    else if (ok && !attnBody) ok = (T == 1)
                        ? cuda::native_gdn_chain(gdn_gidx,
                            (int)Hk, (int)Hv, (int)Sk, (int)qkvD, (int)inner,
                            eps, 1.0f / sqrtf((float)Sk), cfg.gdn_tiled ? 1 : 0,
                            gatedev ? nullptr : gg.at(0), gatedev ? nullptr : be.at(0),
                            o.at(0), gdn_chain_deferred())
                        : cuda::native_gdn_chain_T(gdn_gidx,
                            (int)Hk, (int)Hv, (int)Sk, (int)qkvD, (int)inner, (int)T,
                            eps, 1.0f / sqrtf((float)Sk), cfg.gdn_tiled ? 1 : 0,
                            gg.at(0), be.at(0), o.at(0));
                    if (attnBody) g_native_ok_count.fetch_add((int64_t)T);
                    if (!ok) {
                        // Fail closed: recompute qkv/z on host and let every
                        // guarded block below run the CPU path unchanged.
                        cudaGetLastError();
                        gdn_dev = false;
                        if (gatedev) {
                            // The host never saw al/be/gg/be. Fill them now
                            // (row-independent dots + the plain transform) so
                            // the CPU path below has valid inputs.
                            for (int64_t t = 0; t < T; ++t) {
                                const float* x = cur.at(t);
                                for (int64_t j = 0; j < 2 * Hv; ++j)
                                    if (j < Hv) al.at(t)[j] = (float)dot(Wa->row(j), x, Wa->cols);
                                    else        be.at(t)[j - Hv] = (float)dot(Wb->row(j - Hv), x, Wb->cols);
                            }
                            for (int64_t t = 0; t < T; ++t)
                                for (int64_t h = 0; h < Hv; ++h) {
                                    be.at(t)[h] = sig(be.at(t)[h]);
                                    gg.at(t)[h] = splus(al.at(t)[h] + dt[h]) * sa[h];
                                }
                            gatedev = false;
                        }
                        const std::string gn2[2] = { L_name(L, "attn_qkv.weight"), L_name(L, "attn_gate.weight") };
                        float* gy2[2] = { qkv.at(0), z.at(0) };
                        const int64_t ys2b[2] = { qkvD, inner };
                        gemv_gpu_group_t(m, gn2, 2, cur.at(0), E, gy2, ys2b, (int)T, err);
                    }
                    // FNX_STAGE: fingerprint every stage of the device GDN
                    // chain (diagnostic). In the capture walk these become
                    // copy nodes (first replay's values); in an eager run the
                    // same call records synchronously at FNX_STAGE_POS.
                    if (ok && (int)L == g_stgLayer && cuda::mg_stage_on() && T == 1) {
                        const float* sb[MG_ST_NSLOTS];
                        int sn[MG_ST_NSLOTS];
                        int sc = 0;
                        sb[sc] = cuda::gdn_dev_x();      sn[sc++] = (int)qkvD;
                        sb[sc] = cuda::gdn_dev_qkv();    sn[sc++] = (int)qkvD;
                        sb[sc] = cuda::gdn_dev_ab_out(); sn[sc++] = (int)(2 * Hv);
                        sb[sc] = cuda::gdn_dev_gg();     sn[sc++] = (int)Hv;
                        sb[sc] = cuda::gdn_dev_be();     sn[sc++] = (int)Hv;
                        sb[sc] = cuda::gdn_dev_conv();   sn[sc++] = (int)qkvD;
                        sb[sc] = cuda::gdn_dev_qn();     sn[sc++] = (int)(Hk * Sk);
                        sb[sc] = cuda::gdn_dev_ssm();    sn[sc++] = (int)qkvD;
                        sb[sc] = cuda::gdn_dev_o();      sn[sc++] = (int)inner;
                        sb[sc] = resdev ? cuda::rc_blk_dev() : nullptr; sn[sc++] = (int)E;
                        // s10: the EXACT vectors the D2 combine kernel reads.
                        sb[sc] = resdev ? cuda::rc_inj_dev() : nullptr; sn[sc++] = (int)HC;
                        sb[sc] = resdev ? cuda::rc_cur_dev() : nullptr; sn[sc++] = (int)E;
                        sb[sc] = resdev ? cuda::rc_res_dev() : nullptr; sn[sc++] = (int)W;
                        if (!cuda::mg_stage_record((int)L, (int)pos_start, sb, sn, sc)) {
                            LOGW("stage: record refused L%d", (int)L);
                            ok = false;
                        }
                    }
                }
                if (!gdn_dev) {
                    SubNs _t(P_GDN_CONV);
                    const int gidx = use_cache ? ctx->gdn_layer_idx[L] : -1;
                    for (int64_t t = 0; t < T; ++t) {
                        const float* srcs[16];
                        for (int64_t k = 0; k < kern && k < 16; ++k) {
                            const int64_t src = t + k - (kern - 1);
                            if (src >= 0) srcs[k] = qkv.at(src);
                            else {
                                const int64_t hi2 = conv_hist + src;
                                srcs[k] = (gidx >= 0 && hi2 >= 0)
                                    ? ctx->gdn_conv[gidx].data() + (size_t)(hi2 * qkvD)
                                    : nullptr;
                            }
                        }
                        conv::rows_avx2(pwT->data(), qkvD, kern, srcs, gdnC.at(t), false);
                    }
                }

                if (use_cache && !gdn_dev) {
                    const int gidx = ctx->gdn_layer_idx[L];
                    if (gidx >= 0) {
                        for (int64_t i = 0; i < conv_hist - T && i < conv_hist; ++i)
                            std::copy(ctx->gdn_conv[gidx].begin() + (size_t)((i + T) * qkvD),
                                ctx->gdn_conv[gidx].begin() + (size_t)((i + T + 1) * qkvD),
                                ctx->gdn_conv[gidx].begin() + (size_t)(i * qkvD));
                        const int64_t cc = std::min(T, conv_hist);
                        for (int64_t i = 0; i < cc; ++i)
                            std::copy(qkv.at(T - cc + i), qkv.at(T - cc + i) + qkvD,
                                ctx->gdn_conv[gidx].begin() + (size_t)((conv_hist - cc + i) * qkvD));
                    }
                }

                // 10240 contiguous floats per token -> one 8-wide pass instead of 10240
                // scalar expf inside the channel/tap loop. Same values, same order.
                if (!gdn_dev)
                    for (int64_t t = 0; t < T; ++t) silu_inplace(gdnC.at(t), qkvD);

                const float qsc = (g_ref.on && g_ref.gdn_qsc == 1)
                    ? 1.0f : 1.0f / sqrtf((float)Sk);
                for (int64_t t = 0; !gdn_dev && t < T; ++t) {
                    SubNs _n(P_NORM);
                    for (int64_t h = 0; h < Hk; ++h) {
                        l2_norm(gdnC.at(t) + h * Sk, qn.at(t) + h * Sk, Sk, eps);
                        for (int64_t i = 0; i < Sk; ++i) qn.at(t)[h * Sk + i] *= qsc;
                        l2_norm(gdnC.at(t) + Hk * Sk + h * Sk, kn.at(t) + h * Sk, Sk, eps);
                    }
                }

                // Operate DIRECTLY on the cached state. The old path zero-init a
                // 3.1 MB local, copied the cache in, and copied it back out:
                // 9.4 MB per GDN layer = 338 MB/token of pure memcpy (~15 ms),
                // all of it outside the recurrence timer. Same values, zero copies.
                std::vector<float> S_local;
                float* Sptr = nullptr;
                if (use_cache) {
                    const int gidx = ctx->gdn_layer_idx[L];
                    if (gidx >= 0) Sptr = ctx->gdn_state[gidx].data();
                }
                if (!Sptr) {
                    S_local.assign((size_t)(Hv * Sk * Sk), 0.0f);
                    Sptr = S_local.data();
                }

                // ---- recurrence: parallel over V-heads, sequential in t within a head.
                // Heads are independent (disjoint Sh and o ranges); kv/d MUST be
                // per-thread. Bit-identical to the serial h-inner/t-outer order.
                const int64_t grp = Hv / Hk;
                if (!gdn_dev) {
                    // The CPU recurrence reads/writes the HOST state and history.
                    // If the device owns them, pull them back first.
                    if (use_cache && ctx) {
                        const int gi2 = ctx->gdn_layer_idx[L];
                        if (gi2 >= 0) cuda::gdn_dev_release(gi2,
                            ctx->gdn_state[gi2].data(), ctx->gdn_conv[gi2].data());
                    }
                    ScopedNs _timer(g_ns_gdn);
                    const int gnt = (int)std::min<int64_t>((int64_t)nt, Hv);
                    auto gdn_body = [&](int tid, int nth) {
                            std::vector<float> kv((size_t)Sk), d((size_t)Sk);
                            for (int64_t h = tid; h < Hv; h += nth) {
                                const bool tiled = g_ref.on ? (g_ref.hmap == 0) : cfg.gdn_tiled;
                                const int64_t hk = tiled ? (h / grp) : (h % Hk);
                                float* Sh = Sptr + (size_t)h * Sk * Sk;
                                for (int64_t t = 0; t < T; ++t) {
                                    const float* k = kn.at(t) + hk * Sk;
                                    const float* q = qn.at(t) + hk * Sk;
                                    const float* v = gdnC.at(t) + 2 * Hk * Sk;
                                    const float dec = expf(gg.at(t)[h]);
                                    const float bet = be.at(t)[h];
                                    for (int64_t j = 0; j < Sk; ++j) {
                                        float* r = Sh + (size_t)j * Sk;
                                        kv[j] = (float)dot(r, k, Sk) * ((g_ref.on && g_ref.gdn_dec == 1) ? 1.0f : dec);
                                        d[j] = (v[h * Sk + j] - kv[j]) * bet;
                                    }
                                    // P2c AVX2: Vectorized state update + fp64 accumulation.
                                    // Processes 8 floats per iteration. The summation order changes
                                    // from sequential to SIMD-tree (plan allows this: "order change -> re-baseline").
                                    // UPDATE: fp32 throughout. Two independent fp32
                                    // accumulators, one hsum. The state update is
                                    // the SAME fp32 FMA it always was, in the SAME
                                    // element order, so the state trajectory is
                                    // unchanged; only o's summation tree moves.
                                    for (int64_t j = 0; j < Sk; ++j) {
                                        float* r = Sh + (size_t)j * Sk;
                                        const float dj = d[j];
                                        const __m256 v_dec = _mm256_set1_ps(dec);
                                        const __m256 v_dj = _mm256_set1_ps(dj);
                                        __m256 acc0 = _mm256_setzero_ps();
                                        __m256 acc1 = _mm256_setzero_ps();
                                        int64_t i = 0;
                                        for (; i + 16 <= Sk; i += 16) {
                                            const __m256 n0 = _mm256_fmadd_ps(v_dec,
                                                _mm256_loadu_ps(r + i),
                                                _mm256_mul_ps(_mm256_loadu_ps(k + i), v_dj));
                                            _mm256_storeu_ps(r + i, n0);
                                            acc0 = _mm256_fmadd_ps(n0, _mm256_loadu_ps(q + i), acc0);
                                            const __m256 n1 = _mm256_fmadd_ps(v_dec,
                                                _mm256_loadu_ps(r + i + 8),
                                                _mm256_mul_ps(_mm256_loadu_ps(k + i + 8), v_dj));
                                            _mm256_storeu_ps(r + i + 8, n1);
                                            acc1 = _mm256_fmadd_ps(n1, _mm256_loadu_ps(q + i + 8), acc1);
                                        }
                                        float tail = 0.0f;
                                        for (; i < Sk; ++i) {
                                            r[i] = dec * r[i] + k[i] * dj;
                                            tail += r[i] * q[i];
                                        }
                                        const __m256 s = _mm256_add_ps(acc0, acc1);
                                        __m128 t4 = _mm_add_ps(_mm256_castps256_ps128(s),
                                            _mm256_extractf128_ps(s, 1));
                                        t4 = _mm_hadd_ps(t4, t4);
                                        t4 = _mm_hadd_ps(t4, t4);
                                        o.at(t)[(size_t)h * Sk + j] = _mm_cvtss_f32(t4) + tail;
                                    }
                                }
                            }
                        };
                    parallel_for(gnt, gdn_body);
                }

                // epilogue stays SERIAL: gemv_gpu uses shared native x/y scratch
                for (int64_t t = 0; !gdn_dev && t < T; ++t) {
                    for (int64_t h = 0; h < Hv; ++h) {
                        SubNs _epi(P_GDN_EPI);
                        float tmp[512];
                        rms_norm(o.at(t) + h * Sk, tmp, Sk, eps);
                        float* od = o.at(t) + h * Sk;
                        const float* zd = z.at(t) + h * Sk;
                        if (g_ref.on && g_ref.gdn_normord == 1) {
                            // gate BEFORE the norm: rms_norm(o * sig(z)) * w
                            for (int64_t j = 0; j < Sk; ++j) {
                                const double a = (double)zd[j];
                                od[j] = (float)((double)od[j] * (1.0 / (1.0 + exp(-a))));
                            }
                            rms_norm(od, tmp, Sk, eps);
                            for (int64_t j = 0; j < Sk; ++j) od[j] = tmp[j] * sn[j];
                            continue;
                        }
                        if (g_ref.on && g_ref.gdn_gate == 1) {
                            for (int64_t j = 0; j < Sk; ++j) {
                                const double a = (double)zd[j];
                                od[j] = (float)((double)tmp[j] * (double)sn[j] * (a / (1.0 + exp(-a))));
                            }
                            continue;
                        }
                        int64_t i = 0;
                        if (fast_sig() && !g_ref.on) {
                            for (; i + 8 <= Sk; i += 8) {
                                const __m256 s = sig_ps256(_mm256_loadu_ps(zd + i));
                                const __m256 w = _mm256_mul_ps(_mm256_loadu_ps(tmp + i),
                                    _mm256_loadu_ps(sn.data() + i));
                                _mm256_storeu_ps(od + i, _mm256_mul_ps(w, s));
                            }
                        }
                        for (; i < Sk; ++i) od[i] = tmp[i] * sn[i] * sig(zd[i]);
                    }
                }
                // BISECT ONLY. Default OFF = the shipped, verified state.
                // The loop split is value-identical either way (no cross-t
                // dependency in the epilogue), so both arms differ ONLY in
                // whether this one projection uses the FP16 GEMM.
                {
                    // DEFAULT ON 2026-12-19. The old rejection (30/32 top-1,
                    // KL 0.013157) was under the 32/32-ids gate on the fp64
                    // baseline. Re-measured on fp32: KL 0.051188 -> 0.051190
                    // (+0.000002), top1 MATCH, mass 99.9440% -- PASS.
                    // dense/chunk 5617 -> 5070 (-9.7%), prefill 68.77 -> 65.45 s,
                    // 49.7 -> 52.2 t/s. fp16 in, CUBLAS_COMPUTE_32F accumulate.
                    // FNX_GEMM_T_SSMOUT=0 restores the bit-exact tiled path.
                    static int on = -1;
                    if (on < 0) { const char* e = getenv("FNX_GEMM_T_SSMOUT"); on = (e && e[0] == '0') ? 0 : 1; }
                    static int mt = -1;
                    // DEFAULT ON 2026-12-03. Bit-exact: 32/32, RMS 0.050234,
                    // KL 0.007455 identical to six digits. groups +2304 = 36x64.
                    // dense 9124.7 -> 8693.3 ms (-4.7%), prefill 144.3 -> 141.1 s.
                    // No VRAM cost (reuses mt_buf). FNX_SSMOUT_MT=0 restores.
                    if (mt < 0) { const char* e = getenv("FNX_SSMOUT_MT"); mt = (e && e[0] == '0') ? 0 : 1; }
                    // Hoisted: the old else branch rebuilt this string 512x per
                    // layer = 36,864 two-allocation constructions per chunk.
                    const std::string oname = L_name(L, "ssm_out.weight");
                    // P10a.4: when the GDN chain ran, o is ALREADY on device.
                    // Read it there -- removes the H2D of o (T*inner*4 per layer,
                    // 453 MB/chunk at T=512). The D2H of blk and its sync remain:
                    // blk feeds the host HC/residual path. Removing THAT sync
                    // needs the residual on device, which is the whole-step work.
                    bool ssm_dev = false;
                    if (gdn_dev && !attnBody) {
                        NativeEntry es;
                        float* dxs = cuda::gdn_dev_o();
                        float* dys = cuda::gdn_dev_ssm();
                        if (dxs && dys && native_resolve(m, oname, es) &&
                            es.cols == inner && es.rows == E) {
                            const int sl1[1] = { es.slot };
                            const int kd1[1] = { es.kind };
                            const int64_t rr1[1] = { es.rows };
                            const int64_t cc1[1] = { es.cols };
                            float* dy1[1] = { dys };
                            bool vwoff = false;
                            if (vwWin) {
                                // P11-H: the window blk is the rc-blk stage
                                // (T contiguous rows of E). combine reads it
                                // from the same base; no D2H, no host copy.
                                vwoff = true;
                                float* dyb = cuda::rc_blk_dev(0);
                                dy1[0] = dyb;
                                ScopedNs _t(g_ns_dense);
                                ssm_dev = dyb && cuda::native_gemm_t_dev(1, sl1, kd1,
                                    rr1, cc1, dxs, inner, dy1, (int)T);
                            }
                            else {
                                ScopedNs _t(g_ns_dense);
                                ssm_dev = (T == 1)
                                    ? cuda::native_gemv_group_dev(1, sl1, kd1, rr1, cc1, dxs, dy1)
                                    : cuda::native_gemm_t_dev(1, sl1, kd1, rr1, cc1, dxs, inner, dy1, (int)T);
                            }
                            if (ssm_dev && !vwoff && cuda::step_capture_active())
                                LOGE("gdn: ssm D2H+SYNC inside capture L%u (illegal op)", L);
                            if (ssm_dev && !vwoff) {
                                cudaStream_t s2 = cuda::native_stream();
                                if (cudaMemcpyAsync(blk.at(0), dys, (size_t)(T * E) * 4,
                                    cudaMemcpyDeviceToHost, s2) == cudaSuccess &&
                                    cudaStreamSynchronize(s2) == cudaSuccess) {
                                    g_native_ok_count.fetch_add((int64_t)T);
                                }
                                else { cudaGetLastError(); ssm_dev = false; }
                            }
                            else if (ssm_dev) g_native_ok_count.fetch_add((int64_t)T);
                        }
                    }
                    if (ssm_dev || attnBody) { /* blk: device via ssm GEMV or the body graph */ }
                    else {
                        // Every fallback reads o on the host. If the chain ran
                        // deferred, sync once and pull it back before use.
                        if (T == 1 && gdn_dev && gdn_chain_deferred() &&
                            !cuda::native_gdn_chain_harvest(gdn_gidx, o.at(0))) {
                            err = "gdn chain harvest failed"; return false;
                        }
                        if (on) {
                            float* oy = blk.at(0);
                            const int64_t oys = E;
                            gemv_gpu_group_t(m, &oname, 1, o.at(0), inner, &oy, &oys, (int)T, err);
                        }
                        else if (mt && T > 1) {
                            float* oy = blk.at(0);
                            const int64_t oys = E;
                            gemv_gpu_multi_t(m, &oname, 1, o.at(0), inner, &oy, &oys, (int)T, err);
                        }
                        else {
                            for (int64_t t = 0; t < T; ++t)
                                gemv_gpu(m, oname, o.at(t), blk.at(t), err);
                        }
                    }
                }
                if (!capchk("after GDN arm", L)) return false;
            }
            else {
                // ===== QSA =====
                const int64_t Dh = hp.head_dim, Hq = hp.n_head, Hkv = hp.n_head_kv;
                const int64_t grp = Hq / Hkv;
                const std::vector<float>* pnq = cached_vec(m, L_name(L, "attn_q_norm.weight"), err);
                const std::vector<float>* pnk = cached_vec(m, L_name(L, "attn_k_norm.weight"), err);
                if (!pnq || !pnk) return false;
                const std::vector<float>& nq = *pnq;  const std::vector<float>& nk = *pnk;

                // ---- P6a indexer geometry ----
                const int64_t ID = hp.idx_head_dim;        // 128
                const int64_t IH = hp.idx_heads;           // 4
                const int64_t KP = hp.idx_kpool;           // 4
                const int qi = use_cache ? ctx->qsa_layer_idx[L] : -1;
                const bool idx_on = use_cache && qsa_idx_wanted()
                    && KP > 0 && ID > 0 && IH > 0 && qi >= 0;
                const std::vector<float>* inq = nullptr;
                const std::vector<float>* ink = nullptr;
                static Act IQr, IKr;                       // raw projections
                static std::vector<float> iqz, psum, pnorm;
                if (idx_on) {
                    inq = cached_vec(m, L_name(L, "indexer.q_norm.weight"), err);
                    ink = cached_vec(m, L_name(L, "indexer.k_norm.weight"), err);
                    if (!inq || !ink) return false;
                    IQr.alloc_nz(T, IH * ID);
                    IKr.alloc_nz(T, ID);
                    iqz.resize((size_t)(IH * ID));
                    psum.resize((size_t)ID);
                    pnorm.resize((size_t)ID);
                }

                static Act Qf, Kf, Vf, q, k, v, g, ao;
                Qf.alloc_nz(T, 2 * Hq * Dh); Kf.alloc_nz(T, Hkv* Dh); Vf.alloc_nz(T, Hkv* Dh);
                q.alloc_nz(T, Hq* Dh); k.alloc_nz(T, Hkv* Dh); v.alloc_nz(T, Hkv* Dh);
                g.alloc_nz(T, Hq* Dh); ao.alloc_nz(T, Hq* Dh);
                // P11-D D4a: run the whole head chain on device at T=1 - qkv
                // group GEMV, split/rms_norm (bit-exact with the host loop) and
                // rope (device pos table) queued on native_stream, one D2H+sync
                // at the tail. FNX_QSA_DEV=0 restores the host path below.
                static const bool qsa_dev_want = [] {
                    const char* e = getenv("FNX_QSA_DEV"); return !(e && e[0] == '0'); }();
                bool qsaDev = false;
                float *qsaDevQ = nullptr, *qsaDevK = nullptr, *qsaDevV = nullptr;
                if (qsa_dev_want && (T == 1 || vwWin) && !g_ref.on &&
                    Hq <= 32 && Hkv <= 4 && Dh <= 256 && (Dh % 16) == 0 &&
                    hp.rope_dims >= 2 && (hp.rope_dims % 2) == 0 && hp.rope_dims <= Dh &&
                    cuda::gdn_dev_ready()) {
                    static bool qsa_block_logged = false;
                    if (!qsa_block_logged) {
                        qsa_block_logged = true;
                        fprintf(stderr, "  qsa dev: block reached layer %u\n", L);
                    }
                    NativeEntry e0, e1, e2;
                    if (native_resolve(m, L_name(L, "attn_q.weight"), e0) &&
                        native_resolve(m, L_name(L, "attn_k.weight"), e1) &&
                        native_resolve(m, L_name(L, "attn_v.weight"), e2) &&
                        e0.cols == E && e1.cols == E && e2.cols == E &&
                        e0.rows == 2 * Hq * Dh && e1.rows == Hkv * Dh && e2.rows == Hkv * Dh) {
                        const int sl[3] = { e0.slot, e1.slot, e2.slot };
                        const int kd[3] = { e0.kind, e1.kind, e2.kind };
                        const int64_t rr[3] = { e0.rows, e1.rows, e2.rows };
                        const int64_t cc[3] = { e0.cols, e1.cols, e2.cols };
                        float* dx = mixA_chain ? cuda::rc_cur_dev() : cuda::gdn_dev_x();
                        if (vwWin) {
                            // P11-H: one head chain for ALL window rows.
                            // q/k/v/g device rows stay in the head chain's
                            // W-frame region (dq_out/dk_out/dv_out/dg_out);
                            // the host mirror lands in the T-row Acts.
                            float* dgo = nullptr;
                            qsaDev = mixA_chain && cuda::native_qsa_head_dev_w(
                                sl, kd, rr, cc, dx,
                                nq.data(), nk.data(), eps, (int)Hq, (int)Hkv, (int)Dh,
                                (int)hp.rope_dims, hp.rope_base,
                                rope_gptj_wanted() ? 1 : 0, (long long)pos_start, (int)T,
                                Qf.at(0), Kf.at(0), Vf.at(0), g.at(0),
                                &qsaDevQ, &qsaDevK, &qsaDevV, &dgo);
                            if (!qsaDev) cudaGetLastError();
                        }
                        else if (dx && (mixA_chain || cudaMemcpyAsync(dx, cur.at(0), (size_t)E * 4,
                            cudaMemcpyHostToDevice, cuda::native_stream()) == cudaSuccess))
                            qsaDev = cuda::native_qsa_head_dev(sl, kd, rr, cc, dx,
                                nq.data(), nk.data(), eps, (int)Hq, (int)Hkv, (int)Dh, (int)hp.rope_dims,
                                hp.rope_base, rope_gptj_wanted() ? 1 : 0, (long long)pos_start,
                                q.at(0), k.at(0), v.at(0), g.at(0),
                            &qsaDevQ, &qsaDevK, &qsaDevV);
                        if (!qsaDev) cudaGetLastError();
                    }
                }
                if (!capchk("after QSA head", L)) return false;
                if (!qsaDev) {
                    const std::string qn[3] = { L_name(L, "attn_q.weight"), L_name(L, "attn_k.weight"),
                                                L_name(L, "attn_v.weight") };
                    float* qy[3] = { Qf.at(0), Kf.at(0), Vf.at(0) };
                    const int64_t ys3[3] = { 2 * Hq * Dh, Hkv * Dh, Hkv * Dh };
                    gemv_gpu_group_t(m, qn, 3, cur.at(0), E, qy, ys3, (int)T, err);
                }
                for (int64_t t = 0; !qsaDev && t < T; ++t) {
                    if (g_ref.on && g_ref.qsplit == 1) {
                        const int64_t n = Hq * Dh;
                        for (int64_t h = 0; h < Hq; ++h)
                            rms_norm_w(Qf.at(t) + h * Dh, q.at(t) + h * Dh, Dh, eps, nq.data());
                        std::copy(Qf.at(t) + n, Qf.at(t) + 2 * n, g.at(t));
                    }
                    else {
                        for (int64_t h = 0; h < Hq; ++h) {
                            rms_norm_w(Qf.at(t) + h * 2 * Dh, q.at(t) + h * Dh, Dh, eps, nq.data());
                            std::copy(Qf.at(t) + h * 2 * Dh + Dh, Qf.at(t) + h * 2 * Dh + 2 * Dh,
                                g.at(t) + h * Dh);
                        }
                    }
                    for (int64_t h = 0; h < Hkv; ++h) {
                        if (g_ref.on && g_ref.qsa_knorm == 1)
                            std::copy(Kf.at(t) + h * Dh, Kf.at(t) + (h + 1) * Dh, k.at(t) + h * Dh);
                        else
                            rms_norm_w(Kf.at(t) + h * Dh, k.at(t) + h * Dh, Dh, eps, nk.data());
                        std::copy(Vf.at(t) + h * Dh, Vf.at(t) + (h + 1) * Dh, v.at(t) + h * Dh);
                    }
                }

                const int64_t nr = hp.rope_dims, half = nr / 2;
                std::vector<double> freq((size_t)half);
                for (int64_t i = 0; i < half; ++i)
                    freq[i] = 1.0 / pow((double)hp.rope_base, (double)(2 * i) / (double)nr);
                auto rope = [&](float* x, int64_t pos) {
                    const bool gj = g_ref.on ? (g_ref.rope == 1) : rope_gptj_wanted();
                    for (int64_t i = 0; i < half; ++i) {
                        const double th = (double)pos * freq[i];
                        const float c = (float)cos(th), s = (float)sin(th);
                        const int64_t ia = gj ? 2 * i : i;
                        const int64_t ib = gj ? 2 * i + 1 : i + half;
                        const float a = x[ia], b = x[ib];
                        x[ia] = a * c - b * s;
                        x[ib] = a * s + b * c;
                    }
                    };
                // Scoped: the previous placement lived to the end of the QSA block and
                // so also timed the indexer, KV write, mask build, attention body and
                // attn_output GEMV. MEASURED overlap: rope - (att+idxmask+kvwrite) was a
                // constant ~267 ms/chunk (174.7 at T=344 = 344/512 x 265), which is the
                // real freq+rope+pooling cost. Bound the timer to the loop it names.
                {
                    SubNs _r(P_ROPE);
                    static const bool rdev = [] {
                        const char* e = getenv("FNX_QSA_ROPE_DEV");
                        return !(e && e[0] == '0');
                        }();
                    // qsaDev already roped q/k on device; skip both arms.
                    bool rope_dev = qsaDev;
                    if (rdev && !qsaDev && !g_ref.on && cuda::gdn_dev_ready()) {
                        rope_dev = cuda::native_rope_staged(q.at(0), k.at(0),
                            (int)Hq, (int)Hkv, (int)Dh, (int)nr, (int)T,
                            (long long)pos_start, (double)hp.rope_base,
                            rope_gptj_wanted() ? 1 : 0);
                    }
                    if (!rope_dev) {
                        for (int64_t t = 0; t < T; ++t) {
                            for (int64_t h = 0; h < Hq; ++h) rope(q.at(t) + h * Dh, pos_start + t);
                            for (int64_t h = 0; h < Hkv; ++h) rope(k.at(t) + h * Dh, pos_start + t);
                        }
                    }
                }

                // P11-D D10a-2: set true when the device indexer chain ran for
                // this call. Assigned in the builder block below; read by the
                // scorer block in a sibling scope - declared at layer scope.
                bool idxDev = false;

                // ---- P6a: indexer projections, eager pooling, query ----
                // Transcribed from build_qsa_sel. Both projections are BF16 with
                // cols=E, so the existing P4c merge path applies to this pair.
                //
                // Reference order (CONFIRMED, do not reorder):
                //   k_raw = k_proj(cur)                       F32, no norm/rope
                //   store                                     F16 round #1
                //   ((k0+k1)+k2)+k3, then *0.25f              sequential adds
                //   RMSNorm(k_norm) -> rope(pos = b*KP)       FIRST member
                //   store pooled                              F16 round #2
                //   q = q_proj -> RMSNorm(q_norm) -> rope(pos_start+t), NO rounding
                if (idx_on) {
                    const bool f16 = idx_f16_wanted();
                    const float inv_kp = 1.0f / (float)KP;
                    float* pooled = ctx->idx_pooled[(size_t)qi].data();
                    float* ring = ctx->idx_raw[(size_t)qi].data();
                    // P5b: both indexer projections read cur, so batch them
                    // over T. IQr/IKr are contiguous T-row Acts, so multi_t
                    // writes them directly. BF16 now has the bit-exact T-loop
                    // kernel. The pooling / norm / rope below stays per token
                    // and in the same order -- only the projections move.
                    static const bool idx_batch = [] {
                        const char* e = getenv("FNX_IDX_T");
                        return !(e && e[0] == '0');
                        }();
                    // P11-A: dense TC path (dequant->FP16 + one cuBLAS per tensor
                    // over all T columns). group_t tries TC first and falls back
                    // to multi_t, so the tile path stays reachable on refusal.
                    // FNX_GEMM_T_IDX=0 skips the TC attempt (multi_t only).
                    static const bool idx_tc = [] {
                        const char* e = getenv("FNX_GEMM_T_IDX");
                        return !(e && e[0] == '0');
                        }();
                    // P11-D D10a-2: the whole indexer chain on device at T=1
                    // (q/k gemv from the head chain's device cur, ring write,
                    // pool close, q norm+rope). Then the device pool rows and
                    // device iqz are the ONLY copies of this token's indexer
                    // state - the scorer arm below must take them, and if it
                    // refuses the forward fails loudly (a silent fallback to
                    // the host arrays would score stale rows).
                    // Gated exactly like the scorer arm: FNX_QSA_DEV/
                    // FNX_QSA_FUSED/QSA_POOL off -> pure host path.
                    static const bool idxdev_fused = [] {
                        const char* e = getenv("FNX_QSA_FUSED");
                        return !(e && e[0] == '0');
                        }();
                    if (qsaDev && (T == 1 || vwWin) && !g_ref.on &&
                        idx_on && qsa_dev_want && idxdev_fused && qsa_pool_wanted() &&
                        cuda::qsa_idx_dev_fits(pos_start + (vwWin ? T : 0))) {
                        NativeEntry eq, ek;
                        if (native_resolve(m, L_name(L, "indexer.q_proj.weight"), eq) &&
                            native_resolve(m, L_name(L, "indexer.k_proj.weight"), ek) &&
                            eq.cols == E && ek.cols == E &&
                            eq.rows == IH * ID && ek.rows == ID) {
                            const int isl[2] = { eq.slot, ek.slot };
                            const int ikd[2] = { eq.kind, ek.kind };
                            const int64_t irr[2] = { eq.rows, ek.rows };
                            const int64_t icc[2] = { eq.cols, ek.cols };
                            float* dx = mixA_chain ? cuda::rc_cur_dev() : cuda::gdn_dev_x();
                            if (dx && vwWin) {
                                // P11-H: one chain per window row; rowoff
                                // derives the ring slot / block close / rope
                                // tables from pos+rowoff (device-only).
                                idxDev = true;
                                for (int64_t t = 0; t < T && idxDev; ++t)
                                    idxDev = cuda::qsa_idx_dev_chain(qi,
                                        isl, ikd, irr, icc,
                                        dx + (size_t)t * E,
                                        inq->data(), ink->data(), eps, f16 ? 1 : 0,
                                        (double)hp.rope_base, (int)hp.rope_dims,
                                        rope_gptj_wanted() ? 1 : 0, pos_start,
                                        nullptr, nullptr, (int)t);
                            }
                            else if (dx)
                                idxDev = cuda::qsa_idx_dev_chain(qi, isl, ikd, irr, icc, dx,
                                    inq->data(), ink->data(), eps, f16 ? 1 : 0,
                                    (double)hp.rope_base, (int)hp.rope_dims,
                                    rope_gptj_wanted() ? 1 : 0, pos_start,
                                    ring, pooled);
                            if (!idxDev) cudaGetLastError();
                        }
                        if (idxDev) {
                            static bool idxdev_once = false;
                            if (!idxdev_once) {
                                idxdev_once = true;
                                fprintf(stderr, "  qsa idx dev: indexer chain active "
                                    "(no H2D, no host mirror)\n");
                            }
                        }
                        // P11-H: the window path is device-graph-only. A host
                        // indexer fallback inside the capture would poison it
                        // (measured: "capture INVALIDATED ... state=2"), so
                        // the walk refuses loudly instead.
                        if (vwWin && !idxDev) {
                            err = "walk: vw indexer chain refused at L" + std::to_string((int)L);
                            return false;
                        }
                    }
                    if (idx_batch && !idxDev) {
                        const std::string in[2] = { L_name(L, "indexer.q_proj.weight"),
                                                    L_name(L, "indexer.k_proj.weight") };
                        float* iy[2] = { IQr.at(0), IKr.at(0) };
                        const int64_t iys[2] = { IH * ID, ID };
                        if (idx_tc) gemv_gpu_group_t(m, in, 2, cur.at(0), E, iy, iys, (int)T, err);
                        else        gemv_gpu_multi_t(m, in, 2, cur.at(0), E, iy, iys, (int)T, err);
                    }
                    // host IQr/IKr/ring/pool/iqz are NOT rebuilt when the
                    // chain ran - the loop below is skipped entirely.
                    for (int64_t t = 0; t < T && !idxDev; ++t) {
                        if (!idx_batch) {
                            const std::string in[2] = { L_name(L, "indexer.q_proj.weight"),
                                                        L_name(L, "indexer.k_proj.weight") };
                            float* iy[2] = { IQr.at(t), IKr.at(t) };
                            gemv_gpu_group(m, in, 2, cur.at(t), iy, err);
                        }

                        const int64_t c = pos_start + t;   // append-only: cell == position
                        const int64_t b = c / KP, j = c % KP;
                        float* slot = ring + (size_t)(j * ID);
                        for (int64_t i = 0; i < ID; ++i)
                            slot[i] = f16 ? f16_round(IKr.at(t)[i]) : IKr.at(t)[i];
                        // P11-D D10a-1: mirror the indexer pool to the device
                        // so decode scoring skips the per-token pooled H2D.
                        // Any refusal is fail-closed: the H2D arm stays.
                        if (qsa_pool_wanted())
                            cuda::qsa_idx_append_dev(qi, c, slot, ink->data(),
                                eps, inv_kp, f16 ? 1 : 0,
                                (double)hp.rope_base, (int)hp.rope_dims,
                                rope_gptj_wanted() ? 1 : 0);

                        if (j == KP - 1) {                 // block complete
                            for (int64_t i = 0; i < ID; ++i) {
                                float a = ring[i];
                                for (int64_t u = 1; u < KP; ++u)
                                    a += ring[(size_t)(u * ID) + i];
                                psum[(size_t)i] = a * inv_kp;
                            }
                            rms_norm_w(psum.data(), pnorm.data(), ID, eps, ink->data());
                            rope(pnorm.data(), b * KP);
                            float* dst = pooled + (size_t)(b * ID);
                            for (int64_t i = 0; i < ID; ++i)
                                dst[i] = f16 ? f16_round(pnorm[(size_t)i]) : pnorm[(size_t)i];
                            // FNX_QSA_POOLDBG: byte-compare the device mirror
                            // row against THIS real builder output (the
                            // selftest only checks a host replica).
                            static const bool pool_dbg = [] {
                                const char* e = getenv("FNX_QSA_POOLDBG");
                                return e && e[0] == '1';
                                }();
                            if (pool_dbg) {
                                int r = cuda::qsa_pool_cmp_row(qi, (int)b, dst);
                                static std::atomic<int> nlog{ 0 };
                                static std::atomic<long long> ncmp{ 0 };
                                long long nc = ncmp.fetch_add(1) + 1;
                                // "gate inside a conditional may never
                                // execute": prove the compare RAN.
                                if ((nc & 2047) == 0)
                                    fprintf(stderr,
                                        "qsa pool cmp: %lld rows compared, %d diffs\n",
                                        nc, nlog.load());
                                if (r != 0 && nlog.load() < 24) {
                                    nlog.fetch_add(1);
                                    fprintf(stderr,
                                        "qsa pool cmp: L%d row %lld diff idx %d\n",
                                        qi, (long long)b, r);
                                    }
                                }
                        }

                        for (int64_t h = 0; h < IH; ++h)
                            rms_norm_w(IQr.at(t) + h * ID, iqz.data() + h * ID,
                                ID, eps, inq->data());
                        for (int64_t h = 0; h < IH; ++h)
                            rope(iqz.data() + h * ID, pos_start + t);
                    }
                }

                // Round to F16 and back BEFORE both the cache write and the
                // attention read, so prefill and decode see the same values a
                // F16 cache would return. q is not cached -> left at F32.
                if (kv_f16_wanted()) {
                    const int64_t kd = Hkv * Dh;
                    static bool once = false;
                    static std::atomic<long long> g_ovf{ 0 };
                    double mx = 0.0; long long ninf = 0, nidem = 0, nrel = 0;
                    for (int64_t t = 0; t < T; ++t) {
                        float* kp = k.at(t);
                        float* vp = v.at(t);
                        for (int64_t i = 0; i < kd; ++i) {
                            const float a = kp[i], b = vp[i];
                            const float ra = f16_round(a), rb = f16_round(b);
                            if (!once) {
                                const double aa = fabs((double)a), ab = fabs((double)b);
                                if (aa > mx) mx = aa;
                                if (ab > mx) mx = ab;
                                if (std::isfinite(a) && !std::isfinite(ra)) ++ninf;
                                if (std::isfinite(b) && !std::isfinite(rb)) ++ninf;
                                if (f16_round(ra) != ra) ++nidem;
                                if (f16_round(rb) != rb) ++nidem;
                                // half ULP is 2^-11 relative; allow 2^-10 slack
                                if (aa > 6.2e-5 && aa < 65504.0 &&
                                    fabs((double)ra - a) > aa * 9.765625e-4) ++nrel;
                                if (ab > 6.2e-5 && ab < 65504.0 &&
                                    fabs((double)rb - b) > ab * 9.765625e-4) ++nrel;
                            }
                            if (!std::isfinite(ra) && std::isfinite(a)) g_ovf.fetch_add(1);
                            if (!std::isfinite(rb) && std::isfinite(b)) g_ovf.fetch_add(1);
                            kp[i] = ra; vp[i] = rb;
                        }
                    }
                    if (!once) {
                        once = true;
                        LOGI("kv_f16 probe: n=%lld max|k,v|=%.6g overflow=%lld "
                            "non_idempotent=%lld rel_bound_violations=%lld",
                            (long long)(T * kd * 2), mx, ninf, nidem, nrel);
                    }
                    const long long ov = g_ovf.load();
                    if (ov > 0) {
                        static bool warned = false;
                        if (!warned) { warned = true; LOGW("kv_f16: %lld values overflowed to inf", ov); }
                    }
                }

                const int64_t kv_dim = Hkv * Dh;
                int64_t n_kv_total = T;
                if (use_cache) {
                    const int qidx = ctx->qsa_layer_idx[L];
                    if (qidx >= 0) {
                        SubNs _w(P_KVWRITE);
                        const size_t krb = ctx->kv_row_bytes();
                        // P9a: rotate V here -- AFTER the indexer has taken its
                        // key copy (its ReLU-sum score is NOT invariant under
                        // Hadamard) and BEFORE quantization, so prefill and
                        // decode store identical bytes. Strata's order:
                        // indexer append layer.cpp:1217, fwht256 at 1235.
                        if (ctx->kv_rot && Dh == 256)
                            for (int64_t t = 0; t < T; ++t) fwht256_row(v.at(t), Hkv);
                        for (int64_t t = 0; t < T; ++t) {
                            const int64_t cp = ctx->n_ctx + t;
                            if (cp < ctx->n_max_ctx) {
                                if (ctx->kv_q8) {
                                    // P11-D D5a: when the head chain ran, its
                                    // device k/v are byte-identical to these host
                                    // copies (selftest gate), so quantize the row
                                    // on-device and write both the window row and
                                    // the host pool row from there. Host v stays
                                    // rotated above: the CPU fallback needs it.
                                    static const bool kv_env_on = [] {
                                        const char* e = getenv("FNX_KV_DEV"); return !e || e[0] != '0'; }();
                                    bool kvdev = false;
                                    // P11-H: window rows land at cell cp =
                                    // n_cur+t; the head chain's device k/v W
                                    // frames hold row t at +t*(Hkv*Dh).
                                    if (kv_env_on && qsaDev && qsaDevK && qsaDevV) {
                                        const size_t koff = vwWin ? (size_t)t * (size_t)(Hkv * Dh) : 0;
                                        kvdev = cuda::qsa_kv_row_dev(qidx, (int)cp,
                                            qsaDevK + koff, qsaDevV + koff, (int)Hkv, (int)Dh,
                                            ctx->qsa_k8[qidx].data() + (size_t)cp * krb,
                                            ctx->qsa_v8[qidx].data() + (size_t)cp * krb);
                                    }
                                    if (!kvdev) {
                                    // Quantize ONCE here, before both the cache
                                    // read and the attention read, so prefill and
                                    // decode see identical values (same discipline
                                    // as the kv_f16 hook above).
                                    fnx::q8_quant_row(k.at(t),
                                        ctx->qsa_k8[qidx].data() + (size_t)cp * krb, kv_dim);
                                    fnx::q8_quant_row(v.at(t),
                                        ctx->qsa_v8[qidx].data() + (size_t)cp * krb, kv_dim);
                                    // P9c: mirror the row to the device window.
                                    // Same bytes the host cache holds, so the
                                    // device and host paths cannot disagree.
                                    // Outside the window kv_dev_put is a no-op
                                    // failure and the bulk path stays in use.
                                    cuda::kv_dev_put(qidx, false, (int)cp,
                                        ctx->qsa_k8[qidx].data() + (size_t)cp * krb);
                                    cuda::kv_dev_put(qidx, true, (int)cp,
                                        ctx->qsa_v8[qidx].data() + (size_t)cp * krb);
                                    }
                                }
                                else {
                                    std::copy(k.at(t), k.at(t) + kv_dim,
                                        ctx->qsa_k[qidx].begin() + (size_t)(cp * kv_dim));
                                    std::copy(v.at(t), v.at(t) + kv_dim,
                                        ctx->qsa_v[qidx].begin() + (size_t)(cp * kv_dim));
                                }
                            }
                        }
                        n_kv_total = ctx->n_ctx + T;
                    }
                }

                if (!capchk("after kv append", L)) return false;
                // ---- P6a: selection mask, built ONLY past the dense ceiling ----
                // n_vis <= top_pool  =>  every visible pool survives top-k, so the
                // kept set is exactly [0,rank] and the causal bound already does
                // it. imask stays null and the score loop below is unchanged.
                static std::vector<uint8_t> imask;
                static std::vector<uint32_t> ipick;
                static qsa::ScoreScratch iscr;
                const uint8_t* mk = nullptr;
                // P9d.1: compact selected-cell lists, ASCENDING, one block per t.
                // Built once for all T instead of 24 heads x 3 passes each.
                // At 262K the full scan is 128x the selected set (2048 cells).
                static std::vector<uint32_t> sel;
                static std::vector<uint32_t> seloff;
                bool sel_on = false;
                // P11-D D10b: the mask row for a T==1 device-window step
                // lives in g_faM (built from the device pick). The host
                // fill_mask + H2D are skipped; attention consumes g_faM.
                bool maskdev = false;
                if (idx_on) {
                    // P9d.2 gate: fill_cells must equal a scan of fill_mask at
                    // EVERY rank through the ceiling and all four tail
                    // remainders, with REVERSED pick order. Runs once.
                    // Placed here, not inside `if (need)`: at 53 tokens every
                    // rank is dense_exact, so `need` is false and a gate there
                    // never executes.
                    static const bool cells_ok = [] {
                        std::string w;
                        const bool ok = qsa::cells_selftest(4, 2048, 8192, w);
                        if (ok) LOGI("qsa fill_cells: EXACT vs fill_mask over 8192 ranks");
                        else    LOGE("qsa fill_cells: %s", w.c_str());
                        return ok;
                        }();
                    (void)cells_ok;
                    SubNs _m(P_IDXMASK);
                    const qsa::Grouping igrp{ (uint32_t)KP, hp.idx_top_k };
                    bool need = false;
                    for (int64_t t = 0; t < T && !need; ++t)
                        if (!igrp.dense_exact(pos_start + t)) need = true;
                    if (need) {
                        const size_t need_n = (size_t)(T * n_kv_total);
                        if (imask.size() < need_n) imask.resize(need_n);
                        const uint32_t np = igrp.top_pool();
                        if (ipick.size() < np) ipick.resize(np);
                        const float* pooled = ctx->idx_pooled[(size_t)qi].data();
                        const bool f16 = idx_f16_wanted();
                        // P9d: score all T queries in ONE GPU call. n_vis is the
                        // chunk maximum; the kernel masks pools beyond each
                        // query's own n_visible(rank) to -1e9f, which sorts below
                        // every valid ReLU-sum score, so selection is unchanged.
                        // Scores are bit-identical to score_pick (spike: max|diff|
                        // 0, 0/262144 picks differing at T=512, n_vis 683 and 854).
                        static const bool qs_want = [] {
                            const char* e = getenv("FNX_QSA_GPU");
                            return !(e && e[0] == '0');
                            }();
                        static Act qzbuf;
                        static std::vector<float> sbuf;
                        static std::vector<uint32_t> pickbuf;
                        bool qs_done = false;
                        bool pick_done = false;
                        bool pick_dev = false;   // pick intentionally in g_qsI
                        uint32_t nvmax = 0;
                        // P9d: T==1 too. Decode scoring was CPU-only, and it is
                        // O(n_visible pools x ID x IH) -- 8.7 ms at 10249,
                        // ~160 ms projected at 262K. Now the dominant term.
                        if (qs_want && T >= 1 && !g_ref.on) {
                            nvmax = igrp.n_visible(pos_start + T - 1);
                            if (nvmax > np) {
                                qzbuf.alloc_nz(T, IH * ID);
                                if (!idxDev) {
                                    // the chain already built rope(rms(iq)) on
                                    // device; the host IQr is stale then.
                                    for (int64_t t = 0; t < T; ++t) {
                                        for (int64_t h = 0; h < IH; ++h)
                                            rms_norm_w(IQr.at(t) + h * ID,
                                                qzbuf.at(t) + h * ID, ID, eps, inq->data());
                                        for (int64_t h = 0; h < IH; ++h)
                                            rope(qzbuf.at(t) + h * ID, pos_start + t);
                                    }
                                }
                                // P9d fused path: scores never leave the device.
                                static const bool fused_want = [] {
                                    const char* e = getenv("FNX_QSA_FUSED");
                                    return !(e && e[0] == '0');
                                    }();
                                pickbuf.resize((size_t)T* (size_t)np);
                                // P11-D: device-scalar arm (graph-safe plumbing);
                                // fall back to the argument arm on any refusal.
                                static const bool qsa_dev_want = [] {
                                    const char* e = getenv("FNX_QSA_DEV");
                                    return !e || *e != '0';
                                    }();
                                bool qsa_dev_used = false;
                                // P11-D D10a-4a: the mask gate below decides
                                // up-front. When the device window is armed
                                // the host pickbuf is NEVER read - use the
                                // keep variant, the pick stays in g_qsI and
                                // the D2H+streamSync of the fetch disappear.
                                // (Strata's QSA chain keeps the selection on
                                // device for the same reason.)
                                static const bool maskdev_want = [] {
                                    const char* e = getenv("FNX_QSA_MASKDEV");
                                    return !(e && e[0] == '0');
                                    }();
                                // fa2 only accepts mask_dev in dev_args mode;
                                // mirror that gate here (same env, same flag)
                                // so a declined window never pays for a mask.
                                static const bool attn_dev_want = [] {
                                    const char* e = getenv("FNX_ATTN_DEV");
                                    return !e || e[0] != '0';
                                    }();
                                const bool window_ok = maskdev_want &&
                                    cuda::qsa_mask_dev_ok() && attn_dev_want &&
                                    cuda::fa2_dev_ready() && (T == 1 || vwWin) &&
                                    cuda::kv_dev_ready(qi, (int)n_kv_total);
                                if (idxDev && fused_want && qsa_dev_want && qsa_pool_wanted()) {
                                    // Device q + device pool rows: zero transfers.
                                    qsa_dev_used = window_ok
                                        ? cuda::qsa_score_pick_dev_qdev_keep(
                                            cuda::qsa_idx_dev_q(qi), qi,
                                            (int)T, (int64_t)nvmax, (int64_t)nvmax,
                                            (uint32_t)IH, (uint32_t)ID,
                                            1.0f / std::sqrt((float)ID), pos_start,
                                            (uint32_t)KP, (int)np)
                                        : cuda::qsa_score_pick_dev_qdev(
                                            cuda::qsa_idx_dev_q(qi), qi,
                                            (int)T, (int64_t)nvmax, (int64_t)nvmax,
                                            (uint32_t)IH, (uint32_t)ID,
                                            1.0f / std::sqrt((float)ID), pos_start,
                                            (uint32_t)KP, (int)np, pickbuf.data());
                                    if (qsa_dev_used) { if (window_ok) pick_dev = true;
                                                       else pick_done = true; }
                                }
                                // After the chain the host iqz/pool rows were
                                // never rebuilt: a fallback would score STALE
                                // rows. Refuse loudly instead of drifting.
                                // P11-H: bisect capture-poison (window walk).
                                if (vwWin && !capchk("after qsa score/pick", L)) return false;
                                if (idxDev && !pick_done && !pick_dev) {
                                    LOGE("qsa pick: device arm refused after the "
                                        "indexer chain (pos %lld, nv %u, np %u) "
                                        "gates: maskdev=%d maskok=%d adev=%d fa2=%d "
                                        "kvok=%d devwant=%d pool=%d",
                                        (long long)pos_start, nvmax, np,
                                        (int)maskdev_want, (int)cuda::qsa_mask_dev_ok(),
                                        (int)attn_dev_want, (int)cuda::fa2_dev_ready(),
                                        (int)cuda::kv_dev_ready(qi, (int)n_kv_total),
                                        (int)qsa_dev_want, (int)qsa_pool_wanted());
                                    return false;
                                }
                                if (!idxDev && fused_want && qsa_dev_want && qsa_pool_wanted()) {
                                    // Device pool rows: no pooled H2D. Bit-identical
                                    // to the argument arm (same kernels, device ptr).
                                    qsa_dev_used = cuda::qsa_score_pick_dev_pool(
                                        qzbuf.at(0), qi,
                                        (int)T, (int64_t)nvmax, (int64_t)nvmax,
                                        (uint32_t)IH, (uint32_t)ID,
                                        1.0f / std::sqrt((float)ID), pos_start,
                                        (uint32_t)KP, (int)np, pickbuf.data());
                                    if (qsa_dev_used) pick_done = true;
                                }
                                // !pick_dev: the keep arm already put the pick
                                // in g_qsI. Re-scoring here would use the
                                // STALE host qzbuf (the chain never rebuilds
                                // it), would overwrite qsa_dev_used, and in a
                                // capture its internal sync refused the whole
                                // graph walk (D10b, 2026-12-22).
                                if (!pick_done && !pick_dev && fused_want && qsa_dev_want) {
                                    qsa_dev_used = cuda::qsa_score_pick_dev(qzbuf.at(0), pooled,
                                        (int)T, (int64_t)nvmax, (int64_t)nvmax,
                                        (uint32_t)IH, (uint32_t)ID,
                                        1.0f / std::sqrt((float)ID), pos_start,
                                        (uint32_t)KP, (int)np, pickbuf.data());
                                    pick_done = qsa_dev_used;
                                }
                                if (!pick_done && !pick_dev) {
                                    pick_done = fused_want && cuda::qsa_score_pick(qzbuf.at(0), pooled,
                                        (int)T, (int64_t)nvmax, (uint32_t)IH, (uint32_t)ID,
                                        1.0f / std::sqrt((float)ID), pos_start,
                                        (uint32_t)KP, (int)np, pickbuf.data());
                                }
                                if (pick_done) {
                                    static int pk_ok = 0;
                                    static bool dev_logged = false;
                                    if (qsa_dev_used && !dev_logged) {
                                        dev_logged = true;
                                        LOGI("qsa topk: DEV-SCALAR arm active (FNX_QSA_DEV=0 to compare)");
                                    }
                                    if (++pk_ok == 1)
                                        LOGI("qsa topk: FUSED score+tau+pick %s, T=%d nv=%u np=%u",
                                            qsa_dev_used ? "dev-scalar" : "arg", (int)T, nvmax, np);
                                }
                                else if (!pick_dev) {
                                    sbuf.resize((size_t)T * (size_t)nvmax);
                                    qs_done = cuda::qsa_score_T(qzbuf.at(0), pooled,
                                        (int)T, (int64_t)nvmax, (uint32_t)IH, (uint32_t)ID,
                                        1.0f / std::sqrt((float)ID), pos_start,
                                        (uint32_t)KP, sbuf.data());
                                }
                                // Only a REAL host-score failure: when a device
                                // pick arm ran (pick_done/pick_dev) the host
                                // score buffer is never needed and qs_done
                                // stays false by design (2026-12-28: this
                                // warned next to a SUCCESSFUL dev-scalar arm).
                                if (!qs_done && !pick_done && !pick_dev) {
                                    static bool said = false;
                                    if (!said) { said = true; LOGW("qsa score: GPU path failed, CPU"); }
                                }
                                // P11-D D10b: device mask. With the device KV
                                // window live the host fill_mask and the H2D
                                // re-upload at fa2_decode are pure waste: the
                                // dev pick arms leave the pick in g_qsI and
                                // qsa_mask_from_pick_dev writes the identical
                                // (selftest-gated) row into g_faM itself. On
                                // any decline the host path below is unchanged.
                                // any device-pick arm left the pick in g_qsI
                                if (window_ok && qsa_dev_used &&
                                    (pick_done || pick_dev)) {
                                    const int64_t rank0 = pos_start;
                                    if (vwWin) {
                                        // P11-H: one mask row per window row
                                        // (rowoff selects the g_faM row).
                                        maskdev = true;
                                        for (int64_t t = 0; t < T && maskdev; ++t) {
                                            const int64_t rt = pos_start + t;
                                            maskdev = cuda::qsa_mask_from_pick_dev_w(
                                                (int)n_kv_total, rt, (uint32_t)KP, np,
                                                igrp.n_visible(rt),
                                                (uint32_t)((rt + 1) % KP), (int)t);
                                        }
                                    }
                                    else maskdev = cuda::qsa_mask_from_pick_dev(
                                        (int)n_kv_total, rank0, (uint32_t)KP, np,
                                        igrp.n_visible(rank0),
                                        (uint32_t)((rank0 + 1) % KP));
                                // P11-H: bisect capture-poison (window walk).
                                if (vwWin && !capchk("after qsa mask", L)) return false;
                                    static bool md_logged = false, mr_logged = false;
                                    if (maskdev && !md_logged) {
                                        md_logged = true;
                                        LOGI("qsa mask: DEVICE row (n_kv=%lld), host mask skipped (FNX_QSA_MASKDEV=0 to compare)",
                                            (long long)n_kv_total);
                                    }
                                    else if (!maskdev && !mr_logged) {
                                        mr_logged = true;
                                        LOGW("qsa mask: device row DECLINED (n_kv=%lld), host mask stays",
                                            (long long)n_kv_total);
                                    }
                                    // FNX_QSA_MASKDBG=1: rebuild the row with
                                    // the host fill_mask and byte-compare.
                                    // Proof of equivalence on the LIVE data,
                                    // every layer, every step.
                                    static const bool maskdbg = [] {
                                        const char* e = getenv("FNX_QSA_MASKDBG");
                                        return e && e[0] == '1';
                                        }();
                                    if (maskdbg && maskdev) {
                                        static std::vector<uint8_t> hrow, drow;
                                        // keep-variant leaves the host pickbuf
                                        // empty: pull the pick that produced
                                        // this row down first (D2H; debug arm
                                        // only) or fill_mask compares zeros.
                                        const bool fetch_ok = !pick_dev ||
                                            cuda::qsa_pick_dev_fetch((int)T, np,
                                                pickbuf.data());
                                        if (!fetch_ok)
                                            LOGW("qsa maskdbg: pick fetch FAILED (rank=%lld)",
                                                (long long)rank0);
                                        hrow.assign((size_t)n_kv_total, 0);
                                        qsa::fill_mask(igrp, rank0,
                                            pickbuf.data(), np, hrow.data());
                                        if (fetch_ok && rank0 + 1 < n_kv_total)
                                            std::memset(hrow.data() + rank0 + 1, 0,
                                                (size_t)(n_kv_total - rank0 - 1));
                                        drow.resize((size_t)n_kv_total);
                                        if (!cuda::qsa_mask_dev_fetch(drow.data(),
                                                (int)n_kv_total)) {
                                            LOGW("qsa maskdbg: fetch FAILED (rank=%lld)",
                                                (long long)rank0);
                                        }
                                        else if (fetch_ok && std::memcmp(drow.data(), hrow.data(),
                                                    (size_t)n_kv_total) != 0) {
                                            size_t b = 0;
                                            while (b < hrow.size() && drow[b] == hrow[b]) ++b;
                                            LOGW("qsa maskdbg: MISMATCH layer=%d rank=%lld n_kv=%lld first_byte=%zu dev=%u host=%u",
                                                qi, (long long)rank0, (long long)n_kv_total,
                                                b, drow[b], hrow[b]);
                                        }
                                    }
                                }
                                if (pick_dev && !maskdev) {
                                    // D10b: the fetch variant SYNCS (D2H). A
                                    // sync inside a capture kills the capture
                                    // with an anonymous error far from here.
                                    // Name the walk-refusal instead.
                                    if (cuda::step_capture_active()) {
                                        static bool rq_diag = false;
                                        if (!rq_diag) {
                                            rq_diag = true;
                                            LOGW("walk qsa-recovery diag: L=%d pos=%lld n_kv=%llu "
                                                "win_ok=%d qsa_dev=%d pick_done=%d pick_dev=%d "
                                                "maskdev=%d np=%u nvmax=%u",
                                                qi, (long long)pos_start,
                                                (unsigned long long)n_kv_total,
                                                (int)window_ok, (int)qsa_dev_used, (int)pick_done,
                                                (int)pick_dev, (int)maskdev,
                                                (unsigned)np, (unsigned)nvmax);
                                        }
                                        err = "walk: qsa recovery-fetch (sync) at L"
                                            + std::to_string(qi) + " pos "
                                            + std::to_string((long long)pos_start);
                                        return false;
                                    }
                                    // mask row build failed: the host fallbacks
                                    // below read pickbuf. Re-run score+pick in
                                    // the fetch variant (rare path) so they
                                    // see bytes, and clear the keep flag.
                                    qsa_dev_used = cuda::qsa_score_pick_dev_qdev(
                                        cuda::qsa_idx_dev_q(qi), qi,
                                        (int)T, (int64_t)nvmax, (int64_t)nvmax,
                                        (uint32_t)IH, (uint32_t)ID,
                                        1.0f / std::sqrt((float)ID), pos_start,
                                        (uint32_t)KP, (int)np, pickbuf.data());
                                    if (!qsa_dev_used) {
                                        LOGE("qsa pick: recovery fetch failed (pos %lld)",
                                            (long long)pos_start);
                                        return false;
                                    }
                                    pick_done = true; pick_dev = false;
                                }
                            }
                        }
                        // P9d two-pass exact top-k, pass 1: tau[t] is the np-th
                        // largest score of row t. Collecting >= tau[t] yields
                        // np + ties, so pass 2 sorts O(np log np) instead of
                        // O(nvmax log np). One GPU launch per layer, grid(T).
                        static std::vector<float> taur;
                        bool tau_ok = false;
                        if (qs_done) {
                            taur.resize((size_t)T);
                            tau_ok = cuda::qsa_topk_tau(sbuf.data(), (int)T,
                                (int)nvmax, (int)np, taur.data());
                            if (!tau_ok) {
                                static bool said2 = false;
                                if (!said2) {
                                    said2 = true;
                                    LOGW("qsa topk: tau failed, full sort");
                                }
                            }
                        }
                        // P9d.2: skip the dense mask when the hoisted CPU
                        // attention is the ONLY reader. fa2_prefill (T>1) and
                        // fa2_decode (window live) both still need mk.
                        static const bool hoist_want0 = [] {
                            const char* e = getenv("FNX_QSA_HOIST");
                            return !(e && e[0] == '0');
                            }();
                        const bool skip_mask = hoist_want0 && T == 1 &&
                            !cuda::kv_dev_ready(qi, (int)n_kv_total);
                        if (skip_mask) { seloff.resize((size_t)T + 1); sel.clear(); }
                        // maskdev implies every row's mask is already in
                        // g_faM; nothing left to build per token.
                        if (!maskdev)
                        for (int64_t t = 0; t < T; ++t) {
                            const int64_t rank = pos_start + t;
                            if (skip_mask) seloff[(size_t)t] = (uint32_t)sel.size();
                            // recompute this token's query (D2 left the last one)
                            for (int64_t h = 0; h < IH; ++h)
                                rms_norm_w(IQr.at(t) + h * ID, iqz.data() + h * ID,
                                    ID, eps, inq->data());
                            for (int64_t h = 0; h < IH; ++h)
                                rope(iqz.data() + h * ID, rank);
                            (void)f16;   // q is never rounded
                            uint8_t* row = imask.data() + (size_t)(t * n_kv_total);
                            if (igrp.dense_exact(rank)) {
                                if (skip_mask) qsa::fill_cells(igrp, rank, nullptr, 0, sel);
                                else {
                                    std::memset(row, 1, (size_t)(rank + 1));
                                    if (rank + 1 < n_kv_total)
                                        std::memset(row + rank + 1, 0,
                                            (size_t)(n_kv_total - rank - 1));
                                }
                            }
                            else {
                                if (pick_done) {
                                    const uint32_t* pr = pickbuf.data() + (size_t)t * np;
                                    for (uint32_t i = 0; i < np; ++i) ipick[i] = pr[i];
                                }
                                else if (qs_done) {
                                    // Same total order as score_pick: score desc,
                                    // index asc. The comparator is UNCHANGED --
                                    // only the candidate set shrinks. Masked pools
                                    // score -1e9 and tau >= 0, so they never enter.
                                    const float* sr = sbuf.data() + (size_t)t * nvmax;
                                    if (tau_ok) {
                                        const float tv = taur[(size_t)t];
                                        iscr.idx.clear();
                                        for (uint32_t i = 0; i < nvmax; ++i)
                                            if (sr[i] >= tv) iscr.idx.push_back(i);
                                        if (iscr.idx.size() < (size_t)np) {
                                            // Unreachable for a correct tau; the
                                            // selftest proves ge >= np. Fail safe
                                            // rather than let partial_sort run
                                            // past end().
                                            iscr.idx.resize((size_t)nvmax);
                                            for (uint32_t i = 0; i < nvmax; ++i)
                                                iscr.idx[i] = i;
                                        }
                                    }
                                    else {
                                        iscr.idx.resize((size_t)nvmax);
                                        for (uint32_t i = 0; i < nvmax; ++i) iscr.idx[i] = i;
                                    }
                                    std::partial_sort(iscr.idx.begin(),
                                        iscr.idx.begin() + np, iscr.idx.end(),
                                        [&](uint32_t a, uint32_t b) {
                                            const float sa = sr[a], sb = sr[b];
                                            if (sa != sb) return sa > sb;
                                            return a < b;
                                        });
                                    for (uint32_t i = 0; i < np; ++i)
                                        ipick[i] = iscr.idx[i];
                                }
                                else {
                                    qsa::score_pick(iqz.data(), pooled,
                                        igrp.n_visible(rank), (uint32_t)IH,
                                        (uint32_t)ID, np, ipick.data(), iscr);
                                }
                                if (skip_mask) {
                                    // skip_mask implies T==1, so fill_cells'
                                    // out.clear() cannot discard another token.
                                    qsa::fill_cells(igrp, rank, ipick.data(), np, sel);
                                }
                                else {
                                    qsa::fill_mask(igrp, rank, ipick.data(), np, row);
                                    if (rank + 1 < n_kv_total)
                                        std::memset(row + rank + 1, 0,
                                            (size_t)(n_kv_total - rank - 1));
                                }
                            }
                        }
                        if (skip_mask) {
                            seloff[(size_t)T] = (uint32_t)sel.size();
                            mk = nullptr;
                            sel_on = true;
                            static bool said = false;
                            if (!said) {
                                said = true;
                                LOGI("qsa: dense mask SKIPPED, %zu cells direct (n_kv=%lld)",
                                    sel.size(), (long long)n_kv_total);
                            }
                        }
                        else if (!maskdev) {
                            mk = imask.data();
                            // One scan of the mask replaces 24 heads x 3 scans.
                            SubNs _s(P_IDXMASK);
                            seloff.resize((size_t)T + 1);
                            sel.clear();
                            for (int64_t t = 0; t < T; ++t) {
                                seloff[(size_t)t] = (uint32_t)sel.size();
                                const uint8_t* row = mk + (size_t)(t * n_kv_total);
                                const int64_t lim = std::min<int64_t>(n_kv_total, pos_start + t + 1);
                                for (int64_t s = 0; s < lim; ++s)
                                    if (row[s]) sel.push_back((uint32_t)s);
                            }
                            seloff[(size_t)T] = (uint32_t)sel.size();
                            sel_on = hoist_want0;
                        }
                    }
                }

                float kqsc = 1.0f / sqrtf((float)Dh);
                if (g_ref.on && g_ref.qsa_sc == 1)      kqsc = 1.0f / sqrtf((float)nr);
                else if (g_ref.on && g_ref.qsa_sc == 2) kqsc = 1.0f;
                // heads are independent: disjoint ao rows, shared read-only
                // q/k/v/mk, no GEMV inside. Per-head order unchanged -> bit-exact.
                SubNs _att(P_QSA_ATT);
                // FNX_QSA_PAR_MIN: run heads serially below this many KV cells.
                // DEFAULT 0 = always parallel, i.e. behaviour is unchanged until
                // this is set. Named lambda so qnt==1 runs inline rather than
                // depending on parallel_for(1,...) skipping a dispatch.
                static int par_min = -1;
                if (par_min < 0) {
                    const char* e = getenv("FNX_QSA_PAR_MIN");
                    // DEFAULT 512. Same-binary A/B @53 cacheless: qsa att
                    // 325.0 -> 187.0 ms, wall 9682.9 -> 7619.2 ms, all 20
                    // logprobs identical. 12 dispatches/token of ~10 ms wake
                    // for 24 heads of 53-cell work is pure overhead.
                    par_min = (e && *e) ? atoi(e) : 512;
                    if (par_min < 0) par_min = 0;
                }
                const int qnt = (n_kv_total < (int64_t)par_min) ? 1
                    : (int)std::min<int64_t>((int64_t)nt, Hq);
                auto qsa_body = [&](int tid, int nth) {
                    static thread_local std::vector<float> sc;   // grow-only, per worker
                    if (sc.size() < (size_t)n_kv_total) sc.resize((size_t)n_kv_total);
                    for (int64_t h = tid; h < Hq; h += nth) {
                        const int64_t hk = (g_ref.on && g_ref.qsa_hmap == 1) ? (h % Hkv) : (h / grp);
                    for (int64_t t = 0; t < T; ++t) {
                        // P9d.1: iterate the SELECTED cells only. sel is ASCENDING,
                        // so the accumulation order is the full scan's exactly.
                        // softmax is scalar with a double accumulator, and adding
                        // 0.0 is exact, so dropping the masked entries is bit-exact.
                        // sp == nullptr keeps the original full-scan behaviour.
                        const uint32_t* sp = sel_on ? sel.data() + seloff[(size_t)t] : nullptr;
                        const int64_t nsc = sel_on
                            ? (int64_t)(seloff[(size_t)t + 1] - seloff[(size_t)t])
                            : n_kv_total;
                        for (int64_t i = 0; i < nsc; ++i) {
                            const int64_t s = sp ? (int64_t)sp[i] : i;
                            if (!sp) {
                                if (s > pos_start + t) { sc[i] = -1e9f; continue; }
                                if (mk && !mk[(size_t)(t * n_kv_total) + s]) { sc[i] = -1e9f; continue; }
                            }
                            const float* ks;
                            if (use_cache && s < ctx->n_ctx) {
                                const int qidx = ctx->qsa_layer_idx[L];
                                ks = kv_row_f32(ctx, qidx, false, s, kv_dim, hk * Dh, Dh);
                            }
                            else ks = k.at(s - pos_start) + hk * Dh;
                            sc[i] = (float)qsa_dot(q.at(t) + h * Dh, ks, Dh) * kqsc;
                        }
                        softmax(sc.data(), nsc);
                        float* o = ao.at(t) + h * Dh;
                        std::fill(o, o + Dh, 0.0f);
                        for (int64_t i = 0; i < nsc; ++i) {
                            const float p = sc[i];
                            // masked/future cells: expf(-1e9 - mx) == 0 exactly.
                            // o starts +0.0f; +0.0 + (0.0*finite) == +0.0, so
                            // skipping is bit-identical, not just value-equal.
                            if (p == 0.0f) continue;
                            const int64_t s = sp ? (int64_t)sp[i] : i;
                            const float* vv;
                            if (use_cache && s < ctx->n_ctx) {
                                const int qidx = ctx->qsa_layer_idx[L];
                                vv = kv_row_f32(ctx, qidx, true, s, kv_dim, hk * Dh, Dh);
                            }
                            else vv = v.at(s - pos_start) + hk * Dh;
                            // Explicit AVX2, mul THEN add -- not FMA. MSVC does not contract
                            // the scalar loop under /fp:precise (same finding as fnx_conv), so
                            // two roundings in the same order => bit-identical. The compiler
                            // could not auto-vectorize this because o and vv may alias in its
                            // view; the intrinsic form says what we mean.
                            {
                                int64_t i = 0;
                                const __m256 vp = _mm256_set1_ps(p);
                                for (; i + 8 <= Dh; i += 8) {
                                    const __m256 a = _mm256_loadu_ps(o + i);
                                    const __m256 b = _mm256_loadu_ps(vv + i);
                                    _mm256_storeu_ps(o + i, _mm256_add_ps(a, _mm256_mul_ps(vp, b)));
                                }
                                for (; i < Dh; ++i) o[i] += p * vv[i];
                            }
                        }
                    }
                    }
                    };
                // ---- P9b: one K/V row read, grp query heads ----
                // Partition over (hk, t-block) so every head sharing a K/V row is in
                // ONE thread. The old h += nth stride scattered them (thread 0 got
                // h=0,11,22 -> hk 0,0,1), capping reuse at ~2.2x instead of grp=12.
                // ntask = Hkv * (nth/Hkv) = 10 at nth=11, so parallelism is 10/11
                // while K/V traffic drops 12x. At T=1 there are only Hkv tasks, so
                // the guard below leaves decode on the untouched per-head path.
                //
                // BIT-EXACT per (h,t,s): same dot() on the same pointers, same
                // softmax per row, same s-order accumulation into each ao row, and
                // the value step is mul-then-add exactly as Edit 1. Only the loop
                // nest and the thread partition change.
                auto qsa_tiled = [&](int tid, int nth) {
                    const int ntb = std::max(1, nth / (int)Hkv);
                    const int ntask = (int)Hkv * ntb;
                    static thread_local std::vector<float> scb;   // grp rows x n_kv
                    const size_t need = (size_t)grp * (size_t)n_kv_total;
                    if (scb.size() < need) scb.resize(need);
                    const int qidx = use_cache ? ctx->qsa_layer_idx[L] : -1;
                    // No cached base pointer: Q8 rows are not contiguous F32.
                    // Each row goes through kv_row_f32, which for F32 storage
                    // still returns the cache pointer with no copy.
                    for (int task = tid; task < ntask; task += nth) {
                        const int hk = task / ntb;
                        const int tb = task % ntb;
                        const int64_t t0 = (T * tb) / ntb, t1 = (T * (tb + 1)) / ntb;
                        const int64_t h0 = (int64_t)hk * grp;
                        for (int64_t t = t0; t < t1; ++t) {
                            const int64_t lim = pos_start + t;
                            const uint8_t* mrow = mk ? (mk + (size_t)(t * n_kv_total)) : nullptr;
                            // ---- scores: read ks ONCE, dot grp queries against it ----
                            for (int64_t s = 0; s < n_kv_total; ++s) {
                                if (s > lim || (mrow && !mrow[s])) {
                                    for (int64_t j = 0; j < grp; ++j)
                                        scb[(size_t)j * n_kv_total + s] = -1e9f;
                                    continue;
                                }
                                const float* ks = (use_cache && s < ctx->n_ctx)
                                    ? kv_row_f32(ctx, qidx, false, s, kv_dim, hk * Dh, Dh)
                                    : (k.at(s - pos_start) + hk * Dh);
                                for (int64_t j = 0; j < grp; ++j) {
                                    const float* qp = q.at(t) + (h0 + j) * Dh;
                                    scb[(size_t)j * n_kv_total + s] =
                                        (float)qsa_dot(qp, ks, Dh) * kqsc;
                                }
                            }
                            for (int64_t j = 0; j < grp; ++j)
                                softmax(scb.data() + (size_t)j * n_kv_total, n_kv_total);
                            for (int64_t j = 0; j < grp; ++j) {
                                float* o = ao.at(t) + (h0 + j) * Dh;
                                std::fill(o, o + Dh, 0.0f);
                            }
                            // ---- values: read vv ONCE, accumulate grp outputs ----
                            for (int64_t s = 0; s < n_kv_total; ++s) {
                                float pv[16];
                                bool any = false;
                                for (int64_t j = 0; j < grp; ++j) {
                                    pv[j] = scb[(size_t)j * n_kv_total + s];
                                    if (pv[j] != 0.0f) any = true;
                                }
                                if (!any) continue;   // all heads masked -> no V read
                                const float* vv = (use_cache && s < ctx->n_ctx)
                                    ? kv_row_f32(ctx, qidx, true, s, kv_dim, hk * Dh, Dh)
                                    : (v.at(s - pos_start) + hk * Dh);
                                for (int64_t j = 0; j < grp; ++j) {
                                    // per-head zero skip preserved: o starts +0.0f and
                                    // +0.0 + (0.0*finite) == +0.0, so this is identical.
                                    if (pv[j] == 0.0f) continue;
                                    float* o = ao.at(t) + (h0 + j) * Dh;
                                    const __m256 vp = _mm256_set1_ps(pv[j]);
                                    int64_t i = 0;
                                    for (; i + 8 <= Dh; i += 8) {
                                        const __m256 a = _mm256_loadu_ps(o + i);
                                        const __m256 b = _mm256_loadu_ps(vv + i);
                                        _mm256_storeu_ps(o + i,
                                            _mm256_add_ps(a, _mm256_mul_ps(vp, b)));
                                    }
                                    for (; i < Dh; ++i) o[i] += pv[j] * vv[i];
                                }
                            }
                        }
                    }
                    };
                static int tile_wanted = -1;
                if (tile_wanted < 0) {
                    const char* e = getenv("FNX_QSA_TILE");
                    // DEFAULT ON 2026-12-03. Bit-exact: 32/32, RMS 0.050234, KL 0.007455
                    // identical to six digits vs the per-head path. Gap at chunk5
                    // 6316.5 -> 5165.8 ms; chunk0 qsa att 970.3 -> 789.3. Prefill
                    // 149.3 -> 144.3 s. Decode unaffected (T=1 < ntb_g, guard holds).
                    // FNX_QSA_TILE=0 restores the per-head partition.
                    tile_wanted = (e && e[0] == '0') ? 0 : 1;
                }
                const int ntb_g = std::max(1, qnt / (int)Hkv);
                const bool tile_ok = tile_wanted && !g_ref.on && grp <= 16 &&
                    Hkv > 0 && qnt > 1 &&
                    (int)Hkv * ntb_g >= 2 && T >= (int64_t)ntb_g;
                // ---- P6f: FA2 prefill on GPU ------------------------------
                // kvwrite above already placed every new row in the host cache,
                // so ctx->qsa_k/qsa_v is complete to n_kv_total and one staging
                // copy covers cached and new rows uniformly.
                // NOT bit-exact: online softmax accumulates l in fp32 across
                // tiles where the CPU sums in double, and the warp dot differs
                // from qsa_dot's AVX2 tree. Spike max|diff| 2.9e-06 / 3.2e-06 on
                // |ao| <= 1. Gated on KL, not bit-identity.
                // T > 1 only: decode keeps the untouched CPU path.
                bool fa2_done = false;
                {
                    static const bool fa2_want = [] {
                        const char* e = getenv("FNX_FA2");
                        return !(e && e[0] == '0');
                        }();
                    // P11-H: the verification window must NOT take the fa2
                    // prefill path: it H2Ds pageable q/Q8 rows and POISONS
                    // the step capture (measured: "INVALIDATED at L3 before
                    // fa2 state=2"). The window uses the device-args decode
                    // arm below (T rows, device KV, graph-safe).
                    if (fa2_want && T > 1 && !vwWin && !g_ref.on && use_cache && qi >= 0 &&
                        Dh == 256 && Hq == Hkv * 12 &&
                        n_kv_total <= ctx->n_max_ctx) {
                        // P9d.3: sparse when the selection is active. Falls
                        // back to dense on any refusal (fail-closed).
                        if (ctx->kv_q8 && sel_on && !sel.empty()) {
                            fa2_done = cuda::fa2_prefill_sparse(q.at(0),
                                ctx->qsa_k8[(size_t)qi].data(),
                                ctx->qsa_v8[(size_t)qi].data(),
                                (int)ctx->kv_row_bytes(), sel.data(), seloff.data(),
                                (int)T, (int)n_kv_total, (int)Hq, (int)Hkv, (int)Dh,
                                kqsc, ao.at(0));
                            static int sp_ok = 0, sp_no = 0;
                            if (fa2_done) {
                                if (++sp_ok == 1)
                                    LOGI("fa2 prefill: SPARSE %u cells, T=%d, n_kv=%lld",
                                        seloff[(size_t)T], (int)T, (long long)n_kv_total);
                            }
                            else if (++sp_no == 1)
                                LOGW("fa2 prefill: sparse refused, dense fallback");
                        }
                        if (!fa2_done)
                            fa2_done = ctx->kv_q8
                            ? cuda::fa2_prefill_q8(q.at(0),
                                ctx->qsa_k8[(size_t)qi].data(),
                                ctx->qsa_v8[(size_t)qi].data(),
                                (int)ctx->kv_row_bytes(),
                                mk, (int)T, (int)n_kv_total, (int)Hq, (int)Hkv, (int)Dh,
                                pos_start, kqsc, ao.at(0))
                            : cuda::fa2_prefill(q.at(0),
                                ctx->qsa_k[(size_t)qi].data(),
                                ctx->qsa_v[(size_t)qi].data(),
                                mk, (int)T, (int)n_kv_total, (int)Hq, (int)Hkv, (int)Dh,
                                pos_start, kqsc, ao.at(0));
                        if (!fa2_done) {
                            static bool said = false;
                            if (!said) { said = true; LOGW("fa2: fell back to CPU attention"); }
                        }
                    }
                }
                // P9b + P9c: split-K decode over the DEVICE KV window. No bulk
                // upload -- the KV write mirrored each row (544 B x 2 x 12 =
                // 13 KB/token instead of 2.23 MB). MEASURED: the upload was
                // 1.298 of 2.080 ms, so removing it is the whole speed case.
                // Guard on n_kv: at 8 cells the GPU is 0.22x the CPU, at 2048
                // it is 1.46x WITH the upload. The crossover with the window
                // is unmeasured, so 512 is a CONSERVATIVE default, not a
                // tuned one. FNX_FA2_DEC_MIN tunes it.
                // Same env as the prefill block's fa2_want, which is scoped to
                // that block. FNX_FA2=0 disables both paths.
                static const bool fa2_dec_want = [] {
                    const char* e = getenv("FNX_FA2");
                    return !(e && e[0] == '0');
                    }();
                if (!fa2_done && fa2_dec_want && (T == 1 || vwWin) && !g_ref.on && use_cache &&
                    qi >= 0 && Dh == 256 && Hq == Hkv * 12) {
                    static const int dmin = [] {
                        const char* e = getenv("FNX_FA2_DEC_MIN");
                        const int v = e ? atoi(e) : 512;
                        return v > 0 ? v : 512;
                        }();
                    // P11-D D10b: readiness is answered by kv_dev_ready itself
                    // - while a step walk records it relaxes by exactly one
                    // row: the current row is a graph node ordered before this
                    // reader at replay, but a recorded node has not run yet.
                    const bool kvok = cuda::kv_dev_ready(qi, (int)n_kv_total);
                    // P11-D: during a step walk the device arm is not a
                    // performance choice - the host body leaves no device ao
                    // for the tail and the walk refuses (6550). The dmin
                    // crossover only applies to non-graph decode.
                    // P11-H: the window path is device-KV authoritative too -
                    // the eager warm walk must take the SAME arm as the
                    // capture walk (host body = refusal, see fail-closed
                    // below and at the qsa attention host body gate).
                    if ((n_kv_total >= dmin || cuda::step_capture_active() || vwWin) && kvok) {
                        const uint8_t* dK = cuda::kv_dev_ptr(qi, false, 0);
                        const uint8_t* dV = cuda::kv_dev_ptr(qi, true, 0);
                        if (dK && dV) {
                            // 2 kv heads x nsplit blocks; 24 fills 48 SMs.
                            const int ns = (int)std::min<int64_t>(24,
                                (n_kv_total + 63) / 64);
                            double rp[4] = { 0,0,0,0 };
                            // P11-D: graph-safe args (pos/n_kv/split via
                            // g_step, fixed slot stride). Off with
                            // FNX_ATTN_DEV=0; only valid on this device-KV
                            // path, bit-exactness gated by fa2_dev_selftest.
                            static const bool attn_dev = [] {
                                const char* e = getenv("FNX_ATTN_DEV");
                                return !e || e[0] != '0';
                            }();
                            const bool dva = attn_dev && cuda::fa2_dev_ready();
                            // maskdev: mk is null and g_faM already holds the
                            // row; fa2 must NOT re-upload a mask (D10b).
                            if (!capchk("before fa2", L)) return false;
                            fa2_done = cuda::fa2_decode(q.at(0), nullptr, nullptr,
                                nullptr, nullptr, (int)ctx->kv_row_bytes(), mk,
                                (int)T, (int)n_kv_total, (int)Hq, (int)Hkv, (int)Dh,
                                pos_start, kqsc, ns > 0 ? ns : 1, ao.at(0),
                                    rp, dK, dV, dva, maskdev,
                                // P11-D: under capture q must stay on device
                                // (an H2D of q would invalidate the capture).
                                // Dense ranks carry no mask, so maskdev is
                                // false there -- qsaDevQ is still the right
                                // q bytes (same values the host upload had).
                                (maskdev || cuda::step_capture_active())
                                    ? qsaDevQ : nullptr);
                            const bool rp_ok = true;
                            static double acc[4] = { 0,0,0,0 };
                            static int nacc = 0;
                            if (fa2_done && rp_ok) {
                                for (int i = 0; i < 4; ++i) acc[i] += rp[i];
                                if (++nacc >= 12) {   // one QSA sweep per step
                                    LOGI("fa2 dec: per-layer up %.3f kern %.3f m+d %.3f tot %.3f ms (n=%d)",
                                        acc[0] / nacc, acc[1] / nacc, acc[2] / nacc,
                                        acc[3] / nacc, nacc);
                                    nacc = 0; for (int i = 0; i < 4; ++i) acc[i] = 0;
                                }
                            }
                            static int n_ok = 0, n_bad = 0;
                            if (fa2_done) { if (++n_ok == 1) LOGI("fa2 dec: device KV window live (n_kv=%lld ns=%d devargs=%d)", (long long)n_kv_total, ns, (int)dva); }
                            else if (++n_bad == 1) LOGW("fa2 dec: device path REFUSED (n_kv=%lld ns=%d)", (long long)n_kv_total, ns);
                            if (!fa2_done && !capchk("after fa2", (uint32_t)L)) return false;
                            // P11-D D10b recovery: the window declined after
                            // the device mask was built. Pull the same row
                            // back so the CPU/staged fallbacks see a mask.
                            if (!fa2_done && maskdev) {
                                // D10b: the fetch SYNCs - illegal inside a
                                // capture. Refuse the walk by name instead.
                                if (cuda::step_capture_active()) {
                                    err = "walk: fa2 mask fetch (sync) at L"
                                        + std::to_string(qi);
                                    return false;
                                }
                                imask.resize((size_t)n_kv_total);
                                if (cuda::qsa_mask_dev_fetch(imask.data(), (int)n_kv_total))
                                    mk = imask.data();
                                else {
                                    static bool fr_logged = false;
                                    if (!fr_logged) {
                                        fr_logged = true;
                                        LOGE("qsa mask: device row fetch FAILED; CPU attention runs without the mask");
                                    }
                                }
                            }
                        }
                    }
                }
                // P9c (b): window declined -> stage the SELECTED cells.
                // Bounded 2051 rows at any context, so this is the 262K path.
                // P11-H: a verification window must never drift to a host
                // attention body (pageable H2D inside a capture would die far
                // from here). Refuse the walk instead.
                if (vwWin && !fa2_done) {
                    err = "P11-H window: fa2 device arm refused at layer " + std::to_string(qi);
                    return false;
                }
                if (!fa2_done && fa2_dec_want && T == 1 && !g_ref.on && use_cache &&
                    qi >= 0 && ctx->kv_q8 && Dh == 256 && Hq == Hkv * 12 &&
                    sel_on && !sel.empty() && n_kv_total >= 512) {
                    const int nsc = (int)sel.size();
                    if (nsc <= cuda::kv_stage_cells()) {
                        const int ns2 = (int)std::min<int64_t>(24, ((int64_t)nsc + 63) / 64);
                        fa2_done = cuda::fa2_decode_sel(q.at(0),
                            ctx->qsa_k8[(size_t)qi].data(),
                            ctx->qsa_v8[(size_t)qi].data(),
                            (int)ctx->kv_row_bytes(), sel.data(), nsc,
                            (int)Hq, (int)Hkv, (int)Dh, kqsc, ns2 > 0 ? ns2 : 1,
                            ao.at(0), nullptr);
                        static int s_ok = 0, s_bad = 0;
                        if (fa2_done) {
                            if (++s_ok == 1)
                                LOGI("fa2 dec: STAGED %d cells (n_kv=%lld ns=%d)",
                                    nsc, (long long)n_kv_total, ns2);
                        }
                        else if (++s_bad == 1)
                            LOGW("fa2 dec: staging REFUSED (n=%d n_kv=%lld)",
                                nsc, (long long)n_kv_total);
                    }
                }
                if (!fa2_done) {
                    // P9d.1: the compact path is in qsa_body. qsa_tiled is NOT
                    // hoisted, so selection-active rows take qsa_body. Its grp
                    // K/V reuse is lost here; that is a follow-up, not a claim.
                    if (tile_ok && !sel_on) { parallel_for(qnt, qsa_tiled); }
                    else if (qnt == 1) { qsa_body(0, 1); }
                    else { parallel_for(qnt, qsa_body); }
                }
                // P11-D D10b: under capture the QSA attention itself must come
                // from the fa2 device arm - the host body reads/writes host
                // arrays and would leave no device ao for the tail.
                if (cuda::step_capture_active() && !fa2_done) {
                    err = "walk: qsa attention host body, no fa2 dev arm L"
                        + std::to_string((int)L);
                    return false;
                }
                // P11-D D10a-3: under capture the tail (un-rotate, sigmoid
                // gate, attn_out GEMV) runs on device: the fa2 graph arm left
                // the merged output in g_faO, the chain's gate row is at
                // g_gd.ogq, and the GEMV writes straight into the device rc
                // blk. Any missing precondition refuses the walk by name.
                if (cuda::step_capture_active()) {
                    bool tail = false;
                    NativeEntry eoT;
                    if (!g_ref.on && ctx && ctx->kv_rot && Dh == 256 && (T == 1 || vwWin) &&
                        native_resolve(m, L_name(L, "attn_output.weight"), eoT) &&
                        eoT.cols == Hq * Dh && eoT.rows == E)
                        tail = vwWin
                            ? cuda::qsa_attn_tail_dev_w(eoT.slot, eoT.kind, eoT.rows, eoT.cols,
                                (int)Hq, (int)Dh, (int)T)
                            : cuda::qsa_attn_tail_dev(eoT.slot, eoT.kind, eoT.rows, eoT.cols, (int)Hq, (int)Dh);
                    if (!tail) {
                        err = "walk: qsa attn tail dev refused L" + std::to_string((int)L);
                        return false;
                    }
                }
                else {
                // P9a: un-rotate. Covers BOTH paths (FA2 and CPU). MUST precede
                // the sigmoid gate: rotation mixes dims within a head, the gate
                // is elementwise, so they do not commute. H is self-inverse.
                if (ctx && ctx->kv_rot && Dh == 256)
                    for (int64_t t = 0; t < T; ++t) fwht256_row(ao.at(t), Hq);
                for (int64_t t = 0; t < T; ++t) {
                    if (g_ref.on && g_ref.qsa_gate == 1) {
                        for (int64_t i = 0; i < Hq * Dh; ++i) {
                            const double a = (double)g.at(t)[i];
                            ao.at(t)[i] = (float)((double)ao.at(t)[i] * (a / (1.0 + exp(-a))));
                        }
                    }
                    else {
                        for (int64_t i = 0; i < Hq * Dh; ++i) ao.at(t)[i] *= sig(g.at(t)[i]);
                    }
                }
                {
                    static int on = -1;
                    // DEFAULT ON 2026-12-03. Bisect: attn_output alone keeps
                    // 32/32 top-1 and KL 0.007455 (vs 0.006890 baseline, band
                    // 0.022). ssm_out alone gave 30/32 and KL 0.013157 --
                    // its input `o` is unbounded, `ao` is a softmax convex
                    // combination times sigmoid. FNX_GEMM_T_ATTNO=0 disables.
                    if (on < 0) { const char* e = getenv("FNX_GEMM_T_ATTNO"); on = (e && e[0] == '0') ? 0 : 1; }
                    if (on) {
                        const std::string oname = L_name(L, "attn_output.weight");
                        float* oy = blk.at(0);
                        const int64_t oys = E;
                        gemv_gpu_group_t(m, &oname, 1, ao.at(0), Hq * Dh, &oy, &oys, (int)T, err);
                    }
                    else {
                        for (int64_t t = 0; t < T; ++t)
                            gemv_gpu(m, L_name(L, "attn_output.weight"), ao.at(t), blk.at(t), err);
                    }
                }
                } // eager attention tail
            }
            if (!capchk("after mixer+attn_out", L)) return false;

            // D2 combine (attn): blk/inj are host-produced here (the output
            // GEMVs write host y), so they are uploaded and the combine runs
            // on the chain. Any failure flushes res back and restores the
            // host combine for this and every later layer of this token.
            // attnBody: the graph wrote blk into the device rc blk and ran
            // the combine inside itself -- nothing to upload or fold.
            if (resdev && !attnBody) {
                // D10b: during the capture walk the host rows are NOT uploaded -
                // the replay's service loop uploads them before raising go, and
                // the graph's combine node reads the rc device buffers.
                bool ok;
                if (cuda::step_capture_active()) {
                    // P11-H: window rows combine in-place, row by row.
                    ok = true;
                    for (int64_t t = 0; t < T && ok; ++t)
                        ok = cuda::hc_combine_dev(
                            cuda::rc_res_dev((int)t),
                            cuda::rc_blk_dev() + (vwWin ? (size_t)t * (size_t)E : 0),
                            cuda::rc_inj_dev() + (vwWin ? (size_t)t * (size_t)HC : 0),
                            E, (int)HC, cuda::native_stream());
                    // P11-H debug: post-attn res-row hash (bisect which
                    // half of the layer body diverges first).
                    static bool hashOnA = getenv("FNX_VW_DUMP")
                        && (getenv("FNX_VW_DUMP")[0] == '1'
                         || getenv("FNX_VW_DUMP")[0] == '2');
                    if (hashOnA)
                        for (int64_t t = 0; t < T; ++t)
                            if (!cuda::vw_hash_rec((int)L, (int)t,
                                cuda::rc_res_dev((int)t),
                                cuda::native_stream(), true)) { break; }
                    // P11-H debug: post-attention row scan (slot L).
                    if (vwWin)
                        for (int64_t t = 0; t < T; ++t)
                            if (!cuda::vw_nan_rec((int)L, (int)t, (int)W,
                                cuda::native_stream(), false)) { ok = false; break; }
                }
                else ok = cuda::rc_blk_upload(blk.at(0), E)
                    && cuda::rc_inj_upload(inj.at(0), HC)
                    && cuda::hc_combine_dev(cuda::rc_res_dev(), cuda::rc_blk_dev(),
                        cuda::rc_inj_dev(), E, (int)HC, cuda::native_stream());
                if (ok) { /* device stays authoritative */ }
                else if (cuda::step_capture_active()) {
                    // D10b: name the exact walk refusal (attn combine).
                    err = "walk attn combine refused L" + std::to_string((int)L)
                        + " res=" + (cuda::rc_res_dev() ? "ok" : "NULL")
                        + " blk=" + (cuda::rc_blk_dev() ? "ok" : "NULL")
                        + " inj=" + (cuda::rc_inj_dev() ? "ok" : "NULL")
                        + " E=" + std::to_string((int)E) + " hc=" + std::to_string((int)HC)
                        + " lasterr=" + cudaGetErrorName(cudaGetLastError());
                    return false;
                }
                else if (cuda::rc_res_download(res.at(0), W)) { resdev = false; }
                else { err = "rc: combine/flush failed"; return false; }
            }
            if (!resdev) {
                if (cuda::step_capture_active()) {
                    err = "graph-step: host combine in walk (resdev fell back)"; return false;
                }
                for (int64_t t = 0; t < T; ++t) hc_combine(res.at(t), blk.at(t), inj.at(t), E, HC);
            }
            // ---------- HC mix (ffn) ----------
            HcW hf;
            if (!hc_load(m, L_name(L, "hc_ffn"), hf, true, err)) return false;
            bool mixF_chain = false;
            hc_mix_T(hf, L_name(L, "hc_ffn"), m, res, cur, inj, T,
                E, HC, eps, xn, lo, gate, err, resdev, &mixF_chain);
            if (!capchk("after mix F", L)) return false;

            // ---------- MoE ----------
            if (!capchk("after mixer", L)) return false;
            if (cuda::step_capture_active()) {
                // P11-G: the walk records the FULL MoE here - device address
                // tables, device router ids, expert GEMVs from table pointers,
                // combine into rc_blk_dev for the captured node below. No
                // boundary, no go flag, no host service (see moe_graph_body).
                if (!moe_graph_body(L)) return false;
            }
            else if (!moe_service(L)) return false;

            // D2 combine (MoE): same pattern as the attn combine.
            if (resdev) {
                // D10b: same capture skip as the attn combine (see above).
                bool ok;
                if (cuda::step_capture_active()) {
                    // P11-H: window rows combine in-place, row by row.
                    ok = true;
                    for (int64_t t = 0; t < T && ok; ++t)
                        ok = cuda::hc_combine_dev(
                            cuda::rc_res_dev((int)t),
                            cuda::rc_blk_dev() + (vwWin ? (size_t)t * (size_t)E : 0),
                            cuda::rc_inj_dev() + (vwWin ? (size_t)t * (size_t)HC : 0),
                            E, (int)HC, cuda::native_stream());
                    // P11-H debug: replay-visible per-(layer,row) NaN scan,
                    // recorded AFTER this layer's combine - the last write
                    // to the res row in this layer.
                    if (ok && vwWin) {
                        static bool nanOff = getenv("FNX_VW_NAN") && getenv("FNX_VW_NAN")[0] == '0';
                        if (!nanOff)
                            for (int64_t t = 0; t < T && ok; ++t)
                                if (!cuda::vw_nan_rec((int)L, (int)t, (int)W,
                                    cuda::native_stream(), true))
                                    { ok = false; break; }
                    }
                    static bool hashOnC = getenv("FNX_VW_DUMP")
                        && (getenv("FNX_VW_DUMP")[0] == '1'
                         || getenv("FNX_VW_DUMP")[0] == '2');
                    if (ok && hashOnC)
                        for (int64_t t = 0; t < T && ok; ++t)
                            if (!cuda::vw_hash_rec((int)L, (int)t,
                                cuda::rc_res_dev((int)t),
                                cuda::native_stream(), false)) { ok = false; break; }
                }
                else ok = cuda::rc_blk_upload(blk.at(0), E)
                    && cuda::rc_inj_upload(inj.at(0), HC)
                    && cuda::hc_combine_dev(cuda::rc_res_dev(), cuda::rc_blk_dev(),
                        cuda::rc_inj_dev(), E, (int)HC, cuda::native_stream());
                if (ok) { /* device stays authoritative */ }
                else if (cuda::step_capture_active()) {
                    // D10b: name the exact walk refusal (MoE combine).
                    err = "walk moe combine refused L" + std::to_string((int)L)
                        + " res=" + (cuda::rc_res_dev() ? "ok" : "NULL")
                        + " blk=" + (cuda::rc_blk_dev() ? "ok" : "NULL")
                        + " inj=" + (cuda::rc_inj_dev() ? "ok" : "NULL")
                        + " E=" + std::to_string((int)E) + " hc=" + std::to_string((int)HC)
                        + " lasterr=" + cudaGetErrorName(cudaGetLastError());
                    return false;
                }
                else if (cuda::rc_res_download(res.at(0), W)) { resdev = false; }
                else { err = "rc: combine/flush failed"; return false; }
            }
            if (!resdev) {
                if (cuda::step_capture_active()) {
                    err = "graph-step: host combine in walk (resdev fell back)"; return false;
                }
                for (int64_t t = 0; t < T; ++t) hc_combine(res.at(t), blk.at(t), inj.at(t), E, HC);
            }
            // The dump scans host res; flush the authoritative copy first.
            // FNX_MG_VERIFY / FNX_RESDUMP: the layer output is authoritative
            // on the device in the capture path, in res.at(0) in the eager
            // path. Both take it here (end of layer L).
            if (cuda::step_capture_active() && resdev)
                cuda::mg_record_res((int)L, cuda::rc_res_dev());
            else if (!cuda::step_capture_active() && ph == FwdPhase::Decode && T == 1) {
                // The host res mirror is stale while the device chain is
                // authoritative (resdev) - flush it before the dump.
                if (resdev) cuda::rc_res_download(res.at(0), W);
                resdump_row(res.at(0), W);
            }
            if (resdev && cfg.dump_layer == (int)L)
                cuda::rc_res_download(res.at(0), W);

            if (cfg.dump_layer == (int)L) {
                double mn = 1e30, mx = -1e30, s = 0; size_t n = 0, nnan = 0, ninf = 0;
                for (float f : res.v) {
                    if (std::isnan(f)) { ++nnan; continue; }
                    if (std::isinf(f)) { ++ninf; continue; }
                    mn = std::min(mn, (double)f); mx = std::max(mx, (double)f); s += f; ++n;
                }
                LOGI("fwd: L%u res_hc n=%zu finite=%zu nan=%zu inf=%zu min=%.6g max=%.6g mean=%.6g",
                    L, res.v.size(), n, nnan, ninf, n ? mn : 0.0, n ? mx : 0.0, n ? s / (double)n : 0.0);
            }
            out.layers_run = (int)L + 1;
        }
            if (trc_on) fprintf(stderr, "[TRC] < run_layers done L=%d..%d\n", L0, L1);
            // CPROF: attribute the prefill wall (row 1.2). Only long runs log;
            // decode steps (<100 ms per call) stay silent.
            if (const double _rl_w = std::chrono::duration_cast<
                    std::chrono::nanoseconds>(std::chrono::steady_clock::now() - _rl_t0).count() / 1e6;
                _rl_w > 100.0)
                LOGI("CPROF run_layers L=%d..%d mode=%d wall=%.1f maxLayerGap=%.1f@L%u",
                    L0, L1, mode, _rl_w, _rl_max, _rl_maxL);
            return true;
        };

        // ---------- P11-D D10b: whole-step decode graph (C3b) ----------
        // Shape: Decode, T=1, full layer count, no layer dump. Token 1 of the
        // shape runs eager (arms every lazy builder); token 2 captures; the rest
        // P11-G: no boundaries and no host service loop - the replay is one
        // launch per segment plus the eager PLE island between them.
        bool stepped = false;
        static unsigned long s_gtok = 0;   // graph-eligible decode tokens seen
        // PLE layer in this range (or NL when there is none): the split point.
        int sgP = (int)NL;
        if (have_ple) for (int32_t v : hp.ple_layers)
            if (v >= 0 && v < (int)NL) { sgP = v; break; }
        // one split point only serves one PLE layer (this model has exactly 1);
        // with more, decline capture instead of silently dropping islands.
        if (hp.ple_layers.size() > 1) sgP = -1;
        const bool noA = (sgP == 0), noB = (sgP == (int)NL);
        // P11-H: the verification window captures its OWN graph family per
        // width (the node shapes are width-specific); everything below is
        // family-transparent through these references.
        const int sgWi = vwWin ? vw_idx((int)T) : -1;
        SgState& sgA = sgWi >= 0 ? g_sgW[sgWi][0] : g_sgA;
        SgState& sgB = sgWi >= 0 ? g_sgW[sgWi][1] : g_sgB;
        bool graph_shape = step_graph_wanted()
            && !(sgA.refused || sgB.refused) && sgP >= 0
            // P11-E: the step graph's fa2/KV nodes address the device KV
            // window by CELL == position; past the window cap the replay
            // would read rows the graph never wrote. Fall back to eager.
            // P11-H: a window graph writes rows pos..pos+T-1 - the cap
            // gate moves with the LAST row.
            && ph == FwdPhase::Decode && (T == 1 || vwWin) && cfg.dump_layer < 0
            && NL == (int64_t)hp.n_layers;
        static bool winGateLogged = false;
        if (graph_shape) {
            bool hasQ = false;
            for (int64_t L2 = 0; L2 < NL; ++L2)
                if (ctx && ctx->qsa_layer_idx.size() > (size_t)L2
                    && ctx->qsa_layer_idx[(size_t)L2] >= 0) { hasQ = true; break; }
            if (hasQ && pos_start + (vwWin ? T - 1 : 0) >= (int64_t)cuda::kv_window_cap()) {
                if (!winGateLogged) {
                    winGateLogged = true;
                    LOGI("graph-step: pos %lld beyond KV window cap %d -> eager from here",
                        (long long)pos_start, cuda::kv_window_cap());
                }
                graph_shape = false;
            }
        }
        if (graph_shape) {
            ++s_gtok;
            // P11-G (Strata parity, owner 2026-12-24): the FIRST token of a
            // graph shape builds the graph and replays it immediately - no
            // eager first token. A capture walk runs no kernels (a discarded
            // walk is free), so the allowed one retry only pays for the
            // one-time inits that the first walk triggers host-side.
            if (!sgA.exec && !sgB.exec && s_gtok >= 1) {
                // step_wait_node in the walk reads g_goMap: the control plane
                // must exist BEFORE the capture, not only at replay time.
                std::string gerr;
                if (!cuda::step_go_init() || !cuda::step_service_stream()) {
                    sgA.refused = sgB.refused = true;
                    LOGW("graph-step: go/service init failed -> eager for this run");
                }
                else {
                    // P11-E: the walk's attn_out tail GEMV is only reachable
                     // from a captured step, so its autotune plan must exist
                     // BEFORE capture (r_pick syncs; inside capture the group
                     // path must refuse). Pre-register every tail weight now.
                     // P11-G: gate on kv_rot only (the consumer in qsa_body
                     // does not check qsa_layer_idx; gating it skipped the
                     // full-attention layers and matched no tensor name).
                     if (ctx && ctx->kv_rot)
                        for (int64_t L2 = 0; L2 < NL; ++L2) {
                            NativeEntry et;
                            // the model stores it as attn_output.weight (the
                            // capture tail resolves the same name in qsa_body)
                            if (native_resolve(m, L_name((uint32_t)L2, "attn_output.weight"), et)
                                && et.cols == hp.n_head * hp.head_dim && et.rows == E)
                                cuda::gemv_dev_prereg(et.slot, et.kind, et.rows, et.cols);
                        }
                    // P11-G2b: the GDN arm's qkv/gate group GEMVs (T=1
                    // device path) are reachable ONLY from the captured
                    // walk. Without this pre-registration the group path
                    // refuses in capture, the walk silently falls back to
                    // the CPU dots (no GEMV nodes in the graph - a hidden
                    // host-tier surprise) and the first host group call's
                    // r_pick probe SYNCs g_subm -> capture invalidated.
                    // Pre-register both so the walk emits the GPU nodes.
                    for (int64_t L2 = 0; L2 < NL; ++L2)
                        for (const char* nm2 : { "attn_qkv.weight", "attn_gate.weight",
                            "ssm_out.weight" }) {
                            NativeEntry en3;
                            if (native_resolve(m, L_name((uint32_t)L2, nm2), en3))
                                cuda::gemv_dev_prereg(en3.slot, en3.kind, en3.rows, en3.cols);
                        }
                    if (vwWin) LOGI("graph-stepW: probe A qkv-prereg done");
                    // P11-G2b: one-time GDN device inits. gemv_quant.cu's
                    // own comment states the invariant these rely on: "the
                    // first call is always uncaptured". With FNX_GRAPH_DECODE
                    // the first decode step IS the capture, so the walk hits
                    // acquire (state/history H2D + SYNC), gdn_dev_load (conv
                    // + gate tables + SYNC), load_gate (SYNC) and ab_bind
                    // (BLOCKING cudaMemcpy) inside the capture -> the capture
                    // is INVALIDATED ("state=2" refusals). Run the exact
                    // walk calls once here; every one is memoized per layer,
                    // so the walk reaps pure no-ops afterwards.
                    if (ctx && use_cache) {
                        const int64_t qkvD2 = hp.gdn_qkv();
                        int gdnWarm = 0;
                        for (uint32_t L2 = 0; L2 < (uint32_t)NL; ++L2) {
                            const int gi2 = ctx->gdn_layer_idx[L2];
                            if (gi2 < 0) continue;
                            const std::vector<float>* pdt2 =
                                cached_vec(m, L_name(L2, "ssm_dt.bias"), gerr);
                            const std::vector<float>* psa2 =
                                cached_vec(m, L_name(L2, "ssm_a"), gerr);
                            const std::vector<float>* psn2 =
                                cached_vec(m, L_name(L2, "ssm_norm.weight"), gerr);
                            const std::vector<float>* pwT2 =
                                cached_convT(m, L_name(L2, "ssm_conv1d.weight"),
                                    qkvD2, hp.ssm_conv, gerr);
                            if (!pdt2 || !psa2 || !psn2 || !pwT2) continue;
                            bool okw = cuda::gdn_dev_acquire(gi2,
                                ctx->gdn_state[gi2].data(), ctx->gdn_conv[gi2].data());
                            if (okw) okw = cuda::gdn_dev_load(gi2, pwT2->data(),
                                pwT2->size(), psn2->data(), pdt2->data(), psa2->data());
                            if (okw) okw = cuda::gdn_dev_load_gate(gi2,
                                pdt2->data(), psa2->data());
                            if (okw && gdn_ab_dev_wanted()) {
                                const Mat* Wa2 = small_mat(m,
                                    L_name(L2, "ssm_alpha.weight"), gerr);
                                const Mat* Wb2 = small_mat(m,
                                    L_name(L2, "ssm_beta.weight"), gerr);
                                okw = Wa2 && Wb2 && (cuda::gdn_dev_ab_bound(gi2) ||
                                    cuda::gdn_dev_ab_bind(gi2, Wa2->row(0), Wb2->row(0)));
                            }
                            if (okw) ++gdnWarm;
                        }
                        LOGI("graph-step: gdn device warm: %d/%d layers",
                            gdnWarm, (int)NL);
                        if (vwWin) LOGI("graph-stepW: probe B gdn-warm done");
                    }
                // P11-G2b: the qsa_kv_row_dev selftest gate is LAZY ("first
                // call is always uncaptured" - broken by graph decode). It
                // SYNCs g_natS; at 19:57 that was the "INVALIDATED at L3
                // before fa2" poison. Run it here (g_gd is live after the
                // GDN warm above).
                if (!cuda::qsa_kv_gate())
                    LOGW("graph-step: kvq selftest gate FAILED (device KV row off)");
                // P11-G2b: QSA head chain warm. Same bug class as the GDN
                // arm above: the attn_q/attn_k/attn_v group GEMVs are ONLY
                // reachable from the captured walk, and native_qsa_head_dev
                // carries first-call state that breaks the "first call is
                // always uncaptured" invariant (split-norm selftest +
                // rope selftest both SYNC, qsn_w_row lazily H2Ds the norm
                // weights). Missing pre-registration made the walk silently
                // take the CPU dots (fa2 then refused: qdev=0). Pre-register
                // the three slots and run the exact walk call once eager.
                {
                    const int64_t Hq2 = hp.n_head, Hkv2 = hp.n_head_kv, Dh2 = hp.head_dim;
                    std::vector<float> wq((size_t)Hq2 * Dh2), wk((size_t)Hkv2 * Dh2),
                        wv((size_t)Hkv2 * Dh2), wg((size_t)Hq2 * Dh2);
                    int qsaWarm = 0, qsaTot = 0, qsaIdxWarm = 0, qsaScWarm = 0;
                    for (uint32_t L2 = 0; L2 < (uint32_t)NL; ++L2) {
                        if (!(ctx && use_cache && ctx->qsa_layer_idx.size() > (size_t)L2
                            && ctx->qsa_layer_idx[(size_t)L2] >= 0)) continue;
                        ++qsaTot;
                        NativeEntry e0, e1, e2;
                        if (!(native_resolve(m, L_name(L2, "attn_q.weight"), e0) &&
                              native_resolve(m, L_name(L2, "attn_k.weight"), e1) &&
                              native_resolve(m, L_name(L2, "attn_v.weight"), e2) &&
                              e0.cols == E && e1.cols == E && e2.cols == E &&
                              e0.rows == 2 * Hq2 * Dh2 && e1.rows == Hkv2 * Dh2 &&
                              e2.rows == Hkv2 * Dh2)) continue;
                        cuda::gemv_dev_prereg(e0.slot, e0.kind, e0.rows, e0.cols);
                        cuda::gemv_dev_prereg(e1.slot, e1.kind, e1.rows, e1.cols);
                        cuda::gemv_dev_prereg(e2.slot, e2.kind, e2.rows, e2.cols);
                        const std::vector<float>* pnq2 =
                            cached_vec(m, L_name(L2, "attn_q_norm.weight"), gerr);
                        const std::vector<float>* pnk2 =
                            cached_vec(m, L_name(L2, "attn_k_norm.weight"), gerr);
                        if (!pnq2 || !pnk2) continue;
                        const int sl[3] = { e0.slot, e1.slot, e2.slot };
                        const int kd[3] = { e0.kind, e1.kind, e2.kind };
                        const int64_t rr[3] = { e0.rows, e1.rows, e2.rows };
                        const int64_t cc[3] = { e0.cols, e1.cols, e2.cols };
                        float* dx = cuda::rc_cur_dev();
                        if (!dx) continue;   // chain not live: walk has no device x
                        float *dQn = nullptr, *dKn = nullptr, *dVn = nullptr;
                        if (!cuda::native_qsa_head_dev(sl, kd, rr, cc, dx,
                                pnq2->data(), pnk2->data(), hp.rms_eps,
                                (int)Hq2, (int)Hkv2, (int)Dh2, (int)hp.rope_dims,
                                hp.rope_base, rope_gptj_wanted() ? 1 : 0,
                                (long long)pos_start,
                                wq.data(), wk.data(), wv.data(), wg.data(),
                                &dQn, &dKn, &dVn)) {
                            cudaGetLastError();
                            continue;
                        }
                        ++qsaWarm;
                        // The walk's scorer chain must take the KEEP arm
                        // (qsa_score_pick_dev_qdev_keep) too: the fallback
                        // arms D2H the pick + SYNC (invalidates the capture,
                        // "before fa2" stage). That needs the indexer chain
                        // on device: pre-register its slots, arm gamma, and
                        // warm chain + keep + mask row exactly as the walk
                        // calls them.
                        const int64_t ID2 = hp.idx_head_dim, IH2 = hp.idx_heads,
                            KP2 = hp.idx_kpool;
                        NativeEntry eq, ek;
                        if (ID2 < 1 || IH2 < 1 || KP2 < 1 ||
                            !cuda::qsa_idx_dev_fits(pos_start) ||
                            !native_resolve(m, L_name(L2, "indexer.q_proj.weight"), eq) ||
                            !native_resolve(m, L_name(L2, "indexer.k_proj.weight"), ek) ||
                            eq.cols != E || ek.cols != E ||
                            eq.rows != IH2 * ID2 || ek.rows != ID2)
                            continue;
                        cuda::gemv_dev_prereg(eq.slot, eq.kind, eq.rows, eq.cols);
                        cuda::gemv_dev_prereg(ek.slot, ek.kind, ek.rows, ek.cols);
                        const std::vector<float>* pq2 =
                            cached_vec(m, L_name(L2, "indexer.q_norm.weight"), gerr);
                        const std::vector<float>* pk2 =
                            cached_vec(m, L_name(L2, "indexer.k_norm.weight"), gerr);
                        if (!pq2 || !pk2) continue;
                        const int iq2[2] = { eq.slot, ek.slot };
                        const int ik2[2] = { eq.kind, ek.kind };
                        const int64_t ir2[2] = { eq.rows, ek.rows };
                        const int64_t ic2[2] = { eq.cols, ek.cols };
                        const int qi2 = ctx->qsa_layer_idx[(size_t)L2];
                        float* ring2 = ctx->idx_raw[(size_t)qi2].data();
                        float* pool2 = ctx->idx_pooled[(size_t)qi2].data();
                        if (!cuda::qsa_idx_dev_chain(qi2, iq2, ik2, ir2, ic2, dx,
                                pq2->data(), pk2->data(), hp.rms_eps, 0,
                                (double)hp.rope_base, (int)hp.rope_dims,
                                rope_gptj_wanted() ? 1 : 0, pos_start, ring2, pool2)) {
                            cudaGetLastError();
                            continue;
                        }
                        qsaIdxWarm++;
                        // keep + mask: same gates and arguments as the walk's
                        // window_ok arm (idx_f16 off in warm: the chain's f16
                        // flag is a runtime input, gamma/arm state is shared).
                        const int nkv2 = (int)pos_start + 1;
                        qsa::Grouping igrp2{ (uint32_t)KP2, (uint32_t)hp.idx_top_k };
                        const uint32_t np2 = igrp2.top_pool();
                        const uint32_t nv2 = igrp2.n_visible(pos_start);
                        if (nv2 < 1 || np2 < 1) continue;
                        if (cuda::qsa_mask_dev_ok() && cuda::fa2_dev_ready() &&
                            cuda::kv_dev_ready(qi2, nkv2) &&
                            cuda::qsa_score_pick_dev_qdev_keep(
                                cuda::qsa_idx_dev_q(qi2), qi2, 1, (int64_t)nv2,
                                (int64_t)nv2, (uint32_t)IH2, (uint32_t)ID2,
                                1.0f / std::sqrt((float)ID2), (int64_t)pos_start,
                                (uint32_t)KP2, (int)np2) &&
                            cuda::qsa_mask_from_pick_dev(nkv2, (int64_t)pos_start,
                                (uint32_t)KP2, np2, nv2,
                                (uint32_t)(((int64_t)pos_start + 1) % KP2)))
                            qsaScWarm++;
                        else cudaGetLastError();
                    }
                    LOGI("graph-step: qsa head warm: %d/%d layers, idx chain %d, keep+mask %d",
                        qsaWarm, qsaTot, qsaIdxWarm, qsaScWarm);
                    if (vwWin) LOGI("graph-stepW: probe C qsa-warm done");
                }
                // P11-G: same pre-registration for the MoE group GEMVs (the
                // autotune pick must exist BEFORE capture).
                for (int64_t L2 = 0; L2 < NL; ++L2)
                    for (const char* nm2 : { "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
                        "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight" }) {
                        NativeEntry en2;
                        if (native_resolve(m, L_name((uint32_t)L2, nm2), en2))
                            cuda::gemv_dev_prereg(en2.slot, en2.kind, en2.rows, en2.cols);
                    }
                if (vwWin) LOGI("graph-stepW: probe D moe-prereg done");
                // P11-G2b: the chain mixes (hc_attn/hc_ffn) are ONLY reachable
                // from the captured walk - no prefill counterpart - and their
                // first call does synchronous work (hd_ensure allocs, r_pick
                // autotune, the multi probe, the subgraph build). The r_pick
                // probe inside the capture was the "capture sticky at L0
                // after mix A" invalidator. Pre-warm every layer's first-call
                // branch BEFORE BeginCapture. Same discipline as the
                // gemv_dev_prereg loops above; enqueues nothing.
                {
                    std::string werr;
                    int warmed = 0, total = 0;
                    for (uint32_t L2 = 0; L2 < hp.n_layers; ++L2)
                        for (const char* sfx : { "hc_attn", "hc_ffn" }) {
                            ++total;
                            const std::string pfx = L_name(L2, sfx);
                            const std::vector<float>* nrm =
                                cached_vec(m, pfx + "_norm.weight", werr);
                            NativeEntry a, b, c;
                            if (!nrm ||
                                !native_resolve(m, pfx + "_down.weight", a) ||
                                !native_resolve(m, pfx + "_inject.weight", b) ||
                                !native_resolve(m, pfx + "_up.weight", c)) continue;
                            if (cuda::native_hc_mix_dev_warm(a.slot, a.kind,
                                b.slot, b.kind, c.slot, c.kind, pfx.c_str(),
                                nrm->data(), (int64_t)a.rows, (int64_t)b.cols,
                                E, HC, eps, 1.0f / (float)HC,
                                hc_dev_graph_wanted())) ++warmed;
                            // P11-H: the window walk calls the chain mix per
                            // row (rowoff=1..7, distinct keys "#rc#t"). Their
                            // first-call work (r_pick, db_for_key, norm H2D)
                            // must NOT happen inside the capture. Warm them
                            // with use_graph=false: the window mixes are
                            // recorded inline by hd_enqueue, never launched
                            // as separate subgraphs.
                            if (vwWin)
                                for (int rw = 1; rw <= 7; ++rw)
                                    if (cuda::native_hc_mix_dev_warm(a.slot, a.kind,
                                        b.slot, b.kind, c.slot, c.kind, pfx.c_str(),
                                        nrm->data(), (int64_t)a.rows, (int64_t)b.cols,
                                        E, HC, eps, 1.0f / (float)HC,
                                        false, rw)) ++warmed;
                        }
                    LOGI("graph-step: chain-mix warm %d/%d (pre-capture)",
                        warmed, total);
                    if (vwWin) LOGI("graph-stepW: probe E chain-mix done");
                }
                // P11-H: the window arms' (_w APIs, per-row chains) lazy
                // first-call side effects are exactly the walk calls, so
                // the warm-up is ONE eager window walk whose result is
                // discarded. Safe because a window walk mutates no
                // persistent state: KV/QSA rows are position-keyed and
                // re-written identically by the replay, GDN state advances
                // only through the commit graph, and the eager MoE path
                // (moe_service) writes only host rows this call owns.
                if (vwWin) {
                    LOGI("graph-stepW: probe F warm walk start");
                    bool ww = true;
                    if (!noA) ww = run_layers(0, sgP, 0);
                    if (ww) ww = run_layers(sgP, sgP + 1, 2);
                    if (ww && !noB) ww = run_layers(sgP, (int)NL, 1);
                    if (!ww)
                        LOGW("graph-stepW: warm window walk refused (%s) - capturing anyway",
                            err.c_str());
                    err.clear();
                }
                    bool capOk = true;
                    if (!noA)
                        capOk = step_graph_capture(
                            [&] { return run_layers(0, sgP, 0); }, sgA, gerr);
                    if (capOk && !noB)
                        capOk = step_graph_capture(
                            [&] { return run_layers(sgP, (int)NL, 1); }, sgB, gerr);
                    if (capOk)
                        LOGI("graph-step: captured (%zu + %zu nodes, split at PLE layer %d, %u boundary waits)",
                            sgA.nodes, sgB.nodes, sgP, (unsigned)NL);
                    else {
                        // the walk's own err names the exact fail-closed site.
                        // P11-G2b (owner 2026-12-24): NO retry, NO eager
                        // fallback - the graph path must work. A refused
                        // capture is a bug: the walk's error names it, the
                        // LAZY SIDE EFFECT gets fixed at its source (the
                        // multi_verify sync inside the capture was exactly
                        // such a bug - its probe now runs on a side
                        // stream), and the run fails closed until then.
                        sgA.refused = sgB.refused = true;
                        LOGW("graph-step: capture refused (%s; walk: %s)",
                            gerr.c_str(), err.c_str());
                        // A's walk may have succeeded while B's failed below:
                        // both halves or none. Clear the partial (round-5 fix:
                        // run F replayed A alone and hung in moe_service L0).
                        step_graph_clear(sgA); step_graph_clear(sgB);
                        err.clear();
                    }
                }
            }
                // P11-E (Strata stage_inputs): write this token's scalars
                // into the mapped step slots. Pure host stores - the in-graph
                // copy nodes re-read them at every replay.
                // P11-G (owner rule): the graph path has NO eager fallback -
                // work with the device graph or the request fails. (FNX_-
                // GRAPH_DECODE=0 remains the explicit host-served arm.)
                if (sgA.refused) {
                    err = "graph-step: capture refused - device-graph only, no eager fallback";
                    return false;
                }
                cuda::step_slot_write(pos_start);
                // P11-G token graph: the captured graphs contain the
                // plan/doorbell + tier nodes, so this token opens the ring
                // and the segment launches get serviced in layer order.
                const bool mg_path = cuda::mg_armed();
                if (vwWin) {
                    if (mg_path && !cuda::mg_w_token_begin(err)) {
                        LOGE("graph-stepW: window token begin refused (%s) - replay aborted", err.c_str());
                        return false;
                    }
                }
                else if (mg_path && !cuda::mg_token_begin(err)) {
                    LOGE("graph-step: token begin refused (%s) - replay aborted", err.c_str());
                    return false;
                }
            if ((noA || sgA.exec) && (noB || sgB.exec)) {
                cuda::step_service_mode(true);
                bool ok = true;
                // Reference-engine host_graph_launch rule (their WDDM proof is
                // the graph_step_selftest): an instrumented graph launch can
                // BLOCK the launching thread until the device work completes,
                // so it stays on a worker with the join. P11-G: the graphs DO
                // contain bounded wait nodes now; a dead service path lets
                // them time out on their own (one 20 ms timeout, then flagE
                // short-circuits the rest) - the join never deadlocks.
                auto release_all = [] {};
                std::unique_ptr<fnx::HostGraphLaunch> hA, hB;
                if (sgA.exec) {
                    fnx_trc("> graph launch A");
                    hA = std::make_unique<fnx::HostGraphLaunch>(
                        sgA.exec, cuda::native_stream(), 0, true, release_all);
                }
                if (hA) {
                    // The segment-A graph waits on the mailbox flags in layer
                    // order; service those layers while it runs, then join.
                    // (An instrumented launch may block behind those waits -
                    // the service loop must precede the join.)
                    for (int L = 0; ok && L < sgP; ++L) {
                        std::string serr;
                        if (!mg_path || !(vwWin ? mg_w_service(L, serr) : mg_service(L, serr))) {
                            if (mg_path) LOGE("graph-step: service L%d refused (%s)", L, serr.c_str());
                            ok = false;
                        }
                    }
                    const cudaError_t le = hA->finish();
                    if (le != cudaSuccess) {
                        LOGE("graph-step: launch A failed: %s", cudaGetErrorName(le));
                        ok = false;
                    }
                    // P11-H debug: which segment introduces NaN per row.
                    if (ok && vwWin && resdev) {
                        std::vector<float> tr((size_t)W);
                        for (int64_t t = 0; t < T; ++t) {
                            if (!cuda::rc_res_download(tr.data(), W, (int)t)) break;
                            size_t nan = 0, first = (size_t)-1;
                            for (size_t i = 0; i < tr.size(); ++i)
                                if (!(tr[i] == tr[i])) { ++nan; if (first == (size_t)-1) first = i; }
                            LOGI("vw segA ck t=%lld nan=%zu first=%zu", (long long)t, nan, first);
                        }
                    }
                }
                if (ok && !noB) {
                    // PLE island eager between the segments: it syncs the
                    // native stream itself (gemv_gpu_group, rc_res_download),
                    // so segment A is complete when its rows are read.
                    // P11-H debug: time the island for window calls.
                    const auto tPl0 = std::chrono::steady_clock::now();
                    if (!run_layers(sgP, sgP + 1, 2)) ok = false;
                    if (vwWin) {
                        const double tPl = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tPl0).count();
                        LOGI("vw PLE island T=%d done in %.1f ms ok=%d",
                            (int)T, tPl, (int)ok);
                    }
                    // P11-H debug: PLE island effect on the window rows.
                    if (ok && vwWin && resdev) {
                        std::vector<float> tr((size_t)W);
                        for (int64_t t = 0; t < T; ++t) {
                            if (!cuda::rc_res_download(tr.data(), W, (int)t)) break;
                            size_t nan = 0, first = (size_t)-1;
                            for (size_t i = 0; i < tr.size(); ++i)
                                if (!(tr[i] == tr[i])) { ++nan; if (first == (size_t)-1) first = i; }
                            LOGI("vw segP ck t=%lld nan=%zu first=%zu", (long long)t, nan, first);
                        }
                    }
                    if (ok && sgB.exec) {
                        fnx_trc("> graph launch B");
                        hB = std::make_unique<fnx::HostGraphLaunch>(
                            sgB.exec, cuda::native_stream(), 0, true, release_all);
                    }
                }
                if (hB) {
                    // Strata verify: the service poll queries the LAUNCH
                    // OBJECT (non-blocking) while its helper thread may still
                    // sit in cudaGraphLaunch; a per-poll stream query parks
                    // on the driver lock and misses published doorbells.
                    if (vwWin) cuda::mg_w_set_query([hBPtr = hB.get()] { return hBPtr->query(); });
                    for (int L = sgP; ok && L < (int)NL; ++L) {
                        std::string serr;
                        if (!mg_path || !(vwWin ? mg_w_service(L, serr) : mg_service(L, serr))) {
                            if (mg_path) LOGE("graph-step: service L%d refused (%s)", L, serr.c_str());
                            ok = false;
                        }
                    }
                    if (vwWin) cuda::mg_w_set_query(nullptr);
                    const cudaError_t le = hB->finish();
                    if (le != cudaSuccess) {
                        LOGE("graph-step: launch B failed: %s", cudaGetErrorName(le));
                        ok = false;
                    }
                }
                const cudaError_t se = cudaStreamSynchronize(cuda::native_stream());
                if (se != cudaSuccess) {
                    LOGE("graph-step: native stream sync failed: %s", cudaGetErrorName(se));
                    cudaGetLastError(); ok = false;
                }
                // P11-G: an in-graph wait that timed out (service died /
                // graph bug) marks flagE - the token's MoE output is not
                // trustworthy: fail closed, never a wrong token.
                if (ok && mg_path) {
                    std::string serr;
                    if (!(vwWin ? cuda::mg_w_ok(serr) : cuda::mg_ok(serr))) {
                        LOGE("graph-step: %s", serr.c_str());
                        ok = false;
                    }
                }
                cuda::step_service_mode(false);
                // P11-E: the step retired - mirror the window rows into the
                // host pool cache and advance pool/window bookkeeping
                // (host code; the graph itself has no D2H for these).
                if (ok) {
                    bool stg = true;
                    for (int64_t t = 0; t < (vwWin ? T : 1) && stg; ++t)
                        stg = cuda::qsa_token_stage((long long)(pos_start + t));
                    if (!stg) {
                        LOGE("graph-step: token row mirror failed");
                        ok = false;
                    }
                }
                if (!ok) {
                    sgA.refused = sgB.refused = true;
                    // The graph already advanced KV/GDN state for this token;
                    // re-running it eagerly would double-apply. Fail closed.
                    LOGW("graph-step: replay/service failure -> run aborted (state already advanced)");
                    return false;
                }
                ++sgA.replays; stepped = true;
                // P11-H debug: per-layer res-row hash diff. Sequential
                // steps log row=0 once per token; the window call logs
                // rows 0..W-1 once. Window row k must match the k-th
                // sequential block at EVERY layer; first mismatch (L) =
                // the divergence point (NaN scans are downstream noise).
                static bool hashOn = getenv("FNX_VW_DUMP")
                    && getenv("FNX_VW_DUMP")[0] == '1';
                static bool diffOn = getenv("FNX_VW_DUMP")
                    && getenv("FNX_VW_DUMP")[0] == '2';
                // Value diff: keep the first 16 sequential steps' res rows
                // for layers 0..3 (both phases), then after a window call
                // print the first differing element per (row, L, phase).
                static std::vector<std::vector<float>> savedSeq;
                static long tokCnt = 0;
                if (diffOn && cuda::vw_hash_pin()) {
                    const int E4 = (int)E;
                    auto slice = [&](unsigned L, int row, bool postAttn) {
                        const float* base = cuda::vw_hash_pin()
                            + (postAttn ? 0u : (size_t)64 * 8 * (size_t)E)
                            + ((size_t)L * 8 + row) * (size_t)E;
                        return std::vector<float>(base, base + E4);
                    };
                    if (!vwWin) {
                        if (tokCnt < 16) {
                            std::vector<float> rec;
                            for (unsigned L = 0; L < 4; ++L) {
                                auto a = slice(L, 0, true);
                                auto m = slice(L, 0, false);
                                rec.insert(rec.end(), a.begin(), a.end());
                                rec.insert(rec.end(), m.begin(), m.end());
                            }
                            savedSeq.push_back(std::move(rec));
                        }
                        ++tokCnt;
                    }
                    else {
                        for (int t = 0; t < (int)T; ++t)
                            for (unsigned L = 0; L < 4 && t < (int)savedSeq.size(); ++L)
                                for (int ph = 0; ph < 2; ++ph) {
                                    const float* got = (cuda::vw_hash_pin()
                                        + (ph == 0 ? 0u : (size_t)64 * 8 * (size_t)E)
                                        + ((size_t)L * 8 + t) * (size_t)E);
                                    const float* want = &savedSeq[t][((size_t)L * 2 + ph)
                                        * (size_t)E4];
                                    int nd = 0, first = -1;
                                    for (int i = 0; i < E4; ++i)
                                        if (memcmp(&got[i], &want[i], 4) != 0) {
                                            if (first < 0) first = i;
                                            ++nd;
                                        }
                                    LOGI("vw diff L=%u row=%d ph=%s nd=%d first=%d "
                                        "got=%g want=%g", L, t, ph == 0 ? "attn" : "moe",
                                        nd, first,
                                        first >= 0 ? (double)got[first] : 0.0,
                                        first >= 0 ? (double)want[first] : 0.0);
                                }
                    }
                }
                if (hashOn) {
                    float* hpin = cuda::vw_hash_pin();
                    if (hpin) {
                        const int nr = (int)(vwWin ? T : 1);
                        for (int t = 0; t < nr; ++t) {
                            for (unsigned L = 0; L < NL; ++L) {
                                uint64_t ha = 1469598103934665603ull;
                                uint64_t hm = ha;
                                const unsigned char* hb =
                                    (const unsigned char*)(hpin +
                                    ((size_t)L * 8 + t) * (size_t)E);
                                for (size_t i = 0; i < (size_t)E * 4; ++i)
                                    ha = (ha ^ hb[i]) * 109951162821ull;
                                hb = (const unsigned char*)(hpin + (size_t)64 * 8 *
                                    (size_t)E + ((size_t)L * 8 + t) * (size_t)E);
                                for (size_t i = 0; i < (size_t)E * 4; ++i)
                                    hm = (hm ^ hb[i]) * 109951162821ull;
                                LOGI("vw hash pos=%d L=%u row=%d a=%016llx m=%016llx",
                                    (int)(pos_start + t), L, t,
                                    (unsigned long long)ha,
                                    (unsigned long long)hm);
                            }
                        // GDN chain internals for the first two GDN layers
                        // (L0/L1 are GDN; the divergence already shows at
                        // L0). Regions: 0=qkv 1=conv 2=step 3=gate 4=z.
                        if (cuda::gdnh_pin())
                            for (int g = 0; g < 2; ++g)
                                for (int reg = 0; reg < 5; ++reg) {
                                    const unsigned char* gb =
                                        (const unsigned char*)(cuda::gdnh_pin()
                                        + (((size_t)reg * 64 + g) * 8 + t)
                                        * (size_t)cuda::gdnh_width());
                                    uint64_t gh = 1469598103934665603ull;
                                    for (size_t i = 0;
                                        i < (size_t)cuda::gdnh_width() * 4; ++i)
                                        gh = (gh ^ gb[i]) * 109951162821ull;
                                    LOGI("vw ghash pos=%d g=%d reg=%d row=%d h=%016llx",
                                        (int)(pos_start + t), g, reg, t,
                                        (unsigned long long)gh);
                                }
                        if (cuda::gdnh_pin())
                            for (unsigned g = 0; g < NL; ++g)
                                for (int reg = 5; reg < 7; ++reg) {
                                    const unsigned char* gb =
                                        (const unsigned char*)(cuda::gdnh_pin()
                                        + (((size_t)reg * 64 + g) * 8 + t)
                                        * (size_t)cuda::gdnh_width());
                                    uint64_t gh = 1469598103934665603ull;
                                    for (size_t i = 0;
                                        i < (size_t)cuda::gdnh_width() * 4; ++i)
                                        gh = (gh ^ gb[i]) * 109951162821ull;
                                    LOGI("vw ghash pos=%d g=%d reg=%d row=%d h=%016llx",
                                        (int)(pos_start + t), g, reg, t,
                                        (unsigned long long)gh);
                                }
                        }
                    }
                }
                // FNX_MG_VERIFY: one-shot cross-check of the first graph
                // token. Recompute, on the host, what each layer's MoE MUST
                // have produced from the RECORDED ids/weights/x through the
                // proven fused-dot path; compare against the recorded parts
                // rows (plan/GEMV stage) and the recorded blk (combine
                // stage). The first mismatching layer names the broken part.
                static bool s_mgVerDone = false;
                if (!s_mgVerDone && cuda::mg_verify_on()) {
                    s_mgVerDone = true;
                    const int KV = (int)hp.n_expert_used;
                    const int64_t EV = hp.n_embd, FEV = hp.n_ff_exp;
                    std::vector<float> hrow((size_t)FEV), orow((size_t)EV);
                    int firstBad = -1;
                    for (int Lv = 0; Lv < (int)NL; ++Lv) {
                        if (!cuda::mg_v_active(Lv)) continue;
                        const ModelSpec::Tensor* tg =
                            m.find(L_name((uint32_t)Lv, "ffn_gate_exps.weight").c_str());
                        const ModelSpec::Tensor* tu =
                            m.find(L_name((uint32_t)Lv, "ffn_up_exps.weight").c_str());
                        const ModelSpec::Tensor* td =
                            m.find(L_name((uint32_t)Lv, "ffn_down_exps.weight").c_str());
                        if (!tg || !tu || !td) continue;
                        const float* xr = cuda::mg_v_x(Lv);
                        const int32_t* ir = cuda::mg_v_ids(Lv);
                        const float* wr = cuda::mg_v_w(Lv);
                        const float* pr = cuda::mg_v_parts(Lv);
                        const size_t rbG = (size_t)tg->row_bytes, rbU = (size_t)tu->row_bytes,
                            rbD = (size_t)td->row_bytes;
                        double pmax = 0.0; int wrow = -1; size_t wcol = 0;
                        double wrec = 0.0, wexp = 0.0;
                        bool vramRow = false;
                        // Per-tier attribution: replicate the service tiering
                        // (resident -> device table; non-resident in ids
                        // order: first nstg=round(0.35*ncpu) are STAGED to
                        // device, the rest run on the host CPU rows).
                        int ncpuPre = 0;
                        for (int j = 0; j < KV; ++j) {
                            const int32_t e = ir[j];
                            if (e >= 0 && e < (int32_t)hp.n_expert && !moe_lookup(Lv, e)) ++ncpuPre;
                        }
                        const int nstgPre = (int)((double)ncpuPre * 0.35 + 0.5);
                        double tmax[3] = { 0.0, 0.0, 0.0 };   // 0 res, 1 stg, 2 cpu
                        size_t tbad[3] = { 0, 0, 0 };
                        int seenNc = 0;
                        // FNX_MG_VERIFY v2: pattern + device ground truth.
                        // nbad = elements the recorded row differs from the
                        // host fused_dot by; dev = max diff of the recorded
                        // row vs the EXACT eager device kernel (one-pick
                        // moe_gu_batch_submit on the recorded x). dev>0 names
                        // the graph path as the deviator; nbad>0 with dev==0
                        // would mean host/device quantization drift instead.
                        size_t nbad = 0, bcol0 = 0, bcol1 = 0, bcol2 = 0;
                        double dmax = 0.0; int drow = -1; bool devChk = false;
                        const int gukV = moe_gu_kind(tg->type), dkV = moe_dn_kind(td->type);
                        std::vector<float> devy((size_t)EV);
                        for (int j = 0; j < KV; ++j) {
                            const int32_t e = ir[j];
                            if (e < 0 || e >= (int32_t)hp.n_expert) continue;
                            const uint8_t *pg = nullptr, *pu = nullptr, *pd = nullptr;
                            const ModelSpec::HotEntry* he = m.hot_find((uint32_t)Lv, (uint32_t)e);
                            if (he) {
                                const uint8_t* base = m.hot_base() + he->off;
                                pg = base; pu = base + he->gb; pd = pu + he->ub;
                            }
                            else {
                                pg = m.row(*tg, 0, e); pu = m.row(*tu, 0, e); pd = m.row(*td, 0, e);
                            }
                            if (!pg || !pu || !pd) continue;
                            if ((Lv & 7) == 0 && !moe_lookup((uint32_t)Lv, e)) {
                                // match the service mg-svcdbg fingerprint.
                                float g0 = 0.f, u0 = 0.f;
                                fused_dot(tg->type, pg, xr, EV, g0);
                                fused_dot(tu->type, pu, xr, EV, u0);
                                LOGI("mg-verdbg L%d e%d src=%s x=%016llx x0=%016llx x1=%016llx x2=%016llx dbh=%016llx g=%016llx u=%016llx g0=%.6f u0=%.6f vseq=%u vring=%u hseq=%u",
                                    Lv, e, he ? "hot" : "arena",
                                    (unsigned long long)fnv64(xr, sizeof(float) * (size_t)EV),
                                    (unsigned long long)fnv64(cuda::mg_v_xpre(Lv, 0), sizeof(float) * (size_t)EV),
                                    (unsigned long long)fnv64(cuda::mg_v_xpre(Lv, 1), sizeof(float) * (size_t)EV),
                                    (unsigned long long)fnv64(cuda::mg_v_xpre(Lv, 2), sizeof(float) * (size_t)EV),
                                    (unsigned long long)cuda::mg_v_dbhash(Lv),
                                    (unsigned long long)fnv64(pg, (size_t)tg->row_bytes * 4),
                                    (unsigned long long)fnv64(pu, (size_t)tu->row_bytes * 4), g0, u0,
                                    cuda::mg_v_seq(Lv), cuda::mg_v_ring(Lv), cuda::mg_seq_now());
                            }
                            for (int64_t r = 0; r < FEV; ++r) {
                                float g = 0.f, u = 0.f;
                                fused_dot(tg->type, pg + (size_t)r * rbG, xr, EV, g);
                                fused_dot(tu->type, pu + (size_t)r * rbU, xr, EV, u);
                                hrow[(size_t)r] = g * (1.0f / (1.0f + expf(-g))) * u;
                            }
                            for (int64_t r = 0; r < EV; ++r) {
                                float s = 0.f;
                                fused_dot(td->type, pd + (size_t)r * rbD, hrow.data(), FEV, s);
                                orow[(size_t)r] = s;
                            }
                            const float* prj = pr + (size_t)j * (size_t)EV;
                            double md = 0.0; size_t mi = 0;
                            for (int64_t i2 = 0; i2 < EV; ++i2) {
                                const double d = std::fabs((double)prj[i2] - (double)orow[(size_t)i2]);
                                if (d > md) { md = d; mi = (size_t)i2; }
                                if (d > 1e-3) {
                                    if (nbad < 1) bcol0 = (size_t)i2;
                                    else if (nbad == 1) bcol1 = (size_t)i2;
                                    else if (nbad == 2) bcol2 = (size_t)i2;
                                    ++nbad;
                                }
                            }
                            if (md > pmax) {
                                pmax = md; wrow = j; wcol = mi; vramRow = moe_lookup(Lv, e) != nullptr;
                                wrec = prj[mi]; wexp = orow[mi];
                            }
                            int tier;
                            if (moe_lookup(Lv, e)) tier = 0;
                            else { tier = (seenNc++ < nstgPre) ? 1 : 2; }
                            if (md > tmax[tier]) tmax[tier] = md;
                            if (md > 1e-3) ++tbad[tier];
                            const MoeRes* rr = moe_lookup(Lv, e);
                            if (rr && gukV >= 0 && dkV >= 0) {
                                if (cuda::moe_gu_batch_submit(gukV, dkV, &rr->g, &rr->u, &rr->d,
                                    1, EV, FEV, xr, devy.data()) && cuda::moe_gu_batch_finish()) {
                                    devChk = true;
                                    double dm = 0.0;
                                    for (int64_t i2 = 0; i2 < EV; ++i2)
                                        dm = std::max(dm, std::fabs((double)prj[i2] - (double)devy[(size_t)i2]));
                                    if (dm > dmax) { dmax = dm; drow = j; }
                                }
                                else cudaGetLastError();
                            }
                        }
                        const float* br = cuda::mg_v_blk(Lv);
                        const float* shor = cuda::mg_v_sho(Lv);
                        const float sg2 = 1.0f / (1.0f + expf(-cuda::mg_v_shlogit(Lv)));
                        double cmax = 0.0;
                        for (int64_t i2 = 0; i2 < EV; ++i2) {
                            double s2 = (double)sg2 * (double)shor[i2];
                            for (int j = 0; j < KV; ++j)
                                s2 += (double)pr[(size_t)j * (size_t)EV + (size_t)i2] * (double)wr[j];
                            const double d = std::fabs((double)br[i2] - s2);
                            if (d > cmax) cmax = d;
                        }
                        LOGI("mg-verify L%d parts max=%.3e%s row %d col %zu rec=%.5f exp=%.5f nbad=%zu c=[%zu,%zu,%zu] dev=%s max=%.3e row %d | combine max=%.3e",
                            Lv, pmax, vramRow ? " (vram-row)" : " (ram-row)", wrow, wcol, wrec, wexp,
                            nbad, bcol0, bcol1, bcol2, devChk ? "chk" : "none", dmax, drow, cmax);
                        LOGI("mg-verify L%d tiers res max=%.3e/%zu stg max=%.3e/%zu cpu max=%.3e/%zu (ncpu=%d nstg=%d)",
                            Lv, tmax[0], tbad[0], tmax[1], tbad[1], tmax[2], tbad[2], ncpuPre, nstgPre);
                        if ((pmax > 2e-2 || cmax > 2e-2) && firstBad < 0) firstBad = Lv;
                        g_mgSvcDbg.store(false, std::memory_order_relaxed);
                    }
                    if (cuda::mg_v_res(0) && W > 0) {
                        FILE* fd = fopen("logs/resdump_graph.bin", "wb");
                        if (fd) {
                            fwrite(cuda::mg_v_res(0), 4, (size_t)NL * (size_t)W, fd);
                            fclose(fd);
                            LOGI("mg-verify: wrote logs/resdump_graph.bin (%d x %lld floats)",
                                (int)NL, (long long)W);
                        }
                    }
                    LOGI("mg-verify: %s", firstBad < 0
                        ? "ALL layers match the host recomputation - the graph MoE math is correct"
                        : ("FIRST MISMATCH at L" + std::to_string(firstBad)
                            + " (see per-layer lines above)").c_str());
                    cuda::mg_v_off();
                }
            }
        }
        // FNX_STAGE: print the first replay's GDN stage fingerprints.
        if (stepped) cuda::mg_stage_graph_report();
        if (!stepped && !run_layers(0, (int)NL, 0)) return false;

        // P6c: FNX_MOE_PROFILE_FULL=1 defers the resident-cache build to the LAST
        // prefill chunk, so g_moe_route (which accumulates while !g_moe_built)
        // covers the whole prompt instead of chunk 0. DEFAULT OFF -- unmeasured,
        // and the coverage arithmetic cuts both ways: a denser profile ranks the
        // true distribution better but gives the 2.15 GB hot arena more distinct
        // misses to cover (25.2% at 512 tokens vs 40.1% at 53).
        //
        // Side effect when ON: no slab and no hot arena exist during chunks
        // 0..N-2, so prefill runs with ~7.3 GB of VRAM free. That is the elastic-
        // lending goal reached by deferral rather than eviction, and "full cache
        // restored before decode" holds by construction.
        // DEFAULT ON: g_moe_route only accumulates while !g_moe_built, so a
        // chunk-0 build ranks the first chunk's routes, not the prompt's. The
        // cache must admit the most-used experts across the WHOLE prompt.
        // FNX_MOE_PROFILE_FULL=0 restores the old chunk-0 behaviour.
        const char* pf_env = getenv("FNX_MOE_PROFILE_FULL");
        const bool profile_full = !(pf_env && pf_env[0] == '0');
        // Fixed head before the shrinkable cache. Failure is fatal and named --
        // the CPU head fallback is 521 MB of host mmap per token.
        if (cfg.need_logits && !head_preload(m, err)) return false;
        // The grouped pool is ~151 MB. Free it BEFORE the one-shot cache
        // build so fb is unchanged and residents stay 1565; and after the
        // LAST chunk so decode gets it back. Chunks 1..5 keep it (no churn).
        // P11-D: the step-graph decode arm runs fa2_decode every token, and
        // after the expert cache fills VRAM a re-alloc fails (p11d 22:20:
        // "fa_buf refused, free=0.0 MB"). Keep the FA2 buffers resident when
        // graph decode is on; the grouped pool is still not needed by decode.
        // A3: the prefill region is handed back FIRST - moe_grouped_free's
        // moe_scratch_reset and the refill below must not run over swapped
        // ws pointers, and the refill re-admits the lent experts at the
        // borrow mark (Strata refills after the prompt returns too).
        if (ph == FwdPhase::Prefill && cfg.need_logits)
            cuda::ws_region_release();
        if (!g_moe_built) { cuda::moe_grouped_free(); if (!step_graph_wanted()) cuda::fa2_free(); }
        if (use_cache && NL == (int64_t)hp.n_layers &&
            (!profile_full || cfg.need_logits))
            moe_cache_build(m);
        // Only a PREFILL chunk hands the grouped pool and FA2 buffers back.
        // Doing this on a VERIFY window freed the FA2 buffers every window and
        // forced a post-pin reallocation on the next. The last prefill chunk
        // already freed them, so skipping at Decode/Verify is a no-op.
        if (cfg.need_logits && ph == FwdPhase::Prefill) {
            cuda::moe_grouped_free();
            if (!step_graph_wanted()) cuda::fa2_free();
            // T6 C3 (the REFILL half of the loan - Strata refill_issue/
            // refill_wait): moe_grouped_free just ran moe_scratch_reset,
            // which with the borrow mark rewinds the bump to the mark and
            // frees the MMQ regions; the loaned slot CONTENTS were
            // overwritten by them, so restore the blobs into the SAME slots
            // and republish the residency tables before decode.
            if (!g_moe_lent.empty()) moe_cache_refill(m);
        }
        if (use_cache) ctx->n_ctx += T;

        auto log_diag = [&]() {
            // P5-pre: wall MUST be taken before the first LOGI. Six unconditional
            // lines plus cpu_probe_ns() (200 x 4096-dot) plus mem_log_pass()
            // (cudaMemGetInfo) all ran inside the old measurement point, billing
            // ~2.5 ms of instrumentation to the model's gap.
            const double wall = (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - _fwd_t0).count() / 1e6;

            // P5-pre: ONE compact line per step; everything else is sampled.
            // The old layout ran 6 unconditional LOGI + a 200-rep cpu_probe_ns()
            // + mem_log_pass()(cudaMemGetInfo) AFTER wall but BEFORE the next
            // forward started, so ~1.5-2.5 ms of instrumentation was billed to
            // the step-to-step delta (64.3 ms measured vs 62.8 ms reported wall).
            // FNX_DIAG=N sets the sample interval; default 10, 1 = every step.
            static int diag_i = 0, diag_n = -1;
            static int stage_passes = 0;
            if (diag_n < 0) {
                const char* e = getenv("FNX_DIAG");
                diag_n = (e && *e) ? atoi(e) : 10;
                if (diag_n < 1) diag_n = 1;
            }
            const bool deep = (diag_i % diag_n) == 0;
            ++diag_i;
            ++stage_passes;

            const double dms = (double)g_ns_dense.load() / 1e6;
            const double mms = (double)g_ns_moe.load() / 1e6;
            const double gms = (double)g_ns_gdn.load() / 1e6;
            const double hms = (double)g_ns_head.load() / 1e6;
            const double psum = dms + mms + gms + hms;
            LOGI("fwd: step dense=%.1f moe=%.1f gdn=%.1f head=%.1f sum=%.1f wall=%.1f gap=%.1f | ok=%lld gpu=%lld str=%lld",
                dms, mms, gms, hms, psum, wall, wall - psum,
                (long long)g_native_ok_count.load(),
                (long long)g_moe_gpu_count.load(),
                (long long)g_moe_stream_count.load());
            LOGI("fwd: layerloop=%.1f ms of gap %.1f ms (%.0f%%) -- rest is outside the loop",
                (double)g_ns_layerloop.load() / 1e6, wall - psum,
                (wall - psum) > 0.0 ? 100.0 * ((double)g_ns_layerloop.load() / 1e6) / (wall - psum) : 0.0);
            {
                // P11-G2 graph-service per-step delta (zeros in eager mode).
                static int64_t sA = 0, sW = 0, sS = 0, sR = 0, s0 = 0, s1 = 0, s2 = 0;
                const int64_t a = g_mgSvcArrNS.load(std::memory_order_relaxed);
                const int64_t w = g_mgSvcWorkNS.load(std::memory_order_relaxed);
                const int64_t s = g_mgSvcStgNS.load(std::memory_order_relaxed);
                const int64_t r = g_mgSvcRowsNS.load(std::memory_order_relaxed);
                const int64_t t0 = g_mgSvcRes.load(std::memory_order_relaxed);
                const int64_t t1 = g_mgSvcCpu.load(std::memory_order_relaxed);
                const int64_t t2 = g_mgSvcStg.load(std::memory_order_relaxed);
                LOGI("fwd: graph-svc arrive=%.2f work=%.2f ms (stage=%.2f rows=%.2f) tiers res/cpu/stg=%lld/%lld/%lld",
                    (double)(a - sA) / 1e6, (double)(w - sW) / 1e6,
                    (double)(s - sS) / 1e6, (double)(r - sR) / 1e6,
                    (long long)(t0 - s0), (long long)(t1 - s1), (long long)(t2 - s2));
                sA = a; sW = w; sS = s; sR = r; s0 = t0; s1 = t1; s2 = t2;
            }
            if (!deep) return;
            // P11-D gap split (the Verifier target budget). covered = outer-
            // most phase windows only; the in-loop remainder is host code
            // the graph must swallow. db_wait must be <= that remainder.
            {
                const double ll = (double)g_ns_layerloop.load() / 1e6;
                const double cov = (double)g_ns_covered.load() / 1e6;
                const double dbns = (double)cuda::g_db_wait_ns.load() / 1e6;
                // (launch counts live in the existing "fwd: graph:" census,
                // now fed by the same global counter.)
                LOGI("fwd: gap split: in_loop=%.1f (covered=%.1f unacc=%.1f) out_of_loop=%.1f | db_wait=%.2f (%lld calls, %lld pokes)",
                    ll, cov, ll - cov, wall - ll,
                    dbns, (long long)cuda::g_db_calls.load(),
                    (long long)cuda::g_db_pokes.load());
            }
            if (!deep) return;

            LOGI("fwd: GPU native: uploads=%lld ok=%lld | fp32: uploads=%lld ok=%lld fallback=%lld | resident=%.2f GB",
                (long long)g_native_upload_count.load(), (long long)g_native_ok_count.load(),
                (long long)g_gpu_upload_count.load(), (long long)g_gpu_ok_count.load(),
                (long long)g_gpu_fail_count.load(), (double)g_gpu_bytes / 1e9);
            // P11-C census: the hit-rate baseline every cache-policy change
            // is judged on. routes/resident counted per (layer,expert); the
            // stream tier is ring-served (g_moe_stream_count); cpu = rest.
            {
                const double tot = (double)g_moe_route_count.load();
                const double res = (double)g_moe_resident_count.load();
                const double str = (double)g_moe_stream_count.load();
                const double pcu = tot - res - str;
                const auto pp = [&](double x) { return tot > 0 ? 100.0 * x / tot : 0.0; };
                LOGI("moe census: slots=%zu routes=%.0f resident=%.0f (%.1f%%) stream=%.0f (%.1f%%) cpu=%.0f (%.1f%%) stream=%.0f MB",
                    g_moe_res.size(), tot, res, pp(res), str, pp(str),
                    pcu > 0 ? pcu : 0.0, pp(pcu > 0 ? pcu : 0.0),
                    (double)g_moe_stream_bytes.load() / 1e6);
            }
            // ---- VRAM census: bytes per native kind + the largest BF16 residents.
            // Derived from the cache's own (kind,rows,cols), so it needs no hook at
            // the admission sites. Diagnostic only; printed once. Names the exact
            // BF16 -> Q8_0 candidates instead of guessing them from autotune shapes.
            {
                static bool census_done = false;
                if (!census_done) {
                    census_done = true;
                    static const char* KN[7] = { "Q6_K", "BF16", "Q4_K", "IQ4_XS", "Q5_K", "Q8_0", "IQ4_NL" };
                    size_t by_kind[7] = { 0, 0, 0, 0, 0, 0, 0 };
                    int    cnt_kind[7] = { 0, 0, 0, 0, 0, 0, 0 };
                    std::vector<std::pair<size_t, std::string>> bf16;
                    for (const auto& kv : g_native_cache) {
                        const NativeEntry& e = kv.second;
                        if (e.kind < 0 || e.kind > 6) continue;
                        int64_t rb = 0;
                        switch (e.kind) {
                        case 0: rb = cuda::q6k_row_bytes(e.cols);   break;
                        case 1: rb = cuda::bf16_row_bytes(e.cols);  break;
                        case 2: rb = cuda::q4k_row_bytes(e.cols);   break;
                        case 3: rb = cuda::iq4xs_row_bytes(e.cols); break;
                        case 4: rb = cuda::q5k_row_bytes(e.cols);   break;
                        case 5: rb = cuda::q8_0_row_bytes(e.cols);  break;
                        case 6: rb = cuda::iq4nl_row_bytes(e.cols); break;
                        }
                        const size_t bytes = (size_t)e.rows * (size_t)rb;
                        by_kind[e.kind] += bytes;
                        cnt_kind[e.kind]++;
                        if (e.kind == 1) bf16.push_back(std::make_pair(bytes, kv.first));
                    }
                    for (int k = 0; k < 7; ++k) {
                        if (cnt_kind[k] == 0) continue;
                        LOGI("vram census: kind=%-7s tensors=%4d bytes=%8.2f MB",
                            KN[k], cnt_kind[k], (double)by_kind[k] / 1e6);
                    }
                    // BF16 candidate enumeration REMOVED 2026-11-29. The remaining 50 BF16
                    // tensors (ple_key 52.43 MB, ple_value 13.11 MB, 48 routers x 2.62 MB)
                    // were measured and deliberately NOT requantized: 89.70 MB / ~43 experts
                    // is below the noise floor of the expert-cache sweep, and PLE/router are
                    // on the numerics-sensitive path. HC BF16->Q8_0 (290 tensors, 679.61 MB)
                    // is separate and still active -- see the requant total below.
                    // Q8_0 is 34 bytes per 32 weights vs BF16's 64 -> 0.53125x.
                    LOGI("native: requant total %d tensors, %.2f MB uploaded as Q8_0",
                        g_requant_n, g_requant_mb);
                    LOGI("vram bf16: total=%.2f MB across %zu tensors (kept BF16 by decision)",
                        (double)by_kind[1] / 1e6, bf16.size());
                }
            }

            LOGI("fwd: MoE down: uploads=%lld gpu=%lld fused=%lld cpu=%lld streamed=%lld (%.1f MB)",
                (long long)g_moe_upload_count.load(), (long long)g_moe_gpu_count.load(),
                (long long)g_moe_fused_count.load(), (long long)g_moe_cpu_count.load(),
                (long long)g_moe_stream_count.load(),
                (double)g_moe_stream_bytes.load() / 1e6);
            {
                // Split the GPU rows into resident hits and streamed
                // misses. Previously only the SUM was visible, so the
                // 43%-hit figure could not be checked against the plan.
                const int64_t ng = g_moe_gpu_count.load();
                const int64_t ns = g_moe_stream_count.load();
                // g_moe_fused_count is the ROUTED TOTAL, not a CPU-only count:
                // it is 25440 (= 53*10*48) in every run while gpu varies
                // 0 -> 22260 -> 25440. Adding ng double-counted, printing
                // "of 50880 rows / cpu=50.0%" while MoE down said cpu=0.
                // fused_count and cpu_count BOTH accumulate ncr, the CPU-side
                // row count; gpu_count accumulates ngpu. They are DISJOINT, so
                // (ng-ns)/tot divided GPU rows by CPU rows and reported 232.5%.
                // Streamed rows appear in both (they stay in active_cpu while
                // the GPU computes them), so subtract them once.
                const int64_t nc = g_moe_fused_count.load() + g_moe_cpu_count.load();
                // VERIFIED: ng + nc == 480 (48 layers x 10) on every decode step
                // -- 340+140, 329+151, 325+155, 305+175, 240+240, 205+275.
                // Disjoint and exhaustive: streamed rows are counted ONLY in ng.
                // Subtracting ns here double-removed them.
                const int64_t ncpu = nc;                      // CPU-only rows
                const int64_t tot = ng + nc;                  // all routed rows
                const double hit = tot ? 100.0 * (double)(ng - ns) / (double)tot : 0.0;
                const double str = tot ? 100.0 * (double)ns / (double)tot : 0.0;
                // T==1 only: at T>1 the byte counter counts distinct
                // (layer,expert) once while the work is per expert-token
                // row, so the ratio is not a bandwidth.
                const double by = (double)g_moe_cpu_bytes.load();
                const double ns_ab = (double)(g_ns_sub[P_MOE_A].load() + g_ns_sub[P_MOE_B].load());
                const double cpu_now = (T == 1 && ns_ab > 0.0) ? by / ns_ab : 0.0;
                LOGI("fwd: moe split: resident=%.1f%% streamed=%.1f%% cpu=%.1f%% of %lld rows | cpu_now=%.1f GB/s%s",
                    hit, str, tot ? 100.0 * (double)ncpu / (double)tot : 0.0,
                    (long long)tot, cpu_now, T == 1 ? "" : " (n/a, T>1)");
                // Row 1.2 item 4 engagement (Strata "mmq-direct n of N"):
                // the ONLY direct-path counter; a zero here with a built and
                // lent cache means the direct walk is NOT running.
                {
                    uint64_t nd = 0, tp = 0;
                    cuda::moe_mmq_direct_counts(&nd, &tp, true);
                    if (tp > 0)
                        LOGI("mmq-direct: %llu of %llu pairs served in place (%.1f%%)",
                            (unsigned long long)nd, (unsigned long long)tp,
                            100.0 * (double)nd / (double)tp);
                }
                if (ng > 0) {
                    // f_eff = streamed / misses. If this sits far below g_pcie_f,
                    // the hot arena (not f) is the binding constraint and every
                    // f sweep above ~0.15 was measuring pool-wake noise.
                    const int64_t miss = ns + nc;     // streamed + CPU-only
                    const double f_eff = miss > 0 ? (double)ns / (double)miss : 0.0;
                    LOGI("fwd: pcie f_eff=%.3f of %lld misses vs f=%.3f%s",
                        f_eff, (long long)miss, g_pcie_f,
                        (miss > 0 && f_eff + 0.02 < g_pcie_f) ? "  <-- coverage-bound" : "");
                }
                if (ns > 0 || g_f_tuned) {
                    LOGI("fwd: pcie tier: f=%.3f (%s) pcie_bw=%.1f GB/s",
                        g_pcie_f, g_f_tuned ? "tuned" : "warmup", g_pcie_bw_gbs);
                }
            }

            LOGI("fwd: graph: builds=%lld replays=%lld direct=%lld pinned=%lld",
                (long long)cuda::native_graph_builds(),
                (long long)cuda::g_gl_count.load(),
                (long long)cuda::native_direct_calls(),
                (long long)cuda::native_pinned_calls());
            // P4c: one line, OUTSIDE the verbose throttle. Anchoring it on the
            // hc-fused line put it inside the throttled block, so verifying the
            // counter required FNX_VERBOSE=1 -- which costs ~3.4 ms/step of gap
            // and cancelled the entire dense gain. Never gate a gate-metric.
            LOGI("fwd: gemv multi: merged=%lld launches_saved=%lld",
                (long long)cuda::native_multi_calls(), (long long)cuda::native_multi_saved());
            // P1b: the per-shape census was recorded at every nat_run / multi /
            // per-column fallback site but printed ONLY for prefill (2862,
            // is_last). The decode BIG/SMALL split is what decides between
            // merging sites (P4c, 0.5 d) and whole-step capture (P10a, 8 d).
            cuda::native_site_report("step");

            // Deep diagnostics. Reached only on a sampled pass (early return
            // above), so this is a plain scope, not a second predicate.
            // dms/mms/gms/hms/psum are already computed at the top.
            {
                auto sm = [](int i) { return (double)g_ns_sub[i].load() / 1e6; };
                LOGI("fwd: sub ms: weights=%.2f hc_norm=%.1f hc_comb=%.1f hc_inj=%.1f",
                    sm(P_WEIGHTS), sm(P_HC_NORM), sm(P_HC_COMB), sm(P_HC_INJ));

                const double ma = sm(P_MOE_A), mb = sm(P_MOE_B), mr = sm(P_MOE_REDUCE);
                LOGI("fwd: sub ms: moe A=%.1f B=%.1f reduce=%.1f rest=%.1f",
                    ma, mb, mr, mms - ma - mb - mr);
                LOGI("fwd: sub ms: moe plan=%.2f submit=%.2f wait=%.2f shexp=%.2f | wall=%.1f gap=%.1f",
                    sm(P_MOE_PLAN), sm(P_MOE_SUBMIT), sm(P_MOE_WAIT), sm(P_SHEXP),
                    wall, wall - (dms + mms + gms + hms));
                // P10d: the grouped driver's eight stages. Submit-side buckets
                // are HOST time; sync absorbs all GPU execution. If sync >> sum
                // of the others, MoE is GPU/PCIe-bound, not submission-bound.
                {
                    double gv[12]; double sub = 0.0;
                    for (int i = 0; i < 12; ++i) { gv[i] = cuda::moe_grp_ms(i); if (i != 11) sub += gv[i]; }
                    LOGI("fwd: grp ms: gather=%.1f copy=%.1f bcopy=%.1f gemm_gu=%.1f swiglu=%.1f gemm_dn=%.1f | rdPin=%.1f rdA=%.1f rdMap=%.1f rdKern=%.1f rdD2H=%.1f | SUBMIT=%.1f SYNC=%.1f",
                        gv[0], gv[1], gv[2], gv[3], gv[4], gv[5],
                        gv[10], gv[6], gv[7], gv[8], gv[9], sub, gv[11]);
                    LOGI("fwd: grp GPU: copy=%.1f gemm=%.1f | W2-eligible=%.1f other=%.1f",
                        cuda::moe_grp_gpu_copy_ms(), cuda::moe_grp_gpu_gemm_ms(),
                        cuda::moe_grp_w2_elig_ms(), cuda::moe_grp_w2_other_ms());
                }

                LOGI("fwd: sub ms: gdn ab=%.1f conv=%.1f epi=%.1f | qsa att=%.1f",
                    sm(P_GDN_AB), sm(P_GDN_CONV), sm(P_GDN_EPI), sm(P_QSA_ATT));
                // P_ROUTER was declared and wrapped but never printed, so the
                // router's cost was never measured -- the one P5a item blocked
                // purely on a missing number. EMBED/PLE were dead entries.
                // All three are CPU-only scopes, so they do NOT overlap dense.
                LOGI("fwd: sub ms: router=%.2f embed=%.2f ple=%.2f | NX=%lld NU=%lld FS=%lld",
                    sm(P_ROUTER), sm(P_EMBED), sm(P_PLE),
                    (long long)hp.n_expert, (long long)hp.n_expert_used,
                    (long long)hp.n_ff_shexp);
                LOGI("fwd: gap ms: alloc=%.1f copy=%.1f norm=%.1f rope=%.1f idxmask=%.1f kvwrite=%.1f",
                    sm(P_ALLOC), sm(P_COPY), sm(P_NORM), sm(P_ROPE),
                    sm(P_IDXMASK), sm(P_KVWRITE));
                {
                    const double gb = (double)cuda::moe_grp_bytes() / 1e9;
                    const double gm = (double)g_ns_moe.load() / 1e6;
                    LOGI("fwd: moe staging: %.2f GB, %llu experts -> %.1f GB/s of moe wall",
                        gb, (unsigned long long)cuda::moe_grp_experts(),
                        gm > 0.0 ? gb / (gm / 1e3) : 0.0);
                }
                const double traf = (double)g_moe_cpu_bytes.load() / 1e6;
                const double ab_ms = ma + mb;
                // Clamping the divisor to 0.001 ms reported 13,615,800 GB/s when
                // the GPU did every row and A+B was legitimately zero. No CPU
                // time means no rate, not an infinite one.
                if (ab_ms >= 0.05)
                    LOGI("fwd: moe cpu traffic=%.1f MB, A+B=%.1f ms -> %.1f GB/s effective",
                        traf, ab_ms, traf / ab_ms);
                else
                    LOGI("fwd: moe cpu traffic=%.1f MB, A+B=%.1f ms -> n/a (no CPU MoE time)",
                        traf, ab_ms);

                // native_stage_take RESETS the counters, so under sampling they
                // accumulate over `stage_passes` forwards. Divide, so these are
                // ALWAYS per-step. The old line silently became a 10-step sum
                // the moment the throttle was added -- that is how 19.8 ms of
                // d2h got read as 198 ms.
                int64_t nh = 0, nl = 0, nd = 0, nsy = 0;
                cuda::native_stage_take(nh, nl, nd, nsy);
                const double sp = (double)(stage_passes > 0 ? stage_passes : 1);
                LOGI("fwd: gemv ms/step: h2d=%.2f launch=%.2f d2h=%.2f sync=%.2f (over %d passes, n=%lld groups=%lld)",
                    (double)nh / 1e6 / sp, (double)nl / 1e6 / sp,
                    (double)nd / 1e6 / sp, (double)nsy / 1e6 / sp,
                    stage_passes,
                    (long long)cuda::native_direct_calls(), (long long)cuda::native_group_calls());
                cuda::native_size_report((int)sp);
                cuda::native_gpu_busy_report((int)sp);
                stage_passes = 0;

                LOGI("fwd: hc fused calls=%lld", cuda::native_hc_fused_calls());
                // Expected graphs = 96, NOT 97: output_hc passes
                // inject_out=nullptr, so it never enters native_hc_mix.
                // Cross-check: ok=641 = 353 + 96*3.
                LOGI("fwd: hc dev calls=%lld graphs=%lld (expect 96 prefixes) asub=%lld",
                    (long long)cuda::native_hc_dev_calls(),
                    (long long)cuda::native_hc_dev_graphs(), (long long)cuda::native_multi_asub());
                // Both were per-step and neither is free: cpu_probe_ns() runs
                // 200 x 4096-element fp64 dots plus two 16 KB allocations
                // (~0.2 ms), mem_log_pass() does 3 Win32 calls + cudaMemGetInfo.
                // Sampled now. The mem deltas become N-step deltas, which is
                // still enough to see a working-set trim (4 GB over 5 steps).
                LOGI("cpu probe: %.0f ns (exit)", cpu_probe_ns());
                mem_log_pass();
            }
        };

        if (NL != (int64_t)hp.n_layers) {
            LOGI("fwd: stopped after %lld layers (partial run, no logits)", (long long)NL);
            log_diag();
            out.finished = false;
            return true;
        }

        // Non-final core chunk: the wrapper keeps only the LAST chunk's logits.
        // n_ctx advance and moe_cache_build already ran above; skip output_hc and
        // the head GEMV. Diagnostics still print so per-chunk timings stay visible.
        if (!cfg.need_logits) {
            out.logits.clear();
            out.finished = true;
            LOGI("fwd: head skipped (non-final chunk, %lld tokens)", (long long)T);
            log_diag();
            return true;
        }

        // - final head -
        HcW ho;
        if (!hc_load(m, "output_hc", ho, false, err)) return false;
        std::vector<float> head((size_t)E);
        // D2: the head is a host island; flush the authoritative residual
        // back before the output_hc mix reads it.
        // P11-H: a verification window keeps T rows in the device residual;
        // the head only ever reads the LAST one (row T-1).
        if (resdev) { cuda::rc_res_download(res.at(T - 1), W, vwWin ? (int)(T - 1) : 0); resdev = false; }
        hc_mix(ho, "output_hc", m, res.at(T - 1), head.data(), nullptr, E, HC, eps, xn, lo, gate, err);

        const ModelSpec::Tensor* ow = m.find("output.weight");
        if (!ow) { err = "output.weight missing"; return false; }
        const int64_t V = (int64_t)hp.n_vocab;
        out.logits.assign((size_t)V, 0.0f);
        {
            ScopedNs _timer(g_ns_head);

            // Preferred: ONE native Q6_K GEMV over the whole [E x V] matrix.
            // 521 MB stays resident in VRAM; per token we read it at VRAM bandwidth
            // instead of streaming 521 MB through the host mmap on 8 CPU threads.
            cuda::probe_state("before head_gpu");
            if (!head_gpu(m, head.data(), out.logits.data(), err,
                          top1_wanted() ? &out.top1 : nullptr)) {
                // Fallback: parallel CPU fused Q6_K. Rows are independent,
                // partitions exact and disjoint -> bit-identical to the serial loop.
                const bool ofused = fused_ok(ow->type, E);
                auto head_body = [&](int tid, int nth) {
                    const int64_t lo2 = (V * tid) / nth;
                    const int64_t hi2 = (V * (tid + 1)) / nth;
                    std::vector<float> wr((size_t)E);
                    for (int64_t r = lo2; r < hi2; ++r) {
                        const uint8_t* p = m.row(*ow, r, 0);
                        float s = 0.0f;
                        if (ofused && fused_dot(ow->type, p, head.data(), E, s)) {
                            out.logits[(size_t)r] = s;
                        }
                        else {
                            dequantize_row(ow->type, p, wr.data(), E);
                            out.logits[(size_t)r] = (float)dot(wr.data(), head.data(), E);
                        }
                    }
                    };
                parallel_for(nt, head_body);
            }
        }
        // P11-H: window self-test support - LOG the argmax of EVERY window
        // row (row T-1 is the one returned in out.logits). The fnx_fwd
        // driver compares these ids against sequential T=1 decoding at the
        // same positions: that is the "window == eager sequential" proof.
        if (vwWin) {
            std::vector<float> lg2(out.logits.size()), hd2((size_t)E);
            // P11-H debug: which (layer,row) first saw a NaN res row? The
            // scan nodes rode the captured graphs (see vw_nan_rec).
            {
                // graph order inside a layer: gdn-conv -> gdn-step ->
                // post-attn -> post-moe. Report the FIRST hit per row in
                // that order (the row is what matters for the parity bug).
                unsigned nanf[10 * 64 * 8] = { 0 };
                if (cuda::vw_nan_fetch(nanf, (int)hp.n_layers)) {
                    static const int VORD[10] = { 8, 2, 6, 7, 9, 3, 4, 5, 0, 1 };
                    static const char* VNM[10] = { "post-attn", "post-moe",
                        "gdn-conv", "gdn-step", "gdn-z", "gdn-epi", "gdn-gate",
                        "gdn-beta", "gdn-qkv", "gdn-l2q" };
                    int firstv = -1;
                    for (int t = 0; t < 8; ++t) {
                        for (int vi = 0; vi < 10; ++vi) {
                            const int base = VORD[vi];
                            for (int L = 0; L < (int)hp.n_layers; ++L) {
                                if (!nanf[(size_t)(base * 64 + L) * 8 + t]) continue;
                                LOGE("vw nan: idx=%d row=%d (%s)", L, t, VNM[base]);
                                if (firstv < 0) firstv = vi;
                                goto rowdone;
                            }
                        }
                    rowdone:;
                    }
                    (void)firstv;
                }
            }
            auto vw_argmax = [](const std::vector<float>& v) {
                size_t b = 0;
                for (size_t i = 1; i < v.size(); ++i) if (v[i] > v[b]) b = i;
                return (int32_t)b;
            };
            out.vw_row_ids.clear();
            out.vw_row_ids.reserve((size_t)T);
            for (int64_t t = 0; t < T; ++t) {
                if (t != T - 1) {
                    if (!cuda::rc_res_download(res.at(t), W, (int)t)) {
                        err = "vw head: row download failed"; return false;
                    }
                    hc_mix(ho, "output_hc", m, res.at(t), hd2.data(), nullptr,
                        E, HC, eps, xn, lo, gate, err);
                    if (!head_gpu(m, hd2.data(), lg2.data(), err, nullptr)) {
                        err = "vw head: head_gpu failed"; return false;
                    }
                }
                const int32_t am = vw_argmax(t == T - 1 ? out.logits : lg2);
                out.vw_row_ids.push_back(am);
                // P11-H debug: res-row checksum + logit scale distinguish
                // "graph never wrote the row" (ck=0) from "wrong values".
                double ck = 0.0;
                const std::vector<float>& lv = (t == T - 1) ? out.logits : lg2;
                float lmax = -1e30f;
                for (int64_t r = 0; r < W; ++r) ck += std::fabs(res.at(t)[r]);
                for (float v : lv) if (v > lmax) lmax = v;
                LOGI("fwd: vw row %lld pos %lld argmax=%d ck=%.1f lmax=%.3f",
                    (long long)t, (long long)(pos_start + t), am, ck, lmax);
            }
        }
        // ---- P3d: adaptive admission tick ----
        if (use_cache && T == 1 && !g_adapt_cnt.empty() && g_moe_on) {
            g_adapt_step++;
            if (g_adapt_step % adapt_interval() == 0) {
                const double decay = adapt_decay();
                for (auto& c : g_adapt_cnt) c *= decay;
                struct Cand { double cnt; uint32_t L; int32_t e; };
                std::vector<Cand> in_cache, out_cache;
                for (uint32_t L = 0; L < hp.n_layers; ++L) {
                    for (int32_t e = 0; e < (int32_t)hp.n_expert; ++e) {
                        double c = g_adapt_cnt[(size_t)L * hp.n_expert + e];
                        if (g_moe_res.count(moe_key(L, e)) > 0) in_cache.push_back({ c, L, e });
                        // Strata fetch_admit shape (expert_source.cpp:5141): the
                        // candidate is ANY non-resident expert the usage counters
                        // rank, not a hot-arena member. The hot arena is a read
                        // SOURCE only - restricting candidates to it made the
                        // list empty (its 1047 calibration entries are already
                        // resident inside the 1279-slot seed) -> 0 tries.
                        else if (c > 0.0)                         out_cache.push_back({ c, L, e });
                    }
                }
                std::sort(in_cache.begin(), in_cache.end(), [](const Cand& a, const Cand& b) { return a.cnt < b.cnt; });
                std::sort(out_cache.begin(), out_cache.end(), [](const Cand& a, const Cand& b) { return a.cnt > b.cnt; });

                // P3d-v2. v1 skipped mismatched pairs: leak fixed, but 86%/80% of
                // pairs skipped -> 27 and 58 swaps, hit rate moved <2 pp. Bucket by
                // size class so every pair fits the freed slots. Class = index into
                // g_ring_cls (exact gate|up|down byte triple). Filtering preserves
                // the global cnt order inside each class.
                auto cls_of = [&](uint32_t L, int32_t e) -> int {
                    const ModelSpec::Tensor* tg = m.find(L_name(L, "ffn_gate_exps.weight").c_str());
                    const ModelSpec::Tensor* tu = m.find(L_name(L, "ffn_up_exps.weight").c_str());
                    const ModelSpec::Tensor* td = m.find(L_name(L, "ffn_down_exps.weight").c_str());
                    if (!tg || !tu || !td) return -1;
                    const int64_t gb = (int64_t)hp.n_ff_exp * tg->row_bytes;
                    const int64_t ub = (int64_t)hp.n_ff_exp * tu->row_bytes;
                    const int64_t db = (int64_t)hp.n_embd * td->row_bytes;
                    for (size_t i = 0; i < g_ring_cls.size(); ++i)
                        if (g_ring_cls[i].gb == gb && g_ring_cls[i].ub == ub && g_ring_cls[i].db == db)
                            return (int)i;
                    return -1;
                    };
                const size_t NC = g_ring_cls.size();
                std::vector<std::vector<Cand>> cold_c(NC), hot_c(NC);
                int unclassed = 0;
                for (const auto& c : in_cache) { int k = cls_of(c.L, c.e); if (k >= 0) cold_c[k].push_back(c); else ++unclassed; }
                for (const auto& c : out_cache) { int k = cls_of(c.L, c.e); if (k >= 0) hot_c[k].push_back(c);  else ++unclassed; }

                // res-sync pair collection (Strata res_sync/res_patch): every
                // cell an swap changes is recorded into the MAPPED pair buffer
                // and flushed with ONE stream-ordered kernel at the end of the
                // tick (never a per-cell synchronous upload). Overflow of the
                // buffer: full-table mg_res_upload fallback, exactly like
                // Strata's "too many changes, or no mapped memory" path.
                uint64_t* rq = cuda::mg_armed() ? cuda::mg_res_pairs() : nullptr;
                int nq = 0; bool qovf = false;
                auto res_dirty = [&](uint32_t L, int32_t e,
                    uint64_t g, uint64_t u, uint64_t d) {
                    if (!rq) return;
                    if (nq >= cuda::kMgResPatchCap) { qovf = true; return; }
                    uint64_t* q = rq + 4 * (size_t)nq++;
                    q[0] = (uint64_t)((size_t)L * (size_t)hp.n_expert + (size_t)e);
                    q[1] = g; q[2] = u; q[3] = d;
                };
                int swaps = 0, tries = 0;
                const int max_tries = adapt_swaps();
                std::vector<size_t> j(NC, 0);
                std::vector<bool>   done(NC, false);
                // round-robin: one class cannot spend the whole swap budget
                for (bool progress = true; progress && tries < max_tries; ) {
                    progress = false;
                    for (size_t k = 0; k < NC && tries < max_tries; ++k) {
                        if (done[k]) continue;
                        const size_t i = j[k];
                        if (i >= cold_c[k].size() || i >= hot_c[k].size()) { done[k] = true; continue; }
                        const Cand cold = cold_c[k][i];
                        const Cand hot = hot_c[k][i];
                        if (hot.cnt < cold.cnt + 0.5 || hot.cnt < 1.0) { done[k] = true; continue; }
                        // Source order = the tier read order: hot arena first,
                        // main arena fallback (never a hot-arena precondition).
                        const ModelSpec::HotEntry* he = m.hot_find(hot.L, hot.e);
                        auto it = g_moe_res.find(moe_key(cold.L, cold.e));
                        if (it == g_moe_res.end()) { done[k] = true; continue; }
                        ++j[k]; ++tries; progress = true;

                        int64_t bg = 0, bu = 0, bd = 0;
                        if (he) { bg = he->gb; bu = he->ub; bd = he->db; }
                        else {
                            const ModelSpec::Tensor* tg2 = m.find(L_name(hot.L, "ffn_gate_exps.weight").c_str());
                            const ModelSpec::Tensor* tu2 = m.find(L_name(hot.L, "ffn_up_exps.weight").c_str());
                            const ModelSpec::Tensor* td2 = m.find(L_name(hot.L, "ffn_down_exps.weight").c_str());
                            if (!tg2 || !tu2 || !td2) { done[k] = true; continue; }
                            bg = (int64_t)hp.n_ff_exp * tg2->row_bytes;
                            bu = (int64_t)hp.n_ff_exp * tu2->row_bytes;
                            bd = (int64_t)hp.n_embd * td2->row_bytes;
                        }
                        // cold and hot share class k, so the freed triple is exactly
                        // the triple the admission needs.
                        // T4: the resident slots are blob triples (alloc3) -
                        // recycle them as one triple.
                        cuda::moe_down_free3(it->second.g, it->second.u, it->second.d,
                            bg, bu, bd, (int64_t)cuda::moe_mmq_slot_guard());
                        g_moe_res.erase(it);
                        // The token graph decides tiers from the DEVICE
                        // residency tables - zero the evicted cell too
                        // (the slots are gone even if the admit below fails).
                        res_dirty(cold.L, cold.e, 0, 0, 0);

                        int sg = -1, su = -1, sd = -1;
                        const bool a3 = cuda::moe_down_alloc3(bg, bu, bd,
                            (int64_t)cuda::moe_mmq_slot_guard(), &sg, &su, &sd) == 0;
                        if (!a3) {
                            // invariant violation: sizes matched, so this cannot fail.
                            // Fail-safe: return whatever we got, leave the entry erased
                            // (cache one smaller, still valid), stop admitting.
                            if (sg >= 0) cuda::moe_down_free3(sg, su, sd, bg, bu, bd,
                                (int64_t)cuda::moe_mmq_slot_guard());
                            LOGW("moe adapt: class %zu alloc failed after matched free - admitting stopped", k);
                            for (size_t q = 0; q < NC; ++q) done[q] = true;
                            break;
                        }
                        // Async on g_natS: the tick sits after logits, so the
                        // queued copies are ordered after this step's kernels and
                        // before any kernel that reads the new slots. A sync per
                        // 2 MB segment cost ~5 ms/step at interval=1 (p11c2:
                        // wall 82.4 vs 76.8 ms, all of it in the gap). Source:
                        // pinned hot arena when present, else the registered
                        // main arena row (both live for the process lifetime).
                        bool ok;
                        if (he) {
                            ok = cuda::moe_down_upload_async(sg, m.hot_base() + he->off, bg);
                            ok = ok && cuda::moe_down_upload_async(su, m.hot_base() + he->off + bg, bu);
                            ok = ok && cuda::moe_down_upload_async(sd, m.hot_base() + he->off + bg + bu, bd);
                        }
                        else {
                            const ModelSpec::Tensor* tg2 = m.find(L_name(hot.L, "ffn_gate_exps.weight").c_str());
                            const ModelSpec::Tensor* tu2 = m.find(L_name(hot.L, "ffn_up_exps.weight").c_str());
                            const ModelSpec::Tensor* td2 = m.find(L_name(hot.L, "ffn_down_exps.weight").c_str());
                            const uint8_t* pg2 = tg2 ? m.row(*tg2, 0, hot.e) : nullptr;
                            const uint8_t* pu2 = tu2 ? m.row(*tu2, 0, hot.e) : nullptr;
                            const uint8_t* pd2 = td2 ? m.row(*td2, 0, hot.e) : nullptr;
                            ok = pg2 && pu2 && pd2
                                && cuda::moe_down_upload_async(sg, pg2, bg)
                                && cuda::moe_down_upload_async(su, pu2, bu)
                                && cuda::moe_down_upload_async(sd, pd2, bd);
                        }
                        if (ok) {
                            g_moe_res[moe_key(hot.L, hot.e)] = MoeRes{ sg, su, sd };
                            ++swaps;
                            // Publish the admitted cell so resplan and the
                            // service classify it like the host does.
                            const int64_t hg = cuda::moe_down_offset(sg),
                                        hu = cuda::moe_down_offset(su),
                                        hd = cuda::moe_down_offset(sd);
                            if (hg >= 0 && hu >= 0 && hd >= 0)
                                res_dirty(hot.L, hot.e,
                                    (uint64_t)hg, (uint64_t)hu, (uint64_t)hd);
                            else qovf = true;   // unexpected: full upload
                        } else {
                            cuda::moe_down_free3(sg, su, sd, bg, bu, bd,
                                (int64_t)cuda::moe_mmq_slot_guard());
                            LOGW("moe adapt: upload failed, cache size %zu", g_moe_res.size());
                        }
                    }
                }
                // Flush the changed cells (Strata res_sync): one stream-ordered
                // patch kernel on the native stream = before any later launch
                // that reads the table. Overflow: rebuild + full upload.
                if (rq && (nq > 0 || qovf)) {
                    std::string rerr;
                    bool okf = !qovf && cuda::mg_res_patch(nq, rerr);
                    if (!okf) {
                        std::vector<uint64_t> hG((size_t)hp.n_layers * hp.n_expert, 0),
                            hU((size_t)hp.n_layers * hp.n_expert, 0),
                            hD((size_t)hp.n_layers * hp.n_expert, 0);
                        for (uint32_t L = 0; L < hp.n_layers; ++L)
                            for (int32_t e = 0; e < (int32_t)hp.n_expert; ++e) {
                                const MoeRes* r = moe_lookup(L, e);
                                if (!r) continue;
                                const size_t i = (size_t)L * hp.n_expert + (size_t)e;
                                hG[i] = (uint64_t)cuda::moe_down_offset(r->g);
                                hU[i] = (uint64_t)cuda::moe_down_offset(r->u);
                                hD[i] = (uint64_t)cuda::moe_down_offset(r->d);
                            }
                        okf = cuda::mg_res_upload(hG.data(), hU.data(), hD.data(), rerr);
                    }
                    if (!okf) LOGW("moe adapt: res-sync failed: %s", rerr.c_str());
                }
                LOGI("moe adapt: %d swaps / %d tries, %zu classes, %d unclassed, cache size %zu (interval=%d)",
                    swaps, tries, NC, unclassed, g_moe_res.size(), adapt_interval());
            }
        }

        out.finished = true;
        cuda::probe_state("after logits");
        LOGI("fwd: logits computed for last position (%u vocab)", hp.n_vocab);

        // P3c: accumulate CPU-rate samples during warmup, then fix f.
        if (g_f_warmup_left > 0 && use_cache && T == 1) {
            const double by = (double)g_moe_cpu_bytes.load();
            const double ns = (double)(g_ns_sub[P_MOE_A].load() + g_ns_sub[P_MOE_B].load());
            if (by > 0.0 && ns > 0.0) g_tune_rates.push_back(by / ns);   // bytes/ns == GB/s
            --g_f_warmup_left;
            if (g_f_warmup_left == 0 && g_pcie_bw_gbs > 1.0 && !g_tune_rates.empty()) {
                std::vector<double> v = g_tune_rates;
                std::sort(v.begin(), v.end());
                // 75th percentile: wake-contaminated samples sit in the low tail.
                g_cpu_bw_gbs = v[(v.size() * 3) / 4];
                // Strata's exact share (pcie_share_rule.hpp): L/(L + k(R)*R).
                // The k factor matters: pool reads and H2D DMA share DRAM
                // bandwidth, so a pool measuring R GB/s alone cannot absorb
                // R worth of the miss load without slowing the PCIe leg.
                // Without k our old L/(L+R) gave 25.6/(25.6+23)=0.523;
                // with Strata's k it gives ~0.45 here, and their json pins
                // 0.35 by hand on this box (k=1.85 end -> 0.37 -> 0.35).
                const double kk = strata_pool_k(g_cpu_bw_gbs);
                const double f = g_pcie_bw_gbs / (g_pcie_bw_gbs + kk * g_cpu_bw_gbs);
                // clamp + 0.05-round exactly as the Strata rule comment at
                // g_pcie_f explains (p11d5 run B id drift was the symptom).
                g_pcie_f = std::max(0.10, std::min(0.90, std::round(f * 20.0) / 20.0));
                g_f_tuned = true;
                LOGI("pcie tier: autotune cpu=%.1f GB/s (p75 of %zu) k=%.2f pcie=%.1f GB/s -> f=%.3f",
                    g_cpu_bw_gbs, v.size(), kk, g_pcie_bw_gbs, g_pcie_f);
                g_tune_rates.clear();
            }
        }

        log_diag();
        for (const auto& kv : g_fp32_by_type)
            LOGI("fwd: fp32-path type=%s count=%d bytes=%.2f GB",
                spec_type_name(kv.first), kv.second.first, (double)kv.second.second / 1e9);


        return true;
    }

} // namespace fnx