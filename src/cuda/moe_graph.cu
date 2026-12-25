// moe_graph.cu - P11-G token-graph MoE (see moe_graph.cuh).
// Mechanism transcribed from the reference engine, following its code:
//   * plain-decode driver: Strata src/core/session.cpp session_run_token
//     (one graph per token; per-layer ring + host flag; the host MUST make
//     a driver call every ~2 ms while spinning - pinned writes from the
//     device become host-visible only on driver entry; a graph that ends
//     without ringing a served layer is a hard, fail-closed error).
//   * device plan + skip: verify.cpp resident_plan / E-6 all-resident rule.
//   * flagA/flagB/flagR protocol + plan copy + CPU-row copy: verify.cpp +
//     verify_kernels.cu (wait_flag_ge, copy_i32_from_mapped,
//     copy_rows_from_mapped) - staged slots are fixed device buffers, and a
//     row copy is a KERNEL, never a memcpy node (a copy-engine node splits
//     WDDM submission in two; Strata says so and our P11-D proof agrees).
//   * bounded expert GEMVs: moe_step_gu_dn with (ncols,dsts) plan
//     indirection = native_expert_grouped's p_dst/count pattern.
//   * combine order: the engine's own moe_service / native_moe.cu order
//     (k-ascending weighted sum, shared row last).
#include "moe_graph.cuh"
#include "gemv_quant.cuh"
#include <cuda_runtime.h>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <chrono>
#include <immintrin.h>
#include <cmath>
#include <vector>

namespace fnx {
    namespace cuda {

namespace {

    constexpr uint32_t MG_EBIT_A = 1u,
                       MG_EBIT_D = 8u;   // doorbell-side faults (unused yet)

    int g_mg_NL = 0, g_mg_NX = 0, g_mg_NU = 0;
    int64_t g_mg_E = 0, g_mg_FE = 0, g_mg_FSH = 0;
    size_t g_mg_bG = 0, g_mg_bU = 0, g_mg_bD = 0;   // max class sizes
    bool g_mg_ready = false, g_mg_armed = false;

    float* g_mg_logits = nullptr;     // [NX]
    float* g_mg_shlogit = nullptr;    // [1]
    float* g_mg_shg = nullptr, * g_mg_shu = nullptr, * g_mg_shh = nullptr;
    float* g_mg_sho = nullptr;        // [E]
    int* g_mg_dts = nullptr;          // [MG_MAXK] token idx, always 0 (T=1)
    float* g_mg_sx = nullptr;         // selftest x row (reserved in mg_init, pre-pin)
    MgPlan* g_dp = nullptr;           // the DEVICE plan the GEMVs read

    uint64_t* g_resG = nullptr, * g_resU = nullptr, * g_resD = nullptr;
    // P11-G2b: mapped pair list for mg_res_patch (port of Strata's
    // res_pairs_alloc + res_patch_kernel, verify_kernels.cu:662,
    // generate.cpp:2330). Records are {tableIdx, g, u, d} quads the host
    // writes between tokens; the kernel reads them straight from MAPPED
    // host memory - a synchronous upload would wait on the copy engine
    // the swap's own uploads still hold (Strata: ~4 ms for 33 swaps).
    // Cap constant: cuda::kMgResPatchCap (moe_graph.cuh).
    uint64_t* g_resPairH = nullptr;         // host view (mapped)

    MgMail* g_mb = nullptr;           // pinned; host view == device view
    uint32_t g_mg_seq = 0;            // host token counter (mirrors mb->seq)
    // ---- P11-H window (verify-width) state: separate buffers/structs so
    // the T=1 hot path never changes shape. Ring math reuses g_mg_seq. ----
    int32_t* g_wIds = nullptr;        // [MG_MAXKW]
    float* g_wW = nullptr;            // [MG_MAXKW]
    float* g_wLogits = nullptr;       // [VW_MAXT][NX]
    float* g_wShl = nullptr;          // [VW_MAXT]
    float* g_wShg = nullptr, * g_wShu = nullptr, * g_wShh = nullptr;
    float* g_wSho = nullptr;          // [VW_MAXT][E]
    MgPlanW* g_dpW = nullptr;         // device window plan
    MgMailW* g_mbW = nullptr;         // pinned window mailbox

    // staging slots: three regions, slot stride = the max class size
    char* g_stgG = nullptr; char* g_stgU = nullptr; char* g_stgD = nullptr;
    // PINNED staging mirrors (Strata shape: host writes pinned memory only;
    // the in-graph mg_stagecopy_kernel moves it into the device slots).
    char* g_stgHp = nullptr, * g_stgHu = nullptr, * g_stgHd = nullptr;

    uint32_t mg_ring_of(uint32_t seq, int L) {
        return seq * (uint32_t)g_mg_NL + (uint32_t)L + 1u;
    }

    // ---------------- device kernels ----------------
    // Bounded wait (Strata wait_flag_ge): spin on the pinned flag; if the
    // wait outlives the budget, mark the mapped error word and RUN ON so no
    // stream is left hanging; the host fails the token on mg_ok().
    __device__ __forceinline__ void mg_spin_ge(const volatile uint32_t* p,
        uint32_t ring, MgMail* mb, uint32_t ebit) {
        if (*p >= ring) { __threadfence_system(); return; }
        unsigned long long t0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        for (;;) {
            if (*p >= ring) { __threadfence_system(); return; }
            if (mb->flagE) return;
            asm volatile("nanosleep.u32 256;");
            unsigned long long t;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            if (t - t0 > 20000000000ull) {      // 20 s: the reference's cap
                mb->flagE |= ebit;
                __threadfence_system();
                return;
            }
        }
    }
    __device__ __forceinline__ bool mg_skip_here(const MgMail* mb, uint32_t ring) {
        return mb->skipw == ring;   // the DEVICE planned this layer (E-6)
    }
    // The ring MUST be computed in-kernel from the mailbox seq: kernel args
    // are FROZEN at capture, so a ring passed from the host would replay
    // token 1's value forever (measured: doorbell stuck at 49 on token 2).
    __device__ __forceinline__ uint32_t mg_ring_dev(const MgMail* mb,
        int NL, int L) {
        return mb->seq * (uint32_t)NL + (uint32_t)L + 1u;
    }

    __global__ void mg_wait_kernel(MgMail* mb, const volatile uint32_t* p,
        int L, int NL, uint32_t ebit) {
        const uint32_t ring = mg_ring_dev(mb, NL, L);
        if (mg_skip_here(mb, ring)) return;   // skipped layer: no host, no wait
        // flagE encodes WHO timed out: low byte = phase bit, high byte =
        // layer+1. The host dump then names the exact stuck wait.
        mg_spin_ge(p, ring, mb, ebit | (uint32_t)((L + 1) << 8));
    }

    // resident_plan (T=1 form): build the resident segment of the DEVICE
    // plan for EVERY layer, compacted by ballot exactly like the host's
    // tier-1 classification, so the resident GEMVs can run BEFORE the
    // flagA wait (Strata session_loop: "the GPU's half goes first, so it
    // runs while the CPU does its half"). If EVERY pick is resident the
    // skip word also silences the host. Reads the router's device ids
    // (never the mailbox: the doorbell publishes afterwards).
    __global__ void mg_resplan_kernel(MgMail* mb, MgPlan* dp,
        const int32_t* __restrict__ ids_dev,
        const uint64_t* __restrict__ rg, const uint64_t* __restrict__ ru,
        const uint64_t* __restrict__ rd, int NX, int L, int K, int NL) {
        if (threadIdx.x >= 32) return;
        const uint32_t ring = mg_ring_dev(mb, NL, L);
        const int lane = (int)threadIdx.x;
        bool ok = false;
        uint64_t g = 0, u = 0, d = 0;
        if (lane < K) {                       // K <= MG_MAXK <= 16
            const int e = ids_dev[lane];
            ok = (e >= 0 && e < NX);
            if (ok) {
                const int idx = L * NX + e;
                g = rg[idx]; u = ru[idx]; d = rd[idx];
                ok = (g != 0 && u != 0 && d != 0);
            }
        }
        const unsigned m = __ballot_sync(0xffffffffu, ok);
        if (ok) {
            const int c = __popc(m & ((1u << lane) - 1u));   // compact slot
            dp->pr[c] = g; dp->pu[c] = u; dp->pd[c] = d;
            dp->dres[c] = lane;
        }
        if (lane == 0) dp->nres = __popc(m);   // valid in BOTH cases
        if (lane >= K || !ok) return;
        dp->isgpu[lane] = 1;
        if (lane != 0) return;
        if (__popc(m) != K) { mb->skipw = 0u; __threadfence_system(); return; }
        dp->nstg = 0;
        for (int i = 0; i < K; ++i) dp->isgpu[i] = 1;
        __threadfence();               // the plan lands before the skip word
        mb->skipw = ring;
        __threadfence_system();        // the host reads the skip word too
    }

    // doorbell (doorbell_publish_res): publish ids/weights/x to the mailbox
    // and ring. FIXED 2026-12-24: ring on EVERY layer, also when the device
    // took the all-resident shortcut. Without it a token whose layers past
    // the eager PLE island were all-resident left the host spin waiting for
    // a ring that never came ("service L1 refused: graph ended before layer
    // 1 rang", pos 63). The skip path keeps saving the host WORK; the cost
    // here is a few pinned stores.
    __global__ void mg_doorbell_kernel(MgMail* mb,
        const int32_t* __restrict__ ids_dev, const float* __restrict__ w_dev,
        const float* __restrict__ x_dev, int K, int E, int L, int NL,
        uint32_t* seqOut) {
        const uint32_t ring = mg_ring_dev(mb, NL, L);
        if (threadIdx.x == 0 && seqOut) *seqOut = mb->seq;   // verify mirror
        // FIXED 12-24 (root cause #3, the real one): the old bound was
        // max(K,E), which covers only x[0..E-K-1] - the LAST K floats of the
        // row were NEVER published and carried the previous replay's tail.
        // Every consumer downstream (service rows, dbhash) saw a row whose
        // tail was stale: deterministic per run, tiny but real (~1e-3 rows,
        // cpu tier only, growing with layer). The bound is K+E.
        const int n = K + E;
        for (int i = (int)threadIdx.x; i < n; i += (int)blockDim.x) {
            if (i < K) { mb->ids[i] = ids_dev[i]; mb->w[i] = w_dev[i]; }
            else mb->x[i-K] = x_dev[i-K];
        }
        // FIXED 12-24 (root cause #3): EVERY writer thread must order its
        // own payload writes at SYSTEM scope before the doorbell. thread0's
        // fence alone orders only thread0's writes - the host could read
        // mb->x while other threads' floats were still in flight (observed:
        // service x = torn mix of this and the previous token's row, stable
        // per run, rows off by ~1e-3; in-graph copies read the same buffer
        // fine - they read DEVICE memory, not the pinned mailbox).
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            mb->doorbell = ring;
            __threadfence_system();
        }
    }

    // host-plan ingest (copy_i32_from_mapped): move the host plan into the
    // device plan after flagA. A kernel node, never a memcpy node.
    __global__ void mg_plancopy_kernel(MgMail* mb, MgPlan* dp, int L, int NL) {
        const uint32_t ring = mg_ring_dev(mb, NL, L);
        if (mg_skip_here(mb, ring)) return;
        const int nw = (int)(sizeof(MgPlan) / sizeof(unsigned));
        const unsigned* s = (const unsigned*)&mb->plan;
        unsigned* t = (unsigned*)dp;
        for (int i = (int)threadIdx.x; i < nw; i += (int)blockDim.x) t[i] = s[i];
    }

    // CPU-row ingest (copy_rows_from_mapped): copy the host rows into the
    // parts rows the GPU did NOT write (isgpu == 0). One block per row.
    __global__ void mg_rowcopy_kernel(MgMail* mb, const MgPlan* dp,
        float* parts, int E, int L, int NL) {
        const uint32_t ring = mg_ring_dev(mb, NL, L);
        if (mg_skip_here(mb, ring)) return;
        const int k = (int)blockIdx.x;
        if (k >= MG_MAXK || dp->isgpu[k]) return;
        const float* src = mb->rows[k];
        float* dst = parts + (size_t)k * (size_t)E;
        for (int i = (int)threadIdx.x; i < E; i += (int)blockDim.x)
            dst[i] = src[i];
    }

    // staged planes pinned -> device slots: ONE kernel, block k = staged pick
    // k (plan-bounded). Sizes are per-layer uniform (published by the host
    // in plan.bG/bU/bD before the flag). copy_from_mapped equivalent.
    __global__ void mg_stagecopy_kernel(MgMail* mb, const MgPlan* dp,
        int L, int NL) {
        const uint32_t ring = mg_ring_dev(mb, NL, L);
        if (mg_skip_here(mb, ring)) return;
        const int k = (int)blockIdx.x;
        if (k >= dp->nstg) return;
        if (dp->sdir & (1u << k)) return;   // direct host-mapped read, no copy
        const uint64_t srcp[3] = { dp->gh[k], dp->uh[k], dp->dh[k] };
        const uint64_t dstp[3] = { dp->sr[k], dp->su[k], dp->sd[k] };
        const uint32_t bsz[3] = { dp->bG, dp->bU, dp->bD };
        for (int r = 0; r < 3; ++r) {
            if (!srcp[r] || !dstp[r] || (bsz[r] & 15u)) return;   // published wrong
            const uint4* src = (const uint4*)(uintptr_t)srcp[r];
            uint4* dst = (uint4*)(uintptr_t)dstp[r];
            const int n16 = (int)(bsz[r] >> 4);
            for (int i = (int)threadIdx.x; i < n16; i += (int)blockDim.x) dst[i] = src[i];
        }
    }

    // P11-G debug: hash the mailbox payload FROM THE DEVICE right after the
    // doorbell. If this equals the graph's own x reads, the kernel published
    // the right bytes and the break is in the HOST read path.
    __global__ void mg_dbhash_kernel(const MgMail* mb, uint64_t* out, int E) {
        // single thread, exact sequential FNV-1a: byte-identical to the
        // host fnv64 used in the verifier, so hashes compare directly.
        if (threadIdx.x != 0) return;
        uint64_t h = 1469598103934665603ull;
        const volatile unsigned char* b = (const volatile unsigned char*)mb->x;
        for (int i = 0; i < E * 4; ++i) { h ^= (uint64_t)b[i]; h *= 1099511628211ull; }
        *out = h;
    }

    __global__ void mg_swiglu_sh_kernel(const float* g, const float* u, float* h, int fe) {
        const int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= fe) return;
        const float gv = g[i];
        // identical expression to the host path (silu(g) = g * (1/(1+expf(-g))))
        h[i] = (gv * (1.0f / (1.0f + expf(-gv)))) * u[i];
    }

    // combine: acc = k-ascending sum of parts*topw, then + sigmoid(gate_dot)
    // * shared row (the engine's own order, native_moe.cu).
    __global__ void mg_combine_kernel(const float* parts, const float* topw,
        const float* shlogit, const float* shared, float* out, int k, int e_n) {
        const int col = (int)blockIdx.x * blockDim.x + threadIdx.x;
        if (col >= e_n) return;
        float sum = parts[col] * topw[0];
        for (int expert = 1; expert < k; ++expert)
            sum += parts[(size_t)expert * e_n + col] * topw[expert];
        const float sg = 1.0f / (1.0f + expf(-shlogit[0]));
        out[col] = sum + shared[col] * sg;
    }

}   // anon

// ---------------- init / tables ----------------
static bool g_vOn = false;

// ---------- FNX_STAGE=1: device-GDN-chain stage fingerprints (diagnostic) ----------
// Bisect the graph-vs-eager divergence INSIDE a GDN layer: the pinned slots
// receive, in stream order, the chain's intermediate buffers (mix output,
// qkv, raw dots, gates, conv, qn, ssm, o, blk). In the capture walk the
// copies become graph nodes, so after the FIRST replay the staging holds
// that replay's values (printed by mg_stage_graph_report). In an eager run
// the same call is a synchronous record at FNX_STAGE_POS and prints with an
// identical line format ("stage e" vs "stage g") for a direct diff.
#define MG_ST_NSLOT 13
#define MG_ST_MAX   16384
static bool   g_stOn = false;
static int    g_stPos = -1;              // eager-side trigger pos
static float* g_stPin = nullptr;         // [MG_ST_NSLOT][MG_ST_MAX] pinned
static int    g_stN[MG_ST_NSLOT];        // recorded sizes (0 = none)
static bool   g_stGraphRec = false;      // a captured record awaits report
static int    g_stGL = -1, g_stGPos = -1;
    static float* g_vX = nullptr;       // [NL][E]
    static float* g_vXp = nullptr;      // [NL][E] snapshot at the doorbell node
    static uint32_t* g_vSeq = nullptr;  // pinned: device writes mb->seq mirror
    static uint64_t* g_vDbH = nullptr;  // pinned: device FNV of mb->x post-ring
    static uint32_t g_vRing[128];       // ring host computed at walk time
static float* g_vParts = nullptr;   // [NL][MG_MAXK][E]
static float* g_vBlk = nullptr;     // [NL][E]
static float* g_vSho = nullptr;     // [NL][E]
static float* g_vRes = nullptr;     // [NL][g_vResW]
static int32_t* g_vIds = nullptr;   // [NL][MG_MAXK]
static float* g_vW = nullptr;       // [NL][MG_MAXK]
static float* g_vSl = nullptr;      // [NL]
static int g_vResW = 0;
static std::vector<uint8_t> g_vAct;

bool mg_init(const MgInit& in, std::string& err) {
    if (g_mg_ready) return true;
    if (in.NL <= 0 || in.NX <= 0 || in.NU <= 0 || in.NU > MG_MAXK) {
        err = "mg_init: geometry"; return false;
    }
    if (in.E > MG_MAXE) { err = "mg_init: E > MG_MAXE"; return false; }
    const MgInit& c = in;
    // P11-H: capacity covers verify windows too (T*K pick rows in g_mx_o).
    if (!moe_step_ensure(c.E, c.FE, MG_MAXKW)) {
        err = "mg_init: moe_step_ensure failed"; return false;
    }
    const size_t nb = (size_t)in.NL * (size_t)in.NX;
    bool ok = true;
    ok &= cudaMalloc(&g_mg_logits, sizeof(float) * (size_t)in.NX) == cudaSuccess;
    ok &= cudaMalloc(&g_mg_shlogit, sizeof(float)) == cudaSuccess;
    ok &= cudaMalloc(&g_mg_shg, sizeof(float) * (size_t)in.FE) == cudaSuccess;
    ok &= cudaMalloc(&g_mg_shu, sizeof(float) * (size_t)in.FE) == cudaSuccess;
    ok &= cudaMalloc(&g_mg_shh, sizeof(float) * (size_t)in.FE) == cudaSuccess;
    ok &= cudaMalloc(&g_mg_sho, sizeof(float) * (size_t)in.E) == cudaSuccess;
    ok &= cudaMalloc(&g_mg_dts, sizeof(int) * MG_MAXK) == cudaSuccess;
    ok &= cudaMalloc(&g_mg_sx, sizeof(float) * (size_t)in.E) == cudaSuccess;
    ok &= cudaMalloc(&g_dp, sizeof(MgPlan)) == cudaSuccess;
    ok &= cudaMalloc(&g_resG, sizeof(uint64_t) * nb) == cudaSuccess;
    ok &= cudaMalloc(&g_resU, sizeof(uint64_t) * nb) == cudaSuccess;
    ok &= cudaMalloc(&g_resD, sizeof(uint64_t) * nb) == cudaSuccess;
    ok &= cudaHostAlloc((void**)&g_resPairH,
        sizeof(uint64_t) * 4 * (size_t)kMgResPatchCap,
        cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess;
    // staging: three regions, slot stride = the largest class
    const size_t bG = (size_t)c.bytesG, bU = (size_t)c.bytesU, bD = (size_t)c.bytesD;
    if (bG && bU && bD) {
        ok &= cudaMalloc((void**)&g_stgG, bG * MG_NSTG) == cudaSuccess;
        ok &= cudaMalloc((void**)&g_stgU, bU * MG_NSTG) == cudaSuccess;
        ok &= cudaMalloc((void**)&g_stgD, bD * MG_NSTG) == cudaSuccess;
    }
    if (ok) cudaMemset(g_mg_dts, 0, sizeof(int) * MG_MAXK);
    if (bG) { g_mg_bG = bG; g_mg_bU = bU; g_mg_bD = bD; }
    MgMail* mb = nullptr;
    if (ok) ok = cudaHostAlloc((void**)&mb, sizeof(MgMail),
        cudaHostAllocDefault) == cudaSuccess;
    if (ok) {
        std::memset((void*)mb, 0, sizeof(MgMail));
        g_mb = mb;
        if (ok) ok = cudaHostAlloc((void**)&g_stgHp, bG * MG_NSTG, cudaHostAllocDefault) == cudaSuccess;
        if (ok) ok = cudaHostAlloc((void**)&g_stgHu, bU * MG_NSTG, cudaHostAllocDefault) == cudaSuccess;
        if (ok) ok = cudaHostAlloc((void**)&g_stgHd, bD * MG_NSTG, cudaHostAllocDefault) == cudaSuccess;
    }
    // ---- P11-H: verify-window buffers (always sized; the T=1 hot path is
    // structurally separate, so this costs RAM only, never cycles). ----
    if (ok) {
        ok &= cudaMalloc((void**)&g_wIds, sizeof(int32_t) * MG_MAXKW) == cudaSuccess;
        ok &= cudaMalloc((void**)&g_wW, sizeof(float) * MG_MAXKW) == cudaSuccess;
        ok &= cudaMalloc((void**)&g_wLogits,
            sizeof(float) * (size_t)in.NX * VW_MAXT) == cudaSuccess;
        ok &= cudaMalloc((void**)&g_wShl, sizeof(float) * VW_MAXT) == cudaSuccess;
        ok &= cudaMalloc((void**)&g_wShg, sizeof(float) * (size_t)in.FE * VW_MAXT) == cudaSuccess;
        ok &= cudaMalloc((void**)&g_wShu, sizeof(float) * (size_t)in.FE * VW_MAXT) == cudaSuccess;
        ok &= cudaMalloc((void**)&g_wShh, sizeof(float) * (size_t)in.FE * VW_MAXT) == cudaSuccess;
        ok &= cudaMalloc((void**)&g_wSho, sizeof(float) * (size_t)in.E * VW_MAXT) == cudaSuccess;
        ok &= cudaMalloc((void**)&g_dpW, sizeof(MgPlanW)) == cudaSuccess;
    }
    if (ok) {
        MgMailW* mbw = nullptr;
        ok &= cudaHostAlloc((void**)&mbw, sizeof(MgMailW),
            cudaHostAllocDefault) == cudaSuccess;
        if (ok) { std::memset((void*)mbw, 0, sizeof(MgMailW)); g_mbW = mbw; }
    }
    if (!ok) {
        err = "mg_init: allocation failed";
        cudaGetLastError();
        return false;
    }
    g_mg_NL = in.NL; g_mg_NX = in.NX; g_mg_NU = in.NU;
    g_mg_E = in.E; g_mg_FE = in.FE; g_mg_FSH = in.FSH;
    g_mg_ready = true;
    // (verify latch at the END of this function - buffers declared above)
    // FNX_MG_VERIFY=1: one-shot verifier buffers (pinned, allocated HERE -
    // post-pin allocation is forbidden). A refusal only disables the
    // verifier; the graph MoE itself is unaffected.
    static const bool verWant = [] {
        const char* e = getenv("FNX_MG_VERIFY");
        return e && e[0] == '1';
    }();
    if (verWant) {
        const size_t E = (size_t)in.E;
        bool vok = true;
        vok &= cudaHostAlloc((void**)&g_vX, (size_t)in.NL * E * 4, cudaHostAllocDefault) == cudaSuccess;
        vok &= cudaHostAlloc((void**)&g_vXp, (size_t)in.NL * E * 4 * 3, cudaHostAllocDefault) == cudaSuccess;
        std::memset(g_vRing, 0, sizeof(g_vRing));
        vok &= cudaHostAlloc((void**)&g_vSeq, 128 * 4, cudaHostAllocDefault) == cudaSuccess;
        if (vok) std::memset(g_vSeq, 0, 128 * 4);
        vok &= cudaHostAlloc((void**)&g_vDbH, 128 * 8, cudaHostAllocDefault) == cudaSuccess;
        if (vok) std::memset(g_vDbH, 0, 128 * 8);
        vok &= cudaHostAlloc((void**)&g_vParts, (size_t)in.NL * MG_MAXK * E * 4, cudaHostAllocDefault) == cudaSuccess;
        vok &= cudaHostAlloc((void**)&g_vBlk, (size_t)in.NL * E * 4, cudaHostAllocDefault) == cudaSuccess;
        vok &= cudaHostAlloc((void**)&g_vSho, (size_t)in.NL * E * 4, cudaHostAllocDefault) == cudaSuccess;
        vok &= cudaHostAlloc((void**)&g_vIds, (size_t)in.NL * MG_MAXK * 4, cudaHostAllocDefault) == cudaSuccess;
        vok &= cudaHostAlloc((void**)&g_vW, (size_t)in.NL * MG_MAXK * 4, cudaHostAllocDefault) == cudaSuccess;
        vok &= cudaHostAlloc((void**)&g_vSl, (size_t)in.NL * 4, cudaHostAllocDefault) == cudaSuccess;
        if (in.HCn > 0)
            vok &= cudaHostAlloc((void**)&g_vRes,
                (size_t)in.NL * (size_t)in.HCn * E * 4, cudaHostAllocDefault) == cudaSuccess;
        if (vok) {
            g_vOn = true;
            g_vResW = in.HCn > 0 ? (int)in.HCn * (int)in.E : 0;
            g_vAct.assign((size_t)in.NL, 0);
            std::memset(g_vX, 0, (size_t)in.NL * E * 4);
            std::memset(g_vXp, 0, (size_t)in.NL * E * 4 * 3);
            fprintf(stderr, "moe-graph: FNX_MG_VERIFY=1 - record nodes will be captured\n");
        }
        else {
            cudaGetLastError();
            fprintf(stderr, "moe-graph: FNX_MG_VERIFY refused (no pinned room) - verifier off\n");
            g_vOn = false;
        }
    }
    return true;
}

// FNX_STAGE=1: allocate the stage staging (pre-pin rule). The reserve phase
// calls this in BOTH arms so the eager comparison run has it even when
// graph MoE (and therefore mg_init) is off.
bool mg_stage_reserve(std::string& err) {
    if (g_stOn || !(getenv("FNX_STAGE") && getenv("FNX_STAGE")[0] == '1')) return true;
    if (cudaHostAlloc((void**)&g_stPin,
            (size_t)MG_ST_NSLOT * MG_ST_MAX * 4, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        err = "stage staging allocation refused";
        return false;
    }
    g_stOn = true;
    const char* pe = getenv("FNX_STAGE_POS");
    g_stPos = pe ? atoi(pe) : 54;
    fprintf(stderr, "moe-graph: FNX_STAGE=1 - stage fingerprints (eager pos %d)\n", g_stPos);
    return true;
}

bool mg_armed() { return g_mg_ready && g_mg_armed; }
void mg_disarm() { g_mg_armed = false; }

// P11-G2b: patch changed residency cells from the MAPPED pair list, on the
// stream the graph replays on. Faithful port of Strata's res_patch_kernel
// (verify_kernels.cu:662) and its launch shape (verify_kernels.cu:771),
// adapted to our THREE uint64 tables: one record writes one cell triple.
__global__ void mg_res_patch_kernel(uint64_t* __restrict__ G,
    uint64_t* __restrict__ U, uint64_t* __restrict__ D,
    const volatile uint64_t* quads, int n) {
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < n;
        k += gridDim.x * blockDim.x) {
        const int64_t idx = (int64_t)quads[4 * k];
        G[idx] = quads[4 * k + 1];
        U[idx] = quads[4 * k + 2];
        D[idx] = quads[4 * k + 3];
    }
}

uint64_t* mg_res_pairs() { return g_resPairH; }   // room for kMgResPatchCap

bool mg_res_patch(int n, std::string& err) {
    if (!g_mg_armed) { err = "mg_res_patch: not armed"; return false; }
    if (!g_resPairH) { err = "mg_res_patch: no pair buffer"; return false; }
    if (n <= 0) return true;
    mg_res_patch_kernel << <(n + 255) / 256 < 64 ? (n + 255) / 256 : 64,
        256, 0, native_stream() >> > (g_resG, g_resU, g_resD, g_resPairH, n);
    if (cudaGetLastError() != cudaSuccess) { err = "mg_res_patch: launch"; return false; }
    return true;
}

bool mg_res_upload(const uint64_t* resG, const uint64_t* resU,
    const uint64_t* resD, std::string& err) {
    if (!g_mg_ready) { err = "mg_res_upload: not initialized"; return false; }
    const size_t nb = (size_t)g_mg_NL * (size_t)g_mg_NX;
    if (cudaMemcpy(g_resG, resG, sizeof(uint64_t) * nb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_resU, resU, sizeof(uint64_t) * nb, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_resD, resD, sizeof(uint64_t) * nb, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "mg_res_upload: copy failed"; cudaGetLastError(); return false;
    }
    g_mg_armed = true;
    return true;
}

// ---------------- self-check ----------------
// One-entry DEVICE plan (written H2D exactly as the copy node would), run
// through the SAME bounded moe_step_gu_dn launch the graph records. The
// caller byte-compares the row against the proven host path.
bool mg_selftest_pair(int L, int e, int gu_kind, int dn_kind,
    std::vector<float>& row_out, std::string& err) {
    if (!g_mg_armed) { err = "selftest: not armed"; return false; }
    const int idx = L * g_mg_NX + e;
    uint64_t g = 0, u = 0, d = 0;
    if (cudaMemcpy(&g, g_resG + idx, 8, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(&u, g_resU + idx, 8, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(&d, g_resD + idx, 8, cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "selftest: table read"; return false;
    }
    if (!g || !u || !d) { err = "selftest: pair not resident"; return false; }
    static std::vector<float> xs;
    if (xs.size() != (size_t)g_mg_E) xs.assign((size_t)g_mg_E, 0.f);
    // the x row lives in the pre-pin reserve (mg_init): NO allocation here,
    // post-pin cudaMallocs are forbidden (docs/Lazy_Allocs.md).
    if (!g_mg_sx) { err = "selftest: no x buffer"; return false; }
    float* d_x = g_mg_sx;
    xs[3] = 1.f;   // one-hot: the cache self-check's input
    if (cudaMemcpy(d_x, xs.data(), sizeof(float) * (size_t)g_mg_E,
        cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "selftest: x copy"; cudaGetLastError(); return false;
    }
    MgPlan pl;
    std::memset(&pl, 0, sizeof(pl));
    pl.nres = 1; pl.nstg = 0;
    pl.pr[0] = g; pl.pu[0] = u; pl.pd[0] = d;
    pl.dres[0] = 0; pl.isgpu[0] = 1;
    if (cudaMemcpy(g_dp, &pl, sizeof(MgPlan), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "selftest: plan copy"; cudaGetLastError(); return false;
    }
    // ONE bounded entry through the graph launch: fixed grid (MG_MAXK), the
    // device plan bounds it (ncols), dsts routes the row.
    if (!moe_step_gu_dn(MG_MAXK, (const size_t*)g_dp->pr, (const size_t*)g_dp->pu,
        (const size_t*)g_dp->pd, g_mg_dts, d_x, g_mg_E, g_mg_FE,
        gu_kind, dn_kind, &g_dp->nres, g_dp->dres)) {
        err = "selftest: moe_step refused"; return false;
    }
    row_out.assign((size_t)g_mg_E, 0.f);
    const bool okc = cudaMemcpy(row_out.data(), moe_step_o_dev(),
        sizeof(float) * (size_t)g_mg_E, cudaMemcpyDeviceToHost) == cudaSuccess;
    // g_mg_sx is a permanent pre-pin reservation - never freed here.
    if (!okc) { err = "selftest: row read"; return false; }
    return true;
}

// ---------------- host service protocol ----------------
bool mg_token_begin(std::string& err) {
    if (!g_mg_armed) { err = "mg_token_begin: not armed"; return false; }
    ++g_mg_seq;
    g_mb->seq = g_mg_seq;            // pinned write before the launch
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return true;
}

uint32_t mg_ring(int L) { return mg_ring_of(g_mg_seq, L); }

int mg_svc_arrive(int L, std::string& err) {
    const uint32_t ring = mg_ring(L);
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    auto lastq = t0;
    for (;;) {
        if (g_mb->flagE) {
            const unsigned fe = (unsigned)g_mb->flagE;
            err = "mg_svc_arrive: wait timeout L" +
                std::to_string((int)(fe >> 8) - 1) + " phase " +
                ((fe & 1u) ? "A" : (fe & 2u) ? "B" : (fe & 4u) ? "R" : "?") +
                " (flagE=0x" + std::to_string(fe) + ")";
            fprintf(stderr, "mg_mb: L%d ring=%u seq=%u doorbell=%u skipw=%u "
                "flagA=%u flagB=%u flagR=%u nres=%d nstg=%d\n", L, ring,
                (unsigned)g_mb->seq, (unsigned)g_mb->doorbell, (unsigned)g_mb->skipw,
                (unsigned)g_mb->flagA, (unsigned)g_mb->flagB, (unsigned)g_mb->flagR,
                (int)g_mb->plan.nres, (int)g_mb->plan.nstg);
            return -1;
        }
        if (g_mb->skipw == ring) return 0;
        if (g_mb->doorbell == ring) return 1;
        if (g_mb->doorbell > ring) {
            // A LATER layer's doorbell already rang: this layer's wait nodes
            // were skipped by the device (all picks resident), so the graph
            // passed it without host help. The ring sequence is monotonic
            // within and across tokens, so > ring can only mean "passed".
            return 0;
        }
        const auto now = clk::now();
        // Strata session_loop rule (its rounds 195/287, graph.cpp note): on
        // this driver class a device write to mapped pinned memory becomes
        // host-visible only after a driver call - fence alone is NOT enough,
        // and throttling the per-poll driver call breaks correctness. So
        // EVERY spin iteration enters the driver (their cudaEventQuery ==
        // our cudaStreamQuery).
        // FIXED 12-24: the "graph ended" stream-idle heuristic was WRONG.
        // The launch happens on HostGraphLaunch's worker thread; an idle
        // stream during the first microseconds says nothing (seq3/L1
        // failures 15:19/15:27/15:33: mailbox showed the segment simply had
        // not been enqueued yet when we declared the graph dead). The graph
        // cannot hang unobserved: every wait node inside it is BOUNDED
        // (flagE on timeout) and every reached layer writes its ring counter
        // into the same pinned mailbox we are spinning on. So the mailbox
        // itself is the only completion evidence; the deadline below is the
        // only failure path. The driver call stays every iteration (Strata
        // session_run rounds 195/287: mapped pinned writes reach the host
        // promptly only around driver activity).
        (void)cudaStreamQuery(native_stream());
        if (now - t0 >= std::chrono::seconds(25)) {
            err = "mg_svc_arrive: timeout waiting for layer " + std::to_string(L) +
                " (never reached by the graph or launch failed)";
            fprintf(stderr, "mg_mb: L%d ring=%u seq=%u doorbell=%u skipw=%u "
                "flagA=%u flagB=%u flagR=%u nres=%d nstg=%d\n", L, ring,
                (unsigned)g_mb->seq, (unsigned)g_mb->doorbell, (unsigned)g_mb->skipw,
                (unsigned)g_mb->flagA, (unsigned)g_mb->flagB, (unsigned)g_mb->flagR,
                (int)g_mb->plan.nres, (int)g_mb->plan.nstg);
            return -1;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
    }
}

const int32_t* mg_svc_ids() { return g_mb->ids; }
const float* mg_svc_w() { return g_mb->w; }
const float* mg_svc_x() { return g_mb->x; }
float* mg_svc_row(int pick) {
    return &g_mb->rows[pick][0];
}
MgPlan* mg_plan_host() { return &g_mb->plan; }

bool mg_svc_raise(int L, MgFlag f, std::string& err) {
    if (!g_mg_armed) { err = "mg_svc_raise: not armed"; return false; }
    const uint32_t ring = mg_ring(L);
    std::atomic_thread_fence(std::memory_order_release);   // payload first
    (void)f;   // MG_A is the only flag (session_run_token raises one per layer)
    g_mb->flagA = ring;
    return true;
}

// ---------------- staged tier ----------------
int mg_stage_slots() { return (g_stgG && g_stgU && g_stgD) ? MG_NSTG : 0; }

uint64_t mg_stage_addr(int slot, int part) {
    if (slot < 0 || slot >= MG_NSTG) return 0;
    switch (part) {
    case 0: return (uint64_t)(uintptr_t)(g_stgG + (size_t)slot * g_mg_bG);
    case 1: return (uint64_t)(uintptr_t)(g_stgU + (size_t)slot * g_mg_bU);
    default: return (uint64_t)(uintptr_t)(g_stgD + (size_t)slot * g_mg_bD);
    }
}

// The service writes these pinned mirrors with plain memcpy; the in-graph
// mg_stagecopy_kernel moves them into the device slots after wait(flagA)
// (Strata session_run_token shape: the host never issues a copy mid-token).
int mg_stage_hbuf(int slot, int part, char** out) {
    if (slot < 0 || slot >= MG_NSTG || part < 0 || part > 2 || !out) return 1;
    const char* base = (part == 0) ? g_stgHp : (part == 1) ? g_stgHu : g_stgHd;
    if (!base) return 2;
    const size_t stride = (part == 0) ? g_mg_bG : (part == 1) ? g_mg_bU : g_mg_bD;
    *out = (char*)base + (size_t)slot * stride;
    return 0;
}



bool mg_ok(std::string& err) {
    if (!g_mg_armed) return true;
    if (g_mb->flagE) {
        err = "graph-moe: in-graph wait timed out (flagE=" +
            std::to_string((unsigned)g_mb->flagE) + ")";
        g_mb->flagE = 0;
        return false;
    }
    return true;
}

// ---------------- capture-time recorders ----------------
float* mg_logits() { return g_mg_logits; }
float* mg_shlogit() { return g_mg_shlogit; }
float* mg_shg() { return g_mg_shg; }
float* mg_shu() { return g_mg_shu; }
float* mg_shh() { return g_mg_shh; }
float* mg_sho() { return g_mg_sho; }

bool mg_resplan_pub(int L, const float* d_x) {
    if (!g_mg_armed || !d_x) return false;
    const int32_t* ids = native_router_dev_ids();
    const float* w = native_router_dev_weights();
    if (!ids || !w) return false;
    mg_resplan_kernel << <1, 32, 0, native_stream() >> > (g_mb, g_dp,
        ids, g_resG, g_resU, g_resD, g_mg_NX, L, g_mg_NU, g_mg_NL);
    if (cudaGetLastError() != cudaSuccess) return false;
    // doorbell: publish ids/weights/x to the mailbox (no-op when skipped).
    mg_doorbell_kernel << <1, 256, 0, native_stream() >> > (g_mb, ids, w, d_x,
        g_mg_NU, (int)g_mg_E, L, g_mg_NL, g_vOn ? &g_vSeq[L] : nullptr);
    return cudaGetLastError() == cudaSuccess;
}

bool mg_moe_tiers(int L, const float* d_x, int gu_kind, int dn_kind) {
    if (!g_mg_armed || !d_x) return false;
    (void)d_x;   // the GEMVs take x via moe_step_gu_dn below; the doorbell
    // already published this layer's row in mg_resplan_pub.
    cudaStream_t s = native_stream();
    float* parts = moe_step_o_dev();
    // Strata session_loop order ("the GPU's half goes FIRST, so it runs
    // while the CPU does its half"): the resident GEMVs read the device
    // plan mg_resplan_kernel just wrote (compacted; the skip path already
    // proved these values match the host plan), so they need no flagA.
    // The service thread is doing this layer's staged memcpys + fused_dot
    // rows ON THE CPU right now, overlapping these kernels.
    if (!moe_step_gu_dn(MG_MAXK, (const size_t*)g_dp->pr, (const size_t*)g_dp->pu,
        (const size_t*)g_dp->pd, g_mg_dts, d_x, g_mg_E, g_mg_FE,
        gu_kind, dn_kind, &g_dp->nres, g_dp->dres)) return false;
    // ONE wait per layer (session_run_token shape): the host published the
    // plan, the staged planes (into pinned mirrors) and the CPU rows before
    // raising flagA; everything below is structural ordering, no further
    // host round-trips.
    mg_wait_kernel << <1, 1, 0, s >> > (g_mb, &g_mb->flagA, L, g_mg_NL, MG_EBIT_A);
    if (cudaGetLastError() != cudaSuccess) return false;
    mg_plancopy_kernel << <1, 128, 0, s >> > (g_mb, g_dp, L, g_mg_NL);
    if (cudaGetLastError() != cudaSuccess) return false;
    // staged planes pinned -> device slots (copy_from_mapped equivalent),
    // then the CPU-row copies. Both read the host payload published pre-flag.
    mg_stagecopy_kernel << <(unsigned)MG_MAXK, 256, 0, s >> > (g_mb, g_dp, L, g_mg_NL);
    if (cudaGetLastError() != cudaSuccess) return false;
    mg_rowcopy_kernel << <(unsigned)MG_MAXK, 256, 0, s >> > (g_mb, g_dp,
        parts, (int)g_mg_E, L, g_mg_NL);
    if (cudaGetLastError() != cudaSuccess) return false;
    // staged expert GEMVs (slots now hold the host-published blobs).
    if (!moe_step_gu_dn(MG_MAXK, (const size_t*)g_dp->sr, (const size_t*)g_dp->su,
        (const size_t*)g_dp->sd, g_mg_dts, d_x, g_mg_E, g_mg_FE,
        gu_kind, dn_kind, &g_dp->nstg, g_dp->dstg)) return false;
    return true;
}

bool mg_step_sh_swiglu() {
    if (!g_mg_armed) return false;
    const int blk = 256;
    mg_swiglu_sh_kernel << <(unsigned)((g_mg_FSH + blk - 1) / blk), blk, 0,
        native_stream() >> > (g_mg_shg, g_mg_shu, g_mg_shh, (int)g_mg_FSH);
    return cudaGetLastError() == cudaSuccess;
}

bool mg_step_combine(float* d_blk, const float* topw) {
    if (!g_mg_armed || !d_blk || !topw) return false;
    const int blk = 256;
    mg_combine_kernel << <(unsigned)((g_mg_E + blk - 1) / blk), blk, 0,
        native_stream() >> > (moe_step_o_dev(), topw, g_mg_shlogit, g_mg_sho,
        d_blk, g_mg_NU, (int)g_mg_E);
    return cudaGetLastError() == cudaSuccess;
}

// FNX_MG_VERIFY: the record copies are issued in stream order right after
// each layer's combine, so each replay overwrites the buffers with THAT
// token's values. The host compares the first token only (mg_v_off after
// the report). Buffers are allocated in mg_init (pre-pin rule).
bool mg_verify_on() { return g_vOn; }
void mg_v_off() { g_vOn = false; }

bool mg_record_capture(int L, const float* d_x, const float* d_blk,
    std::string& err) {
    if (!g_vOn) return true;
    if (L < 0 || L >= g_mg_NL || !d_x || !d_blk) { err = "mg_record_capture: range"; return false; }
    const size_t E = (size_t)g_mg_E;
    const size_t base = (size_t)L;
    cudaStream_t s = native_stream();
    bool ok = true;
    ok &= cudaMemcpyAsync(g_vX + base * E, d_x, E * 4,
        cudaMemcpyDeviceToHost, s) == cudaSuccess;
    ok &= cudaMemcpyAsync(g_vParts + base * MG_MAXK * E, moe_step_o_dev(),
        (size_t)g_mg_NU * E * 4, cudaMemcpyDeviceToHost, s) == cudaSuccess;
    ok &= cudaMemcpyAsync(g_vBlk + base * E, d_blk, E * 4,
        cudaMemcpyDeviceToHost, s) == cudaSuccess;
    ok &= cudaMemcpyAsync(g_vSho + base * E, g_mg_sho, E * 4,
        cudaMemcpyDeviceToHost, s) == cudaSuccess;
    ok &= cudaMemcpyAsync(g_vIds + base * MG_MAXK, native_router_dev_ids(),
        (size_t)g_mg_NU * 4, cudaMemcpyDeviceToHost, s) == cudaSuccess;
    ok &= cudaMemcpyAsync(g_vW + base * MG_MAXK, native_router_dev_weights(),
        (size_t)g_mg_NU * 4, cudaMemcpyDeviceToHost, s) == cudaSuccess;
    ok &= cudaMemcpyAsync(g_vSl + L, g_mg_shlogit, 4,
        cudaMemcpyDeviceToHost, s) == cudaSuccess;
    if (!ok) { cudaGetLastError(); err = "mg_record_capture: copy refused"; return false; }
    if ((size_t)L < g_vAct.size()) g_vAct[(size_t)L] = 1;
    return true;
}

bool mg_stage_on() { return g_stOn; }

static void stage_print(int L, int pos, int slot, char tag, const float* v, int n) {
    double s = 0.0, s2 = 0.0;
    for (int i = 0; i < n; ++i) { s += v[i]; s2 += (double)v[i] * v[i]; }
    const double rms = s2 > 0.0 ? std::sqrt(s2 / (double)n) : 0.0;
    fprintf(stderr, "stage %c L%d p%d s%d n=%d sum=%.6e rms=%.6e v0=%.6g v1=%.6g vL=%.6g\n",
        tag, L, pos, slot, n, s, rms,
        n > 0 ? (double)v[0] : 0.0, n > 1 ? (double)v[1] : 0.0,
        n > 0 ? (double)v[n - 1] : 0.0);
}

bool mg_stage_record(int L, int pos, const float* const* bufs, const int* nsz, int cnt) {
    if (!g_stOn || cnt > MG_ST_NSLOT) return true;
    const bool cap = step_capture_active();
    if (!cap && pos != g_stPos) return true;   // eager: only at the target pos
    for (int i = 0; i < cnt; ++i) {
        int n = nsz[i];
        if (n > MG_ST_MAX) n = MG_ST_MAX;
        g_stN[i] = n;
        if (!bufs[i] || n <= 0) return false;
        if (cudaMemcpyAsync(g_stPin + (size_t)i * MG_ST_MAX, bufs[i],
                (size_t)n * 4, cudaMemcpyDeviceToHost, native_stream()) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }
    if (cap) { g_stGraphRec = true; g_stGL = L; g_stGPos = pos; return true; }
    if (cudaStreamSynchronize(native_stream()) != cudaSuccess) { cudaGetLastError(); return false; }
    for (int i = 0; i < cnt; ++i)
        stage_print(L, pos, i, 'e', g_stPin + (size_t)i * MG_ST_MAX, g_stN[i]);
    return true;
}

void mg_stage_graph_report(void) {
    if (!g_stGraphRec) return;
    g_stGraphRec = false;
    for (int i = 0; i < MG_ST_NSLOT; ++i)
        if (g_stN[i] > 0)
            stage_print(g_stGL, g_stGPos, i, 'g', g_stPin + (size_t)i * MG_ST_MAX, g_stN[i]);
}

bool mg_record_res(int L, const float* d_res) {
    if (!g_vOn || !g_vRes || g_vResW <= 0) return true;
    if (L < 0 || L >= g_mg_NL || !d_res) return false;
    if (cudaMemcpyAsync(g_vRes + (size_t)L * (size_t)g_vResW, d_res,
        (size_t)g_vResW * 4, cudaMemcpyDeviceToHost, native_stream())
        != cudaSuccess) { cudaGetLastError(); return false; }
    return true;
}

int mg_v_active(int L) {
    return (g_vOn && L >= 0 && (size_t)L < g_vAct.size() && g_vAct[(size_t)L]) ? 1 : 0;
}
    const float* mg_v_x(int L) { return g_vX + (size_t)L * (size_t)g_mg_E; }
    const float* mg_v_xpre(int L, int slot) {
        return g_vXp + ((size_t)L * 3 + (size_t)slot) * (size_t)g_mg_E;
    }
    uint32_t mg_v_seq(int L) { return g_vSeq[L]; }
    uint32_t mg_v_ring(int L) { return g_vRing[L]; }
    uint32_t mg_seq_now() { return g_mg_seq; }
    uint32_t mg_mb_db() { return g_mb ? g_mb->doorbell : 0u; }

    // P11-G debug: same d_x captured at the doorbell position of the graph
    // (before any tier node). If this differs from the record position the
    // graph mutates the MoE input mid-layer.
    void mg_arm_dbhash(int L) {
        if (!g_vOn || L < 0 || L >= g_mg_NL) return;
        mg_dbhash_kernel << <1, 1, 0, native_stream() >> > (g_mb, &g_vDbH[L], (int)g_mg_E);
    }
    uint64_t mg_v_dbhash(int L) { return g_vDbH[L]; }

    bool mg_record_xpre(int L, const float* d_x, int slot) {
        if (!g_vOn) return true;
        if (L < 0 || L >= g_mg_NL || !d_x || slot < 0 || slot > 2) return false;
        bool ok = cudaMemcpyAsync(g_vXp + ((size_t)L * 3 + (size_t)slot) * (size_t)g_mg_E,
            d_x, (size_t)g_mg_E * 4, cudaMemcpyDeviceToHost, native_stream()) == cudaSuccess;
        // the seq mirror is written by the doorbell kernel into g_vSeq[L];
        // host-side walk-time view for comparison:
        const uint32_t ring = g_mb->seq * (uint32_t)g_mg_NL + (uint32_t)L + 1u;
        g_vRing[L] = ring;   // host-side view at WALK time (frozen-arg check)
        if (!ok) cudaGetLastError();
        return ok;
    }
const int32_t* mg_v_ids(int L) { return g_vIds + (size_t)L * MG_MAXK; }
const float* mg_v_w(int L) { return g_vW + (size_t)L * MG_MAXK; }
const float* mg_v_parts(int L) { return g_vParts + (size_t)L * MG_MAXK * (size_t)g_mg_E; }
const float* mg_v_blk(int L) { return g_vBlk + (size_t)L * (size_t)g_mg_E; }
float mg_v_shlogit(int L) { return g_vSl ? g_vSl[L] : 0.0f; }
const float* mg_v_sho(int L) { return g_vSho + (size_t)L * (size_t)g_mg_E; }
const float* mg_v_res(int L) { return g_vRes + (size_t)L * (size_t)g_vResW; }

// ======================= P11-H: window (verify-width) MoE ====================
// Same protocol as the T=1 path with T*K pick slots; every count is read
// from the device plan at launch, so ONE capture per width serves every
// r. The window never reuses the T=1 mailbox - its own pinned MgMailW.

// Plan a single row's picks. Rows are processed by SEPARATE launches in
// row order; each appends its resident entries after the running count
// (the previous row's kernel already landed on this stream).
__global__ void mg_resplan_w_kernel(MgMailW* mb, MgPlanW* dp,
    const int32_t* __restrict__ idsW,
    const uint64_t* __restrict__ rg, const uint64_t* __restrict__ ru,
    const uint64_t* __restrict__ rd, int NX, int L, int K, int NL,
    int row, int T) {
    if (threadIdx.x >= 32) return;
    const int lane = (int)threadIdx.x;
    const int base = row ? dp->nres : 0;
    int ok = 0; uint64_t g = 0, u = 0, d = 0;
    if (lane < K) {
        const int e = idsW[(size_t)row * K + lane];
        ok = (e >= 0 && e < NX);
        if (ok) {
            const int idx = L * NX + e;
            g = rg[idx]; u = ru[idx]; d = rd[idx];
            ok = (g != 0 && u != 0 && d != 0);
        }
    }
    const unsigned m = __ballot_sync(0xffffffffu, ok);
    if (ok) {
        const int c = base + __popc(m & ((1u << lane) - 1u));
        dp->pr[c] = g; dp->pu[c] = u; dp->pd[c] = d;
        dp->dres[c] = row * K + lane;   // parts row = GLOBAL pick index
        dp->dtsr[c] = row;              // this entry reads row's x
    }
    if (lane == 0) dp->nres = base + __popc(m);
    if (lane >= K || !ok) return;
    dp->isgpu[row * K + lane] = 1;
    if (row != T - 1 || lane != 0) return;
    if (dp->nres != T * K) { mb->skipw = 0u; __threadfence_system(); return; }
    dp->nstg = 0;
    for (int i = 0; i < T * K; ++i) dp->isgpu[i] = 1;
    __threadfence();
    mb->skipw = mg_ring_dev((const MgMail*)mb, NL, L);
    __threadfence_system();
}
// Publish the WHOLE window (ids/w [T*K], x rows [T][E]) then ring.
__global__ void mg_doorbell_w_kernel(MgMailW* mb,
    const int32_t* __restrict__ idsW, const float* __restrict__ wW,
    const float* __restrict__ xW, int K, int E, int L, int NL, int T) {
    const uint32_t ring = mg_ring_dev((const MgMail*)mb, NL, L);
    const int n = T * K + T * E;
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n;
        i += (int)(gridDim.x * blockDim.x)) {
        if (i < T * K) { mb->ids[i] = idsW[i]; mb->w[i] = wW[i]; }
        else {
            const int j = i - T * K; const int r = j / E, c = j - r * E;
            mb->x[r][c] = xW[(size_t)r * E + c];
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        mb->doorbell = ring;
        __threadfence_system();
    }
}
// The two mailbox structs share an IDENTICAL flag-word prefix (seq,
// doorbell, skipw, flagA/B/R/E, pad0), so the shared spin/ring helpers
// apply to both by reinterpret-casting to the T=1 struct. Static proof:
static_assert(offsetof(MgMail, ids) == offsetof(MgMailW, ids),
    "mailbox flag-word prefix must match MgMail");
static_assert(offsetof(MgMail, flagE) == offsetof(MgMailW, flagE),
    "mailbox flag-word prefix must match MgMail");
__global__ void mg_wait_w_kernel(MgMailW* mb, const volatile uint32_t* p,
    int L, int NL, uint32_t ebit) {
    const uint32_t ring = mg_ring_dev((MgMail*)mb, NL, L);
    if (mb->skipw == ring) return;   // device planned everything: no host
    mg_spin_ge(p, ring, (MgMail*)mb, ebit | (uint32_t)((L + 1) << 8));
}
__global__ void mg_plancopy_w_kernel(MgMailW* mb, MgPlanW* dp, int L, int NL) {
    const uint32_t ring = mg_ring_dev((MgMail*)mb, NL, L);
    if (mb->skipw == ring) return;
    const int nw = (int)(sizeof(MgPlanW) / sizeof(unsigned));
    const unsigned* s = (const unsigned*)&mb->plan;
    unsigned* t = (unsigned*)dp;
    for (int i = (int)threadIdx.x; i < nw; i += (int)blockDim.x) t[i] = s[i];
}
__global__ void mg_rowcopy_w_kernel(MgMailW* mb, const MgPlanW* dp,
    float* parts, int E, int L, int NL, int TK) {
    const uint32_t ring = mg_ring_dev((MgMail*)mb, NL, L);
    if (mb->skipw == ring) return;
    const int k = (int)blockIdx.x;
    if (k >= TK || dp->isgpu[k]) return;
    const float* src = mb->rows[k];
    float* dst = parts + (size_t)k * (size_t)E;
    for (int i = (int)threadIdx.x; i < E; i += (int)blockDim.x)
        dst[i] = src[i];
}
__global__ void mg_stagecopy_w_kernel(MgMailW* mb, const MgPlanW* dp,
    int L, int NL) {
    const uint32_t ring = mg_ring_dev((MgMail*)mb, NL, L);
    if (mb->skipw == ring) return;
    const int k = (int)blockIdx.x;
    if (k >= dp->nstg) return;
    const uint64_t srcp[3] = { dp->gh[k], dp->uh[k], dp->dh[k] };
    const uint64_t dstp[3] = { dp->sr[k], dp->su[k], dp->sd[k] };
    const uint32_t bsz[3] = { dp->bG, dp->bU, dp->bD };
    for (int r = 0; r < 3; ++r) {
        if (!srcp[r] || !dstp[r] || (bsz[r] & 15u)) return;
        const uint4* src = (const uint4*)(uintptr_t)srcp[r];
        uint4* dst = (uint4*)(uintptr_t)dstp[r];
        const int n16 = (int)(bsz[r] >> 4);
        for (int i = (int)threadIdx.x; i < n16; i += (int)blockDim.x)
            dst[i] = src[i];
    }
}

// ---------------- window API ----------------
bool mg_w_ready() { return g_mg_armed && g_mbW && g_dpW && g_wIds; }
float* mg_w_ids() { return (float*)g_wIds; }
int32_t* mg_w_ids_i() { return g_wIds; }
float* mg_w_w() { return g_wW; }
float* mg_w_logits() { return g_wLogits; }
float* mg_w_shlogit() { return g_wShl; }
float* mg_w_shg() { return g_wShg; }
float* mg_w_shu() { return g_wShu; }
float* mg_w_shh() { return g_wShh; }
float* mg_w_sho() { return g_wSho; }

bool mg_w_plan(int L, const float* d_x, int T) {
    if (!g_mg_armed || !d_x || L < 0 || L >= g_mg_NL) return false;
    if (T < 1 || T > VW_MAXT) return false;
    cudaStream_t s = native_stream();
    for (int r = 0; r < T; ++r) {
        mg_resplan_w_kernel << <1, 32, 0, s >> > (g_mbW, g_dpW, g_wIds,
            g_resG, g_resU, g_resD, g_mg_NX, L, g_mg_NU, g_mg_NL, r, T);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    const int n = g_mg_NU * T + (int)g_mg_E * T;
    const int nb = (n + 255) / 256;
    mg_doorbell_w_kernel << <(unsigned)nb, 256, 0, s >> > (g_mbW, g_wIds,
        g_wW, d_x, g_mg_NU, (int)g_mg_E, L, g_mg_NL, T);
    return cudaGetLastError() == cudaSuccess;
}

bool mg_w_tiers(int L, const float* d_x, int gu_kind, int dn_kind, int T) {
    if (!g_mg_armed || !d_x || L < 0 || L >= g_mg_NL) return false;
    if (T < 1 || T > VW_MAXT) return false;
    cudaStream_t s = native_stream();
    float* parts = moe_step_o_dev();
    // GPU's half first (device plan already holds every row's residents).
    if (!moe_step_gu_dn(MG_MAXKW, (const size_t*)g_dpW->pr,
        (const size_t*)g_dpW->pu, (const size_t*)g_dpW->pd,
        g_dpW->dtsr, d_x, g_mg_E, g_mg_FE, gu_kind, dn_kind,
        &g_dpW->nres, g_dpW->dres)) return false;
    mg_wait_w_kernel << <1, 1, 0, s >> > (g_mbW, &g_mbW->flagA, L, g_mg_NL,
        MG_EBIT_A);
    if (cudaGetLastError() != cudaSuccess) return false;
    mg_plancopy_w_kernel << <1, 128, 0, s >> > (g_mbW, g_dpW, L, g_mg_NL);
    if (cudaGetLastError() != cudaSuccess) return false;
    mg_stagecopy_w_kernel << <(unsigned)MG_MAXKW, 256, 0, s >> > (g_mbW,
        g_dpW, L, g_mg_NL);
    if (cudaGetLastError() != cudaSuccess) return false;
    mg_rowcopy_w_kernel << <(unsigned)MG_MAXKW, 256, 0, s >> > (g_mbW, g_dpW,
        parts, (int)g_mg_E, L, g_mg_NL, T * g_mg_NU);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (!moe_step_gu_dn(MG_MAXKW, (const size_t*)g_dpW->sr,
        (const size_t*)g_dpW->su, (const size_t*)g_dpW->sd,
        g_dpW->dtsg, d_x, g_mg_E, g_mg_FE, gu_kind, dn_kind,
        &g_dpW->nstg, g_dpW->dstg)) return false;
    return true;
}

bool mg_w_sh_swiglu(int T) {
    if (!g_mg_armed || T < 1 || T > VW_MAXT) return false;
    const int blk = 256;
    const unsigned nb = (unsigned)((g_mg_FSH + blk - 1) / blk);
    cudaStream_t s = native_stream();
    for (int r = 0; r < T; ++r) {
        mg_swiglu_sh_kernel << <nb, blk, 0, s >> > (
            g_wShg + (size_t)r * g_mg_FSH, g_wShu + (size_t)r * g_mg_FSH,
            g_wShh + (size_t)r * g_mg_FSH, (int)g_mg_FSH);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

bool mg_w_combine(int row, float* d_blk, const float* d_topw) {
    if (!g_mg_armed || !d_blk || !d_topw) return false;
    if (row < 0 || row >= VW_MAXT) return false;
    const int blk = 256;
    // parts rows for this window row are the contiguous pick range
    // [row*K, row*K+K) - dres/dstg write pick-indexed rows.
    const float* parts = moe_step_o_dev()
        + (size_t)row * (size_t)g_mg_NU * (size_t)g_mg_E;
    mg_combine_kernel << <(unsigned)((g_mg_E + blk - 1) / blk), blk, 0,
        native_stream() >> > (parts, d_topw, g_wShl + row,
            g_wSho + (size_t)row * g_mg_E, d_blk, g_mg_NU, (int)g_mg_E);
    return cudaGetLastError() == cudaSuccess;
}

// ---- window host service (same ring math, own mailbox) ----
bool mg_w_token_begin(std::string& err) {
    if (!g_mg_armed || !g_mbW) { err = "mg_w_token_begin: not armed"; return false; }
    // P11-H: a failed/replayed step can leave flagE set (in-graph wait
    // timeout); every new window call must start clean.
    g_mbW->flagE = 0;
    ++g_mg_seq;
    g_mbW->seq = g_mg_seq;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return true;
}
// Strata verify (record_window service loop): the window graph is launched
// on a helper thread and its cudaGraphLaunch can hold the driver lock for a
// long time; a per-poll cudaStreamQuery from this thread parks on that lock
// and misses an already-published doorbell (measured 2026-12-25: W>=4
// stalled exactly at the in-graph wait's 20 s cap while db/flagA showed the
// ring published at once). The poll is therefore pure pinned reads + PAUSE,
// with a query at most every 1024 spins AND every 2 ms, and the query goes
// to the LAUNCH OBJECT (non-blocking) whenever one is set.
static std::function<cudaError_t()> g_wq;
void mg_w_set_query(std::function<cudaError_t()> q) { g_wq = std::move(q); }

int mg_w_svc_arrive(int L, std::string& err) {
    if (!g_mbW) { err = "mg_w_svc_arrive: no mailbox"; return -1; }
    const uint32_t ring = mg_ring_of(g_mg_seq, L);
    auto t0 = std::chrono::steady_clock::now();
    auto lastq = t0;
    uint32_t spins = 0;
    for (;;) {
        if (g_mbW->flagE) {
            const unsigned fe = (unsigned)g_mbW->flagE;
            // P11-H: the dump distinguishes "device never reached the
            // layer" (db<ring) from "device waited, host raise invisible"
            // (db>=ring, flagA<ring).
            err = "mg_w_svc_arrive: wait timeout L" +
                std::to_string((int)(fe >> 8) - 1) +
                " (L=" + std::to_string(L) +
                " db=" + std::to_string((unsigned long long)g_mbW->doorbell) +
                " ring=" + std::to_string(ring) +
                " seq=" + std::to_string((unsigned long long)g_mbW->seq) +
                " flagA=" + std::to_string((unsigned long long)g_mbW->flagA) +
                " fe=0x" + [&]{ char b8[9]; sprintf(b8,"%08x",fe); return std::string(b8); }() + ")";
            return -1;
        }
        if (g_mbW->skipw == ring) return 0;
        if (g_mbW->doorbell == ring) return 1;
        if (g_mbW->doorbell > ring) return 0;
        _mm_pause();
        if ((++spins & 1023u) != 0) continue;
        const auto now = std::chrono::steady_clock::now();
        if (now - lastq >= std::chrono::microseconds(2000)) {
            lastq = now;
            // Strata: launch_o->query() while the launch may still sit in
            // cudaGraphLaunch; a plain stream query only as fallback.
            if (g_wq) (void)g_wq();
            else (void)cudaStreamQuery(native_stream());
        }
        if (now - t0 >= std::chrono::seconds(25)) {
            // P11-H: name the FULL mailbox state, not just the symptom.
            err = "mg_w_svc_arrive: layer " + std::to_string(L) +
                " never rang (db=" + std::to_string((unsigned long long)g_mbW->doorbell) +
                " ring=" + std::to_string(ring) +
                " seq=" + std::to_string((unsigned long long)g_mbW->seq) +
                " skipw=" + std::to_string((unsigned long long)g_mbW->skipw) +
                " flagA=" + std::to_string((unsigned long long)g_mbW->flagA) + ")";
            return -1;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
    }
}
const int32_t* mg_w_svc_ids() { return g_mbW->ids; }
const float* mg_w_svc_w() { return g_mbW->w; }
const float* mg_w_svc_x(int row) { return &g_mbW->x[row][0]; }
float* mg_w_svc_row(int pick) { return &g_mbW->rows[pick][0]; }
MgPlanW* mg_w_plan_host() { return &g_mbW->plan; }
bool mg_w_svc_raise(int L, std::string& err) {
    if (!g_mbW) { err = "mg_w_svc_raise: no mailbox"; return false; }
    std::atomic_thread_fence(std::memory_order_release);
    g_mbW->flagA = mg_ring_of(g_mg_seq, L);
    return true;
}
bool mg_w_ok(std::string& err) {
    if (!g_mbW) return true;
    if (g_mbW->flagE) {
        err = "window: in-graph wait timed out (flagE=" +
            std::to_string((unsigned)g_mbW->flagE) + ")";
        g_mbW->flagE = 0;
        return false;
    }
    return true;
}

    }   // namespace cuda
}   // namespace fnx
