// src/cuda/moe_mmq_layer.cu - §23 row 1.2: the prefill MoE layer through the ported
// strata::prefill::mmq (llama.cpp MMQ) kernels - REPLACES the WMMA moe_grouped_layer path.
//
// EXACT moe_grouped_layer contract (gemv_quant.cuh:692): host in/out, experts[] active ids,
// cstart[] cr-row prefix, tok[k] token of cr row k, part_out/rowmap/sw/NU/acc as before.
//
// The walk (docs/MAIN_PLAN_v9 §6.3/§7, Strata src/prefill/prefill.cpp ~6300-6900 staged
// walk adapted to this engine's per-layer call):
//   H2D cur/tok/slot once            quantize_scatter: ONE quantization per token, written
//                                   to its NU expert-order rows (D4, block-major xq)
//   per group of NG experts:         gather-ahead ping-pong: the group's raw GGUF blocks
//                                   (gate|up contiguous, down) are copied on the COPY stream
//                                   while the PREVIOUS group's products run on the compute
//                                   stream (Strata's gather-ahead; the WMMA driver never
//                                   overlapped - a main reason for the 56 t/s floor)
//     gate/up Product (xq -> GU, global row ids=identity, bounds=Bfull+j0)
//     swiglu split (native GGUF: gate rows then up rows -> interleaved=false)
//     quantize(H rows -> Hq)         dn Product (Hq -> Dm at cr rows, local bounds)
//   finish: moe_reduce combine into acc (same kernel/semantics as the grouped driver) or
//   plain D2H of Dm into part_out.
//
// Buffers come from the SAME prefill borrow as the grouped driver (moe_scratch_alloc,
// keyed/reset like moe_grouped_layer) - the slab is only free while the cache is lent.
// The mmq::Context (and its stream-k fixup pool) is created PRE-PIN in moe_mmq_reserve()
// (called from reserve_workspaces): a cudaMalloc after the 44 GiB registration can fail.
//
// Compile flags: IEEE (see fnx_core.vcxproj) - the q8_1 activation contract (row 1.1) must
// hold for the quantize/scatter kernels reached through this TU's header linkage.
#include "gemv_quant.cuh"
#include "moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

namespace fnx {
namespace cuda {

namespace mmq = strata::prefill::mmq;

// GGUF/ggml enum type ids (this engine names types by their numeric GGUF id;
// fixture ffn_gate_exps=18/21/22/23, ffn_down_exps=20/42). The vendored ggml
// enum is NOT included here on purpose - moe_mmq.hpp's API takes plain ints.
constexpr int MQ_IQ3_XXS = 18;

namespace {

constexpr int MQ_NG = 16;   // experts per group (= kGatherGroupMax; matches the WMMA driver's NG)

// ---- per-process state ------------------------------------------------------
mmq::Context* g_mq_ctx = nullptr;          // created in moe_mmq_reserve() (PRE-PIN)
cudaStream_t g_mq_S = nullptr;             // compute stream
cudaStream_t g_mq_C = nullptr;             // copy stream (gather-ahead)
cudaEvent_t g_mq_ev[2] = {};               // copy-done markers, one per parity
cudaEvent_t g_mq_done[2] = {};             // compute-done markers: a parity buffer
                                           // may be refilled only after its group's
                                           // compute finished
bool g_mq_ev_created = false;

// grow-only device regions from the prefill borrow; keyed exactly like g_gl_*
struct MqRegions {
    uint8_t* G[2] = {};      // NG x [gate|up] blocks
    uint8_t* D[2] = {};      // NG x down blocks
    int32_t* Bh[2] = {};     // (NG+1) group-relative down bounds
    float* Cu = nullptr;     // T x E activations (host copy)
    int32_t* Tk = nullptr;   // tok[ncr]
    int32_t* Slot = nullptr; // slot[t*NU+j] = cr row of token t's j-th row (inverse of tok)
    int32_t* Bfull = nullptr;// cstart[n_experts+1] (device)
    int32_t* IDT = nullptr;  // identity table, ids_rows entries
    uint8_t* Xq = nullptr;   // q8_bytes(ncr, E)
    float* GU = nullptr;     // ncr x 2FE
    float* H = nullptr;      // ncr x FE
    uint8_t* Hq = nullptr;   // q8_bytes(ncr, FE)
    float* Dm = nullptr;     // ncr x E, cr order
    float* RdA = nullptr;    // T x E acc staging (combine)
    uint64_t* RdR = nullptr; // T*NU rowmap
    float* RdW = nullptr;    // T*NU weights
};
MqRegions g_mq;
bool g_mq_ready = false;
int64_t g_mq_T = -1, g_mq_ncr = -1, g_mq_ebg = -1, g_mq_ebd = -1;
int64_t g_mq_idt_rows = 0;

// host staging for the combine D2H (host memory; no VRAM)
float* g_mq_host = nullptr;
size_t g_mq_host_cap = 0;

// ---- pinned staging for weight gather (root cause, 2026-12-28) --------------
// The expert arena can only cudaHostRegister 44.00 GiB of the 50.29 GB expert
// tensors (WDDM pin budget, plan §1.1b). Layers above that point are PAGEABLE
// host memory, and async H2D from pageable memory FAILS on this process
// (MEASURED: cudaMemcpyAsync -> cudaErrorInvalidValue at e=213 of L34; the
// WMMA path's old logs show the same as "out of memory"). Fix: if a group's
// sources are not fully inside the registered range, memcpy them into this
// PINNED staging (host->host, always legal) and async-copy from staging.
uint8_t* g_stage[2] = {};           // per-parity, same lifetime as G[par]/D[par]
size_t g_stage_cap = 0;

bool mq_stage_reserve(int64_t E, int64_t FE) {
    if (g_stage[0]) return true;
    // worst case over THIS model's quant ids (fixture: gu 18/21/22/23, dn 20/42)
    const int gts[] = {18, 20, 21, 22, 23, 42};
    size_t ebg = 0, ebd = 0;
    for (int t : gts) {
        ebg = std::max(ebg, mmq::matrix_bytes(t, 2 * FE, E));
        ebd = std::max(ebd, mmq::matrix_bytes(t, E, FE));
    }
    const size_t cap = (size_t)MQ_NG * (ebg + ebd);
    for (int i = 0; i < 2; ++i)
        if (cudaHostAlloc((void**)&g_stage[i], cap, cudaHostAllocDefault) != cudaSuccess)
            return false;
    g_stage_cap = cap;
    std::fprintf(stderr, "moe mmq: pinned staging %zu B x2 (gather path)\n", cap);
    return true;
}

// true when [p,p+n) lies fully inside the arena's REGISTERED host range.
// Unset range (no arena) => false: staging is always legal, direct async is not.
bool src_registered(const void* p, size_t n) {
    const void* lo = nullptr; size_t bytes = 0;
    get_pinned_limit(&lo, &bytes);
    if (!lo || !bytes) return false;
    const uintptr_t a = (uintptr_t)p, b = a + n, l = (uintptr_t)lo, h = l + bytes;
    return a >= l && b <= h;
}

bool mq_host_stage(size_t floats) {
    if (floats <= g_mq_host_cap) return true;
    free(g_mq_host);
    g_mq_host = (float*)malloc(floats * 4);
    g_mq_host_cap = g_mq_host ? floats : 0;
    return g_mq_host != nullptr;
}

bool mq_stream_ev() {
    if (g_mq_ev_created) return true;
    if (!g_mq_S && cudaStreamCreateWithFlags(&g_mq_S, cudaStreamNonBlocking) != cudaSuccess) return false;
    if (!g_mq_C && cudaStreamCreateWithFlags(&g_mq_C, cudaStreamNonBlocking) != cudaSuccess) return false;
    for (int i = 0; i < 2; ++i) {
        if (!g_mq_ev[i] && cudaEventCreateWithFlags(&g_mq_ev[i], cudaEventDisableTiming) != cudaSuccess) return false;
        if (!g_mq_done[i] && cudaEventCreateWithFlags(&g_mq_done[i], cudaEventDisableTiming) != cudaSuccess) return false;
    }
    g_mq_ev_created = true;
    return true;
}

// moe_reduce_kernel equivalent (gemv_quant.cu:9842): acc[t] += sum_k sw[t*NU+k] * Yd[rowmap[t*NU+k]]
// Duplicated here because the original is file-static in gemv_quant.cu; SAME arithmetic
// (__fmul_rn/__fadd_rn) so the combine is bit-identical to the WMMA path.
__global__ void mq_reduce_kernel(const float* __restrict__ Yd,
        const uint64_t* __restrict__ rm, const float* __restrict__ sw,
        float* __restrict__ acc, int64_t T, int64_t E, int64_t NU) {
    const int64_t total = T * E;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        i < total; i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t t = i / E, e = i - t * E;
        float o = acc[i];
        for (int64_t k = 0; k < NU; ++k) {
            const int64_t sl = t * NU + k;
            const float w = sw[sl];
            const float s = Yd[rm[sl] * (size_t)E + e];
            o = __fadd_rn(o, __fmul_rn(w, s));
        }
        acc[i] = o;
    }
}

}  // namespace

// ---- public: capability gate (forward.cpp call site) ------------------------
bool moe_mmq_supported(int gu_ty, int dn_ty, int64_t E, int64_t FE) {
    if (!mmq::built()) return false;
    // MMQ has no fallback-tile instantiation for the MoE path: w_rows must be a
    // multiple of 128 (Strata's tab_fits rule; fits() also proves a tile fits smem).
    if ((2 * FE) % 128 != 0 || E % 128 != 0) return false;
    return mmq::supported(gu_ty) && mmq::fits(gu_ty, 2 * FE) &&
           mmq::supported(dn_ty) && mmq::fits(dn_ty, E);
}

// ---- public: PRE-PIN reservation (from reserve_workspaces) ------------------
bool moe_mmq_reserve(int64_t E, int64_t FE) {
    if (g_mq_ctx) return true;
    if (!mq_stream_ev()) return false;
    if (!mq_stage_reserve(E, FE)) return false;   // pinned gather staging (PRE-PIN)
    g_mq_ctx = new (std::nothrow) mmq::Context();
    if (!g_mq_ctx) return false;
    // Warm the ggml pool the stream-k fixup will use, while cudaMalloc is still
    // safe: one dummy gate/up product at the real per-layer geometry (n=1, one
    // row) so the pool block sizes match the ones the real launches take.
    const size_t rb = (size_t)mmq::matrix_bytes(MQ_IQ3_XXS, 2 * FE, E);
    std::vector<uint8_t> w(rb, 0);
    void* dw = nullptr; void* dxq = nullptr; void* dgu = nullptr; void* db = nullptr;
    const size_t xqb = mmq::q8_bytes(1, E);
    bool ok = cudaMalloc(&dw, rb) == cudaSuccess && cudaMalloc(&dxq, xqb) == cudaSuccess &&
              cudaMalloc(&dgu, (size_t)(2 * FE) * 4) == cudaSuccess &&
              cudaMalloc(&db, 2 * 4 + 16 * 4) == cudaSuccess;
    if (ok) {
        int32_t bh[2] = {0, 1};
        ok = cudaMemcpy(dw, w.data(), rb, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(db, bh, 8, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (ok) {
        int32_t* bdev = (int32_t*)db;
        int32_t* idt = bdev + 2;
        mmq::iota(idt, 16, 0);
        mmq::quantize((const float*)dw, nullptr, dxq, MQ_IQ3_XXS, (int)E, (int)E, 1, 0, nullptr);
        mmq::Product p;
        p.w = (const uint8_t*)dw; p.type = MQ_IQ3_XXS; p.w_rows = 2 * FE; p.w_cols = E;
        p.expert_bytes = rb; p.n = 1; p.xq = dxq; p.bounds = bdev; p.ids = idt;
        p.total_rows = 1; p.max_rows = 1; p.dst = (float*)dgu; p.ld_dst = 2 * FE;
        g_mq_ctx->run(p, 0);
        ok = cudaStreamSynchronize(0) == cudaSuccess;
    }
    // The dummy above only exercises the SMALL fixup size. Warm the pool's worst
    // case explicitly so no launch can hit a lazy cudaMalloc after the pin (§1.2).
    g_mq_ctx->warm_pools();
    cudaFree(dw); cudaFree(dxq); cudaFree(dgu); cudaFree(db);
    return ok;
}

void moe_mmq_free() {
    delete g_mq_ctx; g_mq_ctx = nullptr;
    // regions live in the shared prefill borrow: moe_scratch_reset() releases them.
    g_mq_ready = false; g_mq_T = g_mq_ncr = g_mq_ebg = g_mq_ebd = -1;
}

// ---- public: one layer, exact moe_grouped_layer contract ---------------------
bool moe_mmq_layer(int gu_ty, int dn_ty, int64_t E, int64_t FE,
    const uint8_t* gbase, const uint8_t* ubase, const uint8_t* dbase,
    int64_t gstride, int64_t ustride, int64_t dstride,
    const int32_t* experts, int n_experts, const int32_t* cstart,
    const float* cur, int T, const int32_t* tok, int64_t ncr,
    float* part_out,
    const uint64_t* rowmap, const float* sw, int64_t NU, float* acc_io) {
    if (!g_mq_ctx || !g_mq_S || !g_mq_C) {
        fprintf(stderr, "moe mmq: not reserved (call moe_mmq_reserve pre-pin)\n");
        return false;
    }
    if (n_experts <= 0 || ncr <= 0 || T <= 0 || NU <= 0) return false;
    if (!cur || !tok || !part_out || !experts || !cstart) return false;
    if (n_experts > 1023) return false;   // Bfull capacity (NX=512 always below)
    if (!moe_mmq_supported(gu_ty, dn_ty, E, FE)) return false;

    const size_t eb_g = (size_t)mmq::matrix_bytes(gu_ty, 2 * FE, E);   // gate|up blocks
    const size_t eb_d = (size_t)mmq::matrix_bytes(dn_ty, E, FE);
    if (!eb_g || !eb_d) return false;
    const int64_t maxr_global_guess = ncr;   // bounds for the ids table sizing

    // ---- borrow (keyed like the grouped driver) ------------------------------
    if (g_mq_ready && (g_mq_T != T || g_mq_ncr != ncr || g_mq_ebg != (int64_t)eb_g ||
                       g_mq_ebd != (int64_t)eb_d)) {
        if (!moe_scratch_reset()) {
            fprintf(stderr, "moe mmq: re-borrow REFUSED (cache owns the slab)\n");
            return false;
        }
        g_mq_ready = false;
    }
    if (!g_mq_ready) {
        MqRegions r{};
        bool ok = true;
        auto tkk = [&](size_t b) -> void* { void* p = moe_scratch_alloc(b); if (!p) ok = false; return p; };
        r.G[0] = (uint8_t*)tkk((size_t)MQ_NG * eb_g);
        r.G[1] = (uint8_t*)tkk((size_t)MQ_NG * eb_g);
        r.D[0] = (uint8_t*)tkk((size_t)MQ_NG * eb_d);
        r.D[1] = (uint8_t*)tkk((size_t)MQ_NG * eb_d);
        r.Bh[0] = (int32_t*)tkk((MQ_NG + 1) * 4);
        r.Bh[1] = (int32_t*)tkk((MQ_NG + 1) * 4);
        r.Cu = (float*)tkk((size_t)T * E * 4);
        r.Tk = (int32_t*)tkk((size_t)ncr * 4);
        r.Slot = (int32_t*)tkk((size_t)ncr * 4);
        // fixed capacity: the active-expert count varies per layer; never
        // re-borrow just because a later layer routes more experts (<= NX).
        r.Bfull = (int32_t*)tkk(1024 * 4);
        const int64_t idt_rows = (int64_t)mmq::mmq_ids_table_rows((uint64_t)ncr, (uint64_t)maxr_global_guess);
        r.IDT = (int32_t*)tkk((size_t)idt_rows * 4);
        r.Xq = (uint8_t*)tkk(mmq::q8_bytes(ncr, E));
        r.GU = (float*)tkk((size_t)ncr * (2 * FE) * 4);
        r.H = (float*)tkk((size_t)ncr * FE * 4);
        r.Hq = (uint8_t*)tkk(mmq::q8_bytes(ncr, FE));
        r.Dm = (float*)tkk((size_t)ncr * E * 4);
        r.RdA = (float*)tkk((size_t)T * E * 4);
        r.RdR = (uint64_t*)tkk((size_t)T * NU * 8);
        r.RdW = (float*)tkk((size_t)T * NU * 4);
        if (!ok) {
            fprintf(stderr, "moe mmq: borrow failed ncr=%lld eb_g=%zu eb_d=%zu\n", (long long)ncr, eb_g, eb_d);
            moe_scratch_reset();
            return false;
        }
        g_mq = r;
        g_mq_T = T; g_mq_ncr = ncr; g_mq_ebg = (int64_t)eb_g; g_mq_ebd = (int64_t)eb_d;
        g_mq_idt_rows = idt_rows;
        g_mq_ready = true;
    }
    if (!mq_host_stage((size_t)std::max<int64_t>((int64_t)T * E, ncr * E))) return false;

    MqRegions& g_mqr = g_mq;

    // ---- slot[] = inverse of tok[] (token t's j-th cr row) ------------------
    // The scatter quantizer writes token t's single quantized row into all of
    // its NU expert-order rows; that needs every token routed EXACTLY NU times
    // (the reduce kernel makes the same assumption - verify, don't trust).
    std::vector<int32_t> cnt((size_t)T, 0);
    std::vector<int32_t> slot_h((size_t)ncr, 0);
    for (int64_t k = 0; k < ncr; ++k) {
        const int32_t t = tok[k];
        if (t < 0 || t >= T) { fprintf(stderr, "moe mmq: bad tok[%lld]=%d\n", (long long)k, t); return false; }
        const int32_t j = cnt[(size_t)t]++;
        if (j >= NU) { fprintf(stderr, "moe mmq: token %d routed %d>NU=%d rows\n", t, j + 1, (int)NU); return false; }
        slot_h[(size_t)t * (size_t)NU + (size_t)j] = (int32_t)k;
    }
    for (int t = 0; t < T; ++t)
        if (cnt[(size_t)t] != (int32_t)NU) {
            fprintf(stderr, "moe mmq: token %d routed %d != NU=%d rows\n", t, cnt[(size_t)t], (int)NU);
            return false;
        }

    // ---- stream order: everything on S_C first, one event, then S_M ---------
    cudaEvent_t evStart = g_mq_ev[0];   // reuse parity events as raw markers here
    bool ok =
        cudaMemcpyAsync(g_mqr.Cu, cur, (size_t)T * E * 4, cudaMemcpyHostToDevice, g_mq_C) == cudaSuccess &&
        cudaMemcpyAsync(g_mqr.Tk, tok, (size_t)ncr * 4, cudaMemcpyHostToDevice, g_mq_C) == cudaSuccess &&
        cudaMemcpyAsync(g_mqr.Slot, slot_h.data(), (size_t)ncr * 4, cudaMemcpyHostToDevice, g_mq_C) == cudaSuccess &&
        cudaMemcpyAsync(g_mqr.Bfull, cstart, ((size_t)n_experts + 1) * 4, cudaMemcpyHostToDevice, g_mq_C) == cudaSuccess;
    ok = ok && cudaEventRecord(evStart, g_mq_C) == cudaSuccess &&
         cudaStreamWaitEvent(g_mq_S, evStart, 0) == cudaSuccess;

    if (ok) {
        mmq::iota(g_mqr.IDT, g_mq_idt_rows, g_mq_S);
        mmq::quantize_scatter(g_mqr.Cu, g_mqr.Slot, g_mqr.Tk, g_mqr.Xq, gu_ty, (int)E, (int)E,
                              (int)T, (int)NU, g_mq_S);
        ok = cudaGetLastError() == cudaSuccess;
    }

    // ---- group loop: gather-ahead ping-pong ---------------------------------
    const int ngroups = (n_experts + MQ_NG - 1) / MQ_NG;
    std::vector<int32_t> bh((size_t)MQ_NG + 1);
    auto issue_copies = [&](int gi) {
        const int j0 = gi * MQ_NG;
        const int nx = std::min(MQ_NG, n_experts - j0);
        const int par = gi & 1;
        cudaStream_t s = g_mq_C;
        // backpressure: this parity buffer held group (gi-2)'s weights; the copy
        // stream must wait for that group's compute or it clobbers live data.
        // FNX: every call here is checked and reported with its exact arguments -
        // an unchecked failure would otherwise surface at the NEXT cudaGetLastError
        // (the stream-k launch check) and be misdiagnosed as a launch failure.
        cudaError_t er = cudaStreamWaitEvent(s, g_mq_done[par], 0);
        if (gi >= 2 && er != cudaSuccess)
            fprintf(stderr, "mmq.copy: waitEvent gi=%d: %s\n", gi, cudaGetErrorName(er));
            // Registered sources DMA directly (fast path). If ANY source of this
            // group is pageable (arena above the 44 GiB pin cap), the whole group
            // goes through pinned staging - async H2D from pageable memory is not
            // reliably possible here (MEASURED: invalid argument at L34+).
            bool stage = false;
            for (int q = 0; q < nx && !stage; ++q) {
                const int32_t e = experts[(size_t)j0 + (size_t)q];
                stage = !src_registered(gbase + (size_t)e * gstride, eb_g / 2) ||
                        !src_registered(ubase + (size_t)e * ustride, eb_g / 2) ||
                        !src_registered(dbase + (size_t)e * dstride, eb_d);
            }
            uint8_t* sg = g_stage[par];
            uint8_t* sd = sg + (size_t)MQ_NG * eb_g;
            for (int q = 0; q < nx; ++q) {
                const int32_t e = experts[(size_t)j0 + (size_t)q];
                const uint8_t* gs = gbase + (size_t)e * gstride;
                const uint8_t* us = ubase + (size_t)e * ustride;
                const uint8_t* ds = dbase + (size_t)e * dstride;
                if (!stage) {
                    // gate|up contiguous: two adjacent copies into one expert block
                    er = cudaMemcpyAsync(g_mqr.G[par] + (size_t)q * eb_g, gs,
                                         eb_g / 2, cudaMemcpyHostToDevice, s);
                    if (er != cudaSuccess)
                        fprintf(stderr, "mmq.copy: gate gi=%d e=%d src=%p gbase=%p gstride=%lld n=%zu: %s\n",
                                gi, e, (void*)gs, (void*)gbase, (long long)gstride, eb_g / 2, cudaGetErrorName(er));
                    er = cudaMemcpyAsync(g_mqr.G[par] + (size_t)q * eb_g + eb_g / 2, us,
                                         eb_g / 2, cudaMemcpyHostToDevice, s);
                    if (er != cudaSuccess)
                        fprintf(stderr, "mmq.copy: up gi=%d e=%d src=%p ubase=%p ustride=%lld n=%zu: %s\n",
                                gi, e, (void*)us, (void*)ubase, (long long)ustride, eb_g / 2, cudaGetErrorName(er));
                    er = cudaMemcpyAsync(g_mqr.D[par] + (size_t)q * eb_d, ds,
                                         eb_d, cudaMemcpyHostToDevice, s);
                    if (er != cudaSuccess)
                        fprintf(stderr, "mmq.copy: down gi=%d e=%d src=%p dbase=%p dstride=%lld n=%zu: %s\n",
                                gi, e, (void*)ds, (void*)dbase, (long long)dstride, eb_d, cudaGetErrorName(er));
                } else {
                    std::memcpy(sg + (size_t)q * eb_g, gs, eb_g / 2);
                    std::memcpy(sg + (size_t)q * eb_g + eb_g / 2, us, eb_g / 2);
                    std::memcpy(sd + (size_t)q * eb_d, ds, eb_d);
                }
            }
            if (stage) {
                er = cudaMemcpyAsync(g_mqr.G[par], sg, (size_t)nx * eb_g, cudaMemcpyHostToDevice, s);
                if (er != cudaSuccess)
                    fprintf(stderr, "mmq.copy: staged G gi=%d: %s\n", gi, cudaGetErrorString(er));
                er = cudaMemcpyAsync(g_mqr.D[par], sd, (size_t)nx * eb_d, cudaMemcpyHostToDevice, s);
                if (er != cudaSuccess)
                    fprintf(stderr, "mmq.copy: staged D gi=%d: %s\n", gi, cudaGetErrorString(er));
            }
        // GROUP-relative bounds: this product's xq (Hq) and dst (Dm + r0*E) are
        // indexed from the group's first cr row, unlike the gu product above.
        const int32_t r0h = cstart[(size_t)j0];
        for (int i = 0; i <= nx; ++i) bh[(size_t)i] = cstart[(size_t)j0 + (size_t)i] - r0h;
        er = cudaMemcpyAsync(g_mqr.Bh[par], bh.data(), ((size_t)nx + 1) * 4, cudaMemcpyHostToDevice, s);
        if (er != cudaSuccess) fprintf(stderr, "mmq.copy: bounds gi=%d: %s\n", gi, cudaGetErrorString(er));
        er = cudaEventRecord(g_mq_ev[par], s);
        if (er != cudaSuccess) fprintf(stderr, "mmq.copy: record gi=%d: %s\n", gi, cudaGetErrorString(er));
    };

    if (ok && ngroups > 0) issue_copies(0);
    for (int gi = 0; ok && gi < ngroups; ++gi) {
        if (gi + 1 < ngroups) issue_copies(gi + 1);   // gather-ahead for the next group
        const int j0 = gi * MQ_NG;
        const int nx = std::min(MQ_NG, n_experts - j0);
        const int par = gi & 1;
        ok = cudaStreamWaitEvent(g_mq_S, g_mq_ev[par], 0) == cudaSuccess;
        if (!ok) break;
        const int64_t r0 = cstart[(size_t)j0];
        const int64_t nr = cstart[(size_t)j0 + (size_t)nx] - r0;
        int64_t maxr = 0;
        for (int i = 0; i < nx; ++i)
            maxr = std::max(maxr, (int64_t)cstart[(size_t)j0 + (size_t)i + 1] - (int64_t)cstart[(size_t)j0 + (size_t)i]);
        if (nr <= 0 || maxr <= 0) continue;

        mmq::Product pgu;
        pgu.w = g_mqr.G[par]; pgu.type = gu_ty; pgu.w_rows = 2 * FE; pgu.w_cols = E;
        pgu.expert_bytes = eb_g; pgu.n = nx; pgu.xq = g_mqr.Xq;
        pgu.bounds = g_mqr.Bfull + j0;          // global cr-row bounds into Xq
        pgu.ids = g_mqr.IDT;                    // identity: GU rows = cr rows
        pgu.total_rows = ncr; pgu.max_rows = maxr;
        pgu.dst = g_mqr.GU; pgu.ld_dst = 2 * FE;
        g_mq_ctx->run(pgu, g_mq_S);

        mmq::swiglu(g_mqr.GU + (size_t)r0 * (2 * FE), g_mqr.H + (size_t)r0 * FE, nr, FE,
                    false, g_mq_S);                        // native GGUF layout: gate|up blocks

        mmq::quantize(g_mqr.H + (size_t)r0 * FE, nullptr, g_mqr.Hq, dn_ty, (int)FE, (int)FE,
                      nr, g_mq_S, nullptr);

        mmq::Product pdn;
        pdn.w = g_mqr.D[par]; pdn.type = dn_ty; pdn.w_rows = E; pdn.w_cols = FE;
        pdn.expert_bytes = eb_d; pdn.n = nx; pdn.xq = g_mqr.Hq;
        pdn.bounds = g_mqr.Bh[par];                       // group-relative (Hq is local)
        pdn.ids = g_mqr.IDT;                              // identity: Dm rows = cr rows
        pdn.total_rows = nr; pdn.max_rows = maxr;
        pdn.dst = g_mqr.Dm + (size_t)r0 * E; pdn.ld_dst = E;
        g_mq_ctx->run(pdn, g_mq_S);

        // group's weights are consumed: release the parity buffer to the copies
        cudaEventRecord(g_mq_done[par], g_mq_S);
        ok = cudaGetLastError() == cudaSuccess;
    }

    // ---- finish: same combine as the grouped driver --------------------------
    if (ok && acc_io && rowmap && sw && NU > 0) {
        ok = cudaMemcpyAsync(g_mqr.RdA, acc_io, (size_t)T * E * 4, cudaMemcpyHostToDevice, g_mq_S) == cudaSuccess &&
             cudaMemcpyAsync(g_mqr.RdR, rowmap, (size_t)T * NU * 8, cudaMemcpyHostToDevice, g_mq_S) == cudaSuccess &&
             cudaMemcpyAsync(g_mqr.RdW, sw, (size_t)T * NU * 4, cudaMemcpyHostToDevice, g_mq_S) == cudaSuccess;
        if (ok) {
            const int nb = (int)std::min<int64_t>(((int64_t)T * E + 255) / 256, 65535);
            mq_reduce_kernel<<<nb, 256, 0, g_mq_S>>>(g_mqr.Dm, g_mqr.RdR, g_mqr.RdW, g_mqr.RdA,
                                                     T, E, NU);
            ok = cudaGetLastError() == cudaSuccess;
        }
        if (ok) ok = cudaMemcpyAsync(g_mq_host, g_mqr.RdA, (size_t)T * E * 4,
                                     cudaMemcpyDeviceToHost, g_mq_S) == cudaSuccess;
        if (ok) ok = cudaStreamSynchronize(g_mq_S) == cudaSuccess;
        if (ok) memcpy(acc_io, g_mq_host, (size_t)T * E * 4);
    } else if (ok) {
        ok = cudaMemcpyAsync(g_mq_host, g_mqr.Dm, (size_t)ncr * E * 4, cudaMemcpyDeviceToHost, g_mq_S) == cudaSuccess;
        if (ok) ok = cudaStreamSynchronize(g_mq_S) == cudaSuccess;
        if (ok) memcpy(part_out, g_mq_host, (size_t)ncr * E * 4);
    }
    if (!ok) fprintf(stderr, "moe mmq: layer failed (last err=%s)\n", cudaGetErrorString(cudaGetLastError()));
    return ok;
}

}  // namespace cuda
}  // namespace fnx
