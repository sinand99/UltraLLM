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
//     sub-ranges: a group wider than the scratch cap runs as row slices
//       (PF_GROUP_SCRATCH, Strata prefill.cpp:2131-2166/6109-6116): GU/H/Hq hold
//       ONE slice's rows, not the chunk's; xq base shifts, bounds/dst ids are
//       slice-relative. Dm keeps every cr row (two borrow segments at big T).
//     gate/up Product (xq base+rs -> GU local rows, slice bounds, ids=identity)
//     swiglu split (native GGUF: gate rows then up rows -> interleaved=false)
//     quantize(H rows -> Hq)         dn Product (Hq -> Dm slab at cr rows)
//   finish: moe_reduce combine into acc (same kernel/semantics as the grouped
//   driver, run per Dm slab - same per-element order) or plain D2H of Dm.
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
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <thread>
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
constexpr int MQ_MAXE = 1023; // host expert-table capacity (same bound the entry check uses)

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
    uint8_t* RS[2] = {};     // NG x BLOB [gate|up|down] device ring slots (T3 v2).
                             // The H2D target of the issuer's per-expert copies -
                             // Strata's m.stage_dev (prefill.cpp:6568). The gather
                             // kernel reads ONLY these DEVICE slots: a kernel must
                             // never read host memory here (the 44 GiB
                             // cudaHostRegister'd arena is DMA-visible only -
                             // reading it from a kernel = illegal access, the
                             // 2026-12-29 T3-v1 crash).
    uint8_t* G[2] = {};      // NG x [gate|up] blocks
    uint8_t* D[2] = {};      // NG x down blocks
    int32_t* Bh[2] = {};     // (NG+1) bounds relative to the CURRENT down part
                             // (down reads the part's own Hq)
    int32_t* Bfull = nullptr;// ABSOLUTE cstart table (n_experts+1 ints): gate/up
                             // reads the FULL Xq and indexes rows absolutely
    float* Cu = nullptr;     // T x E activations (host copy)
    int32_t* Tk = nullptr;   // tok[ncr]
    int32_t* Slot = nullptr; // slot[t*NU+j] = cr row of token t's j-th row (inverse of tok)
    int32_t* IDT = nullptr;  // identity table, ids_rows entries
    uint8_t* Xq = nullptr;   // q8_bytes(ncr, E) - EVERY row (Strata prefill.cpp:2255:
                             // "Xq keeps every row (gate/up reads the layer's rows)")
    float* GU = nullptr;     // cap x 2FE  (PF_GROUP_SCRATCH: one group's rows)
    float* H = nullptr;      // cap x FE
    uint8_t* Hq = nullptr;   // q8_bytes(cap, FE)
    float* Dm = nullptr;     // rows_a x E, cr order. Dm keeps the FULL row count
                             // (Strata :7098 keeps ONE combine); the SEGMENT split:
                             // the borrow cannot serve > 256 MB in one segment, so
                             // rows >= rows_a live in DmB and reduce runs per slab.
    float* DmB = nullptr;    // (ncr - rows_a) x E, or null
    float* RdA = nullptr;    // T x E acc staging (combine)
    uint64_t* RdR = nullptr; // T*NU rowmap
    float* RdW = nullptr;    // T*NU weights
};
MqRegions g_mq;
bool g_mq_ready = false;
// T6: generation of the bump allocator when the regions were carved. A
// borrow-mark rewind (moe_scratch_reset with the T6 mark, or a slab
// release) invalidates them -> force a re-borrow on the next call.
uint64_t g_mq_gen = 0;
int64_t g_mq_T = -1, g_mq_ncr = -1;
int64_t g_mq_idt_rows = 0;
int64_t g_mq_cap = 0;        // group-scratch row cap (group_cap_rows below)
int64_t g_mq_dm_a = 0;       // Dm rows in slab A (slab B holds ncr - g_mq_dm_a)

// PF_GROUP_SCRATCH row cap. VERBATIM port of Strata prefill.cpp:2156-2162:
//   "the rows one group's scratch holds: T (a single expert's most) plus three
//   times a group's average". avg uses the LAYER'S ACTIVE expert count (their
//   m.g->n_expert, :2802) - we see it as n_experts at first borrow. Groups
//   that still exceed the cap run as sub-ranges (:6109-6116), so a too-small
//   cap costs launches, never correctness. STRATA_PF_GROUP_CAP test knob ->
//   FNX_MQ_CAP here (owner rule: port, don't invent).
int64_t group_cap_rows(int64_t T, int n_experts, int NU) {
    static const int64_t forced = [] {
        const char* v = std::getenv("FNX_MQ_CAP"); return v ? (int64_t)std::atoll(v) : 0;
    }();
    if (forced > 0) return std::max<int64_t>(forced, T);
    const int64_t avg = T * (int64_t)NU * MQ_NG / std::max<int>(n_experts, 1);
    return (T + 3 * avg + 63) / 64 * 64;
}
// ---- FNX_DIAG=N: per-layer walk witness lines (owner 2026-12-30) -----------
// The DIRECT=0 crash hunt (2026-12-30, 0xc0000005 in the dmask counter loop)
// was won by these lines + the Windows crash-event fault offset. Kept behind
// the same DIAG gate gemv_quant.cu uses (fnx_diag_on), so normal runs stay
// quiet and a hung/crashed walk is one env-var away from self-explaining.
static bool mmq_diag_on() {
    static const bool v = [] {
        const char* e = std::getenv("FNX_DIAG");
        return e && *e && std::atoi(e) > 0;
    }();
    return v;
}

// ---- T4 resident-direct (FNX_MQ_DIRECT, plan §6.3 item 4) -------------------
// Port of MmqPlan.direct/d_over (Strata prefill.cpp:2070-2093), per layer type
// pair: the pointer-table MMQ must cover both products, gate/up must read
// nothing past its matrix, and the down over-read must fit the slot guard
// (kSlotGuard, reserved by moe_down_alloc3 at cache fill). The blob-layout
// conditions (up_off == matrix_bytes/2, down_off == 2*up_off, down == blob
// end) hold STRUCTURALLY here: those are exactly the offsets this driver's
// gather and Products already use, and the cache stores each expert as one
// [gate | up | down] blob. Ineligible pairs keep the full staging path.
// direct_mode() == 1 only: mode 2 is their gather-side A/B reference.
constexpr size_t MQ_TAIL = 4096;   // Strata's MMQ_TAIL (prefill.cpp:1859)
struct MqDirect { int gt = -1, dt = -1; bool ok = false; size_t d_over = 0; };
MqDirect g_mq_dir;
bool mq_direct_ok(int gu_ty, int dn_ty, int64_t E, int64_t FE) {
    if (g_mq_dir.gt != gu_ty || g_mq_dir.dt != dn_ty) {
        g_mq_dir.gt = gu_ty; g_mq_dir.dt = dn_ty;
        g_mq_dir.d_over = mmq::overread_bytes(dn_ty, FE);
        g_mq_dir.ok = mmq::direct_mode() == 1
            && mmq::tab_fits(gu_ty, 2 * FE) && mmq::tab_fits(dn_ty, E)
            && mmq::overread_bytes(gu_ty, E) == 0
            && g_mq_dir.d_over <= mmq::kSlotGuard;
    }
    return g_mq_dir.ok;
}
// host staging for the combine D2H (host memory; no VRAM)
float* g_mq_host = nullptr;
size_t g_mq_host_cap = 0;

// ---- PINNED blob-assembly pool (T3 v2 = Strata's stager stage pool) ---------
// Per parity: MQ_NG contiguous [gate | up | down] packs. The ISSUER thread
// host-memcpys the three GGUF rows of each expert here (legal whether the
// rows are inside the 44 GiB registered range or pageable - async H2D from
// pageable memory FAILS on this process, measured cudaErrorInvalidValue at
// e=213 of L34), then ONE cudaMemcpyAsync per pack streams it into the
// device ring (Strata prefill.cpp:6568 does exactly this two-stage handoff;
// deep_scan: "blobs assembled only when needed (stage pool)").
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
// [r0,r1) = the cr-row range Yd covers. Dm can exceed one 256 MB borrow segment
// (gemv_quant.cu:5919 caps regions at MOE_SEG_SIZE), so rows split into slabs
// A/B and this runs once per slab. The per-(t,e) k-loop order is UNCHANGED
// (range is tested, terms are not reordered) => bit-identical to one pass.
__global__ void mq_reduce_kernel(const float* __restrict__ Yd,
        const uint64_t* __restrict__ rm, const float* __restrict__ sw,
        float* __restrict__ acc, int64_t T, int64_t E, int64_t NU,
        int64_t r0, int64_t r1) {
    const int64_t total = T * E;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        i < total; i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t t = i / E, e = i % E;
        float o = acc[i];
        for (int64_t k = 0; k < NU; ++k) {
            const int64_t sl = t * NU + k;
            const int64_t r = (int64_t)rm[sl];
            if (r < r0 || r >= r1) continue;
            const float w = sw[sl];
            const float s = Yd[(r - r0) * (size_t)E + e];
            o = __fadd_rn(o, __fmul_rn(w, s));
        }
        acc[i] = o;
    }
}

}  // namespace

// exported for forward.cpp: cache-fill guard size + the startup eligibility
// line (Strata prefill.cpp:2089 "reads resident experts in place: N of M
// layers"). NOT in the anonymous namespace above - external linkage.
size_t moe_mmq_slot_guard() { return mmq::direct_slot_guard(); }
bool moe_mmq_direct_eligible(int gu_ty, int dn_ty, int64_t E, int64_t FE) {
    return mq_direct_ok(gu_ty, dn_ty, E, FE);
}

// ---- ONE layout for the MMQ buffers (A3, Strata's mechanism) ---------------
// Strata's Prefill has ONE device layout: relayout() carves EVERY buffer -
// activations AND the MMQ group buffers (prefill.cpp:1671 "the one device
// allocation the layout buffers are carved from") - from one contiguous
// borrow with a pure bump Alloc, and bytes_needed_impl counts the SAME
// sequence ("the one size used by carve, bytes_needed_impl and the three
// places that write the ids", prefill.cpp:1882). The walk never allocates,
// so no second borrower can ever fragment the borrow.
// This is that mechanism: mq_region_run is the ONLY place the MMQ buffer
// sizes are computed. Count mode prices the layout for the planner and the
// lend (Strata bytes_needed/need_p); acquire mode carves it inside the
// ws_region layout pass (or, with no region - the 512 arm - as the walk's
// own single borrow). One function, two modes: the price and the carve
// cannot drift, and there is exactly ONE allocation burst per layout.
// ncr = T*NU (every token routes exactly NU rows - entry checks enforce).
struct MqLayout {
    MqRegions r;
    int64_t cap = 0, rows_a = 0, idt_rows = 0;
};
// suballoc/subctx: when the ws_region pass carves the SHARED phase region,
// the MoE set is taken from that region's MoE sub-cursor (Strata's Alloc c
// over the region base, prefill.cpp:2701-2723). null = standalone borrow
// from the slab bump (the 512-arm walk).
static bool mq_region_run(int64_t T, int64_t E, int64_t FE, int64_t NU,
                          bool acquire, size_t* bytes_out, MqLayout* out,
                          void* (*suballoc)(size_t, void*) = nullptr,
                          void* subctx = nullptr) {
    if (T <= 0 || E <= 0 || FE <= 0 || NU <= 0) return false;
    size_t ebg_max = 0, ebd_max = 0;
    for (int t = 0; t < 64; ++t) {
        if (mmq::supported(t)) {
            if (mmq::fits(t, 2 * FE)) {
                const size_t b = (size_t)mmq::matrix_bytes(t, 2 * FE, E);
                if (b > ebg_max) ebg_max = b;
            }
            if (mmq::fits(t, E)) {
                const size_t b = (size_t)mmq::matrix_bytes(t, E, FE);
                if (b > ebd_max) ebd_max = b;
            }
        }
    }
    const int64_t ncr = T * NU;
    const int64_t idt_rows =
        (int64_t)mmq::mmq_ids_table_rows((uint64_t)ncr, (uint64_t)ncr);
    // T4: direct mode forces WHOLE-GROUP ranges - STRATA_PF_GROUP_SCRATCH is
    // refused when MMQ_DIRECT is on for a layer (prefill.cpp:2146: the guard
    // tables are per whole group), so GU/H/Hq hold all ncr rows. Per-layer
    // types are unknown at layout time: direct_mode() is the authority
    // (cap=ncr is also the upper bound of any group_cap_rows, so a layer
    // that turns direct off later still fits).
    const int64_t cap = (mmq::direct_mode() == 1) ? ncr : group_cap_rows(T, MQ_MAXE, (int)NU);
    const int64_t seg_rows = (int64_t)((256ull << 20) / ((size_t)E * 4));
    const int64_t rows_a = std::min<int64_t>(ncr, seg_rows);
    MqRegions r{};
    bool ok = true;
    size_t bytes = 0;
    // ONE taker for both modes: count adds the 256-B-rounded size, acquire
    // asks the pool for exactly the same bytes (moe_scratch_alloc rounds
    // identically). Order = the only order.
    auto take = [&](size_t b) -> void* {
        const size_t nb = (b + 255) & ~(size_t)255;
        if (!acquire) { bytes += nb; return nullptr; }
        // In-region: the region pass sized this cursor first, so suballoc
        // cannot fail; standalone keeps the slab bump (rounds to the same nb).
        void* p = suballoc ? suballoc(nb, subctx) : moe_scratch_alloc(b);
        if (p) bytes += nb; else ok = false;
        return p;
    };
    r.RS[0] = (uint8_t*)take((size_t)MQ_NG * (ebg_max + ebd_max));
    r.RS[1] = (uint8_t*)take((size_t)MQ_NG * (ebg_max + ebd_max));
    r.G[0] = (uint8_t*)take((size_t)MQ_NG * ebg_max + MQ_TAIL);
    r.G[1] = (uint8_t*)take((size_t)MQ_NG * ebg_max + MQ_TAIL);
    r.D[0] = (uint8_t*)take((size_t)MQ_NG * ebd_max + MQ_TAIL);
    r.D[1] = (uint8_t*)take((size_t)MQ_NG * ebd_max + MQ_TAIL);
    r.Bh[0] = (int32_t*)take((MQ_NG + 1) * 4);
    r.Bh[1] = (int32_t*)take((MQ_NG + 1) * 4);
    r.Bfull = (int32_t*)take((MQ_MAXE + 1) * 4);
    r.Cu = (float*)take((size_t)T * E * 4);
    r.Tk = (int32_t*)take((size_t)ncr * 4);
    r.Slot = (int32_t*)take((size_t)ncr * 4);
    r.IDT = (int32_t*)take((size_t)idt_rows * 4);
    r.Xq = (uint8_t*)take(mmq::q8_bytes((size_t)ncr, E));
    r.GU = (float*)take((size_t)cap * (2 * FE) * 4);
    r.H = (float*)take((size_t)cap * FE * 4);
    r.Hq = (uint8_t*)take(mmq::q8_bytes((size_t)cap, FE));
    r.Dm = (float*)take((size_t)rows_a * E * 4);
    r.DmB = ncr > rows_a ? (float*)take((size_t)(ncr - rows_a) * E * 4) : nullptr;
    r.RdA = (float*)take((size_t)T * E * 4);
    r.RdR = (uint64_t*)take((size_t)T * NU * 8);
    r.RdW = (float*)take((size_t)T * NU * 4);
    // Failure unwind belongs to the CALLER: the ws_region pass rewinds its
    // own snapshot (a reset here would cross the region's mark), and the
    // 512-arm walk ends the prompt on this error anyway - the next lend's
    // reset frees the partial layout.
    if (!ok) return false;
    if (bytes_out) *bytes_out += bytes;
    if (out) { out->r = r; out->cap = cap; out->rows_a = rows_a; out->idt_rows = idt_rows; }
    return true;
}

// The layout PRICE (planner scan, lend sizing): count mode of the ONE
// layout function above. Replaces the old hand-written mirror, which was a
// second source of truth and under-counted the sum (A3 runs 5-7).
// A3 selftest guard: is a layout bound (by a region acquire or the walk),
// and for what T?
bool moe_mmq_bound(int64_t* T_out) {
    if (!g_mq_ready) return false;
    if (T_out) *T_out = g_mq_T;
    return true;
}

size_t moe_mmq_borrow_bytes(int64_t T, int64_t E, int64_t FE, int64_t NU) {
    size_t b = 0;
    if (!mq_region_run(T, E, FE, NU, false, &b, nullptr)) return 0;
    return b;
}

// A3: the ws_region layout pass calls this through the registered hook:
// count mode adds the layout to the region price; acquire mode carves it
// right after the activation buffers (one bump, one order) and binds the
// walk's regions, so the walk never allocates for a live region.
bool moe_mmq_region_hook(int64_t T, int64_t E, int64_t FE, int64_t NU,
                        bool acquire, size_t* bytes_out,
                        void* (*suballoc)(size_t, void*), void* subctx) {
    const size_t before = bytes_out ? *bytes_out : 0;
    MqLayout L;
    if (!mq_region_run(T, E, FE, NU, acquire, bytes_out, &L,
                       suballoc, subctx)) return false;
    if (acquire) {
        g_mq = L.r;
        g_mq_T = T; g_mq_ncr = T * NU;
        g_mq_cap = L.cap; g_mq_dm_a = L.rows_a; g_mq_idt_rows = L.idt_rows;
        g_mq_ready = true;
        g_mq_gen = moe_scratch_gen();
        fprintf(stderr, "mmq layout: carved+bound T=%lld (%.1f MB)\n",
            (long long)T,
            (double)((bytes_out ? *bytes_out : 0) - before) / 1e6);
    }
    return true;
}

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
    // A3: the ONE layout taker. The ws_region price/carve pass calls the
    // MMQ layout through this hook, so the planner's price and the region's
    // carve are the same function in the same order (Strata's
    // bytes_needed_impl == relayout sequence).
    mq_region_register(moe_mmq_region_hook);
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

// Strata "mmq-direct n of N" engagement counters (§6.1). File-scope on
// purpose (exported): forward.cpp prints them in the chunk census.
std::atomic<uint64_t> g_mq_direct_pairs{ 0 }, g_mq_total_pairs{ 0 };
void moe_mmq_direct_counts(uint64_t* nd, uint64_t* tot, bool reset) {
    if (reset) {
        *nd = g_mq_direct_pairs.exchange(0);
        *tot = g_mq_total_pairs.exchange(0);
    } else {
        *nd = g_mq_direct_pairs.load();
        *tot = g_mq_total_pairs.load();
    }
}

void moe_mmq_free() {
    delete g_mq_ctx; g_mq_ctx = nullptr;
    // regions live in the shared prefill borrow: moe_scratch_reset() releases them.
    g_mq_ready = false; g_mq_T = g_mq_ncr = -1;
}

// ---- public: one layer, exact moe_grouped_layer contract ---------------------
bool moe_mmq_layer(int gu_ty, int dn_ty, int64_t E, int64_t FE,
    const uint8_t* gbase, const uint8_t* ubase, const uint8_t* dbase,
    int64_t gstride, int64_t ustride, int64_t dstride,
    const int32_t* experts, int n_experts, const int32_t* cstart,
    const uint64_t* resb,
    const float* cur, int T, const int32_t* tok, int64_t ncr,
    float* part_out,
    const uint64_t* rowmap, const float* sw, int64_t NU, float* acc_io) {
    if (mmq_diag_on())
        fprintf(stderr, "mmq walk ENTER T=%lld ncr=%lld\n", (long long)T, (long long)ncr);
    if (!g_mq_ctx || !g_mq_S || !g_mq_C) {
        fprintf(stderr, "moe mmq: not reserved (call moe_mmq_reserve pre-pin)\n");
        return false;
    }
    if (n_experts <= 0 || ncr <= 0 || T <= 0 || NU <= 0) return false;
    if (!cur || !tok || !part_out || !experts || !cstart) return false;
    if (n_experts > 1023) return false;   // host expert-table capacity (NX=512 always below)
    if (!moe_mmq_supported(gu_ty, dn_ty, E, FE)) return false;

    const size_t eb_g = (size_t)mmq::matrix_bytes(gu_ty, 2 * FE, E);   // gate|up blocks
    const size_t eb_d = (size_t)mmq::matrix_bytes(dn_ty, E, FE);
    if (!eb_g || !eb_d) return false;
    // T4 resident-direct (Strata prefill.cpp:6612 + 2070-2093): resb[e] = the
    // DEVICE address of expert e's [gate|up|down] blob in the VRAM cache
    // (0 = not resident); the caller builds it from moe_lookup + moe_down_offset.
    // If the shared borrow was already sized for group-scratch (cap < ncr),
    // direct stays off for this layer: direct needs whole-group ranges and a
    // mid-chunk resize of the shared borrow is not allowed.
    const bool direct = resb != nullptr && mq_direct_ok(gu_ty, dn_ty, E, FE) &&
                        (!g_mq_ready || g_mq_cap >= ncr);
    // Per-expert direct mask (the alignment test of prefill.cpp:6736, done on
    // the host): blob and down_off 16-byte aligned. The cache reserves the
    // kSlotGuard guard at fill when direct_mode() is on (moe_down_alloc3),
    // so guard room is guaranteed for every resb entry.
    std::vector<uint8_t> dmask(direct ? (size_t)n_experts : 0, 0);
    if (direct)
        for (int j = 0; j < n_experts; ++j) {
            const uint64_t bl = resb[(size_t)experts[(size_t)j]];
            dmask[(size_t)j] = (uint8_t)(bl != 0 && ((bl | (uint64_t)eb_g) % 16) == 0);
        }
    // Strata's per-layer engagement counter ("mmq-direct n of N", §6.1):
    // the ONLY proof the direct path actually serves rows. Accumulated per
    // chunk; forward.cpp prints and resets it in the chunk census.
    {
        // CRASH FIX 2026-12-30 (0xc0000005, fault in this loop): dmask is
        // only sized for direct layers; a non-direct layer (FNX_MQ_DIRECT=0
        // or an ineligible type) has data()==nullptr and this loop read
        // nullptr[0..n_experts). nd stays 0 there - the "n of N" census
        // counts engagement, and a non-direct layer never engages direct.
        uint64_t nd = 0;
        if (direct)
            for (int j = 0; j < n_experts; ++j) nd += dmask[(size_t)j];
        g_mq_direct_pairs += nd;
        g_mq_total_pairs += (uint64_t)n_experts;
    }
    if (mmq_diag_on())
        fprintf(stderr, "mmq walk PLAN n_experts=%d ngroups=%d direct=%d cap=%lld\n",
            n_experts, (n_experts + MQ_NG - 1) / MQ_NG,
            direct ? 1 : 0, (long long)(direct ? ncr : group_cap_rows(T, MQ_MAXE, (int)NU)));

    // ---- layout binding (A3, Strata's ONE layout) ---------------------------
    // The MQ buffers belong to the CHUNK LAYOUT: with a live ws_region the
    // layout pass (moe_mmq_region_hook) already carved and bound them - the
    // walk NEVER allocates (Strata's walk reads layout offsets from the one
    // relayout borrow, prefill.cpp:1671). Without a region (the 512 arm)
    // the walk takes the layout itself through the SAME mq_region_run the
    // price counts - a second order of sizes cannot exist. The eb sweep
    // (P3.5 worst-type sizing) lives in mq_region_run now; per-layer eb
    // stays a kernel argument. T6: a mark rewind frees the regions under us
    // - detect by gen.
    if (g_mq_ready && moe_scratch_gen() != g_mq_gen) g_mq_ready = false;
    if (g_mq_ready && (g_mq_T < T || g_mq_ncr < ncr)) {
        // A BIGGER chunk than the bound layout. The split guarantees the
        // first chunk is the biggest, so this cannot happen while the
        // region owns the layout; an unowned borrow (512 arm) takes the
        // bump down and re-takes it.
        if (ws_region_active()) {
            fprintf(stderr, "moe mmq: chunk T=%lld exceeds the bound layout "
                "T=%lld while a region is live\n",
                (long long)T, (long long)g_mq_T);
            return false;
        }
        if (!moe_scratch_reset()) {
            fprintf(stderr, "moe mmq: re-borrow REFUSED (cache owns the slab)\n");
            return false;
        }
        g_mq_ready = false;
    }
    if (!g_mq_ready) {
        if (ws_region_active()) {
            // The layout pass binds the MQ regions at acquire; reaching the
            // walk with a live region and no binding is a contract break.
            fprintf(stderr, "moe mmq: region live but layout not bound\n");
            return false;
        }
        MqLayout L;
        if (!mq_region_run(T, E, FE, NU, true, nullptr, &L)) {
            size_t used_all = 0, cap_all = 0;
            moe_scratch_pool(used_all, cap_all);
            fprintf(stderr, "moe mmq: borrow failed T=%lld ncr=%lld "
                "eb_g=%zu eb_d=%zu pool used %.1f of %.1f MB\n",
                (long long)T, (long long)ncr, eb_g, eb_d,
                (double)used_all / 1e6, (double)cap_all / 1e6);
            moe_scratch_segments();   // per-segment used map (fragmentation)
            return false;             // partial layout freed by the next reset
        }
        g_mq = L.r;
        g_mq_T = T; g_mq_ncr = ncr;
        g_mq_idt_rows = L.idt_rows;
        g_mq_cap = L.cap;      // the range loop's row cap: matches the sizing
        g_mq_dm_a = L.rows_a;  // Dm slab A rows: part split + combine ranges
        g_mq_ready = true;
        g_mq_gen = moe_scratch_gen();   // T6: tie the regions to this bump state
    }
    if (!mq_host_stage((size_t)std::max<int64_t>((int64_t)T * E, ncr * E))) return false;

    MqRegions& g_mqr = g_mq;
    if (mmq_diag_on())
        fprintf(stderr, "mmq walk BORROW ok cap=%lld dm_a=%lld\n",
            (long long)g_mq_cap, (long long)g_mq_dm_a);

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
        true;
    ok = ok && cudaEventRecord(evStart, g_mq_C) == cudaSuccess &&
         cudaStreamWaitEvent(g_mq_S, evStart, 0) == cudaSuccess;

    if (ok) {
        // the ABSOLUTE bounds table: gate/up indexes the full Xq with it
        ok = cudaMemcpyAsync(g_mqr.Bfull, cstart, (size_t)(n_experts + 1) * 4,
                             cudaMemcpyHostToDevice, g_mq_C) == cudaSuccess;
    }
    if (ok) {
        mmq::iota(g_mqr.IDT, g_mq_idt_rows, g_mq_S);
        mmq::quantize_scatter(g_mqr.Cu, g_mqr.Slot, g_mqr.Tk, g_mqr.Xq, gu_ty, (int)E, (int)E,
                              (int)T, (int)NU, g_mq_S);
        ok = cudaGetLastError() == cudaSuccess;
    }
    if (mmq_diag_on())
        fprintf(stderr, "mmq walk QUANT ok ngroups=%d\n", (n_experts + MQ_NG - 1) / MQ_NG);

    // ---- group loop: ISSUER thread + device ring + ONE gather (T3 v2) ------
    // §6.3 item 3, faithful two-stage: host blob assembly (Strata's stager
    // role) -> ONE cudaMemcpyAsync per expert into a DEVICE ring slot
    // (prefill.cpp:6568 stage_one) -> Strata's gather_native_group re-packs
    // the ring into the MMQ tables in ONE launch (moe_helpers.cu:134/157).
    // The dedicated host ISSUER thread does the assembly and issues the
    // copies: "the kernel-issuing thread never blocks behind host blob
    // reads". The gather kernel reads DEVICE memory ONLY - a kernel must
    // never read host memory here (the 44 GiB cudaHostRegister'd arena is
    // DMA-visible, not kernel-readable: the v1 UVA read = illegal access).
    const int ngroups = (n_experts + MQ_NG - 1) / MQ_NG;
    std::vector<int32_t> bh((size_t)MQ_NG + 1);
    std::atomic<int> a_consumed{-1};   // last group whose COMPUTE was launched
    std::atomic<int> a_issued{-1};     // last group whose copies were issued
    std::atomic<bool> a_stop{false};
    auto issue_copies = [&](int gi) {
        const int j0 = gi * MQ_NG;
        const int nx = std::min(MQ_NG, n_experts - j0);
        const int par = gi & 1;
        const size_t blob = eb_g + eb_d;           // ONE contiguous pack
        cudaStream_t s = g_mq_C;
        // backpressure: this ring parity held group (gi-2)'s blobs; the copy
        // stream must wait for that group's COMPUTE (its gather reads the
        // ring, the MMQ reads the tables) or the H2D clobbers live data.
        cudaError_t er = cudaStreamWaitEvent(s, g_mq_done[par], 0);
        if (gi >= 2 && er != cudaSuccess)
            fprintf(stderr, "mmq.copy: waitEvent gi=%d: %s\n", gi, cudaGetErrorName(er));
        // Pool reuse: parity (par) is still read by group (gi-2)'s H2D on
        // this stream; their event is the only safe overwrite point. This
        // wait is legal here - it is the ISSUER thread, not the kernel
        // launcher (Strata's note_async_read contract, expert_source.hpp).
        // Pool reuse: wait for group (gi-2)'s copies to complete. Polled
        // (NOT cudaEventSynchronize) so a stuck wait prints a diagnosis:
        // the DIRECT=0 hang showed a silent freeze is un-debuggable.
        if (gi >= 2) {
            long espins = 0;
            while (cudaEventQuery(g_mq_ev[par]) == cudaErrorNotReady) {
                if (a_stop.load(std::memory_order_acquire)) return;
                if (++espins == 2000000L)
                    fprintf(stderr, "mmq.issuer: WAIT COPIES gi=%d ev=%d\n", gi, par);
                std::this_thread::yield();
            }
        }
        // Blob assembly (Strata's stager role for GGUF-in-place, deep_scan:
        // "blobs assembled only when needed (stage pool)"): the three GGUF
        // rows -> one contiguous [gate | up | down] pack in PINNED host
        // memory. Host memcpy is legal whether the rows are inside the
        // registered range or pageable - no src_registered branch any more.
        uint8_t* hb = g_stage[par];
        // T4: DIRECT experts are NOT staged at all (the consumer reads them in
        // their cache slot) - no host read, no PCIe. The staged ones fill the
        // pool and the ring COMPACTLY (c = ns++, Strata prefill.cpp:6745).
        int ns_g = 0;
        for (int q = 0; q < nx; ++q) {
            // dmask is only sized when direct is on (a non-direct layer - or
            // the FIRST chunk, where the VRAM cache is filled inside this
            // same MoE phase - has an EMPTY vector: never read it then).
            if (direct && dmask[(size_t)j0 + (size_t)q]) continue;
            const int32_t e = experts[(size_t)j0 + (size_t)q];
            uint8_t* dst = hb + (size_t)ns_g * blob;
            std::memcpy(dst, gbase + (size_t)e * gstride, eb_g / 2);
            std::memcpy(dst + eb_g / 2, ubase + (size_t)e * ustride, eb_g / 2);
            std::memcpy(dst + eb_g, dbase + (size_t)e * dstride, eb_d);
            ++ns_g;
        }
        // The streamed copies (prefill.cpp:6568): ONE cudaMemcpyAsync per
        // expert blob, pinned pool -> device ring slot. From here on every
        // reader sees DEVICE memory only.
        for (int q = 0; q < ns_g; ++q) {
            er = cudaMemcpyAsync(g_mqr.RS[par] + (size_t)q * blob,
                                 hb + (size_t)q * blob, blob,
                                 cudaMemcpyHostToDevice, s);
            if (er != cudaSuccess)
                fprintf(stderr, "mmq.copy: h2d gi=%d q=%d: %s\n", gi, q, cudaGetErrorName(er));
        }
        // ONE event for the group's LAST streamed copy (plan §6.3 item 3:
        // the copy stream is ordered, so it covers all of them).
        er = cudaEventRecord(g_mq_ev[par], s);
        if (er != cudaSuccess) fprintf(stderr, "mmq.copy: record gi=%d: %s\n", gi, cudaGetErrorString(er));
        a_issued.store(gi, std::memory_order_release);
    };

    std::thread issuer;
    // Joins on EVERY exit (also consumer error breaks): a_stop frees the
    // issuer from its credit wait.
    struct IssuerJoin {
        std::thread* t; std::atomic<bool>* stop;
        ~IssuerJoin() { if (t->joinable()) { stop->store(true); t->join(); } }
    } issuer_join{&issuer, &a_stop};
    if (ok && ngroups > 0) {
        // The DEDICATED pinned-host issuer thread (§6.3 item 3).
        issuer = std::thread([&] {
            for (int gi = 0; gi < ngroups; ++gi) {
                // Ping-pong credit: group gi reuses the pool of gi-2, so it
                // may be issued once group gi-1's compute is launched (that
                // launched the wait on gi-2's done event). Exactly the order
                // the inline issue_copies(gi+1) call had.
                // WATCHDOG (2026-12-30, DIRECT=0 hang): a spin longer than
                // 5 s prints the state ONCE and keeps waiting. A deadlock
                // becomes a line in the log instead of a silent freeze.
                long spins = 0;
                while (a_consumed.load(std::memory_order_acquire) < gi - 1) {
                    if (a_stop.load(std::memory_order_acquire)) return;
                    if (++spins == 5000000L)
                        fprintf(stderr, "mmq.issuer: WAIT CREDIT gi=%d a_consumed=%d ngroups=%d direct=%d\n",
                            gi, a_consumed.load(), ngroups, direct ? 1 : 0);
                    std::this_thread::yield();
                }
                if (a_stop.load(std::memory_order_acquire)) return;
                issue_copies(gi);
            }
        });
    }
    for (int gi = 0; ok && gi < ngroups; ++gi) {
        const int j0 = gi * MQ_NG;
        const int nx = std::min(MQ_NG, n_experts - j0);
        const int par = gi & 1;
        // The event of THIS group must be recorded before the wait: an old
        // parity event would pass immediately and race the copy.
        long cspins = 0;
        while (a_issued.load(std::memory_order_acquire) < gi) {
            if (a_stop.load(std::memory_order_acquire)) { ok = false; break; }
            if (++cspins == 5000000L)
                fprintf(stderr, "mmq.consumer: WAIT ISSUED gi=%d a_issued=%d issuer_alive=%d\n",
                    gi, a_issued.load(), issuer.joinable() ? 1 : 0);
            std::this_thread::yield();
        }
        if (!ok) break;
        ok = cudaStreamWaitEvent(g_mq_S, g_mq_ev[par], 0) == cudaSuccess;
        if (!ok) break;
        // ONE gather launch for the whole group: Strata's own
        // gather_native_group (moe_helpers.cu:157) re-packs the device ring
        // blobs into the [gate | up] GU table and the D table the MMQ reads.
        // up at eb_g/2, down at eb_g inside each blob; table slot = eb_g /
        // eb_d. Every pointer/size is a multiple of 16 for the supported
        // types (matrix_bytes over E=2560/FE=1280), so a refusal here is a
        // geometry bug - fail loudly, no silent fallback.
        // T4 group tables (Strata prefill.cpp:6734-6757): a DIRECT expert is
        // addressed where it is (tgu/td pointer tables, guard registered), it
        // consumes NO ring slot; the gathered ones sit in the group buffers at
        // compact c = ns++. With the tab set the launch is BIT-EXACT to the
        // gathered one (moe_mmq_tab.cuh mirror rule); non-direct layers keep
        // the plain slot-q layout and the zeroed MMQ tail via the gather.
        const size_t blob = eb_g + eb_d;
        mmq::WeightTab tgu, td;
        mmq::GuardTab gd;
        int ng = nx;
        if (direct) {
            ng = 0;
            for (int q = 0; q < nx; ++q) {
                if (dmask[(size_t)j0 + (size_t)q]) {
                    const uint64_t bl = resb[(size_t)experts[(size_t)j0 + (size_t)q]];
                    tgu.p[q] = (const void*)bl;
                    td.p[q] = (const void*)(bl + (uint64_t)eb_g);
                    gd.p[gd.n++] = (uint8_t*)(bl + (uint64_t)(eb_g + eb_d));
                } else {
                    tgu.p[q] = g_mqr.G[par] + (size_t)ng * eb_g;
                    td.p[q] = g_mqr.D[par] + (size_t)ng * eb_d;
                    ++ng;
                }
            }
        }
        if (ng > 0) {
            mmq::GatherGroup gg;
            gg.first = 0; gg.n = ng;
            for (int q = 0; q < ng; ++q) gg.blob[q] = g_mqr.RS[par] + (size_t)q * blob;
            if (!mmq::gather_native_group(gg, eb_g / 2, eb_g / 2, eb_g, eb_d,
                                          g_mqr.G[par], eb_g, g_mqr.D[par], eb_d,
                                          g_mq_S, 0, nullptr, direct ? 0 : MQ_TAIL)) {
                fprintf(stderr, "moe mmq: gather refused gi=%d (geometry)\n", gi);
                ok = false;
                break;
            }
        }
        if (direct) {
            // ONE launch per group: zero the slot guards (the down over-read,
            // d_over bytes past each blob) and the MMQ tail after the last
            // gathered slot (prefill.cpp:6871-6873). No-op when there is
            // nothing to zero (moe_mmq.cu prep_group checks).
            mmq::prep_group(gd, g_mq_dir.d_over,
                            ng ? g_mqr.G[par] + (size_t)ng * eb_g : nullptr,
                            ng ? g_mqr.D[par] + (size_t)ng * eb_d : nullptr,
                            MQ_TAIL, g_mq_S);
            ok = ok && cudaGetLastError() == cudaSuccess;
            if (!ok) break;
        }
        const int64_t g_first = (int64_t)cstart[(size_t)j0];
        const int64_t g_last = (int64_t)cstart[(size_t)j0 + (size_t)nx];
        if (g_last <= g_first) {
            // empty group: nothing launched, but the issuer's credit may
            // still advance (the pool is released by the NEXT done event).
            a_consumed.store(gi, std::memory_order_release);
            continue;
        }

        // PF_GROUP_SCRATCH ranges (Strata prefill.cpp:6109-6116 + 6807-6850,
        // and ktest case E which pins this exact pattern): a group wider than
        // the scratch cap runs as ranges that WHOLE-PACK experts (an expert is
        // never split by the cap; cap >= T >= every expert's rows).
        //  * gate/up: xq stays at the FULL Xq base - the q8_1 buffer is
        //    column-block-major, a base shift is not a legal re-base - with
        //    ABSOLUTE bounds (Bfull + j0 + a), total_rows = ncr, and the
        //    WEIGHT BASE moves with the range (eo * eb_g); GU is re-based
        //    (dst = GU - ra*ld) so the kernel's absolute id rows land local.
        //  * down: reads the range's own local Hq (relative bounds), dst is
        //    re-based into the Dm slab holding [p0, p1). Only the Dm slab
        //    boundary splits an expert (two parts, each with its own clamped
        //    rel bounds and a re-quantized Hq window - H is row-major, that
        //    re-base IS legal).
        for (int a = 0; a < nx; ) {
            int b = a + 1;
            while (b < nx && (int64_t)cstart[(size_t)j0 + (size_t)b + 1] -
                              (int64_t)cstart[(size_t)j0 + (size_t)a] <= g_mq_cap) ++b;
            const int nr = b - a;
            const int64_t ra = (int64_t)cstart[(size_t)j0 + (size_t)a];
            const int64_t rb = (int64_t)cstart[(size_t)j0 + (size_t)b];
            if (rb > ra) {
                int32_t maxr = 0;
                for (int i = a; i < b; ++i)
                    maxr = std::max<int32_t>(maxr, cstart[(size_t)j0 + (size_t)i + 1] -
                                             cstart[(size_t)j0 + (size_t)i]);
                if (maxr > 0) {
                    mmq::Product pgu;
                    pgu.w = g_mqr.G[par] + (size_t)a * eb_g;   // range's first expert
                    pgu.type = gu_ty; pgu.w_rows = 2 * FE; pgu.w_cols = E;
                    pgu.expert_bytes = eb_g; pgu.n = nr;
                    pgu.xq = g_mqr.Xq;                          // full base, absolute rows
                    pgu.bounds = g_mqr.Bfull + ((size_t)j0 + (size_t)a);
                    pgu.ids = g_mqr.IDT;                        // id row = absolute row
                    pgu.total_rows = ncr; pgu.max_rows = maxr;
                    pgu.dst = g_mqr.GU - (size_t)ra * (2 * FE);  // re-based: rows land local
                    pgu.ld_dst = 2 * FE;
                    // T4: direct groups run through the pointer tables (tab ==
                    // gather bit-exact; run() ignores w/xq addressing then).
                    // direct implies cap >= ncr, so this loop is ONE range
                    // (a = 0) and the tab's group positions match the range.
                    pgu.tab = direct ? &tgu : nullptr;
                    g_mq_ctx->run(pgu, g_mq_S);
                    ok = cudaGetLastError() == cudaSuccess;
                }
                if (!ok) break;
                if (maxr > 0)
                    mmq::swiglu(g_mqr.GU, g_mqr.H, rb - ra, FE,
                                false, g_mq_S);                // native layout: gate|up blocks
                // down parts: split only at the Dm slab boundary
                const int64_t cuts[3] = { ra,
                    (ra < g_mq_dm_a && rb > g_mq_dm_a) ? g_mq_dm_a : rb, rb };
                for (int pi = 0; pi < 2 && ok; ++pi) {
                    const int64_t p0 = cuts[pi], p1 = cuts[pi + 1];
                    if (p1 <= p0) continue;
                    if (maxr <= 0) break;
                    // part-relative bounds: the range's bounds clamped to the part
                    for (int i = 0; i <= nr; ++i) {
                        int64_t v = (int64_t)cstart[(size_t)j0 + (size_t)(a + i)];
                        v = v < p0 ? p0 : (v > p1 ? p1 : v);
                        bh[(size_t)i] = (int32_t)(v - p0);
                    }
                    mmq::quantize(g_mqr.H + (size_t)(p0 - ra) * FE, nullptr, g_mqr.Hq,
                                  dn_ty, (int)FE, (int)FE, p1 - p0, g_mq_S, nullptr);
                    if (cudaMemcpyAsync(g_mqr.Bh[par], bh.data(), ((size_t)nr + 1) * 4,
                                        cudaMemcpyHostToDevice, g_mq_S) != cudaSuccess) {
                        fprintf(stderr, "mmq.range: bounds a=%d: %s\n", a, cudaGetErrorString(cudaGetLastError()));
                        ok = false; break;
                    }
                    mmq::Product pdn;
                    pdn.w = g_mqr.D[par] + (size_t)a * eb_d;  // same weight offset
                    pdn.type = dn_ty; pdn.w_rows = E; pdn.w_cols = FE;
                    pdn.expert_bytes = eb_d; pdn.n = nr; pdn.xq = g_mqr.Hq;
                    pdn.bounds = g_mqr.Bh[par];               // part-relative (Hq is local)
                    pdn.ids = g_mqr.IDT;                      // id row = part-local row
                    pdn.total_rows = p1 - p0; pdn.max_rows = maxr;
                    pdn.dst = (p0 < g_mq_dm_a) ? g_mqr.Dm + (size_t)p0 * E
                                               : g_mqr.DmB + (size_t)(p0 - g_mq_dm_a) * E;
                    pdn.ld_dst = E;
                    pdn.tab = direct ? &td : nullptr;
                    g_mq_ctx->run(pdn, g_mq_S);
                    ok = ok && cudaGetLastError() == cudaSuccess;
                }
                if (!ok) break;
            }
            a = b;
        }

        // group's weights are consumed: release the parity buffer to the copies
        cudaEventRecord(g_mq_done[par], g_mq_S);
        ok = ok && cudaGetLastError() == cudaSuccess;
        a_consumed.store(gi, std::memory_order_release);
    }

    if (mmq_diag_on())
        fprintf(stderr, "mmq walk LOOP done ok=%d\n", ok ? 1 : 0);
    // ---- finish: same combine as the grouped driver --------------------------
    if (ok && acc_io && rowmap && sw && NU > 0) {
        ok = cudaMemcpyAsync(g_mqr.RdA, acc_io, (size_t)T * E * 4, cudaMemcpyHostToDevice, g_mq_S) == cudaSuccess &&
             cudaMemcpyAsync(g_mqr.RdR, rowmap, (size_t)T * NU * 8, cudaMemcpyHostToDevice, g_mq_S) == cudaSuccess &&
             cudaMemcpyAsync(g_mqr.RdW, sw, (size_t)T * NU * 4, cudaMemcpyHostToDevice, g_mq_S) == cudaSuccess;
        if (ok) {
            const int nb = (int)std::min<int64_t>(((int64_t)T * E + 255) / 256, 65535);
            // per Dm slab, in cr order: same per-(t,e) k-order as one pass
            mq_reduce_kernel<<<nb, 256, 0, g_mq_S>>>(g_mqr.Dm, g_mqr.RdR, g_mqr.RdW, g_mqr.RdA,
                                                     T, E, NU, 0, g_mq_dm_a);
            if (g_mqr.DmB)
                mq_reduce_kernel<<<nb, 256, 0, g_mq_S>>>(g_mqr.DmB, g_mqr.RdR, g_mqr.RdW, g_mqr.RdA,
                                                         T, E, NU, g_mq_dm_a, ncr);
            ok = cudaGetLastError() == cudaSuccess;
        }
        if (ok) ok = cudaMemcpyAsync(g_mq_host, g_mqr.RdA, (size_t)T * E * 4,
                                     cudaMemcpyDeviceToHost, g_mq_S) == cudaSuccess;
        if (ok) ok = cudaStreamSynchronize(g_mq_S) == cudaSuccess;
        if (ok) memcpy(acc_io, g_mq_host, (size_t)T * E * 4);
    } else if (ok) {
        // part_out = every cr row in order: Dm slab A then slab B
        ok = cudaMemcpyAsync(g_mq_host, g_mqr.Dm, (size_t)g_mq_dm_a * E * 4,
                             cudaMemcpyDeviceToHost, g_mq_S) == cudaSuccess;
        if (ok && g_mqr.DmB)
            ok = cudaMemcpyAsync(g_mq_host + (size_t)g_mq_dm_a * E, g_mqr.DmB,
                                 (size_t)(ncr - g_mq_dm_a) * E * 4,
                                 cudaMemcpyDeviceToHost, g_mq_S) == cudaSuccess;
        if (ok) ok = cudaStreamSynchronize(g_mq_S) == cudaSuccess;
        if (ok) memcpy(part_out, g_mq_host, (size_t)ncr * E * 4);
    }
    if (!ok) fprintf(stderr, "moe mmq: layer failed (last err=%s)\n", cudaGetErrorString(cudaGetLastError()));
    if (mmq_diag_on())
        fprintf(stderr, "mmq walk LEAVE ok=%d\n", ok ? 1 : 0);
    return ok;
}

}  // namespace cuda
}  // namespace fnx
