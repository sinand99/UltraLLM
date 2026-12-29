// src/cuda/moe_mmq.cu - ULTRA PORT of Strata src/prefill/moe_mmq.cu (2026-12-27, §23 row 1.2).
// llama.cpp's MMQ (ggml-cuda, MIT) is taken from our vendored tree: src/vendor/ggml/ggml-cuda
// (byte-identical to the Strata pin 3cf03257f219), so mul_mat_q_case, the tile configs and
// quantize_mmq_q8_1 come from there; the per-type mul_mat_q_case instantiations are the vendored
// template-instances TUs. PORT FILTER (this model only): no NVFP4, no trellis types, no K-quants,
// no Q8_0/Q5_0/Q8_0 draft-matrix path, no iq4_w4a8, no swiglu_quant (SM60 experimental), no HIP.
// The types kept are exactly the ones this model's experts use: IQ3_XXS IQ3_S IQ2_S IQ4_XS
// (gate/up) and IQ4_NL Q2_0 (down). STRATA_* env names -> FNX_*. Everything else is upstream text.
//
// The original header comment:
// include/strata/prefill/moe_mmq.hpp - prompt-speed plan step 2b: the prompt path's experts through llama.cpp's MMQ
// kernels (ggml-cuda mmq.cuh, MIT): the weights stay quantized and the activations are rounded to q8_1, the
// products run on int8 tensor cores.  The dequantize-to-FP16 + cuBLAS path writes 2x the bytes and multiplies
// in FP16; this reads the once-uploaded GGUF blocks and runs s8 tensor-core tiles.  A group of experts is
// gathered into one buffer (`gather_*`, one launch per group), and every product runs in ONE launch.
#include "moe_mmq.hpp"

#include "common.cuh"
#include "mmq.cuh"
#include "moe_mmq_tab.hpp"
#include "quantize.cuh"   // quantize_mmq_q8_1_cuda / quantize_scatter_mmq_q8_1_cuda (vendored)

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace strata::prefill::mmq {
namespace {

// ULTRA: ggml's own type tables serve for geometry (Strata keeps its own table; ours is the
// vendored ggml - ggml_stubs.c/ggml_compat.cpp provide the symbols).
inline int64_t type_blck(int t) { return ggml_blck_size((ggml_type) t); }
inline size_t type_bytes(int t) { return ggml_type_size((ggml_type) t); }
inline const char* type_name(int t) { return ggml_type_name((ggml_type) t); }

}  // namespace

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill mmq: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

int64_t pad512(int64_t n) { return (n + 511) / 512 * 512; }

// ULTRA_MMQ_TAB is always on in this build (the pointer-table TUs are built): the direct
// (resident, no-gather) walk of §10/§16.1 depends on it.
// STRATA_MMQ_DIRECT: a group's guards (y < g.n, byte stores) and its two zero tails (y == g.n: gate/up, y == g.n + 1:
// down; uint4 stores when `tail16`, which the host checked: both pointers and the size 16-byte aligned).
__global__ void prep_group_kernel(GuardTab g, int64_t guard, uint8_t* tail_gu, uint8_t* tail_d, int64_t tail, bool tail16) {
    const int y = (int) blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (y < g.n) {
        if (i < guard) g.p[y][i] = 0;
        return;
    }
    uint8_t* t = y == g.n ? tail_gu : tail_d;
    if (t == nullptr) return;
    if (tail16) {
        if (i < tail / 16) ((uint4*) t)[i] = make_uint4(0, 0, 0, 0);
    } else if (i < tail) {
        t[i] = 0;
    }
}

// the pointer-table MMQ dispatch (declarations in moe_mmq_tab.hpp; instances in mmq_tab_instance_*.cu)
bool run_tab(ggml_backend_cuda_context* ctx, const mmq_args* a, const mmq_x_tab* tab, cudaStream_t s) {
    const ggml_type t = a ? a->type_x : GGML_TYPE_COUNT;
    switch (t) {
        case GGML_TYPE_Q2_0:    return mul_mat_q_tab_case<GGML_TYPE_Q2_0>(*ctx, *a, *tab, s);
        case GGML_TYPE_IQ2_S:   return mul_mat_q_tab_case<GGML_TYPE_IQ2_S>(*ctx, *a, *tab, s);
        case GGML_TYPE_IQ3_XXS: return mul_mat_q_tab_case<GGML_TYPE_IQ3_XXS>(*ctx, *a, *tab, s);
        case GGML_TYPE_IQ3_S:   return mul_mat_q_tab_case<GGML_TYPE_IQ3_S>(*ctx, *a, *tab, s);
        case GGML_TYPE_IQ4_NL:  return mul_mat_q_tab_case<GGML_TYPE_IQ4_NL>(*ctx, *a, *tab, s);
        case GGML_TYPE_IQ4_XS:  return mul_mat_q_tab_case<GGML_TYPE_IQ4_XS>(*ctx, *a, *tab, s);
        default: return false;
    }
}
// whether a type has a pointer-table instance (no launch)
bool tab_has_type(int t) {
    switch (t) {
        case GGML_TYPE_Q2_0: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS:
            return true;
        default: return false;
    }
}

}  // namespace

bool built() { return true; }

bool supported(int t) {
    switch ((ggml_type) t) {
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

void dump_config_table() {
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    std::printf("mmq cfg table: dev=%d cc=%d smpbo=%zu nsm=%d\n", id, cc,
                ggml_cuda_info().devices[id].smpbo, ggml_cuda_info().devices[id].nsm);
    const int types[] = {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_S,
                         GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_Q2_0};
    for (int t : types) {
        for (int J = 8; J <= 128; J += 8) {
            const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config((ggml_type) t, J, false, cc);
            if (c.type == GGML_TYPE_COUNT) continue;
            std::printf("  t=%d J=%d I=%d Kv=%d nthr=%d sk=%d occ=%d layout=%d usemma=%d smem=%zu\n",
                        t, J, c.I, c.K_vram, c.nthreads, (int) c.stream_k, c.occupancy,
                        (int) c.sram_layout, (int) c.use_mma_data_layout(cc), mmq_get_nbytes_shared(c, cc));
        }
    }
    std::fflush(stdout);
}

bool fits(int t, int64_t w_rows) {
    if (!supported(t)) return false;
    // mul_mat_q_case's choices: the "fallback" config when the rows are not a multiple of 128; then
    // mul_mat_q_switch_J's loop - a tile size whose config exists for this card and fits its shared memory
    const bool fallback = w_rows % 128 != 0;
    const ggml_cuda_device_info& info = ggml_cuda_info();
    for (int id = 0; id < info.device_count; ++id) {
        const int cc = info.devices[id].cc;
        const size_t smpbo = info.devices[id].smpbo;
        bool any = false;
        for (int J = 8; J <= kMmqTileColsMax && !any; J += kMmqTileColsStep) {
            const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config((ggml_type) t, J, cc, fallback);
            any = c.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(c, cc) <= smpbo;
        }
        if (!any) {
            static bool said[GGML_TYPE_COUNT] = {};
            if (t >= 0 && t < GGML_TYPE_COUNT && !said[t]) {
                said[t] = true;
                std::fprintf(stderr, "ultra: prefill MoE: MMQ has no tile for %s (%lld rows) on GPU %d "
                                     "(cc %d, %zu bytes of shared memory per block) (#420)\n",
                                     type_name(t), (long long) w_rows, id, cc, smpbo);
            }
            return false;
        }
    }
    return true;
}

void quantize(const float* x, const int32_t* ids, void* xq, int t, int64_t cols, int64_t ld, int64_t rows, void* stream,
              float* yscale) {
    (void) yscale;
    if (rows <= 0) return;
    quantize_mmq_q8_1_cuda(x, ids, xq, (ggml_type) t, cols, ld, rows * ld, rows * ld, pad512(cols), rows, 1, 1,
                           (cudaStream_t) stream);
    ck(cudaGetLastError(), "quantize");
}

void quantize_scatter(const float* x, const int32_t* slot, const int32_t* src, void* xq, int t, int64_t cols, int64_t ld,
                      int64_t tokens, int k_used, void* stream) {
    if (tokens <= 0 || k_used <= 0) return;
    static const bool gather = [] { const char* e = std::getenv("FNX_QUANT_GATHER"); return e != nullptr && std::atoi(e) != 0; }();
    if (gather) {
        quantize(x, src, xq, t, cols, ld, tokens * k_used, stream, nullptr);
        return;
    }
    quantize_scatter_mmq_q8_1_cuda(x, slot, xq, (ggml_type) t, cols, ld, pad512(cols), tokens, tokens * k_used, k_used,
                                   (cudaStream_t) stream);
    ck(cudaGetLastError(), "quantize_scatter");
}

Context::Context() {
    int dev = 0;
    cudaGetDevice(&dev);
    ctx_ = new ggml_backend_cuda_context(dev);
}

Context::~Context() { delete (ggml_backend_cuda_context*) ctx_; }

void Context::warm_pools() {
    // Plan §1.2: no allocation after the arena pin. The ONLY pool allocation MMQ makes is
    // the stream-k fixup buffer (launch_mul_mat_q): blocks=nsm with J*I floats, and only
    // when fixup is needed. Warm the worst case (J=I=128) once here - the pool's first-fit
    // then serves every smaller request from this block, and no cudaMalloc can ever run
    // against a full VRAM at decode/prefill time.
    auto& ctx = *(ggml_backend_cuda_context*) ctx_;
    const int id = ggml_cuda_get_device();
    const int nsm = ggml_cuda_info().devices[id].nsm;
    const size_t worst_floats = (size_t) nsm * kMmqTileColsMax * 128;   // J_max * I_max
    ggml_cuda_pool_alloc<float> hold(ctx.pool(id));
    hold.alloc(worst_floats);
    std::fprintf(stderr, "mmq: pool warmed %zu B (nsm=%d J=%d I=128)\n",
                 worst_floats * sizeof(float), nsm, kMmqTileColsMax);
}

void Context::run(const Product& p, void* stream) {
    if (p.n <= 0 || p.max_rows <= 0) return;
    const ggml_type t = (ggml_type) p.type;
    const int64_t qk = type_blck((int) t), bpr = p.w_cols / qk;
    const mmq_args a = {(const char*) p.w, t, (const int*) p.xq, p.ids, p.bounds, p.dst, p.y_scale,
                        p.w_cols, p.w_rows, p.total_rows, bpr, p.total_rows, p.ld_dst,
                        p.n, p.n, p.tab ? 0 : (int64_t) (p.expert_bytes / type_bytes((int) t)), 0, 0,
                        1, 1, 0, 0, 0,
                        p.max_rows, p.max_rows};
    auto& ctx = *(ggml_backend_cuda_context*) ctx_;
    const cudaStream_t s = (cudaStream_t) stream;
    // (debug phase over 2026-12-28: the per-launch FNX_MQ_TRACE geometry dump
    // was removed - 13k+ lines per test AND 2 synchronous D2H copies per launch)
    if (p.tab) {
        if (p.n > kGatherGroupMax) {
            std::fprintf(stderr, "prefill mmq: a pointer table holds at most %d experts (got %d)\n", kGatherGroupMax, p.n);
            std::exit(1);
        }
        mmq_x_tab tab;
        for (int z = 0; z < p.n; ++z) tab.p[z] = (const char*) p.tab->p[z];
        if (!run_tab(&ctx, &a, &tab, s)) {
            std::fprintf(stderr, "prefill mmq: no pointer-table MMQ for %s with %lld rows\n", type_name((int) t),
                         (long long) p.w_rows);
            std::exit(1);
        }
        ck(cudaGetLastError(), "mul_mat_q (pointer table)");
        return;
    }
    switch (t) {
        case GGML_TYPE_Q2_0:     mul_mat_q_case<GGML_TYPE_Q2_0>(ctx, a, s); break;
        case GGML_TYPE_IQ2_S:    mul_mat_q_case<GGML_TYPE_IQ2_S>(ctx, a, s); break;
        case GGML_TYPE_IQ3_XXS:  mul_mat_q_case<GGML_TYPE_IQ3_XXS>(ctx, a, s); break;
        case GGML_TYPE_IQ3_S:    mul_mat_q_case<GGML_TYPE_IQ3_S>(ctx, a, s); break;
        case GGML_TYPE_IQ4_NL:   mul_mat_q_case<GGML_TYPE_IQ4_NL>(ctx, a, s); break;
        case GGML_TYPE_IQ4_XS:   mul_mat_q_case<GGML_TYPE_IQ4_XS>(ctx, a, s); break;
        default:
            std::fprintf(stderr, "prefill mmq: type %d is not covered\n", (int) t);
            std::exit(1);
    }
    ck(cudaGetLastError(), "mul_mat_q");
}

// ---- FNX_MQ_DIRECT (STRATA_MMQ_DIRECT upstream) ----
bool tab_built() { return true; }

bool tab_fits(int t, int64_t w_rows) {
    return tab_built() && w_rows % 128 == 0 && tab_has_type(t) && fits(t, w_rows);
}

size_t overread_bytes(int t, int64_t cols) {
    if (!supported(t)) return 0;
    // the K tile's over-read for each (fallback=false) config on any visible GPU: the largest.
    // (it is not monotonic in the tile length, so each config is checked; MMQ_ITER_K's is the floor)
    const int64_t qk = type_blck((int) t), bpn = cols / qk;
    auto over = [&](int64_t k_vram) -> int64_t {
        const int64_t bpi = k_vram / qk;
        return bpi > 0 ? (bpi - bpn % bpi) % bpi : 0;
    };
    int64_t blocks = over(MMQ_ITER_K);
    const ggml_cuda_device_info& info = ggml_cuda_info();
    for (int id = 0; id < info.device_count; ++id)
        for (int J = 8; J <= kMmqTileColsMax; J += kMmqTileColsStep) {
            const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config((ggml_type) t, J, false, info.devices[id].cc);
            if (c.type != GGML_TYPE_COUNT) blocks = std::max(blocks, over(c.K_vram));
        }
    return (int64_t) blocks * (int64_t) type_bytes((int) t);
}

bool whole_tiles(int t, int64_t w_rows, int n_experts) {
    if (!supported(t) || w_rows % 128 != 0 || n_experts <= 0) return false;
    // without stream-k: one block per tile; with stream-k one block per tile when the tiles fill their
    // waves to >= 90 % (NVIDIA), else nsm blocks that split tiles along K. The tile count is nty *
    // n_experts * ntx for any positive ntx, and ntiles >= 9*nsm always fills waves to >= 90 %: check
    // the ntx below that one by one.
    const ggml_cuda_device_info& info = ggml_cuda_info();
    for (int id = 0; id < info.device_count; ++id) {
        const int cc = info.devices[id].cc, nsm = info.devices[id].nsm;
        const size_t smpbo = info.devices[id].smpbo;
        bool any = false;
        bool stream_k = false;
        ggml_cuda_mmq_config c0 = ggml_cuda_mmq_get_config((ggml_type) t, 8, false, cc);
        for (int J = 8; J <= kMmqTileColsMax; J += kMmqTileColsStep) {
            const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config((ggml_type) t, J, false, cc);
            if (c.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(c, cc) > smpbo) continue;
            if (!any) c0 = c;
            any = true;
            // every tile width accumulates each output over the same K tiles in the same order
            if (c.I != c0.I || c.K_vram != c0.K_vram || c.sram_layout != c0.sram_layout) return false;
            stream_k = stream_k || c.stream_k;
        }
        if (!any) return false;
        if (!stream_k) continue;
        if (!GGML_CUDA_CC_IS_NVIDIA(cc) || nsm <= 0) return false;
        const int64_t per_ntx = (w_rows / c0.I) * n_experts;
        for (int64_t ntx = 1; per_ntx * ntx < 9 * (int64_t) nsm + per_ntx; ++ntx) {
            const int64_t tiles = per_ntx * ntx, waves = (tiles + nsm - 1) / nsm;
            if (100 * tiles / (nsm * waves) < 90) return false;
        }
    }
    return true;
}

bool launch_splits_k(int t, int64_t w_rows, int64_t max_rows, int n_experts) {
    if (!supported(t) || w_rows <= 0 || max_rows <= 0 || n_experts <= 0) return false;
    const ggml_cuda_device_info& info = ggml_cuda_info();
    int id = 0;
    cudaGetDevice(&id);
    if (id < 0 || id >= info.device_count) return true;
    const int cc = info.devices[id].cc, nsm = info.devices[id].nsm;
    const size_t smpbo = info.devices[id].smpbo;
    // mul_mat_q_switch_J: the first tile width (8, 16, ...) with the fewest column tiles that fits the shared memory
    int best_I = 0;
    bool best_stream_k = false;
    int64_t ntiles_best = INT64_MAX;
    for (int J = 8; J <= 128 && ntiles_best > 1; J += 8) {
        const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config((ggml_type) t, J, false, cc);
        if (c.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(c, cc) > smpbo) continue;
        const int64_t ntx = (max_rows + c.J - 1) / c.J;
        if (ntx < ntiles_best) { ntiles_best = ntx; best_I = c.I; best_stream_k = c.stream_k; }
    }
    if (ntiles_best == INT64_MAX) return true;   // no tile fits: not a launch this predicts
    if (!best_stream_k) return false;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || nsm <= 0) return true;
    // launch_mul_mat_q: one block per tile when the tiles fill >= 90 % of their waves, else nsm blocks
    const int64_t nty = (w_rows + best_I - 1) / best_I, ntiles = nty * ntiles_best * n_experts;
    const int64_t waves = (ntiles + nsm - 1) / nsm;
    return 100 * ntiles / (nsm * waves) < 90 && ntiles % nsm != 0;
}

// OWNER DECISION 2026-12-29: default ON (override of Strata's off-by-default).
// Ground: Strata reads resident experts IN PLACE via MMQ_DIRECT or MMQ_WS
// (prefill.cpp:2070/:1544 - no MMQ path stages resident pairs from host), and
// their DIRECT=0 default only pays because THEIR cache+loan geometry favors
// PF_GROUP_SCRATCH (mutually exclusive with direct, prefill.cpp:2146). On our
// 1279-slot cache the scratch-less buffers cost ~3.5% of slots while direct
// removes ~90% of the prompt's MoE H2D (~90 MB/tok would hit the PCIe wall
// ~350 tk/s). FNX_MQ_DIRECT=0 keeps their leg for A/B (group-scratch then
// bounds GU/H/Hq via FNX_MQ_CAP as before).
int direct_mode() {
    static const int mode = [] {
        const char* e = std::getenv("FNX_MQ_DIRECT");
        const int m = e != nullptr ? std::atoi(e) : 1;
        if (m != 1 && m != 2) return 0;
        if (!tab_built()) {
            std::fprintf(stderr, "ultra: FNX_MQ_DIRECT=%d is ignored: no pointer-table MMQ in this build\n", m);
            return 0;
        }
        return m;
    }();
    return mode;
}

size_t direct_slot_guard() { return direct_mode() != 0 ? kSlotGuard : 0; }

void prep_group(const GuardTab& g, size_t guard_bytes, void* tail_gu, void* tail_d, size_t tail_bytes, void* stream) {
    const int n = g.n > 0 ? std::min(g.n, kGatherGroupMax) : 0;
    const size_t guard = n > 0 ? guard_bytes : 0;
    const size_t tail = tail_gu || tail_d ? tail_bytes : 0;
    if (guard == 0 && tail == 0) return;
    GuardTab gt = g;
    gt.n = guard > 0 ? n : 0;
    const bool tail16 = ((uintptr_t) tail_gu | (uintptr_t) tail_d | tail_bytes) % 16 == 0;
    const size_t span = std::max(guard, tail);
    prep_group_kernel<<<dim3((unsigned) ((span + 255) / 256), (unsigned) (gt.n + 2)), 256, 0, (cudaStream_t) stream>>>(
        gt, (int64_t) guard, (uint8_t*) tail_gu, (uint8_t*) tail_d, (int64_t) tail, tail16);
    ck(cudaGetLastError(), "prep_group");
}

}  // namespace strata::prefill::mmq
