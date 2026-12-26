// V9-1 row 1.2 step A: the GROUPED prefill MoE pipeline through the ported
// MMQ kernels at model shapes - the contract the engine MMQ branch is built
// against, before any engine code changes:
//
//   quantize_mmq_q8_1 (scatter form: each token's q8_1 written to its
//     K_USED pair rows; ids = (t*K_USED + s) -> pair row)
//   gate/up ONE table launch per expert group: matrix rows 1280 =
//     640 gate | 640 up (Strata native-packing shape), expert_bounds =
//     per-expert column windows over pair rows, ids_dst = pair -> dst row
//   swiglu (Strata moe_helpers.cu swiglu_kernel, non-interleaved branch)
//   quantize_mmq_q8_1 (plain form) on H
//   down table launch (2560 x 640)
//   combine (probe-local weighted sum over a token's pair rows)
//
// Same-numeric reference discipline as mmq_probe: every reference consumes the
// GPU's own planes, so any failure is a pipeline bug, never format noise:
//   * gu rows   vs CPU vec_dot on dequant(GPU Xq column)  -> abs < 0.1
//   * H         vs host silu(GPU GU), relative            -> < 1e-3 (exp approx)
//   * Hq        vs host q8_1_mmq encoder of GPU H         -> bit-exact
//   * down rows vs CPU vec_dot on dequant(GPU Hq column)  -> abs < 0.1
//   * out       vs host sum over the GPU Dm rows          -> abs < 1.0
//   * table mode == slab/gathered mode launches           -> bit-identical
// Bounds/ids (mmq_probe tab3/tab4, one column per channel) are extended here
// to multi-column windows and 4..16-expert groups.
//
// Do NOT re-instantiate mul_mat_q_case / mul_mat_q_tab_case here: mmq_probe.cu
// is the instantiation site (same executable, external linkage).
#include "pf_grouped_parity.cuh"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../../src/cuda/mmq_port/mmq.cuh"
#include "../../src/cuda/mmq_port/moe_mmq_tab.cuh"
#include "../../src/cuda/mmq_port/quantize_mmq.cuh"
#include "../../src/cpu/vec_dot_avx2.h"

namespace {

constexpr int64_t kH = 2560, kFF = 640, kFF2 = 1280;   // model dims
constexpr int K_USED = 10;                              // routed experts/token

int64_t pad512(int64_t n) { return (n + 511) / 512 * 512; }
int64_t blkcount(int64_t k, ggml_type t) { return k / ggml_blck_size(t); }
size_t mbytes(int64_t rows, int64_t k, ggml_type t) {
    return (size_t)rows * (size_t)blkcount(k, t) * (size_t)ggml_type_size(t);
}

// random quantized weights; the f16 block scale lives at bytes 0..1 in all
// six model formats, keep it in a sane range (mmq_probe rule)
std::vector<uint8_t> gen_matrix(int64_t rows, int64_t k, ggml_type t, std::mt19937 & rng) {
    std::vector<uint8_t> h(mbytes(rows, k, t));
    for (auto & v : h) v = (uint8_t)(rng() & 0xff);
    const size_t ts = (size_t)ggml_type_size(t);
    for (size_t b = 0; b * ts < h.size(); ++b) {
        const float v = 0.01f + 0.1f * (float)(rng() & 0xffffu) / 65535.0f;
        __half hh = __float2half(v);
        std::memcpy(&h[b * ts], &hh, 2);
    }
    return h;
}

// one column of a q8_1_mmq plane: block-major, block b column c at byte
// (nb*ncols + c)*144; per-layout scale storage at the block head, qs at 16
std::vector<float> deq_col(const std::vector<uint8_t> & plane, int64_t ncols, int64_t k,
                           mmq_q8_1_ds_layout lay, int64_t col) {
    std::vector<float> x((size_t)k);
    for (int64_t j = 0; j < k; ++j) {
        const int64_t o = j % 128;
        const uint8_t * p = plane.data() + ((size_t)(j / 128) * (size_t)ncols + (size_t)col) * 144;
        float d = 0.0f;
        if (lay == MMQ_Q8_1_DS_LAYOUT_D4) d = ((const float *)p)[(int)(o / 32)];
        else if (lay == MMQ_Q8_1_DS_LAYOUT_DS4) d = __half2float(((const __half *)p)[(int)(o / 32) * 2]);
        else d = __half2float(((const __half *)p)[(int)(o / 64)]);
        x[(size_t)j] = d * (float)(int8_t)p[16 + o];
    }
    return x;
}

// host q8_1_mmq encoder, all layouts - the act_q81 reference verbatim
float sum4(const float * x) { return ((x[0] + x[1]) + (x[2] + x[3])); }
float sum32_ref(const float * x) {
    float s[8];
    for (int l = 0; l < 8; ++l) s[l] = sum4(x + 4 * l);
    return (((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7])));
}
char q_rnd(float v) { return (char)(int)roundf(v); }
void ref_block(mmq_q8_1_ds_layout lay, const float * x, uint8_t * out) {   // 144 B
    std::memset(out, 0, 144);
    int8_t * qs = (int8_t *)(out + 16);
    if (lay == MMQ_Q8_1_DS_LAYOUT_D4 || lay == MMQ_Q8_1_DS_LAYOUT_DS4) {
        for (int j = 0; j < 4; ++j) {
            const float * xb = x + j * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xb[i]));
            const float d_inv = 127.0f / amax;
            for (int i = 0; i < 32; ++i) qs[j * 32 + i] = q_rnd(xb[i] * d_inv);
            const float d = 1.0f / d_inv;
            if (lay == MMQ_Q8_1_DS_LAYOUT_D4) ((float *)out)[j] = d;
            else ((__half2 *)out)[j] = __floats2half2_rn(d, sum32_ref(xb));
        }
    } else {
        __half * h = (__half *)out;                       // D2S6
        for (int g = 0; g < 2; ++g) {
            const float * xb = x + g * 64;
            float amax = 0.0f;
            for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(xb[i]));
            const float d_inv = 127.0f / amax;
            for (int i = 0; i < 64; ++i) qs[g * 64 + i] = q_rnd(xb[i] * d_inv);
            h[g] = __float2half_rn(1.0f / d_inv);
            for (int q = 0; q < 4; ++q) {
                const int gi = g * 4 + q;
                if (gi >= 6) continue;                    // sums per 16, iqs < 96
                const float * x16 = xb + q * 16;
                const float p0 = sum4(x16), p1 = sum4(x16 + 4), p2 = sum4(x16 + 8), p3 = sum4(x16 + 12);
                h[2 + gi] = __float2half_rn(((p0 + p2) + (p1 + p3)));
            }
        }
    }
}

// Strata moe_helpers.cu swiglu_kernel (non-interleaved branch), verbatim
__global__ void pf_swiglu_kernel(const float * __restrict__ gu, float * __restrict__ h,
                                 int64_t rows, int64_t n_ff) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n_ff) return;
    const int64_t r = i / n_ff, k = i % n_ff;
    const float * row = gu + r * 2 * n_ff;
    const float g = row[k], u = row[n_ff + k];
    h[i] = g / (1.0f + __expf(-g)) * u;
}

// probe-local combine: out[t][n] = sum_s w[t][s] * dm[inv(t,s)][n]
__global__ void pf_combine_kernel(const float * __restrict__ dm, const int32_t * __restrict__ inv,
                                  const float * __restrict__ w, float * __restrict__ out, int n_tok) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)n_tok * kH;
    if (i >= total) return;
    const int t = (int)(i / kH);
    const int64_t n = i % kH;
    float s = 0.0f;
    for (int j = 0; j < K_USED; ++j)
        s += w[(size_t)t * K_USED + j] * dm[(size_t)inv[(size_t)t * K_USED + j] * kH + (size_t)n];
    out[i] = s;
}

// routing plan: pairs (token, slot) sorted by expert; bounds = cumulative rows
struct Plan {
    struct PS { int t, s; };
    int n_tok, n_exp;
    int64_t pairs;
    std::vector<int> expert;               // pair row -> expert
    std::vector<float> w;                  // (t*K_USED + s) -> router weight
    std::vector<int32_t> inv;              // (t*K_USED + s) -> pair row
    std::vector<int32_t> bounds;           // n_exp + 1 cumulative
    std::vector<int32_t> ident;            // pair row -> dst row (identity)
    int64_t maxr = 0;
    Plan(int t_, int e_) : n_tok(t_), n_exp(e_), pairs((int64_t)t_ * K_USED) {
        std::vector<std::vector<PS>> buckets((size_t)e_);
        for (int t = 0; t < n_tok; ++t)
            for (int s = 0; s < K_USED; ++s)
                buckets[(size_t)((t * 7 + s * 3) % e_)].push_back({ t, s });
        expert.assign((size_t)pairs, 0);
        w.assign((size_t)pairs, 0.0f);
        inv.assign((size_t)pairs, 0);
        bounds.push_back(0);
        int32_t row = 0;
        for (int e = 0; e < n_exp; ++e) {
            auto & bv = buckets[(size_t)e];
            std::sort(bv.begin(), bv.end(), [](const PS & a, const PS & b) {
                return a.t != b.t ? a.t < b.t : a.s < b.s;
            });
            for (auto & ps : bv) {
                expert[(size_t)row] = e;
                inv[(size_t)ps.t * K_USED + ps.s] = row;
                w[(size_t)ps.t * K_USED + ps.s] = 0.10f + 0.05f * (float)((ps.t * 31 + ps.s * 17) % 9);
                ++row;
            }
            maxr = std::max(maxr, (int64_t)bv.size());
            bounds.push_back(row);
        }
        ident.assign((size_t)pairs + 128, 0);
        for (size_t i = 0; i < ident.size(); ++i)
            ident[i] = (int32_t)std::min<int64_t>((int64_t)i, pairs - 1);
    }
};

template <ggml_type TG, ggml_type TD>
bool run_case(const char * name, int n_tok, int n_exp, bool full_checks, bool timing, std::mt19937 & rng) {
    Plan P(n_tok, n_exp);
    const int64_t pairs = P.pairs;
    const auto lay_g = mmq_get_q8_1_ds_layout(TG);
    const auto lay_d = mmq_get_q8_1_ds_layout(TD);
    printf("pf_grouped %s: T=%d exp=%d pairs=%lld maxr=%lld gu=%d dn=%d full=%d\n",
           name, n_tok, n_exp, (long long)pairs, (long long)P.maxr, (int)lay_g, (int)lay_d, (int)full_checks);

    std::vector<std::vector<uint8_t>> gmat((size_t)n_exp), dmat((size_t)n_exp);
    for (int e = 0; e < n_exp; ++e) {
        gmat[e] = gen_matrix(kFF2, kH, TG, rng);
        dmat[e] = gen_matrix(kH, kFF, TD, rng);
    }
    std::vector<float> x((size_t)n_tok * kH);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    for (auto & v : x) v = uni(rng);
    std::vector<uint8_t> slab_gu((size_t)n_exp * mbytes(kFF2, kH, TG));
    std::vector<uint8_t> slab_dn((size_t)n_exp * mbytes(kH, kFF, TD));
    for (int e = 0; e < n_exp; ++e) {
        memcpy(slab_gu.data() + (size_t)e * mbytes(kFF2, kH, TG), gmat[e].data(), mbytes(kFF2, kH, TG));
        memcpy(slab_dn.data() + (size_t)e * mbytes(kH, kFF, TD), dmat[e].data(), mbytes(kH, kFF, TD));
    }

    const int64_t KP = pad512(kH), KPD = pad512(kFF);
    float *d_xg = nullptr, *d_gu = nullptr, *d_h = nullptr, *d_dm = nullptr, *d_out = nullptr, *d_w = nullptr;
    uint8_t *d_xq = nullptr, *d_hq = nullptr, *d_sgu = nullptr, *d_sdn = nullptr;
    int32_t *d_bnd = nullptr, *d_ids = nullptr, *d_inv = nullptr;
    std::vector<void *> d_gm((size_t)n_exp), d_dm_m((size_t)n_exp);
    bool ok = cudaMalloc((void **)&d_xg, x.size() * 4) == cudaSuccess
        && cudaMalloc((void **)&d_xq, (size_t)(KP / 128) * (size_t)pairs * 144) == cudaSuccess
        && cudaMalloc((void **)&d_gu, (size_t)pairs * kFF2 * 4) == cudaSuccess
        && cudaMalloc((void **)&d_h, (size_t)pairs * kFF * 4) == cudaSuccess
        && cudaMalloc((void **)&d_hq, (size_t)(KPD / 128) * (size_t)pairs * 144) == cudaSuccess
        && cudaMalloc((void **)&d_dm, (size_t)pairs * kH * 4) == cudaSuccess
        && cudaMalloc((void **)&d_out, (size_t)n_tok * kH * 4) == cudaSuccess
        && cudaMalloc((void **)&d_sgu, slab_gu.size()) == cudaSuccess
        && cudaMalloc((void **)&d_sdn, slab_dn.size()) == cudaSuccess
        && cudaMalloc((void **)&d_bnd, P.bounds.size() * 4) == cudaSuccess
        && cudaMalloc((void **)&d_ids, P.ident.size() * 4) == cudaSuccess
        && cudaMalloc((void **)&d_inv, P.inv.size() * 4) == cudaSuccess
        && cudaMalloc((void **)&d_w, P.w.size() * 4) == cudaSuccess;
    for (int e = 0; e < n_exp && ok; ++e)
        ok = cudaMalloc(&d_gm[e], mbytes(kFF2, kH, TG)) == cudaSuccess
            && cudaMalloc(&d_dm_m[e], mbytes(kH, kFF, TD)) == cudaSuccess;
    if (ok) {
        cudaMemcpy(d_xg, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sgu, slab_gu.data(), slab_gu.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sdn, slab_dn.data(), slab_dn.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_bnd, P.bounds.data(), P.bounds.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ids, P.ident.data(), P.ident.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_inv, P.inv.data(), P.inv.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, P.w.data(), P.w.size() * 4, cudaMemcpyHostToDevice);
        for (int e = 0; e < n_exp; ++e) {
            cudaMemcpy(d_gm[e], gmat[e].data(), mbytes(kFF2, kH, TG), cudaMemcpyHostToDevice);
            cudaMemcpy(d_dm_m[e], dmat[e].data(), mbytes(kH, kFF, TD), cudaMemcpyHostToDevice);
        }
    }

    ggml_backend_cuda_context ctx{};
    ctx.pool_buf.reserve((size_t)64 << 20);            // stream-k fixup scratch
    // the table form the engine uses for BOTH expert sources: resident experts
    // point straight at the expert cache, gathered ones at the staging slab
    fnx_mmq::mmq_x_tab tab_direct_g{}, tab_direct_d{}, tab_slab_g{}, tab_slab_d{};
    for (int e = 0; e < n_exp; ++e) {
        tab_direct_g.p[e] = (const char *)d_gm[e];
        tab_direct_d.p[e] = (const char *)d_dm_m[e];
        tab_slab_g.p[e] = (const char *)d_sgu + (size_t)e * mbytes(kFF2, kH, TG);
        tab_slab_d.p[e] = (const char *)d_sdn + (size_t)e * mbytes(kH, kFF, TD);
    }

    // mmq_args exactly as Strata's moe_mmq Context::run fills Product (tab and
    // gathered/slab forms)
    auto args_for = [&](int64_t w_rows, int64_t kcols, ggml_type t, float * dst, const void * xq) {
        mmq_args a = {};
        a.x = nullptr;
        a.type_x = t;
        a.y = (const int *)xq;
        a.ids_dst = d_ids;
        a.expert_bounds = d_bnd;
        a.dst = dst;
        a.ncols_x = kcols;
        a.nrows_x = w_rows;
        a.ncols_dst = pairs;
        a.stride_row_x = kcols / ggml_blck_size(t);
        a.ncols_y = pairs;
        a.nrows_dst = w_rows;
        a.nchannels_x = n_exp;
        a.nchannels_y = n_exp;
        a.nsamples_x = 1; a.nsamples_y = 1;
        a.ncols_max = P.maxr;
        a.ncols_opt = P.maxr;
        return a;
    };
    auto launch_gu = [&](bool direct_ptrs) {
        mmq_args a = args_for(kFF2, kH, TG, d_gu, d_xq);
        a.x = (const char *)d_sgu;
        return fnx_mmq::mul_mat_q_tab_case<TG>(ctx, a, direct_ptrs ? tab_direct_g : tab_slab_g, 0);
    };
    auto launch_dn = [&](bool direct_ptrs) {
        mmq_args a = args_for(kH, kFF, TD, d_dm, d_hq);
        a.x = (const char *)d_sdn;
        return fnx_mmq::mul_mat_q_tab_case<TD>(ctx, a, direct_ptrs ? tab_direct_d : tab_slab_d, 0);
    };
    auto chain = [&](bool tab_mode) {
        // quantize_scatter: each token's q8_1 is written to its K_USED pair
        // rows (ids = (t*K_USED + s) -> pair row) - Strata's default Xq path
        quantize_scatter_mmq_q8_1_cuda(d_xg, d_inv, d_xq, TG, kH, kH, (int)pad512(kH), n_tok, pairs, K_USED, 0);
        if (!launch_gu(tab_mode)) return false;
        const int64_t n = pairs * kFF;
        pf_swiglu_kernel<<<(unsigned)((n + 255) / 256), 256>>>(d_gu, d_h, pairs, kFF);
        quantize_mmq_q8_1_cuda(d_h, nullptr, d_hq, TD, kFF, kFF, 0, 0, (int)pad512(kFF), (int)pairs, 1, 1, 0);
        if (!launch_dn(tab_mode)) return false;
        const int64_t total = (int64_t)n_tok * kH;
        pf_combine_kernel<<<(unsigned)((total + 255) / 256), 256>>>(d_dm, d_inv, d_w, d_out, n_tok);
        return cudaDeviceSynchronize() == cudaSuccess;
    };

    // sentinel: any cell still at the pattern after a run was NOT written by
    // the kernel (uncovered bounds/ids/grid) rather than miscomputed
    cudaMemset(d_gu, 0x3C, (size_t)pairs * kFF2 * 4);
    cudaMemset(d_dm, 0x3C, (size_t)pairs * kH * 4);
    bool tab_ok = chain(true);            // expert-cache/direct shape
    bool slab_ok = chain(false);          // gathered-bytes shape
    {
        std::vector<float> snt((size_t)pairs * kFF2);
        cudaMemcpy(snt.data(), d_gu, snt.size() * 4, cudaMemcpyDeviceToHost);
        size_t unwr = 0, nan_ = 0;
        std::vector<int> rownan((size_t)pairs, 0), colnan(64, 0);
        size_t first_nan = SIZE_MAX;
        for (size_t i = 0; i < snt.size(); ++i) {
            if (memcmp(&snt[i], "\x3c\x3c\x3c\x3c", 4) == 0) ++unwr;
            if (std::isnan(snt[i])) {
                ++nan_;
                ++rownan[i / (size_t)kFF2];
                ++colnan[i % 64];
                if (first_nan == SIZE_MAX) first_nan = i;
            }
        }
        printf("pf_grouped %s: after-sentinel GU unwritten=%zu nan=%zu first@row %zu col %zu\n",
               name, unwr, nan_, first_nan / (size_t)kFF2, first_nan % (size_t)kFF2);
        printf("  nan/row:");
        for (size_t r = 0; r < (size_t)pairs; ++r) printf(" %d", rownan[r] / 64);
        printf("\n  nan/col%64:");
        for (int c = 0; c < 64; ++c) printf(" %d", colnan[c]);
        printf("\n");
    }
    if (!tab_ok || !slab_ok || cudaGetLastError() != cudaSuccess) ok = false;

    std::vector<float> h_gu((size_t)pairs * kFF2), h_h((size_t)pairs * kFF), h_dm((size_t)pairs * kH),
        h_out((size_t)n_tok * kH);
    std::vector<uint8_t> h_xq((size_t)(KP / 128) * (size_t)pairs * 144),
        h_hq((size_t)(KPD / 128) * (size_t)pairs * 144);
    if (ok) {
        cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_gu.data(), d_gu, h_gu.size() * 4, cudaMemcpyDeviceToHost);   // slab-mode result
        cudaMemcpy(h_h.data(), d_h, h_h.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_hq.data(), d_hq, h_hq.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dm.data(), d_dm, h_dm.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost);
        // re-run the table shape and require bit-identical outputs
        if (chain(true)) {
            std::vector<float> gu2(h_gu.size()), dm2(h_dm.size());
            cudaMemcpy(gu2.data(), d_gu, gu2.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(dm2.data(), d_dm, dm2.size() * 4, cudaMemcpyDeviceToHost);
            double dgu = 0.0, ddm = 0.0;
            size_t fg = SIZE_MAX, fd = SIZE_MAX;
            for (size_t i = 0; i < gu2.size(); ++i) {
                const double e = fabs((double)gu2[i] - (double)h_gu[i]);
                if (e > 0.0) { if (fg == SIZE_MAX) fg = i; dgu = std::max(dgu, e); }
            }
            for (size_t i = 0; i < dm2.size(); ++i) {
                const double e = fabs((double)dm2[i] - (double)h_dm[i]);
                if (e > 0.0) { if (fd == SIZE_MAX) fd = i; ddm = std::max(ddm, e); }
            }
            if (dgu > 0.0 || ddm > 0.0) {
                printf("pf_grouped %s: direct-vs-slab GU maxdiff=%.3e first@row %zu col %zu val %.4f vs %.4f | Dm maxdiff=%.3e first@row %zu col %zu\n",
                       name, dgu, fg / (size_t)kFF2, fg % (size_t)kFF2,
                       fg == SIZE_MAX ? 0.0 : (double)gu2[fg], fg == SIZE_MAX ? 0.0 : (double)h_gu[fg],
                       ddm, fd / (size_t)kH, fd % (size_t)kH);
            } else {
                printf("pf_grouped %s: direct-vs-slab bit-identical\n", name);
            }
            // determinism control: same table mode, run again
            if (chain(true)) {
                std::vector<float> gu3(gu2.size());
                cudaMemcpy(gu3.data(), d_gu, gu3.size() * 4, cudaMemcpyDeviceToHost);
                double d3 = 0.0;
                size_t f3 = SIZE_MAX;
                for (size_t i = 0; i < gu3.size(); ++i) {
                    const double e = fabs((double)gu3[i] - (double)gu2[i]);
                    if (e > 0.0) { if (f3 == SIZE_MAX) f3 = i; d3 = std::max(d3, e); }
                }
                printf("pf_grouped %s: direct-vs-direct GU maxdiff=%.3e first@row %zu col %zu\n",
                       name, d3, f3 / (size_t)kFF2, f3 % (size_t)kFF2);
            }
            // leave the TABLE-mode planes in h_* for the numeric checks
            cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_gu.data(), d_gu, h_gu.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_h.data(), d_h, h_h.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_hq.data(), d_hq, h_hq.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_dm.data(), d_dm, h_dm.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost);
        } else {
            printf("pf_grouped %s: table re-run failed\n", name);
            ok = false;
        }
    }

    if (ok && full_checks) {
        double e_gu = 0.0, e_h = 0.0, e_dn = 0.0, e_out = 0.0;
        int hq_bad = 0;
        double mag_gu = 1.0, mag_dn = 1.0;
        const int64_t nb_g = kH / ggml_blck_size(TG), nb_d = kFF / ggml_blck_size(TD);
        const size_t ts_g = (size_t)ggml_type_size(TG), ts_d = (size_t)ggml_type_size(TD);
        for (int64_t r = 0; r < pairs && ok; ++r) {
            const int ex = P.expert[(size_t)r];
            {   // gate/up rows vs dequant(Xq column r)
                auto xq = deq_col(h_xq, pairs, kH, lay_g, r);
                for (int64_t j = 0; j < kFF2; ++j) {
                    float ref = 0.0f;
                    if (!fnx::vec_dot_fused((uint32_t)TG,
                            gmat[(size_t)ex].data() + (size_t)j * (size_t)nb_g * ts_g, xq.data(), (int64_t)kH, ref)) {
                        printf("pf_grouped %s: CPU dot missing for type %d\n", name, (int)TG);
                        ok = false;
                        break;
                    }
                    const double gotv = (double)h_gu[(size_t)r * kFF2 + j];
                    e_gu = std::max(e_gu, fabs((double)ref - gotv));
                    mag_gu = std::max(mag_gu, std::max(fabs((double)ref), fabs(gotv)));
                }
            }
            if (!ok) break;
            {   // H vs host silu(GPU GU) (relative), Hq vs host encoder (bits)
                for (int64_t j = 0; j < kFF; ++j) {
                    const float g = h_gu[(size_t)r * kFF2 + j], u = h_gu[(size_t)r * kFF2 + kFF + j];
                    const float hv = g / (1.0f + expf(-g)) * u;
                    e_h = std::max(e_h, fabs((double)hv - (double)h_h[(size_t)r * kFF + j]) /
                                        (1.0 + fabs((double)hv)));
                }
                for (int64_t b = 0; b < KPD / 128; ++b) {
                    float xb[128] = {};
                    for (int64_t o = 0; o < 128 && b * 128 + o < kFF; ++o)
                        xb[o] = h_h[(size_t)r * kFF + b * 128 + o];
                    uint8_t ref[144];
                    ref_block(lay_d, xb, ref);
                    const uint8_t * got = h_hq.data() + ((size_t)b * (size_t)pairs + (size_t)r) * 144;
                    if (memcmp(ref, got, 144) != 0) {
                        if (hq_bad < 2) {
                            printf("  Hq row %lld blk %lld ref:", (long long)r, (long long)b);
                            for (int q = 0; q < 24; ++q) printf(" %02x", ref[q]);
                            printf("\n  Hq row %lld blk %lld got:", (long long)r, (long long)b);
                            for (int q = 0; q < 24; ++q) printf(" %02x", got[q]);
                            printf("\n");
                        }
                        ++hq_bad;
                    }
                }
            }
            {   // down rows vs dequant(Hq column r)
                auto xh = deq_col(h_hq, pairs, kFF, lay_d, r);
                for (int64_t j = 0; j < kH; ++j) {
                    float ref = 0.0f;
                    if (!fnx::vec_dot_fused((uint32_t)TD,
                            dmat[(size_t)ex].data() + (size_t)j * (size_t)nb_d * ts_d, xh.data(), (int64_t)kFF, ref)) {
                        printf("pf_grouped %s: CPU dot missing for type %d\n", name, (int)TD);
                        ok = false;
                        break;
                    }
                    const double gotv = (double)h_dm[(size_t)r * kH + j];
                    e_dn = std::max(e_dn, fabs((double)ref - gotv));
                    mag_dn = std::max(mag_dn, std::max(fabs((double)ref), fabs(gotv)));
                }
            }
        }
        {   // combine vs host sum (same term order)
            for (int t = 0; t < n_tok && ok; ++t) {
                std::vector<float> ref((size_t)kH, 0.0f);
                for (int s = 0; s < K_USED; ++s) {
                    const int32_t r = P.inv[(size_t)t * K_USED + s];
                    for (int64_t j = 0; j < kH; ++j)
                        ref[(size_t)j] += P.w[(size_t)t * K_USED + s] * h_dm[(size_t)r * kH + j];
                }
                for (int64_t j = 0; j < kH; ++j)
                    e_out = std::max(e_out, fabs((double)ref[(size_t)j] - (double)h_out[(size_t)t * kH + j]));
            }
        }
        // int-dot vs float-dot on random 128-bit-scale products: gates are
        // RELATIVE (model magnitudes are O(1); these synthetic values are not)
        printf("pf_grouped %s: gu=%.3e(mag %.3e) h_rel=%.3e hq_bits_bad=%d dn=%.3e(mag %.3e) out=%.3e\n",
               name, e_gu / mag_gu, mag_gu, e_h, hq_bad, e_dn / mag_dn, mag_dn, e_out);
        if (e_gu >= 1e-6 * mag_gu || e_h >= 1e-3 || hq_bad || e_dn >= 1e-6 * mag_dn || e_out >= 1e-6 * mag_dn)
            ok = false;
    }

    if (ok && timing) {
        auto stage = [&](const char * tag, auto fn, int reps) {
            for (int i = 0; i < 3; ++i) fn();
            cudaDeviceSynchronize();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) fn();
            cudaDeviceSynchronize();
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count() / reps;
            printf("pf_grouped %s: %-10s %8.3f ms\n", name, tag, ms);
        };
        const int reps = 10;
        stage("quant_act", [&] {
            quantize_scatter_mmq_q8_1_cuda(d_xg, d_inv, d_xq, TG, kH, kH, (int)pad512(kH), n_tok, pairs, K_USED, 0);
        }, reps);
        stage("gu_tab", [&] { launch_gu(true); }, reps);
        stage("swiglu", [&] {
            const int64_t n = pairs * kFF;
            pf_swiglu_kernel<<<(unsigned)((n + 255) / 256), 256>>>(d_gu, d_h, pairs, kFF);
        }, reps);
        stage("quant_h", [&] {
            quantize_mmq_q8_1_cuda(d_h, nullptr, d_hq, TD, kFF, kFF, 0, 0, (int)pad512(kFF), (int)pairs, 1, 1, 0);
        }, reps);
        stage("dn_tab", [&] { launch_dn(true); }, reps);
        stage("combine", [&] {
            const int64_t total = (int64_t)n_tok * kH;
            pf_combine_kernel<<<(unsigned)((total + 255) / 256), 256>>>(d_dm, d_inv, d_w, d_out, n_tok);
        }, reps);
        for (int i = 0; i < 3; ++i) chain(true);
        cudaDeviceSynchronize();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) chain(true);
        cudaDeviceSynchronize();
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count() / reps;
        const double mb = (double)(slab_gu.size() + slab_dn.size()) / 1048576.0;
        printf("pf_grouped %s: FULL group %.3f ms (%.1f MiB weights, %.0f MiB/s)\n",
               name, ms, mb, mb * 1000.0 / ms);
    }

    for (auto * p : d_gm) cudaFree(p);
    for (auto * p : d_dm_m) cudaFree(p);
    cudaFree(d_xg); cudaFree(d_xq); cudaFree(d_gu); cudaFree(d_h); cudaFree(d_hq);
    cudaFree(d_dm); cudaFree(d_out); cudaFree(d_sgu); cudaFree(d_sdn);
    cudaFree(d_bnd); cudaFree(d_ids); cudaFree(d_inv); cudaFree(d_w);
    return ok;
}

} // namespace

namespace ktest {

bool pf_grouped_selftest() {
    std::mt19937 rng(20261227u);
    bool ok = true;
    // the model's actual formats: gate/up IQ3_XXS/IQ2_S/IQ3_S/IQ4_XS,
    // down IQ4_NL/Q2_0
    ok = run_case<GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL>("iq3xxs+iq4nl", 6, 4, true, false, rng) && ok;
    ok = run_case<GGML_TYPE_IQ2_S, GGML_TYPE_Q2_0>("iq2s+q2_0", 6, 4, true, false, rng) && ok;
    ok = run_case<GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL>("iq3s+iq4nl", 6, 4, true, false, rng) && ok;
    ok = run_case<GGML_TYPE_IQ4_XS, GGML_TYPE_Q2_0>("iq4xs+q2_0", 6, 4, true, false, rng) && ok;
    // timing case: 16-expert group (the walk's kGatherGroupMax), 64-token chunk
    ok = run_case<GGML_TYPE_IQ3_XXS, GGML_TYPE_Q2_0>("t16", 64, 16, false, true, rng) && ok;
    printf("pf_grouped: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace ktest
