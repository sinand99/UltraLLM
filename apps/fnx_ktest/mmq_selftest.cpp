// apps/fnx_ktest/mmq_selftest.cpp - §23 row 1.2: the grouped IQ MMQ contract test.
//
// A) Context::run (llama.cpp mul_mat_q over a gathered expert group, q8_1 activations)
//    vs a HOST reference: the xq bytes MMQ actually consumed are D2H'd and dequantized
//    here (block_q8_1_mmq = 128 int8 + 4 float scales per 128 values, D4 for all six
//    types), weights via ggml-quants.c dequantize_row_*. The float reference differs from
//    MMQ only by accumulation order, so the tolerance is tight (rtol 1e-3).
// B) the pointer-table launch (mmq_tab_instance_*) vs the gathered launch: BIT-EXACT
//    (Strata's prefill_mmq_tab_test rule - same tiles, only the base addressing differs).
// C) quantize_scatter vs quantize: the same bytes, and the same Product output BIT-EXACT.
// All six x-types the engine uses: gate/up IQ3_XXS IQ3_S IQ2_S IQ4_XS, down IQ4_NL Q2_0.
//
// NOTE: this file also proves the per-CUDA-TU IEEE flags are present in whatever build
// linked the strata::prefill::mmq objects (act_q81_selftest is the q8_1 half of that
// guard; C's bit-exactness is the MMQ-side half).

#include "mmq_selftest.cuh"

#include "moe_mmq.hpp"

#include "ggml.h"
#include "quant_ref.h"   // fnx::dequantize_row - the engine's self-contained CPU dequant reference

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ktest {
namespace {

namespace mmq = strata::prefill::mmq;

uint64_t xs(uint64_t& st) {   // deterministic xorshift64*
    st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
    return st * 0x2545F4914F6CDD1Dull;
}

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("mmq_selftest: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

// dequantize `nexp` [rows, cols] expert matrices with the engine's CPU reference
// (quant_ref.cpp - same ggml tables, independent of the GPU code under test).
bool deq_weights(int t, const uint8_t* bytes, size_t bytes_per_matrix, int nexp, int64_t vals,
                 std::vector<float>& out) {
    out.assign((size_t)vals * nexp, 0.0f);
    for (int e = 0; e < nexp; ++e)
        if (!fnx::dequantize_row((uint32_t)t, bytes + (size_t)e * bytes_per_matrix,
                                 out.data() + (size_t)e * vals, vals)) return false;
    return true;
}

// dequantize one q8_1_mmq row: `cols` values from a `rows_total`-row buffer.
// The buffer is BLOCK-MAJOR (quantize.cu: ib = k_block*ne1 + row; MMQ reads it the
// same way): column block b of row k lives at block index b*rows_total + k, 144
// bytes each. block_q8_1_mmq (mmq.cuh): 16-byte scale union FIRST (D4: float d[4],
// one scale per 32 values - all six engine types map to D4), then 128 qs.
void deq_q8_1_mmq(const uint8_t* xq, int64_t row, int cols, int64_t rows_total, std::vector<float>& out) {
    const int64_t ne0 = ((cols + 511) / 512) * 512;          // pad512(cols) - what the kernel writes
    out.assign((size_t)cols, 0.0f);
    for (int64_t b = 0; b < ne0 / 128; ++b) {
        const uint8_t* blk = xq + (size_t)(b * rows_total + row) * 144;
        // block_q8_1_mmq (mmq.cuh): the 16-byte scale union comes FIRST (D4: float
        // d[4], one scale per 32 values - all six engine types map to D4), then 128 qs.
        float d[4];
        std::memcpy(d, blk, 16);
        const int8_t* qs = (const int8_t*)(blk + 16);
        for (int i = 0; i < 32; ++i) {
            for (int j = 0; j < 4; ++j) {
                const int64_t c = b * 128 + j * 32 + i;
                if (c < cols) out[(size_t)c] = (float)qs[j * 32 + i] * d[j];
            }
        }
    }
}

bool one_type(int t, mmq::Context& ctx) {
    const int64_t WROWS = 128, WCOLS = 256;
    const int NEXP = 2;
    const int64_t rows = 4;                    // cr rows: e0 rows 0..1, e1 rows 2..3
    const int64_t tokens = 2;                  // ids {0,1,0,1}: each token appears exactly k_used=2 times
    const size_t eb = mmq::matrix_bytes(t, WROWS, WCOLS);
    if (!eb) { std::printf("mmq_selftest: matrix_bytes(%d)=0\n", t); return false; }

    // ---- host inputs ----
    uint64_t st = 0x9E3779B97F4A7C15ull ^ (uint64_t)t * 0x100000001B3ull;
    std::vector<uint8_t> wbytes((size_t)eb * NEXP);
    for (auto& b : wbytes) b = (uint8_t)xs(st);
    std::vector<float> x((size_t)tokens * WCOLS);
    for (auto& f : x) f = ((float)(xs(st) % 4001) - 2000.0f) / 500.0f;   // [-4,4]

    std::vector<float> wdeq;
    if (!deq_weights(t, wbytes.data(), eb, NEXP, WROWS * WCOLS, wdeq)) {
        std::printf("mmq_selftest: no dequant for type %d\n", t);
        return false;
    }

    // ---- device buffers ----
    void *G = nullptr, *XQ = nullptr, *D = nullptr, *D2 = nullptr, *BND = nullptr, *IDT = nullptr, *X = nullptr,
         *IDS = nullptr, *SLOT = nullptr, *XQ2 = nullptr;
    const int64_t ids_rows = (int64_t)mmq::mmq_ids_table_rows((uint64_t)rows, (uint64_t)rows);
    const size_t xq_bytes = mmq::q8_bytes(rows, WCOLS), xq2_bytes = mmq::q8_bytes(tokens * 2, WCOLS);
    bool ok = ck(cudaMalloc(&G, eb * NEXP + 256), "malloc G") &&
              ck(cudaMalloc(&XQ, xq_bytes), "malloc XQ") && ck(cudaMalloc(&XQ2, xq2_bytes), "malloc XQ2") &&
              ck(cudaMalloc(&D, (size_t)rows * WROWS * 4), "malloc D") &&
              ck(cudaMalloc(&D2, (size_t)rows * WROWS * 4), "malloc D2") &&
              ck(cudaMalloc(&BND, (NEXP + 1) * 4 + ids_rows * 4 + tokens * 2 * 4 + 64), "malloc small") &&
              ck(cudaMalloc(&X, x.size() * 4), "malloc X");
    int32_t* IDT_p = nullptr; int32_t* BND_p = (int32_t*)BND;
    if (ok) ok = ck(cudaMemcpy(X, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "H2D X") &&
                ck(cudaMemcpy(G, wbytes.data(), eb * NEXP, cudaMemcpyHostToDevice), "H2D G");
    const int32_t h_ids[4] = {0, 1, 0, 1};
    const int32_t h_bnd[3] = {0, 2, 4};
    int32_t* IDS_p = BND_p + (NEXP + 1);
    IDT_p = IDS_p + 4;
    int32_t* SLOT_p = IDT_p + ids_rows;
    if (ok) {
        ok = ck(cudaMemcpy(BND_p, h_bnd, sizeof h_bnd, cudaMemcpyHostToDevice), "H2D bounds") &&
             ck(cudaMemcpy(IDS_p, h_ids, sizeof h_ids, cudaMemcpyHostToDevice), "H2D ids");
    }
    if (ok) mmq::iota(IDT_p, ids_rows, nullptr);

    // ---- A: quantize + Product ----
    if (ok) mmq::quantize((const float*)X, IDS_p, XQ, t, WCOLS, WCOLS, rows, nullptr);
    ok = ok && ck(cudaGetLastError(), "quantize");
    mmq::Product p;
    p.w = G; p.type = t; p.w_rows = WROWS; p.w_cols = WCOLS; p.expert_bytes = eb;
    p.n = NEXP; p.xq = XQ; p.bounds = BND_p; p.ids = IDT_p;
    p.total_rows = rows; p.max_rows = 2; p.dst = (float*)D; p.ld_dst = (int64_t)WROWS;
    if (ok) ctx.run(p, nullptr);
    ok = ok && ck(cudaGetLastError(), "run A");

    // D2H the exact bytes MMQ consumed
    std::vector<uint8_t> h_xq((size_t)xq_bytes);
    std::vector<float> h_d((size_t)rows * WROWS);
    if (ok) ok = ck(cudaMemcpy(h_xq.data(), XQ, xq_bytes, cudaMemcpyDeviceToHost), "D2H xq") &&
                 ck(cudaMemcpy(h_d.data(), D, h_d.size() * 4, cudaMemcpyDeviceToHost), "D2H D");

    // reference
    if (ok) {
        double worst = 0.0;
        for (int64_t k = 0; k < rows; ++k) {
            std::vector<float> a;
            deq_q8_1_mmq(h_xq.data(), k, (int)WCOLS, rows, a);
            const int e = k < 2 ? 0 : 1;
            const float* wrow = wdeq.data() + (size_t)e * WROWS * WCOLS;
            for (int64_t r = 0; r < WROWS; ++r) {
                double s = 0.0;
                const float* wr = wrow + (size_t)r * WCOLS;
                for (int64_t c = 0; c < WCOLS; ++c) s += (double)a[(size_t)c] * (double)wr[(size_t)c];
                const double got = h_d[(size_t)k * WROWS + r];
                const double tol = 1e-3 * (std::fabs(s) + 1.0);
                if (std::fabs(got - s) > tol) {
                    std::printf("mmq_selftest: t=%d row %lld out %lld ref %.6f got %.6f\n", t, (long long)k,
                                (long long)r, s, got);
                    ++worst;
                }
            }
        }
        if (worst) { std::printf("mmq_selftest: type %d A: %.0f bad outputs\n", t, worst); ok = false; }
        else std::printf("mmq_selftest: type %d A ok (%lldx%lld x %lld rows)\n", t, (long long)WROWS,
                         (long long)WCOLS, (long long)rows);
    }

    // ---- B: pointer-table launch, bit-exact ----
    if (ok) {
        mmq::WeightTab tab;
        for (int e = 0; e < NEXP; ++e) tab.p[e] = (const uint8_t*)G + (size_t)e * eb;
        mmq::Product pt = p;
        pt.tab = &tab; pt.dst = (float*)D2;
        ctx.run(pt, nullptr);
        ok = ok && ck(cudaGetLastError(), "run B");
        std::vector<float> h_d2(h_d.size());
        if (ok) ok = ck(cudaMemcpy(h_d2.data(), D2, h_d2.size() * 4, cudaMemcpyDeviceToHost), "D2H D2");
        // BITWISE compare (memcmp on the raw bytes - float != would call equal NaN buffers different)
        if (ok && std::memcmp(h_d.data(), h_d2.data(), h_d.size() * 4) != 0) {
            size_t nd = 0, first = 0;
            for (size_t i = 0; i < h_d.size(); ++i)
                if (std::memcmp(&h_d[i], &h_d2[i], 4) != 0) { if (!nd) first = i; ++nd; }
            std::printf("mmq_selftest: type %d B: tab != gathered: %zu/%zu differ, first idx %zu (row %zu out %zu): got %.6f vs %.6f\n",
                        t, nd, h_d.size(), first, first / (size_t)WROWS, first % (size_t)WROWS, h_d[first], h_d2[first]);
            ok = false;
        }
        else if (ok) std::printf("mmq_selftest: type %d B ok (tab bit-exact)\n", t);
    }

    // ---- C: quantize_scatter vs quantize: same bytes, Product bit-exact ----
    if (ok) {
        // ids {0,1,0,1}: every token appears exactly k_used=2 times; slot = inverse of ids
        const int32_t h_slot[4] = {0, 2, 1, 3};
        ok = ck(cudaMemcpy(SLOT_p, h_slot, sizeof h_slot, cudaMemcpyHostToDevice), "H2D slot");
        if (ok) {
            mmq::quantize_scatter((const float*)X, SLOT_p, IDS_p, XQ2, t, WCOLS, WCOLS, tokens, 2, nullptr);
            ok = ok && ck(cudaGetLastError(), "quantize_scatter C");
        }
        std::vector<uint8_t> h1(xq_bytes), h2(xq2_bytes);
        if (ok) ok = ck(cudaMemcpy(h1.data(), XQ, xq_bytes, cudaMemcpyDeviceToHost), "D2H xq g") &&
                     ck(cudaMemcpy(h2.data(), XQ2, xq2_bytes, cudaMemcpyDeviceToHost), "D2H xq s");
        if (ok) {
            // the scatter buffer must equal the gather buffer byte for byte over the WRITTEN
            // region (block-major: pad512(cols)/128 column-blocks x rows x 144B; q8_bytes'
            // trailing 128-block ids-margin is never written by either kernel)
            const size_t written = (size_t)((((WCOLS + 511) / 512) * 512) / 128) * (size_t)rows * 144;
            if (std::memcmp(h1.data(), h2.data(), written) != 0) {
                std::printf("mmq_selftest: type %d C: xq bytes differ (scatter vs gather)\n", t);
                ok = false;
            }
        }
        if (ok) {
            mmq::Product pc = p;
            pc.xq = XQ2;   // same bounds / ids / rows as A
            ctx.run(pc, nullptr);
            ok = ok && ck(cudaGetLastError(), "run C");
            std::vector<float> h_dc(h_d.size());
            if (ok) ok = ck(cudaMemcpy(h_dc.data(), D, h_dc.size() * 4, cudaMemcpyDeviceToHost), "D2H DC");
            if (ok && std::memcmp(h_dc.data(), h_d.data(), h_d.size() * 4) != 0) {
                std::printf("mmq_selftest: type %d C: product through scatter xq differs\n", t); ok = false;
            }
            else if (ok) std::printf("mmq_selftest: type %d C ok (scatter bit-exact)\n", t);
        }
    }

    cudaFree(G); cudaFree(XQ); cudaFree(XQ2); cudaFree(D); cudaFree(D2);
    cudaFree(BND); cudaFree(X);
    return ok;
}

}  // namespace

// D) full ENGINE geometry launch smoke (repro of the fnx_fwd mmq.cuh:1411 crash):
//    gu: w=[2*FE,E]=[1280,2560] x16 experts, xq rows=5120 (T=512), max_rows=32;
//    dn: w=[E,FE]=[2560,640]. Launch + sync + no-NaN check (no host ref: too big).
bool case_d(int t, mmq::Context& ctx, int64_t MAXR, int32_t GRP) {
    const bool gu = (t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ2_S ||
                     t == GGML_TYPE_IQ3_S || t == GGML_TYPE_IQ4_XS);
    const int64_t WROWS = gu ? 1280 : 2560, WCOLS = gu ? 2560 : 640;
    const int NEXP = 16; const int64_t ROWS = 5120;
    // GRP = rows this expert-group owns in the shared xq buffer. Engine bounds
    // cover ONLY the group's slice; 320/5120 is full-cover, 51/205 reproduces
    // the failing small-group launch (ntx=1 -> J=64 stream-k fixup path).
    const size_t eb = mmq::matrix_bytes(t, WROWS, WCOLS);
    auto ck = [](cudaError_t e, const char* w) {
        if (e != cudaSuccess) { std::printf("mmq D: %s: %s\n", w, cudaGetErrorString(e)); return false; }
        return true;
    };
    void *G = nullptr, *XQ = nullptr, *D = nullptr, *BND = nullptr, *IDT = nullptr;
    bool ok = ck(cudaMalloc(&G, eb * NEXP + 1024), "alloc G") &&
              ck(cudaMalloc(&XQ, mmq::q8_bytes(ROWS, WCOLS)), "alloc XQ") &&
              ck(cudaMalloc(&D, (size_t)ROWS * WROWS * 4), "alloc D") &&
              ck(cudaMemset(D, 0, (size_t)ROWS * WROWS * 4), "zero D") &&
              ck(cudaMalloc(&BND, (NEXP + 1) * 4), "alloc BND") &&
              ck(cudaMalloc(&IDT, (size_t)(ROWS + 512) * 4), "alloc IDT");
    if (!ok) { cudaFree(G); cudaFree(XQ); cudaFree(D); cudaFree(BND); cudaFree(IDT); return false; }
    // engine invariant: bounds cover EVERY xq row, monotonically; expert 0 holds
    // the maximum (MAXR) so the launch grid exercises its worst case.
    std::vector<int32_t> bnd(NEXP + 1), idt((size_t)ROWS + 512);
    {
        int32_t acc = 0;
        const int32_t rest = (int32_t)((GRP - MAXR) / (NEXP - 1));
        for (int e = 0; e < NEXP; ++e) {
            bnd[e] = acc;
            acc += (e == 0) ? (int32_t)MAXR : rest;
            if (e == NEXP - 1) acc = GRP;
        }
        bnd[NEXP] = GRP;
    }
    for (size_t i = 0; i < idt.size(); ++i) idt[i] = (int32_t)i;
    ok = ok && ck(cudaMemcpy(BND, bnd.data(), (size_t)(NEXP + 1) * 4, cudaMemcpyHostToDevice), "H2D bnd") &&
         ck(cudaMemcpy(IDT, idt.data(), idt.size() * 4, cudaMemcpyHostToDevice), "H2D idt");
    ok = ck(cudaMemcpy(G, std::vector<uint8_t>((size_t)eb * NEXP, 0x11).data(), eb * NEXP, cudaMemcpyHostToDevice), "H2D G");
    // xq: fill with a plausible q8_1 pattern via the engine quantizer on zeros
    std::vector<float> zeros((size_t)ROWS * WCOLS, 0.01f);
    void* Xf = nullptr;
    ok = ok && ck(cudaMalloc(&Xf, zeros.size() * 4), "alloc Xf") &&
         ck(cudaMemcpy(Xf, zeros.data(), zeros.size() * 4, cudaMemcpyHostToDevice), "H2D Xf");
    if (ok) {
        mmq::iota((int32_t*)IDT, (int64_t)idt.size(), nullptr);
        mmq::quantize((const float*)Xf, nullptr, XQ, t, WCOLS, WCOLS, ROWS, nullptr, nullptr);
        ok = ck(cudaGetLastError(), "quantize D");
    }
    if (ok) {
        mmq::Product p;
        p.w = (const uint8_t*)G; p.type = t; p.w_rows = WROWS; p.w_cols = WCOLS;
        p.expert_bytes = eb; p.n = NEXP; p.xq = XQ; p.bounds = (const int32_t*)BND; p.ids = (const int32_t*)IDT;
        p.total_rows = ROWS; p.max_rows = MAXR; p.dst = (float*)D; p.ld_dst = WROWS;
        std::printf("mmq D t=%d w=%lldx%lld n=%d rows=%lld maxr=%lld grp=%d\n",
                    t, (long long)WROWS, (long long)WCOLS, NEXP, (long long)ROWS, (long long)MAXR, GRP);
        ctx.run(p, nullptr);
        ok = ck(cudaGetLastError(), "run D") && ck(cudaDeviceSynchronize(), "sync D");
    }
    if (ok) {
        std::vector<float> hd((size_t)ROWS * WROWS);
        ok = ck(cudaMemcpy(hd.data(), D, hd.size() * 4, cudaMemcpyDeviceToHost), "D2H D");
        size_t nbad = 0;
        for (size_t i = 0; i < hd.size(); ++i) if (!std::isfinite(hd[i])) ++nbad;
        if (nbad) { std::printf("mmq D t=%d: %zu non-finite of %zu\n", t, nbad, hd.size()); ok = false; }
    }
    cudaFree(Xf); cudaFree(G); cudaFree(XQ); cudaFree(D); cudaFree(BND); cudaFree(IDT);
    std::printf("mmq_selftest: type %d D %s (%lldx%lld x%d rows=%lld)\n", t, ok ? "ok" : "FAIL",
                (long long)WROWS, (long long)WCOLS, NEXP, (long long)ROWS);
    return ok;
}

bool mmq_selftest() {
    if (!mmq::built()) { std::printf("mmq_selftest: build has no MMQ - FAIL\n"); return false; }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("mmq_selftest: no CUDA device\n");
        return false;
    }
    const int types[] = {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_S,
                         GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_Q2_0};
    mmq::dump_config_table();   // cfg table (crash hunt) lives in the nvcc TU
    mmq::Context ctx;
    bool ok = true;
    for (int t : types) {
        if (!mmq::supported(t) || !mmq::fits(t, 128)) {
            std::printf("mmq_selftest: type %d not supported/fits - FAIL\n", t);
            ok = false;
            continue;
        }
        if (!one_type(t, ctx)) ok = false;
        if (!case_d(t, ctx, 320, 5120)) ok = false;          // full-cover group
        if (!case_d(t, ctx, 51, 205)) ok = false;            // small group: J=64 fixup path
    }
    std::printf("mmq_selftest: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace ktest
