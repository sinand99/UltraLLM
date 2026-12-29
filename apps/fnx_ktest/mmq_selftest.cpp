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

// ---- E: PF_GROUP_SCRATCH range parity (the engine slice-loop contract) ----
// Ports the exact launch pattern of Strata prefill.cpp:6807-6850 as the engine
// driver will use it:
//  * ranges pack WHOLE experts (an expert is never split by the cap; the cap
//    is >= T so every expert fits alone);
//  * gate/up keeps xq at the FULL chunk base with ABSOLUTE bounds and
//    total_rows = chunk rows: the q8_1_mmq buffer is column-block-major, a
//    base shift is NOT a legal re-base - the OUTPUT is rebased instead
//    (dst = GU - ra*ld), GU/H/Hq stay cap-sized scratch;
//  * down uses range-RELATIVE bounds on the range's own local Hq and
//    dst = Dm + ra*ld;
//  * a range whose Dm rows straddle the 256 MB slab boundary runs as two
//    parts with clamped bounds and a re-quantized Hq window per part (the
//    float H window IS row-major, so that re-base is legal there).
// Checks: every output row written exactly once (NaN prefill), and every
// range result equals the whole-group launch within the int8-pipeline
// tolerance (the whole-group launch is validated vs a host reference by A).
// gate/up runs at a gu type, down at a down type, at the engine shapes -
// the pairing the engine launches (matrix_bytes rejects the other pairing).
bool case_e(int tg, int td, mmq::Context& ctx, int cap, int64_t dm_a) {
    const int64_t WROWS_G = 1280, WCOLS_G = 2560;            // gate/up [2*FE, E]
    const int64_t FE = 640;
    const int64_t WROWS_D = 2560, WCOLS_D = 640;             // down [E, FE]
    const int NEXP = 5;
    const int64_t NCR = 30;
    const int32_t bnd[NEXP + 1] = {0, 7, 7, 20, 21, 30};    // e1 EMPTY, e2 13 rows straddles dm_a
    const size_t eb_g = mmq::matrix_bytes(tg, WROWS_G, WCOLS_G);
    const size_t eb_d = mmq::matrix_bytes(td, WROWS_D, WCOLS_D);
    if (!eb_g || !eb_d) { std::printf("mmq E: matrix_bytes(%d,%d)=0\n", tg, td); return false; }
    auto ck = [tg](cudaError_t e, const char* w) {
        if (e != cudaSuccess) { std::printf("mmq E t=%d: %s: %s\n", tg, w, cudaGetErrorString(e)); return false; }
        return true;
    };
    void *G = nullptr, *DW = nullptr, *XQ = nullptr, *Hq = nullptr, *HF = nullptr, *GU_F = nullptr,
         *GU_S = nullptr, *HS = nullptr, *DM_F = nullptr, *DM_A = nullptr, *DM_B = nullptr,
         *BND = nullptr, *REL = nullptr, *IDT = nullptr, *X = nullptr;
    bool ok = ck(cudaMalloc(&G, eb_g * NEXP), "G") && ck(cudaMalloc(&DW, eb_d * NEXP), "DW")
        && ck(cudaMalloc(&XQ, mmq::q8_bytes(NCR, WCOLS_G)), "XQ")
        && ck(cudaMalloc(&Hq, mmq::q8_bytes(NCR, FE)), "Hq") && ck(cudaMalloc(&HF, mmq::q8_bytes(NCR, FE)), "HqF")
        && ck(cudaMalloc(&GU_F, (size_t)NCR * WROWS_G * 4), "GUF") && ck(cudaMalloc(&GU_S, (size_t)NCR * WROWS_G * 4), "GUS")
        && ck(cudaMalloc(&HS, (size_t)NCR * FE * 4), "HS")
        && ck(cudaMalloc(&DM_F, (size_t)NCR * WROWS_D * 4), "DMF")
        && ck(cudaMalloc(&DM_A, (size_t)dm_a * WROWS_D * 4), "DMA")
        && ck(cudaMalloc(&DM_B, (size_t)(NCR - dm_a) * WROWS_D * 4), "DMB")
        && ck(cudaMalloc(&BND, (NEXP + 1) * 4), "BND") && ck(cudaMalloc(&REL, (NEXP + 1) * 4), "REL")
        && ck(cudaMalloc(&IDT, NCR * 4), "IDT") && ck(cudaMalloc(&X, (size_t)NCR * WCOLS_G * 4), "X");
    if (ok) ok = ck(cudaMemset(GU_S, 0xFF, (size_t)NCR * WROWS_G * 4), "GUS nan")
              && ck(cudaMemset(DM_A, 0xFF, (size_t)dm_a * WROWS_D * 4), "DMA nan")
              && ck(cudaMemset(DM_B, 0xFF, (size_t)(NCR - dm_a) * WROWS_D * 4), "DMB nan");
    // NOT random bytes: IQ4_NL/Q2_0 carry fp16 scales in the block bytes, and
    // random bits give NaN/Inf scales (measured: full launch 54% non-finite).
    // Per-expert constant small bytes: every scale stays tiny and finite, and
    // different experts hold different values (a row-mixing bug must show).
    uint64_t st = 0x51ED2761933C18D1ull ^ (uint64_t)tg * 0x9E3779B1ull ^ (uint64_t)cap;
    std::vector<uint8_t> wg((size_t)eb_g * NEXP), wd((size_t)eb_d * NEXP);
    for (int e = 0; e < NEXP; ++e) {
        const uint8_t bg = (uint8_t)(0x11 + e * 0x0B), bd = (uint8_t)(0x13 + e * 0x07);
        std::fill(wg.begin() + (size_t)e * eb_g, wg.begin() + (size_t)(e + 1) * eb_g, bg);
        std::fill(wd.begin() + (size_t)e * eb_d, wd.begin() + (size_t)(e + 1) * eb_d, bd);
    }
    std::vector<float> x((size_t)NCR * WCOLS_G);
    for (auto& f : x) f = (float)((double)(xs(st) % 100000) / 50000.0 - 1.0);
    if (ok) ok = ck(cudaMemcpy(G, wg.data(), wg.size(), cudaMemcpyHostToDevice), "H2D G")
              && ck(cudaMemcpy(DW, wd.data(), wd.size(), cudaMemcpyHostToDevice), "H2D DW")
              && ck(cudaMemcpy(X, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "H2D X")
              && ck(cudaMemcpy(BND, bnd, sizeof bnd, cudaMemcpyHostToDevice), "H2D BND");
    if (ok) mmq::iota((int32_t*)IDT, NCR, nullptr);
    ok = ok && ck(cudaGetLastError(), "iota E");

    // ---- whole-group baseline (the launch A already validated vs host ref) ----
    if (ok) mmq::quantize((const float*)X, nullptr, XQ, tg, WCOLS_G, WCOLS_G, NCR, nullptr);
    ok = ok && ck(cudaGetLastError(), "quantize E");
    if (ok) {
        mmq::Product gu;
        gu.w = G; gu.type = tg; gu.w_rows = WROWS_G; gu.w_cols = WCOLS_G; gu.expert_bytes = eb_g;
        gu.n = NEXP; gu.xq = XQ; gu.bounds = (const int32_t*)BND; gu.ids = (const int32_t*)IDT;
        gu.total_rows = NCR; gu.max_rows = 13; gu.dst = (float*)GU_F; gu.ld_dst = WROWS_G;
        ctx.run(gu, nullptr);
        ok = ck(cudaGetLastError(), "run gu E-full");
    }
    if (ok) {
        mmq::swiglu((const float*)GU_F, (float*)HS, NCR, FE, false, nullptr);
        mmq::quantize((const float*)HS, nullptr, HF, td, (int)FE, (int)FE, NCR, nullptr);
        ok = ck(cudaGetLastError(), "swiglu/quant E-full");
    }
    if (ok) {
        mmq::Product dn;
        dn.w = DW; dn.type = td; dn.w_rows = WROWS_D; dn.w_cols = WCOLS_D; dn.expert_bytes = eb_d;
        dn.n = NEXP; dn.xq = HF; dn.bounds = (const int32_t*)BND; dn.ids = (const int32_t*)IDT;
        dn.total_rows = NCR; dn.max_rows = 13; dn.dst = (float*)DM_F; dn.ld_dst = WROWS_D;
        ctx.run(dn, nullptr);
        ok = ck(cudaGetLastError(), "run dn E-full");
    }
    ok = ok && ck(cudaDeviceSynchronize(), "sync E-full");
    if (ok) {
        std::vector<float> gd((size_t)NCR * WROWS_G);
        if (ck(cudaMemcpy(gd.data(), GU_F, gd.size() * 4, cudaMemcpyDeviceToHost), "D2H GUF diag")) {
            size_t nn = 0;
            for (float v : gd) if (!std::isfinite(v)) ++nn;
            if (nn) std::printf("mmq E t=%d DIAG: full GU %zu/%zu non-finite\n", tg, nn, gd.size());
        }
    }

    // ---- ranges: whole-expert packing under the cap (Strata :6113-6119) ----
    struct Rng { int a, b; };
    std::vector<Rng> ranges;
    for (int a = 0; a < NEXP; ) {
        int b = a + 1;
        while (b < NEXP && (int64_t)bnd[b + 1] - bnd[a] <= cap) ++b;
        ranges.push_back({ a, b });
        a = b;
    }
    std::vector<float> guf((size_t)NCR * WROWS_G), gus((size_t)NCR * WROWS_G);
    std::vector<float> dmf((size_t)NCR * WROWS_D);
    std::vector<float> dma((size_t)dm_a * WROWS_D), dmb((size_t)(NCR - dm_a) * WROWS_D);
    if (ok) ok = ck(cudaMemcpy(dmf.data(), DM_F, dmf.size() * 4, cudaMemcpyDeviceToHost), "D2H DMF");
    for (const Rng& r : ranges) {
        if (!ok) break;
        const int64_t ra = bnd[r.a], nra = (int64_t)bnd[r.b] - ra;
        const int nx = r.b - r.a;
        if (nra <= 0) continue;
        int32_t maxr = 0;
        for (int i = r.a; i < r.b; ++i) maxr = std::max<int32_t>(maxr, bnd[i + 1] - bnd[i]);
        // gate/up: xq stays at the full base, bounds ABSOLUTE, total = chunk rows, dst rebased
        {
            mmq::Product gu;
            // weights offset to the range's first expert (Strata's
            // `gu.w = m.grp_gu + eo * mmq_gub`): bounds index the FULL xq,
            // w index the gathered group - both must move together.
            gu.w = (const uint8_t*)G + (size_t)r.a * eb_g; gu.type = tg;
            gu.w_rows = WROWS_G; gu.w_cols = WCOLS_G; gu.expert_bytes = eb_g;
            gu.n = nx; gu.xq = XQ; gu.bounds = (const int32_t*)BND + r.a; gu.ids = (const int32_t*)IDT;
            gu.total_rows = NCR; gu.max_rows = maxr;
            gu.dst = (float*)GU_S - (size_t)ra * WROWS_G; gu.ld_dst = WROWS_G;
            ctx.run(gu, nullptr);
            if (!ck(cudaGetLastError(), "run gu E-rng")) { ok = false; break; }
        }
        // check the range's GU rows equal the baseline's, and GU_S window is all written
        if (!ck(cudaMemcpy(guf.data(), GU_F, guf.size() * 4, cudaMemcpyDeviceToHost), "D2H GUF")
         || !ck(cudaMemcpy(gus.data(), GU_S, (size_t)nra * WROWS_G * 4, cudaMemcpyDeviceToHost), "D2H GUS")) {
            ok = false; break;
        }
        for (int64_t i = 0; i < nra; ++i) {
            for (int64_t c = 0; c < WROWS_G; ++c) {
                const float got = gus[(size_t)i * WROWS_G + c], ref = guf[(size_t)(ra + i) * WROWS_G + c];
                if (!(std::fabs(got - ref) <= 1e-3 * (std::fabs(ref) + 1.0))) {
                    std::printf("mmq E t=%d cap=%d: GU row %lld out %lld ref %.6f got %.6f\n",
                                tg, cap, (long long)(ra + i), (long long)c, ref, got);
                    ok = false; break;
                }
            }
            if (!ok) break;
        }
        if (!ok) break;
        mmq::swiglu((const float*)GU_S, (float*)HS, nra, FE, false, nullptr);
        if (!ck(cudaGetLastError(), "swiglu E-rng")) { ok = false; break; }
        // down parts: split the range at the Dm slab boundary, clamped bounds,
        // per-part Hq window (row-major float re-base is legal)
        const int64_t hi = ra + nra;
        const int64_t cuts[3] = { ra, (ra < dm_a && hi > dm_a) ? dm_a : hi, hi };
        int nparts = (cuts[1] < cuts[2]) ? 2 : 1;
        for (int pi = 0; pi < nparts; ++pi) {
            const int64_t p0 = cuts[pi], p1 = cuts[pi + 1];
            if (p1 <= p0) continue;
            mmq::quantize((const float*)HS + (size_t)(p0 - ra) * FE, nullptr, Hq, td, (int)FE, (int)FE,
                          p1 - p0, nullptr);
            if (!ck(cudaGetLastError(), "quantize E-part")) { ok = false; break; }
            int32_t relb[NEXP + 1];
            int32_t maxrp = 0;
            for (int i = 0; i <= nx; ++i) {
                int64_t v = bnd[r.a + i] < p0 ? p0 : (bnd[r.a + i] > p1 ? p1 : bnd[r.a + i]);
                relb[i] = (int32_t)(v - p0);
            }
            for (int i = 0; i < nx; ++i) maxrp = std::max<int32_t>(maxrp, relb[i + 1] - relb[i]);
            if (maxrp <= 0) continue;
            if (!ck(cudaMemcpy(REL, relb, (size_t)(nx + 1) * 4, cudaMemcpyHostToDevice), "H2D REL")) { ok = false; break; }
            mmq::Product dn;
            dn.w = (const uint8_t*)DW + (size_t)r.a * eb_d; dn.type = td;
            dn.w_rows = WROWS_D; dn.w_cols = WCOLS_D; dn.expert_bytes = eb_d;
            dn.n = nx; dn.xq = Hq; dn.bounds = (const int32_t*)REL; dn.ids = (const int32_t*)IDT;   // w offset too
            dn.total_rows = p1 - p0; dn.max_rows = maxrp;
            dn.dst = (p0 < dm_a ? (float*)DM_A : (float*)DM_B)
                   + (size_t)(p0 - (p0 < dm_a ? 0 : dm_a)) * WROWS_D;
            dn.ld_dst = WROWS_D;
            ctx.run(dn, nullptr);
            if (!ck(cudaGetLastError(), "run dn E-part")) { ok = false; break; }
        }
        if (!ok) break;
    }
    ok = ok && ck(cudaDeviceSynchronize(), "sync E-rng");
    if (ok) ok = ck(cudaMemcpy(dma.data(), DM_A, dma.size() * 4, cudaMemcpyDeviceToHost), "D2H DMA")
              && ck(cudaMemcpy(dmb.data(), DM_B, dmb.size() * 4, cudaMemcpyDeviceToHost), "D2H DMB");
    if (ok) {
        size_t nbad = 0, nun = 0;
        for (int64_t k = 0; k < NCR; ++k) {
            const float* got = (k < dm_a ? dma.data() + (size_t)k * WROWS_D
                                         : dmb.data() + (size_t)(k - dm_a) * WROWS_D);
            const float* ref = dmf.data() + (size_t)k * WROWS_D;
            for (int64_t c = 0; c < WROWS_D; ++c) {
                if (!std::isfinite(got[c])) { ++nun; continue; }   // never written: coverage bug
                if (!(std::fabs(got[c] - ref[c]) <= 1e-3 * (std::fabs(ref[c]) + 1.0))) {
                    if (nbad < 4) std::printf("mmq E t=%d cap=%d: DM row %lld out %lld ref %.6f got %.6f\n",
                                              tg, cap, (long long)k, (long long)c, ref[c], got[c]);
                    ++nbad;
                }
            }
        }
        if (nun || nbad) {
            std::printf("mmq E t=%d cap=%d dm_a=%lld: %zu unwritten, %zu wrong\n", tg, cap,
                        (long long)dm_a, nun, nbad);
            ok = false;
        } else {
            std::printf("mmq_selftest: E ok gu=%d dn=%d (cap=%d dm_a=%lld ranges=%zu)\n",
                        tg, td, cap, (long long)dm_a, ranges.size());
        }
    }
    cudaFree(G); cudaFree(DW); cudaFree(XQ); cudaFree(Hq); cudaFree(HF); cudaFree(GU_F); cudaFree(GU_S);
    cudaFree(HS); cudaFree(DM_F); cudaFree(DM_A); cudaFree(DM_B); cudaFree(BND); cudaFree(REL);
    cudaFree(IDT); cudaFree(X);
    return ok;
}


// F) gather_native_group (T3 v2, §6.3 item 3): the ONE-LAUNCH group gather that
// moe_mmq_layer drives. Each expert's source is ONE contiguous DEVICE ring slot
// [gate | up | down] (the issuer's per-pack cudaMemcpyAsync target - the gather
// kernel must NEVER read host memory: the v1 crash of 2026-12-29 proved the
// 44 GiB cudaHostRegister'd arena is DMA-visible only). Contract proven:
// byte-exact repack of the full group and of a SUB-RANGE (slots outside
// [first,n) untouched), and refusal WITHOUT any launch on misalignment (the
// caller's fallback depends on that).
bool case_f(int tg, int td) {
    constexpr int NX = mmq::kGatherGroupMax;           // the engine's MQ_NG
    const int64_t FE = 1280, E = 2560;                 // the model geometry
    const size_t gu_half = mmq::matrix_bytes(tg, FE, E);
    const size_t d_bytes = mmq::matrix_bytes(td, E, FE);
    const size_t blob = 2 * gu_half + d_bytes;         // ONE ring slot
    const size_t gu_stride = 2 * gu_half;              // [gate|up] table row
    if (!gu_half || !d_bytes || (blob | gu_stride | d_bytes) % 16) {
        std::printf("mmq_selftest: F bad sizes t=%d/%d\n", tg, td);
        return false;
    }
    std::vector<uint8_t> hRing((size_t)NX * blob), hG((size_t)NX * gu_half),
                         hU((size_t)NX * gu_half), hD((size_t)NX * d_bytes);
    uint64_t st = 0x9E3779B97F4A7C15ull ^ ((uint64_t)tg << 32 | (uint32_t)td);
    for (int q = 0; q < NX; ++q) {
        uint8_t* b = hRing.data() + (size_t)q * blob;
        for (size_t i = 0; i < blob; ++i) b[i] = (uint8_t)xs(st);
        memcpy(hG.data() + (size_t)q * gu_half, b, gu_half);
        memcpy(hU.data() + (size_t)q * gu_half, b + gu_half, gu_half);
        memcpy(hD.data() + (size_t)q * d_bytes, b + 2 * gu_half, d_bytes);
    }
    uint8_t *RING = nullptr, *GU = nullptr, *DN = nullptr;
    bool ok = true;
    ok = ok && ck(cudaMalloc(&RING, (size_t)NX * blob), "F malloc RING");
    ok = ok && ck(cudaMalloc(&GU, (size_t)NX * gu_stride), "F malloc GU");
    ok = ok && ck(cudaMalloc(&DN, (size_t)NX * d_bytes), "F malloc DN");
    ok = ok && ck(cudaMemcpy(RING, hRing.data(), (size_t)NX * blob,
                             cudaMemcpyHostToDevice), "F ring H2D");
    std::vector<uint8_t> chk((size_t)NX * gu_stride), chkD((size_t)NX * d_bytes);
    auto gather = [&](int first, int n, const uint8_t* ring) {
        mmq::GatherGroup g2;
        g2.first = first; g2.n = n;
        for (int q = first; q < n; ++q) g2.blob[q] = ring + (size_t)q * blob;
        return mmq::gather_native_group(g2, gu_half, gu_half, 2 * gu_half, d_bytes,
                                        GU, gu_stride, DN, d_bytes, nullptr);
    };
    auto check_slots = [&](int q0, int q1) {   // table slots [q0,q1) byte-exact
        if (cudaMemcpy(chk.data(), GU, (size_t)NX * gu_stride, cudaMemcpyDeviceToHost)) return false;
        if (cudaMemcpy(chkD.data(), DN, (size_t)NX * d_bytes, cudaMemcpyDeviceToHost)) return false;
        for (int q = q0; q < q1; ++q) {
            const uint8_t* gu = chk.data() + (size_t)q * gu_stride;
            if (memcmp(gu, hG.data() + (size_t)q * gu_half, gu_half) ||
                memcmp(gu + gu_half, hU.data() + (size_t)q * gu_half, gu_half) ||
                memcmp(chkD.data() + (size_t)q * d_bytes,
                       hD.data() + (size_t)q * d_bytes, d_bytes)) {
                std::printf("mmq_selftest: F slot %d mismatch t=%d/%d\n", q, tg, td);
                return false;
            }
        }
        return true;
    };
    // (a) the full group
    if (ok && !gather(0, NX, RING)) { std::printf("mmq_selftest: F refused\n"); ok = false; }
    if (ok) ok = ck(cudaDeviceSynchronize(), "F sync");
    if (ok) ok = check_slots(0, NX);
    // (b) sub-range [3,11): the other slots keep the poison
    if (ok) {
        cudaMemset(GU, 0x5A, (size_t)NX * gu_stride);
        cudaMemset(DN, 0x5A, (size_t)NX * d_bytes);
        if (!gather(3, 11, RING)) { std::printf("mmq_selftest: F subrange refused\n"); ok = false; }
        ok = ok && ck(cudaDeviceSynchronize(), "F subrange sync");
        ok = ok && check_slots(3, 11);
        if (ok) {
            for (int q : { 0, 1, 2, 11, 12, 13, 14, 15 })
                if (chk[(size_t)q * gu_stride] != 0x5A || chkD[(size_t)q * d_bytes] != 0x5A) {
                    std::printf("mmq_selftest: F subrange touched slot %d\n", q);
                    ok = false; break;
                }
        }
    }
    // (c) misaligned ring: false, NOTHING launched, tables unchanged
    if (ok) {
        cudaMemset(GU, 0x3C, (size_t)NX * gu_stride);
        if (gather(0, NX, RING + 4)) {
            std::printf("mmq_selftest: F misaligned NOT refused\n"); ok = false;
        }
        ok = ok && ck(cudaDeviceSynchronize(), "F mis sync");
        if (ok && cudaMemcpy(chk.data(), GU, (size_t)NX * gu_stride, cudaMemcpyDeviceToHost)) ok = false;
        if (ok) for (size_t i = 0; i < chk.size(); ++i) if (chk[i] != 0x3C) {
            std::printf("mmq_selftest: F misaligned launched\n"); ok = false; break;
        }
    }
    cudaFree(RING); cudaFree(GU); cudaFree(DN);
    if (ok) std::printf("mmq_selftest: F ok t=%d/%d ring+subrange+refuse\n", tg, td);
    return ok;
}

// G) pointer-table MMQ (T4, row 1.2 item 4): port of Strata
// tests/cuda/prefill_mmq_tab_test.cu Part 1 for the engine's type pairs and
// model geometry. Experts live at SCATTERED 256 B-aligned device addresses
// (the resident-cache layout) and are read IN PLACE through Product.tab; the
// whole output must be BITWISE equal to the contiguous gathered launch (the
// prompt path's current path, + zeroed 4096 B tail). Guards between matrices
// carry the fp16-NaN pattern (0xFF 0x7C): our pairs have
// overread_bytes()==0 at these shapes (that is exactly the condition
// moe_mmq_layer's mq_direct_ok checks from Strata prefill.cpp:2070-2093), so
// no prep_group guard-zeroing is needed and the upstream Part 2 negative
// control is vacuous for this model (upstream skips it for types that read
// nothing past a matrix). max_rows is swept above/below the largest count so
// both wide and narrow J tile configs run. The mixed direct+gather group walk
// (Part 3) is the moe_mmq_layer walk itself - the engine test covers it.
bool case_g(int tg, int td, mmq::Context& ctx) {
    const int64_t WROWS_G = 1280, WCOLS_G = 2560;   // gate/up [FE, E]
    const int64_t WROWS_D = 2560, WCOLS_D = 1280;   // down    [E, FE]
    const int32_t cnts[] = { 0, 1, 7, 8, 9, 31, 64, 100, 512, 1000 };
    const int NS[] = { 1, 3, 8, 16 };
    struct Prod { int ty; int64_t wr, wc; };
    const Prod prods[2] = { { tg, WROWS_G, WCOLS_G }, { td, WROWS_D, WCOLS_D } };
    uint64_t st = 0xC0FFEE24u ^ ((uint64_t)tg << 16 | (uint32_t)td);
    for (const Prod& pr : prods) {
        const size_t eb = (size_t)mmq::matrix_bytes(pr.ty, pr.wr, pr.wc);
        if (!eb || !mmq::tab_fits(pr.ty, pr.wr)) {
            std::printf("mmq G: tab_fits refused t=%d rows=%lld\n", pr.ty, (long long)pr.wr);
            return false;
        }
        if (mmq::overread_bytes(pr.ty, pr.wc) != 0) {   // the test's premise
            std::printf("mmq G: overread != 0 t=%d cols=%lld - extend the port\n",
                        pr.ty, (long long)pr.wc);
            return false;
        }
        for (int n : NS) {
            std::vector<int32_t> cnt((size_t)n);
            int64_t ncr = 0, maxc = 0;
            for (int e = 0; e < n; ++e) {
                cnt[e] = cnts[(e * 7 + n) % 10];
                ncr += cnt[e]; maxc = std::max<int64_t>(maxc, cnt[e]);
            }
            if (!ncr) continue;
            // scattered host span: NaN-filled, matrices at random 256-aligned
            // offsets, per-expert constant bytes (finite fp16 scales - the
            // case_e lesson: random bits give NaN scales for IQ4_NL/Q2_0)
            std::vector<uint8_t> span;
            std::vector<size_t> off((size_t)n);
            for (int e = 0; e < n; ++e) {
                const size_t gap = (size_t)(xs(st) % 3072) & ~(size_t)255;
                span.insert(span.end(), gap, 0xFF);
                span.insert(span.end(), 0x7C);
                span.resize(((span.size() + 255) & ~(size_t)255), 0xFF);
                off[e] = span.size();
                span.insert(span.end(), eb, (uint8_t)(0x11 + e * 0x0B));
            }
            span.insert(span.end(), 4096, 0xFF);   // trailing guard
            const size_t span_sz = span.size();
            uint8_t *SPAN = nullptr, *GATH = nullptr, *XQ = nullptr, *X = nullptr, *D_T = nullptr, *D_G = nullptr;
            int32_t *BND = nullptr, *IDT = nullptr;
            bool ok = true;
            ok = ok && ck(cudaMalloc(&SPAN, span_sz), "G malloc span");
            ok = ok && ck(cudaMalloc(&GATH, (size_t)n * eb + 4096), "G malloc gath");
            ok = ok && ck(cudaMalloc(&XQ, mmq::q8_bytes((size_t)ncr, pr.wc)), "G malloc XQ");
            ok = ok && ck(cudaMalloc(&X, (size_t)ncr * pr.wc * 4), "G malloc X");
            ok = ok && ck(cudaMalloc(&D_T, (size_t)ncr * pr.wr * 4), "G malloc DT");
            ok = ok && ck(cudaMalloc(&D_G, (size_t)ncr * pr.wr * 4), "G malloc DG");
            ok = ok && ck(cudaMalloc(&BND, (size_t)(n + 1) * 4), "G malloc BND");
            ok = ok && ck(cudaMalloc(&IDT, (size_t)ncr * 4), "G malloc IDT");
            std::vector<float> xf((size_t)ncr * pr.wc);
            for (auto& f : xf) f = (float)((double)(xs(st) % 100000) / 50000.0 - 1.0);
            std::vector<int32_t> bnd((size_t)(n + 1));
            for (int e = 0; e < n; ++e) bnd[e + 1] = bnd[e] + cnt[e];
            if (ok) {
                ok = ck(cudaMemcpy(SPAN, span.data(), span_sz, cudaMemcpyHostToDevice), "G H2D span");
                ok = ok && ck(cudaMemcpy(X, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice), "G H2D X");
                ok = ok && ck(cudaMemcpy(BND, bnd.data(), (size_t)(n + 1) * 4, cudaMemcpyHostToDevice), "G H2D BND");
                for (int e = 0; e < n; ++e)
                    ok = ok && ck(cudaMemcpy(GATH + (size_t)e * eb, span.data() + off[e], eb,
                                             cudaMemcpyHostToDevice), "G H2D gath");
                ok = ok && ck(cudaMemset(GATH + (size_t)n * eb, 0, 4096), "G tail zero");
                ok = ok && ck(cudaMemset(D_T, 0xFF, (size_t)ncr * pr.wr * 4), "G DT poison");
                ok = ok && ck(cudaMemset(D_G, 0xFF, (size_t)ncr * pr.wr * 4), "G DG poison");
            }
            if (ok) mmq::iota(IDT, ncr, nullptr);
            ok = ok && ck(cudaGetLastError(), "G iota");
            if (ok) mmq::quantize((const float*)X, nullptr, XQ, pr.ty, pr.wc, pr.wc, ncr, nullptr);
            ok = ok && ck(cudaGetLastError(), "G quantize");
            // two launches: max_rows = the exact largest count, and one far
            // above it (a different J tile config) - everything else identical
            const int32_t mrows[2] = { (int32_t)maxc, (int32_t)maxc + 997 };
            for (int mi = 0; mi < 2 && ok; ++mi) {
                const int32_t mr = mrows[mi];
                if (mr <= 0) continue;   // all counts zero: nothing to launch
                mmq::Product pg;
                pg.w = GATH; pg.type = pr.ty; pg.w_rows = pr.wr; pg.w_cols = pr.wc;
                pg.expert_bytes = eb; pg.n = n; pg.xq = XQ; pg.bounds = (const int32_t*)BND;
                pg.ids = (const int32_t*)IDT; pg.total_rows = ncr; pg.max_rows = mr;
                pg.dst = (float*)D_G; pg.ld_dst = pr.wr;
                ctx.run(pg, nullptr);
                ok = ck(cudaGetLastError(), "G run gathered");
                mmq::WeightTab wt;
                for (int e = 0; e < n; ++e) wt.p[e] = SPAN + off[e];   // IN PLACE
                mmq::Product pt;
                pt.w = nullptr; pt.tab = &wt; pt.type = pr.ty;
                pt.w_rows = pr.wr; pt.w_cols = pr.wc; pt.expert_bytes = eb;
                pt.n = n; pt.xq = XQ; pt.bounds = (const int32_t*)BND;
                pt.ids = (const int32_t*)IDT; pt.total_rows = ncr; pt.max_rows = mr;
                pt.dst = (float*)D_T; pt.ld_dst = pr.wr;
                if (ok) ctx.run(pt, nullptr);
                ok = ok && ck(cudaGetLastError(), "G run tab");
                ok = ok && ck(cudaDeviceSynchronize(), "G sync");
                if (ok) {
                    std::vector<float> dt((size_t)ncr * pr.wr), dg((size_t)ncr * pr.wr);
                    ok = ck(cudaMemcpy(dt.data(), D_T, dt.size() * 4, cudaMemcpyDeviceToHost), "G D2H DT")
                        && ck(cudaMemcpy(dg.data(), D_G, dg.size() * 4, cudaMemcpyDeviceToHost), "G D2H DG");
                    if (ok) {
                        size_t nbad = 0, nun = 0;
                        for (size_t i = 0; i < dt.size(); ++i) {
                            uint32_t a, b;
                            memcpy(&a, &dt[i], 4); memcpy(&b, &dg[i], 4);
                            if (a == b) continue;
                            if (!std::isfinite(dt[i]) || !std::isfinite(dg[i])) ++nun;
                            if (nbad < 3)
                                std::printf("mmq G t=%d n=%d mr=%d row %zu: tab %f gather %f\n",
                                            pr.ty, n, mr, i % (size_t)pr.wr, dt[i], dg[i]);
                            ++nbad;
                        }
                        if (nbad) {
                            std::printf("mmq G t=%d n=%d mr=%d: %zu mismatch (%zu non-finite)\n",
                                        pr.ty, n, mr, nbad, nun);
                            ok = false;
                        }
                    }
                }
            }
            cudaFree(SPAN); cudaFree(GATH); cudaFree(XQ); cudaFree(X);
            cudaFree(D_T); cudaFree(D_G); cudaFree(BND); cudaFree(IDT);
            if (!ok) return false;
        }
    }
    std::printf("mmq_selftest: G ok t=%d/%d tab==gather bitwise\n", tg, td);
    return true;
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
    // E: gu-type x down-type pairs, the engine's real pairing.
    {
        const int eg[] = { GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_XS };
        const int ed[] = { GGML_TYPE_IQ4_NL, GGML_TYPE_Q2_0 };
        for (int tg : eg) for (int td : ed) {
        if (!case_e(tg, td, ctx, 14, 16)) ok = false;    // multi-range + Dm slab straddle
        if (!case_e(tg, td, ctx, 100, 16)) ok = false;   // whole-group single range
        if (!case_f(tg, td)) ok = false;                 // T3 one-launch group gather
        if (!case_g(tg, td, ctx)) ok = false;            // T4 tab == gather, bitwise
        }
    }
    std::printf("mmq_selftest: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace ktest
