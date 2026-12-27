// apps/fnx_ktest/act_q81_selftest.cpp - §23 row 1.1: the q8_1 activation contract test.
//
// WHAT IT PINS. quantize_mmq_q8_1 (src/vendor/ggml/ggml-cuda/quantize.cu, verbatim
// llama.cpp at pin 3cf03257f219) must produce, BYTE FOR BYTE:
//   per 32-value sub-block (D4/DS4): amax=max|x|, d_inv=127.0f/amax,
//       q=(int8)roundf(x*d_inv), d=1.0f/d_inv  (d is the reciprocal of d_inv, NOT
//       amax/127 - one IEEE division of each - the bit pattern is the contract);
//   per 64-value half (D2S6): one d per 64, one fp16 sum per 16 for cols 0..95;
//   sum values with the EXACT butterfly order of the kernel (fp32 add is not
//       associative; the reference below mirrors the shuffle graph lane by lane).
// The reference is pure host IEEE (MSVC /fp:precise). The DEVICE side must be compiled
// with -prec-div=true -prec-sqrt=true -ftz=false; under FastMath the d bits go off by
// 1-2 ulp (MUFU.RCP) and the tiny-row d (subnormal) becomes 0 - the test FAILS.
// That failure IS the guard for the §23 per-TU IEEE flag rule; do not weaken the test.
//
// OUT-OF-RANGE q (reachable when amax==0 or subnormal-amax makes d_inv=inf): the
// device converts via SATURATING cvt.rzi: NaN->0, +inf->(int8_t)INT_MAX=-1,
// -inf->(int8_t)INT_MIN=0. The reference models that (proved by row 3 on first run).

#include "act_q81_selftest.cuh"

#include "ggml.h"            // ggml_type ids (vendored, same ids as the pin)
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdio>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>

// Host-side prototypes of the launchers compiled into fnx_core from
// src/vendor/ggml/ggml-cuda/quantize.cu (their signatures, verbatim from
// src/vendor/ggml/ggml-cuda/quantize.cuh - not included here because common.cuh
// carries CUDA qualifiers that MSVC cannot parse).
void quantize_mmq_q8_1_cuda(
        const float * x, const int32_t * ids, void * vy,
        ggml_type type_src0, int64_t ne00, int64_t s01, int64_t s02, int64_t s03,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, cudaStream_t stream);
void quantize_scatter_mmq_q8_1_cuda(const float *   x,
                                    const int32_t * ids_src1_inv,
                                    void *          vy,
                                    ggml_type       type_src0,
                                    int64_t         ne00,
                                    int64_t         stride_token,
                                    int64_t         ne0,
                                    int64_t         n_tokens,
                                    int64_t         nrows_dst,
                                    int             n_expert_used,
                                    cudaStream_t    stream);

namespace ktest {
namespace {

constexpr int QK8_1_MMQ_L = 128;          // == ggml-cuda QK8_1_MMQ
constexpr int NE0 = 2560;                 // model hidden width (20 blocks of 128)
constexpr int NKB = NE0 / QK8_1_MMQ_L;
constexpr int ROWS = 5;

// ---------------- host reference ----------------

// q conversion (see the saturation note; also the header comment).
// REACHABLE states: qf in [-127,127] (normal), NaN (x=0 && amax==0 -> d_inv=inf),
// +-inf (d_inv=inf from a subnormal/zero amax). CUDA lowers (int8_t)f through the
// SATURATING cvt.rzi.s32.f32 then keeps the low byte: NaN->0, +inf->INT_MAX->0xFF(-1),
// -inf->INT_MIN->0x00. MSVC's C++ cast differs (UB->0), so model it explicitly -
// row 3 (subnormal-amax) exercises exactly this path.
int8_t q_ref(float x, float d_inv) {
    const float qf = roundf(x * d_inv);
    if (isnan(qf)) return (int8_t)0;
    if (qf >= 2147483648.0f) return (int8_t)0x7FFFFFFF;   // cvt.rzi .sat -> INT_MAX
    if (qf <= -2147483649.0f) return (int8_t)0x80000000;  // cvt.rzi .sat -> INT_MIN
    return (int8_t)(int32_t)qf;
}

// left-associated 4-value partial of one thread: (((x0+x1)+x2)+x3)
float part4(const float* x) {
    float s = x[0]; s += x[1]; s += x[2]; s += x[3];
    return s;
}
// 32-value sum, butterfly offsets 4,2,1 over 8 lanes (D4/DS4 vals_per_sum=32).
float sum32_ref(const float* x) {
    float s[8];
    for (int t = 0; t < 8; ++t) s[t] = part4(x + 4*t);
    const float a0 = s[0] + s[4], a1 = s[1] + s[5], a2 = s[2] + s[6], a3 = s[3] + s[7];
    return (a0 + a2) + (a1 + a3);
}
// 16-value sum, butterfly offsets 2,1 over 4 lanes (D2S6 vals_per_sum=16).
float sum16_ref(const float* x) {
    float s[4];
    for (int t = 0; t < 4; ++t) s[t] = part4(x + 4*t);
    return (s[0] + s[2]) + (s[1] + s[3]);
}
float amax_ref(const float* x, int n) {
    float m = 0.0f;
    for (int i = 0; i < n; ++i) if (fabsf(x[i]) > m) m = fabsf(x[i]);
    return m;
}

struct RefBlock { uint8_t b[144]; };     // union(16B ds) + qs[128], no padding

RefBlock ref_block(const float* x, int layout) {   // layout: 0=D4 1=DS4 2=D2S6
    RefBlock r;
    memset(r.b, 0, sizeof(r.b));
    // struct block_q8_1_mmq = union(16B ds) FIRST, then qs[128] (144B total).
    int8_t* qs = (int8_t*)(r.b + 16);
    if (layout == 2) {
        for (int h = 0; h < 2; ++h) {                // two 64-value halves
            const float* xh = x + h * 64;
            const float amax = amax_ref(xh, 64);
            const float d_inv = 127.0f / amax;
            const float d = 1.0f / d_inv;
            for (int i = 0; i < 64; ++i) qs[h * 64 + i] = q_ref(xh[i], d_inv);
            uint16_t* ds = (uint16_t*)r.b;           // d2s6[8] as raw u16 (offset 0)
            ds[h] = __half_as_ushort(__float2half_rn(d));
            // sums exist ONLY for cols 0..95 (kernel: iqs%16==0 && iqs<96) -> slots 2..7
            if (h == 0) {
                for (int j = 0; j < 4; ++j)
                    ds[2 + j] = __half_as_ushort(__float2half_rn(sum16_ref(x + j * 16)));
            } else {
                for (int j = 0; j < 2; ++j)
                    ds[6 + j] = __half_as_ushort(__float2half_rn(sum16_ref(x + 64 + j * 16)));
            }
        }
    } else {
        for (int s = 0; s < 4; ++s) {                // four 32-value sub-blocks
            const float* xs = x + s * 32;
            const float amax = amax_ref(xs, 32);
            const float d_inv = 127.0f / amax;
            const float d = 1.0f / d_inv;
            for (int i = 0; i < 32; ++i) qs[s * 32 + i] = q_ref(xs[i], d_inv);
            if (layout == 0) {
                ((float*)r.b)[s] = d;
            } else {
                uint16_t* ds = (uint16_t*)r.b;       // ds4[4]: d, sum per sub-block
                ds[2 * s + 0] = __half_as_ushort(__float2half_rn(d));
                ds[2 * s + 1] = __half_as_ushort(__float2half_rn(sum32_ref(xs)));
            }
        }
    }
    return r;
}

// ---------------- test data ----------------

uint32_t lcg(uint32_t& st) { st = st * 1664525u + 1013904223u; return st; }

// five rows, each stressing one contract edge:
//  0 pow2/tie: exact .5 quotients (roundf ties away from zero), +-amax, zeros
//  1 lcg: pseudo-random full-range
//  2 zero-subblocks: whole 32-value windows == 0 (d=0, q=0 path)
//  3 tiny-normal: +-~5e-38 -> d subnormal (FTZ probe)
//  4 denormal-in: +-~5e-39  (FTZ flushes these inputs to 0)
void gen_rows(std::vector<float>& x) {
    x.assign((size_t)ROWS * NE0, 0.0f);
    float* r0 = x.data();
    for (int kb = 0; kb < NKB; ++kb) {
        float* b = r0 + (size_t)kb * QK8_1_MMQ_L;
        // amax=254 -> d_inv=0.5; 127.0f then quantizes to the exact .5 tie 63.5 -> 64.
        static const float pat[8] = { 127.0f, -127.0f, 63.5f, -0.5f,
                                      254.0f, -126.5f, 0.0f, 31.75f };
        for (int i = 0; i < QK8_1_MMQ_L; ++i) b[i] = pat[i & 7];
        // per-sub-block amax variants: make sub-block 1 of every block all-tiny
        float* s1 = b + 32;
        for (int i = 0; i < 32; ++i) s1[i] = (i & 1 ? -1.0f : 1.0f) * ldexpf(1.0f, -20 - (i & 7));
    }
    float* r1 = r0 + NE0;
    uint32_t st = 0xC0FFEEu;
    for (int i = 0; i < NE0; ++i) r1[i] = ((float)((int)(lcg(st) >> 8) - 8388608)) / 4194304.0f;
    float* r2 = r1 + NE0;
    for (int kb = 0; kb < NKB; ++kb)
        for (int s = 0; s < 4; ++s) {
            if ((kb + s) & 1) continue;              // leave zero sub-blocks at 0
            for (int i = 0; i < 32; ++i)
                r2[(size_t)kb * QK8_1_MMQ_L + s * 32 + i] =
                    ((float)((int)(lcg(st) >> 8) - 8388608)) / 1048576.0f;
        }
    float* r3 = r2 + NE0;
    for (int i = 0; i < NE0; ++i) r3[i] = ((i & 1) ? -1.0f : 1.0f) * 5.0e-38f * (1.0f + (float)(i % 7) * 0.1f);
    float* r4 = r3 + NE0;
    for (int i = 0; i < NE0; ++i) r4[i] = ((i % 3 == 0) ? -1.0f : 1.0f) * 5.0e-39f * (1.0f + (float)(i % 5));
}

// want is indexed exactly like the device buffer: (k_block*ne1 + row).
bool cmp_blocks(const char* what, const std::vector<uint8_t>& got,
                const std::vector<RefBlock>& want, int ne1) {
    bool ok = true;
    int shown = 0;
    for (int r = 0; r < ne1; ++r) {
        for (int kb = 0; kb < NKB; ++kb) {
            const size_t off = ((size_t)kb * ne1 + r) * 144;   // plane layout: k-major? NO:
            // kernel index math: ib = k_block*ne1 + row  -> offset (kb*ne1 + r)*144
            const uint8_t* g = got.data() + off;
            const uint8_t* w = want[(size_t)kb * ne1 + r].b;   // want indexed like the device buffer
            if (memcmp(g, w, 144) != 0) {
                ok = false;
                if (shown++ < 3) {
                    size_t bad = 0; while (bad < 144 && g[bad] == w[bad]) ++bad;
                    printf("act_q81: MISMATCH %s row=%d blk=%d off=%zu got=%02X want=%02X\n", what, r, kb, bad, g[bad], w[bad]);
                    const float* gd = (const float*)g; const float* wd = (const float*)w;
                    printf("  ds got d=[%.9g %.9g %.9g %.9g] want d=[%.9g %.9g %.9g %.9g]\n",
                           gd[0], gd[1], gd[2], gd[3], wd[0], wd[1], wd[2], wd[3]);
                    int qsbad = -1;
                    for (int i = 0; i < 128; ++i) if (g[16 + i] != w[16 + i]) { qsbad = i; break; }
                    printf("  first qs diff idx=%d got=%d want=%d\n", qsbad,
                           qsbad < 0 ? 0 : (int)(int8_t)g[16 + qsbad], qsbad < 0 ? 0 : (int)(int8_t)w[16 + qsbad]);
                }
            }
        }
    }
    return ok;
}

} // namespace

bool act_q81_selftest() {
    bool ok = true;
    int fails = 0;

    std::vector<float> x;
    gen_rows(x);

    float* dx = nullptr;
    if (cudaMalloc(&dx, x.size() * sizeof(float)) != cudaSuccess) {
        printf("act_q81_selftest: FAIL cudaMalloc x\n"); return false;
    }
    cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);

    // ---- A: normal path, all three ds layouts (types chosen per mmq_get_q8_1_ds_layout:
    //         IQ3_S->D4, Q4_K->DS4, Q2_K->D2S6) ----
    struct { ggml_type ty; int layout; const char* name; } cases[] = {
        { GGML_TYPE_IQ3_S, 0, "D4/IQ3_S" },
        { GGML_TYPE_Q4_K,  1, "DS4/Q4_K" },
        { GGML_TYPE_Q2_K,  2, "D2S6/Q2_K" },
    };
    std::vector<uint8_t> got((size_t)NKB * ROWS * 144);
    for (auto& c : cases) {
        std::vector<RefBlock> want((size_t)NKB * ROWS);
        for (int r = 0; r < ROWS; ++r)
            for (int kb = 0; kb < NKB; ++kb)
                want[(size_t)kb * ROWS + r] =
                    ref_block(x.data() + (size_t)r * NE0 + (size_t)kb * QK8_1_MMQ_L, c.layout);
        void* dvy = nullptr;
        if (cudaMalloc(&dvy, got.size()) != cudaSuccess) { printf("act_q81: FAIL malloc vy\n"); ok = false; break; }
        cudaMemset(dvy, 0xAA, got.size());
        quantize_mmq_q8_1_cuda(dx, nullptr, dvy, c.ty, NE0, NE0, 0, 0, NE0, ROWS, 1, 1, 0);
        cudaMemcpy(got.data(), dvy, got.size(), cudaMemcpyDeviceToHost);
        if (!cmp_blocks(c.name, got, want, ROWS)) { ok = false; ++fails; }
        else printf("act_q81: ok %s\n", c.name);
        cudaFree(dvy);
    }

    // ---- B: ids row indirection (mul_mat_id path): dest row r <- source ids[r] ----
    {
        const int32_t ids[ROWS] = { 2, 0, 4, 1, 3 };
        std::vector<RefBlock> want((size_t)NKB * ROWS);
        for (int r = 0; r < ROWS; ++r)
            for (int kb = 0; kb < NKB; ++kb)
                want[(size_t)kb * ROWS + r] =
                    ref_block(x.data() + (size_t)ids[r] * NE0 + (size_t)kb * QK8_1_MMQ_L, 0);
        int32_t* dids = nullptr; void* dvy = nullptr;
        cudaMalloc(&dids, sizeof(ids));
        cudaMemcpy(dids, ids, sizeof(ids), cudaMemcpyHostToDevice);
        cudaMalloc(&dvy, got.size());
        cudaMemset(dvy, 0xAA, got.size());
        quantize_mmq_q8_1_cuda(dx, dids, dvy, GGML_TYPE_IQ3_S, NE0, NE0, 0, 0, NE0, ROWS, 1, 1, 0);
        cudaMemcpy(got.data(), dvy, got.size(), cudaMemcpyDeviceToHost);
        if (!cmp_blocks("ids-perm", got, want, ROWS)) { ok = false; ++fails; }
        else printf("act_q81: ok ids-perm\n");
        cudaFree(dids); cudaFree(dvy);
    }

    // ---- C: scatter (quantize a token once, write K compact rows) ----
    {
        const int NTOK = 20, K = 10, NROWS = 250;   // rows 200..249 must stay 0xAA
        std::vector<int32_t> ids((size_t)NTOK * K);
        for (int t = 0; t < NTOK; ++t)
            for (int s = 0; s < K; ++s) ids[(size_t)t * K + s] = t * K + s;
        // token t sources row (t % ROWS) of x -> token-major copy xt, reference per block
        std::vector<float> xt((size_t)NTOK * NE0);
        for (int t = 0; t < NTOK; ++t)
            memcpy(&xt[(size_t)t * NE0], x.data() + (size_t)(t % ROWS) * NE0, NE0 * sizeof(float));
        std::vector<RefBlock> want((size_t)NKB * NTOK);
        for (int t = 0; t < NTOK; ++t)
            for (int kb = 0; kb < NKB; ++kb)
                want[(size_t)kb * NTOK + t] = ref_block(&xt[(size_t)t * NE0 + (size_t)kb * QK8_1_MMQ_L], 0);

        float* dxt = nullptr; int32_t* dids = nullptr; void* dvy = nullptr;
        cudaMalloc(&dxt, xt.size() * sizeof(float));
        cudaMemcpy(dxt, xt.data(), xt.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMalloc(&dids, ids.size() * sizeof(int32_t));
        cudaMemcpy(dids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        std::vector<uint8_t> got2((size_t)NKB * NROWS * 144);
        cudaMalloc(&dvy, got2.size());
        cudaMemset(dvy, 0xAA, got2.size());
        quantize_scatter_mmq_q8_1_cuda(dxt, dids, dvy, GGML_TYPE_IQ3_S, NE0, NE0, NE0,
                                       NTOK, NROWS, K, 0);
        cudaMemcpy(got2.data(), dvy, got2.size(), cudaMemcpyDeviceToHost);
        bool sok = true; int shown = 0;
        for (int t = 0; t < NTOK; ++t) {
            for (int s = 0; s < K; ++s) {
                const int row = ids[(size_t)t * K + s];
                for (int kb = 0; kb < NKB; ++kb) {   // ib = k_block*ne1 + row
                    const uint8_t* g = got2.data() + ((size_t)kb * NROWS + row) * 144;
                    const uint8_t* w = want[(size_t)kb * NTOK + t].b;
                    if (memcmp(g, w, 144) != 0) {
                        sok = false;
                        if (shown++ < 6) {
                            size_t bad = 0; while (bad < 144 && g[bad] == w[bad]) ++bad;
                            printf("act_q81: MISMATCH scatter tok=%d row=%d blk=%d off=%zu got=%02X want=%02X\n",
                                   t, row, kb, bad, g[bad], w[bad]);
                        }
                    }
                }
            }
        }
        for (int row = NTOK * K; row < NROWS; ++row) {           // untouched rows stay 0xAA
            for (int kb = 0; kb < NKB; ++kb) {
                const uint8_t* g = got2.data() + ((size_t)kb * NROWS + row) * 144;
                for (int i = 0; i < 144; ++i) if (g[i] != 0xAA) {
                    sok = false;
                    if (shown++ < 8) printf("act_q81: MISMATCH scatter untouched row=%d blk=%d i=%d got=%02X\n", row, kb, i, g[i]);
                    break;
                }
            }
        }
        if (!sok) { ok = false; ++fails; } else printf("act_q81: ok scatter(D4, K=10, untouched-rows)\n");
        cudaFree(dxt); cudaFree(dids); cudaFree(dvy);
    }

    cudaFree(dx);
    printf("act_q81_selftest: %s (%d case failures)\n", ok ? "PASS" : "FAIL", fails);
    return ok;
}

} // namespace ktest
