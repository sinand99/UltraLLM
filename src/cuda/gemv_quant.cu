#include "gemv_quant.cuh"
#include "graph_step.cuh"   // D3b-2: hc_combine_dev inside the attn-body graph
#include "moe_graph.cuh"    // P11-G: token-graph reserve lives here too
#include <cuda_runtime.h>
#include <cuda.h>           // A3 (row 1.3): VMM driver entries for the contiguous-VA slab
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "../cpu/iq_grids.h"
#include "../core/log.h"
#include <chrono>
#include <map>
#include <tuple>
#include <string>
#include <algorithm>
#include <mma.h>

namespace fnx {
    namespace cuda {

#define QK4_NL 32
#define QK_K   256
#define QK8_0  32
// ---- FNX_TRACE=1: hang debugging (user 2026-12-21). The QSA/window/MoE
// device helpers fail CLOSED and silent; a hang then has no witness. These
// macros name every reject and mark entry/exit of the suspects. Off by
// default = a static bool check on the reject path only.
static bool fnx_trc_on() {
    static const bool v = [] { const char* e = getenv("FNX_TRACE"); return e && e[0] == '1'; }();
    return v;
}
#define FNX_TRC(s) do { if (fnx_trc_on()) fprintf(stderr, "[TRC] %s\n", (s)); } while (0)
#define FNX_REJ(fmt, ...) do { \
    if (fnx_trc_on()) fprintf(stderr, "[TRC] " fmt "\n", __VA_ARGS__); \
} while (0)
// FNX_DIAG=N: verbose engine diagnostics (same switch the forward.cpp
// sampling block reads). Off unless the env is set - per-call chatter
// like the gemv multi merge decisions lives behind this, never TRACE.
static bool fnx_diag_on() {
    static const bool v = [] {
        const char* e = getenv("FNX_DIAG");
        return e && *e && atoi(e) > 0;
    }();
    return v;
}

        // ---- P4d async-group state ------------------------------------------
        // Declared HERE, not next to the definitions: nat_run,
        // native_gemv_submit and native_gemv_group all appear earlier in this
        // file than native_gemv_group_submit/finish, and each drains g_agPend.
        // The .cuh forward-declares the FUNCTIONS (fixes call ordering) but
        // cannot make a file-static variable visible above its definition.
        static float* g_agX = nullptr;      // pinned host input staging
        static float* g_agY = nullptr;      // pinned host landing
        static float* g_agDst[8];
        static int64_t g_agRows[8], g_agOffs[8];
        static int     g_agN = 0;
        static bool    g_agPend = false;

        // ---- ggml block layouts (field ORDER matters; all sizes verified) ----
        struct block_iq4_nl { uint16_t d; uint8_t qs[16]; };
        static_assert(sizeof(block_iq4_nl) == 18, "IQ4_NL block must be 18 bytes");

        struct block_q6_K {
            uint8_t ql[128];
            uint8_t qh[64];
            int8_t  scales[16];
            uint16_t d;        // LAST
        };
        static_assert(sizeof(block_q6_K) == 210, "Q6_K block must be 210 bytes");

        struct block_q4_K {
            uint16_t d;
            uint16_t dmin;
            uint8_t  scales[12];
            uint8_t  qs[128];
        };
        static_assert(sizeof(block_q4_K) == 144, "Q4_K block must be 144 bytes");

        struct block_iq4_xs {
            uint16_t d;
            uint16_t scales_h;
            uint8_t  scales_l[4];
            uint8_t  qs[128];
        };
        static_assert(sizeof(block_iq4_xs) == 136, "IQ4_XS block must be 136 bytes");

        struct block_q5_k {
            uint16_t d, dmin;
            uint8_t scales[12];
            uint8_t qh[32];
            uint8_t qs[128];
        };
        static_assert(sizeof(block_q5_k) == 176, "Q5_K block must be 176 bytes");

        struct block_q8_0 {
            uint16_t d;
            int8_t qs[QK8_0];
        };
        static_assert(sizeof(block_q8_0) == 34, "Q8_0 block must be 34 bytes");


        __constant__ int8_t c_iq4nl_values[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };

        // ggml get_scale_min_k4
        __device__ __forceinline__ void q4k_scale_min(int j, const uint8_t* s, int& sc, int& m) {
            if (j < 4) { sc = s[j] & 63; m = s[j + 4] & 63; }
            else {
                sc = (s[j + 4] & 0x0F) | ((s[j - 4] >> 6) << 4);
                m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
            }
        }

        // ================= Q8_0 =================
        __global__ void gemv_q8_0_kernel(const block_q8_0* __restrict__ M,
            const float* __restrict__ x,
            float* __restrict__ y,
            int rows, int cols) {
            extern __shared__ float s_x[];
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            for (int i = tid; i < cols; i += nth) s_x[i] = x[i];
            __syncthreads();

            const int row = blockIdx.x * blockDim.y + threadIdx.y;
            if (row >= rows) return;
            const int lane = threadIdx.x;
            const int nb = cols / QK8_0;
            const block_q8_0* rp = M + (size_t)row * nb;

            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const block_q8_0* bk = rp + b;
                const float d = __half2float(__ushort_as_half(bk->d));
                const int eidx = b * QK8_0 + lane;
                acc += (d * (float)bk->qs[lane]) * s_x[eidx];
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane == 0) y[row] = acc;
        }

        // ================= IQ4_NL =================
        __global__ void gemv_iq4_nl_kernel(const block_iq4_nl* __restrict__ M,
            const float* __restrict__ x,
            float* __restrict__ y, int rows, int cols) {
            extern __shared__ float s_x[];
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            for (int i = tid; i < cols; i += nth) s_x[i] = x[i];
            __syncthreads();

            const int row = blockIdx.x * blockDim.y + threadIdx.y;
            if (row >= rows) return;
            const int lane = threadIdx.x;
            const int nb = cols / QK4_NL;
            const block_iq4_nl* rp = M + (size_t)row * nb;
            const int  j = lane & 15;
            const bool hi = (lane >= 16);

            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const block_iq4_nl* blk = rp + b;
                const float d = __half2float(__ushort_as_half(blk->d));
                const uint8_t q = blk->qs[j];
                const int nib = hi ? (q >> 4) : (q & 0x0F);
                float t = (float)c_iq4nl_values[nib] * s_x[b * QK4_NL + lane];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    t += __shfl_down_sync(0xffffffffu, t, off);
                if (lane == 0) acc += d * t;
            }
            if (lane == 0) y[row] = acc;
        }

        // P6d: T columns, ONE weight read. Per column the (b,k) accumulation
        // order and the 5-step shuffle tree are IDENTICAL to gemv_q6k_kernel,
        // so every column is bit-identical. x comes from global instead of
        // shared: T*cols*4 = 80 KB at T=8 is L2-resident and shared by all
        // warps, and it avoids the 48 KB shared wall (T*cols*4 would be 80 KB).
        // No s_x, no __syncthreads, smem = 0.
        // P10d.2 R row-block: R consecutive rows per warp. One x load feeds R
        // rows, so the per-chunk x traffic (at R=1: total dense elements 3.86e9
        // x 512 columns x 4 B = 7.9 TB per 512-token chunk, ~4x the 195 GB of
        // weight reads -- that is the sync=3.8s wall) is divided by R. Each row
        // keeps its own acc and its own (b,k) sequence and shuffle tree, so
        // every output bit equals R=1. GATE: gemv_mcR_selftest.
        template<int T, int R>
        __global__ void gemv_q6k_T_kernel(const block_q6_K* __restrict__ M,
            const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
            const int row0 = blockIdx.x * (blockDim.y * R) + threadIdx.y * R;
            const int lane = threadIdx.x;
            const int nb = cols / QK_K;
            const int is = lane >> 4;
            const block_q6_K* rp[R];
            bool act[R];
            float acc[R][T];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                act[r] = (row0 + r < rows);
                // clamped load for past-the-end rows; results discarded.
                rp[r] = M + (size_t)(act[r] ? row0 + r : rows - 1) * nb;
#pragma unroll
                for (int t = 0; t < T; ++t) acc[r][t] = 0.0f;
            }
            for (int b = 0; b < nb; ++b) {
                const block_q6_K* b6[R];
                float d[R];
                uint8_t a0[R], a1[R], a2[R], a3[R], h0[R], h1[R];
                const int8_t* sc[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    b6[r] = rp[r] + b;
                    d[r] = __half2float(__ushort_as_half(b6[r]->d));
                    a0[r] = b6[r]->ql[lane]; a1[r] = b6[r]->ql[lane + 32];
                    a2[r] = b6[r]->ql[lane + 64]; a3[r] = b6[r]->ql[lane + 96];
                    h0[r] = b6[r]->qh[lane]; h1[r] = b6[r]->qh[lane + 32];
                    sc[r] = b6[r]->scales;
                }
                const int xb0 = b * QK_K + lane;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int h = k >> 2, g = k & 3;
                    const int xi = xb0 + k * 32;
                    float xv[T];
#pragma unroll
                    for (int t = 0; t < T; ++t) xv[t] = x[(size_t)t * cols + xi];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t qb = h ? ((g & 1) ? a3[r] : a2[r]) : ((g & 1) ? a1[r] : a0[r]);
                        const uint8_t hb = h ? h1[r] : h0[r];
                        const int nib = (g < 2) ? (qb & 0x0F) : (qb >> 4);
                        const int q6 = nib | (((hb >> (2 * g)) & 3) << 4);
                        const float qf = __int_as_float(0x4B000000 | q6) - 8388640.0f;
                        const int s8 = (int)sc[r][8 * h + is + 2 * g];
                        const float sf = __int_as_float(0x4B400000 + s8) - 12582912.0f;
                        const float w = (d[r] * sf) * qf;
#pragma unroll
                        for (int t = 0; t < T; ++t) acc[r][t] += w * xv[t];
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (!act[r]) continue;
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    float a = acc[r][t];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        a += __shfl_down_sync(0xffffffffu, a, off);
                    if (lane == 0) y[(size_t)t * rows + row0 + r] = a;
                }
            }
        }

        // ================= Q6_K =================
        // =====================================================================
        // P10d-T3: R rows per warp, ONE x staging per block -- same layout as
        // gemv_q6k_R_kernel (dim3(32,8) blocks, full s_x, row0 = warp base *
        // R). Per-row accumulation order and the 5-step shuffle tree mirror
        // gemv_q8_0_kernel exactly, so every column is BIT-EXACT against the
        // single-row kernel; the gemv_q8R gate enforces that, not luck.
        // =====================================================================
        template<int R>
        __global__ void gemv_q8_0_R_kernel(const block_q8_0* __restrict__ M,
            const float* __restrict__ x, float* __restrict__ y,
            int rows, int cols) {
            extern __shared__ float s_x[];
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            for (int i = tid; i < cols; i += nth) s_x[i] = x[i];
            __syncthreads();

            const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * R;
            if (row0 >= rows) return;
            const int lane = threadIdx.x;
            const int nb = cols / QK8_0;

            float acc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const float xv = s_x[b * QK8_0 + lane];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int row = row0 + r;
                    if (row >= rows) continue;
                    const block_q8_0* bk = M + (size_t)row * nb + b;
                    const float d = __half2float(__ushort_as_half(bk->d));
                    acc[r] += (d * (float)bk->qs[lane]) * xv;
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float a = acc[r];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    a += __shfl_down_sync(0xffffffffu, a, off);
                if (lane == 0 && row0 + r < rows) y[row0 + r] = a;
            }
        }
        __global__ void gemv_q6k_kernel(const block_q6_K* __restrict__ M,
            const float* __restrict__ x,
            float* __restrict__ y, int rows, int cols) {
            extern __shared__ float s_x[];
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            for (int i = tid; i < cols; i += nth) s_x[i] = x[i];
            __syncthreads();

            const int row = blockIdx.x * blockDim.y + threadIdx.y;
            if (row >= rows) return;
            const int lane = threadIdx.x;
            const int nb = cols / QK_K;
            const block_q6_K* rp = M + (size_t)row * nb;
            const int is = lane >> 4;

            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const block_q6_K* b6 = rp + b;
                const float d = __half2float(__ushort_as_half(b6->d));
                const uint8_t* ql = b6->ql;
                const uint8_t* qh = b6->qh;
                const int8_t* sc = b6->scales;
                const uint8_t a0 = ql[lane], a1 = ql[lane + 32];
                const uint8_t a2 = ql[lane + 64], a3 = ql[lane + 96];
                const uint8_t h0 = qh[lane], h1 = qh[lane + 32];
                const float* xb = s_x + b * QK_K;

#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int h = k >> 2, g = k & 3;
                    const uint8_t qb = h ? ((g & 1) ? a3 : a2) : ((g & 1) ? a1 : a0);
                    const uint8_t hb = h ? h1 : h0;
                    const int nib = (g < 2) ? (qb & 0x0F) : (qb >> 4);
                    // P4b: exponent trick, same as gemv_q6k_R_kernel. I2F is
                    // quarter-rate on sm_86; this is LOP3+FADD at full rate.
                    //   q6 in [0,63]  : bitcast(0x4B000000|q6) - 8388640 == q6-32
                    //   s8 in [-32,31]: bitcast(0x4B400000+s8) - 12582912 == s8
                    // Both exact (ulp==1 across [2^23,2^24)), and r_verify_exact
                    // already proved R=1(I2F) == R>1(trick) bit-for-bit here.
                    const int q6 = nib | (((hb >> (2 * g)) & 3) << 4);
                    const float qf = __int_as_float(0x4B000000 | q6) - 8388640.0f;
                    const int s8 = (int)sc[8 * h + is + 2 * g];
                    const float sf = __int_as_float(0x4B400000 + s8) - 12582912.0f;
                    const float w = (d * sf) * qf;
                    acc += w * xb[k * 32 + lane];
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane == 0) y[row] = acc;
        }

        // ================= Q4_K =================
        __global__ void gemv_q4k_kernel(const block_q4_K* __restrict__ M,
            const float* __restrict__ x,
            float* __restrict__ y, int rows, int cols) {
            extern __shared__ float s_x[];
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            for (int i = tid; i < cols; i += nth) s_x[i] = x[i];
            __syncthreads();

            const int row = blockIdx.x * blockDim.y + threadIdx.y;
            if (row >= rows) return;
            const int lane = threadIdx.x;
            const int nb = cols / QK_K;
            const block_q4_K* rp = M + (size_t)row * nb;

            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const block_q4_K* bk = rp + b;
                const float d = __half2float(__ushort_as_half(bk->d));
                const float dm = __half2float(__ushort_as_half(bk->dmin));
                const uint8_t* q = bk->qs;
                const uint8_t b0 = q[lane], b1 = q[lane + 32];
                const uint8_t b2 = q[lane + 64], b3 = q[lane + 96];
                const float* xb = s_x + b * QK_K;

#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int sc, m;
                    q4k_scale_min(k, bk->scales, sc, m);
                    const uint8_t bb = (k < 2) ? b0 : (k < 4) ? b1 : (k < 6) ? b2 : b3;
                    const int nib = (k & 1) ? (bb >> 4) : (bb & 0x0F);
                    // P4b: I2F is quarter-rate on sm_86; these ranges are exact in the
                    // 2^23 binade. Same values, same expression order -> bit-exact.
                    const float scf = __int_as_float(0x4B400000 + sc) - 12582912.0f;
                    const float mf = __int_as_float(0x4B400000 + m) - 12582912.0f;
                    const float nf = __int_as_float(0x4B400000 + nib) - 12582912.0f;
                    const float w = (d * scf) * nf - (dm * mf);
                    acc += w * xb[k * 32 + lane];
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane == 0) y[row] = acc;
        }

        // ================= IQ4_XS =================
        __global__ void gemv_iq4xs_kernel(const block_iq4_xs* __restrict__ M,
            const float* __restrict__ x,
            float* __restrict__ y, int rows, int cols) {
            extern __shared__ float s_x[];
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            for (int i = tid; i < cols; i += nth) s_x[i] = x[i];
            __syncthreads();

            const int row = blockIdx.x * blockDim.y + threadIdx.y;
            if (row >= rows) return;
            const int lane = threadIdx.x;
            const int nb = cols / QK_K;
            const block_iq4_xs* rp = M + (size_t)row * nb;
            const int  j = lane & 15;
            const bool hi = (lane >= 16);

            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const block_iq4_xs* bx = rp + b;
                const float d = __half2float(__ushort_as_half(bx->d));
                const uint16_t sh = bx->scales_h;
                const float* xb = s_x + b * QK_K;

#pragma unroll
                for (int ib = 0; ib < 8; ++ib) {
                    const int lo = (bx->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F;
                    const int ls = lo | (((sh >> (2 * ib)) & 3) << 4);
                    const float dl = d * (float)(ls - 32);
                    const uint8_t q = bx->qs[16 * ib + j];
                    const int nib = hi ? (q >> 4) : (q & 0x0F);
                    const float w = dl * (float)c_iq4nl_values[nib];
                    acc += w * xb[32 * ib + lane];
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane == 0) y[row] = acc;
        }

        // ================= Q5_K =================
        // 256 elements/block, 4 groups of 64. Each group = 32 low-nibble + 32 high-nibble.
        // qh is 32 bytes shared across groups; bit 2*g selects the low-half high bit,
        // bit 2*g+1 the high-half. q5 = nib + hi_bit*16 (0..31, NO -32).
        __global__ void gemv_q5k_kernel(const block_q5_k* __restrict__ M,
            const float* __restrict__ x,
            float* __restrict__ y,
            int rows, int cols) {
            extern __shared__ float s_x[];
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            for (int i = tid; i < cols; i += nth) s_x[i] = x[i];
            __syncthreads();

            const int row = blockIdx.x * blockDim.y + threadIdx.y;
            if (row >= rows) return;
            const int lane = threadIdx.x;
            const int nb = cols / QK_K;
            const block_q5_k* rp = M + (size_t)row * nb;

            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const block_q5_k* bk = rp + b;
                const float d = __half2float(__ushort_as_half(bk->d));
                const float dm = __half2float(__ushort_as_half(bk->dmin));
                const float* xb = s_x + b * QK_K;

                for (int g = 0; g < 4; ++g) {
                    int sc0, m0, sc1, m1;
                    q4k_scale_min(2 * g, bk->scales, sc0, m0);
                    q4k_scale_min(2 * g + 1, bk->scales, sc1, m1);

                    const float d1 = d * (__int_as_float(0x4B400000 + sc0) - 12582912.0f);
                    const float m1f = dm * (__int_as_float(0x4B400000 + m0) - 12582912.0f);
                    const float d2 = d * (__int_as_float(0x4B400000 + sc1) - 12582912.0f);
                    const float m2f = dm * (__int_as_float(0x4B400000 + m1) - 12582912.0f);
                    const int ql_base = 32 * g;
                    const int ebase = 64 * g;

                    {
                        const int l = lane;
                        const uint8_t ql_byte = bk->qs[ql_base + l];
                        const int lo4 = ql_byte & 0x0F;
                        const int hi_bit = (bk->qh[l] >> (2 * g)) & 1;
                        const int q5 = lo4 + hi_bit * 16;
                        acc += (d1 * (__int_as_float(0x4B400000 + q5) - 12582912.0f) - m1f) * xb[ebase + l];
                    }
                    {
                        const int l = lane;
                        const uint8_t ql_byte = bk->qs[ql_base + l];
                        const int hi4 = ql_byte >> 4;
                        const int hi_bit = (bk->qh[l] >> (2 * g + 1)) & 1;
                        const int q5 = hi4 + hi_bit * 16;
                        acc += (d2 * (__int_as_float(0x4B400000 + q5) - 12582912.0f) - m2f) * xb[ebase + 32 + l];
                    }
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane == 0) y[row] = acc;
        }

        // ================= BF16 =================
        __global__ void gemv_bf16_kernel(const uint16_t* __restrict__ M,
            const float* __restrict__ x,
            float* __restrict__ y, int rows, int cols) {
            extern __shared__ float s_x[];
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            for (int i = tid; i < cols; i += nth) s_x[i] = x[i];
            __syncthreads();

            const int row = blockIdx.x * blockDim.y + threadIdx.y;
            if (row >= rows) return;
            const int lane = threadIdx.x;
            const uint16_t* rp = M + (size_t)row * cols;
            float acc = 0.0f;
            for (int c = lane; c < cols; c += 32) {
                const uint32_t u = ((uint32_t)rp[c]) << 16;
                float w; memcpy(&w, &u, 4);
                acc += w * s_x[c];
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane == 0) y[row] = acc;
        }

        // ================= R rows per warp (Q6_K, BF16) =================
        // One warp handles R consecutive rows. The x-fragment is loaded from
        // shared ONCE per 256-block and reused across all R rows, so shared
        // traffic drops R-fold and R independent weight-load chains are in
        // flight instead of one. Per-row accumulation order, lane->element
        // mapping and the warp reduction tree are UNCHANGED -> bit-exact.
        //
        // int->float via the exponent trick, also exact for these ranges:
        //   q6 in [0,63]  : bitcast(0x4B000000|q6) - 8388640.0f  == (float)(q6-32)
        //   s8 in [-32,31]: bitcast(0x4B400000+s8) - 12582912.0f == (float)s8
        // I2F is quarter-rate on Ampere; this replaces 16 of them per block/lane.
        template<int R>
        __global__ void gemv_q6k_R_kernel(const block_q6_K* __restrict__ M,
            const float* __restrict__ x,
            float* __restrict__ y, int rows, int cols) {
            extern __shared__ float s_x[];
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            for (int i = tid; i < cols; i += nth) s_x[i] = x[i];
            __syncthreads();

            const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * R;
            if (row0 >= rows) return;
            const int lane = threadIdx.x;
            const int nb = cols / QK_K;
            const int is = lane >> 4;

            float acc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = 0.0f;

            for (int b = 0; b < nb; ++b) {
                const float* xb = s_x + b * QK_K;
                float xv[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) xv[k] = xb[k * 32 + lane];

#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int row = row0 + r;
                    if (row >= rows) continue;
                    const block_q6_K* b6 = M + (size_t)row * nb + b;
                    const float d = __half2float(__ushort_as_half(b6->d));
                    const uint8_t* ql = b6->ql;
                    const uint8_t* qh = b6->qh;
                    const int8_t* sc = b6->scales;
                    const uint8_t a0 = ql[lane], a1 = ql[lane + 32];
                    const uint8_t a2 = ql[lane + 64], a3 = ql[lane + 96];
                    const uint8_t h0 = qh[lane], h1 = qh[lane + 32];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int h = k >> 2, g = k & 3;
                        const uint8_t qb = h ? ((g & 1) ? a3 : a2) : ((g & 1) ? a1 : a0);
                        const uint8_t hb = h ? h1 : h0;
                        const int nib = (g < 2) ? (qb & 0x0F) : (qb >> 4);
                        const int q6 = nib | (((hb >> (2 * g)) & 3) << 4);
                        const float qf = __int_as_float(0x4B000000 | q6) - 8388640.0f;
                        const int s8 = (int)sc[8 * h + is + 2 * g];
                        const float sf = __int_as_float(0x4B400000 + s8) - 12582912.0f;
                        const float w = (d * sf) * qf;
                        acc[r] += w * xv[k];
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float a = acc[r];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    a += __shfl_down_sync(0xffffffffu, a, off);
                if (lane == 0 && row0 + r < rows) y[row0 + r] = a;
            }
        }

        // T columns in ONE launch. Per column the arithmetic is identical to
        // gemv_bf16_R_kernel: same s_x staging, same lane stride, same shuffle
        // tree, same acc order. BIT-EXACT.
        // Barriers are OUTSIDE the row guard so every thread reaches them --
        // the original's early `return` would deadlock here.
        template<int R>
        __global__ void gemv_bf16_RT_kernel(const uint16_t* __restrict__ M,
            const float* __restrict__ x, float* __restrict__ y,
            int rows, int cols, int T) {
            extern __shared__ float s_x[];
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * R;
            const int lane = threadIdx.x;
            for (int t = 0; t < T; ++t) {
                const float* xt = x + (size_t)t * cols;
                for (int i = tid; i < cols; i += nth) s_x[i] = xt[i];
                __syncthreads();
                if (row0 < rows) {
                    float acc[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
                    for (int c = lane; c < cols; c += 32) {
                        const float xv = s_x[c];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const int row = row0 + r;
                            if (row >= rows) continue;
                            const uint32_t u = ((uint32_t)M[(size_t)row * cols + c]) << 16;
                            float w; memcpy(&w, &u, 4);
                            acc[r] += w * xv;
                        }
                    }
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float a = acc[r];
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1)
                            a += __shfl_down_sync(0xffffffffu, a, off);
                        if (lane == 0 && row0 + r < rows)
                            y[(size_t)t * rows + row0 + r] = a;
                    }
                }
                __syncthreads();   // s_x is about to be overwritten
            }
        }

        template<int R>
        __global__ void gemv_bf16_R_kernel(const uint16_t* __restrict__ M,
            const float* __restrict__ x,
            float* __restrict__ y, int rows, int cols) {
            extern __shared__ float s_x[];
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            for (int i = tid; i < cols; i += nth) s_x[i] = x[i];
            __syncthreads();

            const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * R;
            if (row0 >= rows) return;
            const int lane = threadIdx.x;

            float acc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = 0.0f;

            for (int c = lane; c < cols; c += 32) {
                const float xv = s_x[c];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int row = row0 + r;
                    if (row >= rows) continue;
                    const uint32_t u = ((uint32_t)M[(size_t)row * cols + c]) << 16;
                    float w; memcpy(&w, &u, 4);
                    acc[r] += w * xv;
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float a = acc[r];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    a += __shfl_down_sync(0xffffffffu, a, off);
                if (lane == 0 && row0 + r < rows) y[row0 + r] = a;
            }
        }

        // ================= IQ4_NL slot pool (MoE experts, currently unused) =================
        struct IQScratch {
            void* dM = nullptr; size_t capM = 0;
            float* dX = nullptr; size_t capX = 0;
            float* dY = nullptr; size_t capY = 0;
            cudaStream_t s = nullptr;
        };
        static IQScratch g_iq[IQ4NL_MAX_SLOTS];
        static bool g_iq_tried = false, g_iq_ok = false;

        static bool iq_init() {
            if (g_iq_tried) return g_iq_ok;
            g_iq_tried = true;
            int n = 0;
            if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return false;
            if (cudaSetDevice(0) != cudaSuccess) return false;
            g_iq_ok = true; return true;
        }
        bool iq4_nl_available() { return iq_init(); }

        static bool iq_valid(int slot, int64_t rows, int64_t cols) {
            return iq_init() && slot >= 0 && slot < IQ4NL_MAX_SLOTS
                && rows > 0 && cols > 0 && (cols % QK4_NL) == 0
                && rows <= 0x7fffffff && cols <= 0x7fffffff;
        }

        // P11-D REBUILD (owner rule 2026-12-23, docs/Lazy_Allocs.md): after
        // the arena cudaHostRegister (host_register below) NOTHING in this
        // file may allocate again. The pinned-page budget is gone; a device
        // cudaMalloc evicts registered arena pages, and any buffer whose
        // address a step graph baked would dangle when its grow branch
        // cudaFree'd it. From the pin on, every grow branch REFUSES and
        // the caller's documented fail-closed arm runs.
        static bool g_ws_pinned = false;
        // Print each distinct refusal name ONCE (repeats suppressed). The old
        // count-cap hid WHICH buffers were still missing after the eighth
        // repeat of the first one - exactly the blind spot that cost a run.
        static void ws_refused(const char* who) {
            static std::vector<std::string> names;
            for (size_t i = 0; i < names.size(); ++i)
                if (names[i] == who) return;
            names.push_back(who);
            fprintf(stderr, "ws: post-pin allocation refused (%s)\n", who);
        }

        bool iq4_nl_upload(int slot, const void* M_host, int64_t rows, int64_t cols) {
            if (!iq_valid(slot, rows, cols) || !M_host) return false;
            IQScratch& s = g_iq[slot];
            if (!s.s && cudaStreamCreate(&s.s) != cudaSuccess) return false;
            const size_t need = (size_t)rows * (size_t)(cols / QK4_NL) * sizeof(block_iq4_nl);
            if (need > s.capM) {
                if (g_ws_pinned) { ws_refused("iq4_nl dM"); return false; }
                if (s.dM) { cudaFree(s.dM); s.dM = nullptr; s.capM = 0; }
                if (cudaMalloc(&s.dM, need) != cudaSuccess) return false;
                s.capM = need;
            }
            if ((size_t)cols > s.capX) {
                if (g_ws_pinned) { ws_refused("iq4_nl dX"); return false; }
                if (s.dX) { cudaFree(s.dX); s.dX = nullptr; s.capX = 0; }
                if (cudaMalloc(&s.dX, (size_t)cols * 4) != cudaSuccess) return false;
                s.capX = (size_t)cols;
            }
            if ((size_t)rows > s.capY) {
                if (g_ws_pinned) { ws_refused("iq4_nl dY"); return false; }
                if (s.dY) { cudaFree(s.dY); s.dY = nullptr; s.capY = 0; }
                if (cudaMalloc(&s.dY, (size_t)rows * 4) != cudaSuccess) return false;
                s.capY = (size_t)rows;
            }
            if (cudaMemcpyAsync(s.dM, M_host, need, cudaMemcpyHostToDevice, s.s) != cudaSuccess) return false;
            return cudaStreamSynchronize(s.s) == cudaSuccess;
        }

        bool iq4_nl_gemv(int slot, const float* x, float* y, int64_t rows, int64_t cols) {
            if (!iq_valid(slot, rows, cols) || !x || !y) return false;
            IQScratch& s = g_iq[slot];
            if (!s.dM || !s.dX || !s.dY || !s.s) return false;
            if ((size_t)cols > s.capX || (size_t)rows > s.capY) return false;
            if (cudaMemcpyAsync(s.dX, x, (size_t)cols * 4, cudaMemcpyHostToDevice, s.s) != cudaSuccess)
                return false;
            const int wpb = 8;
            dim3 blk(32, wpb), grd((unsigned)((rows + wpb - 1) / wpb));
            gemv_iq4_nl_kernel << <grd, blk, (size_t)cols * 4, s.s >> > (
                (const block_iq4_nl*)s.dM, s.dX, s.dY, (int)rows, (int)cols);
            if (cudaGetLastError() != cudaSuccess) return false;
            if (cudaMemcpyAsync(y, s.dY, (size_t)rows * 4, cudaMemcpyDeviceToHost, s.s) != cudaSuccess)
                return false;
            return cudaStreamSynchronize(s.s) == cudaSuccess;
        }

        void iq4_nl_shutdown() {
            for (int i = 0; i < IQ4NL_MAX_SLOTS; ++i) {
                IQScratch& s = g_iq[i];
                if (s.dM) { cudaFree(s.dM); s.dM = nullptr; s.capM = 0; }
                if (s.dX) { cudaFree(s.dX); s.dX = nullptr; s.capX = 0; }
                if (s.dY) { cudaFree(s.dY); s.dY = nullptr; s.capY = 0; }
                if (s.s) { cudaStreamDestroy(s.s); s.s = nullptr; }
            }
        }

        // ================= Native pool + per-slot CUDA graph =================
        struct NatSlot {
            void* dM = nullptr; size_t capM = 0;
            cudaGraphExec_t gexec = nullptr;
            int64_t g_rows = -1, g_cols = -1;
            int     g_kind = -1;
        };
        static NatSlot      g_nat[NATIVE_MAX_SLOTS];
        static float* g_natX = nullptr; static size_t g_natXcap = 0;
        static float* g_natY = nullptr; static size_t g_natYcap = 0;
        static cudaStream_t g_natS = nullptr;
        static bool g_nat_tried = false, g_nat_ok = false;

        // Pinned staging used ONLY by the graph path. Graph nodes bake in host
        // addresses, so the caller's x/y must be copied through fixed buffers.
        static float* g_pinX = nullptr; static size_t g_pinXcap = 0;
        static float* g_pinY = nullptr; static size_t g_pinYcap = 0;

        static int64_t g_graph_builds = 0;
        static int64_t g_direct_calls = 0;

        static int64_t g_ns_h2d = 0, g_ns_launch = 0, g_ns_d2h = 0, g_ns_sync = 0;

        // ---- P5b launch census: declared HERE, above every user ----------
        // native_site_report lives near nat_run (~1900); launch_kind_t,
        // native_gemv_multi_t, native_gemm_t and the HC replay site are all
        // later in the file. Declaring these next to their first incrementer
        // was the build error.
        static uint64_t g_lkt_calls = 0, g_lkt_fb_calls = 0, g_lkt_fb_cols = 0;
        static uint64_t g_mt_tiles = 0, g_mt_launch_ns = 0;
        static uint64_t g_gt_calls = 0, g_gt_launches = 0, g_gt_launch_ns = 0;
        static uint64_t g_hc_replays = 0, g_hc_launch_ns = 0;

        // ---- P11-D D3c: per-site publish doorbells (v8 plan 2d) -------------
        // The mix and router graphs end with a device node that fences and
        // bumps a mapped-pinned counter; the host spins that counter (with
        // the ~2 ms stream-query poke, Strata graph.cpp NOTE 1) instead of
        // paying a full cudaStreamSynchronize round trip per layer. Payload
        // still lands in the existing pinned mirrors (g_hdHy/g_rtHy); the
        // publish node runs AFTER their D2H edges, so seq >= want means the
        // mirror is written. One doorbell per call site, host strictly
        // alternates wait->launch per site, so `want = *h_seq + 1` before
        // any launch is exact. FNX_DB=0: no publish node is captured, the
        // old sync path stays - the graph and the protocol switch together.
        static Doorbell g_db_mixA, g_db_mixF, g_rt_db;   // mix attn / mix ffn / router
        static uint64_t g_db_timeouts = 0;
        static bool db_wanted() {
            static int v = -1;
            if (v < 0) { const char* e = getenv("FNX_DB"); v = (e && e[0] == '0') ? 0 : 1; }
            return v != 0;
        }
        // MUST run in reserve_workspaces: cudaHostAlloc after the arena's
        // cudaHostRegister has no WDDM budget left (see release_grown_workspaces).
        static bool db_init_all() {
            if (!db_wanted()) return false;
            // n_ids=1: seq-only use, the ids slot is unused padding.
            bool ok = doorbell_init(g_db_mixA, 1);
            ok = doorbell_init(g_db_mixF, 1) && ok;
            ok = doorbell_init(g_rt_db, 1) && ok;
            fprintf(stderr, "  db: doorbells %s (FNX_DB=0 disables)\n",
                ok ? "mixA/mixF/router ready" : "partial - sync path stays");
            return ok;
        }
        // Chain graphs are keyed by the mix prefix (L_name(L,"hc_attn") etc.);
        // the suffix names the call site. Any other key gets no doorbell.
        static Doorbell* db_for_key(const char* key) {
            if (!db_wanted() || !key) return nullptr;
            const std::string k = key;
            const char* attn = "hc_attn"; const char* ffn = "hc_ffn";
            if (k.size() >= strlen(attn) && k.compare(k.size() - strlen(attn), strlen(attn), attn) == 0)
                return g_db_mixA.mapped ? &g_db_mixA : nullptr;
            if (k.size() >= strlen(ffn) && k.size() - strlen(ffn) >= 0 && k.compare(k.size() - strlen(ffn), strlen(ffn), ffn) == 0)
                return g_db_mixF.mapped ? &g_db_mixF : nullptr;
            return nullptr;
        }
        void native_stage_take(int64_t& h2d, int64_t& launch, int64_t& d2h, int64_t& sync) {
            h2d = g_ns_h2d; launch = g_ns_launch; d2h = g_ns_d2h; sync = g_ns_sync;
            g_ns_h2d = g_ns_launch = g_ns_d2h = g_ns_sync = 0;
        }

        // P1b BIG/SMALL. The exact-shape census above SATURATES at 64 buckets:
        // decode records +257/step against +665 direct calls, so 408 are dropped
        // silently, and LaunchSite holds no bytes or time. Size classes hold
        // calls / elements / ns for EVERY call. Printed and reset together so
        // the figures are per-step, matching native_stage_take's discipline.
        enum { SZ_N = 5 };
        static uint64_t g_sz_calls[SZ_N] = {}, g_sz_elem[SZ_N] = {}, g_sz_ns[SZ_N] = {};
        static int sz_class(int64_t rows, int64_t cols) {
            const int64_t e = rows * cols;
            if (e < 65536)    return 0;      // < 64K elems
            if (e < 262144)   return 1;      // < 256K
            if (e < 1048576)  return 2;      // < 1M
            if (e < 4194304)  return 3;      // < 4M
            return 4;                        // >= 4M
        }
        void native_size_report(int passes) {
            const double sp = (double)(passes > 0 ? passes : 1);
            static const char* nm[SZ_N] = { "<64K", "<256K", "<1M", "<4M", ">=4M" };
            uint64_t tc = 0, tn = 0;
            for (int i = 0; i < SZ_N; ++i) { tc += g_sz_calls[i]; tn += g_sz_ns[i]; }
            fprintf(stderr, "gemv size/step: calls=%llu total=%.2f ms\n",
                (unsigned long long)(tc / (uint64_t)sp), (double)tn / 1e6 / sp);
            for (int i = 0; i < SZ_N; ++i) {
                if (!g_sz_calls[i]) continue;
                fprintf(stderr, "  %-6s calls=%-7llu elems=%-12llu ms=%7.2f  %5.1f%% of time\n",
                    nm[i], (unsigned long long)(g_sz_calls[i] / (uint64_t)sp),
                    (unsigned long long)(g_sz_elem[i] / (uint64_t)sp),
                    (double)g_sz_ns[i] / 1e6 / sp,
                    tn ? 100.0 * (double)g_sz_ns[i] / (double)tn : 0.0);
                g_sz_calls[i] = g_sz_elem[i] = g_sz_ns[i] = 0;
            }
        }

        // GPU-busy on the two launch choke points. Strata times stages with
        // cudaEventRecord (layer.cpp st_begin/st_end) and reports the attention
        // block as 55% of a 26.6 ms token = 14.6 ms of GPU time. Our 28.6 ms for
        // the same block is HOST WALL including ~160 stream syncs. Comparing the
        // two has been the error behind every failed attribution this session.
        // Pair: A queued after the H2D, B after the launches -> elapsed is the
        // kernel span alone. Every call syncs, so all events are complete when
        // the report reads them. FNX_GPU_BUSY=1 to enable (2 records/call).
        static bool gb_wanted() {
            static int v = -1;
            if (v < 0) { const char* e = getenv("FNX_GPU_BUSY"); v = (e && e[0] == '1') ? 1 : 0; }
            return v != 0;
        }
        static cudaEvent_t g_gb[1024];
        static bool g_gb_ready = false;
        static int g_gb_n = 0;
        static uint64_t g_gb_drop = 0;
        static void gb_mark(cudaStream_t s) {
            if (!gb_wanted()) return;
            if (!g_gb_ready) {
                for (int i = 0; i < 1024; ++i)
                    if (cudaEventCreate(&g_gb[i]) != cudaSuccess) { cudaGetLastError(); return; }
                g_gb_ready = true;
            }
            if (g_gb_n < 1024) cudaEventRecord(g_gb[g_gb_n++], s);
            else ++g_gb_drop;
        }
        // ROOT CAUSE candidate. Strata's CapturedGraph::wait_ms spins on
        // cudaEventQuery + cpu_pause, NEVER cudaStreamSynchronize. On WDDM the
        // latter is a kernel-mode fence wait; the former is a user-mode poll.
        // MEASURED here: GPU-busy 7.95 ms / 124 launches = 64 us, d2h 7.50/124
        // = 60 us (the pageable D2H already blocks for the kernel), yet sync
        // costs 9.65/124 = 78 us MORE -- paid after the GPU is idle.
        // The query IS the driver call that flushes submission; a pure pause
        // spin would hang. Bounded by a real clock, not a pause count.
        static bool spin_wanted() {
            static int v = -1;
            if (v < 0) { const char* e = getenv("FNX_SPIN_SYNC"); v = (e && e[0] == '0') ? 0 : 1; }
            return v != 0;
        }
        static cudaEvent_t g_doneEv = nullptr;
        static bool nat_sync(cudaStream_t s) {
            if (!spin_wanted()) return cudaStreamSynchronize(s) == cudaSuccess;
            if (!g_doneEv) {
                if (cudaEventCreateWithFlags(&g_doneEv, cudaEventDisableTiming) != cudaSuccess) {
                    cudaGetLastError(); g_doneEv = nullptr;
                    return cudaStreamSynchronize(s) == cudaSuccess;
                }
            }
            if (cudaEventRecord(g_doneEv, s) != cudaSuccess) { cudaGetLastError(); return false; }
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
            for (;;) {
                const cudaError_t q = cudaEventQuery(g_doneEv);
                if (q == cudaSuccess) return true;
                if (q != cudaErrorNotReady) { cudaGetLastError(); return false; }
                if (std::chrono::steady_clock::now() >= deadline) return false;
                for (int i = 0; i < 64; ++i) _mm_pause();
            }
        }

        // ---- P10a.4: GDN recurrence, device ------------------------------
        // OUR layout, not Strata's: state[h][j][i], contract over i, output j.
        //   kv[j]      = Σ_i S[h][j][i]·k[i]
        //   d[j]       = (v[h][j] − dec·kv[j])·beta[h]
        //   S[h][j][i] = dec·S[h][j][i] + k[i]·d[j]
        //   o[h][j]    = Σ_i S_new[h][j][i]·q[i]        (NO scale — qsc is in qn)
        // One warp per (head, j); lane holds i = r*32+lane, r=0..3. i is the
        // contiguous axis, so the 32 lanes read 128 consecutive floats.
        static constexpr int GDN_S = 128;

        __device__ __forceinline__ float fnx_gdn_wsum(float v) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 32);
            return v;
        }

        // One warp per (head, j). Lane holds i = r*32+lane, r=0..3.
        __global__ void __launch_bounds__(128, 2)
            fnx_gdn_step_kernel(float* __restrict__ state,
                const float* __restrict__ q, const float* __restrict__ k,
                const float* __restrict__ v, const float* __restrict__ a,
                const float* __restrict__ beta, float* __restrict__ out,
                int h_k, int h_v, int tiled) {
            const int h = blockIdx.x;
            const int lane = threadIdx.x;
            const int j = blockIdx.z * blockDim.y + threadIdx.y;
            const int qh = tiled ? h / (h_v / h_k) : h % h_k;
            float* const Sh = state + (size_t)h * GDN_S * GDN_S + (size_t)j * GDN_S;

            float s_sh[4], k_r[4], q_r[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int i = r * 32 + lane;
                s_sh[r] = Sh[i];
                k_r[r] = k[qh * GDN_S + i];
                q_r[r] = q[qh * GDN_S + i];
            }
            const float dec = expf(a[h]);
            float kv = 0.0f;
#pragma unroll
            for (int r = 0; r < 4; ++r) kv += s_sh[r] * k_r[r];
            kv = fnx_gdn_wsum(kv);
            const float dj = (v[h * GDN_S + j] - dec * kv) * beta[h];
            float at = 0.0f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                s_sh[r] = dec * s_sh[r] + k_r[r] * dj;
                at += s_sh[r] * q_r[r];
            }
            at = fnx_gdn_wsum(at);
            if (lane == 0) out[h * GDN_S + j] = at;
#pragma unroll
            for (int r = 0; r < 4; ++r) Sh[r * 32 + lane] = s_sh[r];
        }

        // One-time parity characterisation vs a scalar fp64 reference using the
        // SAME math order (decay before prediction). Reports the real fp32 delta.
        static bool gdn_selftest() {
            const int hk = 16, hv = 48, S = GDN_S;
            const size_t nst = (size_t)hv * S * S;
            std::vector<float> hst(nst), hq((size_t)hk * S), hk_((size_t)hk * S),
                hvv((size_t)hv * S), ha(hv), hb(hv);
            // (int) cast BEFORE the subtract: size_t arithmetic underflows to
            // ~1.8e19 when i%N < offset, which overflowed the fp32 kernel to
            // NaN and reported max_abs=0 / RMS=nan instead of a real delta.
            for (size_t i = 0; i < nst; ++i) hst[i] = 0.01f * (float)((int)(i % 37) - 18);
            for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.02f * (float)((int)(i % 23) - 11);
            for (size_t i = 0; i < hk_.size(); ++i) hk_[i] = 0.02f * (float)((int)(i % 19) - 9);
            for (size_t i = 0; i < hvv.size(); ++i) hvv[i] = 0.03f * (float)((int)(i % 29) - 14);
            for (int h = 0; h < hv; ++h) { ha[h] = -0.05f - 0.001f * (float)h; hb[h] = 0.3f + 0.01f * (float)(h % 7); }

            // scalar fp64 reference in OUR index roles: contract i, output j, no scale
            std::vector<double> rst(nst);
            for (size_t i = 0; i < nst; ++i) rst[i] = (double)hst[i];
            std::vector<float> rout((size_t)hv * S);
            for (int h = 0; h < hv; ++h) {
                const int qh = h % hk;
                const double dec = std::exp((double)ha[h]);
                double* const Sh = rst.data() + (size_t)h * S * S;
                for (int j = 0; j < S; ++j) {
                    double* const r = Sh + (size_t)j * S;
                    double kv = 0.0;
                    for (int i = 0; i < S; ++i)
                        kv += r[i] * (double)hk_[(size_t)qh * S + i];
                    const double dj = ((double)hvv[(size_t)h * S + j] - dec * kv) * (double)hb[h];
                    double at = 0.0;
                    for (int i = 0; i < S; ++i) {
                        r[i] = dec * r[i] + (double)hk_[(size_t)qh * S + i] * dj;
                        at += r[i] * (double)hq[(size_t)qh * S + i];
                    }
                    rout[(size_t)h * S + j] = (float)at;
                }
            }

            float* dst = nullptr; const size_t stb = nst * 4;
            float* dq = nullptr, * dk = nullptr, * dv = nullptr, * da = nullptr, * db = nullptr, * do_ = nullptr;
            bool ok = cudaMalloc(&dst, stb) == cudaSuccess
                && cudaMalloc(&dq, hq.size() * 4) == cudaSuccess
                && cudaMalloc(&dk, hk_.size() * 4) == cudaSuccess
                && cudaMalloc(&dv, hvv.size() * 4) == cudaSuccess
                && cudaMalloc(&da, hv * 4) == cudaSuccess
                && cudaMalloc(&db, hv * 4) == cudaSuccess
                && cudaMalloc(&do_, rout.size() * 4) == cudaSuccess;
            if (!ok) { cudaGetLastError(); return false; }
            cudaMemcpy(dst, hst.data(), stb, cudaMemcpyHostToDevice);
            cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dk, hk_.data(), hk_.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dv, hvv.data(), hvv.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(da, ha.data(), hv * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(db, hb.data(), hv * 4, cudaMemcpyHostToDevice);
            fnx_gdn_step_kernel << <dim3(hv, 1, S / 4), dim3(32, 4), 0, g_natS >> > (
                dst, dq, dk, dv, da, db, do_, hk, hv, 0);
            const bool launched = (cudaGetLastError() == cudaSuccess)
                && (cudaStreamSynchronize(g_natS) == cudaSuccess);
            std::vector<float> got(rout.size());
            if (launched) cudaMemcpy(got.data(), do_, rout.size() * 4, cudaMemcpyDeviceToHost);
            cudaFree(dst); cudaFree(dq); cudaFree(dk); cudaFree(dv);
            cudaFree(da); cudaFree(db); cudaFree(do_);
            cudaGetLastError();
            if (!launched) { fprintf(stderr, "  gdn selftest: LAUNCH FAILED\n"); return false; }

            double mx = 0.0, ss = 0.0;
            size_t nbad = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                const double e = std::fabs((double)got[i] - (double)rout[i]);
                if (!std::isfinite(e)) { ++nbad; continue; }
                if (e > mx) mx = e;
                ss += e * e;
            }
            if (nbad) {
                fprintf(stderr, "  gdn selftest: %zu/%zu NON-FINITE -- kernel or reference overflowed\n",
                    nbad, got.size());
                return false;
            }
            const double rms = std::sqrt(ss / (double)got.size());
            fprintf(stderr, "  gdn selftest: max_abs=%.3e RMS=%.3e (fp32 butterfly vs fp64 serial) %s\n",
                mx, rms, rms < 1e-4 ? "OK" : "FAILED -> kernel refused");
            return rms < 1e-4;
        }

        // ---- conv + silu, T=1. history is [3][C] of RAW qkv (not conv output).
        // wT is the transposed pack [4][C]. Shifts history in place.
        __global__ void fnx_gdn_conv_silu_kernel(float* __restrict__ hist,
            const float* __restrict__ in, const float* __restrict__ wT,
            float* __restrict__ out, int C) {
            const int c = blockIdx.x * blockDim.x + threadIdx.x;
            if (c >= C) return;
            const float h0 = hist[c], h1 = hist[C + c], h2 = hist[2 * C + c];
            const float x = in[c];
            const float s = h0 * wT[c] + h1 * wT[C + c]
                + h2 * wT[2 * C + c] + x * wT[3 * C + c];
            out[c] = s / (1.0f + expf(-s));
            hist[c] = h1; hist[C + c] = h2; hist[2 * C + c] = x;
        }

        // ---- l2 norm over rows of 128. scale = 1/sqrt(ss + eps), then a SECOND
        // rounded multiply by `after` -- our code does l2_norm then `*= qsc`,
        // two stores, so the two roundings are preserved. after=1 for k.
        __global__ void fnx_gdn_l2_kernel(float* __restrict__ rows, int nrows,
            float eps, float after) {
            const int r = blockIdx.x;
            if (r >= nrows) return;
            const int lane = threadIdx.x;
            float* p = rows + (size_t)r * GDN_S;
            float v[4]; float ss = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) { v[q] = p[q * 32 + lane]; ss += v[q] * v[q]; }
            ss = fnx_gdn_wsum(ss);
            const float sc = 1.0f / sqrtf(ss + eps);
#pragma unroll
            for (int q = 0; q < 4; ++q) p[q * 32 + lane] = v[q] * sc;
            if (after != 1.0f) {
#pragma unroll
                for (int q = 0; q < 4; ++q) p[q * 32 + lane] *= after;
            }
        }

        // ---- epilogue: rms_norm(o) then (tmp*sn)*sigmoid(z), in place on o.
        // sn is one 128-vector shared by all heads (indexed by i only).
        __global__ void fnx_gdn_epi_kernel(float* __restrict__ o,
            const float* __restrict__ z, const float* __restrict__ sn,
            int nrows, float eps) {
            const int r = blockIdx.x;
            if (r >= nrows) return;
            const int lane = threadIdx.x;
            float* p = o + (size_t)r * GDN_S;
            const float* zz = z + (size_t)r * GDN_S;
            float v[4]; float ss = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) { v[q] = p[q * 32 + lane]; ss += v[q] * v[q]; }
            ss = fnx_gdn_wsum(ss);
            const float sc = 1.0f / sqrtf(ss / (float)GDN_S + eps);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int i = q * 32 + lane;
                const float t = v[q] * sc;
                p[i] = t * sn[i] * (1.0f / (1.0f + expf(-zz[i])));
            }
        }

        // ---- T-batched conv+silu. Each thread owns channel c, so the three
        // history taps and the four weights live in REGISTERS across all t.
        // The T=1 path reloads them per token; this loads them once per chunk.
        __global__ void fnx_gdn_conv_silu_T_kernel(float* __restrict__ hist,
            const float* __restrict__ in, const float* __restrict__ wT,
            float* __restrict__ out, int C, int T) {
            const int c = blockIdx.x * blockDim.x + threadIdx.x;
            if (c >= C) return;
            float h0 = hist[c], h1 = hist[C + c], h2 = hist[2 * C + c];
            const float w0 = wT[c], w1 = wT[C + c], w2 = wT[2 * C + c], w3 = wT[3 * C + c];
            for (int t = 0; t < T; ++t) {
                const float x = in[(size_t)t * C + c];
                const float s = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
                out[(size_t)t * C + c] = s / (1.0f + expf(-s));
                h0 = h1; h1 = h2; h2 = x;
            }
            hist[c] = h0; hist[C + c] = h1; hist[2 * C + c] = h2;
        }

        // ---- T-batched recurrence. Each warp owns (head, j); the 4 state
        // floats stay in REGISTERS across all t. State is read ONCE and written
        // ONCE per chunk instead of per token -- 3.1 MB/layer/token becomes
        // 3.1 MB/layer/chunk. t is SEQUENTIAL inside the warp, as it must be.
        __global__ void __launch_bounds__(128, 2)
            fnx_gdn_step_T_kernel(float* __restrict__ state,
                const float* __restrict__ q, const float* __restrict__ k,
                const float* __restrict__ v, const float* __restrict__ a,
                const float* __restrict__ beta, float* __restrict__ out,
                int h_k, int h_v, int T, int tiled, size_t v_stride) {
            const int h = blockIdx.x;
            const int lane = threadIdx.x;
            const int j = blockIdx.z * blockDim.y + threadIdx.y;
            const int qh = tiled ? h / (h_v / h_k) : h % h_k;
            float* const Sh = state + (size_t)h * GDN_S * GDN_S + (size_t)j * GDN_S;
            float s_sh[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) s_sh[r] = Sh[r * 32 + lane];
            const size_t qkstride = (size_t)h_k * GDN_S;
            // v lives INSIDE conv, so its per-token stride is qkvD (10240),
            // not h_v*128. out is its own contiguous [T][h_v*128] buffer.
            const size_t ostride = (size_t)h_v * GDN_S;
            for (int t = 0; t < T; ++t) {
                const float* qt = q + (size_t)t * qkstride + (size_t)qh * GDN_S;
                const float* kt = k + (size_t)t * qkstride + (size_t)qh * GDN_S;
                float k_r[4], q_r[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int i = r * 32 + lane;
                    k_r[r] = kt[i]; q_r[r] = qt[i];
                }
                const float dec = expf(a[(size_t)t * h_v + h]);
                const float bet = beta[(size_t)t * h_v + h];
                float kv = 0.0f;
#pragma unroll
                for (int r = 0; r < 4; ++r) kv += s_sh[r] * k_r[r];
                kv = fnx_gdn_wsum(kv);
                const float dj = (v[(size_t)t * v_stride + (size_t)h * GDN_S + j] - dec * kv) * bet;
                float at = 0.0f;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    s_sh[r] = dec * s_sh[r] + k_r[r] * dj;
                    at += s_sh[r] * q_r[r];
                }
                at = fnx_gdn_wsum(at);
                if (lane == 0)
                    out[(size_t)t * ostride + (size_t)h * GDN_S + j] = at;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) Sh[r * 32 + lane] = s_sh[r];
        }

        // l2 with a SOURCE stride: conv is [T][qkvD], qn/kn are [T][Hk*Sk].
        // One block per (t, row), 32 lanes x 4 elements. No D2D staging needed.
        __global__ void fnx_gdn_l2_T_kernel(const float* __restrict__ src, size_t ss,
            float* __restrict__ dst, size_t ds, int rows_per_t, int T,
            float eps, float after) {
            const int idx = blockIdx.x;
            const int t = idx / rows_per_t;
            if (t >= T) return;
            const int r = idx - t * rows_per_t;
            const int lane = threadIdx.x;
            const float* s = src + (size_t)t * ss + (size_t)r * GDN_S;
            float* d = dst + (size_t)t * ds + (size_t)r * GDN_S;
            float v[4]; float sum = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) { v[q] = s[q * 32 + lane]; sum += v[q] * v[q]; }
            sum = fnx_gdn_wsum(sum);
            const float sc = 1.0f / sqrtf(sum + eps);
#pragma unroll
            for (int q = 0; q < 4; ++q) d[q * 32 + lane] = v[q] * sc;
            if (after != 1.0f) {
#pragma unroll
                for (int q = 0; q < 4; ++q) d[q * 32 + lane] *= after;
            }
        }

        bool native_gdn_l2_T(const float* d_src, size_t src_stride,
            float* d_dst, size_t dst_stride, int rows_per_t, int T,
            float eps, float after) {
            if (!g_natS || rows_per_t <= 0 || T <= 0 || !d_src || !d_dst) return false;
            fnx_gdn_l2_T_kernel << <T * rows_per_t, 32, 0, g_natS >> > (
                d_src, src_stride, d_dst, dst_stride, rows_per_t, T, eps, after);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            return true;
        }

        bool native_gdn_conv_silu_T(float* d_hist, const float* d_in, const float* d_wT,
            float* d_out, int C, int T) {
            if (!g_natS || C <= 0 || T <= 0 || !d_hist || !d_in || !d_wT || !d_out) return false;
            fnx_gdn_conv_silu_T_kernel << <(C + 255) / 256, 256, 0, g_natS >> > (
                d_hist, d_in, d_wT, d_out, C, T);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            return true;
        }

        bool native_gdn_step_T(float* d_state, const float* d_q, const float* d_k,
            const float* d_v, const float* d_a, const float* d_beta, float* d_out,
            int h_k, int h_v, int T, int tiled, size_t v_stride) {
            if (!g_natS || T <= 0 || h_k <= 0 || h_v <= 0 || h_v > 65535 ||
                h_v % h_k != 0) return false;
            if (!d_state || !d_q || !d_k || !d_v || !d_a || !d_beta || !d_out) return false;
            // No selftest gate here: g_gd_verified is declared in the workspace
            // block below this point. The caller gates the whole device path on
            // cuda::gdn_dev_verified() before entering it, which is the same check.
            fnx_gdn_step_T_kernel << <dim3(h_v, 1, GDN_S / 4), dim3(32, 4), 0, g_natS >> > (
                d_state, d_q, d_k, d_v, d_a, d_beta, d_out, h_k, h_v, T, tiled, v_stride);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            return true;
        }

        bool native_gdn_conv_silu(float* d_hist, const float* d_in, const float* d_wT,
            float* d_out, int C) {
            if (!g_natS || C <= 0 || !d_hist || !d_in || !d_wT || !d_out) return false;
            fnx_gdn_conv_silu_kernel << <(C + 255) / 256, 256, 0, g_natS >> > (
                d_hist, d_in, d_wT, d_out, C);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            return true;
        }

        bool native_gdn_l2(float* d_rows, int nrows, float eps, float after) {
            if (!g_natS || nrows <= 0 || !d_rows) return false;
            fnx_gdn_l2_kernel << <nrows, 32, 0, g_natS >> > (d_rows, nrows, eps, after);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            return true;
        }

        bool native_gdn_epi(float* d_o, const float* d_z, const float* d_sn,
            int nrows, float eps) {
            if (!g_natS || nrows <= 0 || !d_o || !d_z || !d_sn) return false;
            fnx_gdn_epi_kernel << <nrows, 32, 0, g_natS >> > (d_o, d_z, d_sn, nrows, eps);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            return true;
        }

        // ---- GDN device workspace. ALL of it reserved PRE-PIN: after
        // cudaHostRegister maps 44 GiB, cudaMalloc fails (measured 3 MB fail).
        // State is DEVICE-AUTHORITATIVE. ctx->gdn_state is park staging only;
        // park_gather must D2H it, park_scatter must H2D it.
        static float* g_gdState = nullptr;  static size_t g_gdStatePer = 0;
        static float* g_gdHist = nullptr;   static size_t g_gdHistPer = 0;
        static float* g_gdWT = nullptr;     static size_t g_gdWtPer = 0;
        static float* g_gdConst = nullptr;  static size_t g_gdConstPer = 0;
        static float* g_gdBuf[9] = { nullptr };
        static int g_gdLayers = 0, g_gdHv = 0, g_gdHk = 0, g_gdSk = 0;
        // P11-G2b: forward-declared for the r_pick capture guard below
        // (the real definition near subm_stream() keeps its initializer).
        static cudaStream_t g_subm;
        static bool g_gdReady = false;

        bool gdn_dev_reserve(int n_layers, int Hv, int Hk, int Sk, int qkvD, int inner) {
            if (g_gdReady) return true;
            if (n_layers <= 0 || Hv <= 0 || Hk <= 0 || Sk <= 0 || qkvD <= 0 || inner <= 0)
                return false;
            g_gdStatePer = (size_t)Hv * Sk * Sk;
            g_gdHistPer = (size_t)3 * qkvD;
            g_gdWtPer = (size_t)4 * qkvD;
            g_gdConstPer = (size_t)(Sk + 2 * Hv);
            const size_t scr[9] = { (size_t)qkvD, (size_t)inner, (size_t)qkvD,
                (size_t)Hk * Sk, (size_t)Hk * Sk, (size_t)Hv * Sk,
                (size_t)Hv, (size_t)Hv, (size_t)Hv };
            bool ok = cudaMalloc(&g_gdState, g_gdStatePer * n_layers * 4) == cudaSuccess
                && cudaMalloc(&g_gdHist, g_gdHistPer * n_layers * 4) == cudaSuccess
                && cudaMalloc(&g_gdWT, g_gdWtPer * n_layers * 4) == cudaSuccess
                && cudaMalloc(&g_gdConst, g_gdConstPer * n_layers * 4) == cudaSuccess;
            for (int i = 0; ok && i < 9; ++i)
                ok = cudaMalloc(&g_gdBuf[i], scr[i] * 4) == cudaSuccess;
            if (!ok) {
                cudaGetLastError();
                if (g_gdState) { cudaFree(g_gdState); g_gdState = nullptr; }
                if (g_gdHist) { cudaFree(g_gdHist); g_gdHist = nullptr; }
                if (g_gdWT) { cudaFree(g_gdWT); g_gdWT = nullptr; }
                if (g_gdConst) { cudaFree(g_gdConst); g_gdConst = nullptr; }
                for (int i = 0; i < 9; ++i)
                    if (g_gdBuf[i]) { cudaFree(g_gdBuf[i]); g_gdBuf[i] = nullptr; }
                return false;
            }
            // state and history start zeroed, exactly as ctx->allocate does
            cudaMemset(g_gdState, 0, g_gdStatePer * n_layers * 4);
            cudaMemset(g_gdHist, 0, g_gdHistPer * n_layers * 4);
            g_gdLayers = n_layers; g_gdHv = Hv; g_gdHk = Hk; g_gdSk = Sk;
            g_gdReady = true;
            fprintf(stderr, "gdn_dev: %d layers, state %.1f MB hist %.1f MB wT %.1f MB\n",
                n_layers, (double)(g_gdStatePer * n_layers * 4) / 1e6,
                (double)(g_gdHistPer * n_layers * 4) / 1e6,
                (double)(g_gdWtPer * n_layers * 4) / 1e6);
            return true;
        }

        float* gdn_dev_const(int idx) {
            return (g_gdReady && idx >= 0 && idx < g_gdLayers)
                ? g_gdConst + (size_t)idx * g_gdConstPer : nullptr;
        }
        // 0 qkv, 1 z, 2 conv, 3 qn, 4 kn, 5 o, 6 al, 7 be, 8 gg
        float* gdn_dev_buf(int which) {
            return (g_gdReady && which >= 0 && which < 9) ? g_gdBuf[which] : nullptr;
        }
        bool gdn_dev_upload(int idx, const float* h_wT, const float* h_sn,
            const float* h_dt, const float* h_sa) {
            if (!g_gdReady || idx < 0 || idx >= g_gdLayers || !h_wT || !h_sn || !h_dt || !h_sa)
                return false;
            float* c = gdn_dev_const(idx);
            return cudaMemcpy(gdn_dev_wT(idx), h_wT, g_gdWtPer * 4, cudaMemcpyHostToDevice) == cudaSuccess
                && cudaMemcpy(c, h_sn, (size_t)g_gdSk * 4, cudaMemcpyHostToDevice) == cudaSuccess
                && cudaMemcpy(c + g_gdSk, h_dt, (size_t)g_gdHv * 4, cudaMemcpyHostToDevice) == cudaSuccess
                && cudaMemcpy(c + g_gdSk + g_gdHv, h_sa, (size_t)g_gdHv * 4, cudaMemcpyHostToDevice) == cudaSuccess;
        }
        // park hooks: state is device-authoritative
        bool gdn_dev_state_get(int idx, float* h_dst) {
            if (!g_gdReady || idx < 0 || idx >= g_gdLayers || !h_dst) return false;
            return cudaMemcpy(h_dst, gdn_dev_state(idx), g_gdStatePer * 4,
                cudaMemcpyDeviceToHost) == cudaSuccess;
        }
        bool gdn_dev_state_put(int idx, const float* h_src) {
            if (!g_gdReady || idx < 0 || idx >= g_gdLayers || !h_src) return false;
            return cudaMemcpy(gdn_dev_state(idx), h_src, g_gdStatePer * 4,
                cudaMemcpyHostToDevice) == cudaSuccess;
        }

        // ---- P10a.4 GDN device workspace -------------------------------------
        // Defined below; invoked from gdn_dev_reserve so its cudaMalloc runs
        // BEFORE the arena pin. Post-pin it fails and silently refuses the
        // kernel forever -- correction #3's failure class.
        static bool gdn_selftest();
        static bool gdn_selftest_T();
        static int g_gd_verified = -1;
        static int g_gdT_verified = -1;
        static int g_gdOwn[256];   // defined below; 0 = host owns, 1 = device owns
        struct GdnDev {
            float* state = nullptr; size_t st = 0;
            float* hist = nullptr;  size_t hi = 0;
            float* wT = nullptr;    size_t wt = 0;
            float* cons = nullptr;  size_t co = 0;
            float* scr = nullptr;
            size_t scr_elems = 0;       // layout size in floats (gdn_dev_layout)
            float* pin_in = nullptr;    // pinned [2*Hv] x maxT, then one
            float* pin_out = nullptr;   // [inner] slot per gidx (gd_pin_ab)
            size_t pin_rows = 0;        // rows actually allocated in the pins
            size_t oq = 0, oz = 0, oc = 0, oqn = 0, okn = 0, oo = 0, oa = 0, ob = 0, og = 0;
            size_t ox = 0, osm = 0, ort = 0, orq = 0;
            // P11-D D4a QSA head chain (T=1): raw Qf (q/gate interleaved),
            // normed q/k, v, gate rows, norm weights. Bounds Hq<=32, Hkv<=4,
            // Dh<=256 like the rope staging below.
            size_t oqf = 0, oqa = 0, okq = 0, oqv = 0, ogq = 0, onq = 0, onk = 0;
            // P11-D D10b: per-layer norm-weight rows are model constants; they
            // must be device-resident (a pageable H2D is illegal during a
            // stream capture). Pool reserved HERE - no cudaMalloc after arena
            // pinning, ever. 24 slots = 12 QSA layers x 2 arrays, no margin.
            size_t ownq = 0, ownk = 0;
            // P11-D D5a device KV row: rotated-v scratch + Q8 byte scratch.
            size_t okvr = 0, okvb = 0;
            // P11-H: verification-window head chain (T rows). Same bounds
            // as the T=1 frame above, VW_MAXT frames each. Reserved always:
            // ~1.4 MB, no post-pin growth ever.
            size_t owqf = 0, owkf = 0, owvf = 0;   // raw Qf/Kf/Vf (gemm out)
            size_t owqa = 0, owka = 0, owkv = 0, owga = 0; // norm(+rope) out
            // P11-D D9: device mirror of ssm_alpha/ssm_beta rows (bit-exact
            // T=1 dots; see src/cuda/gdn_ab.cu). Optional: wab stays null if
            // the allocation is refused and the host dot path keeps running.
            float* wab = nullptr; size_t wstride = 0; int wcols = 0;
            char abBound[64] = {};
            size_t oab = 0;   // raw al/be scratch, [2*Hv], T=1 only
            size_t oabw = 0;  // P11-H window raw alpha rows [VW_MAXT][Hv]
            int n = 0, Hv = 0, Hk = 0, Sk = 0, qkvD = 0, inner = 0, maxT = 0;
            bool ok = false;
        };
        static GdnDev g_gd;
        // P11-H: the commit graph reads the accepted-row count r through a
        // HOST-MAPPED int (UVA): the host writes it before every replay with
        // no CUDA call; the graph's kernels read the same address. One slot
        // is enough: replays are serialized on g_natS.
        static int32_t* g_rdevPin = nullptr;
        bool g_rdev_reserve() {
            if (g_rdevPin) return true;
            if (cudaHostAlloc((void**)&g_rdevPin, sizeof(int32_t),
                cudaHostAllocMapped) != cudaSuccess) {
                cudaGetLastError(); g_rdevPin = nullptr; return false;
            }
            *g_rdevPin = 0;
            return true;
        }

        // P11-D10b: pinned staging for the GDN body's 32 B per-layer inj
        // upload. It must never fall back to a pageable H2D: inside the
        // step-capture walk a pageable cudaMemcpyAsync returns an error and
        // silently invalidates the whole capture (p11d10g: walk refused at
        // L0 "gdn body code=12" + "capture INVALIDATED after GDN arm").
        // The lazy alloc used to happen at the FIRST body call in the
        // process, which after the 44 GiB host-arena cudaHostRegister can
        // fail on this box (WDDM pinned pool). So it is taken here, beside
        // gdn_dev_reserve's successful pin_in/pin_out, where headroom exists.
        static float* g_rcInjPin = nullptr;
        static bool rc_inj_pin_ensure() {
            if (g_rcInjPin) return true;
            if (cudaHostAlloc((void**)&g_rcInjPin, 64 * 8 * 4,
                cudaHostAllocDefault) != cudaSuccess) {
                cudaGetLastError();
                static bool complained = false;
                if (!complained) {
                    complained = true;
                    fprintf(stderr, "rc_inj: cudaHostAlloc(2 KB) failed - "
                        "inj uploads stay pageable; the step walk will refuse "
                        "the GDN body (code=12)\n");
                    fflush(stderr);
                }
                return false;
            }
            return true;
        }

        void gdn_dev_free() {
            if (g_gd.state) { cudaFree(g_gd.state); g_gd.state = nullptr; }
            if (g_gd.hist) { cudaFree(g_gd.hist);  g_gd.hist = nullptr; }
            if (g_gd.wT) { cudaFree(g_gd.wT);    g_gd.wT = nullptr; }
            if (g_gd.cons) { cudaFree(g_gd.cons);  g_gd.cons = nullptr; }
            if (g_gd.scr) { cudaFree(g_gd.scr);   g_gd.scr = nullptr; }
            if (g_gd.wab) { cudaFree(g_gd.wab);   g_gd.wab = nullptr; }
            g_gd.wcols = 0; memset(g_gd.abBound, 0, sizeof(g_gd.abBound));
            if (g_gd.pin_in) { cudaFreeHost(g_gd.pin_in);  g_gd.pin_in = nullptr; }
            if (g_gd.pin_out) { cudaFreeHost(g_gd.pin_out); g_gd.pin_out = nullptr; }
            g_gd.ok = false; g_gd.n = 0;
            cudaGetLastError();
        }

        // P2 rework: the per-token scratch layout is a pure function of TT,
        // so ws_region_bytes can size the GDN scratch at any candidate chunk
        // and restore the reserved layout afterwards (same order as here -
        // bit-identical offsets for a given TT).
        static void gdn_dev_layout(size_t TT) {
            const int qkvD = g_gd.qkvD, inner = g_gd.inner;
            const int Hk = g_gd.Hk, Hv = g_gd.Hv, Sk = g_gd.Sk;
            size_t o = 0;
            g_gd.oq = o; o += TT * (size_t)qkvD;
            g_gd.oz = o; o += TT * (size_t)inner;
            g_gd.oc = o; o += TT * (size_t)qkvD;
            g_gd.oqn = o; o += TT * (size_t)Hk * Sk;
            g_gd.okn = o; o += TT * (size_t)Hk * Sk;
            g_gd.oo = o; o += TT * (size_t)inner;
            g_gd.oa = o; o += TT * (size_t)Hv;
            g_gd.ob = o; o += TT * (size_t)Hv;
            g_gd.og = o; o += TT * (size_t)Hv;
            g_gd.ox = o; o += TT * (size_t)qkvD;   // >= T*E and >= T*inner
            g_gd.osm = o; o += TT * (size_t)qkvD;   // >= T*E
            // rope: table 2*half per t (half <= 128), then q/k staging.
            g_gd.ort = o; o += TT * 256;
            g_gd.orq = o; o += TT * (size_t)(32 + 4) * 256;   // Hq<=32, Hkv<=4, Dh<=256
            // P11-D D4a QSA head chain: single T=1 frame, same bounds.
            g_gd.oqf = o; o += (size_t)(32 * 2) * 256;
            g_gd.oqa = o; o += (size_t)32 * 256;
            g_gd.okq = o; o += (size_t)4 * 256;
            g_gd.oqv = o; o += (size_t)4 * 256;
            g_gd.ogq = o; o += (size_t)32 * 256;
            g_gd.onq = o; o += 256;
            g_gd.onk = o; o += 256;
            g_gd.ownq = o; o += (size_t)24 * 256;
            g_gd.ownk = o; o += (size_t)24 * 256;
            // P11-D D10b: per-layer norm weights are model constants;
            // D5a: v-rotation scratch (Hkv*Dh floats) + K/V Q8 bytes
            // (2 * Hkv*Dh/32*34 = 2176 B = 544 floats).
            g_gd.okvr = o; o += (size_t)4 * 256;
            g_gd.okvb = o; o += 544;
            // P11-H window head frames (see GdnDev.owqf comment).
            g_gd.owqf = o; o += (size_t)VW_MAXT * (32 * 2) * 256;
            g_gd.owkf = o; o += (size_t)VW_MAXT * 4 * 256;
            g_gd.owvf = o; o += (size_t)VW_MAXT * 4 * 256;
            g_gd.owqa = o; o += (size_t)VW_MAXT * 32 * 256;
            g_gd.owka = o; o += (size_t)VW_MAXT * 4 * 256;
            g_gd.owkv = o; o += (size_t)VW_MAXT * 4 * 256;
            g_gd.owga = o; o += (size_t)VW_MAXT * 32 * 256;
            g_gd.oab = o; o += (size_t)2 * Hv;   // D9 raw al/be (T=1)
            // P11-H: raw alpha rows for the verification window (raw beta
            // lives in g_gd.ob, already TT*Hv). Base +W after the T=1 pair.
            g_gd.oabw = o; o += (size_t)VW_MAXT * Hv;
            g_gd.scr_elems = o;
        }
        bool gdn_dev_reserve(int n_gdn, int Hv, int Hk, int Sk,
            int qkvD, int inner, int kern, int maxT, int wcols) {
            if (g_gd.ok) return true;
            if (n_gdn <= 0 || Hv <= 0 || Hk <= 0 || Sk <= 0 ||
                qkvD <= 0 || inner <= 0 || kern < 2 || maxT <= 0) return false;
            g_gd.Hv = Hv; g_gd.Hk = Hk; g_gd.Sk = Sk;
            g_gd.qkvD = qkvD; g_gd.inner = inner; g_gd.maxT = maxT;
            const size_t TT = (size_t)maxT;
            g_gd.st = (size_t)Hv * Sk * Sk;
            g_gd.hi = (size_t)(kern - 1) * qkvD;
            g_gd.wt = (size_t)kern * qkvD;
            g_gd.co = (size_t)(Sk + 2 * Hv);
            // Every per-token region is T-scaled. The T=1 accessors return the
            // region base, so the decode path is unchanged; the T-batched path
            // indexes row t at base + t*stride. The layout itself lives in
            // gdn_dev_layout() so the P2 region swap can rebuild it verbatim.
            gdn_dev_layout(TT);
            const size_t nscr = g_gd.scr_elems;
            // P11-H debug: internal-row hash stage (env-gated recording;
            // reserved only when the debug env is set - no lazy allocations
            // ever, and the ~143 MB pinned arena stays off by default).
            if (getenv("FNX_VW_DUMP")) {
                if (!gdnh_reserve(qkvD > inner ? qkvD : inner)) { /* debug off */ }
            }
            const size_t bs = (size_t)n_gdn * g_gd.st * 4;
            const size_t bh = (size_t)n_gdn * g_gd.hi * 4;
            const size_t bw = (size_t)n_gdn * g_gd.wt * 4;
            const size_t bc = (size_t)n_gdn * g_gd.co * 4;
            const bool alloc = cudaMalloc(&g_gd.state, bs) == cudaSuccess
                && cudaMalloc(&g_gd.hist, bh) == cudaSuccess
                && cudaMalloc(&g_gd.wT, bw) == cudaSuccess
                && cudaMalloc(&g_gd.cons, bc) == cudaSuccess
                && cudaMalloc(&g_gd.scr, nscr * 4) == cudaSuccess
                // [0..TT) is the old shared area for the T>1 path (synchronous,
                // unchanged). [TT..TT+n) is one [2*Hv]/[inner] slot PER LAYER:
                // the T=1 graph for layer L reads/writes its own slot, so the
                // host may stage layer L+1's gg/be while L's graph is in flight
                // (D3b-1 deferred launch, no per-layer host sync).
                && cudaHostAlloc(&g_gd.pin_in, (TT + (size_t)n_gdn) * (size_t)(2 * Hv) * 4, cudaHostAllocDefault) == cudaSuccess
                && g_rdev_reserve()
                && cudaHostAlloc(&g_gd.pin_out, (TT + (size_t)n_gdn) * (size_t)inner * 4, cudaHostAllocDefault) == cudaSuccess;
            if (!alloc) { cudaGetLastError(); gdn_dev_free(); return false; }
            g_gd.pin_rows = TT;   // what reserve_pinned_staging may grow from
            cudaMemset(g_gd.state, 0, bs);
            cudaMemset(g_gd.hist, 0, bh);
            g_gd.n = n_gdn; g_gd.ok = true;
            // Not fatal: rc_inj_pin retries lazily; the body graph simply
            // refuses while the stage is missing. But this call succeeds
            // where a later one (first decode, under capture) can fail.
            rc_inj_pin_ensure();
            // D9: optional weight mirror. Failure only disables the device-dot
            // path (gdn_dev_ab_ready() stays false); reserve must not fail.
            if (wcols > 0 && n_gdn <= (int)sizeof(g_gd.abBound)) {
                const size_t abw = (size_t)n_gdn * 2 * (size_t)Hv * (size_t)wcols * 4;
                if (cudaMalloc(&g_gd.wab, abw) == cudaSuccess) {
                    g_gd.wcols = wcols; g_gd.wstride = (size_t)Hv * (size_t)wcols;
                    fprintf(stderr, "gdn ab: weight mirror %.1f MB (%d layers x 2 x %dx%d)\n",
                        (double)abw / 1e6, n_gdn, Hv, wcols);
                } else cudaGetLastError();
            }
            for (int i = 0; i < 256; ++i) g_gdOwn[i] = 0;
            g_gd_verified = gdn_selftest() ? 1 : 0;
            g_gdT_verified = gdn_selftest_T() ? 1 : 0;
            fprintf(stderr, "gdn_dev: %d layers | state %.1f MB hist %.1f MB "
                "wT %.1f MB const %.2f MB scratch %.2f MB | total %.1f MB\n",
                n_gdn, (double)bs / 1e6, (double)bh / 1e6, (double)bw / 1e6,
                (double)bc / 1e6, (double)(nscr * 4) / 1e6,
                (double)(bs + bh + bw + bc + nscr * 4) / 1e6);
            return true;
        }

        bool gdn_dev_ready() { return g_gd.ok; }
        int  gdn_dev_maxT() { return g_gd.ok ? g_gd.maxT : 0; }
        float* gdn_dev_state(int i) {
            return (g_gd.ok && i >= 0 && i < g_gd.n) ? g_gd.state + (size_t)i * g_gd.st : nullptr;
        }
        float* gdn_dev_hist(int i) {
            return (g_gd.ok && i >= 0 && i < g_gd.n) ? g_gd.hist + (size_t)i * g_gd.hi : nullptr;
        }
        float* gdn_dev_wT(int i) {
            return (g_gd.ok && i >= 0 && i < g_gd.n) ? g_gd.wT + (size_t)i * g_gd.wt : nullptr;
        }
        float* gdn_dev_sn(int i) {
            return (g_gd.ok && i >= 0 && i < g_gd.n) ? g_gd.cons + (size_t)i * g_gd.co : nullptr;
        }
        float* gdn_dev_dt(int i) {
            float* p = gdn_dev_sn(i); return p ? p + g_gd.Sk : nullptr;
        }
        float* gdn_dev_sa(int i) {
            float* p = gdn_dev_sn(i); return p ? p + g_gd.Sk + g_gd.Hv : nullptr;
        }
        float* gdn_dev_qkv() { return g_gd.ok ? g_gd.scr + g_gd.oq : nullptr; }
        float* gdn_dev_z() { return g_gd.ok ? g_gd.scr + g_gd.oz : nullptr; }
        float* gdn_dev_conv() { return g_gd.ok ? g_gd.scr + g_gd.oc : nullptr; }
        float* gdn_dev_qn() { return g_gd.ok ? g_gd.scr + g_gd.oqn : nullptr; }
        float* gdn_dev_kn() { return g_gd.ok ? g_gd.scr + g_gd.okn : nullptr; }
        float* gdn_dev_o() { return g_gd.ok ? g_gd.scr + g_gd.oo : nullptr; }
        float* gdn_dev_al() { return g_gd.ok ? g_gd.scr + g_gd.oa : nullptr; }
        float* gdn_dev_be() { return g_gd.ok ? g_gd.scr + g_gd.ob : nullptr; }
        float* gdn_dev_gg() { return g_gd.ok ? g_gd.scr + g_gd.og : nullptr; }
        // --- P11-D D9: device alpha/beta dots (see src/cuda/gdn_ab.cu).
        // wa/wb mirror the dequantized ssm_alpha/ssm_beta rows (Hv x wcols
        // fp32 each, row-major, wcols == n_embd); oab is the raw 2*Hv output.
        bool   gdn_dev_ab_ready() { return g_gd.wab != nullptr; }
        int    gdn_dev_ab_cols() { return g_gd.wcols; }
        bool   gdn_dev_ab_bound(int i) {
            return g_gd.wab && i >= 0 && i < g_gd.n && g_gd.abBound[i] != 0;
        }
        float* gdn_dev_ab_wa(int i) {
            return (g_gd.wab && i >= 0 && i < g_gd.n)
                ? g_gd.wab + (size_t)i * 2 * g_gd.wstride : nullptr;
        }
        float* gdn_dev_ab_wb(int i) {
            float* wa = gdn_dev_ab_wa(i);
            return wa ? wa + g_gd.wstride : nullptr;
        }
        float* gdn_dev_ab_out() { return g_gd.ok ? g_gd.scr + g_gd.oab : nullptr; }
        int32_t* g_rdev_pin() { return g_rdevPin; }
        // P11-H: raw alpha rows for the window (row t at +t*Hv). Raw beta
        // rows go straight into gdn_dev_be() (already TT*Hv sized).
        float* gdn_dev_ab_out_w() {
            return g_gd.ok ? g_gd.scr + g_gd.oabw : nullptr;
        }
        // One-time per layer: upload the rows. Caller must guarantee rows ==
        // Hv and cols == wcols (checked by the caller against gdn_dev_ab_cols).
        // D2H the raw dots into host al/be and record an event AFTER them.
        // The caller waits ONLY on this event, not the stream: the qkv/gate
        // GEMV group stays in flight while the host runs the sig/splus loop
        // (same overlap the host-dot path had; the dots run on-GPU instead).
        static cudaEvent_t g_ab_ev = nullptr;
        bool gdn_dev_ab_fetch(cudaStream_t s, float* dst_a, float* dst_b, int Hv) {
            float* o = gdn_dev_ab_out();
            if (!g_gd.ok || !g_gd.wab || !s || !dst_a || !dst_b ||
                Hv <= 0 || Hv > g_gd.Hv) return false;
            if (!g_ab_ev) {
                if (cudaEventCreateWithFlags(&g_ab_ev, cudaEventDisableTiming)
                    != cudaSuccess) { cudaGetLastError(); g_ab_ev = nullptr; return false; }
            }
            if (cudaMemcpyAsync(dst_a, o, (size_t)Hv * 4, cudaMemcpyDeviceToHost, s)
                != cudaSuccess ||
                cudaMemcpyAsync(dst_b, o + Hv, (size_t)Hv * 4, cudaMemcpyDeviceToHost, s)
                != cudaSuccess) { cudaGetLastError(); return false; }
            return cudaEventRecord(g_ab_ev, s) == cudaSuccess;
        }
        bool gdn_dev_ab_wait() {
            return g_ab_ev != nullptr && cudaEventSynchronize(g_ab_ev) == cudaSuccess;
        }
        // One-time per layer: upload the rows. Caller must guarantee rows ==
        // Hv and cols == wcols (checked by the caller against gdn_dev_ab_cols).
        bool gdn_dev_ab_bind(int i, const float* hwa, const float* hwb) {
            if (g_gd.abBound[i]) return true;
            float* wa = gdn_dev_ab_wa(i);
            if (!wa || !hwa || !hwb) return false;
            if (cudaMemcpy(g_gd.wab + (size_t)i * 2 * g_gd.wstride, hwa,
                    g_gd.wstride * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(g_gd.wab + (size_t)i * 2 * g_gd.wstride + g_gd.wstride,
                    hwb, g_gd.wstride * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            g_gd.abBound[i] = 1;
            return true;
        }
        float* gdn_dev_x() { return g_gd.ok ? g_gd.scr + g_gd.ox : nullptr; }
        float* gdn_dev_ssm() { return g_gd.ok ? g_gd.scr + g_gd.osm : nullptr; }

        // P11-D phase B: the gate chain (beta_gate, softplus) needs dt/ssm_a on
        // device BEFORE the GEMV/chain block runs, and independently of it.
        // Same target region as gdn_dev_load's dt/sa copies; both write the
        // same values, so either may run first. One sync per layer, ever.
        bool gdn_dev_load_gate(int gidx, const float* dt, const float* sa) {
            if (!g_gd.ok || gidx < 0 || gidx >= g_gd.n) return false;
            static std::map<int, bool> done;
            if (done[gidx]) return true;
            float* ds = gdn_dev_sn(gidx);
            if (!ds || !dt || !sa) return false;
            const size_t nh = (size_t)g_gd.Hv * 4;
            if (cudaMemcpyAsync(ds + g_gd.Sk, dt, nh, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(ds + g_gd.Sk + g_gd.Hv, sa, nh, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
            done[gidx] = true;
            return true;
        }

        // P11-D phase B: dots AND sigmoid/softplus stay on device; the chain
        // graphs are captured WITHOUT the pinned-AB H2D nodes and read dgg/dbe
        // directly. Same working method as Strata's native_gdn_beta_gate /
        // native_gdn_gate (device expf/log1pf, threshold 20). The process
        // picks one variant: capture and replay must agree.
        static bool g_gd_gate_checked = false;
        static bool g_gd_gate_on = true;
        bool gdn_gate_dev_wanted() {
            if (!g_gd_gate_checked) {
                g_gd_gate_checked = true;
                const char* e = getenv("FNX_GDN_GATE_DEV");
                g_gd_gate_on = !(e && e[0] == '0');
            }
            return g_gd_gate_on;
        }

        // Per-layer constants, uploaded ONCE. Syncs, so it must run before any
        // capture -- the first call for a layer is always uncaptured.
        bool gdn_dev_load(int gidx, const float* wT, size_t nwT,
            const float* sn, const float* dt, const float* sa) {
            if (!g_gd.ok || gidx < 0 || gidx >= g_gd.n) return false;
            static std::map<int, bool> done;
            if (done[gidx]) return true;
            if (!wT || !sn || !dt || !sa || nwT != g_gd.wt) return false;
            float* dw = gdn_dev_wT(gidx);
            float* ds = gdn_dev_sn(gidx);
            if (!dw || !ds) return false;
            const size_t nb = (size_t)g_gd.Sk * 4, nh = (size_t)g_gd.Hv * 4;
            if (cudaMemcpyAsync(dw, wT, nwT * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(ds, sn, nb, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(ds + g_gd.Sk, dt, nh, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(ds + g_gd.Sk + g_gd.Hv, sa, nh, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
            done[gidx] = true;
            return true;
        }

        // T-batched parity gate. v sits INSIDE a conv-shaped [T][C] buffer with
        // per-token stride C -- exactly the production layout that the missing
        // v_stride parameter got wrong. fp64 serial reference, our index roles.
        static bool gdn_selftest_T() {
            const int hk = 16, hv = 48, S = GDN_S, T = 4;
            const int C = 2 * hk * S + hv * S;
            const size_t nst = (size_t)hv * S * S;
            std::vector<float> hst(nst), hq((size_t)T * hk * S), hk_((size_t)T * hk * S),
                hcv((size_t)T * C), ha((size_t)T * hv), hb((size_t)T * hv);
            for (size_t i = 0; i < nst; ++i) hst[i] = 0.01f * (float)((int)(i % 37) - 18);
            for (size_t i = 0; i < hq.size(); ++i) hq[i] = 0.02f * (float)((int)(i % 23) - 11);
            for (size_t i = 0; i < hk_.size(); ++i) hk_[i] = 0.02f * (float)((int)(i % 19) - 9);
            for (size_t i = 0; i < hcv.size(); ++i) hcv[i] = 0.03f * (float)((int)(i % 29) - 14);
            for (size_t i = 0; i < ha.size(); ++i) ha[i] = -0.05f - 0.001f * (float)(i % 48);
            for (size_t i = 0; i < hb.size(); ++i) hb[i] = 0.3f + 0.01f * (float)(i % 7);

            std::vector<double> rst(nst);
            for (size_t i = 0; i < nst; ++i) rst[i] = (double)hst[i];
            std::vector<float> rout((size_t)T * hv * S);
            for (int h = 0; h < hv; ++h) {
                const int qh = h % hk;
                double* const Sh = rst.data() + (size_t)h * S * S;
                for (int t = 0; t < T; ++t) {
                    const double dec = std::exp((double)ha[(size_t)t * hv + h]);
                    const double bet = (double)hb[(size_t)t * hv + h];
                    for (int j = 0; j < S; ++j) {
                        double* const r = Sh + (size_t)j * S;
                        double kv = 0.0;
                        for (int i = 0; i < S; ++i)
                            kv += r[i] * (double)hk_[(size_t)t * hk * S + (size_t)qh * S + i];
                        const double vv = (double)hcv[(size_t)t * C + 2 * hk * S + (size_t)h * S + j];
                        const double dj = (vv - dec * kv) * bet;
                        double at = 0.0;
                        for (int i = 0; i < S; ++i) {
                            r[i] = dec * r[i] + (double)hk_[(size_t)t * hk * S + (size_t)qh * S + i] * dj;
                            at += r[i] * (double)hq[(size_t)t * hk * S + (size_t)qh * S + i];
                        }
                        rout[(size_t)t * hv * S + (size_t)h * S + j] = (float)at;
                    }
                }
            }
            float* dst = nullptr; float* dq = nullptr; float* dk = nullptr;
            float* dcv = nullptr; float* da = nullptr; float* db = nullptr; float* dov = nullptr;
            const bool alloc = cudaMalloc(&dst, nst * 4) == cudaSuccess
                && cudaMalloc(&dq, hq.size() * 4) == cudaSuccess
                && cudaMalloc(&dk, hk_.size() * 4) == cudaSuccess
                && cudaMalloc(&dcv, hcv.size() * 4) == cudaSuccess
                && cudaMalloc(&da, ha.size() * 4) == cudaSuccess
                && cudaMalloc(&db, hb.size() * 4) == cudaSuccess
                && cudaMalloc(&dov, rout.size() * 4) == cudaSuccess;
            if (!alloc) { cudaGetLastError(); return false; }
            cudaMemcpy(dst, hst.data(), nst * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dk, hk_.data(), hk_.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dcv, hcv.data(), hcv.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(da, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(db, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice);
            fnx_gdn_step_T_kernel << <dim3(hv, 1, S / 4), dim3(32, 4), 0, g_natS >> > (
                dst, dq, dk, dcv + 2 * hk * S, da, db, dov, hk, hv, T, 0, (size_t)C);
            const bool ran = (cudaGetLastError() == cudaSuccess)
                && (cudaStreamSynchronize(g_natS) == cudaSuccess);
            std::vector<float> got(rout.size());
            if (ran) cudaMemcpy(got.data(), dov, rout.size() * 4, cudaMemcpyDeviceToHost);
            cudaFree(dst); cudaFree(dq); cudaFree(dk); cudaFree(dcv);
            cudaFree(da); cudaFree(db); cudaFree(dov);
            cudaGetLastError();
            if (!ran) { fprintf(stderr, "  gdnT selftest: LAUNCH FAILED\n"); return false; }
            double mx = 0.0, ss = 0.0; size_t nbad = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                const double e = std::fabs((double)got[i] - (double)rout[i]);
                if (!std::isfinite(e)) { ++nbad; continue; }
                if (e > mx) mx = e;
                ss += e * e;
            }
            if (nbad) {
                fprintf(stderr, "  gdnT selftest: %zu/%zu NON-FINITE\n", nbad, got.size());
                return false;
            }
            const double rms = std::sqrt(ss / (double)got.size());
            fprintf(stderr, "  gdnT selftest: T=%d v_stride=%d max_abs=%.3e RMS=%.3e %s\n",
                T, C, mx, rms, rms < 1e-4 ? "OK" : "FAILED -> T path refused");
            return rms < 1e-4;
        }

        bool native_gdn_step(float* d_state, const float* d_q, const float* d_k,
            const float* d_v, const float* d_a, const float* d_beta,
            float* d_out, int h_k, int h_v,
            int st_row_stride, int st_head_stride, int tiled) {
            if (!g_natS || h_k <= 0 || h_v <= 0 || h_v > 65535 || h_v % h_k != 0) return false;
            if (!d_state || !d_q || !d_k || !d_v || !d_a || !d_beta || !d_out) return false;
            if (g_gd_verified < 0) {
                const char* e = getenv("FNX_GDN_SELFTEST");
                if (e && e[0] == '0') g_gd_verified = 1;
                else return false;   // reserve never gated it -- refuse
            }
            if (g_gd_verified != 1) return false;
            fnx_gdn_step_kernel << <dim3(h_v, 1, GDN_S / 4), dim3(32, 4), 0, g_natS >> > (
                d_state, d_q, d_k, d_v, d_a, d_beta, d_out, h_k, h_v, tiled);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            return true;
        }

        // ---- GDN preprocessing: conv_silu, l2_norm, beta_gate, gate, out_norm ----
        // Ported from Strata native_gdn_preprocess.cu, adapted to our stream/layout.

        __global__ void fnx_gdn_l2_norm_kernel(float* __restrict__ input, int rows,
            float eps, float scale_after) {
            const int col = threadIdx.x;
            const int row = blockIdx.x;
            if (row >= rows) return;
            input += (size_t)row * GDN_S;
            const float value = col < GDN_S ? input[col] : 0.0f;
            float partial = 0.0f;
            if (col < GDN_S) partial += value * value;
            partial = fnx_gdn_wsum(partial);
            const float scale = rsqrtf(partial + eps);
            if (col < GDN_S) {
                const float normalized = __fmul_rn(scale, value);
                input[col] = __fmaf_rn(normalized, scale_after, 0.0f);
            }
        }

        __global__ void fnx_gdn_beta_gate_kernel(float* __restrict__ beta, int count) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < count) beta[i] = 1.0f / (1.0f + expf(-beta[i]));
        }

        __global__ void fnx_gdn_gate_kernel(const float* __restrict__ alpha,
            const float* __restrict__ dt, const float* __restrict__ ssm_a,
            float* __restrict__ gate, int count) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= count) return;
            const float value = __fadd_rn(alpha[i], dt[i]);
            const float softplus = value > 20.0f ? value : log1pf(expf(value));
            gate[i] = softplus * ssm_a[i];
        }

        __global__ void fnx_gdn_out_norm_kernel(const float* __restrict__ input,
            const float* __restrict__ z, const float* __restrict__ gamma,
            float* __restrict__ output, int heads, float eps) {
            const int col = threadIdx.x;
            const int head = blockIdx.x;
            if (head >= heads) return;
            const size_t offset = (size_t)head * GDN_S;
            const float value = col < GDN_S ? input[offset + col] : 0.0f;
            float partial = 0.0f;
            if (col < GDN_S) partial += value * value;
            partial = fnx_gdn_wsum(partial);
            const float scale = rsqrtf(partial / (float)GDN_S + eps);
            if (col < GDN_S) {
                const float weighted = __fmul_rn(__fmul_rn(scale, value), gamma[col]);
                const float sigmoid_z = 1.0f / (1.0f + expf(-z[offset + col]));
                output[offset + col] = weighted * sigmoid_z;
            }
        }

        bool native_gdn_l2_norm(float* d_rows, int rows, float eps, float scale_after) {
            if (!g_natS || rows <= 0 || !d_rows) return false;
            fnx_gdn_l2_norm_kernel << <rows, 128, 0, g_natS >> > (d_rows, rows, eps, scale_after);
            return cudaGetLastError() == cudaSuccess;
        }

        bool native_gdn_beta_gate(float* d_beta, int count) {
            if (!g_natS || count <= 0 || !d_beta) return false;
            fnx_gdn_beta_gate_kernel << <(count + 255) / 256, 256, 0, g_natS >> > (d_beta, count);
            return cudaGetLastError() == cudaSuccess;
        }

        bool native_gdn_gate(const float* d_alpha, const float* d_dt, const float* d_ssm_a,
            float* d_gate, int count) {
            if (!g_natS || count <= 0 || !d_alpha || !d_dt || !d_ssm_a || !d_gate) return false;
            fnx_gdn_gate_kernel << <(count + 255) / 256, 256, 0, g_natS >> > (
                d_alpha, d_dt, d_ssm_a, d_gate, count);
            return cudaGetLastError() == cudaSuccess;
        }

        bool native_gdn_out_norm(const float* d_input, const float* d_z, const float* d_gamma,
            float* d_output, int heads, float eps) {
            if (!g_natS || heads <= 0 || !d_input || !d_z || !d_gamma || !d_output) return false;
            fnx_gdn_out_norm_kernel << <heads, 128, 0, g_natS >> > (
                d_input, d_z, d_gamma, d_output, heads, eps);
            return cudaGetLastError() == cudaSuccess;
        }

        cudaStream_t native_stream() { return g_natS; }

        void native_gpu_busy_report(int passes) {
            if (!g_gb_ready || !gb_wanted()) { g_gb_n = 0; return; }
            const double sp = (double)(passes > 0 ? passes : 1);
            double ms = 0.0; int pairs = 0;
            for (int k = 0; k + 1 < g_gb_n; k += 2) {
                float e = 0.f;
                if (cudaEventElapsedTime(&e, g_gb[k], g_gb[k + 1]) == cudaSuccess) { ms += e; ++pairs; }
            }
            fprintf(stderr, "gemv GPU-busy/step: %.2f ms over %d launches (dropped %llu)\n",
                ms / sp, (int)((double)pairs / sp), (unsigned long long)g_gb_drop);
            g_gb_n = 0; g_gb_drop = 0;
        }

        // Must cover the LARGEST tensor we ever run: output.weight has 248320 rows.
        // Pre-sizing means nat_xy()/pin_xy() never reallocate, so captured graphs
        // (when enabled) are never invalidated mid-run.
        static const size_t NAT_PREALLOC = 262144;  // >= max cols 10240, max rows 248320

        // Measured 2026-11-22 on this box: per-GEMV graphs are ~9 ms/token SLOWER
        // than the direct path. One cudaStreamSynchronize per GEMV dominates, and the
        // graph adds two host memcpys through pinned staging that the direct path
        // doesn't pay. Default OFF; set FNX_CUDA_GRAPH=1 to re-run the A/B.
        // Graphs only pay off as a WHOLE-STEP capture (one sync per token), which
        // requires the HC norms / silu / combine / MoE to live on device.
        static bool graph_wanted() {
            static int v = -1;
            if (v < 0) {
                const char* e = getenv("FNX_CUDA_GRAPH");
                v = (e && e[0] == '1') ? 1 : 0;
            }
            return v != 0;
        }

        static void graphs_invalidate_all() {
            for (int i = 0; i < NATIVE_MAX_SLOTS; ++i) {
                if (g_nat[i].gexec) {
                    cudaGraphExecDestroy(g_nat[i].gexec);
                    g_nat[i].gexec = nullptr;
                }
                g_nat[i].g_rows = -1; g_nat[i].g_cols = -1; g_nat[i].g_kind = -1;
            }
        }

        static bool nat_xy(int64_t rows, int64_t cols);   // defined below; needed for pre-size
        static bool moe_tables_init();                   // defined below; needed for native_selftest
        static bool nat_init() {
            if (g_nat_tried) return g_nat_ok;
            g_nat_tried = true;
            int n = 0;
            if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return false;
            if (cudaSetDevice(0) != cudaSuccess) return false;
            if (cudaStreamCreate(&g_natS) != cudaSuccess) return false;
            // Pre-size once: max rows = 248320 (output.weight), max cols = 10240.
            // Both < NAT_PREALLOC, so nat_xy() never reallocates mid-run and an
            // in-flight async D2H out of g_natY can never be freed under it.
            if (!nat_xy(248320, 10240)) return false;
            g_nat_ok = true; return true;
        }
        bool native_available() { return nat_init(); }
        // Probes BOTH latched inits: nat_init (stream + nat_xy cudaMalloc) and
        // the MoE constant-table upload. Either failing is permanent for the
        // process, so the caller can abort instead of running 48 CPU layers.
        bool native_selftest() { return moe_tables_init(); }

        static int64_t g_pinned_calls = 0;
        static int64_t g_group_calls = 0;
        int64_t native_group_calls() { return g_group_calls; }
        // P11-D: superseded by the global cuda::g_gl_count (all launch sites).
        int64_t native_graph_builds() { return g_graph_builds; }
        int64_t native_direct_calls() { return g_direct_calls; }
        int64_t native_pinned_calls() { return g_pinned_calls; }

        // ---- stride helpers ----
        int64_t q6k_row_bytes(int64_t cols) {
            if (cols <= 0 || (cols % QK_K) != 0) return -1;
            return (cols / QK_K) * (int64_t)sizeof(block_q6_K);
        }
        int64_t bf16_row_bytes(int64_t cols) { return cols > 0 ? cols * 2 : -1; }
        int64_t q4k_row_bytes(int64_t cols) {
            if (cols <= 0 || (cols % QK_K) != 0) return -1;
            return (cols / QK_K) * (int64_t)sizeof(block_q4_K);
        }
        int64_t iq4xs_row_bytes(int64_t cols) {
            if (cols <= 0 || (cols % QK_K) != 0) return -1;
            return (cols / QK_K) * (int64_t)sizeof(block_iq4_xs);
        }
        int64_t q5k_row_bytes(int64_t cols) {
            if (cols <= 0 || (cols % QK_K) != 0) return -1;
            return (cols / QK_K) * (int64_t)sizeof(block_q5_k);
        }
        int64_t q8_0_row_bytes(int64_t cols) {
            if (cols <= 0 || (cols % QK8_0) != 0) return -1;
            return (cols / QK8_0) * (int64_t)sizeof(block_q8_0);
        }

        static bool nat_valid(int slot, int64_t rows, int64_t cols) {
            return nat_init() && slot >= 0 && slot < NATIVE_MAX_SLOTS
                && rows > 0 && cols > 0 && rows <= 0x7fffffff && cols <= 0x7fffffff;
        }

        static bool nat_kind_cols_ok(int kind, int64_t cols) {
            if (kind == 1) return true;                 // BF16: any cols
            if (kind == 5) return (cols % QK8_0) == 0;  // Q8_0
            if (kind == 6) return (cols % QK4_NL) == 0; // IQ4_NL dense
            return (cols % QK_K) == 0;                  // Q6_K / Q4_K / IQ4_XS / Q5_K
        }

        static bool nat_xy(int64_t rows, int64_t cols) {
            if ((size_t)cols > g_natXcap && g_ws_pinned) { ws_refused("nat X"); return false; }
            if ((size_t)cols > g_natXcap) {
                if (g_natX) { cudaFree(g_natX); g_natX = nullptr; g_natXcap = 0; }
                size_t n = (size_t)cols; if (n < NAT_PREALLOC) n = NAT_PREALLOC;
                if (cudaMalloc(&g_natX, n * 4) != cudaSuccess) return false;
                g_natXcap = n;
                graphs_invalidate_all();
            }
            if ((size_t)rows > g_natYcap && g_ws_pinned) { ws_refused("nat Y"); return false; }
            if ((size_t)rows > g_natYcap) {
                if (g_natY) { cudaFree(g_natY); g_natY = nullptr; g_natYcap = 0; }
                size_t n = (size_t)rows; if (n < NAT_PREALLOC) n = NAT_PREALLOC;
                if (cudaMalloc(&g_natY, n * 4) != cudaSuccess) return false;
                g_natYcap = n;
                graphs_invalidate_all();
            }
            return true;
        }

        static bool pin_xy(int64_t rows, int64_t cols) {
            if ((size_t)cols > g_pinXcap && g_ws_pinned) { ws_refused("pin X"); return false; }
            if ((size_t)cols > g_pinXcap) {
                if (g_pinX) { cudaFreeHost(g_pinX); g_pinX = nullptr; g_pinXcap = 0; }
                size_t n = (size_t)cols; if (n < NAT_PREALLOC) n = NAT_PREALLOC;
                if (cudaHostAlloc(&g_pinX, n * 4, cudaHostAllocDefault) != cudaSuccess) return false;
                g_pinXcap = n;
                graphs_invalidate_all();
            }
            if ((size_t)rows > g_pinYcap && g_ws_pinned) { ws_refused("pin Y"); return false; }
            if ((size_t)rows > g_pinYcap) {
                if (g_pinY) { cudaFreeHost(g_pinY); g_pinY = nullptr; g_pinYcap = 0; }
                size_t n = (size_t)rows; if (n < NAT_PREALLOC) n = NAT_PREALLOC;
                if (cudaHostAlloc(&g_pinY, n * 4, cudaHostAllocDefault) != cudaSuccess) return false;
                g_pinYcap = n;
                graphs_invalidate_all();
            }
            return true;
        }

        static bool nat_upload(int slot, const void* M, size_t need) {
            NatSlot& s = g_nat[slot];
            if (need > s.capM) {
                if (g_ws_pinned) { ws_refused("nat_upload dM"); return false; }
                if (s.dM) { cudaFree(s.dM); s.dM = nullptr; s.capM = 0; }
                cudaError_t e = cudaMalloc(&s.dM, need);
                if (e != cudaSuccess) {
                    static bool warned = false;
                    if (!warned) {
                        warned = true;
                        fprintf(stderr, "nat_upload: cudaMalloc(%zu MB) FAILED (%s) -- "
                            "further failures suppressed\n", need >> 20,
                            cudaGetErrorString(e));
                    }
                    cudaGetLastError();
                    return false;
                }
                s.capM = need;
            }
            if (cudaMemcpyAsync(s.dM, M, need, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) return false;
            return cudaStreamSynchronize(g_natS) == cudaSuccess;
        }

        // ---- upload entry points ----
        bool q6k_upload(int slot, const void* M, int64_t rows, int64_t cols) {
            const int64_t rb = q6k_row_bytes(cols);
            if (!nat_valid(slot, rows, cols) || rb < 0 || !M) return false;
            return nat_upload(slot, M, (size_t)rows * (size_t)rb);
        }
        bool bf16_upload(int slot, const void* M, int64_t rows, int64_t cols) {
            if (!nat_valid(slot, rows, cols) || !M) return false;
            return nat_upload(slot, M, (size_t)rows * (size_t)cols * 2);
        }
        bool q4k_upload(int slot, const void* M, int64_t rows, int64_t cols) {
            const int64_t rb = q4k_row_bytes(cols);
            if (!nat_valid(slot, rows, cols) || rb < 0 || !M) return false;
            return nat_upload(slot, M, (size_t)rows * (size_t)rb);
        }
        bool iq4xs_upload(int slot, const void* M, int64_t rows, int64_t cols) {
            const int64_t rb = iq4xs_row_bytes(cols);
            if (!nat_valid(slot, rows, cols) || rb < 0 || !M) return false;
            return nat_upload(slot, M, (size_t)rows * (size_t)rb);
        }
        bool q5k_upload(int slot, const void* M, int64_t rows, int64_t cols) {
            const int64_t rb = q5k_row_bytes(cols);
            if (!nat_valid(slot, rows, cols) || rb < 0 || !M) return false;
            return nat_upload(slot, M, (size_t)rows * (size_t)rb);
        }
        bool q8_0_upload(int slot, const void* M, int64_t rows, int64_t cols) {
            const int64_t rb = q8_0_row_bytes(cols);
            if (!nat_valid(slot, rows, cols) || rb < 0 || !M) return false;
            return nat_upload(slot, M, (size_t)rows * (size_t)rb);
        }

        // ================= T-column variants (P5b launch batching) =========
        // Each column's arithmetic is the ORIGINAL kernel's, verbatim: same
        // lane assignment, same block loop, same expression order, same
        // reduction tree. s_x is re-staged per column; the weight rows stay
        // L2-resident across the loop. BIT-EXACT, one launch instead of T.
        // Barriers are outside the row guard; `row` is warp-uniform so the
        // guard cannot diverge a warp (IQ4_NL reduces inside its loop).

        __global__ void gemv_q4k_T_kernel(const block_q4_K* __restrict__ M,
            const float* __restrict__ x, float* __restrict__ y,
            int rows, int cols, int T) {
            extern __shared__ float s_x[];
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            const int row = blockIdx.x * blockDim.y + threadIdx.y;
            const int lane = threadIdx.x;
            const int nb = cols / QK_K;
            for (int tc = 0; tc < T; ++tc) {
                const float* xt = x + (size_t)tc * cols;
                for (int i = tid; i < cols; i += nth) s_x[i] = xt[i];
                __syncthreads();
                if (row < rows) {
                    const block_q4_K* rp = M + (size_t)row * nb;
                    float acc = 0.0f;
                    for (int b = 0; b < nb; ++b) {
                        const block_q4_K* bk = rp + b;
                        const float d = __half2float(__ushort_as_half(bk->d));
                        const float dm = __half2float(__ushort_as_half(bk->dmin));
                        const uint8_t* q = bk->qs;
                        const uint8_t b0 = q[lane], b1 = q[lane + 32];
                        const uint8_t b2 = q[lane + 64], b3 = q[lane + 96];
                        const float* xb = s_x + b * QK_K;
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            int sc, m;
                            q4k_scale_min(k, bk->scales, sc, m);
                            const uint8_t bb = (k < 2) ? b0 : (k < 4) ? b1 : (k < 6) ? b2 : b3;
                            const int nib = (k & 1) ? (bb >> 4) : (bb & 0x0F);
                            const float scf = __int_as_float(0x4B400000 + sc) - 12582912.0f;
                            const float mf = __int_as_float(0x4B400000 + m) - 12582912.0f;
                            const float nf = __int_as_float(0x4B400000 + nib) - 12582912.0f;
                            const float w = (d * scf) * nf - (dm * mf);
                            acc += w * xb[k * 32 + lane];
                        }
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        acc += __shfl_down_sync(0xffffffffu, acc, off);
                    if (lane == 0) y[(size_t)tc * rows + row] = acc;
                }
                __syncthreads();
            }
        }

        __global__ void gemv_iq4xs_T_kernel(const block_iq4_xs* __restrict__ M,
            const float* __restrict__ x, float* __restrict__ y,
            int rows, int cols, int T) {
            extern __shared__ float s_x[];
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            const int row = blockIdx.x * blockDim.y + threadIdx.y;
            const int lane = threadIdx.x;
            const int nb = cols / QK_K;
            const int  j = lane & 15;
            const bool hi = (lane >= 16);
            for (int tc = 0; tc < T; ++tc) {
                const float* xt = x + (size_t)tc * cols;
                for (int i = tid; i < cols; i += nth) s_x[i] = xt[i];
                __syncthreads();
                if (row < rows) {
                    const block_iq4_xs* rp = M + (size_t)row * nb;
                    float acc = 0.0f;
                    for (int b = 0; b < nb; ++b) {
                        const block_iq4_xs* bx = rp + b;
                        const float d = __half2float(__ushort_as_half(bx->d));
                        const uint16_t sh = bx->scales_h;
                        const float* xb = s_x + b * QK_K;
#pragma unroll
                        for (int ib = 0; ib < 8; ++ib) {
                            const int lo = (bx->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F;
                            const int ls = lo | (((sh >> (2 * ib)) & 3) << 4);
                            const float dl = d * (float)(ls - 32);
                            const uint8_t q = bx->qs[16 * ib + j];
                            const int nib = hi ? (q >> 4) : (q & 0x0F);
                            const float w = dl * (float)c_iq4nl_values[nib];
                            acc += w * xb[32 * ib + lane];
                        }
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        acc += __shfl_down_sync(0xffffffffu, acc, off);
                    if (lane == 0) y[(size_t)tc * rows + row] = acc;
                }
                __syncthreads();
            }
        }

        __global__ void gemv_q5k_T_kernel(const block_q5_k* __restrict__ M,
            const float* __restrict__ x, float* __restrict__ y,
            int rows, int cols, int T) {
            extern __shared__ float s_x[];
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            const int row = blockIdx.x * blockDim.y + threadIdx.y;
            const int lane = threadIdx.x;
            const int nb = cols / QK_K;
            for (int tc = 0; tc < T; ++tc) {
                const float* xt = x + (size_t)tc * cols;
                for (int i = tid; i < cols; i += nth) s_x[i] = xt[i];
                __syncthreads();
                if (row < rows) {
                    const block_q5_k* rp = M + (size_t)row * nb;
                    float acc = 0.0f;
                    for (int b = 0; b < nb; ++b) {
                        const block_q5_k* bk = rp + b;
                        const float d = __half2float(__ushort_as_half(bk->d));
                        const float dm = __half2float(__ushort_as_half(bk->dmin));
                        const float* xb = s_x + b * QK_K;
                        for (int g = 0; g < 4; ++g) {
                            int sc0, m0, sc1, m1;
                            q4k_scale_min(2 * g, bk->scales, sc0, m0);
                            q4k_scale_min(2 * g + 1, bk->scales, sc1, m1);
                            const float d1 = d * (__int_as_float(0x4B400000 + sc0) - 12582912.0f);
                            const float m1f = dm * (__int_as_float(0x4B400000 + m0) - 12582912.0f);
                            const float d2 = d * (__int_as_float(0x4B400000 + sc1) - 12582912.0f);
                            const float m2f = dm * (__int_as_float(0x4B400000 + m1) - 12582912.0f);
                            const int ql_base = 32 * g;
                            const int ebase = 64 * g;
                            {
                                const int l = lane;
                                const uint8_t ql_byte = bk->qs[ql_base + l];
                                const int lo4 = ql_byte & 0x0F;
                                const int hi_bit = (bk->qh[l] >> (2 * g)) & 1;
                                const int q5 = lo4 + hi_bit * 16;
                                acc += (d1 * (__int_as_float(0x4B400000 + q5) - 12582912.0f) - m1f) * xb[ebase + l];
                            }
                            {
                                const int l = lane;
                                const uint8_t ql_byte = bk->qs[ql_base + l];
                                const int hi4 = ql_byte >> 4;
                                const int hi_bit = (bk->qh[l] >> (2 * g + 1)) & 1;
                                const int q5 = hi4 + hi_bit * 16;
                                acc += (d2 * (__int_as_float(0x4B400000 + q5) - 12582912.0f) - m2f) * xb[ebase + 32 + l];
                            }
                        }
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        acc += __shfl_down_sync(0xffffffffu, acc, off);
                    if (lane == 0) y[(size_t)tc * rows + row] = acc;
                }
                __syncthreads();
            }
        }

        // P10d/P6d: TRUE multi-column Q5_K. gemv_q5k_T_kernel is a T-loop: it
        // re-stages s_x, re-reads AND RE-UNPACKS the weights per column. Q5_K's
        // unpack is ~15-20 ops/element (q4k_scale_min x2, four exponent tricks,
        // nibble+high-bit extract) versus Q8_0's 2, and four of its six shapes
        // are 10.8-21.6 MB -- over the 4 MB L2. Both costs are shared here.
        // Per column the expression is (d*sf*q - dm*mf) * x in the same order,
        // g ascending with low half before high, and the 5-step shuffle tree is
        // unchanged => BIT-IDENTICAL. ql/qh are loaded once per group instead of
        // twice; same bytes, same values.
        // P10d.2: R rows per warp share each x load (see gemv_q6k_T_kernel).
        // Per-row (b,g) sequence and both half-block order unchanged => bit-identical.
        // GATE: gemv_mcR_selftest.
        template<int T, int R>
        __global__ void gemv_q5k_MC_kernel(const block_q5_k* __restrict__ M,
            const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
            const int row0 = blockIdx.x * (blockDim.y * R) + threadIdx.y * R;
            const int lane = threadIdx.x;
            const int nb = cols / QK_K;
            const block_q5_k* rp[R];
            bool act[R];
            float acc[R][T];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                act[r] = (row0 + r < rows);
                rp[r] = M + (size_t)(act[r] ? row0 + r : rows - 1) * nb;
#pragma unroll
                for (int t = 0; t < T; ++t) acc[r][t] = 0.0f;
            }
            for (int b = 0; b < nb; ++b) {
                const block_q5_k* bk[R];
                float d[R], dm[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    bk[r] = rp[r] + b;
                    d[r] = __half2float(__ushort_as_half(bk[r]->d));
                    dm[r] = __half2float(__ushort_as_half(bk[r]->dmin));
                }
                const int xb0 = b * QK_K;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int ql_base = 32 * g, ebase = 64 * g;
                    uint8_t qlb[R], qhb[R];
                    float d1[R], m1f[R], d2[R], m2f[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int sc0, m0, sc1, m1;
                        q4k_scale_min(2 * g, bk[r]->scales, sc0, m0);
                        q4k_scale_min(2 * g + 1, bk[r]->scales, sc1, m1);
                        d1[r] = d[r] * (__int_as_float(0x4B400000 + sc0) - 12582912.0f);
                        m1f[r] = dm[r] * (__int_as_float(0x4B400000 + m0) - 12582912.0f);
                        d2[r] = d[r] * (__int_as_float(0x4B400000 + sc1) - 12582912.0f);
                        m2f[r] = dm[r] * (__int_as_float(0x4B400000 + m1) - 12582912.0f);
                        qlb[r] = bk[r]->qs[ql_base + lane];
                        qhb[r] = bk[r]->qh[lane];
                    }
                    {
                        const int xi = xb0 + ebase + lane;
                        float xv[T];
#pragma unroll
                        for (int t = 0; t < T; ++t) xv[t] = x[(size_t)t * cols + xi];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const int q5 = (qlb[r] & 0x0F) + ((qhb[r] >> (2 * g)) & 1) * 16;
                            const float w = d1[r] * (__int_as_float(0x4B400000 + q5) - 12582912.0f) - m1f[r];
#pragma unroll
                            for (int t = 0; t < T; ++t) acc[r][t] += w * xv[t];
                        }
                    }
                    {
                        const int xi = xb0 + ebase + 32 + lane;
                        float xv[T];
#pragma unroll
                        for (int t = 0; t < T; ++t) xv[t] = x[(size_t)t * cols + xi];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const int q5 = (qlb[r] >> 4) + ((qhb[r] >> (2 * g + 1)) & 1) * 16;
                            const float w = d2[r] * (__int_as_float(0x4B400000 + q5) - 12582912.0f) - m2f[r];
#pragma unroll
                            for (int t = 0; t < T; ++t) acc[r][t] += w * xv[t];
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (!act[r]) continue;
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    float a = acc[r][t];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        a += __shfl_down_sync(0xffffffffu, a, off);
                    if (lane == 0) y[(size_t)t * rows + row0 + r] = a;
                }
            }
        }

        __global__ void gemv_q8_0_T_kernel(const block_q8_0* __restrict__ M,
            const float* __restrict__ x, float* __restrict__ y,
            int rows, int cols, int T) {
            extern __shared__ float s_x[];
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            const int row = blockIdx.x * blockDim.y + threadIdx.y;
            const int lane = threadIdx.x;
            const int nb = cols / QK8_0;
            for (int tc = 0; tc < T; ++tc) {
                const float* xt = x + (size_t)tc * cols;
                for (int i = tid; i < cols; i += nth) s_x[i] = xt[i];
                __syncthreads();
                if (row < rows) {
                    const block_q8_0* rp = M + (size_t)row * nb;
                    float acc = 0.0f;
                    for (int b = 0; b < nb; ++b) {
                        const block_q8_0* bk = rp + b;
                        const float d = __half2float(__ushort_as_half(bk->d));
                        const int eidx = b * QK8_0 + lane;
                        acc += (d * (float)bk->qs[lane]) * s_x[eidx];
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        acc += __shfl_down_sync(0xffffffffu, acc, off);
                    if (lane == 0) y[(size_t)tc * rows + row] = acc;
                }
                __syncthreads();
            }
        }

        // P10d/P6d: TRUE multi-column Q8_0. The existing gemv_q8_0_T_kernel is a
        // T-LOOP -- it re-stages s_x and re-reads the weights for every column.
        // This shares ONE weight load across T columns, the gemv_q6k_T_kernel
        // pattern. Per column the expression is (d * q) * x in the same order
        // and the 5-step shuffle tree is unchanged => BIT-IDENTICAL.
        // x from global: s_x[i] was a verbatim copy of x[i], so the values match
        // and smem drops to 0. No barriers, so the early return is safe (it is
        // also warp-uniform: every lane of a warp shares row).
        // P10d.2: R rows per warp share each x load (see gemv_q6k_T_kernel).
        // Per-row (b) sequence unchanged => bit-identical. GATE: gemv_mcR_selftest.
        template<int T, int R>
        __global__ void gemv_q8_0_MC_kernel(const block_q8_0* __restrict__ M,
            const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
            const int row0 = blockIdx.x * (blockDim.y * R) + threadIdx.y * R;
            const int lane = threadIdx.x;
            const int nb = cols / QK8_0;
            const block_q8_0* rp[R];
            bool act[R];
            float acc[R][T];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                act[r] = (row0 + r < rows);
                rp[r] = M + (size_t)(act[r] ? row0 + r : rows - 1) * nb;
#pragma unroll
                for (int t = 0; t < T; ++t) acc[r][t] = 0.0f;
            }
            for (int b = 0; b < nb; ++b) {
                const block_q8_0* bk[R];
                float w[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    bk[r] = rp[r] + b;
                    w[r] = __half2float(__ushort_as_half(bk[r]->d)) * (float)bk[r]->qs[lane];
                }
                const int eidx = b * QK8_0 + lane;
                float xv[T];
#pragma unroll
                for (int t = 0; t < T; ++t) xv[t] = x[(size_t)t * cols + eidx];
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int t = 0; t < T; ++t) acc[r][t] += w[r] * xv[t];
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (!act[r]) continue;
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    float a = acc[r][t];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        a += __shfl_down_sync(0xffffffffu, a, off);
                    if (lane == 0) y[(size_t)t * rows + row0 + r] = a;
                }
            }
        }

        // IQ4_NL: the reduction is PER BLOCK inside the loop, not once at the
        // end. Preserved verbatim. `row` is warp-uniform so all 32 lanes enter
        // the guard together and the in-loop shuffle is well-defined.
        __global__ void gemv_iq4_nl_T_kernel(const block_iq4_nl* __restrict__ M,
            const float* __restrict__ x, float* __restrict__ y,
            int rows, int cols, int T) {
            extern __shared__ float s_x[];
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            const int row = blockIdx.x * blockDim.y + threadIdx.y;
            const int lane = threadIdx.x;
            const int nb = cols / QK4_NL;
            const int  j = lane & 15;
            const bool hi = (lane >= 16);
            for (int tc = 0; tc < T; ++tc) {
                const float* xt = x + (size_t)tc * cols;
                for (int i = tid; i < cols; i += nth) s_x[i] = xt[i];
                __syncthreads();
                if (row < rows) {
                    const block_iq4_nl* rp = M + (size_t)row * nb;
                    float acc = 0.0f;
                    for (int b = 0; b < nb; ++b) {
                        const block_iq4_nl* blk = rp + b;
                        const float d = __half2float(__ushort_as_half(blk->d));
                        const uint8_t q = blk->qs[j];
                        const int nib = hi ? (q >> 4) : (q & 0x0F);
                        float t = (float)c_iq4nl_values[nib] * s_x[b * QK4_NL + lane];
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1)
                            t += __shfl_down_sync(0xffffffffu, t, off);
                        if (lane == 0) acc += d * t;
                    }
                    if (lane == 0) y[(size_t)tc * rows + row] = acc;
                }
                __syncthreads();
            }
        }

        // ---- one place that launches the right kernel (used by BOTH paths) ----
        // Weight bytes per row for every kind, for the bandwidth census lines.
        static int64_t row_bytes_kind(int kind, int64_t cols) {
            switch (kind) {
            case 0:  return q6k_row_bytes(cols);
            case 1:  return bf16_row_bytes(cols);
            case 2:  return q4k_row_bytes(cols);
            case 3:  return iq4xs_row_bytes(cols);
            case 4:  return q5k_row_bytes(cols);
            case 5:  return q8_0_row_bytes(cols);
            case 6:  return iq4nl_row_bytes(cols);
            default: return 0;
            }
        }
        // "[x% of peak]" suffix on every bandwidth line.
        // P11-Q.4: when FNX_GEMV_PEAK_GBS is NOT set, probe the theoretical
        // peak at runtime (TinyInfer gpu_info recipe): 2 x memclk x buswidth
        // (DDR). cudaDeviceProp reports memoryClockRate in kHz and busWidth in
            // bits, so GB/s = kHz * 2 * bits / 8 / 1e9 = kHz * bits / 4000000.
            // On the 3070 Ti that is 9501000 * 256 / 4e6 = 608.1 GB/s, which
            // matches the hand-measured number the previous comment demanded.
        // hand-measured number the previous comment demanded be typed into the
        // environment. If the driver reports 0 (some WDDM stacks), fall back
        // to no suffix instead of a wrong denominator. An explicit
        // FNX_GEMV_PEAK_GBS always wins (measured numbers > theoretical).
        static double peak_gbs_probe() {
            static double pk = -1.0;
            if (pk >= 0.0) return pk;
            const char* e = getenv("FNX_GEMV_PEAK_GBS");
            if (e && *e) { pk = atof(e); return pk; }
            // CUDA 13 removed memoryClockRate/busWidth from cudaDeviceProp;
            // cudaDeviceGetAttribute is the supported probe.
            int dev = 0, memclk_khz = 0, bus_bits = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&memclk_khz, cudaDevAttrMemoryClockRate, dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev) == cudaSuccess &&
                memclk_khz > 0 && bus_bits > 0) {
                // GB/s = kHz (x1e3) * 2 (DDR) * bits/8 (B) / 1e9 = kHz*bits/4e6
                pk = (double)memclk_khz * (double)bus_bits / 4000000.0;
                fprintf(stderr, "gemv peak: probed %.1f GB/s (memclk %d kHz x bus %d bit, DDR x2); "
                    "override with FNX_GEMV_PEAK_GBS for a measured number\n",
                    pk, memclk_khz, bus_bits);
            } else {
                pk = 0.0;
                cudaGetLastError();
            }
            return pk;
        }
        static void peak_gbs_tail(double gbs, char* out, size_t n) {
            const double pk = peak_gbs_probe();
            out[0] = 0;
            if (pk > 0.0 && gbs > 0.0)
                snprintf(out, n, "  [%.1f%% of peak]", 100.0 * gbs / pk);
        }
        static void launch_kind(int kind, const void* dM, const float* dX, float* dY,
            int rows, int cols, cudaStream_t st) {
            const int wpb = 8;
            dim3 blk(32, wpb), grd((unsigned)((rows + wpb - 1) / wpb));
            const size_t smem = (size_t)cols * 4;
            switch (kind) {
            case 0:
                gemv_q6k_kernel << <grd, blk, smem, st >> > (
                    (const block_q6_K*)dM, dX, dY, rows, cols); break;
            case 1:
                gemv_bf16_kernel << <grd, blk, smem, st >> > (
                    (const uint16_t*)dM, dX, dY, rows, cols); break;
            case 2:
                gemv_q4k_kernel << <grd, blk, smem, st >> > (
                    (const block_q4_K*)dM, dX, dY, rows, cols); break;
            case 3:
                gemv_iq4xs_kernel << <grd, blk, smem, st >> > (
                    (const block_iq4_xs*)dM, dX, dY, rows, cols); break;
            case 4:
                gemv_q5k_kernel << <grd, blk, smem, st >> > (
                    (const block_q5_k*)dM, dX, dY, rows, cols); break;
            case 5:
                gemv_q8_0_kernel << <grd, blk, smem, st >> > (
                    (const block_q8_0*)dM, dX, dY, rows, cols); break;
            case 6:
                gemv_iq4_nl_kernel << <grd, blk, smem, st >> > (
                    (const block_iq4_nl*)dM, dX, dY, rows, cols); break;
            default: break;
            }
        }

        // R-aware launch. Kinds other than 0 (Q6_K) and 1 (BF16) ignore R and
        // take the original single-row kernel.
        static void launch_kind_r(int kind, const void* dM, const float* dX, float* dY,
            int rows, int cols, int R, cudaStream_t st) {
            if (R <= 1 || (kind != 0 && kind != 1 && kind != 5)) {
                launch_kind(kind, dM, dX, dY, rows, cols, st);
                return;
            }
            const int wpb = 8;
            const int per = wpb * R;
            dim3 blk(32, wpb), grd((unsigned)((rows + per - 1) / per));
            const size_t smem = (size_t)cols * 4;
            if (kind == 0) {
                if (R == 2) gemv_q6k_R_kernel<2> << <grd, blk, smem, st >> > (
                    (const block_q6_K*)dM, dX, dY, rows, cols);
                else        gemv_q6k_R_kernel<4> << <grd, blk, smem, st >> > (
                    (const block_q6_K*)dM, dX, dY, rows, cols);
            }
            else if (kind == 5) {
                if (R == 2) gemv_q8_0_R_kernel<2> << <grd, blk, smem, st >> > (
                    (const block_q8_0*)dM, dX, dY, rows, cols);
                else        gemv_q8_0_R_kernel<4> << <grd, blk, smem, st >> > (
                    (const block_q8_0*)dM, dX, dY, rows, cols);
            }
            else {
                if (R == 2) gemv_bf16_R_kernel<2> << <grd, blk, smem, st >> > (
                    (const uint16_t*)dM, dX, dY, rows, cols);
                else        gemv_bf16_R_kernel<4> << <grd, blk, smem, st >> > (
                    (const uint16_t*)dM, dX, dY, rows, cols);
            }
        }


        // Autotune scratch. MUST NOT be g_natY: in the group path, member i's
        // autotune would overwrite member 0..i-1's already-computed output.
        // That produced max_abs 2.32 / cos 0.9748 on the logits (2026-11-24).
        // Two halves: A for timing, B for the bit-exactness cross-check.
        static float* g_tuneY = nullptr;
        static bool tune_buf() {
            if (g_tuneY) return true;
            return cudaMalloc(&g_tuneY, 2 * NAT_PREALLOC * 4) == cudaSuccess;
        }

        // ---- Pre-created CUDA event pool ------------------------------------
        // cudaEventCreate is a DRIVER ALLOCATION. After the 44 GiB arena pin it
        // fails, and the R-table report path did not clear the error --
        // cudaGetLastError() is STICKY, so every later copy/launch reported
        // "out of memory". MEASURED: all R-table rates 0.0 GB/s, then 48
        // spurious "moe grp: copy G/U/D err=out of memory".
        // Created once in reserve_workspaces; never destroyed mid-run.
        static cudaEvent_t g_ev[8] = {};
        static int         g_evn = 0;
        static bool ev_pool_init(int n) {
            if (n > 8) n = 8;
            while (g_evn < n) {
                if (cudaEventCreate(&g_ev[g_evn]) != cudaSuccess) { cudaGetLastError(); return false; }
                ++g_evn;
            }
            return true;
        }
        // h2d_bandwidth's destination -- also a post-pin cudaMalloc otherwise.
        static void* g_probeD = nullptr;
        static size_t g_probeDc = 0;
        static bool probe_buf(size_t bytes) {
            if (g_probeDc >= bytes) return true;
            if (g_ws_pinned) { ws_refused("probe_buf"); return false; }
            if (g_probeD) { cudaFree(g_probeD); g_probeD = nullptr; g_probeDc = 0; }
            if (cudaMalloc(&g_probeD, bytes) != cudaSuccess) { cudaGetLastError(); return false; }
            g_probeDc = bytes;
            return true;
        }

        // cudaGetLastError both reports and CLEARS the latched error, so calling
        // this after registration also gives the engine a clean error state.
        const char* last_error_string() {
            return cudaGetErrorString(cudaGetLastError());
        }

        // The arena's registered range. A cudaMemcpyAsync whose host source
        // STRADDLES its edge is rejected with "invalid argument" (Strata's F13:
        // "a copy that STARTS in a registered page and runs past the registration
        // is rejected by CUDA"). MEASURED: L43 e=256 off=160563200 bytes=627200,
        // registered 43172 MB of a 47962 MB span. Fully-registered is fast,
        // fully-unregistered is a legal pageable copy -- only the crossing fails.
        // P6e staging census: bytes and experts copied into the grouped G/U/D
        // buffers. Answers whether prefill MoE `rest` is transfer-bound or
        // WMMA-bound -- they need opposite fixes and we have never measured it.
        static std::atomic<uint64_t> g_grp_bytes{ 0 };
        static std::atomic<uint64_t> g_grp_experts{ 0 };
        uint64_t moe_grp_bytes() { return g_grp_bytes.load(); }
        uint64_t moe_grp_experts() { return g_grp_experts.load(); }
        // P10d DIAGNOSTIC: the grouped driver does ALL T>1 MoE work and was
        // entirely untimed. MEASURED 16-12 at T=512: moe A=B=reduce=0,
        // rest=2516.1 ms, plan 13.6 + submit 0 + wait 0 + shexp 179.6, so
        // 2322.9 ms sat outside every timer. P_MOE_SUBMIT/WAIT read zero
        // because their SubNs are inside the `if (false)` block disabled 12-04.
        //
        // HOST submission times. Every call in the driver is async on g_natS
        // from the PINNED arena, so GPU execution accumulates in G_SYNC. That
        // split answers submission-bound vs GPU-bound; host clocks alone cannot
        // separate the individual GPU stages. g_grp_bytes gives copy volume.
        //
        // Declared HERE, beside g_grp_bytes, NOT at the driver 4300 lines below:
        // moe_grp_reset must see this array. Same reason the P4d async-group
        // state is declared at the top of the file.
        // G_REDUCE split: it measured 1887.8 ms of a 2508.6 ms MoE phase while
        // SYNC was only 18.3, and copy submission ran at 67.7 GB/s against a
        // 25.55 GB/s link -- so the copies QUEUE and something later blocks.
        // These four separate "the host blocked here" from "this step costs".
        // rdA is the pageable Act H2D (5.24 MB/layer); rdH is pinned.
        enum GrpStage {
            G_GATHER = 0, G_COPY, G_BCOPY, G_GEMM_GU,
            G_SWIGLU, G_GEMM_DN,
            G_RD_A, G_RD_MAP, G_RD_KERN, G_RD_D2H, G_RD_PIN,
            G_SYNC, G_COUNT
        };
        // rdA measured 1886.4 ms of a 1888 ms reduce, moving 251.66 MB/chunk
        // = 133 MB/s -- 20-45x below pageable H2D rate. So it is either the
        // pageable source blocking, or the first submission after ~1000 queued
        // ops blocking on a full command buffer. This flag separates them:
        // stage through the ALREADY-PINNED g_rdH so the H2D source is pinned.
        // FNX_RD_PIN_SRC=0 restores the exact old call.
        static bool rd_pin_src() {
            static int v = -1;
            if (v < 0) { const char* e = getenv("FNX_RD_PIN_SRC"); v = (e && e[0] == '0') ? 0 : 1; }
            return v != 0;
        }
        static std::atomic<int64_t> g_grp_ns[G_COUNT] = {};
        struct GrpNs {
            int i; std::chrono::steady_clock::time_point t0;
            explicit GrpNs(int k) : i(k), t0(std::chrono::steady_clock::now()) {}
            ~GrpNs() {
                g_grp_ns[i].fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t0).count());
            }
        };
        double moe_grp_ms(int i) {
            return (i >= 0 && i < G_COUNT) ? (double)g_grp_ns[i].load() / 1e6 : 0.0;
        }

        // GPU-side split of the driver wall. Everything is on ONE stream, so
        // copies and GEMMs cannot overlap -- that is a code fact. The unknown is
        // min(copy, gemm), which is what perfect overlap would save. Host clocks
        // cannot see it: with a pinned source all GPU time lands in the sync.
        // 3 events per group (copy start, copy end / gemm start, gemm end),
        // n_experts <= 512 -> <= 32 groups -> 97 events. Read AFTER the existing
        // sync, so no added serialisation. FNX_GRP_EVENTS=1 to enable.
        static bool grp_ev_wanted() {
            static int v = -1;
            if (v < 0) { const char* e = getenv("FNX_GRP_EVENTS"); v = (e && e[0] == '1') ? 1 : 0; }
            return v != 0;
        }
        static cudaEvent_t g_gev[160];
        static bool g_gev_ready = false;
        static int g_gev_n = 0;
        static double g_gev_copy = 0.0, g_gev_gemm = 0.0;
        // W2 covers ONLY ty22 (IQ2_S gate/up) and ty20 (IQ4_NL down). Split the
        // gemm time by type so the port's ceiling is measured, not projected.
        // 4 marks/group: copy start, copy end, gu+swiglu end, dn end.
        static int g_gev_gu[40], g_gev_dn[40];
        static double g_gev_gu_el = 0.0, g_gev_gu_ot = 0.0;
        static double g_gev_dn_el = 0.0, g_gev_dn_ot = 0.0;
        // Per-LAYER: only the event index. The accumulators are per-STEP and
        // are cleared in moe_grp_reset -- resetting them here wiped them 48
        // times per chunk and reported the LAST LAYER only. MEASURED: copy 60.6
        // + gemm 23.7 = 84.3 ms against a 2424.8 ms driver wall, and gemm
        // implied 102 TFLOP/s on a 43 TFLOP/s card.
        static void grp_ev_begin() {
            g_gev_n = 0;
            if (!g_gev_ready) {
                for (int i = 0; i < 160; ++i)
                    if (cudaEventCreate(&g_gev[i]) != cudaSuccess) { cudaGetLastError(); return; }
                g_gev_ready = true;
            }
        }
        static void grp_ev_mark() {
            if (g_gev_ready && grp_ev_wanted() && g_gev_n < 160)
                cudaEventRecord(g_gev[g_gev_n++], g_natS);
        }
        static void grp_ev_types(int gu, int dn) {
            const int g = g_gev_n / 4;
            if (g < 40) { g_gev_gu[g] = gu; g_gev_dn[g] = dn; }
        }
        static void grp_ev_collect() {
            if (!g_gev_ready || !grp_ev_wanted()) return;
            for (int k = 0; k + 3 < g_gev_n; k += 4) {
                const int g = k / 4;
                float a = 0.f, b = 0.f, c = 0.f;
                if (cudaEventElapsedTime(&a, g_gev[k], g_gev[k + 1]) == cudaSuccess) g_gev_copy += a;
                if (cudaEventElapsedTime(&b, g_gev[k + 1], g_gev[k + 2]) == cudaSuccess) {
                    g_gev_gemm += b;
                    if (g_gev_gu[g] == 22) g_gev_gu_el += b; else g_gev_gu_ot += b;
                }
                if (cudaEventElapsedTime(&c, g_gev[k + 2], g_gev[k + 3]) == cudaSuccess) {
                    g_gev_gemm += c;
                    if (g_gev_dn[g] == 20) g_gev_dn_el += c; else g_gev_dn_ot += c;
                }
            }
            g_gev_n = 0;
        }
        double moe_grp_w2_elig_ms() { return g_gev_gu_el + g_gev_dn_el; }
        double moe_grp_w2_other_ms() { return g_gev_gu_ot + g_gev_dn_ot; }
        double moe_grp_gpu_copy_ms() { return g_gev_copy; }
        double moe_grp_gpu_gemm_ms() { return g_gev_gemm; }

        void moe_grp_reset() {
            g_grp_bytes.store(0); g_grp_experts.store(0);
            for (int i = 0; i < G_COUNT; ++i) g_grp_ns[i].store(0);
            g_gev_copy = 0.0; g_gev_gemm = 0.0;
            g_gev_gu_el = g_gev_gu_ot = g_gev_dn_el = g_gev_dn_ot = 0.0;
        }

        static const uint8_t* g_pin_lo = nullptr;
        static size_t         g_pin_n = 0;
        static int            g_pin_objs = 1;
        // MONOLITHIC ONLY. copy_host_split treats [base, base+bytes) as ONE
        // registered object. Each cudaHostRegister is a SEPARATE driver memobj,
        // and a copy spanning two is rejected with "invalid argument" even when
        // the addresses are contiguous (correction #16 / Strata F13). MEASURED
        // with 46 x 980 MiB slices: 13 layers fell back to CPU, cache 26 experts,
        // self-check 1e30. If slicing is re-enabled this must become a per-slice
        // boundary table, not one outer range.
        void get_pinned_limit(const void** base, size_t* bytes) {
            *base = g_pin_lo; *bytes = g_pin_n;
        }
        void set_pinned_limit(const void* base, size_t bytes, int objects) {
            g_pin_lo = (const uint8_t*)base; g_pin_n = bytes; g_pin_objs = objects;
            if (objects > 1)
                fprintf(stderr, "cuda: WARNING pinned range is %d separate memobjs; "
                    "copy_host_split assumes ONE -- copies crossing a slice "
                    "boundary will be rejected\n", objects);
        }
        // Split at the edge so neither half straddles. Keeps the expert on the
        // GPU -- no CPU fallback.
        static cudaError_t copy_host_split(void* dst, const uint8_t* src, size_t n,
            cudaStream_t s) {
            if (!g_pin_lo || !g_pin_n)
                return cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, s);
            const uintptr_t lo = (uintptr_t)g_pin_lo, hi = lo + g_pin_n;
            const uintptr_t a = (uintptr_t)src, b = a + n;
            if (b <= lo || a >= hi || (a >= lo && b <= hi))
                return cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, s);
            const size_t k = (a < lo) ? (size_t)(lo - a) : (size_t)(hi - a);
            const cudaError_t e1 = cudaMemcpyAsync(dst, src, k, cudaMemcpyHostToDevice, s);
            if (e1 != cudaSuccess) return e1;
            return cudaMemcpyAsync((uint8_t*)dst + k, src + k, n - k,
                cudaMemcpyHostToDevice, s);
        }

        // Non-mutating state probe: cudaPeekAtLastError does NOT clear, so the
        // true error state survives the observation. Prints free/total VRAM so
        // "out of memory" can be read against the actual budget.
        void probe_state(const char* tag) {
            // Off by default: these observe the paths we are timing, and
            // cudaMemGetInfo is not free. FNX_CUDA_PROBE=1 re-enables every
            // call site at once.
            static const bool on = [] {
                const char* e = getenv("FNX_CUDA_PROBE");
                return e && *e && *e != '0';
                }();
            if (!on) return;
            const cudaError_t e = cudaPeekAtLastError();
            size_t f = 0, t = 0;
            const cudaError_t me = cudaMemGetInfo(&f, &t);
            fprintf(stderr, "cuda probe [%s]: err=%s free=%zu MB total=%zu MB (meminfo=%s)\n",
                tag ? tag : "?", cudaGetErrorString(e),
                (size_t)(f >> 20), (size_t)(t >> 20), cudaGetErrorString(me));
            // A FAILED cudaMemGetInfo LATCHES its error. Leaving it set makes
            // every later CUDA call report OOM -- MEASURED: DXGI LOCAL flat at
            // 6.53 GiB and SHARED flat at 45.00 GiB across the whole 50 GB
            // write, i.e. no exhaustion at all, yet everything after the first
            // failing probe reported "out of memory". Observe, then clear.
            (void)cudaGetLastError();
        }

        // ================= P4a: R table, measured once and persisted =================
        // The plan requires the R decision to be DETERMINISTIC ACROSS RUNS.
        // Strata's Ada table flipped 10-14 of 20 entries between runs of the same
        // card because it re-measured every launch with a wall-clock trial. Here:
        //   * interleaved rounds with rotated candidate order (cancels clock drift)
        //   * MEDIAN of 5 rounds, not best-of (best-of rewards a lucky round)
        //   * >=3% over R=1 to switch (unchanged rule)
        //   * bit-exact verification of every R>1, measured OR loaded
        //   * winner written to disk keyed by device identity + table version
        //
        // FNX_GEMV_R=1|2|4        forces R, bypasses the table (bit-exactness A/B)
        // FNX_GEMV_R_RETUNE=1     ignores the loaded table and re-measures
        // FNX_GEMV_R_TABLE=<path> overrides the table file location
        //
        // GB/s printed is WEIGHT bytes only (rows * row_bytes) per launch. x and y
        // traffic is excluded; for the big matrices it is a small fraction. This
        // card's peak is ~608 GB/s, so the plan's "big shapes >=400 GB/s" gate is
        // read directly off this column.
        static const char* R_TABLE_VERSION = "p4b-v1";

        typedef std::tuple<int, int64_t, int64_t> RKey;
        static std::map<RKey, int> g_r_table;
        static bool g_r_table_loaded = false;
        static bool g_r_table_writable = false;

        static std::string r_table_path() {
            const char* e = getenv("FNX_GEMV_R_TABLE");
            return (e && *e) ? std::string(e) : std::string("fnx_gemv_r_table.txt");
        }

        // Device identity. Clocks are deliberately EXCLUDED: PBO2 + Curve
        // Optimizer move them continuously and would invalidate the table on
        // every boot. Name + compute capability + SM count identifies the card.
        static std::string r_device_sig() {
            static std::string sig;
            if (!sig.empty()) return sig;
            cudaDeviceProp p{};
            int dev = 0;
            cudaGetDevice(&dev);
            if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
                char buf[512];
                snprintf(buf, sizeof buf, "%s|sm_%d%d|SM%d",
                    p.name, p.major, p.minor, p.multiProcessorCount);
                sig = buf;
            }
            else {
                cudaGetLastError();
                sig = "unknown";
            }
            return sig;
        }

        static void r_table_load() {
            if (g_r_table_loaded) return;
            g_r_table_loaded = true;
            const char* rt = getenv("FNX_GEMV_R_RETUNE");
            const bool retune = (rt && rt[0] == '1');
            const std::string path = r_table_path();
            const std::string want = std::string(R_TABLE_VERSION) + "|" + r_device_sig();
            if (!retune) {
                FILE* f = fopen(path.c_str(), "r");
                if (f) {
                    char line[512];
                    if (fgets(line, sizeof line, f)) {
                        std::string hdr(line);
                        while (!hdr.empty() && (hdr.back() == '\n' || hdr.back() == '\r'))
                            hdr.pop_back();
                        if (hdr == want) {
                            int k = 0, R = 0; long long r = 0, c = 0;
                            while (fscanf(f, "%d %lld %lld %d", &k, &r, &c, &R) == 4) {
                                if (R == 1 || R == 2 || R == 4)
                                    g_r_table[RKey(k, (int64_t)r, (int64_t)c)] = R;
                            }
                            g_r_table_writable = true;
                            fprintf(stderr, "gemv R table: loaded %zu entries from %s\n",
                                g_r_table.size(), path.c_str());
                        }
                    }
                    fclose(f);
                }
            }
            if (!g_r_table_writable) {
                FILE* f = fopen(path.c_str(), "w");
                if (f) {
                    fprintf(f, "%s\n", want.c_str());
                    fclose(f);
                    g_r_table_writable = true;
                    fprintf(stderr, "gemv R table: new %s (%s)\n", path.c_str(), want.c_str());
                }
                else {
                    fprintf(stderr, "gemv R table: cannot write %s -> in-process only\n",
                        path.c_str());
                }
            }
        }

        static void r_table_store(int kind, int64_t rows, int64_t cols, int R) {
            g_r_table[RKey(kind, rows, cols)] = R;
            if (!g_r_table_writable) return;
            FILE* f = fopen(r_table_path().c_str(), "a");
            if (!f) return;
            fprintf(f, "%d %lld %lld %d\n", kind, (long long)rows, (long long)cols, R);
            fclose(f);
        }

        // g_natX is cudaMalloc'd and NEVER initialised. On the first autotune it
        // can hold NaN bit patterns; NaN != NaN then fabricated a mismatch
        // ("NOT bit-exact at row 0 (nan vs nan) -> R=1"). Seed a deterministic
        // finite x before timing or verifying so the comparison is meaningful.
        // Safe: every caller resolves R BEFORE uploading the real x.
        static void r_seed_x(int64_t cols) {
            std::vector<float> h((size_t)cols);
            for (int64_t i = 0; i < cols; ++i)
                h[(size_t)i] = (float)((i % 97) - 48) * 0.01f;
            cudaMemcpyAsync(g_natX, h.data(), (size_t)cols * 4,
                cudaMemcpyHostToDevice, g_natS);
            cudaStreamSynchronize(g_natS);
        }

        // Bit-exactness of R>1 against R=1 on THIS card, THIS shape. The claim
        // "same order, therefore bit-exact" is a claim; this is a measurement.
        // Compares BIT PATTERNS, not floats: NaN-safe, and catches +0/-0 which
        // operator!= would silently accept.
        static bool r_verify_exact(int kind, int64_t rows, int64_t cols,
            const void* dM, int R) {
            if (R <= 1) return true;
            if (!tune_buf() || rows > (int64_t)NAT_PREALLOC) return false;
            float* yA = g_tuneY;
            float* yB = g_tuneY + NAT_PREALLOC;
            launch_kind_r(kind, dM, g_natX, yA, (int)rows, (int)cols, 1, g_natS);
            launch_kind_r(kind, dM, g_natX, yB, (int)rows, (int)cols, R, g_natS);
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
            std::vector<float> ha((size_t)rows), hb((size_t)rows);
            if (cudaMemcpy(ha.data(), yA, (size_t)rows * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(hb.data(), yB, (size_t)rows * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            for (int64_t i = 0; i < rows; ++i) {
                uint32_t ba = 0, bb = 0;
                std::memcpy(&ba, &ha[(size_t)i], 4);
                std::memcpy(&bb, &hb[(size_t)i], 4);
                if (ba != bb) {
                    fprintf(stderr, "gemv autotune: kind=%d rows=%lld cols=%lld R=%d "
                        "NOT bit-exact at row %lld (%.9g vs %.9g / %08x vs %08x) -> R=1\n",
                        kind, (long long)rows, (long long)cols, R,
                        (long long)i, ha[(size_t)i], hb[(size_t)i], ba, bb);
                    return false;
                }
            }
            return true;
        }

        // Pick R per (kind, rows, cols) by measuring, once. TinyInfer's autotune
        // found R=2 for down and R=1 for most others -- not guessable. Strata's
        // Ada table flipped 10-14 of 20 entries between runs of the same card,
        // so: 5 reps, best-of, and cache the decision for the process.
        // FNX_GEMV_R=1 forces the old single-row path for the bit-exactness A/B.
        static int r_pick(int kind, int64_t rows, int64_t cols, const void* dM) {
            // kinds 2/3/4/5/6 have NO R-variant kernel: launch_kind_r falls back
            // to launch_kind for every R. Nothing to tune -- but their bandwidth
            // has never been REPORTED either, and they are 1437 of 3562 dense MB
            // (40%). Q8_0 alone is 291 tensors / 681 MB. Measure once at R=1 and
            // print. Report-only: R is not chosen, no correctness surface.
            // NOTE: wall-clock around a sync, so launch overhead (~6 us) is
            // included -- small shapes read LOW. Big shapes are the signal.
            if (kind != 0 && kind != 1 && kind != 5) {
                // (Q8_0 got R variants in P10d; it goes to the tuner below.)
                static std::map<RKey, bool> rate_seen;
                const RKey kk(kind, rows, cols);
                if (!rate_seen.count(kk) && tune_buf() && rows <= (int64_t)NAT_PREALLOC) {
                    rate_seen[kk] = true;
                    r_seed_x(cols);
                    // Discard the first rep: the first syncs in the process carry
                    // a ~0.12 ms fixed floor (MEASURED: 43 KB and 3.48 MB both
                    // 0.12 ms), which is driver/clock warm-up, not the kernel.
                    double best = 1e30;
                    for (int rep = 0; rep < 4; ++rep) {
                        const auto t0 = std::chrono::steady_clock::now();
                        launch_kind_r(kind, dM, g_natX, g_tuneY, (int)rows, (int)cols, 1, g_natS);
                        if (cudaStreamSynchronize(g_natS) == cudaSuccess) {
                            const double ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0).count();
                            if (rep > 0 && ms < best) best = ms;
                        }
                    }
                    const double by = (double)rows * (double)row_bytes_kind(kind, cols);
                    if (by > 0.0 && best < 1e29) {
                        const double gbs = by / best / 1e6;
                        char tail[64];
                        peak_gbs_tail(gbs, tail, sizeof tail);
                        // startup tuning telemetry - quiet unless FNX_TRACE=1
                        if (fnx_trc_on())
                            fprintf(stderr, "gemv rate: kind=%d rows=%lld cols=%lld R=1 | %.3f ms | %.1f GB/s%s\n",
                                kind, (long long)rows, (long long)cols, best, gbs, tail);
                    } else if (fnx_trc_on())
                        fprintf(stderr, "gemv rate: kind=%d rows=%lld cols=%lld R=1 | %.3f ms\n",
                            kind, (long long)rows, (long long)cols, best);
                }
                return 1;
            }
            static int forced = -2;
            if (forced == -2) {
                const char* e = getenv("FNX_GEMV_R");
                forced = (e && *e) ? atoi(e) : 0;
            }
            if (forced == 1 || forced == 2 || forced == 4) return forced;

            // In-process memo. Also holds capacity fallbacks, which must NOT be
            // persisted (they depend on NAT_PREALLOC, not on the card).
            static std::map<RKey, int> pick;
            const RKey k(kind, rows, cols);
            auto it = pick.find(k);
            if (it != pick.end()) return it->second;

            // P11-G2b (Strata rule: never measure during a capture). Every
            // branch below launches probe kernels and event/stream SYNCs on
            // g_natS, which invalidates a capture on g_natS. While it is
            // capturing, answer from the persisted table alone (values it
            // holds were verified when written) or the bit-exact default
            // R=1, and do NOT cache, so a later eager call still measures.
            // The L0 HC-mix R-table probe inside the token capture was the
            // invalidator in the 18:09 / 18:24 / 18:32 refusals.
            // g_subm (the graph submission stream) is the one a step
            // capture runs on when the graph service is active; g_natS
            // otherwise. Check both.
            const cudaStream_t probe_st[2] = { g_subm, g_natS };
            for (const cudaStream_t ps : probe_st) {
                if (!ps) continue;
                cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(ps, &cs) == cudaSuccess &&
                    cs != cudaStreamCaptureStatusNone) {
                    r_table_load();
                    auto tit = g_r_table.find(k);
                    return (tit != g_r_table.end() &&
                            tit->second >= 1 && tit->second <= 4 &&
                            rows <= (int64_t)NAT_PREALLOC) ? tit->second : 1;
                }
            }

            if (!tune_buf() || rows > (int64_t)NAT_PREALLOC) { pick[k] = 1; return 1; }

            r_seed_x(cols);
            r_table_load();

            // ---- persisted hit: re-verify, never trust blindly ----
            auto tit = g_r_table.find(k);
            if (tit != g_r_table.end()) {
                int R = tit->second;
                if (R > 1 && !r_verify_exact(kind, rows, cols, dM, R)) {
                    R = 1; r_table_store(kind, rows, cols, 1);
                }
                pick[k] = R;
                // P4a gate: the >=400 GB/s question cannot be answered from the table
                // alone, and only the measure branch printed a rate, so a cached
                // session printed nothing. Report-only: 3 reps behind events into
                // g_tuneY (never g_natY), R is NOT re-chosen. r_pick runs before the
                // real x is uploaded, so g_natX contents are irrelevant here.
                float gbs = 0.0f;
                cudaEvent_t a = (g_evn >= 2) ? g_ev[0] : nullptr;
                cudaEvent_t b = (g_evn >= 2) ? g_ev[1] : nullptr;
                if (a && b) {
                    launch_kind_r(kind, dM, g_natX, g_tuneY, (int)rows, (int)cols, R, g_natS);
                    cudaEventRecord(a, g_natS);
                    for (int rep = 0; rep < 3; ++rep)
                        launch_kind_r(kind, dM, g_natX, g_tuneY, (int)rows, (int)cols, R, g_natS);
                    cudaEventRecord(b, g_natS);
                    if (cudaEventSynchronize(b) == cudaSuccess) {
                        float ms = 0.0f; cudaEventElapsedTime(&ms, a, b);
                        const int64_t rb = row_bytes_kind(kind, cols);
                        if (ms > 0.0f && rb > 0) gbs = (float)((double)rows * rb * 3 / ((double)ms * 1e6));
                    }
                    else cudaGetLastError();
                }
                fprintf(stderr, "gemv R table: kind=%d rows=%lld cols=%lld -> R=%d (cached) | %.1f GB/s\n",
                    kind, (long long)rows, (long long)cols, R, gbs);
                return R;
            }

            // ---- measure: interleaved rounds, rotated order, median ----
            float* yA = g_tuneY;
            cudaEvent_t e0 = (g_evn >= 2) ? g_ev[0] : nullptr;
            cudaEvent_t e1 = (g_evn >= 2) ? g_ev[1] : nullptr;
            if (!e0 || !e1) { pick[k] = 1; return 1; }

            const int cand[3] = { 1, 2, 4 };
            const int NROUND = 5;
            const int REPS = 3;
            float samp[3][5];
            for (int ci = 0; ci < 3; ++ci)
                for (int r = 0; r < NROUND; ++r) samp[ci][r] = 0.0f;

            // Warm-up every candidate once (first touch of the weight pages).
            for (int ci = 0; ci < 3; ++ci)
                launch_kind_r(kind, dM, g_natX, yA, (int)rows, (int)cols, cand[ci], g_natS);
            bool ok = (cudaStreamSynchronize(g_natS) == cudaSuccess);
            if (!ok) cudaGetLastError();

            for (int round = 0; round < NROUND && ok; ++round) {
                for (int j = 0; j < 3; ++j) {
                    const int ci = (j + round) % 3;   // rotate: no R sits at a fixed ramp point
                    const int R = cand[ci];
                    cudaEventRecord(e0, g_natS);
                    for (int rep = 0; rep < REPS; ++rep)
                        launch_kind_r(kind, dM, g_natX, yA, (int)rows, (int)cols, R, g_natS);
                    cudaEventRecord(e1, g_natS);
                    if (cudaEventSynchronize(e1) != cudaSuccess) {
                        cudaGetLastError(); ok = false; break;
                    }
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, e0, e1);
                    samp[ci][round] = ms;
                }
            }
            // pooled events: never destroyed mid-run

            int best = 1;
            float med[3] = { 0.0f, 0.0f, 0.0f };
            if (ok) {
                for (int ci = 0; ci < 3; ++ci) {
                    float v[5];
                    for (int r = 0; r < NROUND; ++r) v[r] = samp[ci][r];
                    std::sort(v, v + NROUND);
                    med[ci] = v[NROUND / 2];
                }
                float bestms = med[0];
                for (int ci = 1; ci < 3; ++ci)
                    if (med[ci] > 0.0f && med[ci] < bestms) { bestms = med[ci]; best = cand[ci]; }
                // >=3% over R=1 to switch. Below that the choice is noise and the
                // table flips run-to-run (Strata saw 10-14 of 20 entries flip).
                if (best != 1 && med[0] > 0.0f && bestms > 0.97f * med[0]) best = 1;
            }

            if (best != 1 && !r_verify_exact(kind, rows, cols, dM, best)) best = 1;

            const int64_t rb = row_bytes_kind(kind, cols);
            const double bytes = (rb > 0) ? (double)rows * (double)rb : 0.0;
            const int bidx = (best == 1) ? 0 : ((best == 2) ? 1 : 2);
            const double gbs1 = (med[0] > 0.0f)
                ? bytes * REPS / ((double)med[0] * 1e6) : 0.0;
            const double gbsB = (med[bidx] > 0.0f)
                ? bytes * REPS / ((double)med[bidx] * 1e6) : 0.0;
            fprintf(stderr,
                "gemv autotune: kind=%d rows=%lld cols=%lld R=%d | "
                "med ms/%d R1=%.4f R2=%.4f R4=%.4f | %.1f -> %.1f GB/s%s\n",
                kind, (long long)rows, (long long)cols, best, REPS,
                med[0], med[1], med[2], gbs1, gbsB,
                ok ? "" : "  (TIMING FAILED -> R=1, not persisted)");

            if (ok) r_table_store(kind, rows, cols, best);
            pick[k] = best;
            return best;
        }

        // The 3-node sequence captured into a graph. Host addresses are the FIXED
        // pinned staging buffers, so the graph stays valid across calls.
                // ================= P4c: merged same-kind group kernel =================
        // N matrices sharing ONE x, ONE cols, ONE kind -> ONE launch instead of N.
        // blockIdx.x walks a prefix of per-matrix block counts, so the grid has
        // EXACTLY sum(ceil(rows[i]/8)) blocks -- the same count, and the same
        // per-block x staging, as N separate launches. A rectangular (maxrows, n)
        // grid would pad and waste staging; this does not.
        //
        // Row-dot arithmetic is copied verbatim from gemv_q6k_kernel (with the
        // P4b exponent trick), gemv_bf16_kernel and gemv_q8_0_kernel. No existing
        // kernel is touched. Params pass BY VALUE (152 bytes) so there is no
        // extra H2D and no extra API call per launch.
        //
        // DEFAULT OFF: FNX_GEMV_MULTI=1 enables. Even then, each distinct
        // (kind, cols, rows...) shape is verified bit-for-bit against the
        // separate path on first use; any difference falls back permanently.
        struct GemvMultiParams {
            const void* M[8];
            int rows[8];
            int yoff[8];
            int nblk[8];
            int n;
            int cols;
        };

        template<int KIND>
        __global__ void gemv_multi_kernel(GemvMultiParams p,
            const float* __restrict__ x,
            float* __restrict__ y) {
            extern __shared__ float s_x[];
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            // Stage + sync BEFORE any bounds return, exactly as the originals do.
            for (int i = tid; i < p.cols; i += nth) s_x[i] = x[i];
            __syncthreads();

            // Uniform across the block: all threads resolve the same (mi, b).
            int b = (int)blockIdx.x;
            int mi = 0;
            while (mi < p.n && b >= p.nblk[mi]) { b -= p.nblk[mi]; ++mi; }
            if (mi >= p.n) return;

            const int row = b * blockDim.y + threadIdx.y;
            if (row >= p.rows[mi]) return;
            const int lane = threadIdx.x;
            const int cols = p.cols;
            float* yout = y + p.yoff[mi];

            if (KIND == 5) {
                const block_q8_0* M = (const block_q8_0*)p.M[mi];
                const int nb = cols / QK8_0;
                const block_q8_0* rp = M + (size_t)row * nb;
                float acc = 0.0f;
                for (int bb = 0; bb < nb; ++bb) {
                    const block_q8_0* bk = rp + bb;
                    const float d = __half2float(__ushort_as_half(bk->d));
                    const int eidx = bb * QK8_0 + lane;
                    acc += (d * (float)bk->qs[lane]) * s_x[eidx];
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    acc += __shfl_down_sync(0xffffffffu, acc, off);
                if (lane == 0) yout[row] = acc;
            }
            else if (KIND == 1) {
                const uint16_t* M = (const uint16_t*)p.M[mi];
                const uint16_t* rp = M + (size_t)row * cols;
                float acc = 0.0f;
                for (int c = lane; c < cols; c += 32) {
                    const uint32_t u = ((uint32_t)rp[c]) << 16;
                    float w; memcpy(&w, &u, 4);
                    acc += w * s_x[c];
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    acc += __shfl_down_sync(0xffffffffu, acc, off);
                if (lane == 0) yout[row] = acc;
            }
            else {
                const block_q6_K* M = (const block_q6_K*)p.M[mi];
                const int nb = cols / QK_K;
                const block_q6_K* rp = M + (size_t)row * nb;
                const int is = lane >> 4;
                float acc = 0.0f;
                for (int bb = 0; bb < nb; ++bb) {
                    const block_q6_K* b6 = rp + bb;
                    const float d = __half2float(__ushort_as_half(b6->d));
                    const uint8_t* ql = b6->ql;
                    const uint8_t* qh = b6->qh;
                    const int8_t* sc = b6->scales;
                    const uint8_t a0 = ql[lane], a1 = ql[lane + 32];
                    const uint8_t a2 = ql[lane + 64], a3 = ql[lane + 96];
                    const uint8_t h0 = qh[lane], h1 = qh[lane + 32];
                    const float* xb = s_x + bb * QK_K;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int h = k >> 2, g = k & 3;
                        const uint8_t qb = h ? ((g & 1) ? a3 : a2) : ((g & 1) ? a1 : a0);
                        const uint8_t hb = h ? h1 : h0;
                        const int nib = (g < 2) ? (qb & 0x0F) : (qb >> 4);
                        const int q6 = nib | (((hb >> (2 * g)) & 3) << 4);
                        const float qf = __int_as_float(0x4B000000 | q6) - 8388640.0f;
                        const int s8 = (int)sc[8 * h + is + 2 * g];
                        const float sf = __int_as_float(0x4B400000 + s8) - 12582912.0f;
                        const float w = (d * sf) * qf;
                        acc += w * xb[k * 32 + lane];
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    acc += __shfl_down_sync(0xffffffffu, acc, off);
                if (lane == 0) yout[row] = acc;
            }
        }

        static int64_t g_multi_calls = 0, g_multi_saved = 0;
        // The counted total (14/pass with P5a ON) does not match the layer
        // enumeration (GDN 36 + PLE 1 + QSA 5 = 42). This isolates the async-group
        // site so the residual is measured instead of guessed.
        static int64_t g_multi_asub = 0;
        int64_t native_multi_asub() { return g_multi_asub; }
        int64_t native_multi_calls() { return g_multi_calls; }
        int64_t native_multi_saved() { return g_multi_saved; }

        static bool multi_wanted() {
            static int v = -1;
            if (v < 0) {
                const char* e = getenv("FNX_GEMV_MULTI");
                // DEFAULT ON 2026-11-28. Eight sessions (Sweep A x4, Sweep B x4):
                // 4 MERGED classes, zero bit-exact failures, 32/32 ids every run.
                // dense 26.7 -> 24.4 ms, 115 launches saved/step. The per-shape
                // runtime verify + permanent fallback stays armed regardless.
                // FNX_GEMV_MULTI=0 restores the separate-launch path.
                v = (e && e[0] == '0') ? 0 : 1;
            }
            return v != 0;
        }

        // Only kinds 0 (Q6_K), 1 (BF16), 5 (Q8_0) have merged specializations.
        // Mixed-kind groups (QSA q/k/v, router+shexp) keep the separate path.
        static bool multi_eligible(int n, const int* kinds,
            const int64_t* rows, const int64_t* cols) {
            if (!multi_wanted()) return false;
            if (n < 2 || n > 8) return false;
            const int k = kinds[0];
            if (k != 0 && k != 1 && k != 5) return false;
            for (int i = 0; i < n; ++i) {
                if (kinds[i] != k) return false;
                if (cols[i] != cols[0]) return false;
                if (rows[i] <= 0 || rows[i] > 0x7fffffff) return false;
                if (cols[i] <= 0 || cols[i] > 0x7fffffff) return false;
                if (!nat_kind_cols_ok(k, cols[i])) return false;
            }
            return true;
        }

        static void launch_multi(int kind, int n, const void* const* Ms,
            const int64_t* rows, const int64_t* yoffs, int cols,
            const float* dX, float* dY, cudaStream_t st) {
            GemvMultiParams p{};
            p.n = n; p.cols = cols;
            const int wpb = 8;
            int total_blocks = 0;
            for (int i = 0; i < n; ++i) {
                p.M[i] = Ms[i];
                p.rows[i] = (int)rows[i];
                p.yoff[i] = (int)yoffs[i];
                p.nblk[i] = (int)((rows[i] + wpb - 1) / wpb);
                total_blocks += p.nblk[i];
            }
            dim3 blk(32, wpb), grd((unsigned)total_blocks);
            const size_t smem = (size_t)cols * 4;
            if (kind == 0)
                gemv_multi_kernel<0> << <grd, blk, smem, st >> > (p, dX, dY);
            else if (kind == 1)
                gemv_multi_kernel<1> << <grd, blk, smem, st >> > (p, dX, dY);
            else
                gemv_multi_kernel<5> << <grd, blk, smem, st >> > (p, dX, dY);
        }

        // Compare merged vs separate BIT-FOR-BIT on the real x already in dX.
        // Writes only into g_tuneY, never into a live output buffer.
        static bool multi_verify(int kind, int n, const void* const* Ms,
            const int64_t* rows, const int64_t* yoffs, int cols,
            const float* dX, const int* Rs, cudaStream_t st) {
            if (!tune_buf()) return false;
            int64_t tot = 0;
            for (int i = 0; i < n; ++i) tot += rows[i];
            if (tot <= 0 || tot > (int64_t)NAT_PREALLOC) return false;
            float* yA = g_tuneY;
            float* yB = g_tuneY + NAT_PREALLOC;
            for (int i = 0; i < n; ++i)
                launch_kind_r(kind, Ms[i], dX, yA + yoffs[i],
                    (int)rows[i], cols, Rs[i], st);
            launch_multi(kind, n, Ms, rows, yoffs, cols, dX, yB, st);
            if (cudaStreamSynchronize(st) != cudaSuccess) { cudaGetLastError(); return false; }
            std::vector<float> ha((size_t)tot), hb((size_t)tot);
            if (cudaMemcpy(ha.data(), yA, (size_t)tot * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(hb.data(), yB, (size_t)tot * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            for (int64_t i = 0; i < tot; ++i) {
                uint32_t ba = 0, bb = 0;
                std::memcpy(&ba, &ha[(size_t)i], 4);
                std::memcpy(&bb, &hb[(size_t)i], 4);
                if (ba != bb) {
                    fprintf(stderr, "gemv multi: kind=%d n=%d cols=%d NOT bit-exact at row %lld "
                        "(%08x vs %08x) -> separate\n",
                        kind, n, cols, (long long)i, ba, bb);
                    return false;
                }
            }
            return true;
        }

        // Per-shape decision, measured once. Key covers kind, cols and every row
        // count, so a different group composition is re-verified independently.
        static bool multi_decide(int kind, int n, const void* const* Ms,
            const int64_t* rows, const int64_t* yoffs, int cols,
            const float* dX, const int* Rs, cudaStream_t st) {
            // P11-G2b (2026-12-24, measured twice): this one-time verify
            // must NEVER run while the calling stream is capturing: its
            // sync + D2H invalidate the capture ("capture sticky at L0
            // after mix A: cudaErrorStreamCaptureInvalidated"). A side
            // stream is not a way out either - ThreadLocal capture treats
            // the capturing thread's other-stream work as illegal too
            // (measured). Under capture take the bit-exact safe SEPARATE
            // path and do NOT cache the decision, so the same call
            // outside a capture still measures normally. This shape (the
            // L0 HC mix group, kind=5 cols=10240) exists only inside the
            // token walk, so pre-warming it at prepare time is impossible.
            cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(st, &cst) == cudaSuccess &&
                cst != cudaStreamCaptureStatusNone) return false;
            char kb[160];
            int off = snprintf(kb, sizeof kb, "%d|%d|%d", kind, cols, n);
            for (int i = 0; i < n && off < (int)sizeof kb - 16; ++i)
                off += snprintf(kb + off, sizeof kb - (size_t)off, "|%lld", (long long)rows[i]);
            const std::string key(kb);
            static std::map<std::string, int> dec;
            auto it = dec.find(key);
            if (it != dec.end()) return it->second != 0;
            const bool ok = multi_verify(kind, n, Ms, rows, yoffs, cols, dX, Rs, st);
            dec[key] = ok ? 1 : 0;
            if (fnx_diag_on())   // owner: merge decisions are DIAG, not TRACE
                fprintf(stderr, "gemv multi: kind=%d n=%d cols=%d -> %s\n",
                    kind, n, cols, ok ? "MERGED" : "separate");
            return ok;
        }

        // The 3-node sequence captured into a graph. Host addresses are the FIXED
        // pinned staging buffers, so the graph stays valid across calls.
        static void enqueue_pinned(int slot, int64_t rows, int64_t cols, int kind) {
            NatSlot& s = g_nat[slot];
            cudaMemcpyAsync(g_natX, g_pinX, (size_t)cols * 4, cudaMemcpyHostToDevice, g_natS);
            launch_kind(kind, s.dM, g_natX, g_natY, (int)rows, (int)cols, g_natS);
            cudaMemcpyAsync(g_pinY, g_natY, (size_t)rows * 4, cudaMemcpyDeviceToHost, g_natS);
        }

        static bool graph_get(int slot, int64_t rows, int64_t cols, int kind) {
            NatSlot& s = g_nat[slot];
            if (s.gexec && s.g_rows == rows && s.g_cols == cols && s.g_kind == kind) return true;
            if (s.gexec) { cudaGraphExecDestroy(s.gexec); s.gexec = nullptr; }
            s.g_rows = -1; s.g_cols = -1; s.g_kind = -1;

            // Capture must start on an idle stream.
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) return false;

            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(g_natS, cudaStreamCaptureModeThreadLocal) != cudaSuccess)
                return false;
            enqueue_pinned(slot, rows, cols, kind);
            if (cudaStreamEndCapture(g_natS, &graph) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            if (cudaGraphInstantiate(&s.gexec, graph, 0) != cudaSuccess) {
                cudaGraphDestroy(graph);
                cudaGetLastError();
                s.gexec = nullptr;
                return false;
            }
            cudaGraphDestroy(graph);
            // Same one-time upload as native_hc_mix. This path is opt-in
            // (FNX_CUDA_GRAPH=1) and currently idle, but keep it consistent.
            if (cudaGraphUpload(s.gexec, g_natS) != cudaSuccess) cudaGetLastError();
            else if (cudaStreamSynchronize(g_natS) != cudaSuccess) cudaGetLastError();
            s.g_rows = rows; s.g_cols = cols; s.g_kind = kind;
            ++g_graph_builds;
            return true;
        }

        // Measured 2026-11-22 (5900X + RTX 3070 Ti, WDDM): pinned x/y staging made the
        // dense path ~5.3 ms/token SLOWER (31.7 -> 37.0 ms over 641 GEMVs). Pageable
        // small transfers already bounce through the driver's own pinned staging
        // buffer, and the pageable D2H blocks by polling a user-mode fence; routing
        // through our buffers adds two host memcpys (~21 MB/token) and turns that
        // poll into an explicit cudaStreamSynchronize (kernel-mode wait on WDDM).
        // Default OFF. FNX_PINNED_XY=1 re-runs the A/B.
        static bool pinned_xy_wanted() {
            static int v = -1;
            if (v < 0) { const char* e = getenv("FNX_PINNED_XY"); v = (e && e[0] == '1') ? 1 : 0; }
            return v != 0;
        }

        // ================= async single GEMV (shared-expert down) =================
        // Submit-only variant of nat_run: H2D + launch + D2H queued on g_natS, NO sync.
        // x -> pinned g_asX at submit; y <- pinned g_asY at finish. Uses the SAME
        // g_natX/g_natY scratch as nat_run, so nat_run/group drain a pending one first.
        static float* g_asX = nullptr;                 // pinned host in  (cudaHostAlloc)
        static float* g_asY = nullptr;                 // pinned host out (cudaHostAlloc)
        static float* g_asDst = nullptr;               // caller's y, filled at finish
        static size_t g_asDstN = 0;
        static bool   g_asPend = false;                // submit outstanding
        static bool   g_asNeedSync = false;            // g_natS not yet awaited

        static bool as_ensure() {
            if (!g_asX && cudaHostAlloc(&g_asX, NAT_PREALLOC * 4, cudaHostAllocDefault) != cudaSuccess) { g_asX = nullptr; return false; }
            if (!g_asY && cudaHostAlloc(&g_asY, NAT_PREALLOC * 4, cudaHostAllocDefault) != cudaSuccess) { g_asY = nullptr; return false; }
            return true;
        }

        // ---- P11-D C3b: submission-stream override (plan v8 2d D10.1) ----
        // While the whole-step graph holds g_natS, the replay service loop
        // must submit host-side MoE GEMVs on the expert stream, exactly
        // Strata's split. The override is process-wide and set ONLY around
        // moe_service calls in graph mode; every other user keeps g_natS.
        // (g_subm is declared forward near the GDN buffers, P11-G2b.)
        static cudaStream_t subm_stream() { return g_subm ? g_subm : g_natS; }
        void native_subm_set(cudaStream_t s) { g_subm = s; }
        // D10b round-5: declared up here because native_mixf_wait below needs
        // it. The step_service_mode() switch that sets it lives with the
        // service helpers further down. True ONLY inside the graph replay.
        static bool g_step_svc = false;

        // Forward uses (all defined below in this namespace). The size constants
        // are the HcDevG/D2 ones, moved up so the D3c/D10 service helpers below
        // compile; single definition, values identical to the originals.
        static const int64_t HD_UP = 1024;
        static const size_t  HD_WR = 16384;   // >= hc_width 10240
        static const size_t  HD_E = 4096;    // >= n_embd 2560
        static float* g_hdHy = nullptr;   // pinned out (E + 8)
        static float* g_rcRes = nullptr;  // rc chain device res
        static bool rc_ensure();
        // Graph-mode service loop: wait for the n-th mixF publish (the mixF
        // body's own doorbell, D3c), with the standard driver poke. Same
        // 500 ms bound and streamSync fallback as the per-layer engine path.
        bool native_mixf_wait(uint32_t want) {
            if (!g_db_mixF.mapped) return false;
            if (doorbell_wait(g_db_mixF, want, g_natS, 500)) return true;
            ++g_db_timeouts;
            // D10b round-5 guard: during the graph service window a streamSync
            // on g_natS waits behind the graph's own pending go node and can
            // NEVER complete. Fail closed instead: the caller names the site
            // and the run exits with the error (owner's fatal-refusal rule).
            if (g_step_svc) {
                fprintf(stderr, "  db: mixf service wait timeout (want=%u have=%u)"
                    " -> fail-closed (service window)\n",
                    want, (unsigned)*(volatile uint32_t*)g_db_mixF.h_seq);
                return false;
            }
            fprintf(stderr, "  db: mixf service wait timeout (want=%u have=%u) -> streamSync\n",
                want, (unsigned)*(volatile uint32_t*)g_db_mixF.h_seq);
            return cudaStreamSynchronize(g_natS) == cudaSuccess;
        }
        uint32_t native_mixf_seq() {
            return g_db_mixF.mapped ? (uint32_t)*(volatile uint32_t*)g_db_mixF.h_seq : 0u;
        }
        // The mix body's D2H mirror (out at [0,E), inj at [E,E+hc)) - read by
        // the service loop AFTER native_mixf_wait, never before.
        bool hc_mix_mirror(float* out, float* inj, int64_t E, int64_t hc) {
            if (!out || !inj || E <= 0 || E > HD_E || hc <= 0 || hc > 8) return false;
            memcpy(out, g_hdHy, (size_t)E * 4);
            memcpy(inj, g_hdHy + E, (size_t)hc * 4);
            return true;
        }

        // ---- P11-D D10b C3: step control plane (go flag + island/output
        // doorbell). Strata counterpart: the verifier's ring + publish pair. ----
        // go: one mapped uint32, reset per replay; every boundary wait node
        // bakes its own j+1 (Strata's ring, one counter for all sites).
        static uint32_t* g_goMap = nullptr;   // host view (UVA)
        bool step_go_init() {
            if (g_goMap) return true;
            if (cudaHostAlloc((void**)&g_goMap, 4, cudaHostAllocMapped) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            return true;
        }
        void step_go_reset() { if (g_goMap) *g_goMap = 0u; }
        void step_go_raise(uint32_t j1) { if (g_goMap) *g_goMap = j1; }
        uint32_t* step_go_dev() { return g_goMap; }   // same UVA address both views
        // Record the boundary wait node inside the walk.
        bool step_wait_node(uint32_t j1, cudaStream_t s) {
            if (!g_goMap || !s) return false;
            wait_flag_ge(g_goMap, j1, s);
            return cudaGetLastError() == cudaSuccess;
        }
        // Island + tail handshake: [res -> mapped][publish] ... host ...
        // [mapped -> res]. One doorbell for every such site plus the tail;
        // the service waits its running count, exactly like mixF's.
        static Doorbell g_db_step;
        static float* g_stepOutH = nullptr;   // mapped [HD_WR] res mirror
        bool step_out_init() {
            if (g_stepOutH) return true;
            if (!rc_ensure()) return false;
            if (cudaHostAlloc((void**)&g_stepOutH, HD_WR * 4, cudaHostAllocMapped) != cudaSuccess) {
                cudaGetLastError(); g_stepOutH = nullptr; return false;
            }
            if (!doorbell_init(g_db_step, 1)) {
                cudaFreeHost(g_stepOutH); g_stepOutH = nullptr; return false;
            }
            return true;
        }
        const float* step_out_mapped() { return g_stepOutH; }
        bool step_out_node(cudaStream_t s) {          // res -> mapped, publish
            if (!g_stepOutH || !s) return false;
            copy_f32_to_mapped(g_stepOutH, g_rcRes, HD_WR, s);
            doorbell_publish(g_db_step.d_seq, s);
            return cudaGetLastError() == cudaSuccess;
        }
        bool step_in_node(cudaStream_t s) {           // mapped -> res
            if (!g_stepOutH || !s) return false;
            copy_i32_from_mapped((int32_t*)g_rcRes, (const int32_t*)g_stepOutH, HD_WR, s);
            return cudaGetLastError() == cudaSuccess;
        }
        uint32_t step_out_seq() {
            return g_db_step.mapped ? (uint32_t)*(volatile uint32_t*)g_db_step.h_seq : 0u;
        }
        bool step_out_wait(uint32_t want) {
            if (!g_db_step.mapped) return false;
            if (doorbell_wait(g_db_step, want, g_natS, 500)) return true;
            ++g_db_timeouts;
            fprintf(stderr, "  db: step wait timeout (want=%u have=%u) -> streamSync\n",
                want, (unsigned)*(volatile uint32_t*)g_db_step.h_seq);
            return cudaStreamSynchronize(g_natS) == cudaSuccess;
        }

        bool native_gemv_submit(int slot, int kind, const float* x, float* y,
            int64_t rows, int64_t cols) {
            if (g_agPend && !native_gemv_group_finish()) return false;  // P4d: drain async group
            if (g_asPend) return false;
            if (!nat_valid(slot, rows, cols) || !x || !y) return false;
            NatSlot& s = g_nat[slot];
            if (!s.dM || !g_natS || kind < 0 || kind > 6) return false;
            if (!nat_kind_cols_ok(kind, cols)) return false;
            if ((size_t)rows > NAT_PREALLOC || (size_t)cols > NAT_PREALLOC) return false;
            if (!nat_xy(rows, cols) || !as_ensure()) return false;

            const auto t0 = std::chrono::steady_clock::now();
            memcpy(g_asX, x, (size_t)cols * 4);
            if (cudaMemcpyAsync(g_natX, g_asX, (size_t)cols * 4, cudaMemcpyHostToDevice, subm_stream()) != cudaSuccess)
                return false;
            const auto t1 = std::chrono::steady_clock::now();
            launch_kind(kind, s.dM, g_natX, g_natY, (int)rows, (int)cols, subm_stream());
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            const auto t2 = std::chrono::steady_clock::now();
            if (cudaMemcpyAsync(g_asY, g_natY, (size_t)rows * 4, cudaMemcpyDeviceToHost, subm_stream()) != cudaSuccess)
                return false;
            const auto t3 = std::chrono::steady_clock::now();
            typedef std::chrono::nanoseconds ns;
            g_ns_h2d += std::chrono::duration_cast<ns>(t1 - t0).count();
            g_ns_launch += std::chrono::duration_cast<ns>(t2 - t1).count();
            g_ns_d2h += std::chrono::duration_cast<ns>(t3 - t2).count();
            ++g_direct_calls;
            g_asDst = y; g_asDstN = (size_t)rows;
            g_asPend = true; g_asNeedSync = true;
            return true;
        }

        bool native_gemv_finish() {
            if (!g_asPend) return true;
            bool ok = true;
            if (g_asNeedSync) ok = (cudaStreamSynchronize(subm_stream()) == cudaSuccess);
            if (ok && g_asDst) memcpy(g_asDst, g_asY, g_asDstN * 4);
            g_asPend = false; g_asNeedSync = false; g_asDst = nullptr; g_asDstN = 0;
            if (!ok) cudaGetLastError();
            return ok;
        }

        // Page-lock a D2H landing buffer once per (re)allocation. A pageable D2H
        // stages through the driver's own buffer: measured ~10.25 ms/token for
        // ~9.1 MB = 888 MB/s, i.e. staging, not DMA. FNX_ACT_PINNED pins the
        // caller's Act buffers and does NOT cover these internal vectors.
        // Both call sites already cudaStreamSynchronize after the copy.
        static bool land_pin_wanted() {
            static int v = -1;
            // MEASURED 2026-11-25, 2 pairs: d2h+sync conserved to 0.01 ms.
            // Pinning the landing buffer moves the wait from the pageable-D2H
            // poll into cudaStreamSynchronize; it does not remove it. The
            // "payload-dependent staging" reading was wrong -- that time is the
            // GPU executing the kernels. Default OFF.
            // MEASURED: d2h+sync conserved to 0.01 ms over 2 pairs. Wait moves,
            // it does not disappear. Default OFF.
            if (v < 0) { const char* e = getenv("FNX_LAND_PINNED"); v = (e && e[0] == '1') ? 1 : 0; }
            return v != 0;
        }
        static void land_pin(std::vector<float>& v, const float*& reg) {
            if (!land_pin_wanted() || v.empty() || v.data() == reg) return;
            if (g_ws_pinned) { ws_refused("land_pin"); return; }   // unpinned landing, slower but valid
            cudaError_t e = cudaHostRegister(v.data(), v.size() * 4, cudaHostRegisterDefault);
            if (e == cudaSuccess || e == cudaErrorHostMemoryAlreadyRegistered) reg = v.data();
            else cudaGetLastError();
        }

        // Per-shape launch counter. nat_run and native_gemv_group are the only
        // two launch choke points; every direct call passes one of them.
        // Main thread only (dense path), so no atomics needed.
        struct LaunchSite { int64_t rows, cols; int kind; uint64_t n; };
        static LaunchSite g_sites[64];
        static void site_note(int64_t rows, int64_t cols, int kind, uint64_t n) {
            for (int i = 0; i < 64; ++i) {
                LaunchSite& s = g_sites[i];
                if (s.n == 0) { s.rows = rows; s.cols = cols; s.kind = kind; s.n = n; return; }
                if (s.rows == rows && s.cols == cols && s.kind == kind) { s.n += n; return; }
            }
        }
        // ---- P10a: device-resident residual -----------------------------------
        // Mirror of the host `cur` Act, kept in sync. Dense GEMVs and HC read
        // from here directly, so no per-token H2D of the residual.
        static float* g_dCur = nullptr;
        static int g_dCurT = 0, g_dCurE = 0;
        static size_t g_dCurBytes = 0;

        bool d_cur_reserve(int maxT, int E) {
            if (g_dCur) return true;   // already reserved
            if (g_ws_pinned) { ws_refused("d_cur"); return false; }
            if (maxT <= 0 || E <= 0) return false;
            const size_t nb = (size_t)maxT * (size_t)E * 4;
            if (cudaMalloc(&g_dCur, nb) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            g_dCurT = maxT; g_dCurE = E; g_dCurBytes = nb;
            return true;
        }

        float* d_cur_ptr(int t) {
            if (!g_dCur || t < 0 || t >= g_dCurT) return nullptr;
            return g_dCur + (size_t)t * g_dCurE;
        }

        int d_cur_E() { return g_dCurE; }
        int d_cur_T() { return g_dCurT; }

        // Upload one token's residual from host to device. Called from the
        // embedding path.
        bool d_cur_upload(int t, const float* host_ptr) {
            if (!g_dCur || !host_ptr || t < 0 || t >= g_dCurT) return false;
            if (cudaMemcpyAsync(g_dCur + (size_t)t * g_dCurE, host_ptr,
                (size_t)g_dCurE * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            return true;
        }

        // Device residual-add kernel: cur[t] = blk[t] + inj[t] * w.
        // Also writes the host mirror via pinned staging, so the host `cur`
        // stays valid for PLE/router/CPU paths.
        __global__ void residual_add_kernel(float* __restrict__ cur,
            const float* __restrict__ blk, const float* __restrict__ inj,
            const float w, int E) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < E) cur[i] = blk[i] + inj[i] * w;
        }

        // Device residual-add + D2H to host mirror. The host mirror is
        // updated asynchronously; caller must sync before reading host `cur`.
        bool d_cur_add_residual(int t, float* host_cur,
            const float* d_blk, const float* d_inj, float w) {
            if (!g_dCur || t < 0 || t >= g_dCurT || !host_cur || !d_blk || !d_inj) return false;
            float* d_cur = g_dCur + (size_t)t * g_dCurE;
            const int nb = (g_dCurE + 255) / 256;
            residual_add_kernel << <nb, 256, 0, g_natS >> > (
                d_cur, d_blk, d_inj, w, g_dCurE);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            // D2H the result to host mirror
            if (cudaMemcpyAsync(host_cur, d_cur, (size_t)g_dCurE * 4,
                cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            return true;
        }

        void d_cur_free() {
            if (g_dCur) { cudaFree(g_dCur); g_dCur = nullptr; }
            g_dCurT = 0; g_dCurE = 0; g_dCurBytes = 0;
        }

        void native_site_report(const char* tag) {
            if (!fnx_trc_on()) return;   // quiet by default (owner 2026-12-29)
            LaunchSite t[64];
            memcpy(t, g_sites, sizeof t);
            for (int i = 0; i < 64; ++i)
                for (int j = i + 1; j < 64; ++j)
                    if (t[j].n > t[i].n) { LaunchSite x = t[i]; t[i] = t[j]; t[j] = x; }
            uint64_t tot = 0;
            for (int i = 0; i < 64; ++i) tot += t[i].n;
            fprintf(stderr, "launch sites (%s): total %llu\n", tag, (unsigned long long)tot);
            fprintf(stderr, "  multi_t : %llu tiles, launch %.1f ms | kind_t %llu calls,"
                " %llu fallback (%llu cols) -> %llu batched\n",
                (unsigned long long)g_mt_tiles, (double)g_mt_launch_ns / 1e6,
                (unsigned long long)g_lkt_calls, (unsigned long long)g_lkt_fb_calls,
                (unsigned long long)g_lkt_fb_cols,
                (unsigned long long)(g_lkt_calls - g_lkt_fb_calls));
            fprintf(stderr, "  gemm_t  : %llu calls, %llu launches, launch %.1f ms\n",
                (unsigned long long)g_gt_calls, (unsigned long long)g_gt_launches,
                (double)g_gt_launch_ns / 1e6);
            fprintf(stderr, "  hc graph: %llu replays, launch %.1f ms (%.2f us/replay)\n",
                (unsigned long long)g_hc_replays, (double)g_hc_launch_ns / 1e6,
                g_hc_replays ? (double)g_hc_launch_ns / 1e3 / (double)g_hc_replays : 0.0);
            fprintf(stderr, "  db: mixA w=%llu p=%llu | mixF w=%llu p=%llu | rt w=%llu p=%llu | t/o=%llu\n",
                (unsigned long long)g_db_mixA.waits, (unsigned long long)g_db_mixA.pokes,
                (unsigned long long)g_db_mixF.waits, (unsigned long long)g_db_mixF.pokes,
                (unsigned long long)g_rt_db.waits, (unsigned long long)g_rt_db.pokes,
                (unsigned long long)g_db_timeouts);
            for (int i = 0; i < 12 && i < 64; ++i) {
                if (!t[i].n) break;
                fprintf(stderr, "  rows=%-7lld cols=%-6lld kind=%d  n=%-9llu %5.1f%%\n",
                    (long long)t[i].rows, (long long)t[i].cols, t[i].kind,
                    (unsigned long long)t[i].n, tot ? 100.0 * t[i].n / tot : 0.0);
            }
        }

        // ---- GEMV dispatch ----
        // kind: 0=Q6_K 1=BF16 2=Q4_K 3=IQ4_XS 4=Q5_K 5=Q8_0 6=IQ4_NL
        //
        // ONE code path, ONE set of stage timestamps. `pin` only selects which host
        // buffers the DMA reads/writes; it does not change the kernels or their order.
        //
        // Pageable is the DEFAULT. Measured 2026-11-22 (5900X + RTX 3070 Ti, WDDM):
        // routing through our own pinned buffers made the dense path ~5.3 ms/token
        // SLOWER (31.7 -> 37.0 ms over 641 GEMVs). Pageable small transfers already
        // bounce through the driver's pinned staging area, and the pageable D2H
        // blocks by polling a user-mode fence; our pinned version adds two host
        // memcpys and turns that poll into an explicit cudaStreamSynchronize
        // (kernel-mode wait on WDDM). FNX_PINNED_XY=1 re-runs the A/B.
        // ================= P10-T4: device greedy argmax ===================
        // One deterministic block over g_natY right after the head GEMV, on
        // the same stream. Tie rule == the host scan the engine used before:
        // strict '>', first (lowest) index wins ties; NaN never wins. The id
        // lands in 4-byte pinned memory (device-visible), the host reads it
        // after the stream sync -- no 248320-float host scan (~1 ms/token).
        static __device__ inline bool argmax_better(float af, int ai, float bf, int bi) {
            if (ai < 0) return false;
            if (bi < 0) return true;
            if (af != af) return false;   // NaN loses
            if (bf != bf) return true;
            if (af != bf) return af > bf;
            return ai < bi;
        }
        __global__ void argmax_f32_kernel(const float* __restrict__ v, int n,
            int32_t* __restrict__ out) {
            float bv = 0.0f; int bi = -1;
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                const float f = v[i];
                if (argmax_better(f, i, bv, bi)) { bv = f; bi = i; }
            }
            const unsigned m = 0xffffffffu;
            for (int off = 16; off > 0; off >>= 1) {
                const float of = __shfl_down_sync(m, bv, off);
                const int oi = __shfl_down_sync(m, bi, off);
                if (argmax_better(of, oi, bv, bi)) { bv = of; bi = oi; }
            }
            __shared__ float sf[32]; __shared__ int si[32];
            const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
            if (lane == 0) { sf[wid] = bv; si[wid] = bi; }
            __syncthreads();
            if (wid == 0) {
                bv = 0.0f; bi = -1;
                const int nw = (int)(blockDim.x >> 5);
                if (lane < nw) { bv = sf[lane]; bi = si[lane]; }
                for (int off = 16; off > 0; off >>= 1) {
                    const float of = __shfl_down_sync(m, bv, off);
                    const int oi = __shfl_down_sync(m, bi, off);
                    if (argmax_better(of, oi, bv, bi)) { bv = of; bi = oi; }
                }
                if (lane == 0 && out) *out = bi;
            }
        }
        static int32_t* g_pinTopH = nullptr;   // host view of the 4-byte id
        static int32_t* g_pinTopD = nullptr;   // device pointer to it
        static bool top1_ready() {
            if (g_pinTopH) return true;
            if (cudaHostAlloc((void**)&g_pinTopH, 16, cudaHostAllocDefault)
                != cudaSuccess) {
                cudaGetLastError(); g_pinTopH = nullptr; return false;
            }
            if (cudaHostGetDevicePointer((void**)&g_pinTopD, g_pinTopH, 0)
                != cudaSuccess) {
                cudaGetLastError(); cudaFreeHost(g_pinTopH);
                g_pinTopH = nullptr; g_pinTopD = nullptr; return false;
            }
            return true;
        }
        // C2 (D10b): step-capture flag. While a whole-step capture is
        // active every wrapper records its BODY inline instead of launching
        // its child graph (child graphs REFUSED inside a capture on this
        // runtime - b8d9994 probe). gstep::capture owns this; nothing else
        // may touch it. Declared at the top of the CUDA bridge because
        // every wrapper (GEMV up to MoE) branches on it.
        static bool g_step_cap = false;
        void step_capture_begin() { g_step_cap = true; }
        void step_capture_end() { g_step_cap = false; }
        bool step_capture_active() { return g_step_cap; }

        static bool nat_run(int slot, const float* x, float* y, int64_t rows, int64_t cols, int kind,
            int32_t* top1 = nullptr) {
            // Step graph (D10b): this path stages host x and mirrors y through a
            // stream sync - forbidden mid-capture. The walk must use the
            // device-fed GEMV paths; any host-fed GEMV refuses (fail-closed).
            if (g_step_cap) return false;
            if (g_agPend && !native_gemv_group_finish()) return false;  // P4d: drain async group
            if (g_asPend && !native_gemv_finish()) return false;   // drain: g_natX/g_natY about to be reused
            if (!nat_valid(slot, rows, cols) || !x || !y) return false;
            NatSlot& s = g_nat[slot];
            if (!s.dM || !g_natS) return false;
            if (kind < 0 || kind > 6) return false;
            if (!nat_kind_cols_ok(kind, cols)) return false;
            if (!nat_xy(rows, cols)) return false;

            const size_t xb = (size_t)cols * 4;
            const size_t yb = (size_t)rows * 4;

            // ---- graph replay path (opt-in, FNX_CUDA_GRAPH=1) ----
            if (graph_wanted() && pin_xy(rows, cols) && graph_get(slot, rows, cols, kind)) {
                memcpy(g_pinX, x, xb);
                if (graph_launch(s.gexec, subm_stream()) != cudaSuccess) { cudaGetLastError(); return false; }
                // P10-T4: argmax rides the same stream right after the graph.
                const bool want_top1 = top1 && rows <= 0x7FFFFFFF && top1_ready();
                if (want_top1)
                    argmax_f32_kernel << <1, 1024, 0, subm_stream() >> > (
                        g_natY, (int)rows, g_pinTopD);
                if (cudaStreamSynchronize(subm_stream()) != cudaSuccess) { cudaGetLastError(); return false; }
                memcpy(y, g_pinY, yb);
                if (want_top1) *top1 = *g_pinTopH;
                return true;
            }

            // ---- direct path ----
            const bool pin = pinned_xy_wanted() && pin_xy(rows, cols);
            const float* xsrc = x;
            float* ydst = y;
            if (pin) { memcpy(g_pinX, x, xb); xsrc = g_pinX; ydst = g_pinY; }

            // Before t0: the first call per shape autotunes, and that must not
            // be billed to the launch timer.
            const int R = r_pick(kind, rows, cols, s.dM);

            const auto t0 = std::chrono::steady_clock::now();
            if (cudaMemcpyAsync(g_natX, xsrc, xb, cudaMemcpyHostToDevice, subm_stream()) != cudaSuccess)
                return false;
            const auto t1 = std::chrono::steady_clock::now();
            gb_mark(subm_stream());

            launch_kind_r(kind, s.dM, g_natX, g_natY, (int)rows, (int)cols, R, subm_stream());
            const cudaError_t le = cudaGetLastError();
            if (le != cudaSuccess) {
                static bool w = false;
                if (!w) { fprintf(stderr, "native launch: %s\n", cudaGetErrorString(le)); w = true; }
                return false;
            }
            // P10-T4: same-stream argmax, ordered after the GEMV, before D2H.
            const bool want_top1 = top1 && rows <= 0x7FFFFFFF && top1_ready();
            if (want_top1)
                argmax_f32_kernel << <1, 1024, 0, subm_stream() >> > (
                    g_natY, (int)rows, g_pinTopD);
            gb_mark(subm_stream());
            const auto t2 = std::chrono::steady_clock::now();

            if (cudaMemcpyAsync(ydst, g_natY, yb, cudaMemcpyDeviceToHost, subm_stream()) != cudaSuccess)
                return false;
            const auto t3 = std::chrono::steady_clock::now();

            if (!nat_sync(subm_stream())) {
                static bool w = false;
                if (!w) { fprintf(stderr, "native exec: %s\n", cudaGetErrorString(cudaGetLastError())); w = true; }
                return false;
            }
            const auto t4 = std::chrono::steady_clock::now();

            if (pin) { memcpy(y, g_pinY, yb); ++g_pinned_calls; }
            if (top1) *top1 = want_top1 ? *g_pinTopH : -1;

            typedef std::chrono::nanoseconds ns_t;
            g_ns_h2d += std::chrono::duration_cast<ns_t>(t1 - t0).count();
            g_ns_launch += std::chrono::duration_cast<ns_t>(t2 - t1).count();
            g_ns_d2h += std::chrono::duration_cast<ns_t>(t3 - t2).count();
            g_ns_sync += std::chrono::duration_cast<ns_t>(t4 - t3).count();
            {
                const int c = sz_class(rows, cols);
                ++g_sz_calls[c];
                g_sz_elem[c] += (uint64_t)rows * (uint64_t)cols;
                g_sz_ns[c] += std::chrono::duration_cast<ns_t>(t4 - t0).count();
            }
            ++g_direct_calls;
            site_note(rows, cols, kind, 1);
            return true;
        }

        // silu(v*s) in place. Matches the host: a = v*s; a * (1/(1+expf(-a))).
        // expf here is CUDA's, not MSVC's -> <=2 ulp difference, NOT bit-exact.
        static long long g_hc_fused_calls = 0;
        long long native_hc_fused_calls() { return g_hc_fused_calls; }

        __global__ void hc_silu_scale_kernel(float* v, int n, float s) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
            const float a = v[i] * s;
            v[i] = a * (1.0f / (1.0f + expf(-a)));
        }

        // HC chain in one round trip. Inputs land at g_natY[0 .. lr+hc),
        // up output at g_natY[UP_OFF .. UP_OFF+W). No overlap, same stream,
        // so down -> inject -> silu -> up is ordered without extra waits.
        bool native_hc_fused(int sg, int kg, int si, int ki, int su, int ku,
            const float* xn, float* lo, float* inj, float* gate,
            int64_t lr, int64_t W, int64_t hc, float inv_hc) {
            if (g_asPend && !native_gemv_finish()) return false;
            if (!g_natS || !xn || !lo || !inj || !gate) return false;
            if (lr <= 0 || W <= 0 || hc <= 0) return false;
            if (!nat_valid(sg, lr, W) || !nat_valid(si, hc, W) || !nat_valid(su, W, lr)) return false;
            if (kg < 0 || kg > 6 || ki < 0 || ki > 6 || ku < 0 || ku > 6) return false;
            if (!nat_kind_cols_ok(kg, W) || !nat_kind_cols_ok(ki, W) || !nat_kind_cols_ok(ku, lr)) return false;
            if (!g_nat[sg].dM || !g_nat[si].dM || !g_nat[su].dM) return false;

            const int64_t UP_OFF = 1024;              // lr=320, hc=4 -> inputs end at 324
            if (lr + hc > UP_OFF) return false;
            const int64_t tot = UP_OFF + W;
            if (!nat_xy(tot, W)) return false;

            // Resolve R before any real launch: r_pick may autotune into g_natY.
            const int Rg = r_pick(kg, lr, W, g_nat[sg].dM);
            const int Ri = r_pick(ki, hc, W, g_nat[si].dM);
            const int Ru = r_pick(ku, W, lr, g_nat[su].dM);

            static std::vector<float> land;
            static const float* land_reg = nullptr;
            if (land.size() < (size_t)tot) land.resize((size_t)tot);
            land_pin(land, land_reg);

            const auto t0 = std::chrono::steady_clock::now();
            if (cudaMemcpyAsync(g_natX, xn, (size_t)W * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess)
                return false;
            const auto t1 = std::chrono::steady_clock::now();

            // P4c: down + inject share x and cols. With HC Q8_0 both are kind 5,
            // so they merge into ONE launch. This is 96 of the ~133 mergeable
            // launches per decode step -- the bulk of the P4c win.
            {
                const int    mk[2] = { kg, ki };
                const int64_t mr[2] = { lr, hc };
                const int64_t mc[2] = { W, W };
                const int64_t mo[2] = { 0, lr };
                const int     mR[2] = { Rg, Ri };
                const void* mM[2] = { g_nat[sg].dM, g_nat[si].dM };
                bool use_multi = false;
                if (multi_eligible(2, mk, mr, mc)) {
                    use_multi = multi_decide(kg, 2, mM, mr, mo, (int)W,
                        g_natX, mR, g_natS);
                }
                if (use_multi) {
                    launch_multi(kg, 2, mM, mr, mo, (int)W,
                        g_natX, g_natY, g_natS);
                    ++g_multi_calls;
                    g_multi_saved += 1;
                }
                else {
                    launch_kind_r(kg, g_nat[sg].dM, g_natX, g_natY, (int)lr, (int)W, Rg, g_natS);
                    launch_kind_r(ki, g_nat[si].dM, g_natX, g_natY + lr, (int)hc, (int)W, Ri, g_natS);
                }
            }
            hc_silu_scale_kernel << <(int)((lr + 255) / 256), 256, 0, g_natS >> > (g_natY, (int)lr, inv_hc);
            launch_kind_r(ku, g_nat[su].dM, g_natY, g_natY + UP_OFF, (int)W, (int)lr, Ru, g_natS);
            const cudaError_t le = cudaGetLastError();
            if (le != cudaSuccess) {
                static bool w = false;
                if (!w) { fprintf(stderr, "hc fused launch: %s\n", cudaGetErrorString(le)); w = true; }
                return false;
            }
            const auto t2 = std::chrono::steady_clock::now();

            if (cudaMemcpyAsync(land.data(), g_natY, (size_t)tot * 4,
                cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) return false;
            const auto t3 = std::chrono::steady_clock::now();
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
            const auto t4 = std::chrono::steady_clock::now();

            memcpy(lo, land.data(), (size_t)lr * 4);              // already silu'd
            memcpy(inj, land.data() + lr, (size_t)hc * 4);
            memcpy(gate, land.data() + UP_OFF, (size_t)W * 4);

            typedef std::chrono::nanoseconds ns_t;
            g_ns_h2d += std::chrono::duration_cast<ns_t>(t1 - t0).count();
            g_ns_launch += std::chrono::duration_cast<ns_t>(t2 - t1).count();
            g_ns_d2h += std::chrono::duration_cast<ns_t>(t3 - t2).count();
            g_ns_sync += std::chrono::duration_cast<ns_t>(t4 - t3).count();
            g_direct_calls += 3;
            ++g_group_calls;
            ++g_hc_fused_calls;
            return true;
        }

        // N projections sharing ONE input x -> one H2D, N launches, ONE D2H, one wait.
        //
        // Measured 2026-11-22: pageable D2H is 69% of all GEMV time (22.8 of 33.1 ms)
        // at 35.6 us per call, while the payloads average only 13 KB (~1 us of actual
        // transfer). It is per-CALL overhead, not bandwidth. g_natY is already
        // contiguous per group, so we land the whole group with ONE D2H and memcpy
        // the slices out. Same kernels, same order -> bit-identical.
        bool native_gemv_group(int n, const int* slots, const int* kinds,
            const int64_t* rows, const int64_t* cols,
            const float* x, float* const* ys) {
            if (g_asPend && !native_gemv_finish()) return false;   // drain: g_natX/g_natY about to be reused
            if (n <= 0 || !slots || !kinds || !rows || !cols || !x || !ys) return false;
            if (!g_natS) return false;

            const int64_t xc = cols[0];
            int64_t tot = 0;
            for (int i = 0; i < n; ++i) {
                if (!nat_valid(slots[i], rows[i], cols[i])) return false;
                if (kinds[i] < 0 || kinds[i] > 6) return false;
                if (!nat_kind_cols_ok(kinds[i], cols[i])) return false;
                if (cols[i] != xc) return false;              // shared x => same length
                if (!g_nat[slots[i]].dM || !ys[i]) return false;
                tot += rows[i];
            }
            if (!nat_xy(tot, xc)) return false;

            // Resolve EVERY member's R here, before the H2D and before any real
            // launch. r_pick may autotune; doing it up front means it can never
            // interleave with a member's live output.
            std::vector<int> Rs((size_t)n, 1);
            for (int i = 0; i < n; ++i)
                Rs[i] = r_pick(kinds[i], rows[i], cols[i], g_nat[slots[i]].dM);

            // Host landing buffer for the coalesced D2H. Main thread only (dense path).
            // Largest group is GDN qkv+gate = 16384 floats, so this grows once.
            static std::vector<float> s_land;
            static const float* s_land_reg = nullptr;
            if (s_land.size() < (size_t)tot) s_land.resize((size_t)tot);
            land_pin(s_land, s_land_reg);
            float* land = s_land.data();

            const auto t0 = std::chrono::steady_clock::now();
            if (cudaMemcpyAsync(g_natX, x, (size_t)xc * 4, cudaMemcpyHostToDevice, subm_stream()) != cudaSuccess)
                return false;
            const auto t1 = std::chrono::steady_clock::now();
            gb_mark(subm_stream());

            // P4c: one merged launch when every member shares kind and cols.
            // Covers GDN qkv+gate (both Q6_K, cols 2560) and PLE key+value
            // (both BF16). Mixed-kind groups keep the separate path.
            int64_t offs[8];
            const void* Ms[8];
            {
                int64_t a = 0;
                for (int i = 0; i < n; ++i) {
                    offs[i] = a; a += rows[i];
                    Ms[i] = g_nat[slots[i]].dM;
                }
            }
            bool use_multi = false;
            if (multi_eligible(n, kinds, rows, cols)) {
                use_multi = multi_decide(kinds[0], n, Ms, rows, offs, (int)xc,
                    g_natX, Rs.data(), subm_stream());
            }
            if (use_multi) {
                launch_multi(kinds[0], n, Ms, rows, offs, (int)xc,
                    g_natX, g_natY, subm_stream());
                ++g_multi_calls;
                g_multi_saved += (n - 1);
            }
            else {
                for (int i = 0; i < n; ++i) {
                    launch_kind_r(kinds[i], Ms[i], g_natX, g_natY + offs[i],
                        (int)rows[i], (int)cols[i], Rs[i], subm_stream());
                }
            }
            const cudaError_t le = cudaGetLastError();
            if (le != cudaSuccess) {
                static bool w = false;
                if (!w) { fprintf(stderr, "native group launch: %s\n", cudaGetErrorString(le)); w = true; }
                return false;
            }
            gb_mark(subm_stream());
            const auto t2 = std::chrono::steady_clock::now();

            // ONE pageable D2H for the whole group. It blocks until complete, which is
            // the wait we would otherwise pay N times.
            if (cudaMemcpyAsync(land, g_natY, (size_t)tot * 4,
                cudaMemcpyDeviceToHost, subm_stream()) != cudaSuccess) return false;
            const auto t3 = std::chrono::steady_clock::now();
            if (!nat_sync(subm_stream())) { cudaGetLastError(); return false; }
            const auto t4 = std::chrono::steady_clock::now();

            // offs[i] is the same cumulative row offset the old `off` accumulator
            // produced (sum of rows[0..i-1]), computed once before the launches.
            for (int i = 0; i < n; ++i) {
                memcpy(ys[i], land + offs[i], (size_t)rows[i] * 4);
            }

            typedef std::chrono::nanoseconds ns_t;
            g_ns_h2d += std::chrono::duration_cast<ns_t>(t1 - t0).count();
            g_ns_launch += std::chrono::duration_cast<ns_t>(t2 - t1).count();
            g_ns_d2h += std::chrono::duration_cast<ns_t>(t3 - t2).count();
            g_ns_sync += std::chrono::duration_cast<ns_t>(t4 - t3).count();
            g_direct_calls += n;
            ++g_group_calls;
            for (int i = 0; i < n; ++i) site_note(rows[i], cols[i], kinds[i], 1);
            return true;
        }

        // State (g_agX/g_agY/g_agDst/g_agRows/g_agOffs/g_agN/g_agPend) is
        // declared at the top of this namespace, above nat_run and
        // native_gemv_submit, which drain it.
        static bool ag_ensure() {
            if (!g_agX && cudaHostAlloc(&g_agX, NAT_PREALLOC * 4, cudaHostAllocDefault) != cudaSuccess) {
                g_agX = nullptr; return false;
            }
            if (!g_agY && cudaHostAlloc(&g_agY, NAT_PREALLOC * 4, cudaHostAllocDefault) != cudaSuccess) {
                g_agY = nullptr; return false;
            }
            return true;
        }

        bool native_gemv_group_submit(int n, const int* slots, const int* kinds,
            const int64_t* rows, const int64_t* cols,
            const float* x, float* const* ys) {
            if (g_agPend) return false;                          // one group in flight
            if (g_asPend && !native_gemv_finish()) return false;  // drain single GEMV
            if (n <= 0 || n > 8 || !slots || !kinds || !rows || !cols || !x || !ys) return false;
            if (!g_natS) return false;

            const int64_t xc = cols[0];
            int64_t tot = 0;
            for (int i = 0; i < n; ++i) {
                if (!nat_valid(slots[i], rows[i], cols[i])) return false;
                if (kinds[i] < 0 || kinds[i] > 6) return false;
                if (!nat_kind_cols_ok(kinds[i], cols[i])) return false;
                if (cols[i] != xc) return false;
                if (!g_nat[slots[i]].dM || !ys[i]) return false;
                tot += rows[i];
            }
            if (tot > (int64_t)NAT_PREALLOC || xc > (int64_t)NAT_PREALLOC) return false;
            if (!nat_xy(tot, xc) || !ag_ensure()) return false;

            // Resolve R and the merged decision BEFORE queueing the D2H: both may
            // launch kernels and sync (first call per shape only).
            std::vector<int> Rs((size_t)n, 1);
            for (int i = 0; i < n; ++i)
                Rs[i] = r_pick(kinds[i], rows[i], cols[i], g_nat[slots[i]].dM);

            int64_t offs[8];
            const void* Ms[8];
            {
                int64_t a = 0;
                for (int i = 0; i < n; ++i) {
                    offs[i] = a; a += rows[i];
                    Ms[i] = g_nat[slots[i]].dM;
                }
            }

            const auto t0 = std::chrono::steady_clock::now();
            memcpy(g_agX, x, (size_t)xc * 4);
            if (cudaMemcpyAsync(g_natX, g_agX, (size_t)xc * 4,
                cudaMemcpyHostToDevice, subm_stream()) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            const auto t1 = std::chrono::steady_clock::now();

            // multi_decide reads g_natX (now holding the real x) and writes only
            // g_tuneY, so g_natX survives the verification intact.
            bool use_multi = false;
            if (multi_eligible(n, kinds, rows, cols))
                use_multi = multi_decide(kinds[0], n, Ms, rows, offs, (int)xc,
                    g_natX, Rs.data(), subm_stream());

            const auto tL0 = std::chrono::steady_clock::now();
            if (use_multi) {
                launch_multi(kinds[0], n, Ms, rows, offs, (int)xc, g_natX, g_natY, subm_stream());
                ++g_multi_calls;
                g_multi_saved += (n - 1);
                ++g_multi_asub;
            }
            else {
                for (int i = 0; i < n; ++i)
                    launch_kind_r(kinds[i], Ms[i], g_natX, g_natY + offs[i],
                        (int)rows[i], (int)cols[i], Rs[i], subm_stream());
            }
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            const auto tL1 = std::chrono::steady_clock::now();

            if (cudaMemcpyAsync(g_agY, g_natY, (size_t)tot * 4,
                cudaMemcpyDeviceToHost, subm_stream()) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            const auto t2 = std::chrono::steady_clock::now();

            for (int i = 0; i < n; ++i) {
                g_agDst[i] = ys[i]; g_agRows[i] = rows[i]; g_agOffs[i] = offs[i];
            }
            g_agN = n; g_agPend = true;

            typedef std::chrono::nanoseconds ns_t;
            g_ns_h2d += std::chrono::duration_cast<ns_t>(t1 - t0).count();
            g_ns_launch += std::chrono::duration_cast<ns_t>(tL1 - tL0).count();
            g_ns_d2h += std::chrono::duration_cast<ns_t>(t2 - tL1).count();
            g_direct_calls += n;
            ++g_group_calls;
            return true;
        }

        bool native_gemv_group_finish() {
            if (!g_agPend) return true;
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = (cudaStreamSynchronize(subm_stream()) == cudaSuccess);
            const auto t1 = std::chrono::steady_clock::now();
            if (ok) {
                for (int i = 0; i < g_agN; ++i)
                    memcpy(g_agDst[i], g_agY + g_agOffs[i], (size_t)g_agRows[i] * 4);
            }
            const auto t2 = std::chrono::steady_clock::now();
            typedef std::chrono::nanoseconds ns_t;
            g_ns_sync += std::chrono::duration_cast<ns_t>(t1 - t0).count();
            // copy-out billed to d2h so the stage totals stay comparable with the
            // sync path (where the pageable D2H carried the kernel wait).
            g_ns_d2h += std::chrono::duration_cast<ns_t>(t2 - t1).count();
            g_agPend = false; g_agN = 0;
            if (!ok) { cudaGetLastError(); return false; }
            return true;
        }

        bool q6k_gemv(int slot, const float* x, float* y, int64_t r, int64_t c) { return nat_run(slot, x, y, r, c, 0); }
        bool q6k_gemv_top1(int slot, const float* x, float* y, int64_t r, int64_t c, int32_t* top1) {
            if (top1) *top1 = -1;
            return nat_run(slot, x, y, r, c, 0, top1);
        }
        bool bf16_gemv(int slot, const float* x, float* y, int64_t r, int64_t c) { return nat_run(slot, x, y, r, c, 1); }
        bool q4k_gemv(int slot, const float* x, float* y, int64_t r, int64_t c) { return nat_run(slot, x, y, r, c, 2); }
        bool iq4xs_gemv(int slot, const float* x, float* y, int64_t r, int64_t c) { return nat_run(slot, x, y, r, c, 3); }
        bool q5k_gemv(int slot, const float* x, float* y, int64_t r, int64_t c) { return nat_run(slot, x, y, r, c, 4); }
        bool q8_0_gemv(int slot, const float* x, float* y, int64_t r, int64_t c) { return nat_run(slot, x, y, r, c, 5); }
        // ================= P6e spike: dequant -> FP16 + cuBLAS =================
        // Element mapping transcribed from gemv_q6k_kernel: that kernel's lane
        // owns element e = k*32 + lane of each 256-block, so
        //   lane = e&31, k = e>>5, h = k>>2, g = k&3, is = (e>>4)&1
        //   qb = ql[lane + 32*(2h + (g&1))], hb = qh[lane + 32h]
        // Weight expression keeps the SAME shape, (d * sf) * qf. The I2F trick
        // in the GEMV is exact over these ranges, so plain casts produce the
        // identical fp32 weight; the ONLY new rounding is the FP16 store.
        __global__ void spike_deq_q6k_fp16(const block_q6_K* __restrict__ M,
            __half* __restrict__ out, int64_t rows, int64_t cols) {
            const int64_t nb = cols / 256;
            const int64_t total = rows * cols;
            const int64_t stride = (int64_t)gridDim.x * blockDim.x;
            for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
                idx < total; idx += stride) {
                const int64_t row = idx / cols;
                const int c = (int)(idx - row * cols);
                const int b = c >> 8, e = c & 255;
                const block_q6_K* b6 = M + row * nb + b;
                const int lane = e & 31, k = e >> 5;
                const int h = k >> 2, g = k & 3;
                const int is = (e >> 4) & 1;
                const uint8_t qb = b6->ql[lane + 32 * (2 * h + (g & 1))];
                const uint8_t hb = b6->qh[lane + 32 * h];
                const int nib = (g < 2) ? (qb & 0x0F) : (qb >> 4);
                const int q6 = nib | (((hb >> (2 * g)) & 3) << 4);
                const int s8 = (int)b6->scales[8 * h + is + 2 * g];
                const float d = __half2float(__ushort_as_half(b6->d));
                const float w = (d * (float)s8) * (float)(q6 - 32);
                out[idx] = __float2half(w);
            }
        }

        __global__ void spike_cvt_f32_f16(const float* __restrict__ s,
            __half* __restrict__ dst, size_t n) {
            const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) dst[i] = __float2half(s[i]);
        }

        static cublasHandle_t g_spike_cublas = nullptr;

        bool spike_dense_gemm(int slot, int kind, int64_t rows, int64_t cols,
            const float* xs, int T, float* ys, double* rep) {
            for (int i = 0; i < 7; ++i) rep[i] = 0.0;
            if (!nat_valid(slot, rows, cols) || !g_natS || !xs || !ys) return false;
            if (kind != 0) return false;                       // Q6_K only
            if (cols % 256 != 0 || rows <= 0 || T <= 0) return false;
            if (rows > 0x7fffffff || cols > 0x7fffffff || T > 0x7fffffff) return false;
            // NatSlot carries dM only. kind is a PARAMETER everywhere in this
            // file (see nat_run's signature) -- it is not stored per slot.
            NatSlot& sl = g_nat[slot];
            if (!sl.dM) return false;

            const size_t nw = (size_t)rows * (size_t)cols;
            const size_t nx = (size_t)T * (size_t)cols;
            const size_t ny = (size_t)rows * (size_t)T;

            __half* Wf = nullptr; __half* Xf = nullptr;
            float* X32 = nullptr; float* Y = nullptr; float* Yref = nullptr;
            cudaEvent_t ev[5] = { nullptr, nullptr, nullptr, nullptr, nullptr };
            bool ok = false;

            do {
                if (cudaMalloc(&Wf, nw * 2) != cudaSuccess) break;
                if (cudaMalloc(&X32, nx * 4) != cudaSuccess) break;
                if (cudaMalloc(&Xf, nx * 2) != cudaSuccess) break;
                if (cudaMalloc(&Y, ny * 4) != cudaSuccess) break;
                if (cudaMallocHost(&Yref, ny * 4) != cudaSuccess) break;
                bool evok = true;
                for (int i = 0; i < 5; ++i)
                    if (cudaEventCreate(&ev[i]) != cudaSuccess) { evok = false; break; }
                if (!evok) break;
                if (!g_spike_cublas) {
                    if (cublasCreate(&g_spike_cublas) != CUBLAS_STATUS_SUCCESS) {
                        g_spike_cublas = nullptr; break;
                    }
                }
                if (cublasSetStream(g_spike_cublas, g_natS) != CUBLAS_STATUS_SUCCESS) break;

                const int dblocks = (int)((nw + 255) / 256);
                const int cblocks = (int)((nx + 255) / 256);
                const float alpha = 1.0f, beta = 0.0f;

                // WARM-UP, UNTIMED. The first cublasGemmEx on a fresh handle
                // loads/selects the cuBLAS kernel library: measured ~83 ms on
                // this box, INDEPENDENT of T (83.43 at T=8 vs 94.25 at T=512)
                // and of shape. That is library init, not GEMM cost, and it
                // invalidated the first spike run. Everything below is warm.
                {
                    const int db = (int)((nw + 255) / 256);
                    const int cb = (int)((nx + 255) / 256);
                    spike_deq_q6k_fp16 << <db, 256, 0, g_natS >> > (
                        (const block_q6_K*)sl.dM, Wf, rows, cols);
                    cudaMemcpyAsync(X32, xs, nx * 4, cudaMemcpyHostToDevice, g_natS);
                    spike_cvt_f32_f16 << <cb, 256, 0, g_natS >> > (X32, Xf, nx);
                    cublasGemmEx(g_spike_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        (int)rows, (int)T, (int)cols,
                        &alpha, Wf, CUDA_R_16F, (int)cols,
                        Xf, CUDA_R_16F, (int)cols,
                        &beta, Y, CUDA_R_32F, (int)rows,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    if (cudaStreamSynchronize(g_natS) != cudaSuccess) {
                        cudaGetLastError(); break;
                    }
                }

                const auto w0 = std::chrono::steady_clock::now();
                cudaEventRecord(ev[0], g_natS);
                spike_deq_q6k_fp16 << <dblocks, 256, 0, g_natS >> > (
                    (const block_q6_K*)sl.dM, Wf, rows, cols);
                cudaEventRecord(ev[1], g_natS);
                if (cudaMemcpyAsync(X32, xs, nx * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) break;
                spike_cvt_f32_f16 << <cblocks, 256, 0, g_natS >> > (X32, Xf, nx);
                cudaEventRecord(ev[2], g_natS);
                // Row-major W[rows x cols] == col-major [cols x rows], ld=cols.
                // Row-major X[T x cols]    == col-major [cols x T],    ld=cols.
                // C col-major [rows x T], ld=rows  ==  row-major Y[T x rows],
                // which is exactly the layout native_gemv_multi_t produces.
                if (cublasGemmEx(g_spike_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    (int)rows, (int)T, (int)cols,
                    &alpha, Wf, CUDA_R_16F, (int)cols,
                    Xf, CUDA_R_16F, (int)cols,
                    &beta, Y, CUDA_R_32F, (int)rows,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) break;
                cudaEventRecord(ev[3], g_natS);
                if (cudaMemcpyAsync(Yref, Y, ny * 4, cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) break;
                cudaEventRecord(ev[4], g_natS);
                if (cudaStreamSynchronize(g_natS) != cudaSuccess) break;
                const auto w1 = std::chrono::steady_clock::now();

                float ms[4] = { 0, 0, 0, 0 };
                for (int i = 0; i < 4; ++i)
                    cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]);
                rep[0] = ms[0]; rep[1] = ms[1]; rep[2] = ms[2]; rep[3] = ms[3];
                rep[4] = std::chrono::duration<double, std::milli>(w1 - w0).count();

                // Isolate the GEMM: 5 back-to-back, warm, nothing else queued.
                // ev[0]/ev[1] are free again -- ms[] was already read above.
                {
                    cudaEventRecord(ev[0], g_natS);
                    for (int r = 0; r < 5; ++r)
                        cublasGemmEx(g_spike_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                            (int)rows, (int)T, (int)cols,
                            &alpha, Wf, CUDA_R_16F, (int)cols,
                            Xf, CUDA_R_16F, (int)cols,
                            &beta, Y, CUDA_R_32F, (int)rows,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    cudaEventRecord(ev[1], g_natS);
                    if (cudaEventSynchronize(ev[1]) == cudaSuccess) {
                        float g5 = 0.0f;
                        cudaEventElapsedTime(&g5, ev[0], ev[1]);
                        LOGI("spike: gemm warm x5 = %.2f ms -> %.3f ms/gemm",
                            (double)g5, (double)g5 / 5.0);
                    }
                    else cudaGetLastError();
                }

                // Baseline: exactly what the current prefill path does for this
                // tensor -- T separate nat_run calls, each H2D+launch+D2H+sync.
                std::vector<float> yb(ny, 0.0f);
                const auto b0 = std::chrono::steady_clock::now();
                bool bok = true;
                for (int t = 0; t < T; ++t) {
                    if (!nat_run(slot, xs + (size_t)t * cols,
                        yb.data() + (size_t)t * rows, rows, cols, 0)) {
                        bok = false; break;
                    }
                }
                const auto b1 = std::chrono::steady_clock::now();
                if (!bok) break;
                rep[5] = std::chrono::duration<double, std::milli>(b1 - b0).count();

                double mx = 0.0;
                for (size_t i = 0; i < ny; ++i) {
                    const double d = fabs((double)Yref[i] - (double)yb[i]);
                    if (d > mx) mx = d;
                }
                rep[6] = mx;
                memcpy(ys, Yref, ny * 4);
                ok = true;
            } while (0);

            if (Wf)  cudaFree(Wf);
            if (X32) cudaFree(X32);
            if (Xf)  cudaFree(Xf);
            if (Y)   cudaFree(Y);
            if (Yref) cudaFreeHost(Yref);
            for (int i = 0; i < 5; ++i) if (ev[i]) cudaEventDestroy(ev[i]);
            if (!ok) cudaGetLastError();
            return ok;
        }

        bool iq4nl_gemv(int slot, const float* x, float* y, int64_t r, int64_t c) { return nat_run(slot, x, y, r, c, 6); }


        // ---- P6d multi-column scratch ----
        // Deliberately NOT g_natX/g_natY: nat_xy() calls graphs_invalidate_all()
        // on growth, and a prefill batch must never invalidate the HC graphs.
        static float* g_mtX = nullptr; static size_t g_mtXcap = 0;
        static float* g_mtY = nullptr; static size_t g_mtYcap = 0;
        // P10e pipelining: the Y sink is a PINNED host double buffer. D2H into
        // pinned memory is a real async DMA; the host memcpy from the sink to
        // the caller's (pageable) ys[] then overlaps the next tile's GPU work.
        // The old code D2H'd straight into pageable ys[] and then hard-synced
        // every tile: WDDM staged copies + a full pipeline drain per tile.
        static float* g_mtYP = nullptr; static size_t g_mtYPcap = 0;
        static cudaEvent_t g_mtEv[2] = { nullptr, nullptr };
        static bool mt_stage(size_t nyp) {
            if (!g_mtEv[0]) {
                if (cudaEventCreate(&g_mtEv[0]) != cudaSuccess) { cudaGetLastError(); return false; }
                if (cudaEventCreate(&g_mtEv[1]) != cudaSuccess) { cudaGetLastError(); cudaEventDestroy(g_mtEv[0]); g_mtEv[0] = nullptr; return false; }
            }
            if (nyp > g_mtYPcap) {
                if (g_ws_pinned) { ws_refused("mt_stage"); return false; }
                if (g_mtYP) { cudaFreeHost(g_mtYP); g_mtYP = nullptr; g_mtYPcap = 0; }
                if (cudaHostAlloc((void**)&g_mtYP, nyp * 4, cudaHostAllocDefault) != cudaSuccess) { cudaGetLastError(); return false; }
                g_mtYPcap = nyp;
            }
            return true;
        }
        static bool mt_buf(size_t nx, size_t ny) {
            if (nx > g_mtXcap) {
                if (g_ws_pinned) { ws_refused("mt_buf X"); return false; }
                if (g_mtX) cudaFree(g_mtX);
                g_mtX = nullptr; g_mtXcap = 0;
                if (cudaMalloc(&g_mtX, nx * 4) != cudaSuccess) { cudaGetLastError(); return false; }
                g_mtXcap = nx;
            }
            if (ny > g_mtYcap) {
                if (g_ws_pinned) { ws_refused("mt_buf Y"); return false; }
                if (g_mtY) cudaFree(g_mtY);
                g_mtY = nullptr; g_mtYcap = 0;
                if (cudaMalloc(&g_mtY, ny * 4) != cudaSuccess) { cudaGetLastError(); return false; }
                g_mtYcap = ny;
            }
            return true;
        }

        static bool gemv_t_wanted() {
            static int v = -1;
            if (v < 0) { const char* e = getenv("FNX_GEMV_T"); v = (e && e[0] == '0') ? 0 : 1; }
            return v != 0;
        }
        // P10e A/B: 0 = old per-tile H2D/launch/D2H/sync drain (default ON).
        static bool gemv_pipe_wanted() {
            static int v = -1;
            if (v < 0) { const char* e = getenv("FNX_GEMV_PIPE"); v = (e && e[0] == '0') ? 0 : 1; }
            return v != 0;
        }
        // P10d gate: MC<T> vs the EXISTING gemv_q8_0_T_kernel(..., T) loop, which
        // is already documented bit-exact per column. Stronger than comparing to
        // T single-column calls -- it pins both families to each other.
        // PLACED HERE, below both kernel definitions: MC is a TEMPLATE, so its
        // body must be visible at the instantiation site. A forward declaration
        // does not suffice (the .cuh's call-ordering trick works only for
        // non-template functions).
        // Shapes: the real HC ones plus rows NOT a multiple of 8 (333, 7).
        // Scales are 2^-k, exact in FP16, so no host f16 rounding enters.
        // P10d.2 gate for the Q6_K path (the biggest one: 1878 MB of weights;
        // no selftest existed for its MC conversion either). Reference = the
        // original single-column gemv_q6k_kernel launched once per column with
        // the same x slices; MC must match it bit for bit at every R.
        template<int T, int R>
        static bool q6kMC_case(int rows, int cols, cudaStream_t st) {
            const size_t nb = (size_t)cols / QK_K;
            const size_t nw = (size_t)rows * nb;
            std::vector<block_q6_K> hw(nw);
            std::vector<float> hx((size_t)T * cols), hy((size_t)T * rows), hr((size_t)T * rows);
            uint32_t sd = 2468013579u;
            auto rnd = [&]() { sd = sd * 1664504441u + 1013904223u; return sd; };
            for (size_t i = 0; i < nw; ++i) {
                hw[i].d = (uint16_t)((15 - (int)(rnd() % 8 + 1)) << 10);
                for (int j = 0; j < 128; ++j) hw[i].ql[j] = (uint8_t)(rnd() & 0xFF);
                for (int j = 0; j < 64; ++j) hw[i].qh[j] = (uint8_t)(rnd() & 0xFF);
                for (int j = 0; j < 16; ++j) hw[i].scales[j] = (uint8_t)(rnd() & 0xFF);
            }
            for (size_t i = 0; i < hx.size(); ++i)
                hx[i] = (float)((int)(rnd() % 20001) - 10000) / 10000.0f;
            block_q6_K* dM = nullptr; float* dX = nullptr; float* dY = nullptr;
            bool ok = false;
            do {
                if (cudaMalloc(&dM, nw * sizeof(block_q6_K)) != cudaSuccess) break;
                if (cudaMalloc(&dX, hx.size() * 4) != cudaSuccess) break;
                if (cudaMalloc(&dY, hy.size() * 4) != cudaSuccess) break;
                if (cudaMemcpy(dM, hw.data(), nw * sizeof(block_q6_K), cudaMemcpyHostToDevice) != cudaSuccess) break;
                if (cudaMemcpy(dX, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) break;
                const int wpb = 8;
                const dim3 blk(32, wpb), grd((unsigned)((rows + wpb - 1) / wpb));
                for (int t = 0; t < T; ++t) {
                    gemv_q6k_kernel << <grd, blk, (size_t)cols * 4, st >> >
                        (dM, dX + (size_t)t * cols, dY + (size_t)t * rows, rows, cols);
                    if (cudaGetLastError() != cudaSuccess) break;
                }
                if (cudaGetLastError() != cudaSuccess) break;
                if (cudaMemcpy(hr.data(), dY, hr.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) break;
                const dim3 grdR((unsigned)((rows + wpb * R - 1) / (wpb * R)));
                gemv_q6k_T_kernel<T, R> << <grdR, blk, 0, st >> > (dM, dX, dY, rows, cols);
                if (cudaGetLastError() != cudaSuccess) break;
                if (cudaMemcpy(hy.data(), dY, hy.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) break;
                ok = true;
            } while (false);
            if (dM) cudaFree(dM);
            if (dX) cudaFree(dX);
            if (dY) cudaFree(dY);
            if (!ok) { fprintf(stderr, "q6kMC: launch/copy failed T=%d R=%d %dx%d\n", T, R, rows, cols); return false; }
            if (memcmp(hy.data(), hr.data(), hy.size() * 4) != 0) {
                for (size_t i = 0; i < hy.size(); ++i)
                    if (hy[i] != hr[i]) {
                        fprintf(stderr, "q6kMC: DIFF T=%d R=%d %dx%d at %zu got %.9g want %.9g\n",
                            T, R, rows, cols, i, hy[i], hr[i]);
                        break;
                    }
                return false;
            }
            return true;
        }

        bool gemv_q6kMC_selftest() {
            if (!iq_init()) return false;
            cudaStream_t st = nullptr;
            if (cudaStreamCreate(&st) != cudaSuccess) { cudaGetLastError(); return false; }
            // cols must be a multiple of QK_K (256); rows deliberately NOT a
            // multiple of 8 so the R tail guard is exercised.
            const int SH[5][2] = { { 1024,2560 },{ 2560,1024 },{ 512,10240 },{ 333,512 },{ 7,256 } };
            bool ok = true;
            for (int i = 0; i < 5 && ok; ++i) {
                ok = q6kMC_case<2, 1>(SH[i][0], SH[i][1], st)
                && q6kMC_case<4, 1>(SH[i][0], SH[i][1], st)
                && q6kMC_case<8, 1>(SH[i][0], SH[i][1], st)
                && q6kMC_case<2, 2>(SH[i][0], SH[i][1], st)
                && q6kMC_case<4, 2>(SH[i][0], SH[i][1], st)
                && q6kMC_case<8, 2>(SH[i][0], SH[i][1], st)
                && q6kMC_case<2, 4>(SH[i][0], SH[i][1], st)
                && q6kMC_case<4, 4>(SH[i][0], SH[i][1], st)
                && q6kMC_case<8, 4>(SH[i][0], SH[i][1], st);
            }
            cudaStreamDestroy(st);
            fprintf(stderr, "gemv_q6kMC selftest: T=2/4/8 x R=1/2/4 x 5 shapes vs single-column %s\n",
                ok ? "BIT-EXACT PASS" : "FAIL");
            return ok;
        }

        template<int T, int R>
        static bool q8MC_case(int rows, int cols, cudaStream_t st) {
            const size_t nb = (size_t)cols / QK8_0;
            const size_t nw = (size_t)rows * nb;
            std::vector<block_q8_0> hw(nw);
            std::vector<float> hx((size_t)T * cols), hy((size_t)T * rows), hr((size_t)T * rows);
            uint32_t sd = 12345u;
            auto rnd = [&]() { sd = sd * 1664525u + 1013904223u; return sd; };
            for (size_t i = 0; i < nw; ++i) {
                hw[i].d = (uint16_t)((15 - (int)(rnd() % 8 + 1)) << 10);
                for (int j = 0; j < QK8_0; ++j) hw[i].qs[j] = (int8_t)((int)(rnd() % 255) - 127);
            }
            for (size_t i = 0; i < hx.size(); ++i)
                hx[i] = (float)((int)(rnd() % 20001) - 10000) / 10000.0f;
            block_q8_0* dM = nullptr; float* dX = nullptr; float* dY = nullptr;
            bool ok = false;
            do {
                if (cudaMalloc(&dM, nw * sizeof(block_q8_0)) != cudaSuccess) break;
                if (cudaMalloc(&dX, hx.size() * 4) != cudaSuccess) break;
                if (cudaMalloc(&dY, hy.size() * 4) != cudaSuccess) break;
                if (cudaMemcpy(dM, hw.data(), nw * sizeof(block_q8_0), cudaMemcpyHostToDevice) != cudaSuccess) break;
                if (cudaMemcpy(dX, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) break;
                const int wpb = 8;
                const dim3 blk(32, wpb), grd((unsigned)((rows + wpb * R - 1) / (wpb * R)));
                gemv_q8_0_MC_kernel<T, R> << <grd, blk, 0, st >> > (dM, dX, dY, rows, cols);
                if (cudaGetLastError() != cudaSuccess) break;
                if (cudaMemcpy(hy.data(), dY, hy.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) break;
                gemv_q8_0_T_kernel << <grd, blk, (size_t)cols * 4, st >> >
                    (dM, dX, dY, rows, cols, T);
                if (cudaGetLastError() != cudaSuccess) break;
                if (cudaMemcpy(hr.data(), dY, hr.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) break;
                ok = true;
            } while (false);
            if (dM) cudaFree(dM);
            if (dX) cudaFree(dX);
            if (dY) cudaFree(dY);
            if (!ok) { fprintf(stderr, "q8MC: launch/copy failed T=%d %dx%d\n", T, rows, cols); return false; }
            if (memcmp(hy.data(), hr.data(), hy.size() * 4) != 0) {
                for (size_t i = 0; i < hy.size(); ++i)
                    if (hy[i] != hr[i]) {
                        fprintf(stderr, "q8MC: DIFF T=%d %dx%d at %zu got %.9g want %.9g\n",
                            T, rows, cols, i, hy[i], hr[i]);
                        break;
                    }
                return false;
            }
            return true;
        }

        bool gemv_q8MC_selftest() {
            if (!iq_init()) return false;
            cudaStream_t st = nullptr;
            if (cudaStreamCreate(&st) != cudaSuccess) { cudaGetLastError(); return false; }
            const int SH[5][2] = { { 320,10240 },{ 4,10240 },{ 10240,320 },{ 333,1024 },{ 7,320 } };
            bool ok = true;
            // R=1 is the P10d gate (MC vs T-loop). R=2/4 are the P10d.2
            // row-block gate (must equal R=1 bit for bit).
            for (int i = 0; i < 5 && ok; ++i) {
                ok = q8MC_case<2, 1>(SH[i][0], SH[i][1], st)
                && q8MC_case<4, 1>(SH[i][0], SH[i][1], st)
                && q8MC_case<8, 1>(SH[i][0], SH[i][1], st)
                && q8MC_case<2, 2>(SH[i][0], SH[i][1], st)
                && q8MC_case<4, 2>(SH[i][0], SH[i][1], st)
                && q8MC_case<8, 2>(SH[i][0], SH[i][1], st)
                && q8MC_case<2, 4>(SH[i][0], SH[i][1], st)
                && q8MC_case<4, 4>(SH[i][0], SH[i][1], st)
                && q8MC_case<8, 4>(SH[i][0], SH[i][1], st);
            }
            cudaStreamDestroy(st);
            fprintf(stderr, "gemv_q8MC selftest: T=2/4/8 x R=1/2/4 x 5 shapes %s\n",
                ok ? "BIT-EXACT PASS" : "FAIL");
            return ok;
        }

        // Columns per multi-column launch. MEASURED step2: T=8 gave only 1.15x
        // on the converted kernel time vs 4-5x predicted from unpack amortisation.
        // Hypothesis: dropping s_x turned 8 shared loads into 64 global loads per
        // lane per block, and load issue cancelled the saving. Sweep to find out.
        // P10d gate: Q5_K MC<T> vs the EXISTING gemv_q5k_T_kernel(..., T) loop.
        // Real shapes from the rate table, plus rows NOT a multiple of 8.
        // Scales 2^-k exact in FP16; dmin likewise, so no host f16 rounding.
        template<int T, int R>
        static bool q5MC_case(int rows, int cols, cudaStream_t st) {
            const size_t nb = (size_t)cols / QK_K;
            const size_t nw = (size_t)rows * nb;
            std::vector<block_q5_k> hw(nw);
            std::vector<float> hx((size_t)T * cols), hy((size_t)T * rows), hr((size_t)T * rows);
            uint32_t sd = 987654321u;
            auto rnd = [&]() { sd = sd * 1664525u + 1013904223u; return sd; };
            for (size_t i = 0; i < nw; ++i) {
                hw[i].d = (uint16_t)((15 - (int)(rnd() % 8 + 1)) << 10);
                hw[i].dmin = (uint16_t)((15 - (int)(rnd() % 8 + 1)) << 10);
                for (int j = 0; j < 12; ++j) hw[i].scales[j] = (uint8_t)(rnd() & 0xFF);
                for (int j = 0; j < 32; ++j) hw[i].qh[j] = (uint8_t)(rnd() & 0xFF);
                for (int j = 0; j < 128; ++j) hw[i].qs[j] = (uint8_t)(rnd() & 0xFF);
            }
            for (size_t i = 0; i < hx.size(); ++i)
                hx[i] = (float)((int)(rnd() % 20001) - 10000) / 10000.0f;
            block_q5_k* dM = nullptr; float* dX = nullptr; float* dY = nullptr;
            bool ok = false;
            do {
                if (cudaMalloc(&dM, nw * sizeof(block_q5_k)) != cudaSuccess) break;
                if (cudaMalloc(&dX, hx.size() * 4) != cudaSuccess) break;
                if (cudaMalloc(&dY, hy.size() * 4) != cudaSuccess) break;
                if (cudaMemcpy(dM, hw.data(), nw * sizeof(block_q5_k), cudaMemcpyHostToDevice) != cudaSuccess) break;
                if (cudaMemcpy(dX, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) break;
                const int wpb = 8;
                const dim3 blk(32, wpb), grd((unsigned)((rows + wpb * R - 1) / (wpb * R)));
                gemv_q5k_MC_kernel<T, R> << <grd, blk, 0, st >> > (dM, dX, dY, rows, cols);
                if (cudaGetLastError() != cudaSuccess) break;
                if (cudaMemcpy(hy.data(), dY, hy.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) break;
                gemv_q5k_T_kernel << <grd, blk, (size_t)cols * 4, st >> >
                    (dM, dX, dY, rows, cols, T);
                if (cudaGetLastError() != cudaSuccess) break;
                if (cudaMemcpy(hr.data(), dY, hr.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) break;
                ok = true;
            } while (false);
            if (dM) cudaFree(dM);
            if (dX) cudaFree(dX);
            if (dY) cudaFree(dY);
            if (!ok) { fprintf(stderr, "q5MC: launch/copy failed T=%d %dx%d\n", T, rows, cols); return false; }
            if (memcmp(hy.data(), hr.data(), hy.size() * 4) != 0) {
                for (size_t i = 0; i < hy.size(); ++i)
                    if (hy[i] != hr[i]) {
                        fprintf(stderr, "q5MC: DIFF T=%d %dx%d at %zu got %.9g want %.9g\n",
                            T, rows, cols, i, hy[i], hr[i]);
                        break;
                    }
                return false;
            }
            return true;
        }

        bool gemv_q5MC_selftest() {
            if (!iq_init()) return false;
            cudaStream_t st = nullptr;
            if (cudaStreamCreate(&st) != cudaSuccess) { cudaGetLastError(); return false; }
            const int SH[5][2] = { { 640,2560 },{ 2560,6144 },{ 10240,2560 },{ 333,2560 },{ 7,512 } };
            bool ok = true;
            // R=1 = P10d gate (MC vs T-loop); R=2/4 = P10d.2 row-block gate.
            for (int i = 0; i < 5 && ok; ++i) {
                ok = q5MC_case<2, 1>(SH[i][0], SH[i][1], st)
                && q5MC_case<4, 1>(SH[i][0], SH[i][1], st)
                && q5MC_case<8, 1>(SH[i][0], SH[i][1], st)
                && q5MC_case<2, 2>(SH[i][0], SH[i][1], st)
                && q5MC_case<4, 2>(SH[i][0], SH[i][1], st)
                && q5MC_case<8, 2>(SH[i][0], SH[i][1], st)
                && q5MC_case<2, 4>(SH[i][0], SH[i][1], st)
                && q5MC_case<4, 4>(SH[i][0], SH[i][1], st)
                && q5MC_case<8, 4>(SH[i][0], SH[i][1], st);
            }
            cudaStreamDestroy(st);
            fprintf(stderr, "gemv_q5MC selftest: T=2/4/8 x R=1/2/4 x 5 shapes %s\n",
                ok ? "BIT-EXACT PASS" : "FAIL");
            return ok;
        }

        static int gemv_t_tile() {
            static int v = -1;
            if (v < 0) {
                const char* e = getenv("FNX_GEMV_TILE");
                const int t = (e && *e) ? atoi(e) : 8;
                v = (t == 2 || t == 4 || t == 8) ? t : 8;
            }
            return v;
        }
        // P10d: separate flag from gemv_t_wanted() so the Q8_0 A/B is ONE
        // variable. FNX_MC_Q8=0 restores the T-loop exactly.
        static bool mc_q8_wanted() {
            static int v = -1;
            if (v < 0) { const char* e = getenv("FNX_MC_Q8"); v = (e && e[0] == '0') ? 0 : 1; }
            return v != 0;
        }
        // Separate flag so the Q5_K A/B is ONE variable with Q8_0 held constant.
        static bool mc_q5_wanted() {
            static int v = -1;
            if (v < 0) { const char* e = getenv("FNX_MC_Q5"); v = (e && e[0] == '0') ? 0 : 1; }
            return v != 0;
        }
        // P10d.2: rows per warp for the three MC kernels. The per-chunk x load
        // traffic is elements x 512 cols x 4 B = ~7.9 TB and is INDEPENDENT of
        // T (per pass: elements x T x 4B, and 512/T passes); R is the only way
        // to divide it without changing x's bit width. p10e measured sync=3.8 s
        // per 512-token chunk of pure GPU GEMV time -- this is the target.
        // NOT the r_pick value: that tuner measured the single-column kernels,
        // not these. FNX_MC_R=1 disables, =2/4 force the deeper block.
        // P11-Q.2: with FNX_MC_R UNSET the value is now MEASURED once per
        // (kind, rows, cols) at first use (mc_r_pick below), the TinyInfer
        // tune_gemv recipe: warm 3 + 3 timed, adopt R>1 only on a >=3% win,
        // persisted per device. The p10d2 full-prefill A/B (R=2/4 neutral to
        // worse, 4680/4740/4715 ms per chunk) stays the expected outcome;
        // this replaces a global guess with a per-shape measurement.
        static int mc_r_forced() {
            static int v = -2;
            if (v == -2) {
                const char* e = getenv("FNX_MC_R");
                v = (e && *e) ? atoi(e) : 0;
                if (v != 0 && v != 1 && v != 2 && v != 4) v = 0;
            }
            return v;
        }

        // One dispatch place for the true multi-column kernels: used by the
        // real path AND by the tuner. T/R already validated by the caller.
        static void launch_mc_kernel(int kind, const void* dM, const float* dX, float* dY,
            int rows, int cols, int T, int R, cudaStream_t st) {
            dim3 blk(32, 8), grd((unsigned)((rows + 8 * R - 1) / (8 * R)));
#define MC_K(KERNEL, TYPE, T_, R_) KERNEL<T_, R_> << <grd, blk, 0, st >> > ( \
                (const TYPE*)dM, dX, dY, rows, cols)
            if (kind == 0) {
                if (T == 2) { if (R == 1) MC_K(gemv_q6k_T_kernel, block_q6_K, 2, 1); else if (R == 2) MC_K(gemv_q6k_T_kernel, block_q6_K, 2, 2); else MC_K(gemv_q6k_T_kernel, block_q6_K, 2, 4); }
                else if (T == 4) { if (R == 1) MC_K(gemv_q6k_T_kernel, block_q6_K, 4, 1); else if (R == 2) MC_K(gemv_q6k_T_kernel, block_q6_K, 4, 2); else MC_K(gemv_q6k_T_kernel, block_q6_K, 4, 4); }
                else { if (R == 1) MC_K(gemv_q6k_T_kernel, block_q6_K, 8, 1); else if (R == 2) MC_K(gemv_q6k_T_kernel, block_q6_K, 8, 2); else MC_K(gemv_q6k_T_kernel, block_q6_K, 8, 4); }
            } else if (kind == 5) {
                if (T == 2) { if (R == 1) MC_K(gemv_q8_0_MC_kernel, block_q8_0, 2, 1); else if (R == 2) MC_K(gemv_q8_0_MC_kernel, block_q8_0, 2, 2); else MC_K(gemv_q8_0_MC_kernel, block_q8_0, 2, 4); }
                else if (T == 4) { if (R == 1) MC_K(gemv_q8_0_MC_kernel, block_q8_0, 4, 1); else if (R == 2) MC_K(gemv_q8_0_MC_kernel, block_q8_0, 4, 2); else MC_K(gemv_q8_0_MC_kernel, block_q8_0, 4, 4); }
                else { if (R == 1) MC_K(gemv_q8_0_MC_kernel, block_q8_0, 8, 1); else if (R == 2) MC_K(gemv_q8_0_MC_kernel, block_q8_0, 8, 2); else MC_K(gemv_q8_0_MC_kernel, block_q8_0, 8, 4); }
            } else {
                if (T == 2) { if (R == 1) MC_K(gemv_q5k_MC_kernel, block_q5_k, 2, 1); else if (R == 2) MC_K(gemv_q5k_MC_kernel, block_q5_k, 2, 2); else MC_K(gemv_q5k_MC_kernel, block_q5_k, 2, 4); }
                else if (T == 4) { if (R == 1) MC_K(gemv_q5k_MC_kernel, block_q5_k, 4, 1); else if (R == 2) MC_K(gemv_q5k_MC_kernel, block_q5_k, 4, 2); else MC_K(gemv_q5k_MC_kernel, block_q5_k, 4, 4); }
                else { if (R == 1) MC_K(gemv_q5k_MC_kernel, block_q5_k, 8, 1); else if (R == 2) MC_K(gemv_q5k_MC_kernel, block_q5_k, 8, 2); else MC_K(gemv_q5k_MC_kernel, block_q5_k, 8, 4); }
            }
#undef MC_K
        }

        // MC R table: separate file so the p4b single-row table (header
        // "p4b-v1") is never invalidated by this addition.
        static std::map<RKey, int> g_mc_r_table;
        static bool g_mc_r_table_loaded = false;
        static bool g_mc_r_table_writable = false;

        static std::string mc_r_table_path() {
            const char* e = getenv("FNX_GEMV_MC_R_TABLE");
            return (e && *e) ? std::string(e) : std::string("fnx_gemv_mc_r_table.txt");
        }

        static void mc_r_table_load() {
            if (g_mc_r_table_loaded) return;
            g_mc_r_table_loaded = true;
            const std::string want = std::string("p11q-mc-v1|") + r_device_sig();
            FILE* f = fopen(mc_r_table_path().c_str(), "r");
            if (f) {
                char line[512];
                bool match = false;
                if (fgets(line, sizeof line, f)) {
                    std::string hdr(line);
                    while (!hdr.empty() && (hdr.back() == '\n' || hdr.back() == '\r'))
                        hdr.pop_back();
                    match = (hdr == want);
                }
                if (match) {
                    int k = 0, R = 0; long long r = 0, c = 0;
                    while (fscanf(f, "%d %lld %lld %d", &k, &r, &c, &R) == 4)
                        if (R == 1 || R == 2 || R == 4)
                            g_mc_r_table[RKey(k, (int64_t)r, (int64_t)c)] = R;
                    g_mc_r_table_writable = true;
                    fprintf(stderr, "gemv MC R table: loaded %zu entries\n", g_mc_r_table.size());
                }
                fclose(f);
            }
            if (!g_mc_r_table_writable) {
                f = fopen(mc_r_table_path().c_str(), "w");
                if (f) {
                    fprintf(f, "%s\n", want.c_str());
                    fclose(f);
                    g_mc_r_table_writable = true;
                }
            }
        }

        static void mc_r_store(int kind, int64_t rows, int64_t cols, int R) {
            g_mc_r_table[RKey(kind, rows, cols)] = R;
            if (!g_mc_r_table_writable) return;
            FILE* f = fopen(mc_r_table_path().c_str(), "a");
            if (!f) return;
            fprintf(f, "%d %lld %lld %d\n", kind, (long long)rows, (long long)cols, R);
            fclose(f);
        }

        // Measure R in {1,2,4} once per (kind, rows, cols) at the current tile
        // width. x = seeded g_natX (deterministic, like r_seed_x), y = g_tuneY
        // (never the real output), events on g_natS. Warm 3 + 3 timed, second
        // round only (the first carries the ~0.12 ms driver floor).
        static int mc_r_measure(int kind, int64_t rows, int64_t cols, int T, const void* dM) {
            // ev_pool_init: the pool is pre-created in reserve_workspaces, but a
            // MC autotune can fire before any r_pick probe ever asked for one.
            if (!tune_buf() || !ev_pool_init(2)) return 1;
            if (rows > (int64_t)NAT_PREALLOC / T) return 1;            // y window
            if ((int64_t)T * cols > (int64_t)g_natXcap) return 1;      // x window
            std::vector<float> hx((size_t)T * cols);
            for (size_t i = 0; i < hx.size(); ++i)
                hx[i] = (float)(((int)i % 97) - 48) * 0.01f;
            cudaMemcpyAsync(g_natX, hx.data(), (size_t)T * cols * 4,
                cudaMemcpyHostToDevice, g_natS);
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return 1; }

            double ms[5] = { 0, 1e30, 0, 0, 0 };   // indexed by R (1,2,4)
            int R_best = 1;
            double t_best = 1e30;
            for (int R = 1; R <= 4; R *= 2) {
                for (int rep = 0; rep < 2; ++rep) {
                    cudaEvent_t a = g_ev[0], b = g_ev[1];
                    for (int w = 0; w < 3; ++w)
                        launch_mc_kernel(kind, dM, g_natX, g_tuneY, (int)rows, (int)cols, T, R, g_natS);
                    cudaEventRecord(a, g_natS);
                    for (int w = 0; w < 3; ++w)
                        launch_mc_kernel(kind, dM, g_natX, g_tuneY, (int)rows, (int)cols, T, R, g_natS);
                    cudaEventRecord(b, g_natS);
                    if (cudaEventSynchronize(b) != cudaSuccess) { cudaGetLastError(); break; }
                    float fms = 1e30f;
                    cudaEventElapsedTime(&fms, a, b);
                    ms[R] = rep ? fms / 3.0 : 0.0;      // discard the cold round
                }
                if (ms[R] > 0.0 && ms[R] < t_best * 0.97) { t_best = ms[R]; R_best = R; }
            }
            const double by = (double)rows * (double)row_bytes_kind(kind, cols);
            char tail[64]; tail[0] = 0;
            if (t_best < 1e29 && by > 0.0) {
                char t2[64]; peak_gbs_tail(by / t_best / 1e6, t2, sizeof t2);
                snprintf(tail, sizeof tail, "%s", t2);
            }
            fprintf(stderr, "gemv mcR: kind=%d rows=%lld cols=%lld T=%d | R1=%.3f R2=%.3f R4=%.3f ms -> R=%d%s\n",
                kind, (long long)rows, (long long)cols, T,
                ms[1], ms[2], ms[4], R_best, tail);
            return (t_best < 1e29) ? R_best : 1;
        }

        static int mc_r_pick(int kind, int64_t rows, int64_t cols, int T, const void* dM) {
            const int forced = mc_r_forced();
            if (forced) return forced;
            static std::map<RKey, int> pick;
            const RKey k(kind, rows, cols);
            auto it = pick.find(k);
            if (it != pick.end()) return it->second;
            mc_r_table_load();
            // P11-G2b: same no-probe-under-capture rule as r_pick.
            const cudaStream_t probe_st[2] = { g_subm, g_natS };
            for (const cudaStream_t ps : probe_st) {
                if (!ps) continue;
                cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(ps, &cs) == cudaSuccess &&
                    cs != cudaStreamCaptureStatusNone) {
                    auto tit = g_mc_r_table.find(k);
                    return (tit != g_mc_r_table.end()) ? tit->second : 1;
                }
            }
            auto tit = g_mc_r_table.find(k);
            int R;
            if (tit != g_mc_r_table.end()) {
                R = tit->second;
            } else {
                R = mc_r_measure(kind, rows, cols, T, dM);
                mc_r_store(kind, rows, cols, R);
            }
            pick[k] = R;
            return R;
        }

        // P5b census: multi_t's per-tile entry. T-kernel paths issue ONE launch
        // for T columns; the fallback issues T. Counters declared at the top.
        static void launch_kind_t(int kind, const void* dM, const float* dX, float* dY,
            int rows, int cols, int R, int T, cudaStream_t st) {
            ++g_lkt_calls;
            // Full tiles only, Q6_K only: ONE instantiation, and every column
            // keeps gemv_q6k_kernel's exact order. Partial tiles and other
            // kinds take the per-column path (still bit-exact).
            if (kind == 0 && gemv_t_wanted() && (T == 2 || T == 4 || T == 8)) {
                launch_mc_kernel(kind, dM, dX, dY, rows, cols, T,
                    mc_r_pick(kind, rows, cols, T, dM), st);
                return;
            }
            // P10d: Q8_0 TRUE multi-column. The kind-5 case below is a T-LOOP:
            // it re-stages s_x and re-reads the weights for every column. This
            // shares ONE weight load across T columns, the Q6_K pattern above.
            // 681.35 MB of the pack (19%), the largest T-loop kind.
            // GATE: gemv_q8MC_selftest, T=2/4/8 x 5 shapes, BIT-EXACT vs the loop.
            // smem 0 -- x is read from global, so no staging and no barriers.
            if (kind == 5 && mc_q8_wanted() && (T == 2 || T == 4 || T == 8)) {
                launch_mc_kernel(kind, dM, dX, dY, rows, cols, T,
                    mc_r_pick(kind, rows, cols, T, dM), st);
                return;
            }
            // P10d: Q5_K TRUE multi-column. Four of its six shapes are
            // 10.8-21.6 MB, OVER the 4 MB L2, and its unpack is ~15-20
            // ops/element (q4k_scale_min x2, four exponent tricks, nibble+high
            // bit) versus Q8_0's 2. So BOTH the redundant read and the redundant
            // unpack are shared here. Q8_0 had neither -- L2-resident at 2.34
            // MB/tensor and a trivial unpack -- and gave only 0.65% of dense.
            // GATE: gemv_q5MC_selftest, T=2/4/8 x 5 shapes, BIT-EXACT vs the loop.
            if (kind == 4 && mc_q5_wanted() && (T == 2 || T == 4 || T == 8)) {
                launch_mc_kernel(kind, dM, dX, dY, rows, cols, T,
                    mc_r_pick(kind, rows, cols, T, dM), st);
                return;
            }
            // BF16: T columns in one launch, bit-exact. cols*4 of shared
            // (10 KB at 2560, 40 KB at 10240) -- under the 48 KB default.
            if (kind == 1 && T >= 2 && (size_t)cols * 4 <= 48u * 1024u) {
                const int wpb = 8;
                const int rr = (R >= 4) ? 4 : (R == 2 ? 2 : 1);
                const int per = wpb * rr;
                dim3 blk(32, wpb), grd((unsigned)((rows + per - 1) / per));
                const size_t smem = (size_t)cols * 4;
                if (rr == 4)
                    gemv_bf16_RT_kernel<4> << <grd, blk, smem, st >> >
                    ((const uint16_t*)dM, dX, dY, rows, cols, T);
                else if (rr == 2)
                    gemv_bf16_RT_kernel<2> << <grd, blk, smem, st >> >
                    ((const uint16_t*)dM, dX, dY, rows, cols, T);
                else
                    gemv_bf16_RT_kernel<1> << <grd, blk, smem, st >> >
                    ((const uint16_t*)dM, dX, dY, rows, cols, T);
                return;
            }
            // P5b: kinds 2/3/4/5/6 get the same T-loop treatment as BF16.
            // Same grid/block/smem as launch_kind, so the per-column arithmetic
            // is unchanged. cols*4 of shared: 2.5 KB at 640, 10 KB at 2560,
            // 24 KB at 6144 -- all under the 48 KB default.
            if (T >= 2 && (size_t)cols * 4 <= 48u * 1024u) {
                const int wpb = 8;
                dim3 blk(32, wpb), grd((unsigned)((rows + wpb - 1) / wpb));
                const size_t smem = (size_t)cols * 4;
                switch (kind) {
                case 2:
                    gemv_q4k_T_kernel << <grd, blk, smem, st >> >
                        ((const block_q4_K*)dM, dX, dY, rows, cols, T); return;
                case 3:
                    gemv_iq4xs_T_kernel << <grd, blk, smem, st >> >
                        ((const block_iq4_xs*)dM, dX, dY, rows, cols, T); return;
                case 4:
                    gemv_q5k_T_kernel << <grd, blk, smem, st >> >
                        ((const block_q5_k*)dM, dX, dY, rows, cols, T); return;
                case 5:
                    gemv_q8_0_T_kernel << <grd, blk, smem, st >> >
                        ((const block_q8_0*)dM, dX, dY, rows, cols, T); return;
                case 6:
                    gemv_iq4_nl_T_kernel << <grd, blk, smem, st >> >
                        ((const block_iq4_nl*)dM, dX, dY, rows, cols, T); return;
                default: break;
                }
            }
            ++g_lkt_fb_calls;
            for (int t = 0; t < T; ++t) {
                launch_kind_r(kind, dM, dX + (size_t)t * cols,
                    dY + (size_t)t * rows, rows, cols, R, st);
                site_note(rows, cols, kind, 1);   // per-column fallback census
                ++g_lkt_fb_cols;
            }
        }

        bool native_gemv_multi_t(int n, const int* slots, const int* kinds,
            const int64_t* rows, const int64_t* cols,
            const float* xs, int64_t xstride, float* const* ys, int T) {
            if (n < 1 || n > 8 || T < 1 || !xs || !ys || !g_natS) return false;
            if (g_agPend && !native_gemv_group_finish()) return false;
            if (g_asPend && !native_gemv_finish()) return false;

            const int64_t C = cols[0];
            if (xstride != C) return false;          // Act gives contiguous T x C
            int64_t sumrows = 0;
            for (int i = 0; i < n; ++i) {
                if (!nat_valid(slots[i], rows[i], cols[i])) return false;
                if (cols[i] != C) return false;
                if (kinds[i] < 0 || kinds[i] > 6) return false;
                if (!nat_kind_cols_ok(kinds[i], C)) return false;
                if (!g_nat[slots[i]].dM || !ys[i]) return false;
                sumrows += rows[i];
            }
            // Tile so the buffers are sized once and never grow mid-run.
            // P10e pipelining: 2-deep software pipeline over tiles. While tile
            // k runs on the GPU, tile k+1 is already enqueued, and tile k-1's
            // output is drained from a PINNED host sink (real async D2H) with
            // a plain memcpy to the caller's pageable ys. Every kernel and its
            // inputs are bitwise identical to the old per-tile-sync path; only
            // host staging and sync placement change. Event on a buffer is
            // recorded after its D2H, so event completion == output in sink.
            const int TILE = gemv_t_tile();
            const size_t xper = (size_t)TILE * (size_t)C;
            const size_t yper = (size_t)TILE * (size_t)sumrows;
            bool pipe = gemv_pipe_wanted();
            if (pipe && !mt_stage(2 * yper)) pipe = false;   // fall back, do not fail
            if (!mt_buf(pipe ? 2 * xper : xper, pipe ? 2 * yper : yper)) return false;

            int Rs[8];
            for (int i = 0; i < n; ++i)
                Rs[i] = r_pick(kinds[i], rows[i], cols[i], g_nat[slots[i]].dM);

            typedef std::chrono::nanoseconds ns_t;
            const int ntile = (T + TILE - 1) / TILE;
            int64_t offP[2][8];
            auto issue = [&](int ti, int buf) -> bool {
                const int t0 = ti * TILE;
                const int nt = (T - t0 < TILE) ? (T - t0) : TILE;
                int64_t a = 0;
                for (int i = 0; i < n; ++i) { offP[buf][i] = a; a += rows[i] * nt; }

                const auto h0 = std::chrono::steady_clock::now();
                if (cudaMemcpyAsync(g_mtX + (size_t)buf * xper, xs + (size_t)t0 * C,
                    (size_t)nt * C * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess)
                    return false;
                const auto h1 = std::chrono::steady_clock::now();

                for (int i = 0; i < n; ++i)
                    launch_kind_t(kinds[i], g_nat[slots[i]].dM, g_mtX + (size_t)buf * xper,
                        g_mtY + (size_t)buf * yper + offP[buf][i],
                        (int)rows[i], (int)C, Rs[i], nt, g_natS);
                if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
                const auto h2 = std::chrono::steady_clock::now();

                for (int i = 0; i < n; ++i) {
                    // pipe: async D2H into the pinned sink, drained after the
                    // event. !pipe: straight into the caller's pageable ys,
                    // exactly the old behavior (no sink required).
                    float* dst = pipe ? g_mtYP + (size_t)buf * yper + offP[buf][i]
                        : ys[i] + (size_t)t0 * rows[i];
                    if (cudaMemcpyAsync(dst,
                        g_mtY + (size_t)buf * yper + offP[buf][i],
                        (size_t)nt * rows[i] * 4, cudaMemcpyDeviceToHost, g_natS) != cudaSuccess)
                        return false;
                }
                if (pipe && cudaEventRecord(g_mtEv[buf], g_natS) != cudaSuccess) return false;
                const auto h3 = std::chrono::steady_clock::now();

                g_ns_h2d += std::chrono::duration_cast<ns_t>(h1 - h0).count();
                g_ns_launch += std::chrono::duration_cast<ns_t>(h2 - h1).count();
                g_ns_d2h += std::chrono::duration_cast<ns_t>(h3 - h2).count();
                g_direct_calls += (int64_t)n * nt;
                ++g_group_calls;
                ++g_mt_tiles;
                g_mt_launch_ns += (uint64_t)std::chrono::duration_cast<ns_t>(h2 - h1).count();
                return true;
            };
            auto harvest = [&](int ti, int buf) {
                if (!pipe) return;   // !pipe already wrote straight into ys
                const int t0 = ti * TILE;
                const int nt = (T - t0 < TILE) ? (T - t0) : TILE;
                for (int i = 0; i < n; ++i)
                    memcpy(ys[i] + (size_t)t0 * rows[i],
                        g_mtYP + (size_t)buf * yper + offP[buf][i],
                        (size_t)nt * rows[i] * 4);
            };

            if (!pipe) {
                for (int ti = 0; ti < ntile; ++ti) {
                    const auto s0 = std::chrono::steady_clock::now();
                    if (!issue(ti, 0)) return false;
                    if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
                    const auto s1 = std::chrono::steady_clock::now();
                    g_ns_sync += std::chrono::duration_cast<ns_t>(s1 - s0).count();
                    harvest(ti, 0);
                }
                return true;
            }

            for (int ti = 0; ti < ntile; ++ti) {
                if (ti >= 2) {
                    const int pb = (ti - 2) & 1;
                    if (cudaEventSynchronize(g_mtEv[pb]) != cudaSuccess) { cudaGetLastError(); return false; }
                    harvest(ti - 2, pb);
                }
                if (!issue(ti, ti & 1)) return false;
            }
            for (int ti = ntile - 2; ti < ntile; ++ti) {
                if (ti < 0) continue;
                const int pb = ti & 1;
                if (cudaEventSynchronize(g_mtEv[pb]) != cudaSuccess) { cudaGetLastError(); return false; }
                harvest(ti, pb);
            }
            return true;
        }

        // ================= P6e: dequant writers + cuBLAS GEMM =================
        // Element mappings transcribed from the GEMV kernels above. For a
        // linear element index c within a row:
        //   Q6_K   : b=c>>8, e=c&255, lane=e&31, k=e>>5, h=k>>2, g=k&3, is=(e>>4)&1
        //   Q4_K   : b=c>>8, k=(c&255)>>5, lane=c&31
        //   IQ4_XS : b=c>>8, ib=(c&255)>>5, lane=c&31, j=lane&15, hi=lane>=16
        //   Q5_K   : b=c>>8, g=(c&255)>>6, r=c&63, l=r&31, half=r>>5
        //   Q8_0   : b=c>>5, j=c&31
        //   IQ4_NL : b=c>>5, e=c&31, j=e&15, hi=e>=16
        //   BF16   : raw uint16 << 16
        // The weight EXPRESSION SHAPE is kept identical to the GEMV so the
        // fp32 value before the FP16 store is the same. The I2F exponent
        // trick used in the GEMVs is exact over these ranges, so plain
        // casts give identical floats. The ONLY new rounding is __float2half.
        __global__ void gt_deq_kernel(int kind, const void* __restrict__ M,
            __half* __restrict__ out, int64_t rows, int64_t cols) {
            const int64_t total = rows * cols;
            const int64_t stride = (int64_t)gridDim.x * blockDim.x;
            const int nb256 = (int)(cols / 256);
            const int nb32 = (int)(cols / 32);
            for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
                idx < total; idx += stride) {
                const int64_t row = idx / cols;
                const int c = (int)(idx - row * cols);
                float w = 0.0f;
                if (kind == 0) {                                  // Q6_K
                    const block_q6_K* b6 = (const block_q6_K*)M + row * nb256 + (c >> 8);
                    const int e = c & 255, lane = e & 31, k = e >> 5;
                    const int h = k >> 2, g = k & 3, is = (e >> 4) & 1;
                    const uint8_t qb = b6->ql[lane + 32 * (2 * h + (g & 1))];
                    const uint8_t hb = b6->qh[lane + 32 * h];
                    const int nib = (g < 2) ? (qb & 0x0F) : (qb >> 4);
                    const int q6 = nib | (((hb >> (2 * g)) & 3) << 4);
                    const int s8 = (int)b6->scales[8 * h + is + 2 * g];
                    const float d = __half2float(__ushort_as_half(b6->d));
                    w = (d * (float)s8) * (float)(q6 - 32);
                }
                else if (kind == 1) {                             // BF16
                    const uint32_t u = ((uint32_t)((const uint16_t*)M)[row * cols + c]) << 16;
                    memcpy(&w, &u, 4);
                }
                else if (kind == 2) {                             // Q4_K
                    const block_q4_K* bk = (const block_q4_K*)M + row * nb256 + (c >> 8);
                    const int lane = c & 31, k = (c & 255) >> 5;
                    const uint8_t bb = (k < 2) ? bk->qs[lane]
                        : (k < 4) ? bk->qs[lane + 32]
                        : (k < 6) ? bk->qs[lane + 64]
                        : bk->qs[lane + 96];
                    const int nib = (k & 1) ? (bb >> 4) : (bb & 0x0F);
                    int sc, m; q4k_scale_min(k, bk->scales, sc, m);
                    const float d = __half2float(__ushort_as_half(bk->d));
                    const float dm = __half2float(__ushort_as_half(bk->dmin));
                    w = (d * (float)sc) * (float)nib - (dm * (float)m);
                }
                else if (kind == 3) {                             // IQ4_XS
                    const block_iq4_xs* bx = (const block_iq4_xs*)M + row * nb256 + (c >> 8);
                    const int lane = c & 31, ib = (c & 255) >> 5;
                    const int j = lane & 15; const bool hi = (lane >= 16);
                    const int lo = (bx->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F;
                    const int ls = lo | (((bx->scales_h >> (2 * ib)) & 3) << 4);
                    const float d = __half2float(__ushort_as_half(bx->d));
                    const float dl = d * (float)(ls - 32);
                    const uint8_t q = bx->qs[16 * ib + j];
                    const int nib = hi ? (q >> 4) : (q & 0x0F);
                    w = dl * (float)c_iq4nl_values[nib];
                }
                else if (kind == 4) {                             // Q5_K
                    const block_q5_k* bk = (const block_q5_k*)M + row * nb256 + (c >> 8);
                    const int r = c & 63, g = (c & 255) >> 6;
                    const int l = r & 31, half = r >> 5;
                    int sc, m; q4k_scale_min(2 * g + half, bk->scales, sc, m);
                    const float d = __half2float(__ushort_as_half(bk->d));
                    const float dm = __half2float(__ushort_as_half(bk->dmin));
                    const float d1 = d * (float)sc, m1 = dm * (float)m;
                    const uint8_t qb = bk->qs[32 * g + l];
                    const int nib4 = half ? (qb >> 4) : (qb & 0x0F);
                    const int hi_bit = (bk->qh[l] >> (2 * g + half)) & 1;
                    const int q5 = nib4 + hi_bit * 16;
                    w = d1 * (float)q5 - m1;
                }
                else if (kind == 5) {                             // Q8_0
                    const block_q8_0* bk = (const block_q8_0*)M + row * nb32 + (c >> 5);
                    const float d = __half2float(__ushort_as_half(bk->d));
                    w = d * (float)bk->qs[c & 31];
                }
                else {                                            // IQ4_NL
                    const block_iq4_nl* bk = (const block_iq4_nl*)M + row * nb32 + (c >> 5);
                    const int e = c & 31, j = e & 15; const bool hi = (e >= 16);
                    const float d = __half2float(__ushort_as_half(bk->d));
                    const uint8_t q = bk->qs[j];
                    const int nib = hi ? (q >> 4) : (q & 0x0F);
                    w = d * (float)c_iq4nl_values[nib];
                }
                out[idx] = __float2half(w);
            }
        }

        __global__ void gt_cvt_kernel(const float* __restrict__ s,
            __half* __restrict__ d, size_t n) {
            const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) d[i] = __float2half(s[i]);
        }

        // Scratch. NOT g_natX/g_natY: those are baked into captured HC
        // graphs and nat_xy() invalidates every graph on growth. These are
        // private to this path, so growth is safe mid-run.
        static __half* g_gtW = nullptr;  static size_t g_gtWcap = 0;   // FP16 weights
        // A4: fp32 X exists only as H2D slice staging (elements). The GEMM
        // input is g_gtXf (fp16) exactly as in Strata's layout.
        static const size_t GT_X32_STAGE = 4ull << 20;   // 4M floats = 16 MB
        static float* g_gtX32 = nullptr; static size_t g_gtX32cap = 0;
        static __half* g_gtXf = nullptr;  static size_t g_gtXfcap = 0;
        static float* g_gtY = nullptr;  static size_t g_gtYcap = 0;   // device out
        static float* g_gtHy = nullptr;  static size_t g_gtHycap = 0;   // pinned landing
        static cublasHandle_t g_gt_cublas = nullptr;

        static bool gt_buf(size_t nw, size_t nx, size_t ny, size_t nh) {
            if (nw > g_gtWcap) {
                if (g_ws_pinned) { ws_refused("gt_buf W"); return false; }
                if (g_gtW) cudaFree(g_gtW);
                g_gtW = nullptr; g_gtWcap = 0;
                if (cudaMalloc(&g_gtW, nw * 2) != cudaSuccess) { cudaGetLastError(); return false; }
                g_gtWcap = nw;
            }
            // A4: the fp32 X original is H2D staging ONLY (the GEMM reads the
            // fp16 mirror) - Strata's layout has no fp32 GEMM input at all.
            // Keep just a fixed-size slice staging; the upload loop feeds it.
            const size_t nx32 = (nx < GT_X32_STAGE) ? nx : GT_X32_STAGE;
            if (nx32 > g_gtX32cap) {
                if (g_ws_pinned) { ws_refused("gt_buf X"); return false; }
                if (g_gtX32) cudaFree(g_gtX32);
                g_gtX32 = nullptr; g_gtX32cap = 0;
                if (cudaMalloc(&g_gtX32, nx32 * 4) != cudaSuccess) { cudaGetLastError(); return false; }
                g_gtX32cap = nx32;
            }
            if (nx > g_gtXfcap) {
                if (g_ws_pinned) { ws_refused("gt_buf Xf"); return false; }
                if (g_gtXf) cudaFree(g_gtXf);
                g_gtXf = nullptr; g_gtXfcap = 0;
                if (cudaMalloc(&g_gtXf, nx * 2) != cudaSuccess) { cudaGetLastError(); return false; }
                g_gtXfcap = nx;
            }
            if (ny > g_gtYcap) {
                if (g_ws_pinned) { ws_refused("gt_buf Y"); return false; }
                if (g_gtY) cudaFree(g_gtY);
                g_gtY = nullptr; g_gtYcap = 0;
                if (cudaMalloc(&g_gtY, ny * 4) != cudaSuccess) { cudaGetLastError(); return false; }
                g_gtYcap = ny;
            }
            if (nh > g_gtHycap) {
                if (g_ws_pinned) { ws_refused("gt_buf Hy"); return false; }
                if (g_gtHy) cudaFreeHost(g_gtHy);
                g_gtHy = nullptr; g_gtHycap = 0;
                if (cudaHostAlloc(&g_gtHy, nh * 4, cudaHostAllocDefault) != cudaSuccess) {
                    cudaGetLastError(); return false;
                }
                g_gtHycap = nh;
            }
            return true;
        }

        static bool gemm_t_wanted() {
            static int v = -1;
            // DEFAULT ON 2026-12-03. Gate: 32/32 greedy MATCH vs llama.cpp
            // gold on the 3416-token prompt -- the first exact match this
            // engine has produced at that length. The step-22 divergence
            // (3766 vs 11173) present in every prior run is GONE.
            // dense -22.1%/chunk, d2h -50%, prefill 244.0 -> 227.5 s.
            // FNX_GEMM_T=0 restores the bit-exact native path.
            if (v < 0) { const char* e = getenv("FNX_GEMM_T"); v = (e && e[0] == '0') ? 0 : 1; }
            return v != 0;
        }

        bool native_gemm_t(int n, const int* slots, const int* kinds,
            const int64_t* rows, const int64_t* cols,
            const float* xs, int64_t xstride, float* const* ys, int T) {
            if (!gemm_t_wanted()) return false;
            if (n < 1 || n > 8 || T < 2 || !xs || !ys || !g_natS) return false;
            if (g_agPend && !native_gemv_group_finish()) return false;
            if (g_asPend && !native_gemv_finish()) return false;

            const int64_t C = cols[0];
            if (xstride != C) return false;
            int64_t maxrows = 0, sumrows = 0;
            for (int i = 0; i < n; ++i) {
                if (!nat_valid(slots[i], rows[i], cols[i])) return false;
                if (cols[i] != C) return false;
                if (kinds[i] < 0 || kinds[i] > 6) return false;
                if (!nat_kind_cols_ok(kinds[i], C)) return false;
                if (!g_nat[slots[i]].dM || !ys[i]) return false;
                if (rows[i] > maxrows) maxrows = rows[i];
                sumrows += rows[i];
            }
            // Floors cover every current group (GDN 10240+6144, QSA
            // 12288+512+512) so the buffers are sized ONCE, not per group.
            // MEASURED maxima across the two converted groups:
            //   GDN qkv+gate rows {10240,6144} sum 16384
            //   QSA q+k+v    rows {12288,512,512} sum 13312
            // The old 16384/32768 floors over-allocated ~29 MB of VRAM and
            // 34 MB of pinned host, which pushed moe_cache_build from
            // cap-bound (3.22 GB) to reserve-bound (3.10 GB) and left
            // decode vramFree at 0.12 GB instead of 0.25.
            // MEASURED: forcing mr=12288 regardless of C allocated
            // 12288*6144*2 = 151 MB for g_gtW when the group's real max rows
            // is 2560 (31.5 MB). Device scratch 96 -> 195 MB drove decode
            // vramFree to 0.05 and once 0.00 GB. Size by ELEMENT COUNT with
            // floors that cover the largest REAL need of any current group:
            //   cur groups   maxrows 12288, C 2560 -> 31.5M weights
            //   attn_output  maxrows  2560, C 6144 -> 15.7M weights
            //   x            T 512 * C 6144        ->  3.15M
            //   y            maxrows 12288 * T 512 ->  6.29M
            //   landing      sumrows 16384 * T 512 ->  8.39M
            const size_t nw = (size_t)maxrows * (size_t)C;
            const size_t nx = (size_t)T * (size_t)C;
            const size_t ny = (size_t)maxrows * (size_t)T;
            const size_t nh = (size_t)sumrows * (size_t)T;
            if (!gt_buf(nw < 31457280u ? 31457280u : nw,
                nx < 3145728u ? 3145728u : nx,
                ny < 6291456u ? 6291456u : ny,
                nh < 8388608u ? 8388608u : nh)) return false;

            if (!g_gt_cublas) {
                if (cublasCreate(&g_gt_cublas) != CUBLAS_STATUS_SUCCESS) {
                    g_gt_cublas = nullptr; return false;
                }
            }
            if (cublasSetStream(g_gt_cublas, g_natS) != CUBLAS_STATUS_SUCCESS) return false;

            const float alpha = 1.0f, beta = 0.0f;
            typedef std::chrono::nanoseconds ns_t;
            const auto t0 = std::chrono::steady_clock::now();
            // A4: upload + convert in GT_X32_STAGE slices. Bit-identical to
            // the old full-size path (same kernel, same stream order), but
            // the fp32 original never exists at full T - the device holds
            // only the fp16 mirror plus a 16 MB staging slice.
            const size_t xstage = (nx < GT_X32_STAGE) ? nx : GT_X32_STAGE;
            for (size_t xoff = 0; xoff < nx; xoff += xstage) {
                const size_t xcnt = (nx - xoff < xstage) ? (nx - xoff) : xstage;
                if (cudaMemcpyAsync(g_gtX32, xs + xoff, xcnt * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                    cudaGetLastError(); return false;
                }
                gt_cvt_kernel << <(int)((xcnt + 255) / 256), 256, 0, g_natS >> > (g_gtX32, g_gtXf + xoff, xcnt);
                if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            }
            const auto t1 = std::chrono::steady_clock::now();

            // ONE-TIME warm-up on the REAL first shape. The first
            // cublasGemmEx on a fresh handle loads/selects the kernel
            // library: measured ~83 ms, independent of T and shape. Doing
            // it here keeps that out of the steady-state stage timers.
            static bool warmed = false;
            if (!warmed) {
                const int64_t nw0 = rows[0] * C;
                const int db0 = (int)((nw0 + 255) / 256);
                gt_deq_kernel << <db0, 256, 0, g_natS >> > (
                    kinds[0], g_nat[slots[0]].dM, g_gtW, rows[0], C);
                for (int rep = 0; rep < 2; ++rep)
                    cublasGemmEx(g_gt_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        (int)rows[0], (int)T, (int)C,
                        &alpha, g_gtW, CUDA_R_16F, (int)C,
                        g_gtXf, CUDA_R_16F, (int)C,
                        &beta, g_gtY, CUDA_R_32F, (int)rows[0],
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
                warmed = true;
                LOGI("gemm_t: warm-up done (rows=%lld cols=%lld T=%d)",
                    (long long)rows[0], (long long)C, T);
            }

            int64_t off[8];
            { int64_t a = 0; for (int i = 0; i < n; ++i) { off[i] = a; a += rows[i] * T; } }

            // P1b: split dequant GPU time from GEMM GPU time. Host timers cannot
            // do this -- both launches are async and land in the same bucket.
            // Three events per tensor: before deq, after deq, after gemm.
            static cudaEvent_t evA[8], evB[8], evC[8];
            static bool ev_ok = false;
            static double gt_deq_ms = 0.0, gt_gemm_ms = 0.0;
            static int64_t gt_deq_elems = 0;
            const bool timing = (getenv("FNX_GT_SPLIT") != nullptr);
            if (timing && !ev_ok) {
                ev_ok = true;
                for (int i = 0; i < 8; ++i) {
                    if (cudaEventCreate(&evA[i]) != cudaSuccess) ev_ok = false;
                    if (cudaEventCreate(&evB[i]) != cudaSuccess) ev_ok = false;
                    if (cudaEventCreate(&evC[i]) != cudaSuccess) ev_ok = false;
                }
                if (!ev_ok) cudaGetLastError();
            }
            const bool split = timing && ev_ok;
            for (int i = 0; i < n; ++i) {
                const int64_t nw = rows[i] * C;
                const int db = (int)((nw + 255) / 256);
                if (split) cudaEventRecord(evA[i], g_natS);
                gt_deq_kernel << <db, 256, 0, g_natS >> > (
                    kinds[i], g_nat[slots[i]].dM, g_gtW, rows[i], C);
                if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
                if (split) { cudaEventRecord(evB[i], g_natS); gt_deq_elems += nw; }
                // Row-major W[rows x C] == col-major [C x rows], ld=C.
                // Row-major X[T x C]    == col-major [C x T],    ld=C.
                // C col-major [rows x T], ld=rows == row-major [T x rows],
                // which is the layout the caller's Act expects.
                if (cublasGemmEx(g_gt_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    (int)rows[i], (int)T, (int)C,
                    &alpha, g_gtW, CUDA_R_16F, (int)C,
                    g_gtXf, CUDA_R_16F, (int)C,
                    &beta, g_gtY, CUDA_R_32F, (int)rows[i],
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) return false;
                if (split) cudaEventRecord(evC[i], g_natS);
                // Same stream: this D2H completes before tensor i+1
                // overwrites g_gtW / g_gtY. Pinned, so truly async.
                if (cudaMemcpyAsync(g_gtHy + off[i], g_gtY,
                    (size_t)(rows[i] * T) * 4, cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) {
                    cudaGetLastError(); return false;
                }
            }
            const auto t2 = std::chrono::steady_clock::now();
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
            const auto t3 = std::chrono::steady_clock::now();
            for (int i = 0; i < n; ++i)
                memcpy(ys[i], g_gtHy + off[i], (size_t)(rows[i] * T) * 4);
            const auto t4 = std::chrono::steady_clock::now();

            if (split) {
                for (int i = 0; i < n; ++i) {
                    float a = 0.0f, b = 0.0f;
                    if (cudaEventElapsedTime(&a, evA[i], evB[i]) == cudaSuccess) gt_deq_ms += a;
                    if (cudaEventElapsedTime(&b, evB[i], evC[i]) == cudaSuccess) gt_gemm_ms += b;
                }
                static int64_t reps = 0;
                if ((++reps % 256) == 0) {
                    fprintf(stderr,
                        "  gt split: deq %.1f ms (%.2f Gelem, %.1f Gelem/s) | "
                        "gemm %.1f ms | deq share %.1f%%\n",
                        gt_deq_ms, (double)gt_deq_elems / 1e9,
                        (double)gt_deq_elems / 1e6 / (gt_deq_ms > 0 ? gt_deq_ms : 1),
                        gt_gemm_ms,
                        100.0 * gt_deq_ms / (gt_deq_ms + gt_gemm_ms > 0 ? gt_deq_ms + gt_gemm_ms : 1));
                }
            }
            g_ns_h2d += std::chrono::duration_cast<ns_t>(t1 - t0).count();
            g_ns_launch += std::chrono::duration_cast<ns_t>(t2 - t1).count();
            g_ns_sync += std::chrono::duration_cast<ns_t>(t3 - t2).count();
            g_ns_d2h += std::chrono::duration_cast<ns_t>(t4 - t3).count();
            g_direct_calls += (int64_t)n * T;
            ++g_group_calls;
            ++g_gt_calls;
            g_gt_launches += (uint64_t)(2 * n);   // gt_deq_kernel + cublasGemmEx per tensor
            g_gt_launch_ns += (uint64_t)std::chrono::duration_cast<ns_t>(t2 - t1).count();
            return true;
        }

        int64_t iq4nl_row_bytes(int64_t cols) {
            if (cols <= 0 || (cols % QK4_NL) != 0) return -1;
            return (cols / QK4_NL) * (int64_t)sizeof(block_iq4_nl);
        }
        bool iq4nl_upload(int slot, const void* M, int64_t rows, int64_t cols) {
            const int64_t rb = iq4nl_row_bytes(cols);
            if (!nat_valid(slot, rows, cols) || rb < 0 || !M) return false;
            return nat_upload(slot, M, (size_t)rows * (size_t)rb);
        }

        void native_shutdown() {
            graphs_invalidate_all();
            for (int i = 0; i < NATIVE_MAX_SLOTS; ++i)
                if (g_nat[i].dM) { cudaFree(g_nat[i].dM); g_nat[i].dM = nullptr; g_nat[i].capM = 0; }
            if (g_natX) { cudaFree(g_natX); g_natX = nullptr; g_natXcap = 0; }
            if (g_natY) { cudaFree(g_natY); g_natY = nullptr; g_natYcap = 0; }
            if (g_tuneY) { cudaFree(g_tuneY); g_tuneY = nullptr; }
            if (g_pinX) { cudaFreeHost(g_pinX); g_pinX = nullptr; g_pinXcap = 0; }
            if (g_pinY) { cudaFreeHost(g_pinY); g_pinY = nullptr; g_pinYcap = 0; }
            if (g_asPend) native_gemv_finish();   // drain before freeing its buffers
            if (g_dCur) { cudaFree(g_dCur); g_dCur = nullptr; }
            g_dCurT = 0; g_dCurE = 0;
            if (g_asX) { cudaFreeHost(g_asX); g_asX = nullptr; }
            if (g_asY) { cudaFreeHost(g_asY); g_asY = nullptr; }   // cudaHostAlloc -> cudaFreeHost
            g_asDst = nullptr; g_asDstN = 0;
            if (g_natS) { cudaStreamDestroy(g_natS); g_natS = nullptr; }
        }

        // ================= resident MoE down cache + batched kernel =================
        // One slab, bump-allocated, no eviction: residency is fixed for the session so
        // results are reproducible run-to-run. blockIdx.y = expert, blockIdx.x = rows/8.
        // P11-G window graph: ncols/dsts are DEVICE plan fields (null = the
        // proven host-driven path: every row active, identity destinations).
        // ncols bounds the active entries (fixed grid, blocks beyond it
        // return); dsts maps entry e to its row in the shared parts buffer
        // (Strata's p_dst indirection in native_expert_grouped). Reading them
        // from device memory is capture-legal: the plan is in device memory
        // before the wait node is passed.
        __global__ void moe_down_kernel(const size_t* __restrict__ boff,
            const float* __restrict__ x,
            float* __restrict__ y,
            int rows, int cols, int kind,
            const int* __restrict__ ncols, const int* __restrict__ dsts) {
            extern __shared__ float s_x[];
            const int e = blockIdx.y;
            if (ncols && e >= *ncols) return;
            const int d = dsts ? dsts[e] : e;
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            const float* xe = x + (size_t)d * cols;
            for (int i = tid; i < cols; i += nth) s_x[i] = xe[i];
            __syncthreads();

            const int row = blockIdx.x * blockDim.y + threadIdx.y;
            if (row >= rows) return;
            const int lane = threadIdx.x;
            const size_t rb = (kind == 0) ? (size_t)(cols / 32) * 18 : (size_t)(cols / 64) * 18;
            const uint8_t* rp = (const uint8_t*)boff[e] + (size_t)row * rb;

            float acc = 0.0f;
            if (kind == 0) {
                const int nb = cols / 32;
                const int  j = lane & 15;
                const bool hi = (lane >= 16);
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = rp + (size_t)b * 18;
                    const float d = __half2float(__ushort_as_half(*(const uint16_t*)p));
                    const uint8_t q = p[2 + j];
                    const int nib = hi ? (q >> 4) : (q & 0x0F);
                    float t = (float)c_iq4nl_values[nib] * s_x[b * 32 + lane];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        t += __shfl_down_sync(0xffffffffu, t, off);
                    if (lane == 0) acc += d * t;
                }
            }
            else {
                const int nb = cols / 64;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = rp + (size_t)b * 18;
                    const float d = __half2float(__ushort_as_half(*(const uint16_t*)p));
                    float t = 0.0f;
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int idx = k * 32 + lane;              // 0..63
                        const int q = (p[2 + idx / 4] >> ((idx % 4) * 2)) & 3;
                        t += (float)(q - 1) * s_x[b * 64 + idx];
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        t += __shfl_down_sync(0xffffffffu, t, off);
                    if (lane == 0) acc += d * t;
                }
            }
            if (lane == 0) y[(size_t)d * rows + row] = acc;
        }

        // ================= P5c: down projection, ONE reduction per row =================
        // moe_down_kernel does a FULL 5-step warp reduction inside every 32-value
        // block: cols=640 -> nb=20 -> 100 serially-dependent shuffles per row.
        // At ~10-20 cycles of dependent-shuffle latency that is 1000-2000 cycles
        // per row of pure reduction. The gu kernel already does this correctly:
        // accumulate per-lane across all blocks, reduce ONCE at the end.
        //
        // Not bit-exact vs moe_down_kernel, by construction:
        //   old: sum_b d_b * (sum_lane v_b,lane)
        //   new: sum_lane (sum_b d_b * v_b,lane)
        // Equal in exact arithmetic; different fp32 rounding, and d now multiplies
        // BEFORE the lane reduction. Same class of deviation the GPU MoE path
        // already carries against the CPU fp64 reference (self-check tol 2e-5).
        // Gate: 32/32 greedy ids + self-check + KL. NOT memcmp.
        //
        // The old kernel is left intact and reachable via FNX_MOE_DOWN_ONCE=0.
        __global__ void moe_down_once_kernel(const size_t* __restrict__ boff,
            const float* __restrict__ x,
            float* __restrict__ y,
            int rows, int cols, int kind) {
            extern __shared__ float s_x[];
            const int e = blockIdx.y;
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            const float* xe = x + (size_t)e * cols;
            for (int i = tid; i < cols; i += nth) s_x[i] = xe[i];
            __syncthreads();

            const int row = blockIdx.x * blockDim.y + threadIdx.y;
            if (row >= rows) return;
            const int lane = threadIdx.x;
            const size_t rb = (kind == 0) ? (size_t)(cols / 32) * 18
                : (size_t)(cols / 64) * 18;
            const uint8_t* rp = (const uint8_t*)boff[e] + (size_t)row * rb;

            float acc = 0.0f;
            if (kind == 0) {                                  // IQ4_NL
                const int nb = cols / 32;
                const int  j = lane & 15;
                const bool hi = (lane >= 16);
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = rp + (size_t)b * 18;
                    const float d = __half2float(__ushort_as_half(*(const uint16_t*)p));
                    const uint8_t q = p[2 + j];
                    const int nib = hi ? (q >> 4) : (q & 0x0F);
                    // (d * value) * x -- same weight-expression shape as the gu kernel
                    acc += (d * (float)c_iq4nl_values[nib]) * s_x[b * 32 + lane];
                }
            }
            else {                                            // 2-bit, 64/block
                const int nb = cols / 64;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* p = rp + (size_t)b * 18;
                    const float d = __half2float(__ushort_as_half(*(const uint16_t*)p));
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int idx = k * 32 + lane;        // 0..63
                        const int q = (p[2 + idx / 4] >> ((idx % 4) * 2)) & 3;
                        acc += (d * (float)(q - 1)) * s_x[b * 64 + idx];
                    }
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane == 0) y[(size_t)e * rows + row] = acc;
        }

        // P3b: Segmented cache. N disjoint 256 MiB segments instead of one
        // giant slab. Allows fail-closed shrinking (freeing empty tail segments)
        // for prefill VRAM lending in P6c. g_moe_off now stores ABSOLUTE device
        // pointers (cast to size_t) instead of byte offsets.
        // A3 (row 1.3, 2026-12-30): the segments are now the SAME 256 MiB
        // physical allocations (count and size unchanged - the 10 x 256 MiB
        // geometry is the WDDM-known-good one), but they are mapped behind
        // ONE contiguous virtual address range, exactly Strata's segmented
        // arena (#533, expert_cache.cpp:323-470). Why: the A3 prefill region
        // carves the chunk's ws out of the LENT cache tail, and the GDN
        // chain scratch (~560 MB at a 2304-token chunk) is larger than one
        // segment - with disjoint cudaMallocs no address run can serve it.
        // With contiguous VA, moe_scratch_alloc may span a free segment tail
        // plus whole following empty segments. Decode is unaffected: every
        // consumer (g_moe_off, graphs, batched copies) uses absolute device
        // addresses, and VMM-mapped memory is ordinary device memory.
        // If the driver offers no VMM, moe_down_init falls back to the
        // legacy disjoint-cudaMalloc geometry (g_moe_contig = false).
        static constexpr size_t MOE_SEG_SIZE = 256ull * 1024 * 1024;
        struct MoeSeg { void* ptr = nullptr; size_t used = 0; unsigned long long h = 0; };
        static std::vector<MoeSeg> g_moe_segs;
        // The reserved address range (segments map at va + i*MOE_SEG_SIZE).
        // One extra segment slot stays UNMAPPED: the gate self-test maps a
        // real segment there without growing the reservation.
        static uint64_t g_moe_va = 0;
        static size_t   g_moe_va_bytes = 0;
        static bool     g_moe_contig = false;
        static std::vector<size_t> g_moe_off;
        static size_t* g_moe_boff = nullptr;
        static float* g_moe_bx = nullptr; static size_t g_moe_bxcap = 0;
        static float* g_moe_by = nullptr; static size_t g_moe_bycap = 0;
        static int64_t  g_moe_calls = 0;

        // Scratch for the full-expert (gate+up+down) path. Declared HERE because
        // moe_down_shutdown() below frees them; declaration must precede use.
        static float* g_moe_x = nullptr; static size_t g_moe_xcap = 0;
        static float* g_moe_g = nullptr;
        static float* g_moe_u = nullptr;
        static float* g_moe_h = nullptr; static size_t g_moe_fcap = 0;
        static float* g_moe_o = nullptr; static size_t g_moe_ocap = 0;
        static size_t* g_moe_boff3 = nullptr;
        static bool    g_moe_pending = false;

        // VRAM census: free/total at a named point. The DELTA between two
        // marks is the bytes that stage allocated -- no element-size guessing.
        void vram_mark(const char* tag) {
            size_t f = 0, t = 0;
            const cudaError_t e = cudaMemGetInfo(&f, &t);
            if (e != cudaSuccess) {
                fprintf(stderr, "vram: %-28s QUERY FAILED %s\n", tag,
                    cudaGetErrorString(e));
                cudaGetLastError();
                return;
            }
            fprintf(stderr, "vram: %-28s free %7.1f MB  total %7.1f MB\n",
                tag, (double)f / 1e6, (double)t / 1e6);
        }

        bool native_mem_info(size_t& fb, size_t& tb) {
            if (!nat_init()) {
                fprintf(stderr, "native_mem_info: nat_init failed (%s)\n",
                    cudaGetErrorString(cudaGetLastError()));
                return false;
            }
            cudaError_t e = cudaMemGetInfo(&fb, &tb);
            if (e != cudaSuccess) {
                fprintf(stderr, "native_mem_info: cudaMemGetInfo failed (%s)\n",
                    cudaGetErrorString(e));
                cudaGetLastError();
                return false;
            }
            return true;
        }

        int64_t moe_down_slice_bytes(int kind, int64_t rows, int64_t cols) {
            if (rows <= 0 || cols <= 0) return -1;
            if (kind == 0) { if (cols % 32) return -1; return rows * (cols / 32) * 18; }
            if (kind == 1) { if (cols % 64) return -1; return rows * (cols / 64) * 18; }
            return -1;
        }

        // ================= P3b fault injection (gate test only) =================
        // Counts ONLY the 256 MiB segment cudaMalloc/cudaFree calls, so the
        // FNX_MOE_MALLOC_FAIL / FNX_MOE_FREE_FAIL indices are deterministic.
        // Unset => -1 => never injects => production path is byte-identical.
        static int  g_fi_malloc_fail_at = -1;
        static int  g_fi_free_fail_at = -1;
        static int  g_fi_malloc_calls = 0;
        static int  g_fi_free_calls = 0;
        static bool g_moe_cache_valid = true;

        static void fi_read_env() {
            static bool done = false;
            if (done) return;
            done = true;
            if (const char* e = getenv("FNX_MOE_MALLOC_FAIL")) g_fi_malloc_fail_at = atoi(e);
            if (const char* e = getenv("FNX_MOE_FREE_FAIL"))   g_fi_free_fail_at = atoi(e);
        }
        static bool moe_seg_malloc(void** p, size_t bytes) {
            fi_read_env();
            ++g_fi_malloc_calls;
            if (g_fi_malloc_fail_at > 0 && g_fi_malloc_calls == g_fi_malloc_fail_at) {
                *p = nullptr; return false;                       // injected refill failure
            }
            if (cudaMalloc(p, bytes) != cudaSuccess) { *p = nullptr; return false; }
            return true;
        }
        static bool moe_seg_free(void* p) {
            fi_read_env();
            if (!p) return true;
            ++g_fi_free_calls;
            if (g_fi_free_fail_at > 0 && g_fi_free_calls == g_fi_free_fail_at)
                return false;                                     // injected release failure
            return cudaFree(p) == cudaSuccess;
        }

        // ---- A3: the VMM primitives (Strata #533 verbatim technique) ------
        // Driver entries looked up THROUGH the runtime - no link against the
        // driver library (Strata expert_cache.cpp:330-374). The failure-
        // injection counters are SHARED with the legacy wrappers, so the
        // P3b gate test arms keep proving both failure modes on either path.
        struct Vmm {
            CUresult (CUDAAPI* device_get)(CUdevice*, int) = nullptr;
            CUresult (CUDAAPI* attribute)(int*, CUdevice_attribute, CUdevice) = nullptr;
            CUresult (CUDAAPI* granularity)(size_t*, const CUmemAllocationProp*,
                                            CUmemAllocationGranularity_flags) = nullptr;
            CUresult (CUDAAPI* reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr,
                                        unsigned long long) = nullptr;
            CUresult (CUDAAPI* address_free)(CUdeviceptr, size_t) = nullptr;
            CUresult (CUDAAPI* create)(CUmemGenericAllocationHandle*, size_t,
                                       const CUmemAllocationProp*,
                                       unsigned long long) = nullptr;
            CUresult (CUDAAPI* release)(CUmemGenericAllocationHandle) = nullptr;
            CUresult (CUDAAPI* map)(CUdeviceptr, size_t, size_t,
                                    CUmemGenericAllocationHandle,
                                    unsigned long long) = nullptr;
            CUresult (CUDAAPI* unmap)(CUdeviceptr, size_t) = nullptr;
            CUresult (CUDAAPI* set_access)(CUdeviceptr, size_t,
                                          const CUmemAccessDesc*, size_t) = nullptr;
            bool ok = false;
        };
        template <class F> static bool vmm_entry(const char* name, F& f) {
            void* p = nullptr;
            cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSuccess;
            const cudaError_t e = cudaGetDriverEntryPointByVersion(
                name, &p, 12000, cudaEnableDefault, &q);
            if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
                (void)cudaGetLastError();
                return false;
            }
            f = reinterpret_cast<F>(p);
            return true;
        }
        static const Vmm& vmm() {
            static const Vmm v = [] {
                Vmm x;
                x.ok = vmm_entry("cuDeviceGet", x.device_get)
                    && vmm_entry("cuDeviceGetAttribute", x.attribute)
                    && vmm_entry("cuMemGetAllocationGranularity", x.granularity)
                    && vmm_entry("cuMemAddressReserve", x.reserve)
                    && vmm_entry("cuMemAddressFree", x.address_free)
                    && vmm_entry("cuMemCreate", x.create)
                    && vmm_entry("cuMemRelease", x.release)
                    && vmm_entry("cuMemMap", x.map)
                    && vmm_entry("cuMemUnmap", x.unmap)
                    && vmm_entry("cuMemSetAccess", x.set_access);
                return x;
            }();
            return v;
        }
        static CUmemAllocationProp vmm_dev_prop(int dev) {
            CUmemAllocationProp prop{};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = dev;
            return prop;
        }
        // The GPU + driver offer the VMM calls (Strata's segmented_supported).
        // gran_out = the physical allocation granularity; our 256 MiB segment
        // must be a whole multiple of it, or we keep the legacy geometry.
        static bool vmm_available(size_t* gran_out) {
            const Vmm& v = vmm();
            int dev = 0, supported = 0;
            CUdevice cu = 0;
            if (!v.ok || cudaGetDevice(&dev) != cudaSuccess
                || v.device_get(&cu, dev) != CUDA_SUCCESS
                || v.attribute(&supported,
                       CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                       cu) != CUDA_SUCCESS || !supported)
                return false;
            size_t gran = 0;
            const CUmemAllocationProp prop = vmm_dev_prop(dev);
            if (v.granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)
                    != CUDA_SUCCESS || gran == 0)
                return false;
            if (gran_out) *gran_out = gran;
            return true;
        }
        // One physical segment (FI create counter shared with the legacy
        // path: the "refill failure" arm of the gate test works on VMM too).
        static bool vmm_seg_create(size_t bytes, unsigned long long* h) {
            fi_read_env();
            ++g_fi_malloc_calls;
            if (g_fi_malloc_fail_at > 0 && g_fi_malloc_calls == g_fi_malloc_fail_at)
                return false;                                       // injected failure
            const Vmm& v = vmm();
            int dev = 0;
            if (!v.ok || cudaGetDevice(&dev) != cudaSuccess) return false;
            const CUmemAllocationProp prop = vmm_dev_prop(dev);
            CUmemGenericAllocationHandle hh = 0;
            if (v.create(&hh, bytes, &prop, 0) != CUDA_SUCCESS) return false;
            *h = (unsigned long long)hh;
            return true;
        }
        // Map + device read/write access (Strata's map_segment).
        static bool vmm_seg_map(uint64_t va, size_t bytes, unsigned long long h) {
            const Vmm& v = vmm();
            int dev = 0;
            if (!v.ok || cudaGetDevice(&dev) != cudaSuccess) return false;
            if (v.map((CUdeviceptr)va, bytes, 0,
                      (CUmemGenericAllocationHandle)h, 0) != CUDA_SUCCESS) {
                v.release((CUmemGenericAllocationHandle)h);
                return false;
            }
            CUmemAccessDesc access{};
            access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            access.location.id = dev;
            access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            if (v.set_access((CUdeviceptr)va, bytes, &access, 1) != CUDA_SUCCESS) {
                v.unmap((CUdeviceptr)va, bytes);
                v.release((CUmemGenericAllocationHandle)h);
                return false;
            }
            return true;
        }
        static bool vmm_seg_unmap_release(uint64_t va, size_t bytes,
                                         unsigned long long h) {
            fi_read_env();
            ++g_fi_free_calls;
            if (g_fi_free_fail_at > 0 && g_fi_free_calls == g_fi_free_fail_at)
                return false;                                       // injected failure
            const Vmm& v = vmm();
            if (v.unmap((CUdeviceptr)va, bytes) != CUDA_SUCCESS) return false;
            return v.release((CUmemGenericAllocationHandle)h) == CUDA_SUCCESS;
        }
        bool moe_down_valid() { return g_moe_cache_valid && !g_moe_segs.empty(); }
        // Capacity of the ALREADY-RESERVED slab. moe_cache_build must use this
        // instead of re-deriving a budget from current free VRAM: the slab was
        // allocated before the arena pin, so free VRAM afterwards is small and
        // the re-derivation refused ("skipped, free VRAM 0.51 GB too low") while
        // 2416 MB of slab sat empty.
        size_t moe_down_capacity() {
            return g_moe_segs.size() * MOE_SEG_SIZE;
        }

        // ---- P6c prefill borrow (Strata) -----------------------------------
        // Strata's log: "expert cache 911 slots, 1.76 GiB" then "the prompt
        // path borrows 776 CUDA0 cache slots (1.50 GiB)". The prompt scratch
        // is allocated OUT OF the cache arena and handed back afterwards --
        // not a second pool, not free/realloc. Our MoeSeg comment already
        // names P6c as the reason the slab is segmented.
        //
        // `used` is the SAME field moe_down_alloc bumps, so the two owners
        // are mutually exclusive by construction. Reset is legal only while
        // no cache/ring entry exists (g_moe_off empty).
        static bool g_moe_scratch_live = false;
        // Declared HERE, not at gl_pool: moe_scratch_reset must clear it and
        // the grouped code lives 1800 lines below (standing build check #2).
        static bool g_gl_ready = false;
        // T6 borrow mark state (see moe_slab_rollback / moe_scratch_reset).
        static bool g_moe_marked = false;
        static std::vector<size_t> g_moe_mark_used;
        static uint64_t g_moe_gen = 0;
        // A live prefill region (see "P2 prefill region" below) owns slab
        // bytes carved ABOVE the borrow mark. moe_scratch_reset must never
        // rewind below this low-water while the region is live; empty = no
        // region. Declared here (before moe_scratch_reset) on purpose.
        static std::vector<size_t> g_ws_used0;
        static bool ws_region_live();   // defined with the region block

        // defined below (used by the borrow-failure diagnostics)
        void moe_scratch_segments();
        void* moe_scratch_alloc(size_t bytes) {
            if (bytes == 0 || g_moe_segs.empty()) return nullptr;
            bytes = (bytes + 255) & ~(size_t)255;      // match gr_al alignment
            // The DISJOINT geometry can only place a buffer inside one
            // segment. The CONTIGUOUS geometry uses the pure bump below and
            // NOTHING else: running the legacy per-segment first-fit FIRST
            // strands the current segment tail whenever a buffer does not
            // fit there (A3 run 11: 2237.1 MB counted, 2244.7 MB free, the
            // carve died on ~31 MB stranded across ten segment tails).
            // Strata's Alloc is one bump over one contiguous borrow
            // (prefill.cpp:1671) - the same rule here.
            if (!g_moe_contig) {
                for (auto& s : g_moe_segs) {
                    if (s.used + bytes <= MOE_SEG_SIZE) {
                        void* p = (uint8_t*)s.ptr + s.used;
                        s.used += bytes;
                        g_moe_scratch_live = true;
                        return p;
                    }
                }
                return nullptr;                        // fail-closed
            }
            // A3 (row 1.3): the contiguous-VA geometry lets a buffer SPAN a
            // free segment tail plus whole following EMPTY segments - exactly
            // the address run the prefill region needs (the GDN chain
            // scratch is larger than one segment at the planned chunk; the
            // lend rollback leaves the tail segments empty). Alignment is
            // kept: every segment base and every used value is 256-B
            // aligned.
            if (g_moe_contig) {
                for (size_t i = 0; i < g_moe_segs.size(); ++i) {
                    size_t run = MOE_SEG_SIZE - g_moe_segs[i].used;
                    size_t j = i + 1;
                    while (run < bytes && j < g_moe_segs.size()
                           && g_moe_segs[j].used == 0) {
                        run += MOE_SEG_SIZE; ++j;
                    }
                    if (run >= bytes) {
                        void* p = (uint8_t*)g_moe_segs[i].ptr + g_moe_segs[i].used;
                        size_t left = bytes;
                        size_t take = MOE_SEG_SIZE - g_moe_segs[i].used;
                        if (take > left) take = left;
                        g_moe_segs[i].used += take; left -= take;
                        for (size_t k = i + 1; left; ++k) {
                            size_t tk = left < MOE_SEG_SIZE ? left : MOE_SEG_SIZE;
                            g_moe_segs[k].used = tk; left -= tk;
                        }
                        g_moe_scratch_live = true;
                        return p;
                    }
                }
            }
            return nullptr;                            // fail-closed, no cudaMalloc
        }

        // A3 debugging: print the per-segment used map (fragmentation check).
        void moe_scratch_segments() {
            fprintf(stderr, "moe pool segments (MiB used/seg):");
            for (size_t i = 0; i < g_moe_segs.size(); ++i)
                fprintf(stderr, " %zu:%zu", g_moe_segs[i].used >> 20,
                    MOE_SEG_SIZE >> 20);
            fprintf(stderr, "\n");
        }
        // T6 (row 1.2 item 6, Strata lend rule): with a borrow mark set (see
        // moe_slab_rollback), reset rewinds the bump to the MARK (or to the
        // prefill region's low-water while a region is live) - it frees
        // ONLY the scratch carved in the lent tail, never the kept cache
        // entries. Without a mark the old rule stands: reset is legal only
        // while no cache/ring entry exists. Every rewind bumps g_moe_gen so
        // region holders (moe_mmq_layer) detect stale pointers and re-borrow.
        // Diagnostics: current bump state of the pool (bytes used across all
        // segments, mapped capacity). Used by the region/MQ borrow logs.
        void moe_scratch_pool(size_t& used_out, size_t& cap_out);
        void moe_scratch_pool(size_t& used_out, size_t& cap_out) {
            size_t u = 0, c = 0;
            for (auto& s : g_moe_segs) { u += s.used; c += MOE_SEG_SIZE; }
            used_out = u; cap_out = c;
        }
        bool moe_scratch_reset() {
            if (g_moe_marked) {
                for (size_t i = 0; i < g_moe_segs.size(); ++i) {
                    size_t back = g_moe_mark_used[i];
                    // A live prefill region was carved after the rollback,
                    // so its bytes sit ABOVE the mark: a re-borrow rewind
                    // stops at the region's low-water, never below it.
                    if (i < g_ws_used0.size() && g_ws_used0[i] > back)
                        back = g_ws_used0[i];
                    g_moe_segs[i].used = back;
                }
                g_moe_scratch_live = false;
                g_gl_ready = false;
                ++g_moe_gen;                            // regions below the mark are gone
                return true;
            }
            if (!g_moe_off.empty()) return false;      // cache or ring owns the slab
            for (auto& s : g_moe_segs) s.used = 0;
            g_moe_scratch_live = false;
            g_gl_ready = false;
            return true;
        }
        // ---- T6 borrow mark (Strata: prompt borrows cache TAIL slots) -----
        // moe_slab_rollback(base_addr): the caller has removed every resident
        // entry at or above `base_addr` from its residency map; roll the bump
        // back so that address range becomes borrowable scratch. The segment
        // holding the base gets used = (base - seg.ptr); every LATER segment
        // goes to 0 (allocation order is segment order + bump, so all entries
        // there were released by the caller). Snapshots the mark for
        // reset-to-mark. One mark at a time; cleared by moe_slab_unmark
        // (after the post-prompt refill) or moe_slab_release (shutdown).
        bool moe_slab_rollback(uint64_t base_addr) {
            // The region's slots ARE cache slots: rolling the bump back under
            // a live region would free bytes still held by swapped ws buffers.
            // forward.cpp rolls back at prefill ENTRY, before any acquire, so
            // this never fires in the intended flow - it is the contract guard.
            if (ws_region_live()) return false;
            if (g_moe_segs.empty() || g_moe_marked) return false;
            for (size_t i = 0; i < g_moe_segs.size(); ++i) {
                const uint64_t lo = (uint64_t)g_moe_segs[i].ptr;
                if (base_addr < lo || base_addr >= lo + MOE_SEG_SIZE) continue;
                const size_t off = (size_t)(base_addr - lo);
                if (off <= g_moe_segs[i].used) g_moe_segs[i].used = off;
                for (size_t k = i + 1; k < g_moe_segs.size(); ++k)
                    g_moe_segs[k].used = 0;
                {
                    size_t eu = 0, ec = 0;
                    moe_scratch_pool(eu, ec);
                    fprintf(stderr, "moe slab: rolled back to segment %zu "
                        "off %.1f MB - used now %.1f of %.1f MB\n", i,
                        (double)off / 1e6, (double)eu / 1e6, (double)ec / 1e6);
                }
                g_moe_mark_used.clear();
                for (auto& s : g_moe_segs) g_moe_mark_used.push_back(s.used);
                g_moe_marked = true;
                ++g_moe_gen;
                return true;
            }
            return false;                               // base not inside any segment
        }
        // Refill done: kept + refilled entries own the whole bump again;
        // back to the no-mark rule (reset refused while the cache lives).
        void moe_slab_unmark() {
            g_moe_marked = false;
            g_moe_mark_used.clear();
        }
        bool moe_slab_marked() { return g_moe_marked; }
        uint64_t moe_scratch_gen() { return g_moe_gen; }

        bool moe_scratch_live() { return g_moe_scratch_live; }

        // P6c LEND: give the slab to the prompt path WITHOUT freeing it.
        // Same release the self-check failure path does (g_moe_res.clear() +
        // moe_down_shutdown), minus the cudaFree: the segments stay allocated,
        // so nothing is allocated after the 44 GiB pin and the cache refills
        // the same memory afterwards. The host arena holds every expert, so
        // the refill is a host->device copy -- Strata's complement does the
        // same job (expert_source.cpp:3743, 4256: 18% uncovered = -26% prompt).
        // The caller MUST also clear g_moe_res / g_ring_cls in forward.cpp:
        // those hold slot indices into the table this clears.
        void moe_slab_release() {
            g_moe_off.clear();
            for (auto& s : g_moe_segs) s.used = 0;
            g_moe_scratch_live = false;
            g_gl_ready = false;
            g_moe_marked = false;                       // T6: shutdown clears the mark
            g_moe_mark_used.clear();
            ++g_moe_gen;
        }

        bool moe_down_init(size_t budget) {
            if (!g_moe_segs.empty()) return true;
            if (!nat_init() || budget < MOE_SEG_SIZE) return false;

            g_moe_cache_valid = true;
            // Round UP to whole segments. Flooring stranded up to SEG_SIZE-1 of
            // the request: a 2800 MiB budget allocated 10 x 256 MiB = 2684.4 MB,
            // leaving 251.7 MB unbacked. The fill then stopped with 2.05 MB real
            // space left -- one expert needs ~2.18 MB -- so 5202 candidates were
            // skipped and ~132 experts were lost. Overshoot is < SEG_SIZE and is
            // covered by moe_cache_build's 1 GiB VRAM reserve.
            const size_t nseg = (budget + MOE_SEG_SIZE - 1) / MOE_SEG_SIZE;
            size_t allocated = 0;
            // A3: prefer the contiguous-VA geometry (Strata #533): reserve
            // nseg+1 segment slots of address space (the extra slot stays
            // UNMAPPED and is used by the gate self-test), then map one
            // physical 256 MiB segment per slot, in order. Any driver
            // refusal -> the legacy disjoint-cudaMalloc path below.
            size_t gran = 0;
            if (vmm_available(&gran) && (MOE_SEG_SIZE % gran) == 0) {
                const Vmm& v = vmm();
                const size_t total = (nseg + 1) * MOE_SEG_SIZE;
                CUdeviceptr va = 0;
                if (v.reserve(&va, total, 0, 0, 0) == CUDA_SUCCESS) {
                    g_moe_va = (uint64_t)va;
                    g_moe_va_bytes = total;
                    g_moe_contig = true;
                    for (size_t i = 0; i < nseg; ++i) {
                        MoeSeg seg;
                        seg.ptr = (void*)(g_moe_va + i * MOE_SEG_SIZE);
                        if (!vmm_seg_create(MOE_SEG_SIZE, &seg.h)) {
                            // Refill failure (or out of range): the same
                            // cap rule as the legacy path applies below.
                            break;
                        }
                        if (!vmm_seg_map((uint64_t)seg.ptr, MOE_SEG_SIZE, seg.h)) {
                            seg.ptr = nullptr;
                            break;
                        }
                        seg.used = 0;
                        g_moe_segs.push_back(seg);
                        allocated += MOE_SEG_SIZE;
                    }
                    if (g_moe_segs.empty()) {
                        g_moe_contig = false;
                        v.address_free((CUdeviceptr)g_moe_va, g_moe_va_bytes);
                        g_moe_va = 0; g_moe_va_bytes = 0;
                    }
                }
            }
            if (g_moe_segs.empty()) {
                for (size_t i = 0; i < nseg; ++i) {
                    MoeSeg seg;
                    if (!moe_seg_malloc(&seg.ptr, MOE_SEG_SIZE)) {
                        // Refill failure: reject service if we have nothing, else cap.
                        if (g_moe_segs.empty()) { g_moe_cache_valid = false; return false; }
                        break;
                    }
                    seg.used = 0;
                    g_moe_segs.push_back(seg);
                    allocated += MOE_SEG_SIZE;
                }
            }
            fprintf(stderr, "moe slab: %zu segs x %zu MiB = %.2f MB (%s) (requested %.2f MB)\n",
                g_moe_segs.size(), (size_t)(MOE_SEG_SIZE >> 20),
                (double)allocated / 1e6,
                g_moe_contig ? "contiguous VA" : "disjoint",
                (double)budget / 1e6);
            if (g_moe_segs.empty()) { g_moe_cache_valid = false; return false; }

            if (cudaMalloc(&g_moe_boff, MOE_MAX_BATCH * sizeof(size_t)) != cudaSuccess) {
                moe_down_shutdown();
                return false;
            }
            g_moe_off.clear();
            return true;
        }

        // P3d: per-size free-list so evicted resident slots are recycled by
        // adaptive admission instead of growing the slab. Keyed by 256-byte
        // aligned size; slot indices (and their device pointers) are reused.
        static std::map<int64_t, std::vector<int>> g_moe_freelist;

        int moe_down_alloc(int64_t nbytes) {
            if (g_moe_segs.empty() || nbytes <= 0 || g_moe_off.size() >= 65536) return -1;
            const size_t need = ((size_t)nbytes + 255) & ~(size_t)255;
            if (need > MOE_SEG_SIZE) return -1;
            // P3d: recycle an exact-size freed slot first (stable resident count).
            {
                auto fl = g_moe_freelist.find((int64_t)need);
                if (fl != g_moe_freelist.end() && !fl->second.empty()) {
                    const int slot = fl->second.back();
                    fl->second.pop_back();
                    return slot;
                }
            }

            int seg_idx = -1;
            for (size_t i = 0; i < g_moe_segs.size(); ++i) {
                if (g_moe_segs[i].used + need <= MOE_SEG_SIZE) {
                    seg_idx = (int)i;
                    break;
                }
            }

            // P3b: Do not dynamically grow the cache during the initial build.
            // Respect the budget allocated by moe_down_init. If we run out of
            // space in the pre-allocated segments, return -1 so the caller
            // stops admitting experts (fail-closed).
            if (seg_idx < 0) return -1;

            MoeSeg& s = g_moe_segs[seg_idx];
            void* addr = (uint8_t*)s.ptr + s.used;
            s.used += need;

            g_moe_off.push_back((size_t)addr); // Store absolute device pointer
            return (int)g_moe_off.size() - 1;
        }

        // P3d: return a resident slot to the free-list for reuse. The device
        // pointer stays valid; only the index is recycled. Call only at a
        // quiescent point (window boundary, no batch in flight).
        void moe_down_free(int slot, int64_t nbytes) {
            if (slot < 0 || (size_t)slot >= g_moe_off.size() || nbytes <= 0) return;
            const int64_t need = (nbytes + 255) & ~(int64_t)255;
            g_moe_freelist[need].push_back(slot);
        }

        // T4 (row 1.2 item 4): a resident expert is ONE contiguous
        // [gate | up | down] BLOB plus a guard (mmq::kSlotGuard when
        // FNX_MQ_DIRECT is on - Strata ExpertCache::slot_stride,
        // expert_cache.hpp:136: (blob+guard+255)/256*256). The prefill MMQ
        // reads it in place (pointer-table MMQ); a gathered copy is never
        // needed for resident experts. To keep EVERY existing consumer
        // unchanged (moe_gu_batch_submit, moe_down_offset, the graph-MoE
        // address tables, uploads), the blob allocation pushes THREE
        // consecutive g_moe_off entries - base, base+gb, base+gb+ub - and
        // returns their ids as an (sg, su, sd) triple. INVARIANT:
        // su = sg+1, sd = sg+2; such slots are freed ONLY via
        // moe_down_free3 (the triple recycles as one free-list run).
        int moe_down_alloc3(int64_t gb, int64_t ub, int64_t db, int64_t guard,
            int* sg, int* su, int* sd) {
            if (g_moe_segs.empty() || gb <= 0 || ub <= 0 || db <= 0 ||
                guard < 0 || !sg || !su || !sd) return -1;
            const size_t need = (size_t)((gb + ub + db + guard + 255) & ~(int64_t)255);
            if (need > MOE_SEG_SIZE || g_moe_off.size() + 3 > 65536) return -1;
            {   // exact-size recycle first (same discipline as moe_down_alloc)
                auto fl = g_moe_freelist.find((int64_t)need);
                if (fl != g_moe_freelist.end() && fl->second.size() >= 3) {
                    // free3 pushed (sg, su, sd) in order -> pop_back returns
                    // them REVERSED, so assign sd, su, sg (preserves the
                    // su = sg+1, sd = sg+2 invariant).
                    *sd = (int)fl->second.back(); fl->second.pop_back();
                    *su = (int)fl->second.back(); fl->second.pop_back();
                    *sg = (int)fl->second.back(); fl->second.pop_back();
                    return 0;
                }
            }
            int seg_idx = -1;
            for (size_t i = 0; i < g_moe_segs.size(); ++i)
                if (g_moe_segs[i].used + need <= MOE_SEG_SIZE) { seg_idx = (int)i; break; }
            if (seg_idx < 0) return -1;   // fail-closed, never grow mid-run (P3b)
            MoeSeg& s = g_moe_segs[seg_idx];
            const size_t base = (size_t)s.ptr + s.used;
            s.used += need;
            *sg = (int)g_moe_off.size();
            g_moe_off.push_back(base);
            g_moe_off.push_back(base + (size_t)gb);
            g_moe_off.push_back(base + (size_t)gb + (size_t)ub);
            *su = *sg + 1; *sd = *sg + 2;
            return 0;
        }
        void moe_down_free3(int sg, int su, int sd, int64_t gb, int64_t ub,
            int64_t db, int64_t guard) {
            if (sg < 0 || su != sg + 1 || sd != sg + 2) return;
            if ((size_t)sd >= g_moe_off.size() || gb <= 0 || ub <= 0 || db <= 0) return;
            const int64_t need = (gb + ub + db + guard + 255) & ~(int64_t)255;
            auto& fl = g_moe_freelist[need];
            fl.push_back(sg); fl.push_back(su); fl.push_back(sd);
        }

        // D10b round-5: the GPU expert batch path runs inside the MoE SERVICE
        // window (moe_service) while the whole-step graph holds g_natS. Like
        // native_gemv_group already does, it follows the submission override
        // (subm_stream). Outside the service window subm_stream() IS g_natS.
        bool moe_down_upload(int slot, const void* host, int64_t nbytes) {
            if (g_moe_segs.empty() || !host || slot < 0 || (size_t)slot >= g_moe_off.size()) return false;
            void* dst = (void*)g_moe_off[slot];
            if (cudaMemcpyAsync(dst, host, (size_t)nbytes,
                cudaMemcpyHostToDevice, subm_stream()) != cudaSuccess) return false;
            return cudaStreamSynchronize(subm_stream()) == cudaSuccess;
        }

        // T6 C3: one wait for a batch of moe_down_upload_async copies -
        // Strata's fill_slot_queued/sync_queued pair (generate.cpp:18304+).
        bool moe_down_uploads_sync() {
            if (g_moe_segs.empty()) return false;
            return cudaStreamSynchronize(subm_stream()) == cudaSuccess;
        }
        bool moe_down_upload_async(int slot, const void* host, int64_t nbytes) {
            if (g_moe_segs.empty() || !host || nbytes <= 0) return false;
            if (slot < 0 || (size_t)slot >= g_moe_off.size()) return false;
            void* dst = (void*)g_moe_off[slot];
            if (cudaMemcpyAsync(dst, host, (size_t)nbytes,
                cudaMemcpyHostToDevice, subm_stream()) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            return true;
        }

        bool moe_down_batch(int kind, const int* slots, int n, int64_t rows, int64_t cols,
            const float* x, float* y) {
            if (g_moe_segs.empty() || !g_moe_boff || !slots || !x || !y) return false;
            if (n <= 0 || n > MOE_MAX_BATCH || rows <= 0 || cols <= 0) return false;
            if (rows > 0x7fffffff || cols > 0x7fffffff) return false;
            if (moe_down_slice_bytes(kind, rows, cols) < 0) return false;

            size_t ho[MOE_MAX_BATCH];
            for (int i = 0; i < n; ++i) {
                const int s = slots[i];
                if (s < 0 || (size_t)s >= g_moe_off.size()) return false;
                ho[i] = g_moe_off[s];
            }
            const size_t nx = (size_t)n * cols, ny = (size_t)n * rows;
            if (nx > g_moe_bxcap) {
                if (g_moe_bx) { cudaFree(g_moe_bx); g_moe_bx = nullptr; g_moe_bxcap = 0; }
                if (cudaMalloc(&g_moe_bx, nx * 4) != cudaSuccess) return false;
                g_moe_bxcap = nx;
            }
            if (ny > g_moe_bycap) {
                if (g_moe_by) { cudaFree(g_moe_by); g_moe_by = nullptr; g_moe_bycap = 0; }
                if (cudaMalloc(&g_moe_by, ny * 4) != cudaSuccess) return false;
                g_moe_bycap = ny;
            }
            if (cudaMemcpyAsync(g_moe_boff, ho, (size_t)n * sizeof(size_t),
                cudaMemcpyHostToDevice, g_natS) != cudaSuccess) return false;
            if (cudaMemcpyAsync(g_moe_bx, x, nx * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) return false;

            const int wpb = 8;
            dim3 blk(32, wpb), grd((unsigned)((rows + wpb - 1) / wpb), (unsigned)n);
            moe_down_kernel << <grd, blk, (size_t)cols * 4, g_natS >> > (
                g_moe_boff, g_moe_bx, g_moe_by, (int)rows, (int)cols, kind,
                nullptr, nullptr);
            if (cudaGetLastError() != cudaSuccess) return false;
            if (cudaMemcpyAsync(y, g_moe_by, ny * 4, cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) return false;
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) return false;
            ++g_moe_calls;
            return true;
        }

        size_t moe_down_used() {
            size_t total = 0;
            for (const auto& s : g_moe_segs) total += s.used;
            return total;
        }

        // Returns the absolute device pointer of the slot. The PCIe ring uses
        // this to verify that gate|up|down landed contiguously in the same
        // segment before doing one combined cudaMemcpyAsync.
        int64_t moe_down_offset(int slot) {
            if (slot < 0 || (size_t)slot >= g_moe_off.size()) return -1;
            return (int64_t)g_moe_off[slot];
        }

        // P3b: Fail-closed resize. Frees empty tail segments to lend VRAM back
        // to the system (e.g. for P6c prefill chunk lending). Refuses to free
        // any segment that still holds resident experts.
        bool moe_down_resize(size_t target_budget) {
            while (g_moe_segs.size() > 1) {
                MoeSeg& back = g_moe_segs.back();
                if (back.used == 0 && (g_moe_segs.size() - 1) * MOE_SEG_SIZE >= target_budget) {
                    // VMM: unmap + release the physical segment; its address
                    // slot stays reserved (Strata's mapped/reserved split -
                    // remapping later needs no new address range).
                    const bool freed = g_moe_contig
                        ? vmm_seg_unmap_release((uint64_t)back.ptr, MOE_SEG_SIZE, back.h)
                        : moe_seg_free(back.ptr);
                    if (!freed) {
                        // Release failure: we cannot trust the table any more.
                        // Invalidate the whole cache (fail-closed); caller must
                        // stop using it and fall back to CPU.
                        g_moe_cache_valid = false;
                        return false;
                    }
                    g_moe_segs.pop_back();
                }
                else {
                    break; // segment holds live experts -> never free it
                }
            }
            return true;
        }

        // P3b gate self-test. Proves both failure modes are handled, using a
        // throwaway empty segment so the LIVE cache is left exactly as found.
        // Run with FNX_MOE_GATE_TEST=1. Returns true only if all checks pass.
        bool moe_down_gate_test() {
            LOGI("moe gate test: BEGIN (%s)", g_moe_contig ? "contig" : "disjoint");
            bool pass = true;
            // A3: on the contiguous-VA geometry the same arms run against
            // the VMM primitives, using the reserved-but-unmapped SPARE
            // address slot (moe_down_init reserves nseg+1 slots) so the
            // live cache is left exactly as found.
            if (g_moe_contig) {
                const Vmm& v = vmm();
                const uint64_t spare = g_moe_va + g_moe_segs.size() * MOE_SEG_SIZE;
                // (a) refill failure must be rejected
                {
                    int saved = g_fi_malloc_fail_at;
                    g_fi_malloc_fail_at = g_fi_malloc_calls + 1;
                    unsigned long long h = 0;
                    bool got = vmm_seg_create(MOE_SEG_SIZE, &h);
                    g_fi_malloc_fail_at = saved;
                    if (got) { v.release((CUmemGenericAllocationHandle)h);
                        pass = false; LOGI("  refill-fail   : NOT rejected  [FAIL]"); }
                    else { LOGI("  refill-fail   : rejected      [OK]"); }
                }
                // (b) release failure must be detected
                {
                    unsigned long long h = 0;
                    if (vmm_seg_create(MOE_SEG_SIZE, &h)
                        && vmm_seg_map(spare, MOE_SEG_SIZE, h)) {
                        int saved = g_fi_free_fail_at;
                        g_fi_free_fail_at = g_fi_free_calls + 1;
                        bool freed = vmm_seg_unmap_release(spare, MOE_SEG_SIZE, h);
                        g_fi_free_fail_at = saved;
                        if (freed) { pass = false; LOGI("  release-fail  : NOT detected  [FAIL]"); }
                        else { LOGI("  release-fail  : detected      [OK]"); }
                        vmm_seg_unmap_release(spare, MOE_SEG_SIZE, h); // real cleanup
                    } else {
                        if (h) v.release((CUmemGenericAllocationHandle)h);
                        LOGI("  release-fail  : skipped (test segment unavailable)");
                    }
                }
                // (c) release failure during resize must invalidate the cache
                {
                    MoeSeg seg;
                    seg.ptr = (void*)spare;
                    if (vmm_seg_create(MOE_SEG_SIZE, &seg.h)
                        && vmm_seg_map(spare, MOE_SEG_SIZE, seg.h)) {
                        seg.used = 0;
                        g_moe_segs.push_back(seg);
                        const size_t n_before = g_moe_segs.size();
                        const bool valid_before = g_moe_cache_valid;
                        int saved = g_fi_free_fail_at;
                        g_fi_free_fail_at = g_fi_free_calls + 1;
                        const bool ok = moe_down_resize(0);   // shrink fully, free fails
                        g_fi_free_fail_at = saved;
                        if (!ok && !g_moe_cache_valid)
                            LOGI("  resize-relfail: cache invalidated [OK]");
                        else { pass = false; LOGI("  resize-relfail: NOT invalidated [FAIL]"); }
                        if (g_moe_segs.size() == n_before) {   // injected failure left it listed
                            vmm_seg_unmap_release(spare, MOE_SEG_SIZE, seg.h);
                            g_moe_segs.pop_back();
                        }
                        g_moe_cache_valid = valid_before;
                    } else {
                        if (seg.h) v.release((CUmemGenericAllocationHandle)seg.h);
                        LOGI("  resize-relfail: skipped (test segment unavailable)");
                    }
                }
                // (d) A3: the SPAN rule - a buffer larger than one segment
                // must come out of a free tail + the empty segments behind
                // it, at an aligned run, with correct bookkeeping.
                if (!moe_scratch_reset()) { pass = false; LOGI("  span: reset refused [FAIL]"); }
                else {
                    void* first = moe_scratch_alloc(MOE_SEG_SIZE);       // fill segment 0
                    void* big = moe_scratch_alloc(MOE_SEG_SIZE * 2 + 4096);
                    if (!first || !big) {
                        pass = false; LOGI("  span: large alloc refused [FAIL]");
                    } else if ((uint8_t*)big != (uint8_t*)g_moe_segs[1].ptr) {
                        pass = false; LOGI("  span: wrong address [FAIL]");
                    } else if (g_moe_segs[1].used != MOE_SEG_SIZE
                               || g_moe_segs[2].used != 4096) {
                        pass = false; LOGI("  span: wrong bookkeeping [FAIL]");
                    } else {
                        LOGI("  span: large alloc across segments [OK]");
                    }
                    if (!moe_scratch_reset()) { pass = false; LOGI("  span: reset after [FAIL]"); }
                }
                LOGI("moe gate test: %s", pass ? "PASS" : "FAIL");
                return pass;
            }

            // (a) refill failure must be rejected
            {
                int saved = g_fi_malloc_fail_at;
                g_fi_malloc_fail_at = g_fi_malloc_calls + 1;
                void* p = nullptr;
                bool got = moe_seg_malloc(&p, MOE_SEG_SIZE);
                g_fi_malloc_fail_at = saved;
                if (got) { moe_seg_free(p); pass = false; LOGI("  refill-fail   : NOT rejected  [FAIL]"); }
                else { LOGI("  refill-fail   : rejected      [OK]"); }
            }

            // (b) release failure must be detected
            {
                void* p = nullptr;
                if (moe_seg_malloc(&p, MOE_SEG_SIZE)) {
                    int saved = g_fi_free_fail_at;
                    g_fi_free_fail_at = g_fi_free_calls + 1;
                    bool freed = moe_seg_free(p);
                    g_fi_free_fail_at = saved;
                    if (freed) { pass = false; LOGI("  release-fail  : NOT detected  [FAIL]"); }
                    else { LOGI("  release-fail  : detected      [OK]"); }
                    moe_seg_free(p);   // real cleanup, injection off
                }
                else {
                    LOGI("  release-fail  : skipped (could not alloc test seg)");
                }
            }

            // (c) release failure during resize must invalidate the cache
            {
                MoeSeg seg;
                if (moe_seg_malloc(&seg.ptr, MOE_SEG_SIZE)) {
                    seg.used = 0;
                    g_moe_segs.push_back(seg);              // empty trailing seg
                    const size_t n_before = g_moe_segs.size();
                    const bool valid_before = g_moe_cache_valid;

                    int saved = g_fi_free_fail_at;
                    g_fi_free_fail_at = g_fi_free_calls + 1;
                    const bool ok = moe_down_resize(0);     // try to shrink fully
                    g_fi_free_fail_at = saved;

                    if (!ok && !g_moe_cache_valid)
                        LOGI("  resize-relfail: cache invalidated [OK]");
                    else { pass = false; LOGI("  resize-relfail: NOT invalidated [FAIL]"); }

                    // restore: injected free left the seg in the list -> pop it for real
                    if (g_moe_segs.size() == n_before) {
                        moe_seg_free(g_moe_segs.back().ptr);
                        g_moe_segs.pop_back();
                    }
                    g_moe_cache_valid = valid_before;
                }
                else {
                    LOGI("  resize-relfail: skipped (could not alloc test seg)");
                }
            }

            LOGI("moe gate test: %s", pass ? "PASS" : "FAIL");
            return pass;
        }

        int64_t moe_down_gpu_calls() { return g_moe_calls; }

        void moe_down_shutdown() {
            for (auto& s : g_moe_segs) {
                if (g_moe_contig) vmm_seg_unmap_release((uint64_t)s.ptr, MOE_SEG_SIZE, s.h);
                else if (s.ptr) moe_seg_free(s.ptr);
            }
            if (g_moe_contig && g_moe_va) {
                const Vmm& v = vmm();
                v.address_free((CUdeviceptr)g_moe_va, g_moe_va_bytes);
                g_moe_va = 0; g_moe_va_bytes = 0; g_moe_contig = false;
            }
            g_moe_segs.clear();
            g_moe_freelist.clear();
            g_moe_cache_valid = true;
            if (g_moe_boff) { cudaFree(g_moe_boff); g_moe_boff = nullptr; }
            if (g_moe_bx) { cudaFree(g_moe_bx);   g_moe_bx = nullptr; }
            if (g_moe_by) { cudaFree(g_moe_by);   g_moe_by = nullptr; }
            g_moe_bxcap = g_moe_bycap = 0;
            if (g_moe_x) { cudaFree(g_moe_x); g_moe_x = nullptr; }
            if (g_moe_g) { cudaFree(g_moe_g); g_moe_g = nullptr; }
            if (g_moe_u) { cudaFree(g_moe_u); g_moe_u = nullptr; }
            if (g_moe_h) { cudaFree(g_moe_h); g_moe_h = nullptr; }
            if (g_moe_o) { cudaFree(g_moe_o); g_moe_o = nullptr; }
            if (g_moe_boff3) { cudaFree(g_moe_boff3); g_moe_boff3 = nullptr; }
            g_moe_xcap = g_moe_fcap = g_moe_ocap = 0;
            g_moe_pending = false;
            g_moe_off.clear();
        }

        // ================= resident expert: IQ grid tables on device =================
        __device__ uint32_t d_iq3xxs_grid[256];
        __device__ uint32_t d_iq3s_grid[512];
        __device__ uint64_t d_iq2s_grid[1024];
        __device__ uint8_t  d_ksigns[128];
        static bool g_moe_tab_ok = false;

        static bool moe_tables_init() {
            if (g_moe_tab_ok) return true;
            if (!nat_init()) {
                fprintf(stderr, "moe tab: nat_init failed (last=%s)\n",
                    cudaGetErrorString(cudaGetLastError()));
                return false;
            }
            // Named exits. A generic "tables_init failed" cost four rounds on
            // the copy path; do not repeat that here.
            cudaError_t e;
            e = cudaMemcpyToSymbol(d_iq3xxs_grid, iq::iq3xxs_grid, sizeof(iq::iq3xxs_grid));
            if (e != cudaSuccess) { fprintf(stderr, "moe tab: iq3xxs %s\n", cudaGetErrorString(e)); return false; }
            e = cudaMemcpyToSymbol(d_iq3s_grid, iq::iq3s_grid, sizeof(iq::iq3s_grid));
            if (e != cudaSuccess) { fprintf(stderr, "moe tab: iq3s %s\n", cudaGetErrorString(e)); return false; }
            e = cudaMemcpyToSymbol(d_iq2s_grid, iq::iq2s_grid, sizeof(iq::iq2s_grid));
            if (e != cudaSuccess) { fprintf(stderr, "moe tab: iq2s %s\n", cudaGetErrorString(e)); return false; }
            e = cudaMemcpyToSymbol(d_ksigns, iq::ksigns_iq2xs, sizeof(iq::ksigns_iq2xs));
            if (e != cudaSuccess) { fprintf(stderr, "moe tab: ksigns %s\n", cudaGetErrorString(e)); return false; }
            g_moe_tab_ok = true;
            return true;
        }

        // gate/up GEMV. Warp per row; lane = element within a 32-value group.
        // l = lane/8 selects the 8-value sub-group, j = lane%8 the element in it.
        __global__ void moe_gu_kernel(const uint8_t* __restrict__ base,
            const size_t* __restrict__ offs,
            const float* __restrict__ x,
            float* __restrict__ y,
            int rows, int cols, int kind) {
            extern __shared__ float s_x[];
            const int e = blockIdx.y;
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            for (int i = tid; i < cols; i += nth) s_x[i] = x[i];
            __syncthreads();

            const int row = blockIdx.x * blockDim.y + threadIdx.y;
            if (row >= rows) return;
            const int lane = threadIdx.x;
            const int l = lane >> 3, j = lane & 7;
            const int nb = cols / 256;
            const size_t rb = (kind == 0) ? 98 : (kind == 1) ? 82 : 110;
            const uint8_t* rp = base + offs[e] + (size_t)row * (size_t)nb * rb;

            float acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* p = rp + (size_t)b * rb;
                const float d = __half2float(__ushort_as_half(*(const uint16_t*)p));
                const float* xb = s_x + (size_t)b * 256;

                if (kind == 0) {                                  // IQ3_XXS
                    const uint8_t* qs = p + 2;
                    const uint8_t* ss = qs + 64;
#pragma unroll
                    for (int ib = 0; ib < 8; ++ib) {
                        uint32_t aux; memcpy(&aux, ss + 4 * ib, 4);
                        const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                        const uint32_t w = d_iq3xxs_grid[qs[8 * ib + 2 * l + (j >> 2)]];
                        int v = (int)((w >> (8 * (j & 3))) & 0xFFu);
                        const uint8_t sg = d_ksigns[(aux >> (7 * l)) & 127];
                        if (sg & (1u << j)) v = -v;
                        acc += (db * (float)v) * xb[ib * 32 + lane];
                    }
                }
                else if (kind == 1) {                             // IQ2_S
                    const uint8_t* qs = p + 2;
                    const uint8_t* qh = p + 66;
                    const uint8_t* sc = p + 74;
#pragma unroll
                    for (int ib = 0; ib < 8; ++ib) {
                        const int nib = (l < 2) ? (sc[ib] & 15) : (sc[ib] >> 4);
                        const float db = d * (0.5f + (float)nib) * 0.25f;
                        const uint32_t hi = ((uint32_t)qh[ib] << (8 - 2 * l)) & 0x300u;
                        const uint64_t g8 = d_iq2s_grid[(uint32_t)qs[4 * ib + l] | hi];
                        int v = (int)((g8 >> (8 * j)) & 0xFFull);
                        const uint8_t sg = qs[32 + 4 * ib + l];
                        if (sg & (1u << j)) v = -v;
                        acc += (db * (float)v) * xb[ib * 32 + lane];
                    }
                }
                else {                                            // IQ3_S
                    const uint8_t* qs = p + 2;
                    const uint8_t* qh = p + 66;
                    const uint8_t* sg = p + 74;
                    const uint8_t* sc = p + 106;
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        const int pr = g >> 1, hf = g & 1;
                        const int nib = hf ? (sc[pr] >> 4) : (sc[pr] & 15);
                        const float db = d * (float)(1 + 2 * nib);
                        const uint32_t hb = qh[2 * pr + hf];
                        const uint32_t h1 = (hb << (8 - 2 * l)) & 256u;
                        const uint32_t h2 = (hb << (7 - 2 * l)) & 256u;
                        const int qb = 16 * pr + 8 * hf;
                        const uint32_t qi = (j < 4) ? ((uint32_t)qs[qb + 2 * l] | h1)
                            : ((uint32_t)qs[qb + 2 * l + 1] | h2);
                        const uint32_t w = d_iq3s_grid[qi];
                        int v = (int)((w >> (8 * (j & 3))) & 0xFFu);
                        const uint8_t s = sg[8 * pr + 4 * hf + l];
                        if (s & (1u << j)) v = -v;
                        acc += (db * (float)v) * xb[g * 32 + lane];
                    }
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane == 0) y[(size_t)e * rows + row] = acc;
        }

        __global__ void moe_swiglu_kernel(const float* __restrict__ g,
            const float* __restrict__ u,
            float* __restrict__ h, size_t n) {
            const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
            const float gv = g[i];
            h[i] = (gv / (1.0f + expf(-gv))) * u[i];
        }

        // ================= pinned-staged resident-expert batch =================
        // Pageable cudaMemcpyAsync is NOT async: H2D syncs the stream first, D2H
        // blocks until complete. That serialised the GPU batch against the CPU
        // workers and cost ~600 us/layer on WDDM. Everything below is pinned.
        static uint8_t* g_mx_stgd = nullptr;                 // device stage
        static uint8_t* g_mx_stgh = nullptr;                 // pinned host stage
        static size_t   g_mx_stgcap = 0;
        static float* g_mx_h = nullptr; static size_t g_mx_hcap = 0;   // device h
        static float* g_mx_o = nullptr; static size_t g_mx_ocap = 0;   // device out
        static float* g_mx_y = nullptr; static size_t g_mx_ycap = 0;   // pinned out
        static float* g_mx_dst = nullptr; static size_t g_mx_dstn = 0;
        static bool     g_mx_pend = false;
        // stage layout: [gate offs | up offs | down offs][x floats]
        static const size_t MOE_OFF_BYTES = 3 * MOE_MAX_BATCH * sizeof(size_t);

        // Grow-only pair cap. Decode stays at MOE_MAX_BATCH=64; prefill grows
        // it to T*NU (5120 at T=512) so a whole layer is ONE submit.
        static int g_mx_cap = MOE_MAX_BATCH;

        static bool moe_pin_ensure(int64_t E, int64_t FE, int64_t nx, int cap) {
            if (cap > g_mx_cap) g_mx_cap = cap;
            const size_t offr = (size_t)3 * g_mx_cap * sizeof(size_t);
            const size_t tsr = (size_t)g_mx_cap * sizeof(int);
            const size_t need = offr + tsr + (size_t)nx * (size_t)E * 4;
            if (need > g_mx_stgcap) {
                if (g_ws_pinned) { ws_refused("moe_pin staging"); return false; }
                if (g_mx_stgd) { cudaFree(g_mx_stgd); g_mx_stgd = nullptr; }
                if (g_mx_stgh) { cudaFreeHost(g_mx_stgh); g_mx_stgh = nullptr; }
                g_mx_stgcap = 0;
                if (cudaMalloc(&g_mx_stgd, need) != cudaSuccess) { g_mx_stgd = nullptr; return false; }
                if (cudaHostAlloc(&g_mx_stgh, need, cudaHostAllocDefault) != cudaSuccess) {
                    cudaFree(g_mx_stgd); g_mx_stgd = nullptr; g_mx_stgh = nullptr; return false;
                }
                g_mx_stgcap = need;
            }
            const size_t nh = (size_t)g_mx_cap * (size_t)FE;
            if (nh > g_mx_hcap) {
                if (g_ws_pinned) { ws_refused("moe_pin h"); return false; }
                if (g_mx_h) { cudaFree(g_mx_h); g_mx_h = nullptr; g_mx_hcap = 0; }
                if (cudaMalloc(&g_mx_h, nh * 4) != cudaSuccess) { g_mx_h = nullptr; return false; }
                g_mx_hcap = nh;
            }
            const size_t no = (size_t)g_mx_cap * (size_t)E;
            if (no > g_mx_ocap) {
                if (g_ws_pinned) { ws_refused("moe_pin o"); return false; }
                if (g_mx_o) { cudaFree(g_mx_o); g_mx_o = nullptr; g_mx_ocap = 0; }
                if (cudaMalloc(&g_mx_o, no * 4) != cudaSuccess) { g_mx_o = nullptr; return false; }
                g_mx_ocap = no;
            }
            if (no > g_mx_ycap) {
                if (g_ws_pinned) { ws_refused("moe_pin y"); return false; }
                if (g_mx_y) { cudaFreeHost(g_mx_y); g_mx_y = nullptr; g_mx_ycap = 0; }
                if (cudaHostAlloc(&g_mx_y, no * 4, cudaHostAllocDefault) != cudaSuccess) {
                    g_mx_y = nullptr; return false;
                }
                g_mx_ycap = no;
            }
            return true;
        }

        // Fused gate + up + SwiGLU. One warp per row, two accumulators, lane = element
        // within a 32-value group (l = lane/8 sub-group, j = lane%8 element).
        // Writes h directly, so no g/u round-trip and one launch instead of three.
        //
        // STAGE=1 copies the i-quant grid into shared alongside s_x. The table is
        // only 2 KB (IQ3_S) so it was already L1-resident: the cost being removed
        // is ADDRESS DIVERGENCE, not memory latency. 32 lanes hit ~25 distinct
        // 32 B sectors in L1 (4/cycle -> ~6.3 cycles) vs ~3.5-way bank conflict
        // in shared (~3.5 cycles). ~1.8x on 16 of ~280 instructions per block
        // body => ~12% of this kernel, most of which is hidden under the CPU
        // expert phase. BIT-EXACT: same table values, same arithmetic order.
        //
        // Per-kind table (CORRECTED 2026-11-29): IQ3_S and IQ2_S take signs from
        // WEIGHT bytes, not d_ksigns. Only IQ3_XXS reads d_ksigns.
        //   kind 0 IQ3_XXS : 256 x u32 = 1024 B + 128 B ksigns
        //   kind 1 IQ2_S   : 1024 x u64 = 8192 B  (18 KB total -> 5 blocks/SM,
        //                    BELOW the 6-block thread limit; unused by IQ3_S)
        //   kind 2 IQ3_S   : 512 x u32 = 2048 B  (12 KB total, no occupancy loss)
        // ts[e] selects which of the staged x rows pair e reads. With ts all
        // zero (the decode case) this is x[i] exactly as before -- bit-identical.
        // moe_down_kernel already reads per-pair (xe = x + e*cols), so only
        // this kernel needed the change.
        template<int STAGE>
        // P11-G window graph: same ncols/dsts plan parameters as
        // moe_down_kernel (null = host-driven path, unchanged behavior).
        __global__ void moe_gu_swiglu_kernel(const size_t* __restrict__ offg,
            const size_t* __restrict__ offu,
            const int* __restrict__ ts,
            const float* __restrict__ x,
            float* __restrict__ h,
            int rows, int cols, int kind,
            const int* __restrict__ ncols, const int* __restrict__ dsts) {
            extern __shared__ float s_x[];
            const int e = blockIdx.y;
            if (ncols && e >= *ncols) return;
            const int tid = threadIdx.y * blockDim.x + threadIdx.x;
            const int nth = blockDim.x * blockDim.y;
            const float* xe = x + (size_t)ts[e] * (size_t)cols;
            for (int i = tid; i < cols; i += nth) s_x[i] = xe[i];

            // Grid region follows s_x, rounded to 8 for the uint64 IQ2_S table.
            // The dynamic shared base is >=16-byte aligned by CUDA guarantee.
            char* smbase = (char*)s_x;
            const size_t goff = ((size_t)cols * 4 + 7) & ~(size_t)7;
            uint32_t* s_g32 = (uint32_t*)(smbase + goff);
            uint64_t* s_g64 = (uint64_t*)(smbase + goff);
            uint8_t* s_ksg = (uint8_t*)(smbase + goff + 256 * 4);
            if (STAGE) {
                if (kind == 0) {
                    for (int i = tid; i < 256; i += nth) s_g32[i] = d_iq3xxs_grid[i];
                    for (int i = tid; i < 128; i += nth) s_ksg[i] = d_ksigns[i];
                }
                else if (kind == 1) {
                    for (int i = tid; i < 1024; i += nth) s_g64[i] = d_iq2s_grid[i];
                }
                else if (kind == 2) {
                    for (int i = tid; i < 512; i += nth) s_g32[i] = d_iq3s_grid[i];
                }
                // kind 3 = IQ4_XS: pure nibble decode, no grid table.
            }
            // ONE barrier covers s_x AND the grid. Must precede any bounds
            // return, exactly as the original did for s_x alone.
            __syncthreads();

            const int row = blockIdx.x * blockDim.y + threadIdx.y;
            if (row >= rows) return;
            const int lane = threadIdx.x;
            const int l = lane >> 3, j = lane & 7;
            const int nb = cols / 256;
            const size_t rb = (kind == 0) ? 98 : (kind == 1) ? 82 : (kind == 2) ? 110 : 136;
            const size_t rowb = (size_t)row * (size_t)nb * rb;
            const uint8_t* rg = (const uint8_t*)offg[e] + rowb;
            const uint8_t* ru = (const uint8_t*)offu[e] + rowb;

            float ag = 0.0f, au = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* pg = rg + (size_t)b * rb;
                const uint8_t* pu = ru + (size_t)b * rb;
                const float dg = __half2float(__ushort_as_half(*(const uint16_t*)pg));
                const float du = __half2float(__ushort_as_half(*(const uint16_t*)pu));
                const float* xb = s_x + (size_t)b * 256;

                if (kind == 0) {                                  // IQ3_XXS
                    const uint8_t* qg = pg + 2; const uint8_t* sg = qg + 64;
                    const uint8_t* qu = pu + 2; const uint8_t* su = qu + 64;
#pragma unroll
                    for (int ib = 0; ib < 8; ++ib) {
                        uint32_t ag32, au32;
                        memcpy(&ag32, sg + 4 * ib, 4);
                        memcpy(&au32, su + 4 * ib, 4);
                        const float dbg = dg * (0.5f + (float)(ag32 >> 28)) * 0.5f;
                        const float dbu = du * (0.5f + (float)(au32 >> 28)) * 0.5f;
                        const int gi = 8 * ib + 2 * l + (j >> 2);
                        const uint32_t wg = STAGE ? s_g32[qg[gi]] : d_iq3xxs_grid[qg[gi]];
                        const uint32_t wu = STAGE ? s_g32[qu[gi]] : d_iq3xxs_grid[qu[gi]];
                        int vg = (int)((wg >> (8 * (j & 3))) & 0xFFu);
                        int vu = (int)((wu >> (8 * (j & 3))) & 0xFFu);
                        const int kg = (ag32 >> (7 * l)) & 127;
                        const int ku = (au32 >> (7 * l)) & 127;
                        const uint8_t sgb = STAGE ? s_ksg[kg] : d_ksigns[kg];
                        const uint8_t sub = STAGE ? s_ksg[ku] : d_ksigns[ku];
                        if (sgb & (1u << j)) vg = -vg;
                        if (sub & (1u << j)) vu = -vu;
                        const float xv = xb[ib * 32 + lane];
                        ag += (dbg * (float)vg) * xv;
                        au += (dbu * (float)vu) * xv;
                    }
                }
                else if (kind == 1) {                             // IQ2_S
                    const uint8_t* qg = pg + 2; const uint8_t* hg = pg + 66; const uint8_t* cg = pg + 74;
                    const uint8_t* qu = pu + 2; const uint8_t* hu = pu + 66; const uint8_t* cu = pu + 74;
#pragma unroll
                    for (int ib = 0; ib < 8; ++ib) {
                        const int ng = (l < 2) ? (cg[ib] & 15) : (cg[ib] >> 4);
                        const int nu = (l < 2) ? (cu[ib] & 15) : (cu[ib] >> 4);
                        const float dbg = dg * (0.5f + (float)ng) * 0.25f;
                        const float dbu = du * (0.5f + (float)nu) * 0.25f;
                        const uint32_t hig = ((uint32_t)hg[ib] << (8 - 2 * l)) & 0x300u;
                        const uint32_t hiu = ((uint32_t)hu[ib] << (8 - 2 * l)) & 0x300u;
                        const uint32_t ig = (uint32_t)qg[4 * ib + l] | hig;
                        const uint32_t iu = (uint32_t)qu[4 * ib + l] | hiu;
                        const uint64_t gg = STAGE ? s_g64[ig] : d_iq2s_grid[ig];
                        const uint64_t gu = STAGE ? s_g64[iu] : d_iq2s_grid[iu];
                        int vg = (int)((gg >> (8 * j)) & 0xFFull);
                        int vu = (int)((gu >> (8 * j)) & 0xFFull);
                        const uint8_t sgb = qg[32 + 4 * ib + l];
                        const uint8_t sub = qu[32 + 4 * ib + l];
                        if (sgb & (1u << j)) vg = -vg;
                        if (sub & (1u << j)) vu = -vu;
                        const float xv = xb[ib * 32 + lane];
                        ag += (dbg * (float)vg) * xv;
                        au += (dbu * (float)vu) * xv;
                    }
                }
                else if (kind == 2) {                             // IQ3_S
                    const uint8_t* qg = pg + 2; const uint8_t* hg = pg + 66;
                    const uint8_t* sg = pg + 74; const uint8_t* cg = pg + 106;
                    const uint8_t* qu = pu + 2; const uint8_t* hu = pu + 66;
                    const uint8_t* su = pu + 74; const uint8_t* cu = pu + 106;
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        const int pr = g >> 1, hf = g & 1;
                        const int ng = hf ? (cg[pr] >> 4) : (cg[pr] & 15);
                        const int nu = hf ? (cu[pr] >> 4) : (cu[pr] & 15);
                        const float dbg = dg * (float)(1 + 2 * ng);
                        const float dbu = du * (float)(1 + 2 * nu);
                        const uint32_t hbg = hg[2 * pr + hf], hbu = hu[2 * pr + hf];
                        const uint32_t h1g = (hbg << (8 - 2 * l)) & 256u;
                        const uint32_t h2g = (hbg << (7 - 2 * l)) & 256u;
                        const uint32_t h1u = (hbu << (8 - 2 * l)) & 256u;
                        const uint32_t h2u = (hbu << (7 - 2 * l)) & 256u;
                        const int qb = 16 * pr + 8 * hf;
                        const uint32_t qig = (j < 4) ? ((uint32_t)qg[qb + 2 * l] | h1g)
                            : ((uint32_t)qg[qb + 2 * l + 1] | h2g);
                        const uint32_t qiu = (j < 4) ? ((uint32_t)qu[qb + 2 * l] | h1u)
                            : ((uint32_t)qu[qb + 2 * l + 1] | h2u);
                        const uint32_t wg = STAGE ? s_g32[qig] : d_iq3s_grid[qig];
                        const uint32_t wu = STAGE ? s_g32[qiu] : d_iq3s_grid[qiu];
                        int vg = (int)((wg >> (8 * (j & 3))) & 0xFFu);
                        int vu = (int)((wu >> (8 * (j & 3))) & 0xFFu);
                        const uint8_t sgb = sg[8 * pr + 4 * hf + l];
                        const uint8_t sub = su[8 * pr + 4 * hf + l];
                        if (sgb & (1u << j)) vg = -vg;
                        if (sub & (1u << j)) vu = -vu;
                        const float xv = xb[g * 32 + lane];
                        ag += (dbg * (float)vg) * xv;
                        au += (dbu * (float)vu) * xv;
                    }
                }
                else {                                            // IQ4_XS
                    const block_iq4_xs* bg = (const block_iq4_xs*)pg;
                    const block_iq4_xs* bu = (const block_iq4_xs*)pu;
#pragma unroll
                    for (int ib = 0; ib < 8; ++ib) {
                        const int j = lane & 15; const bool hi = (lane >= 16);
                        const int lg = ((bg->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F)
                            | (((bg->scales_h >> (2 * ib)) & 3) << 4);
                        const int lu = ((bu->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F)
                            | (((bu->scales_h >> (2 * ib)) & 3) << 4);
                        const float dlg = dg * (float)(lg - 32);
                        const float dlu = du * (float)(lu - 32);
                        const uint8_t qgv = bg->qs[16 * ib + j];
                        const uint8_t quv = bu->qs[16 * ib + j];
                        const float vg = (float)c_iq4nl_values[hi ? (qgv >> 4) : (qgv & 0x0F)];
                        const float vu = (float)c_iq4nl_values[hi ? (quv >> 4) : (quv & 0x0F)];
                        const float xv = xb[ib * 32 + lane];
                        ag += (dlg * vg) * xv;
                        au += (dlu * vu) * xv;
                    }
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                ag += __shfl_down_sync(0xffffffffu, ag, off);
                au += __shfl_down_sync(0xffffffffu, au, off);
            }
            if (lane == 0) {
                // same expression order as the CPU: silu(g) = g * (1/(1+expf(-g)))
                const float s = 1.0f / (1.0f + expf(-ag));
                h[(size_t)(dsts ? dsts[e] : e) * rows + row] = (ag * s) * au;
            }
        }

        bool moe_gu_batch_submit(int gu_kind, int down_kind,
            const int* gs, const int* us, const int* ds, int n,
            int64_t E, int64_t FE, const float* x, float* y,
            const int* ts, int64_t nx) {
            if (g_moe_segs.empty() || !g_natS) return false;
            if (g_mx_pend) return false;                       // one batch in flight
            if (!moe_tables_init()) return false;
            if (n <= 0) return false;
            if (E <= 0 || FE <= 0 || (E % 256) != 0 || (FE % 64) != 0) return false;
            if (E > 0x7fffffff || FE > 0x7fffffff) return false;
            if (gu_kind < 0 || gu_kind > 3 || down_kind < 0 || down_kind > 1) return false;
            if (!gs || !us || !ds || !x || !y) return false;
            if (nx < 1 || nx > 0x7fffffff) return false;
            if (moe_down_slice_bytes(down_kind, E, FE) < 0) return false;
            if (!moe_pin_ensure(E, FE, nx, n)) return false;
            const int cap = g_mx_cap;
            if (n > cap) return false;

            const size_t offr = (size_t)3 * cap * sizeof(size_t);
            const size_t tsr = (size_t)cap * sizeof(int);
            size_t* off = (size_t*)g_mx_stgh;
            int* tts = (int*)(g_mx_stgh + offr);
            for (int i = 0; i < n; ++i) {
                const int a = gs[i], b = us[i], c = ds[i];
                if (a < 0 || b < 0 || c < 0) return false;
                if ((size_t)a >= g_moe_off.size() ||
                    (size_t)b >= g_moe_off.size() ||
                    (size_t)c >= g_moe_off.size()) return false;
                off[i] = g_moe_off[a];
                off[cap + i] = g_moe_off[b];
                off[2 * cap + i] = g_moe_off[c];
                const int t = ts ? ts[i] : 0;
                if (t < 0 || (int64_t)t >= nx) return false;
                tts[i] = t;
            }
            memcpy(g_mx_stgh + offr + tsr, x, (size_t)nx * (size_t)E * 4);

            const size_t stg = offr + tsr + (size_t)nx * (size_t)E * 4;
            if (cudaMemcpyAsync(g_mx_stgd, g_mx_stgh, stg,
                cudaMemcpyHostToDevice, subm_stream()) != cudaSuccess) return false;

            const size_t* doff = (const size_t*)g_mx_stgd;
            const int* dts = (const int*)(g_mx_stgd + offr);
            const float* dx = (const float*)(g_mx_stgd + offr + tsr);
            const int wpb = 8;
            dim3 blk(32, wpb);
            dim3 ggu((unsigned)((FE + wpb - 1) / wpb), (unsigned)n);
            // FNX_MOE_GRID_SMEM=0 restores the global-table path for A/B. Default ON:
            // bit-exact (same values, same order), and kind 2 adds only 2 KB so shared
            // stays at 12 KB/block -- above the 6-block thread limit, no occupancy loss.
            static int grid_smem = -1;
            if (grid_smem < 0) {
                const char* e = getenv("FNX_MOE_GRID_SMEM");
                grid_smem = (e && e[0] == '0') ? 0 : 1;
            }
            size_t gsmem = (size_t)E * 4;
            if (grid_smem) {
                gsmem = (gsmem + 7) & ~(size_t)7;
                if (gu_kind == 0)      gsmem += 256 * 4 + 128;   // IQ3_XXS + ksigns
                else if (gu_kind == 1) gsmem += 1024 * 8;        // IQ2_S
                else if (gu_kind == 2) gsmem += 512 * 4;         // IQ3_S
                // kind 3 (IQ4_XS): no grid table.
            }
            if (grid_smem)
                moe_gu_swiglu_kernel<1> << <ggu, blk, gsmem, subm_stream() >> > (
                    doff, doff + cap, dts, dx, g_mx_h, (int)FE, (int)E, gu_kind,
                    nullptr, nullptr);
            else
                moe_gu_swiglu_kernel<0> << <ggu, blk, (size_t)E * 4, subm_stream() >> > (
                    doff, doff + cap, dts, dx, g_mx_h, (int)FE, (int)E, gu_kind,
                    nullptr, nullptr);
            if (cudaGetLastError() != cudaSuccess) return false;

            dim3 gdn((unsigned)((E + wpb - 1) / wpb), (unsigned)n);
            // FNX_MOE_DOWN_ONCE=0 restores the per-block-reduction kernel for A/B.
            // Default ON: 100 -> 5 shuffles per row. NOT bit-exact (see kernel header).
            static int down_once = -1;
            if (down_once < 0) {
                const char* e = getenv("FNX_MOE_DOWN_ONCE");
                // DEFAULT OFF 2026-11-29. Measured NEUTRAL (mean +0.57, median -0.65 --
                // opposite signs; walls 2-9 sum 491.2 vs 491.1 ms, identical). It is NOT
                // bit-exact, and the gate is incomplete: the 3-spike self-check uses a
                // one-hot input, so only one lane in one block contributes and the
                // reduction reorder is barely exercised. 32 greedy ids on a greeting
                // prompt cannot detect near-tie divergence. Reverted because it buys
                // nothing measured. FNX_MOE_DOWN_ONCE=1 re-enables for gating.
                down_once = (e && e[0] == '1') ? 1 : 0;
            }
            if (down_once)
                moe_down_once_kernel << <gdn, blk, (size_t)FE * 4, subm_stream() >> > (
                    doff + 2 * cap, g_mx_h, g_mx_o, (int)E, (int)FE, down_kind);
            else
                moe_down_kernel << <gdn, blk, (size_t)FE * 4, subm_stream() >> > (
                    doff + 2 * cap, g_mx_h, g_mx_o, (int)E, (int)FE, down_kind,
                    nullptr, nullptr);
            if (cudaGetLastError() != cudaSuccess) return false;

            const size_t ny = (size_t)n * (size_t)E;
            if (cudaMemcpyAsync(g_mx_y, g_mx_o, ny * 4,
                cudaMemcpyDeviceToHost, subm_stream()) != cudaSuccess) return false;
            g_mx_dst = y; g_mx_dstn = ny; g_mx_pend = true;
            ++g_moe_calls;
            return true;
        }

        bool moe_gu_batch_finish() {
            if (!g_mx_pend) {
                // No batch, but an async single GEMV may be in flight on g_natS.
                if (g_asNeedSync) {
                    const bool ok = (cudaStreamSynchronize(subm_stream()) == cudaSuccess);
                    if (ok) g_asNeedSync = false;
                    if (!ok) { cudaGetLastError(); return false; }
                }
                return true;
            }
            const bool ok = (cudaStreamSynchronize(subm_stream()) == cudaSuccess);
            if (ok && g_mx_dst) memcpy(g_mx_dst, g_mx_y, g_mx_dstn * 4);
            g_mx_pend = false; g_mx_dst = nullptr; g_mx_dstn = 0;
            if (ok) g_asNeedSync = false;   // our sync covered the async GEMV too
            if (!ok) cudaGetLastError();
            return ok;
        }

        // ================= P11-G graph MoE device plane (moe_graph.cu) ============
        // The same two kernels moe_gu_batch_submit runs, with identical grid and
        // shared-memory sizes (bit-exact vs the host-driven path), but every
        // table/x address already lives in device memory: no pinned staging,
        // no H2D, no sync -- capturable inside the step graph. The pair
        // tables (3 pointer planes x NU) and the zero tts row are owned by
        // moe_graph.cu's device-side planner.
        bool moe_step_ensure(int64_t E, int64_t FE, int cap) {
            // The batch path's cap must cover the graph's NU pairs. Called at
            // reserve time (before ws_mark_pinned), never during a step.
            // moe_pin_ensure is itself idempotent (no-op when sized up).
            return moe_pin_ensure(E, FE, 1, cap);
        }
        // P11-G window graph: ncols/dsts are device plan fields (see the
        // kernels); nullptr = the proven fixed-NU form.
        bool moe_step_gu_dn(int n, const size_t* planeG, const size_t* planeU,
            const size_t* planeD, const int* dts, const float* dx,
            int64_t E, int64_t FE, int gu_kind, int dn_kind,
            const int* ncols, const int* dsts) {
            if (!g_natS || !g_mx_h || !g_mx_o || n <= 0 || n > g_mx_cap) return false;
            const int wpb = 8;
            dim3 blk(32, wpb);
            dim3 ggu((unsigned)((FE + wpb - 1) / wpb), (unsigned)n);
            size_t gsmem = ((size_t)E * 4 + 7) & ~(size_t)7;
            if (gu_kind == 0) gsmem += 256 * 4 + 128;   // IQ3_XXS + ksigns
            else if (gu_kind == 1) gsmem += 1024 * 8;   // IQ2_S
            else if (gu_kind == 2) gsmem += 512 * 4;    // IQ3_S
            // kind 3 (IQ4_XS): no grid table.
            moe_gu_swiglu_kernel<1> << <ggu, blk, gsmem, g_natS >> > (
                planeG, planeU, dts, dx, g_mx_h, (int)FE, (int)E, gu_kind,
                ncols, dsts);
            if (cudaGetLastError() != cudaSuccess) return false;
            dim3 gdn((unsigned)((E + wpb - 1) / wpb), (unsigned)n);
            moe_down_kernel << <gdn, blk, (size_t)FE * 4, g_natS >> > (
                planeD, g_mx_h, g_mx_o, (int)E, (int)FE, dn_kind,
                ncols, dsts);
            if (cudaGetLastError() != cudaSuccess) return false;
            ++g_moe_calls;
            return true;
        }
        float* moe_step_h_dev() { return g_mx_h; }
        float* moe_step_o_dev() { return g_mx_o; }

        // ================= host pinning + DMA bandwidth probe =================
        // Split out of the arena path on purpose. The 2026-11-21 22:45 failure
        // (resident=0.00 GB, fallback=33816) was NOT slow pinning: 50 GB was
        // locked before any cudaMalloc, so WDDM could not allocate the 4.11 GB
        // of dense weights. Registration must happen AFTER dense upload, capped,
        // with commit and physical headroom checked by the caller.
        bool host_register(void* ptr, size_t bytes) {
            if (!ptr || bytes == 0) return false;
            if (!nat_init()) return false;
            if (cudaHostRegister(ptr, bytes, cudaHostRegisterDefault) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            // NOTE: the grow-branch latch is NOT closed here. The model hot
            // arena is pinned during GGUF load, BEFORE gpu_reserve_all sizes
            // the workspaces; the engine legitimately allocates after that.
            // forward.cpp closes the window with ws_mark_pinned() once every
            // reserve/prearm is done (docs/Lazy_Allocs.md rule).
            return true;
        }

        void host_unregister(void* ptr) {
            if (!ptr) return;
            if (cudaHostUnregister(ptr) != cudaSuccess) cudaGetLastError();
        }

        double h2d_bandwidth(const void* host_src, size_t bytes, int reps) {
            if (!host_src || bytes == 0 || reps <= 0) return 0.0;
            if (!nat_init() || !g_natS) return 0.0;
            if (!probe_buf(bytes)) return 0.0;
            void* d = g_probeD;
            cudaEvent_t e0 = (g_evn >= 4) ? g_ev[2] : nullptr;
            cudaEvent_t e1 = (g_evn >= 4) ? g_ev[3] : nullptr;
            if (!e0 || !e1) return 0.0;
            // warm-up (first touch of the destination pages)
            cudaMemcpyAsync(d, host_src, bytes, cudaMemcpyHostToDevice, g_natS);
            cudaStreamSynchronize(g_natS);
            cudaEventRecord(e0, g_natS);
            for (int i = 0; i < reps; ++i)
                cudaMemcpyAsync(d, host_src, bytes, cudaMemcpyHostToDevice, g_natS);
            cudaEventRecord(e1, g_natS);
            double gbs = 0.0;
            if (cudaEventSynchronize(e1) == cudaSuccess) {
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, e0, e1);
                if (ms > 0.0f)
                    gbs = ((double)bytes * (double)reps) / ((double)ms * 1e6);
            }
            else cudaGetLastError();
            // pooled events and probe buffer: kept for the next call
            return gbs;
        }

        // ================= P5a: device HC mix, one graph per prefix =================
        // Appended at END of file deliberately: every symbol it uses (launch_kind_r,
        // launch_multi, multi_eligible, multi_decide, r_pick, hc_silu_scale_kernel,
        // g_nat, g_natS, g_ns_*, NAT_PREALLOC) is defined above. No ordering hazard.
        //
        // Measured launch cost on this box: launch=4.69 ms/step over ~594 kernel
        // launches = 7.9 us each. hc_norm is 8.2 us/call and hc_comb 5.2 us/call, so
        // moving them to device as SEPARATE launches is a wash or a loss. The chain
        // only pays captured into ONE graph, which is what this does.
        __global__ void hc_norm_kernel(const float* __restrict__ x,
            const float* __restrict__ nw,
            float* __restrict__ xn,
            int E, float eps) {
            extern __shared__ double s_ss[];
            const int h = blockIdx.x;
            const float* xs = x + (size_t)h * E;
            float* ys = xn + (size_t)h * E;
            const float* g = nw + (size_t)h * E;
            const int tid = threadIdx.x, nth = blockDim.x;
            double ss = 0.0;
            for (int i = tid; i < E; i += nth) {
                const double v = (double)xs[i];
                ss += v * v;
            }
            s_ss[tid] = ss;
            __syncthreads();
            for (int s = nth / 2; s > 0; s >>= 1) {
                if (tid < s) s_ss[tid] += s_ss[tid + s];
                __syncthreads();
            }
            const float sc = (float)(1.0 / sqrt(s_ss[0] / (double)E + (double)eps));
            // two separate multiplies, same order as the host's rms_norm then *= w
            for (int i = tid; i < E; i += nth) {
                const float v = xs[i] * sc;
                ys[i] = v * g[i];
            }
        }

        __global__ void hc_comb_kernel(const float* __restrict__ xn,
            const float* __restrict__ gate,
            float* __restrict__ out,
            int E, int hc, float inv_hc) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= E) return;
            float a = 0.0f;
            for (int h = 0; h < hc; ++h) {
                const float gv = gate[(size_t)h * E + i];
                const float s = 1.0f / (1.0f + expf(-gv));
                a += xn[(size_t)h * E + i] * s;
            }
            out[i] = a * inv_hc;
        }

        struct HcDevG {
            cudaGraphExec_t ex = nullptr;
            const void* nw = nullptr;
            const void* Mg = nullptr; const void* Mi = nullptr; const void* Mu = nullptr;
            int Rg = 1, Ri = 1, Ru = 1;
            bool multi = false;
            // All THREE kinds are needed: kg/ki select the merged or separate
            // down/inject launches, ku selects the up launch. Declaring only kg
            // compiled the struct but broke hd_enqueue's launch_kind_r(G.ki/G.ku).
            int kg = -1, ki = -1, ku = -1;
            int64_t lr = 0, Wr = 0, E = 0, hc = 0;
            float eps = 0.f, inv_hc = 0.f;
            // P11-D D2: edges attached to the permanent device chain instead of
            // the pinned host staging. Changes which memcpy/D2D nodes the graph
            // contains and which buffer the norm kernel reads, so the graph is
            // keyed separately and this flag is part of the identity check.
            bool chain = false;
            // P11-H: which verification-window row this chain graph reads /
            // writes. 0 = the T=1 row (all pre-window callers).
            int rowoff = 0;
            // P11-D D3c: the publish node is part of the captured body, so the
            // doorbell instance is part of the graph identity too - a graph
            // recorded with a publish must never be replayed by a caller that
            // is not waiting on that counter, and vice versa.
            Doorbell* db = nullptr;
        };
        static std::map<std::string, HcDevG>  g_hcg;
        static std::map<std::string, float*> g_hcnw;
        static float* g_hdX = nullptr;   // device [0,Wr)=x  [Wr,2Wr)=xn
        static float* g_hdY = nullptr;   // device [0,lr)=lo [lr,lr+hc)=inj [HD_UP,..)=gate
        static float* g_hdO = nullptr;   // device [0,E)=out
        // g_hdHy + the HD_* sizes moved to the D3c/D10 service-helper block near
        // the top of this namespace (single definition, same values).
        static float* g_hdHx = nullptr;  // pinned in  (Wr)
        static int64_t g_hd_calls = 0, g_hd_graphs = 0;

        // ---- P11-D D2: permanent device-residual chain (T=1 decode) ----------
        // v8 plan 2d item 1. Pageable Act memory cannot form graph nodes
        // (plan 2d audit: "pageable cudaMemcpyAsync does not record as a graph
        // node"), so the decode residual chain becomes permanent device
        // buffers: fixed addresses, reserved PRE-pin in reserve_workspaces,
        // never released (hd_ensure pattern, NOT the d_cur try-and-free ladder).
        // Sizes cover the whole model (HD_WR=16384 >= W=10240, HD_E >= E=2560).
        // g_rcRes defined above (forward-use block).
        static float* g_rcCur = nullptr;  // device [HD_E]
        static float* g_rcBlk = nullptr;  // device [HD_E]
        static float* g_rcInj = nullptr;  // device [8]
        static bool   g_rcOk  = false;
        // P11-H: the verification-window graph drives VW_MAXT rows through the
        // SAME chain: row t lives at base + t*stride. rowoff=0 (the whole T=1
        // path) sees identical pointers, sizes and behavior.
        static bool rc_ensure() {
            if (cudaMalloc(&g_rcRes, (size_t)HD_WR * VW_MAXT * 4) != cudaSuccess) { cudaGetLastError(); return false; }
            if (cudaMalloc(&g_rcCur, (size_t)HD_E * VW_MAXT * 4) != cudaSuccess) { cudaGetLastError(); return false; }
            if (cudaMalloc(&g_rcBlk, (size_t)HD_E * VW_MAXT * 4) != cudaSuccess) { cudaGetLastError(); return false; }
            if (cudaMalloc(&g_rcInj, (size_t)8 * VW_MAXT * 4) != cudaSuccess) { cudaGetLastError(); return false; }
            cudaMemset(g_rcRes, 0, (size_t)HD_WR * VW_MAXT * 4);
            cudaMemset(g_rcCur, 0, (size_t)HD_E * VW_MAXT * 4);
            cudaMemset(g_rcBlk, 0, (size_t)HD_E * VW_MAXT * 4);
            cudaMemset(g_rcInj, 0, (size_t)8 * VW_MAXT * 4);
            g_rcOk = true;
            return true;
        }

        bool rc_chain_ok() { return g_rcOk; }
        float* rc_res_dev(int rowoff) { return g_rcRes ? g_rcRes + (size_t)rowoff * HD_WR : nullptr; }
        float* rc_cur_dev(int rowoff) { return g_rcCur ? g_rcCur + (size_t)rowoff * HD_E : nullptr; }
        float* rc_blk_dev(int rowoff) { return g_rcBlk ? g_rcBlk + (size_t)rowoff * HD_E : nullptr; }
        float* rc_inj_dev(int rowoff) { return g_rcInj ? g_rcInj + (size_t)rowoff * 8 : nullptr; }
        float* rc_inj_dev() { return g_rcInj; }

        // Host<->chain edges. Uploads are stream-ordered against the chain's own
        // kernels (all on g_natS) - no sync. Downloads SYNC: the caller reads
        // host memory the moment the call returns.
        // D10b: during a whole-step graph replay the service loop runs while
        // the graph holds g_natS; uploads must go to the experts (subm) stream
        // and are ordered against the combine node by the go flag the service
        // raises after them. Outside the service window nothing changes.
        // (g_step_svc is defined next to subm_stream(), near native_mixf_wait.)
        // D10b (whole-step graph): the replay service stream. Every host submission
        // made while the graph holds g_natS goes here - it can never queue behind
        // the graph. subm_stream() and rc_up_stream() both follow this switch.
        static cudaStream_t g_svcS = nullptr;
        bool step_service_stream() {
            if (!g_svcS && cudaStreamCreateWithFlags(&g_svcS, cudaStreamNonBlocking) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            return g_svcS != nullptr;
        }
        void step_service_mode(bool on) {
            g_step_svc = on;
            native_subm_set(on ? g_svcS : nullptr);
        }
        static cudaStream_t rc_up_stream() {
            return (g_step_svc && subm_stream()) ? subm_stream() : g_natS;
        }
        static bool rc_xfer(float* dst, const float* src, size_t nb, cudaMemcpyKind k, bool sync) {
            if (!g_rcOk || !dst || !src || nb == 0 || (nb / 4) > HD_WR) return false;
            if (cudaMemcpyAsync(dst, src, nb, k, rc_up_stream()) != cudaSuccess) { cudaGetLastError(); return false; }
            if (sync && cudaStreamSynchronize(rc_up_stream()) != cudaSuccess) { cudaGetLastError(); return false; }
            return true;
        }
        bool rc_res_upload(const float* h, int64_t n, int rowoff) {
            if (rowoff < 0 || rowoff >= VW_MAXT) return false;
            return rc_xfer(g_rcRes + (size_t)rowoff * HD_WR, h, (size_t)n * 4, cudaMemcpyHostToDevice, false);
        }
        bool rc_blk_upload(const float* h, int64_t n, int rowoff) {
            if (rowoff < 0 || rowoff >= VW_MAXT) return false;
            return rc_xfer(g_rcBlk + (size_t)rowoff * HD_E, h, (size_t)n * 4, cudaMemcpyHostToDevice, false);
        }
        // D10b: during graph replay the service loop uploads this while the
        // graph holds g_natS -> experts (subm) stream. The go flag raised
        // afterwards orders it against the combine node that reads it.
        bool rc_inj_upload(const float* h, int64_t hc, int rowoff) {
            if (!rc_chain_ok() || !h || hc <= 0 || hc > 8 || !rc_up_stream()) return false;
            if (rowoff < 0 || rowoff >= VW_MAXT) return false;
            return cudaMemcpyAsync(g_rcInj + (size_t)rowoff * 8, h, (size_t)hc * 4,
                cudaMemcpyHostToDevice, rc_up_stream()) == cudaSuccess;
        }
        // D10b: land the service-side uploads on-device BEFORE the go flag is
        // raised - the in-graph combine node reads rcBlk/rcInj right after it.
        bool rc_uploads_finish() {
            cudaStream_t s = rc_up_stream();
            if (!s) return false;
            if (cudaStreamSynchronize(s) != cudaSuccess) { cudaGetLastError(); return false; }
            return true;
        }
        // Pinned staging for the per-layer 32 B inj upload (body graph).
        // A pageable cudaMemcpyAsync costs WDDM staging + often blocks;
        // 36/token was ~1-2 ms of the dense window. Per-gidx slot, reused
        // only a token later (the H2D completed long before).
        static float* rc_inj_pin(int gidx) {
            rc_inj_pin_ensure();
            if (!g_rcInjPin) return nullptr;
            if (gidx < 0 || gidx >= 64) return nullptr;
            return g_rcInjPin + (size_t)gidx * 8;
        }
        bool rc_res_download(float* h, int64_t n, int rowoff) {
            if (rowoff < 0 || rowoff >= VW_MAXT) return false;
            return rc_xfer(h, g_rcRes + (size_t)rowoff * HD_WR, (size_t)n * 4, cudaMemcpyDeviceToHost, true);
        }
        // The combine kernel itself is graph_step.cu's hc_combine_dev (D1,
        // self-tested there); the chain only supplies device buffers to it.

        static bool hd_ensure() {
            static bool tried = false, ok = false;
            if (tried) return ok;
            tried = true;
            if (!g_natS) return false;
            if (cudaMalloc(&g_hdX, 2 * HD_WR * 4) != cudaSuccess) { cudaGetLastError(); return false; }
            if (cudaMalloc(&g_hdY, (HD_UP + HD_WR) * 4) != cudaSuccess) { cudaGetLastError(); return false; }
            if (cudaMalloc(&g_hdO, HD_E * 4) != cudaSuccess) { cudaGetLastError(); return false; }
            if (cudaHostAlloc(&g_hdHx, HD_WR * 4, cudaHostAllocDefault) != cudaSuccess) { cudaGetLastError(); return false; }
            if (cudaHostAlloc(&g_hdHy, (HD_E + 8) * 4, cudaHostAllocDefault) != cudaSuccess) { cudaGetLastError(); return false; }
            ok = true;
            return true;
        }

        static float* hd_norm_dev(const char* key, const float* host, int64_t n) {
            auto it = g_hcnw.find(key);
            if (it != g_hcnw.end()) return it->second;
            if (g_ws_pinned) { ws_refused("hd_norm"); return nullptr; }
            float* d = nullptr;
            if (cudaMalloc(&d, (size_t)n * 4) != cudaSuccess) { cudaGetLastError(); return nullptr; }
            if (cudaMemcpyAsync(d, host, (size_t)n * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaStreamSynchronize(g_natS) != cudaSuccess) {
                cudaGetLastError(); cudaFree(d); return nullptr;
            }
            g_hcnw[key] = d;
            return d;
        }
        // P11-D (Lazy_Allocs): admit every HC norm weight into the device
        // cache BEFORE the arena pin; after it hd_norm_dev refuses. Keys are
        // the exact pfx strings native_hc_mix/_T will pass (pfx.c_str()).
        bool hc_norm_admit(const char* key, const float* host, int64_t n) {
            if (!key || !host || n < 1 || !g_natS) return false;
            return hd_norm_dev(key, host, n) != nullptr;
        }

        // g_hdX+Wr is uninitialised before the first norm. multi_decide compares bit
        // patterns, and NaN != NaN would fabricate a mismatch (the same trap r_seed_x
        // fixed for the R autotune). Seed finite values before deciding.
        static void hd_seed_xn(int64_t Wr) {
            std::vector<float> h((size_t)Wr);
            for (int64_t i = 0; i < Wr; ++i) h[(size_t)i] = (float)((i % 97) - 48) * 0.01f;
            cudaMemcpyAsync(g_hdX + Wr, h.data(), (size_t)Wr * 4, cudaMemcpyHostToDevice, g_natS);
            cudaStreamSynchronize(g_natS);
        }

        static void hd_enqueue(const HcDevG& G) {
            const int E = (int)G.E, Wr = (int)G.Wr, hc = (int)G.hc, lr = (int)G.lr;
            // chain mode reads the permanent device residual directly; the
            // pageable host Act takes no part in the graph's copies.
            const float* xsrc = G.chain ? g_rcRes + (size_t)G.rowoff * HD_WR : g_hdX;
            if (!G.chain)
                cudaMemcpyAsync(g_hdX, g_hdHx, (size_t)Wr * 4, cudaMemcpyHostToDevice, g_natS);
            hc_norm_kernel << <hc, 256, 256 * sizeof(double), g_natS >> > (
                xsrc, (const float*)G.nw, g_hdX + Wr, E, G.eps);
            if (G.multi) {
                const void* Ms[2] = { G.Mg, G.Mi };
                const int64_t mr[2] = { G.lr, G.hc };
                const int64_t mo[2] = { 0, G.lr };
                launch_multi(G.kg, 2, Ms, mr, mo, Wr, g_hdX + Wr, g_hdY, g_natS);
            }
            else {
                launch_kind_r(G.kg, G.Mg, g_hdX + Wr, g_hdY, lr, Wr, G.Rg, g_natS);
                launch_kind_r(G.ki, G.Mi, g_hdX + Wr, g_hdY + lr, hc, Wr, G.Ri, g_natS);
            }
            hc_silu_scale_kernel << <(int)((lr + 255) / 256), 256, 0, g_natS >> > (g_hdY, lr, G.inv_hc);
            launch_kind_r(G.ku, G.Mu, g_hdY, g_hdY + HD_UP, Wr, lr, G.Ru, g_natS);
            // P11-H: window rows are consumed by the batched GEMMs (head,
            // GDN, router), which read x as T contiguous rows of stride C.
            // Row 0 (also the T=1 chain row) is the base; window row t
            // lives at base + t*E. g_rcCur is sized HD_E*VW >= VW*E.
            float* outd = G.chain ? g_rcCur + (size_t)G.rowoff * (size_t)E : g_hdO;
            hc_comb_kernel << <(int)((E + 255) / 256), 256, 0, g_natS >> > (
                g_hdX + Wr, g_hdY + HD_UP, outd, E, hc, G.inv_hc);
            cudaMemcpyAsync(g_hdHy, outd, (size_t)E * 4, cudaMemcpyDeviceToHost, g_natS);
            cudaMemcpyAsync(g_hdHy + E, g_hdY + lr, (size_t)hc * 4, cudaMemcpyDeviceToHost, g_natS);
            if (G.chain) {
                // cur already landed on-device (outd == g_rcCur). inj continues
                // on-device for hc_combine; the host mirror above feeds the
                // unchanged host consumers (router, experts, experts dots).
                cudaMemcpyAsync(g_rcInj, g_hdY + lr, (size_t)hc * 4, cudaMemcpyDeviceToDevice, g_natS);
                // D3c: publish LAST - stream order makes seq>=want imply the
                // g_hdHy mirrors above are already written.
                if (G.db) doorbell_publish(G.db->d_seq, g_natS);
            }
        }

        static bool native_hc_mix_impl(int sg, int kg, int si, int ki, int su, int ku,
            const char* key, const float* nw_host,
            const float* x, float* out, float* inj,
            int64_t lr, int64_t Wr, int64_t E, int64_t hc,
            float eps, float inv_hc, bool use_graph, bool chain,
            bool warm_only = false, int rowoff = 0) {
            if (g_agPend && !native_gemv_group_finish()) return false;
            if (g_asPend && !native_gemv_finish()) return false;
            if (!key || !nw_host) return false;
            // P11-H: chain-mode window rows are device-only (x/out/inj null:
            // inputs are the staged rc rows, outputs stay in device rows).
            // Host-stage (!chain) still requires all three.
            if (!warm_only && !chain && (!x || !out || !inj)) return false;
            if (lr <= 0 || Wr <= 0 || E <= 0 || hc <= 0 || hc > 8) return false;
            if (Wr != hc * E) return false;
            if (lr + hc > HD_UP) return false;
            if ((size_t)Wr > HD_WR || (size_t)E > HD_E) return false;
            if (!nat_valid(sg, lr, Wr) || !nat_valid(si, hc, Wr) || !nat_valid(su, Wr, lr)) return false;
            if (kg < 0 || kg > 6 || ki < 0 || ki > 6 || ku < 0 || ku > 6) return false;
            if (!nat_kind_cols_ok(kg, Wr) || !nat_kind_cols_ok(ki, Wr) || !nat_kind_cols_ok(ku, lr)) return false;
            if (!g_nat[sg].dM || !g_nat[si].dM || !g_nat[su].dM) return false;
            if (!hd_ensure()) return false;

            float* nw = hd_norm_dev(key, nw_host, Wr);
            if (!nw) return false;

            // Chain graphs differ from host-stage graphs in three edges
            // (norm input, comb output, extra inj D2D) - separate key, and
            // G.chain is part of the identity check below.
            const std::string k = chain
                ? std::string(key) + "#rc" + (rowoff ? "#" + std::to_string(rowoff) : std::string())
                : std::string(key);
            auto it = g_hcg.find(k);
            if (it == g_hcg.end()) {
                HcDevG G;
                G.chain = chain;
                G.rowoff = rowoff;
                G.db = chain ? db_for_key(key) : nullptr;
                G.nw = nw;
                G.Mg = g_nat[sg].dM; G.Mi = g_nat[si].dM; G.Mu = g_nat[su].dM;
                G.kg = kg; G.ki = ki; G.ku = ku;
                G.lr = lr; G.Wr = Wr; G.E = E; G.hc = hc;
                G.eps = eps; G.inv_hc = inv_hc;
                // Resolve R and the merged decision BEFORE capture: both may launch
                // and sync. Same discipline as native_hc_fused / group_submit.
                G.Rg = r_pick(kg, lr, Wr, G.Mg);
                G.Ri = r_pick(ki, hc, Wr, G.Mi);
                G.Ru = r_pick(ku, Wr, lr, G.Mu);
                const int mk[2] = { kg, ki };
                const int64_t mr[2] = { lr, hc };
                const int64_t mc[2] = { Wr, Wr };
                const int64_t mo[2] = { 0, lr };
                const int mR[2] = { G.Rg, G.Ri };
                const void* mM[2] = { G.Mg, G.Mi };
                // P11-G2b: the seed/multi probe and the subgraph build SYNC
                // g_natS; none may run inside a capture. The token walk
                // pre-warms every chain mix BEFORE BeginCapture
                // (native_hc_mix_dev_warm); the guard keeps a missed key
                // fail-safe instead of poisoning the capture.
                if (!g_step_cap) {
                    hd_seed_xn(Wr);
                    if (multi_eligible(2, mk, mr, mc))
                        G.multi = multi_decide(kg, 2, mM, mr, mo, (int)Wr, g_hdX + Wr, mR, g_natS);
                    if (G.multi) { ++g_multi_calls; g_multi_saved += 1; }
                }
                if (use_graph && !g_step_cap) {
                    if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
                    cudaGraph_t gr = nullptr;
                    if (cudaStreamBeginCapture(g_natS, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                        cudaGetLastError(); return false;
                    }
                    hd_enqueue(G);
                    if (cudaStreamEndCapture(g_natS, &gr) != cudaSuccess) {
                        cudaGetLastError(); return false;
                    }
                    if (cudaGraphInstantiate(&G.ex, gr, 0) != cudaSuccess) {
                        cudaGraphDestroy(gr); cudaGetLastError(); return false;
                    }
                    cudaGraphDestroy(gr);
                    // Upload ONCE. CUDA docs: cudaGraphUpload "can separate out
                    // the cost of allocation from the launch by performing all
                    // mappings for that graph immediately". MEASURED before this:
                    // 44.16 us/replay x 327,936 replays = 14.48 s, 88% of the
                    // entire dense launch term. Fail-soft: if upload is refused
                    // the launch uploads implicitly, so behaviour is unchanged.
                    if (cudaGraphUpload(G.ex, g_natS) != cudaSuccess) cudaGetLastError();
                    else if (cudaStreamSynchronize(g_natS) != cudaSuccess) cudaGetLastError();
                    ++g_hd_graphs;
                }
                it = g_hcg.emplace(k, G).first;
                if (warm_only) return true;   // P11-G2b: first-call warm, no enqueue
            }
            const HcDevG& G = it->second;
            // A captured graph bakes in the kind-specific kernel choice as well as
            // the pointers and shapes. Compare kinds too, so a re-admitted slot can
            // never replay a graph built for a different format.
            if (G.nw != nw || G.Mg != g_nat[sg].dM || G.Mi != g_nat[si].dM ||
                G.Mu != g_nat[su].dM || G.lr != lr || G.Wr != Wr ||
                G.E != E || G.hc != hc ||
                G.kg != kg || G.ki != ki || G.ku != ku ||
                G.chain != chain || G.rowoff != rowoff ||
                G.db != (chain ? db_for_key(key) : nullptr)) return false;
            // P11-H FIX: a warm call only needs the graph to EXIST and match.
            // Without this the second warm (a second capture family, e.g. the
            // window graph) fell through to the launch path and memcpy'd from
            // g_hdHy into out=nullptr -> access violation.
            if (warm_only) return true;

            // D3c: the expected counter value, read BEFORE the launch (the
            // host has waited for every previous publish of this site, so
            // *h_seq is exactly the count of past publishes here).
            Doorbell* db = G.db;
            const uint32_t db_want = db ? (uint32_t)(*(volatile uint32_t*)db->h_seq) + 1u : 0u;
            const auto t0 = std::chrono::steady_clock::now();
            if (!chain) memcpy(g_hdHx, x, (size_t)Wr * 4);
            const auto t1 = std::chrono::steady_clock::now();
            if (g_step_cap) {   // step graph (D10b): record the mix body inline.
                // The out/inj host mirrors ARE in the body (D2H to g_hdHy);
                // the doorbell wait + mirror copy move to the replay service
                // loop. Chain arm only: !chain would stage a stale host x.
                if (!chain) return false;
                hd_enqueue(G);
                if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
                return true;
            }
            if (G.ex) {
                const auto _gl0 = std::chrono::steady_clock::now();
                const bool _glok = (graph_launch(G.ex, g_natS) == cudaSuccess);
                g_hc_launch_ns += (uint64_t)std::chrono::duration_cast<
                    std::chrono::nanoseconds>(std::chrono::steady_clock::now() - _gl0).count();
                ++g_hc_replays;
                if (!_glok) { cudaGetLastError(); return false; }
            }
            else {
                hd_enqueue(G);
                if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            }
            const auto t2 = std::chrono::steady_clock::now();
            bool db_ok = false;
            if (db) {
                ++db->waits;
                db_ok = doorbell_wait(*db, db_want, g_natS, 500);
                if (!db_ok) {
                    ++g_db_timeouts;
                    fprintf(stderr, "  db: mix timeout (want=%u have=%u) -> streamSync fallback\n",
                        db_want, (unsigned)*(volatile uint32_t*)db->h_seq);
                }
            }
            if (!db_ok && cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
            const auto t3 = std::chrono::steady_clock::now();
            // P11-H: the window rows run device-only (chain output stays in
            // the rc device rows; no host mirrors). out/inj null = skip the
            // mirror copy AND the doorbell wait (same stream ordering).
            if (out && inj) {
                memcpy(out, g_hdHy, (size_t)E * 4);
                memcpy(inj, g_hdHy + E, (size_t)hc * 4);
            }
            const auto t4 = std::chrono::steady_clock::now();

            typedef std::chrono::nanoseconds ns_t;
            g_ns_h2d += std::chrono::duration_cast<ns_t>(t1 - t0).count();
            g_ns_launch += std::chrono::duration_cast<ns_t>(t2 - t1).count();
            g_ns_sync += std::chrono::duration_cast<ns_t>(t3 - t2).count();
            g_ns_d2h += std::chrono::duration_cast<ns_t>(t4 - t3).count();
            g_direct_calls += 3;
            ++g_group_calls;
            ++g_hd_calls;
            return true;
        }

            bool native_hc_mix(int sg, int kg, int si, int ki, int su, int ku,
                const char* key, const float* nw_host,
                const float* x, float* out, float* inj,
                int64_t lr, int64_t Wr, int64_t E, int64_t hc,
                float eps, float inv_hc, bool use_graph) {
                return native_hc_mix_impl(sg, kg, si, ki, su, ku, key, nw_host,
                    x, out, inj, lr, Wr, E, hc, eps, inv_hc, use_graph, false);
            }

            // P11-D D2 chain variant: the graph reads x from the permanent
            // device residual and writes out to the device cur; out/inj host
            // mirrors are still filled (host MoE consumers are unchanged).
            // The caller MUST have seeded the chain (rc_res_upload) for this
            // token/layer, and must not be on the g_ref (reference) path.
            bool native_hc_mix_dev(int sg, int kg, int si, int ki, int su, int ku,
                const char* key, const float* nw_host,
                const float* x, float* out, float* inj,
                int64_t lr, int64_t Wr, int64_t E, int64_t hc,
                float eps, float inv_hc, bool use_graph, int rowoff) {
                return native_hc_mix_impl(sg, kg, si, ki, su, ku, key, nw_host,
                    x, out, inj, lr, Wr, E, hc, eps, inv_hc, use_graph,
                    rc_chain_ok(), false, rowoff);
            }

            // P11-G2b: warm the first-call branch of the DEVICE (chain) mix OUTSIDE
            // the token capture - hd_ensure allocs, r_pick autotune, the multi
            // probe and the subgraph build all sync. Same discipline as
            // gemv_dev_prereg. Does not enqueue anything.
            bool native_hc_mix_dev_warm(int sg, int kg, int si, int ki, int su, int ku,
                const char* key, const float* nw_host,
                int64_t lr, int64_t Wr, int64_t E, int64_t hc,
                float eps, float inv_hc, bool use_graph, int rowoff) {
                if (!rc_chain_ok()) return false;
                return native_hc_mix_impl(sg, kg, si, ki, su, ku, key, nw_host,
                    nullptr, nullptr, nullptr, lr, Wr, E, hc, eps, inv_hc,
                    use_graph, true, true, rowoff);
            }

            int64_t native_hc_dev_calls() { return g_hd_calls; }
            int64_t native_hc_dev_graphs() { return g_hd_graphs; }

        // ---- P10a.4: device-only GEMV group --------------------------------
        // Appended at END of file deliberately: g_asPend, nat_valid,
        // nat_kind_cols_ok, r_pick, launch_kind_r are all defined above.
        // No ordering hazard.
        static std::map<int, int> g_gdR;
        static int64_t g_gd_dev_calls = 0;
        // Post-graph measurement (host launch API cost + device-side stream
        // event pairs, the method NVIDIA's cudaGraphPerfScaling sample uses;
        // the dense/moe/gdn phase windows are NOT reliable after graphs -
        // their syncs absorb other phases' queued GPU work). Sampling is
        // 1-in-4 tokens (calls%144<36) and each pair is read back with
        // cudaEventQuery - never a sync; print every 288th call (a 16-token
        // decode = 576 chain/body replays must report at least once). A (body graph) vs B (chain graph
        // + step GEMVs) become directly comparable: body-gpu should be
        // ~= chain-gpu + the ssm part of gemv-gpu. If body launches cost far
        // more than chain launches, the whole-body merge is launch-bound on
        // this driver and the design must change; if not, the GPU timeline
        // did.
        static uint64_t g_gd_launch_ns = 0, g_gd_body_launch_ns = 0;
        static uint64_t g_gd_gpu_ns = 0, g_gd_body_gpu_ns = 0, g_gd_gemv_gpu_ns = 0;
        static cudaEvent_t g_gemv_t0 = nullptr, g_gemv_t1 = nullptr;
        static bool g_gemv_tp = false;
        static void gd_timer_flush(cudaEvent_t t0, cudaEvent_t t1, bool& pending, uint64_t& acc) {
            if (!pending) return;
            if (cudaEventQuery(t1) != cudaSuccess) { cudaGetLastError(); return; }
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, t0, t1) == cudaSuccess) acc += (uint64_t)(ms * 1e6);
            else cudaGetLastError();
            pending = false;
        }
        static bool gd_timer_ensure(cudaEvent_t& t0, cudaEvent_t& t1) {
            if (t0) return true;
            if (cudaEventCreate(&t0) != cudaSuccess || cudaEventCreate(&t1) != cudaSuccess) {
                cudaGetLastError(); t0 = t1 = nullptr; return false;
            }
            return true;
        }

        // P11-E: autotune a group-GEMV plan OUTSIDE capture. During capture an
        // unregistered slot must REFUSE (r_pick syncs); the graph walk calls
        // every device GEMV it will replay, so any slot reachable only from a
        // captured tail (attn_out) is pre-registered here before capture.
        bool gemv_dev_prereg(int slot, int kind, int64_t rows, int64_t cols) {
            const bool v = nat_valid(slot, rows, cols);
            const bool k = !v || (kind >= 0 && kind <= 6 && nat_kind_cols_ok(kind, cols));
            const bool m = !k || g_nat[slot].dM != nullptr;
            if (v && k && m && g_gdR.find(slot) == g_gdR.end())
                g_gdR[slot] = r_pick(kind, rows, cols, g_nat[slot].dM);
            const bool have = v && k && m && g_gdR.find(slot) != g_gdR.end();
            // Quiet by request (owner 2026-12-29): one line per resolved
            // tensor at startup buried the real signals. FNX_TRACE=1 restores.
            if (fnx_trc_on())
                fprintf(stderr, "gemv prereg: slot %d kind %d %lldx%lld -> %d (valid=%d kind=%d dM=%d)\n",
                    slot, kind, (long long)rows, (long long)cols, (int)have, v, k, m);
            return have;
        }
        bool native_gemv_group_dev(int n, const int* slots, const int* kinds,
            const int64_t* rows, const int64_t* cols,
            const float* d_x, float* const* d_ys) {
            if (!g_natS || n < 1 || n > 8 || !slots || !kinds || !rows || !cols ||
                !d_x || !d_ys) return false;
            if (g_agPend && !native_gemv_group_finish()) return false;
            if (g_asPend && !native_gemv_finish()) return false;
            const int64_t C = cols[0];
            for (int i = 0; i < n; ++i) {
                if (!nat_valid(slots[i], rows[i], cols[i])) return false;
                if (cols[i] != C) return false;
                if (kinds[i] < 0 || kinds[i] > 6) return false;
                if (!nat_kind_cols_ok(kinds[i], C)) return false;
                if (!g_nat[slots[i]].dM || !d_ys[i]) return false;
            }
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(g_natS, &cs) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            const bool capturing = (cs != cudaStreamCaptureStatusNone);
            for (int i = 0; i < n; ++i) {
                if (g_gdR.find(slots[i]) == g_gdR.end()) {
                    if (capturing) return false;   // autotune syncs inside capture
                    g_gdR[slots[i]] = r_pick(kinds[i], rows[i], C, g_nat[slots[i]].dM);
                }
            }
            const bool meas = !capturing && gd_timer_ensure(g_gemv_t0, g_gemv_t1) &&
                ((g_gd_dev_calls % 144) < 36);
            if (meas) { gd_timer_flush(g_gemv_t0, g_gemv_t1, g_gemv_tp, g_gd_gemv_gpu_ns); cudaEventRecord(g_gemv_t0, g_natS); }
            for (int i = 0; i < n; ++i)
                launch_kind_r(kinds[i], g_nat[slots[i]].dM, d_x, d_ys[i],
                    (int)rows[i], (int)C, g_gdR[slots[i]], g_natS);
            if (meas) { cudaEventRecord(g_gemv_t1, g_natS); g_gemv_tp = (cudaGetLastError() == cudaSuccess); }
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            ++g_gd_dev_calls;
            if ((g_gd_dev_calls % 288) == 0)
                fprintf(stderr, "  gemv dev: %lld calls, gpu us=%llu\n",
                     (long long)g_gd_dev_calls,
                     (unsigned long long)(g_gd_gemv_gpu_ns / 1000));
            return true;
        }

        int64_t gdn_dev_calls() { return g_gd_dev_calls; }

        // ---- P10a.4: the GDN chain as ONE graph per layer --------------------
        // 10 submissions -> 1. Same pattern as native_hc_mix: pinned staging for
        // the Act-backed endpoints (gg/be/o can realloc), fixed device buffers,
        // capture on g_natS ThreadLocal, cudaGraphUpload once.
        // Keyed per gidx because state/hist/wT/sn differ per layer. eps/qsc/tiled
        // are baked into the nodes, so a change REFUSES rather than replays stale.
        struct GdnChainG {
            cudaGraphExec_t ex = nullptr;
            float eps = 0.f, qsc = 0.f; int tiled = -1;
            cudaEvent_t t0 = nullptr, t1 = nullptr; bool tp = false;
            const void* st = nullptr; const void* hi = nullptr;
            const void* wt = nullptr; const void* sn = nullptr;
        };
        static std::map<int, GdnChainG> g_gdcg;
        static int64_t g_gd_replays = 0, g_gd_graphs = 0;

        // T=1 per-layer pinned staging (D3b-1). Pure functions of gidx, so a
        // graph captured for gidx and all its later launches agree on the slot.
        static float* gd_pin_ab(int gidx) {
            return g_gd.pin_in +
                ((size_t)g_gd.maxT + (size_t)gidx) * (size_t)(2 * g_gd.Hv);
        }
        static float* gd_pin_o(int gidx) {
            return g_gd.pin_out +
                ((size_t)g_gd.maxT + (size_t)gidx) * (size_t)g_gd.inner;
        }

        // P11-H debug: env-gated internal-row hash (regions 1=conv,2=step,
        // 3=gate). No-op unless FNX_VW_DUMP is set.
        static bool gdnh_dbg(int gidx, int row, const float* dc,
            const float* dov, const float* dgg) {
            static const bool on = getenv("FNX_VW_DUMP")
                && (getenv("FNX_VW_DUMP")[0] == '1'
                    || getenv("FNX_VW_DUMP")[0] == '2');
            if (!on) return true;
            if (!gdnh_rec(gidx, row, 1, dc, g_natS)) return false;
            if (!gdnh_rec(gidx, row, 2, dov, g_natS)) return false;
            if (!gdnh_rec(gidx, row, 3, dgg, g_natS)) return false;
            return true;
        }
        static bool gdn_chain_enqueue(int gidx, int Hk, int Hv, int Sk,
            int qkvD, int inner, float eps, float qsc, int tiled, int ab_dev) {
            float* dgg = gdn_dev_gg(); float* dbe = gdn_dev_be();
            float* dq = gdn_dev_qn();  float* dk = gdn_dev_kn();
            float* dc = gdn_dev_conv(); float* dov = gdn_dev_o();
            float* pab = gd_pin_ab(gidx);
            if (!dgg || !dbe || !dq || !dk || !dc || !dov) return false;
            if (!ab_dev && !pab) return false;
            // P11-D phase B (ab_dev): the gate kernels are captured as IN-GRAPH
            // nodes (Strata rule: the host launches only the graph). pair_submit
            // precedes the replay on the same stream and leaves raw alpha in
            // gdn_dev_ab_out(), raw beta in dbe. No pinned-AB H2D node.
            if (ab_dev) {
                float* abo = gdn_dev_ab_out();
                float* ddt = gdn_dev_dt(gidx); float* dsa = gdn_dev_sa(gidx);
                if (!abo || !ddt || !dsa) return false;
                if (!native_gdn_beta_gate(dbe, Hv)) return false;
                if (!native_gdn_gate(abo, ddt, dsa, dgg, Hv)) return false;
            }
            if (!ab_dev &&
                cudaMemcpyAsync(dgg, pab, (size_t)Hv * 4,
                    cudaMemcpyHostToDevice, g_natS) != cudaSuccess) return false;
            if (!ab_dev &&
                cudaMemcpyAsync(dbe, pab + Hv, (size_t)Hv * 4,
                    cudaMemcpyHostToDevice, g_natS) != cudaSuccess) return false;
            if (!native_gdn_conv_silu(gdn_dev_hist(gidx), gdn_dev_qkv(),
                gdn_dev_wT(gidx), dc, qkvD)) return false;
            if (cudaMemcpyAsync(dq, dc, (size_t)(Hk * Sk) * 4,
                cudaMemcpyDeviceToDevice, g_natS) != cudaSuccess) return false;
            if (cudaMemcpyAsync(dk, dc + (size_t)(Hk * Sk), (size_t)(Hk * Sk) * 4,
                cudaMemcpyDeviceToDevice, g_natS) != cudaSuccess) return false;
            if (!native_gdn_l2(dq, Hk, eps, qsc)) return false;
            if (!native_gdn_l2(dk, Hk, eps, 1.0f)) return false;
            if (!native_gdn_step(gdn_dev_state(gidx), dq, dk,
                dc + 2 * (size_t)(Hk * Sk), dgg, dbe, dov, Hk, Hv, 0, 0, tiled)) return false;
            gdnh_dbg(gidx, 0, dc, dov, dgg);
            if (!native_gdn_epi(dov, gdn_dev_z(), gdn_dev_sn(gidx), Hv, eps)) return false;
            if (cudaMemcpyAsync(gd_pin_o(gidx), dov, (size_t)inner * 4,
                cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) return false;
            return true;
        }

        // D3b-2: the chain kernels WITHOUT the final o -> pinned D2H. A copy
        // of the enqueue body; the chain graph keeps its own copy, untouched.
        static bool gdn_chain_body(int gidx, int Hk, int Hv, int Sk,
            int qkvD, int inner, float eps, float qsc, int tiled, int ab_dev) {
            (void)inner;
            float* dgg = gdn_dev_gg(); float* dbe = gdn_dev_be();
            float* dq = gdn_dev_qn();  float* dk = gdn_dev_kn();
            float* dc = gdn_dev_conv(); float* dov = gdn_dev_o();
            float* pab = gd_pin_ab(gidx);
            if (!dgg || !dbe || !dq || !dk || !dc || !dov) return false;
            if (!ab_dev && !pab) return false;
            // D9 phase B: gate nodes in-graph (see gdn_chain_enqueue); the raw
            // AB was written by pair_submit before the replay.
            if (ab_dev) {
                float* abo = gdn_dev_ab_out();
                float* ddt = gdn_dev_dt(gidx); float* dsa = gdn_dev_sa(gidx);
                if (!abo || !ddt || !dsa) return false;
                if (!native_gdn_beta_gate(dbe, Hv)) return false;
                if (!native_gdn_gate(abo, ddt, dsa, dgg, Hv)) return false;
            }
            if (!ab_dev &&
                cudaMemcpyAsync(dgg, pab, (size_t)Hv * 4,
                    cudaMemcpyHostToDevice, g_natS) != cudaSuccess) return false;
            if (!ab_dev &&
                cudaMemcpyAsync(dbe, pab + Hv, (size_t)Hv * 4,
                    cudaMemcpyHostToDevice, g_natS) != cudaSuccess) return false;
            if (!native_gdn_conv_silu(gdn_dev_hist(gidx), gdn_dev_qkv(),
                gdn_dev_wT(gidx), dc, qkvD)) return false;
            if (cudaMemcpyAsync(dq, dc, (size_t)(Hk * Sk) * 4,
                cudaMemcpyDeviceToDevice, g_natS) != cudaSuccess) return false;
            if (cudaMemcpyAsync(dk, dc + (size_t)(Hk * Sk), (size_t)(Hk * Sk) * 4,
                cudaMemcpyDeviceToDevice, g_natS) != cudaSuccess) return false;
            if (!native_gdn_l2(dq, Hk, eps, qsc)) return false;
            if (!native_gdn_l2(dk, Hk, eps, 1.0f)) return false;
            if (!native_gdn_step(gdn_dev_state(gidx), dq, dk,
                dc + 2 * (size_t)(Hk * Sk), dgg, dbe, dov, Hk, Hv, 0, 0, tiled)) return false;
            gdnh_dbg(gidx, 0, dc, dov, dgg);
            if (!native_gdn_epi(dov, gdn_dev_z(), gdn_dev_sn(gidx), Hv, eps)) return false;
            return true;
        }

        // ---- P6e/P10a: gemm_t with DEVICE in and DEVICE out ------------------
        // A COPY, not an edit: native_gemm_t has its own callers. Same dequant +
        // cuBLAS path, but xs is already device fp32 and cuBLAS writes straight
        // into d_ys[i] (ldc = rows[i]). No H2D of x, no D2H, no host memcpy, no
        // sync -- so it can sit inside a capture.
        bool native_gemm_t_dev(int n, const int* slots, const int* kinds,
            const int64_t* rows, const int64_t* cols,
            const float* d_xs, int64_t xstride, float* const* d_ys, int T) {
            if (!gemm_t_wanted()) return false;
            if (n < 1 || n > 8 || T < 2 || !d_xs || !d_ys || !g_natS) return false;
            if (g_agPend || g_asPend) return false;   // caller drains first
            const int64_t C = cols[0];
            if (xstride != C) return false;
            int64_t maxrows = 0;
            for (int i = 0; i < n; ++i) {
                if (!nat_valid(slots[i], rows[i], cols[i])) return false;
                if (cols[i] != C) return false;
                if (kinds[i] < 0 || kinds[i] > 6) return false;
                if (!nat_kind_cols_ok(kinds[i], C)) return false;
                if (!g_nat[slots[i]].dM || !d_ys[i]) return false;
                if (rows[i] > maxrows) maxrows = rows[i];
            }
            const size_t nw = (size_t)maxrows * (size_t)C;
            const size_t nx = (size_t)T * (size_t)C;
            // gt_buf only grows; 0 for the device-out and landing regions we
            // do not use, so nothing shrinks and nothing new is allocated.
            if (!gt_buf(nw < 31457280u ? 31457280u : nw,
                nx < 3145728u ? 3145728u : nx, 0, 0)) return false;
            if (!g_gt_cublas) return false;   // created in reserve_workspaces
            if (cublasSetStream(g_gt_cublas, g_natS) != CUBLAS_STATUS_SUCCESS) return false;

            const float alpha = 1.0f, beta = 0.0f;
            const int cvb = (int)((nx + 255) / 256);
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(g_natS, &cs) != cudaSuccess) { cudaGetLastError(); return false; }
            const bool capturing = (cs != cudaStreamCaptureStatusNone);
            static bool warmed = false;
            if (!warmed) {
                if (capturing) return false;   // library load syncs; do it uncaptured
                const int64_t nw0 = rows[0] * C;
                gt_deq_kernel << <(int)((nw0 + 255) / 256), 256, 0, g_natS >> > (
                    kinds[0], g_nat[slots[0]].dM, g_gtW, rows[0], C);
                gt_cvt_kernel << <cvb, 256, 0, g_natS >> > (d_xs, g_gtXf, nx);
                for (int rep = 0; rep < 2; ++rep)
                    cublasGemmEx(g_gt_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        (int)rows[0], (int)T, (int)C,
                        &alpha, g_gtW, CUDA_R_16F, (int)C,
                        g_gtXf, CUDA_R_16F, (int)C,
                        &beta, d_ys[0], CUDA_R_32F, (int)rows[0],
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
                warmed = true;
                fprintf(stderr, "gemm_t_dev: warm-up done (rows=%lld cols=%lld T=%d)\n",
                    (long long)rows[0], (long long)C, T);
            }
            gt_cvt_kernel << <cvb, 256, 0, g_natS >> > (d_xs, g_gtXf, nx);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            for (int i = 0; i < n; ++i) {
                const int64_t nwi = rows[i] * C;
                gt_deq_kernel << <(int)((nwi + 255) / 256), 256, 0, g_natS >> > (
                    kinds[i], g_nat[slots[i]].dM, g_gtW, rows[i], C);
                if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
                if (cublasGemmEx(g_gt_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    (int)rows[i], (int)T, (int)C,
                    &alpha, g_gtW, CUDA_R_16F, (int)C,
                    g_gtXf, CUDA_R_16F, (int)C,
                    &beta, d_ys[i], CUDA_R_32F, (int)rows[i],
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) return false;
            }
            ++g_gt_calls;
            g_gt_launches += (uint64_t)(2 * n);
            return true;
        }

        // ---- T-batched chain. Same structure as the T=1 chain, keyed (gidx,T)
        // because T varies by chunk. Caller has already queued the qkv/gate GEMM
        // into gdn_dev_qkv()/gdn_dev_z(). h_gg/h_be are [T][Hv], h_o is [T][inner].
        static std::map<std::pair<int, int>, GdnChainG> g_gdcgT;
        static int64_t g_gdT_replays = 0, g_gdT_graphs = 0;

        static bool gdn_chain_T_enqueue(int gidx, int Hk, int Hv, int Sk,
            int qkvD, int inner, int T, float eps, float qsc, int tiled) {
            float* dgg = gdn_dev_gg(); float* dbe = gdn_dev_be();
            float* dq = gdn_dev_qn();  float* dk = gdn_dev_kn();
            float* dc = gdn_dev_conv(); float* dov = gdn_dev_o();
            if (!dgg || !dbe || !dq || !dk || !dc || !dov) return false;
            const size_t nh = (size_t)T * Hv * 4;
            if (cudaMemcpyAsync(dgg, g_gd.pin_in, nh, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) return false;
            if (cudaMemcpyAsync(dbe, g_gd.pin_in + (size_t)T * Hv, nh, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) return false;
            if (!native_gdn_conv_silu_T(gdn_dev_hist(gidx), gdn_dev_qkv(),
                gdn_dev_wT(gidx), dc, qkvD, T)) return false;
            const size_t qs = (size_t)Hk * Sk;
            if (!native_gdn_l2_T(dc, (size_t)qkvD, dq, qs, Hk, T, eps, qsc)) return false;
            if (!native_gdn_l2_T(dc + qs, (size_t)qkvD, dk, qs, Hk, T, eps, 1.0f)) return false;
            if (!native_gdn_step_T(gdn_dev_state(gidx), dq, dk,
                dc + 2 * qs, dgg, dbe, dov, Hk, Hv, T, tiled, (size_t)qkvD)) return false;
            if (!native_gdn_epi(dov, gdn_dev_z(), gdn_dev_sn(gidx), Hv * T, eps)) return false;
            if (cudaMemcpyAsync(g_gd.pin_out, dov, (size_t)T * inner * 4,
                cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) return false;
            return true;
        }

        bool native_gdn_chain_T(int gidx, int Hk, int Hv, int Sk, int qkvD, int inner,
            int T, float eps, float qsc, int tiled,
            const float* h_gg, const float* h_be, float* h_o) {
            if (!g_gd.ok || !g_gd.pin_in || !g_gd.pin_out || !g_natS) return false;
            if (gidx < 0 || gidx >= g_gd.n || T < 2 || T > g_gd.maxT) return false;
            if (!h_gg || !h_be || !h_o) return false;
            if (Sk != GDN_S || Hk <= 0 || Hv <= 0 || inner != Hv * Sk) return false;
            if (g_agPend || g_asPend) return false;
            if (g_gdT_verified != 1) return false;   // T-path parity gate

            GdnChainG& G = g_gdcgT[std::make_pair(gidx, T)];
            const void* st = gdn_dev_state(gidx); const void* hi = gdn_dev_hist(gidx);
            const void* wt = gdn_dev_wT(gidx);    const void* sn = gdn_dev_sn(gidx);
            if (!st || !hi || !wt || !sn) return false;
            if (!G.ex) {
                G.eps = eps; G.qsc = qsc; G.tiled = tiled;
                G.st = st; G.hi = hi; G.wt = wt; G.sn = sn;
                if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
                cudaGraph_t gr = nullptr;
                if (cudaStreamBeginCapture(g_natS, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                    cudaGetLastError(); return false;
                }
                const bool body = gdn_chain_T_enqueue(gidx, Hk, Hv, Sk, qkvD, inner, T, eps, qsc, tiled);
                const cudaError_t be = cudaGetLastError();
                if (!body || be != cudaSuccess) {
                    cudaGraph_t junk = nullptr;
                    cudaStreamEndCapture(g_natS, &junk);
                    if (junk) cudaGraphDestroy(junk);
                    cudaGetLastError(); G.ex = nullptr; return false;
                }
                if (cudaStreamEndCapture(g_natS, &gr) != cudaSuccess) { cudaGetLastError(); return false; }
                size_t nn = 0; cudaGraphGetNodes(gr, nullptr, &nn);
                if (nn == 0) { cudaGraphDestroy(gr); return false; }
                if (cudaGraphInstantiate(&G.ex, gr, 0) != cudaSuccess) {
                    cudaGraphDestroy(gr); cudaGetLastError(); G.ex = nullptr; return false;
                }
                cudaGraphDestroy(gr);
                if (cudaGraphUpload(G.ex, g_natS) != cudaSuccess) cudaGetLastError();
                else if (cudaStreamSynchronize(g_natS) != cudaSuccess) cudaGetLastError();
                ++g_gdT_graphs;
                if (fnx_trc_on())
                    fprintf(stderr, "  gdn chainT: L%d T=%d captured %zu nodes\n", gidx, T, nn);
            }
            if (G.eps != eps || G.qsc != qsc || G.tiled != tiled ||
                G.st != st || G.hi != hi || G.wt != wt || G.sn != sn) return false;

            const size_t nh = (size_t)T * Hv;
            memcpy(g_gd.pin_in, h_gg, nh * 4);
            memcpy(g_gd.pin_in + nh, h_be, nh * 4);
            if (fnx_trc_on())
                fprintf(stderr, "  gdn chainT: L%d T=%d graph launched (replay)\n", gidx, T);
            if (graph_launch(G.ex, g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
            ++g_gdT_replays;
            if (fnx_trc_on())
                fprintf(stderr, "  gdn chainT: L%d T=%d launched, syncing\n", gidx, T);
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
            if (fnx_trc_on())
                fprintf(stderr, "  gdn chainT: L%d T=%d sync ok\n", gidx, T);
            memcpy(h_o, g_gd.pin_out, (size_t)T * inner * 4);
            return true;
        }
        // ---- P11-H: verification-window GDN chain. NEVER mutates persistent
        // state: conv reads the current hist only (native_gdn_conv_win), the
        // recurrence evolves the state in-kernel without writeback
        // (native_gdn_step_TR, writeback=0). Outputs are [T]-row staged in the
        // SAME scratch the T-batched path uses, and the window graph re-reads
        // pinned gg/be staging per replay. The COMMIT graph (captured once per
        // gidx) advances exactly r = *d_rdev rows:
        //   native_gdn_hist_commit (bit-exact sequential conv advance) then
        //   native_gdn_step_TR(writeback=1) on the same staged rows.
        static bool gdn_chain_w_enqueue(int gidx, int Hk, int Hv, int Sk,
            int qkvD, int inner, int T, float eps, float qsc, int tiled,
            int ab_dev) {
            float* dgg = gdn_dev_gg(); float* dbe = gdn_dev_be();
            float* dq = gdn_dev_qn();  float* dk = gdn_dev_kn();
            float* dc = gdn_dev_conv(); float* dov = gdn_dev_o();
            if (!dgg || !dbe || !dq || !dk || !dc || !dov) return false;
            if (ab_dev) {
                // Same in-graph gate nodes as the T=1 chain (see
                // gdn_chain_enqueue): raw alpha in gdn_dev_ab_out_w(),
                // raw beta rows already staged at gdn_dev_be() by
                // gdn_ab_pair_submit of the walk.
                float* abo = gdn_dev_ab_out_w();
                float* ddt = gdn_dev_dt(gidx); float* dsa = gdn_dev_sa(gidx);
                if (!abo || !ddt || !dsa) return false;
                if (!native_gdn_beta_gate(dbe, T * Hv)) return false;
                if (!native_gdn_gate(abo, ddt, dsa, dgg, T * Hv)) return false;
                if (g_step_cap) {
                    // variant 6 = gate(a) rows, variant 7 = beta rows.
                    for (int t = 0; t < T; ++t) {
                        vw_nan_rec_buf(gidx, t, dgg + (size_t)t * Hv, Hv, 6, g_natS);
                        vw_nan_rec_buf(gidx, t, dbe + (size_t)t * Hv, Hv, 7, g_natS);
                    }
                }
            } else {
                const size_t nh = (size_t)T * Hv * 4;
                if (cudaMemcpyAsync(dgg, g_gd.pin_in, nh, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) return false;
                if (cudaMemcpyAsync(dbe, g_gd.pin_in + nh, nh, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) return false;
            }
            if (g_step_cap) {
                // variant 8 = staged qkv rows (the conv's input).
                for (int t = 0; t < T; ++t)
                    vw_nan_rec_buf(gidx, t, gdn_dev_qkv() + (size_t)t * qkvD, qkvD, 8, g_natS);
            }
            if (!native_gdn_conv_win(gdn_dev_hist(gidx), gdn_dev_qkv(),
                gdn_dev_wT(gidx), dc, qkvD, T)) return false;
            // P11-H debug (capture only): per-row NaN scan after conv and
            // after the recurrence - the post-attn/post-moe pair cannot
            // say which node of the chain first sees the NaN. Slot index
            // is gidx (per-layer unique, < 64).
            if (g_step_cap) {
                for (int t = 0; t < T; ++t)
                    vw_nan_rec_buf(gidx, t, dc + (size_t)t * qkvD, qkvD, 2, g_natS);
            }
            const size_t qs = (size_t)Hk * Sk;
            if (!native_gdn_l2_T(dc, (size_t)qkvD, dq, qs, Hk, T, eps, qsc))
                return false;
            if (!native_gdn_l2_T(dc + qs, (size_t)qkvD, dk, qs, Hk, T, eps, 1.0f))
                return false;
            if (g_step_cap) {
                // variant 9 = l2'd q rows (the recurrence's input).
                for (int t = 0; t < T; ++t)
                    vw_nan_rec_buf(gidx, t, dq + (size_t)t * qs, qs, 9, g_natS);
            }
            if (!native_gdn_step_TR(gdn_dev_state(gidx), dq, dk,
                dc + 2 * qs, dgg, dbe, dov, Hk, Hv, T, tiled, (size_t)qkvD,
                nullptr, 0)) return false;
            if (g_step_cap) {
                for (int t = 0; t < T; ++t) {
                    vw_nan_rec_buf(gidx, t, dov + (size_t)t * inner, inner, 3, g_natS);
                    // variant 4 = z rows (epi gate input), variant 5 = the
                    // epi output. z clean + epi-out NaN = the epi itself;
                    // z NaN = the gate-projection staging is broken.
                    vw_nan_rec_buf(gidx, t, gdn_dev_z() + (size_t)t * inner, inner, 4, g_natS);
                    gdnh_dbg(gidx, t, dc + (size_t)t * qkvD,
                        dov + (size_t)t * inner, dgg + (size_t)t * Hv);
                }
            }
            if (!native_gdn_epi(dov, gdn_dev_z(), gdn_dev_sn(gidx), Hv * T, eps)) return false;
            if (g_step_cap) {
                for (int t = 0; t < T; ++t)
                    vw_nan_rec_buf(gidx, t, dov + (size_t)t * inner, inner, 5, g_natS);
            }
            if (!g_step_cap) {
                // The capture path keeps o on-device (the ssm_out GEMM reads
                // gdn_dev_o()); the warmup arm pulls it back for validation.
                if (cudaMemcpyAsync(g_gd.pin_out, dov, (size_t)T * inner * 4,
                    cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) return false;
            }
            return true;
        }
        bool native_gdn_chain_w(int gidx, int Hk, int Hv, int Sk, int qkvD,
            int inner, int T, float eps, float qsc, int tiled,
            const float* h_gg, const float* h_be, float* h_o, int ab_dev) {
            if (!g_gd.ok || !g_natS) return false;
            if (!ab_dev && (!h_gg || !h_be)) return false;
            if (gidx < 0 || gidx >= g_gd.n) return false;
            if (T < 2 || T > VW_MAXT || T > g_gd.maxT) return false;
            if (Sk != GDN_S || Hk <= 0 || Hv <= 0 || inner != Hv * Sk) return false;
            if (g_agPend || g_asPend) return false;   // caller drains first
            if (!ab_dev) {
                const size_t nh = (size_t)T * Hv;
                memcpy(g_gd.pin_in, h_gg, nh * 4);
                memcpy(g_gd.pin_in + nh, h_be, nh * 4);
            }
            if (!gdn_chain_w_enqueue(gidx, Hk, Hv, Sk, qkvD, inner, T,
                eps, qsc, tiled, ab_dev))
                return false;
            if (!g_step_cap) {
                if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
            }
            return true;
        }
        // h_o copy-out for the non-captured warmup arm (post-sync only).
        bool native_gdn_chain_w_fetch(float* h_o, int T, int inner) {
            if (!g_gd.ok || T < 2 || T > VW_MAXT || T > g_gd.maxT) return false;
            memcpy(h_o, g_gd.pin_out, (size_t)T * inner * 4);
            return true;
        }
        bool native_gdn_commit_w(int gidx, int Hk, int Hv, int Sk, int qkvD,
            int T, int tiled, const int* d_rdev) {
            if (!g_gd.ok || !g_natS) return false;
            if (gidx < 0 || gidx >= g_gd.n) return false;
            if (T < 2 || T > VW_MAXT || T > g_gd.maxT) return false;
            if (Sk != GDN_S || Hk <= 0 || Hv <= 0) return false;
            float* dgg = gdn_dev_gg(); float* dbe = gdn_dev_be();
            float* dq = gdn_dev_qn();  float* dk = gdn_dev_kn();
            float* dc = gdn_dev_conv(); float* dov = gdn_dev_o();
            if (!dgg || !dbe || !dq || !dk || !dc || !dov) return false;
            if (!native_gdn_hist_commit(gdn_dev_hist(gidx), gdn_dev_qkv(),
                d_rdev, qkvD, T)) return false;
            const size_t qs = (size_t)Hk * Sk;
            if (!native_gdn_step_TR(gdn_dev_state(gidx), dq, dk,
                dc + 2 * qs, dgg, dbe, dov, Hk, Hv, T, tiled, (size_t)qkvD,
                d_rdev, 1)) return false;
            return true;
        }

        // ---- P10a.4: QSA partial RoPE on device ------------------------------
        // Table per (t,i) shared by ALL heads -- the host recomputes cos/sin per
        // head, 26x redundant. double pow/cos/sin then cast to float, matching
        // the host's `(float)cos((double)pos * freq[i])` exactly.
        // ================= P11-D: device-side per-step scalars (L5) ============
        // Graph nodes freeze kernel ARGUMENTS at capture; buffers are re-read at
        // replay. Every per-step scalar therefore lives in device memory. A
        // __device__ symbol's address is fixed for the process lifetime, so a
        // captured node may reference it directly. It is filled from pinned
        // scratch on g_natS before any reader (stream order). Consumers as of
        // P11-D: rope pos_start; (next) QSA n_vis/pos, FA2 n_kv/pos/nsplit.
        struct StepParams {
            long long pos_start;
            int n_vis, n_kv, nsplit, pad;
        };
        __device__ StepParams g_step;

        static StepParams* g_stepPin = nullptr;
        // STRATA RULE (host_graph_launch.hpp, pcie-frac service loop): during a
        // stream capture every host<->device memcpy is illegal and INVALIDATES
        // the capture - the call itself reports success, so the error only
        // surfaces at the next kernel launch guard. Per-step scalars therefore
        // travel through MAPPED pinned memory + an in-graph copy node; the host
        // writes need no CUDA call at all, per token or per capture.
        enum { ST_ROPE = 0, ST_IDX = 1, ST_FA2 = 2, ST_NSLOT = 3 };
        static int32_t* g_stepMapH = nullptr;
        static void* g_stepDev = nullptr;
        static bool step_upload(const StepParams& p, int slot = ST_ROPE) {
            if (!g_natS) return false;
            if (g_step_cap) {
                // Capture walk: no H2D. Write this consumer's mapped slot and
                // record the copy node (D3a pattern, replay-legal). Per-slot:
                // rope/indexer/fa2 parameters differ within one token, and at
                // replay every copy node re-reads its OWN slot.
                if (slot < 0 || slot >= ST_NSLOT || !step_mapped_init()) return false;
                memcpy(g_stepMapH + (size_t)slot * (sizeof(StepParams) / 4),
                    &p, sizeof(StepParams));
                return step_copy_node(g_natS, slot);
            }
            if (!g_stepPin) {   // allocated pre-pin by step_mapped_init
                ws_refused("step_upload pinned staging");
                return false;
            }
            memcpy(g_stepPin, &p, sizeof(StepParams));
            if (cudaMemcpyToSymbolAsync(g_step, g_stepPin, sizeof(StepParams), 0,
                cudaMemcpyHostToDevice, g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
            return true;
        }

        // P11-D D10b: graph-safe g_step refresh. The mapped block's address
        // is fixed, g_step's symbol address is fixed - the in-graph
        // copy_i32_from_mapped node re-reads it every replay; the host writes
        // token/pos/n_kv into the mapped ints with NO CUDA call per token
        // (Strata's per-token 8 B memcpyAsync, without the copy call).
        bool step_mapped_init() {
            if (g_stepMapH) return true;
            if (!g_stepDev && cudaGetSymbolAddress(&g_stepDev, g_step) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            // One mapped slot per consumer (ST_*): at replay each in-graph copy
            // node re-reads its own slot, so rope/indexer/fa2 keep distinct
            // parameters within one token.
            if (cudaHostAlloc((void**)&g_stepMapH,
                (size_t)ST_NSLOT * sizeof(StepParams),
                cudaHostAllocMapped) != cudaSuccess) {
                cudaGetLastError(); g_stepMapH = nullptr; return false;
            }
            memset(g_stepMapH, 0, (size_t)ST_NSLOT * sizeof(StepParams));
            if (!g_stepPin && cudaHostAlloc((void**)&g_stepPin, sizeof(StepParams),
                cudaHostAllocDefault) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            return true;
        }
        // External pin points (model_spec hot arena via host_register above;
        // expert_arena direct cudaHostRegister) latch the same way.
        void ws_mark_pinned() { g_ws_pinned = true; }
        int32_t* step_mapped_host() { return g_stepMapH; }
        bool step_copy_node(cudaStream_t s, int slot) {
            if (!g_stepMapH || !g_stepDev || !s || slot < 0 || slot >= ST_NSLOT)
                return false;
            copy_i32_from_mapped((int32_t*)g_stepDev,
                g_stepMapH + (size_t)slot * (sizeof(StepParams) / 4),
                (int64_t)(sizeof(StepParams) / 4), s);
            return cudaGetLastError() == cudaSuccess;
        }

        // Same computation as fnx_rope_table_kernel, position read from g_step
        // (bit-identical: identical inputs, identical fp64 chain).
        __global__ void fnx_rope_table_dev_kernel(float* __restrict__ cs, int half, int nr,
            int T, double base) {
            const int idx = blockIdx.x * blockDim.x + threadIdx.x;
            const int total = T * half;
            if (idx >= total) return;
            const int t = idx / half, i = idx - t * half;
            const long long pos_start = g_step.pos_start;
            const double f = 1.0 / pow(base, (double)(2 * i) / (double)nr);
            const double posd = (double)(pos_start + t) * f;
            cs[(size_t)idx] = (float)cos(posd);
            cs[(size_t)total + (size_t)idx] = (float)sin(posd);
        }

        __global__ void fnx_rope_table_kernel(float* __restrict__ cs, int half, int nr,
            int T, long long pos_start, double base) {
            const int idx = blockIdx.x * blockDim.x + threadIdx.x;
            const int total = T * half;
            if (idx >= total) return;
            const int t = idx / half, i = idx - t * half;
            const double f = 1.0 / pow(base, (double)(2 * i) / (double)nr);
            const double th = (double)(pos_start + t) * f;
            cs[(size_t)idx] = (float)cos(th);
            cs[(size_t)total + (size_t)idx] = (float)sin(th);
        }
// GATE: both paths must produce bit-identical cs tables, or the dev
// path is disabled (fail-closed) and the arg path runs.
static bool rope_dev_selftest() {
    const int half = 64, nr = 128, T = 4, tot = T * half;
    const double base = 1000000.0;
    float* c1 = nullptr; float* c2 = nullptr;
    if (cudaMalloc(&c1, tot * 2 * 4) != cudaSuccess ||
        cudaMalloc(&c2, tot * 2 * 4) != cudaSuccess) {
        cudaGetLastError(); if (c1) cudaFree(c1); if (c2) cudaFree(c2); return false;
    }
    const long long posv[4] = { 0, 1, 4095, 34160 };
    bool ok = true;
    for (int s = 0; s < 4 && ok; ++s) {
        fnx_rope_table_kernel << <(tot + 127) / 128, 128, 0, g_natS >> > (
            c1, half, nr, T, posv[s], base);
        StepParams p; p.pos_start = posv[s]; p.n_vis = p.n_kv = p.nsplit = p.pad = 0;
        if (!step_upload(p)) { ok = false; break; }
        fnx_rope_table_dev_kernel << <(tot + 127) / 128, 128, 0, g_natS >> > (
            c2, half, nr, T, base);
        if (cudaStreamSynchronize(g_natS) != cudaSuccess) { ok = false; break; }
        std::vector<float> a(tot * 2), b(tot * 2);
        if (cudaMemcpy(a.data(), c1, tot * 8, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(b.data(), c2, tot * 8, cudaMemcpyDeviceToHost) != cudaSuccess) { ok = false; break; }
        if (memcmp(a.data(), b.data(), tot * 8) != 0) {
            fprintf(stderr, "  rope_dev selftest: pos=%lld BITS DIFFER\n", posv[s]);
            ok = false;
        }
    }
    cudaFree(c1); cudaFree(c2); cudaGetLastError();
    fprintf(stderr, "  rope_dev selftest: pos 0/1/4095/34160 %s\n", ok ? "BIT-EXACT PASS" : "FAIL");
    return ok;
}

        __global__ void fnx_rope_apply_kernel(float* __restrict__ x,
            const float* __restrict__ cs, int half, int rows_per_t, int T,
            int dh, int gj) {
            const int idx = blockIdx.x;
            const int t = idx / rows_per_t;
            if (t >= T) return;
            const int r = idx - t * rows_per_t;
            const int i = threadIdx.x;
            if (i >= half) return;
            float* p = x + ((size_t)t * rows_per_t + r) * dh;
            const float c = cs[(size_t)t * half + i];
            const float s = cs[(size_t)T * half + (size_t)t * half + i];
            const int ia = gj ? 2 * i : i;
            const int ib = gj ? 2 * i + 1 : i + half;
            const float a = p[ia], b = p[ib];
            p[ia] = a * c - b * s;
            p[ib] = a * s + b * c;
        }

        // Host q/k in and out. Staging costs T*(Hq+Hkv)*Dh*4 each way; the clean
        // version (no copies) arrives with the QSA chain keeping q/k on device.
        bool native_rope_staged(float* h_q, float* h_k, int Hq, int Hkv, int Dh,
            int nr, int T, long long pos_start, double base, int gj) {
            if (!g_gd.ok || !g_natS || !h_q || !h_k) return false;
            if (Hq <= 0 || Hkv <= 0 || Dh <= 0 || Dh > 256 || T <= 0 || T > g_gd.maxT) return false;
            if (nr <= 0 || (nr & 1) || nr > Dh || Hq > 32 || Hkv > 4) return false;
            if (g_agPend || g_asPend) return false;
            const int half = nr / 2;
            float* cs = g_gd.scr + g_gd.ort;
            float* dq = g_gd.scr + g_gd.orq;
            float* dk = dq + (size_t)T * Hq * Dh;
            const size_t nq = (size_t)T * Hq * Dh, nk = (size_t)T * Hkv * Dh;
            const int tot = T * half;
            if (cudaMemcpyAsync(dq, h_q, nq * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(dk, h_k, nk * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            static const bool pos_dev = []() {
                const char* e = getenv("FNX_POS_DEV"); return !e || *e != '0';
            }();
            // fail-closed: dev path only after its bit-exact selftest passed
            static int rope_dev_ok = -1;
            if (pos_dev && rope_dev_ok < 0) rope_dev_ok = rope_dev_selftest() ? 1 : 0;
            if (pos_dev && rope_dev_ok == 1) {
                StepParams p; p.pos_start = pos_start;
                p.n_vis = p.n_kv = p.nsplit = p.pad = 0;
                if (!step_upload(p)) return false;
                fnx_rope_table_dev_kernel << <(tot + 127) / 128, 128, 0, g_natS >> > (
                    cs, half, nr, T, base);
            }
            else fnx_rope_table_kernel << <(tot + 127) / 128, 128, 0, g_natS >> > (
                cs, half, nr, T, pos_start, base);
            fnx_rope_apply_kernel << <T * Hq, half, 0, g_natS >> > (
                dq, cs, half, Hq, T, Dh, gj);
            fnx_rope_apply_kernel << <T * Hkv, half, 0, g_natS >> > (
                dk, cs, half, Hkv, T, Dh, gj);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            if (cudaMemcpyAsync(h_q, dq, nq * 4, cudaMemcpyDeviceToHost, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(h_k, dk, nk * 4, cudaMemcpyDeviceToHost, g_natS) != cudaSuccess ||
                cudaStreamSynchronize(g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            return true;
        }

        // ---- P11-D D4a: QSA head chain (projections -> split/norm -> rope) ----
        // One stream sequence for the QSA layer's front half at T=1, replacing
        // the host-staged gemv_gpu_group_t + per-head rms_norm_w loop +
        // native_rope_staged staging. Split/norm is BIT-EXACT with forward.cpp
        // rms_norm_w: same two-accumulator AVX order as sq_sum_f32 (which has
        // no tail for Dh % 16 == 0, the only shapes this path admits), the same
        // 1.0f/sqrtf(sc/n + eps), and the same (x*sc)*w rounding order.
        // Thread = one head row; q threads also copy the gate row (Qf layout is
        // per-head [q|gate] interleaved), k rows also copy v.
        __global__ void fnx_qsa_split_norm_kernel(
            const float* __restrict__ Qf, const float* __restrict__ Kf,
            const float* __restrict__ Vf, const float* __restrict__ wq,
            const float* __restrict__ wk,
            float* __restrict__ q, float* __restrict__ k,
            float* __restrict__ v, float* __restrict__ g,
            int Hq, int Hkv, int Dh, float eps)
        {
            const int row = blockIdx.x * blockDim.x + threadIdx.x;
            const bool isQ = row < Hq;
            const bool isK = !isQ && row < Hq + Hkv;
            if (!isQ && !isK) return;
            const float* src = isQ ? (Qf + (size_t)row * 2 * Dh)
                : (Kf + (size_t)(row - Hq) * Dh);
            float* dst = isQ ? (q + (size_t)row * Dh) : (k + (size_t)(row - Hq) * Dh);
            const float* w = isQ ? wq : wk;
            float a0[8], a1[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) { a0[j] = 0.f; a1[j] = 0.f; }
            for (int i = 0; i + 16 <= Dh; i += 16) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) a0[j] = fmaf(src[i + j], src[i + j], a0[j]);
                #pragma unroll
                for (int j = 0; j < 8; ++j) a1[j] = fmaf(src[i + 8 + j], src[i + 8 + j], a1[j]);
            }
            // Host tail (acc += x*x sequentially) is unreachable here: the
            // wrapper admits Dh % 16 == 0 only. Assert-by-refusal, not here.
            float s[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) s[j] = a0[j] + a1[j];
            float t[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) t[j] = s[j] + s[j + 4];
            const float acc = (t[0] + t[1]) + (t[2] + t[3]);
            // FastMath is ON for this translation unit; only the _rn variants
            // match the host's SSE divss/sqrtss bit for bit.
            const float sc = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(acc, (float)Dh) + eps));
            #pragma unroll 4
            for (int i = 0; i < Dh; ++i) dst[i] = (src[i] * sc) * w[i];
            if (isQ) {
                const float* gsrc = src + Dh; float* gdst = g + (size_t)row * Dh;
                #pragma unroll 4
                for (int i = 0; i < Dh; ++i) gdst[i] = gsrc[i];
            }
            else {
                const float* vsrc = Vf + (size_t)(row - Hq) * Dh;
                float* vdst = v + (size_t)(row - Hq) * Dh;
                #pragma unroll 4
                for (int i = 0; i < Dh; ++i) vdst[i] = vsrc[i];
            }
        }

        // Selftest at the real QSA shape; compares against a host copy of the
        // forward.cpp reference (AVX order re-emitted in scalar float with fmaf).
        static bool qsa_split_norm_selftest() {
            const int Hq = 24, Hkv = 2, Dh = 256; const float eps = 1e-6f;
            std::vector<float> Qf((size_t)Hq * 2 * Dh), Kf((size_t)Hkv * Dh),
                Vf((size_t)Hkv * Dh), wq(Dh), wk(Dh);
            uint64_t s0 = 0x9E3779B97F4A7C15ull;
            auto rnd = [&]() { s0 ^= s0 << 13; s0 ^= s0 >> 7; s0 ^= s0 << 17;
                return (float)((double)(s0 >> 11) / 9007199254740992.0) * 2.f - 1.f; };
            for (auto& x : Qf) x = rnd();
            for (auto& x : Kf) x = rnd();
            for (auto& x : Vf) x = rnd();
            for (auto& x : wq) x = rnd() * 2.f;
            for (auto& x : wk) x = rnd() * 2.f;
            std::vector<float> q((size_t)Hq * Dh), k((size_t)Hkv * Dh),
                v((size_t)Hkv * Dh), g((size_t)Hq * Dh);
            // Host reference, same order as the kernel and forward.cpp.
            auto ref_norm = [&](const float* x, float* y, const float* w) {
                float a0[8], a1[8];
                for (int j = 0; j < 8; ++j) { a0[j] = 0.f; a1[j] = 0.f; }
                for (int i = 0; i + 16 <= Dh; i += 16) {
                    for (int j = 0; j < 8; ++j) a0[j] = fmaf(x[i + j], x[i + j], a0[j]);
                    for (int j = 0; j < 8; ++j) a1[j] = fmaf(x[i + 8 + j], x[i + 8 + j], a1[j]);
                }
                float t[4];
                for (int j = 0; j < 4; ++j) t[j] = (a0[j] + a1[j]) + (a0[j + 4] + a1[j + 4]);
                const float acc = (t[0] + t[1]) + (t[2] + t[3]);
                const float sc = 1.0f / sqrtf(acc / (float)Dh + eps);
                for (int i = 0; i < Dh; ++i) y[i] = (x[i] * sc) * w[i];
            };
            for (int h = 0; h < Hq; ++h) {
                ref_norm(&Qf[(size_t)h * 2 * Dh], &q[(size_t)h * Dh], wq.data());
                for (int i = 0; i < Dh; ++i) g[(size_t)h * Dh + i] = Qf[(size_t)h * 2 * Dh + Dh + i];
            }
            for (int h = 0; h < Hkv; ++h) {
                ref_norm(&Kf[(size_t)h * Dh], &k[(size_t)h * Dh], wk.data());
                for (int i = 0; i < Dh; ++i) v[(size_t)h * Dh + i] = Vf[(size_t)h * Dh + i];
            }
            // Device run through the real scratch regions. Raw Kf/Vf inputs use
            // the orq staging area (TT*(32+4)*256 floats, unused while this runs).
            if (!g_gd.ok || !g_natS) return false;
            fprintf(stderr, "  qsa selftest: enter\n");
            float* dQf = g_gd.scr + g_gd.oqf; float* dqa = g_gd.scr + g_gd.oqa;
            float* dka = g_gd.scr + g_gd.okq; float* dva = g_gd.scr + g_gd.oqv;
            float* dga = g_gd.scr + g_gd.ogq; float* dnq = g_gd.scr + g_gd.onq;
            float* dnk = g_gd.scr + g_gd.onk;
            float* dKf = g_gd.scr + g_gd.orq; float* dVf = dKf + (size_t)4 * 256;
            bool ok = true;
            ok = cudaMemcpyAsync(dQf, Qf.data(), Qf.size() * 4, cudaMemcpyHostToDevice, g_natS) == cudaSuccess && ok;
            ok = cudaMemcpyAsync(dKf, Kf.data(), Kf.size() * 4, cudaMemcpyHostToDevice, g_natS) == cudaSuccess && ok;
            ok = cudaMemcpyAsync(dVf, Vf.data(), Vf.size() * 4, cudaMemcpyHostToDevice, g_natS) == cudaSuccess && ok;
            ok = cudaMemcpyAsync(dnq, wq.data(), (size_t)Dh * 4, cudaMemcpyHostToDevice, g_natS) == cudaSuccess && ok;
            ok = cudaMemcpyAsync(dnk, wk.data(), (size_t)Dh * 4, cudaMemcpyHostToDevice, g_natS) == cudaSuccess && ok;
            if (!ok || cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
            fnx_qsa_split_norm_kernel<<<1, 32, 0, g_natS>>>(
                dQf, dKf, dVf, dnq, dnk, dqa, dka, dva, dga, Hq, Hkv, Dh, eps);
            ok = cudaGetLastError() == cudaSuccess &&
                cudaStreamSynchronize(g_natS) == cudaSuccess;
            if (!ok) { cudaGetLastError(); return false; }
            fprintf(stderr, "  qsa selftest: kernel done\n");
            std::vector<float> gq(q.size()), gk(k.size()), gv(v.size()), gg(g.size());
            ok = cudaMemcpy(gq.data(), dqa, gq.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess && ok;
            ok = cudaMemcpy(gk.data(), dka, gk.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess && ok;
            ok = cudaMemcpy(gv.data(), dva, gv.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess && ok;
            ok = cudaMemcpy(gg.data(), dga, gg.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess && ok;
            if (!ok) { cudaGetLastError(); return false; }
            size_t bad = 0;
            auto cmp = [&](const float* got, const float* exp, size_t n, const char* tag) {
                for (size_t i = 0; i < n; ++i) if (got[i] != exp[i]) {
                    if (!bad) {
                        float hv = exp[i], dv = got[i];
                        unsigned hb, db; memcpy(&hb, &hv, 4); memcpy(&db, &dv, 4);
                        fprintf(stderr, "  qsa selftest: first %s[%zu] host=%.9g (0x%08X) dev=%.9g (0x%08X)\n",
                            tag, i, hv, hb, dv, db);
                    }
                    ++bad;
                }
            };
            cmp(gq.data(), q.data(), q.size(), "q");
            cmp(gk.data(), k.data(), k.size(), "k");
            cmp(gv.data(), v.data(), v.size(), "v");
            cmp(gg.data(), g.data(), g.size(), "g");
            if (bad) fprintf(stderr, "  qsa head selftest: split_norm %zu BITS DIFFER\n", bad);
            else fprintf(stderr, "  qsa head selftest: split_norm BIT-EXACT PASS\n");
            cudaGetLastError();
            return bad == 0;
        }

        // ktest entry: standalone, no model. Reserves a tiny GDN workspace
        // (the QSA chain reuses g_gd.scr regions) and runs the real gate.
        bool qsa_head_selftest() {
            if (!nat_init()) return false;
            if (!g_gd.ok && !gdn_dev_reserve(1, 4, 1, 64, 128, 128, 4, 512, 0)) return false;
            return qsa_split_norm_selftest();
        }

        // P11-D D4a entry point. dcur is the on-device mixA residual row (T=1).
        // qkv GEMV -> split/norm -> rope all queue on g_natS; ONE sync at the
        // tail returns normed+roped q/k, raw v and the gate row to host.
        // Graph-capturable once the caller drops that tail sync (D6).
        static int g_qsn_ok = -1;
        static int64_t g_qsn_calls = 0, g_qsn_refus = 0;
        // P11-D D10b: capture-safe norm-weight residency. A pageable host->
        // device memcpy is legal in eager but INVALIDATES a stream capture
        // (the call itself reports success) - this killed the D10b walk at
        // the first QSA layer. Upload once on first eager use; under capture
        // only look up. No allocation anywhere: the pool is reserved in
        // gdn_dev_reserve (no cudaMalloc at steady state).
        static const float* g_qsnWh[2][24];
        static int g_qsnWn[2] = { 0, 0 };
        static float* qsn_w_row(const float* h, int n, int pool) {
            if (!h || n < 1 || n > 256 || pool < 0 || pool > 1) return nullptr;
            for (int i = 0; i < g_qsnWn[pool]; ++i)
                if (g_qsnWh[pool][i] == h)
                    return g_gd.scr + (pool ? g_gd.ownk : g_gd.ownq) + (size_t)i * 256;
            if (g_step_cap) return nullptr;   // a capture never uploads
            if (g_qsnWn[pool] >= 24) return nullptr;
            float* d = g_gd.scr + (pool ? g_gd.ownk : g_gd.ownq)
                + (size_t)g_qsnWn[pool] * 256;
            if (cudaMemcpyAsync(d, h, (size_t)n * 4, cudaMemcpyHostToDevice,
                g_natS) != cudaSuccess) { cudaGetLastError(); return nullptr; }
            g_qsnWh[pool][g_qsnWn[pool]++] = h;
            return d;
        }
        bool native_qsa_head_dev(const int* sl, const int* kd, const int64_t* rr,
            const int64_t* cc, const float* dcur, const float* h_nq, const float* h_nk,
            float eps, int Hq, int Hkv, int Dh, int nr, double rope_base, int gj,
            long long pos_start,
            float* h_q, float* h_k, float* h_v, float* h_g,
            float** dq_out, float** dk_out, float** dv_out) {
            // Chatter removed from the log by owner request (2026-12-29).
            // The chain's health is reported by the g_qsn_refus counters and
            // the reject prints below - not by per-call stage lines.
            if (!g_gd.ok || !g_natS || !sl || !kd || !rr || !cc || !dcur ||
                !h_nq || !h_nk || !h_q || !h_k || !h_v || !h_g) { ++g_qsn_refus; return false; }
            if (Hq < 1 || Hq > 32 || Hkv < 1 || Hkv > 4) { ++g_qsn_refus; return false; }
            if (Dh < 16 || Dh > 256 || (Dh & 15)) { ++g_qsn_refus; return false; }
            if (nr < 2 || nr > Dh || (nr & 1)) { ++g_qsn_refus; return false; }
            if (g_qsn_ok < 0) g_qsn_ok = qsa_split_norm_selftest() ? 1 : 0;
            if (!g_qsn_ok) { ++g_qsn_refus; return false; }
            // rope must use the device pos table (same gate as native_rope_staged)
            static const bool pos_dev = []() { const char* e = getenv("FNX_POS_DEV"); return !e || *e != '0'; }();
            static int rope_dev_ok = -1;
            if (pos_dev && rope_dev_ok < 0) rope_dev_ok = rope_dev_selftest() ? 1 : 0;
            if (!(pos_dev && rope_dev_ok == 1)) { ++g_qsn_refus; return false; }
            float* dqf = g_gd.scr + g_gd.oqf;
            float* dqa = g_gd.scr + g_gd.oqa;
            float* dka = g_gd.scr + g_gd.okq;
            float* dva = g_gd.scr + g_gd.oqv;
            float* dga = g_gd.scr + g_gd.ogq;
            float* dkf = g_gd.scr + g_gd.orq;
            float* dvf = dkf + (size_t)4 * 256;
            float* dy[3] = { dqf, dkf, dvf };
            // fprintf(stderr, "  qsa dev: stage gemv (rows %lld/%lld/%lld)\n",
            //     (long long)rr[0], (long long)rr[1], (long long)rr[2]);
            if (!native_gemv_group_dev(3, sl, kd, rr, cc, dcur, dy)) { ++g_qsn_refus; return false; }
            float* wnq = qsn_w_row(h_nq, Dh, 0);
            float* wnk = qsn_w_row(h_nk, Dh, 1);
            if (!wnq || !wnk) {
                FNX_REJ("qsa head: norm weight not resident (cap=%d)", (int)g_step_cap);
                ++g_qsn_refus; return false;
            }
            fnx_qsa_split_norm_kernel<<<(Hq + Hkv + 31) / 32, 32, 0, g_natS>>>(
                dqf, dkf, dvf, wnq, wnk, dqa, dka, dva, dga, Hq, Hkv, Dh, eps);
            const int half = nr / 2;
            // The table kernel reads pos from g_step: upload it exactly like
            // native_rope_staged does. Without this the table used the PREVIOUS
            // consumer's pos (off-by-one from the last decode token).
            StepParams p; p.pos_start = pos_start;
            p.n_vis = p.n_kv = p.nsplit = p.pad = 0;
            if (!step_upload(p)) {
                FNX_REJ("qsa head: step_upload refused cap=%d", (int)g_step_cap);
                ++g_qsn_refus; return false;
            }
            float* cs = g_gd.scr + g_gd.ort;
            fnx_rope_table_dev_kernel<<<(half + 127) / 128, 128, 0, g_natS>>>(cs, half, nr, 1, rope_base);
            if (cudaGetLastError() != cudaSuccess) { ++g_qsn_refus; return false; }
            fnx_rope_apply_kernel<<<Hq, half, 0, g_natS>>>(dqa, cs, half, Hq, 1, Dh, gj);
            fnx_rope_apply_kernel<<<Hkv, half, 0, g_natS>>>(dka, cs, half, Hkv, 1, Dh, gj);
            if (cudaGetLastError() != cudaSuccess) { ++g_qsn_refus; return false; }
            // fprintf(stderr, "  qsa dev: stage rope\n");
            // D5a: the caller may quantize the KV row on-device from these.
            if (dq_out) *dq_out = dqa;   // rope-applied q stays in g_gd.oqa
            if (dk_out) *dk_out = dka;
            if (dv_out) *dv_out = dva;
            // STRATA RULE: host<->device memcpys are NOT recorded during a
            // capture - they invalidate the capture and report success. The
            // head mirrors (h_q/h_k/h_v/h_g) feed CPU attention and host
            // scoring fallbacks, which are NOT on the graph path (q/pick/
            // mask/fa2 stay device-resident there) - so skip them under cap.
            bool ok = true;
            if (!g_step_cap) {
                ok = cudaMemcpyAsync(h_q, dqa, (size_t)Hq * Dh * 4, cudaMemcpyDeviceToHost, g_natS) == cudaSuccess
                    && cudaMemcpyAsync(h_k, dka, (size_t)Hkv * Dh * 4, cudaMemcpyDeviceToHost, g_natS) == cudaSuccess
                    && cudaMemcpyAsync(h_v, dva, (size_t)Hkv * Dh * 4, cudaMemcpyDeviceToHost, g_natS) == cudaSuccess
                    && cudaMemcpyAsync(h_g, dga, (size_t)Hq * Dh * 4, cudaMemcpyDeviceToHost, g_natS) == cudaSuccess;
                ok = cudaStreamSynchronize(g_natS) == cudaSuccess && ok;
            }
            if (!ok) { cudaGetLastError(); ++g_qsn_refus; return false; }
            // fprintf(stderr, "  qsa dev: stage tail-sync\n");
            // if (g_qsn_calls == 0)
            //     fprintf(stderr, "  qsa dev: head chain engaged (one sync per QSA layer)\n");
            ++g_qsn_calls;
            return true;
        }

        // P11-H: verification-window head chain. Same math as
        // native_qsa_head_dev run per row, but the q/k/v projection is ONE
        // batched GEMM (T rows) from the device-residual window, and the
        // norm/rope kernels run per row on the W frames. Positions: the rope
        // table kernel derives pos_start + t, so one step_upload at the
        // window start covers every row. Bit-exact by construction:
        // identical kernels with identical single-row inputs.
        bool native_qsa_head_dev_w(const int* sl, const int* kd, const int64_t* rr,
            const int64_t* cc, const float* d_xs, const float* h_nq, const float* h_nk,
            float eps, int Hq, int Hkv, int Dh, int nr, double rope_base, int gj,
            long long pos_start, int T,
            float* h_q, float* h_k, float* h_v, float* h_g,
            float** dq_out, float** dk_out, float** dv_out, float** dg_out) {
            if (!g_gd.ok || !g_natS || !d_xs || !h_nq || !h_nk) { ++g_qsn_refus; return false; }
            if (!dq_out || !dk_out || !dv_out || !dg_out) { ++g_qsn_refus; return false; }
            if (T < 2 || T > VW_MAXT) { ++g_qsn_refus; return false; }
            if (Hq < 1 || Hq > 32 || Hkv < 1 || Hkv > 4) { ++g_qsn_refus; return false; }
            if (Dh < 16 || Dh > 256 || (Dh & 15)) { ++g_qsn_refus; return false; }
            if (nr < 2 || nr > Dh || (nr & 1)) { ++g_qsn_refus; return false; }
            if (g_qsn_ok < 0) g_qsn_ok = qsa_split_norm_selftest() ? 1 : 0;
            if (!g_qsn_ok) { ++g_qsn_refus; return false; }
            static const bool pos_dev = []() { const char* e = getenv("FNX_POS_DEV"); return !e || *e != '0'; }();
            static int rope_dev_ok = -1;
            if (pos_dev && rope_dev_ok < 0) rope_dev_ok = rope_dev_selftest() ? 1 : 0;
            if (!(pos_dev && rope_dev_ok == 1)) { ++g_qsn_refus; return false; }
            // ort is maxT*256 floats; the table needs T*2*half <= T*256.
            if ((size_t)T * 2u * 128u > (size_t)g_gd.maxT * 256u) { ++g_qsn_refus; return false; }
            float* dqf = g_gd.scr + g_gd.owqf;
            float* dkf = g_gd.scr + g_gd.owkf;
            float* dvf = g_gd.scr + g_gd.owvf;
            float* dqa = g_gd.scr + g_gd.owqa;
            float* dka = g_gd.scr + g_gd.owka;
            float* dva = g_gd.scr + g_gd.owkv;
            float* dga = g_gd.scr + g_gd.owga;
            float* dy[3] = { dqf, dkf, dvf };
            if (!native_gemm_t_dev(3, sl, kd, rr, cc, d_xs, cc[0], dy, T)) {
                ++g_qsn_refus; return false;
            }
            float* wnq = qsn_w_row(h_nq, Dh, 0);
            float* wnk = qsn_w_row(h_nk, Dh, 1);
            if (!wnq || !wnk) {
                FNX_REJ("qsa head_w: norm weight not resident (cap=%d)", (int)g_step_cap);
                ++g_qsn_refus; return false;
            }
            const size_t nqf = (size_t)rr[0];   // 2*Hq*Dh
            const size_t nkf = (size_t)rr[1];   // Hkv*Dh
            const size_t nvf = (size_t)rr[2];   // Hkv*Dh
            for (int t = 0; t < T; ++t) {
                fnx_qsa_split_norm_kernel<<<(Hq + Hkv + 31) / 32, 32, 0, g_natS>>>(
                    dqf + (size_t)t * nqf, dkf + (size_t)t * nkf,
                    dvf + (size_t)t * nvf, wnq, wnk,
                    dqa + (size_t)t * Hq * Dh, dka + (size_t)t * Hkv * Dh,
                    dva + (size_t)t * Hkv * Dh, dga + (size_t)t * Hq * Dh,
                    Hq, Hkv, Dh, eps);
                if (cudaGetLastError() != cudaSuccess) { ++g_qsn_refus; return false; }
            }
            StepParams p; p.pos_start = pos_start;
            p.n_vis = p.n_kv = p.nsplit = p.pad = 0;
            if (!step_upload(p)) {
                FNX_REJ("qsa head_w: step_upload refused");
                ++g_qsn_refus; return false;
            }
            const int half = nr / 2;
            float* cs = g_gd.scr + g_gd.ort;
            fnx_rope_table_dev_kernel<<<(T * half + 127) / 128, 128, 0, g_natS>>>(
                cs, half, nr, T, rope_base);
            if (cudaGetLastError() != cudaSuccess) { ++g_qsn_refus; return false; }
            fnx_rope_apply_kernel<<<Hq * T, half, 0, g_natS>>>(
                dqa, cs, half, Hq, T, Dh, gj);
            fnx_rope_apply_kernel<<<Hkv * T, half, 0, g_natS>>>(
                dka, cs, half, Hkv, T, Dh, gj);
            if (cudaGetLastError() != cudaSuccess) { ++g_qsn_refus; return false; }
            *dq_out = dqa; *dk_out = dka; *dv_out = dva; *dg_out = dga;
            // The h_* mirrors feed CPU attention / host scoring only; under
            // capture the q/pick/mask/fa2 chain stays device-resident.
            bool ok = true;
            if (!g_step_cap) {
                ok = cudaMemcpyAsync(h_q, dqa, (size_t)T * Hq * Dh * 4, cudaMemcpyDeviceToHost, g_natS) == cudaSuccess
                    && cudaMemcpyAsync(h_k, dka, (size_t)T * Hkv * Dh * 4, cudaMemcpyDeviceToHost, g_natS) == cudaSuccess
                    && cudaMemcpyAsync(h_v, dva, (size_t)T * Hkv * Dh * 4, cudaMemcpyDeviceToHost, g_natS) == cudaSuccess
                    && cudaMemcpyAsync(h_g, dga, (size_t)T * Hq * Dh * 4, cudaMemcpyDeviceToHost, g_natS) == cudaSuccess;
                ok = cudaStreamSynchronize(g_natS) == cudaSuccess && ok;
            }
            if (!ok) { cudaGetLastError(); ++g_qsn_refus; return false; }
            ++g_qsn_calls;
            return true;
        }
        // ================= P11-D D5a: device KV row (Q8 bytes) ================
        // Rotate V exactly like fwht256_host_inplace (forward.cpp:230): scale
        // first, then the plain doubling butterfly, one thread per 256-slice.
        // Only Hkv(=2) slices per row; the point is BYTES-equal output, not
        // throughput (the shfl fwht256 kernel has a different add order).
        __global__ void fnx_fwht256_scalar_kernel(const float* __restrict__ src,
            float* __restrict__ dst, int nslice) {
            const int s = blockIdx.x;
            if (s >= nslice) return;
            if (threadIdx.x != 0) return;
            float a[256];
            const float* sp = src + (size_t)s * 256;
#pragma unroll 8
            for (int j = 0; j < 256; ++j) a[j] = sp[j] * 0.0625f;
            for (int h = 1; h < 256; h *= 2)
                for (int j = 0; j < 256; j += 2 * h)
                    for (int k = 0; k < h; ++k) {
                        const float x = a[j + k], y = a[j + k + h];
                        a[j + k] = x + y;
                        a[j + k + h] = x - y;
                    }
            float* dp = dst + (size_t)s * 256;
#pragma unroll 8
            for (int j = 0; j < 256; ++j) dp[j] = a[j];
        }

        // Q8_0 row exactly like fnx::q8_quant_row (infer_context.cpp:198):
        // ggml sign convention, quantize against the STORED fp16 scale,
        // round-half-away-from-zero. __float2half_rn is RNE; the selftest
        // proves bit-equality vs the host bit-trick before anything runs.
        __global__ void fnx_q8_quant_kernel(const float* __restrict__ src,
            uint8_t* __restrict__ dst, int nblk32) {
            const int b = blockIdx.x * blockDim.x + threadIdx.x;
            if (b >= nblk32) return;
            const float* x = src + (size_t)b * 32;
            float amax = 0.0f, max = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float a = fabsf(x[j]);
                if (a > amax) { amax = a; max = x[j]; }
            }
            // -use_fast_math turns '/' and '1.0f/x' into approximate
            // reciprocal ops; the host quantizer is IEEE. Force rn.
            const float d = __fdiv_rn(max, -127.0f);
            const __half dh = __float2half_rn(d);
            uint8_t* p = dst + (size_t)b * 34;
            const uint16_t dhb = (uint16_t)__half_as_ushort(dh);
            p[0] = (uint8_t)(dhb & 0xFFu);
            p[1] = (uint8_t)(dhb >> 8);
            const float ds = __half2float(dh);
            const float id = (ds != 0.0f) ? __frcp_rn(ds) : 0.0f;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                // roundf = half away from zero. floorf(v+0.5f) is NOT the
                // same: v=0x1.f p-1 rounds up in the v+0.5f addition.
                // CUDA's roundf is exact (no fast_math approximation).
                int q = (int)roundf(x[j] * id);
                if (q > 127) q = 127;
                if (q < -128) q = -128;
                p[2 + j] = (uint8_t)(int8_t)q;
            }
        }

        // ---- selftest references: copies of the host code under test ----
        static uint16_t st_kv_f32_to_f16(float f) {
            uint32_t x; memcpy(&x, &f, 4);
            const uint32_t sign = (x >> 16) & 0x8000u;
            const uint32_t be = (x >> 23) & 0xFFu;
            uint32_t mant = x & 0x7FFFFFu;
            if (be == 0xFFu) return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
            const int32_t ex = (int32_t)be - 127 + 15;
            if (be != 0 && ex >= 0x1F) return (uint16_t)(sign | 0x7C00u);
            if (ex <= 0) {
                if (ex < -10) return (uint16_t)sign;
                mant |= 0x800000u;
                const uint32_t shift = (uint32_t)(14 - ex);
                uint32_t half = mant >> shift;
                const uint32_t rem = mant & ((1u << shift) - 1u);
                const uint32_t tie = 1u << (shift - 1);
                if (rem > tie || (rem == tie && (half & 1u))) ++half;
                return (uint16_t)(sign | half);
            }
            uint32_t half = mant >> 13;
            const uint32_t rem = mant & 0x1FFFu;
            int32_t e2 = ex;
            if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) {
                ++half;
                if (half == 0x400u) { half = 0; ++e2; if (e2 >= 0x1F) return (uint16_t)(sign | 0x7C00u); }
            }
            return (uint16_t)((half > 0x3FFu) ? (sign | 0x7C00u) : (sign | ((uint32_t)e2 << 10) | half));
        }
        static float st_kv_f16_to_f32(uint16_t h) {
            uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
            uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
            uint32_t out;
            // s must start at 0: the host counts from exp = 127-15+1.
            if (e == 0) { if (m == 0) out = sign; else { int s = 0; uint32_t mm = m; while (!(mm & 0x400u)) { mm <<= 1; s--; } m = mm & 0x3FFu; out = sign | ((uint32_t)(127 - 15 + 1 + s) << 23) | (m << 13); } }
            else if (e == 0x1F) out = sign | 0x7F800000u | (m << 13);
            else out = sign | ((e + 112u) << 23) | (m << 13);
            float f; memcpy(&f, &out, 4); return f;
        }
        static void st_q8_quant_row(const float* src, uint8_t* dst, int64_t n) {
            for (int64_t b = 0; b < n / 32; ++b) {
                const float* x = src + b * 32;
                float amax = 0.0f, max = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float a = fabsf(x[j]);
                    if (a > amax) { amax = a; max = x[j]; }
                }
                const float d = max / -127.0f;
                const uint16_t dh = st_kv_f32_to_f16(d);
                uint8_t* p = dst + b * 34;
                p[0] = (uint8_t)(dh & 0xFFu);
                p[1] = (uint8_t)(dh >> 8);
                const float ds = st_kv_f16_to_f32(dh);
                const float id = (ds != 0.0f) ? 1.0f / ds : 0.0f;
                for (int j = 0; j < 32; ++j) {
                    int q = (int)roundf(x[j] * id);
                    if (q > 127) q = 127;
                    if (q < -128) q = -128;
                    p[2 + j] = (uint8_t)(int8_t)q;
                }
            }
        }
        static void st_fwht256(float* a) {
            for (int j = 0; j < 256; ++j) a[j] *= 0.0625f;
            for (int h = 1; h < 256; h *= 2)
                for (int j = 0; j < 256; j += 2 * h)
                    for (int k = 0; k < h; ++k) {
                        const float x = a[j + k], y = a[j + k + h];
                        a[j + k] = x + y;
                        a[j + k + h] = x - y;
                    }
        }

        static bool st_kv_bytes_eq(const uint8_t* a, const uint8_t* b, size_t n, const char* tag) {
            for (size_t i = 0; i < n; ++i) if (a[i] != b[i]) {
                fprintf(stderr, "  kvq selftest: %s byte %zu differs (%02X vs %02X) FAIL\n",
                    tag, i, a[i], b[i]);
                return false;
            }
            return true;
        }

        // Gate: device FWHT + Q8 quant == host pipeline, byte for byte, on
        // random rows AND adversarial ones (all-zero, one spike, ties).
        static int g_kvq_ok = -1;
        bool qsa_kv_selftest() {
            if (!g_gd.ok || !g_natS) return false;
            float* d_src = g_gd.scr + g_gd.oqa;    // reuse the T=1 areas:
            float* d_rot = g_gd.scr + g_gd.okvr;   // oqa has 32*256 floats
            uint8_t* d_byt = (uint8_t*)(g_gd.scr + g_gd.okvb);
            std::vector<float> hsrc(2 * 256), hrot(2 * 256);
            std::vector<uint8_t> want(2 * 272), got(2 * 272);
            auto run_case = [&](const char* tag, int nslice) -> bool {
                const size_t nf = (size_t)nslice * 256;
                const size_t nb = (size_t)nslice * 272;   // 256/32*34
                if (cudaMemcpy(d_src, hsrc.data(), nf * 4, cudaMemcpyHostToDevice) != cudaSuccess) return false;
                fnx_fwht256_scalar_kernel<<<nslice, 1, 0, g_natS>>>(d_src, d_rot, nslice);
                fnx_q8_quant_kernel<<<(int)((nf / 32 + 63) / 64), 64, 0, g_natS>>>(d_rot, d_byt, (int)(nf / 32));
                if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(g_natS) != cudaSuccess) {
                    cudaGetLastError(); return false;
                }
                if (cudaMemcpy(got.data(), d_byt, nb, cudaMemcpyDeviceToHost) != cudaSuccess) { cudaGetLastError(); return false; }
                hrot = hsrc;
                for (int s = 0; s < nslice; ++s) st_fwht256(hrot.data() + s * 256);
                st_q8_quant_row(hrot.data(), want.data(), (int64_t)nf);
                return st_kv_bytes_eq(got.data(), want.data(), nb, tag);
            };
            // NOTE: oqa/oqv are adjacent; write nslice=2 rows only inside
            // oqa..oqv span - safe: oqa is 32*256 and used by no other test.
            auto rnd = [](uint32_t& s) { s = s * 1664525u + 1013904223u; return (float)((int64_t)s - (int64_t)2147483647LL) / 2147483647.0f * 60.0f; };
            uint32_t s = 12345u;
            for (int t = 0; t < 3; ++t) {
                for (auto& v : hsrc) v = rnd(s);
                if (!run_case("rand", 2)) return false;
            }
            for (auto& v : hsrc) v = 0.0f;
            if (!run_case("zero", 2)) return false;
            for (auto& v : hsrc) v = 0.0f;
            hsrc[7] = -1000.0f; hsrc[300] = 1e-4f;
            if (!run_case("spike", 2)) return false;
            for (auto& v : hsrc) v = 0.5f;   // every value a rounding tie
            if (!run_case("ties", 2)) return false;
            fprintf(stderr, "  kvq selftest: fwht+Q8 BYTES EXACT PASS\n");
            return true;
        }
        // P11-G2b: run the lazy g_kvq_ok gate BEFORE the first capture.
        // qsa_kv_selftest SYNCs g_natS; qsa_kv_row_dev's first call is the
        // captured walk, and that sync INVALIDATED the capture (12-24 19:57,
        // "INVALIDATED at L3 before fa2"). Same rule as every other gate:
        // first call is always uncaptured.
        bool qsa_kv_gate() {
            if (g_kvq_ok < 0) g_kvq_ok = qsa_kv_selftest() ? 1 : 0;
            return g_kvq_ok == 1;
        }

        // Runs the whole chain. h_gg/h_be in, h_o out. Caller has already queued
        // the qkv/gate GEMV into gdn_dev_qkv()/gdn_dev_z() on the same stream.
        bool native_gdn_chain(int gidx, int Hk, int Hv, int Sk, int qkvD, int inner,
            float eps, float qsc, int tiled,
            const float* h_gg, const float* h_be, float* h_o, bool defer) {
            // p11d3 DIAG (temporary): replay counters never printed in the
            // chain arm although 36 captures did. Count every call and every
            // refusal branch; periodic line matches the replay print cadence.
            static long long c_ent = 0, c_ok = 0, cx[8] = { 0 };
            auto cfail = [&](int k) { ++cx[k]; return false; };
            if ((++c_ent % 288) == 0)
                fprintf(stderr, "  gdn chain diag: ent=%lld ok=%lld refus[gd=%d arg=%d pend=%d ptr=%d cap=%d capd=%d guard=%d lfail=%d]\n",
                    c_ent, c_ok, (int)cx[0], (int)cx[1], (int)cx[2], (int)cx[3],
                    (int)cx[4], (int)cx[5], (int)cx[6], (int)cx[7]);
            if (!g_gd.ok || !g_gd.pin_in || !g_gd.pin_out || !g_natS) return cfail(0);
            // ab_dev graphs take gg/be from the device, not from the caller.
            const bool gdev = gdn_gate_dev_wanted();
            if (g_step_cap) {   // step graph: record the chain inline, deferred
                if (gdev) {
                    if (h_gg) return cfail(3);
                } else {
                    float* pab = gd_pin_ab(gidx);
                    if (!pab || !h_gg || !h_be) return cfail(1);
                    memcpy(pab, h_gg, (size_t)Hv * 4);
                    memcpy(pab + Hv, h_be, (size_t)Hv * 4);
                }
                if (!gdn_chain_enqueue(gidx, Hk, Hv, Sk, qkvD, inner, eps, qsc,
                        tiled, gdev ? 1 : 0))
                    return cfail(7);
                return true;
            }
            if (gidx < 0 || gidx >= g_gd.n || !h_o) return cfail(1);
            if (!gdev && (!h_gg || !h_be)) return cfail(1);
            if (Sk != GDN_S || Hk <= 0 || Hv <= 0 || inner != Hv * Sk) return cfail(1);
            if (g_agPend || g_asPend) return cfail(2);

            GdnChainG& G = g_gdcg[gidx];
            const void* st = gdn_dev_state(gidx); const void* hi = gdn_dev_hist(gidx);
            const void* wt = gdn_dev_wT(gidx);    const void* sn = gdn_dev_sn(gidx);
            if (!st || !hi || !wt || !sn) return cfail(3);

            if (!G.ex) {
                G.eps = eps; G.qsc = qsc; G.tiled = tiled;
                G.st = st; G.hi = hi; G.wt = wt; G.sn = sn;
                // Capture needs an idle stream. One-time per layer.
                if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
                cudaGraph_t gr = nullptr;
                if (cudaStreamBeginCapture(g_natS, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                    cudaGetLastError(); return false;
                }
                const bool body = gdn_chain_enqueue(gidx, Hk, Hv, Sk, qkvD, inner, eps, qsc, tiled,
                    gdev ? 1 : 0);
                cudaError_t be = cudaGetLastError();
                if (!body || be != cudaSuccess) {
                    cudaGraph_t junk = nullptr;
                    cudaStreamEndCapture(g_natS, &junk);
                    if (junk) cudaGraphDestroy(junk);
                    cudaGetLastError(); G.ex = nullptr; return false;
                }
                if (cudaStreamEndCapture(g_natS, &gr) != cudaSuccess) {
                    cudaGetLastError(); return false;
                }
                size_t nn = 0;
                cudaGraphGetNodes(gr, nullptr, &nn);
                if (nn == 0) { cudaGraphDestroy(gr); return false; }
                if (cudaGraphInstantiate(&G.ex, gr, 0) != cudaSuccess) {
                    cudaGraphDestroy(gr); cudaGetLastError(); G.ex = nullptr; return false;
                }
                cudaGraphDestroy(gr);
                if (cudaGraphUpload(G.ex, g_natS) != cudaSuccess) cudaGetLastError();
                else if (cudaStreamSynchronize(g_natS) != cudaSuccess) cudaGetLastError();
                ++g_gd_graphs;
                fprintf(stderr, "  gdn chain: L%d captured %zu nodes\n", gidx, nn);
            }
            // A captured node bakes eps/qsc/tiled and every pointer. Refuse on any
            // change rather than replay a graph built for different values.
            if (G.eps != eps || G.qsc != qsc || G.tiled != tiled ||
                G.st != st || G.hi != hi || G.wt != wt || G.sn != sn) return cfail(6);

            // The ab_dev graph recomputes dgg/dbe from the device AB scratch
            // (gate nodes in-graph). A host caller handing values here means
            // pair_submit did not run: refuse, the host path takes over.
            if (gdev) {
                if (h_gg) return cfail(3);
            } else {
                float* pab = gd_pin_ab(gidx);
                memcpy(pab, h_gg, (size_t)Hv * 4);
                memcpy(pab + Hv, h_be, (size_t)Hv * 4);
            }
            const bool meas = gd_timer_ensure(G.t0, G.t1) && ((g_gd_replays % 144) < 36);
            if (meas) { gd_timer_flush(G.t0, G.t1, G.tp, g_gd_gpu_ns); cudaEventRecord(G.t0, g_natS); }
            const auto _l0 = std::chrono::steady_clock::now();
            const cudaError_t _lr = graph_launch(G.ex, g_natS);
            g_gd_launch_ns += (uint64_t)std::chrono::duration_cast<
                std::chrono::nanoseconds>(std::chrono::steady_clock::now() - _l0).count();
            if (meas) { cudaEventRecord(G.t1, g_natS); G.tp = (cudaGetLastError() == cudaSuccess); }
            if (_lr != cudaSuccess) { cudaGetLastError(); return cfail(7); }
            ++c_ok;
            ++g_gd_replays;
            if ((g_gd_replays % 288) == 0)
                fprintf(stderr, "  gdn chain: %lld replays, %lld graphs, launch us=%llu, gpu us=%llu\n",
                     (long long)g_gd_replays, (long long)g_gd_graphs,
                     (unsigned long long)(g_gd_launch_ns / 1000),
                     (unsigned long long)(g_gd_gpu_ns / 1000));
            // The periodic print MUST precede the deferred return - the
            // deferred arm is the normal decode path and used to be silent.
            // The in-graph D2H node lands in this layer's pinned slot;
            // downstream consumers read the DEVICE side (ssm GEMV on g_natS).
            if (defer) return true;
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
            memcpy(h_o, gd_pin_o(gidx), (size_t)inner * 4);
            return true;
        }

        // Deferred-mode companion: sync the native stream and copy this layer's
        // pinned output slot to h_o. Only the rare fallback path calls it.
        // D3b-2: the chain kernels + ssm_out GEMV + hc_combine as ONE graph
        // per layer. Removes four host submits and the dead blk D2H + full
        // stream sync per GDN token. Arming lives in forward.cpp: T==1, the
        // chain graph and the device-residual/mix-chain paths are all armed.
        // Any miss -> the step-by-step path, bit-identical to today.
        struct GdnBodyG {
            cudaGraphExec_t ex = nullptr;
            float eps = 0.f, qsc = 0.f; int tiled = -1;
            cudaEvent_t t0 = nullptr, t1 = nullptr; bool tp = false;
            const void* st = nullptr, *hi = nullptr, *wt = nullptr, *sn = nullptr;
            const void* wo = nullptr; int hc = -1;
        };
        static std::map<int, GdnBodyG> g_gdbody;
        static int64_t g_gd_body_replays = 0;

        // One enqueue used by BOTH the body-graph builder and the step
        // capture: chain body + ssm group GEMV + hc_combine, in order.
        static bool gdn_body_enqueue(int gidx, int Hk, int Hv, int Sk, int qkvD,
            int inner, float eps, float qsc, int tiled, bool gdev,
            int ssmSlot, int ssmKind, int64_t ssmRows, int64_t ssmCols, int hc) {
            bool body = gdn_chain_body(gidx, Hk, Hv, Sk, qkvD, inner, eps, qsc, tiled,
                gdev ? 1 : 0);
            if (body) {
                const int sl[1] = { ssmSlot }; const int kd[1] = { ssmKind };
                const int64_t rr[1] = { ssmRows }; const int64_t cc[1] = { ssmCols };
                float* dy[1] = { g_rcBlk };
                body = native_gemv_group_dev(1, sl, kd, rr, cc, gdn_dev_o(), dy);
            }
            if (body) body = hc_combine_dev(g_rcRes, g_rcBlk, g_rcInj, ssmRows, hc, g_natS);
            return body;
        }

        bool native_gdn_body(int gidx, int Hk, int Hv, int Sk, int qkvD,
            int inner, float eps, float qsc, int tiled,
            const float* h_gg, const float* h_be, const float* h_inj,
            int ssmSlot, int ssmKind, int64_t ssmRows, int64_t ssmCols, int hc) {
            if (!g_gd.ok || !g_gd.pin_in || !g_natS) return false;

            // D10b walk diagnostic: one print per refusal code, walk only.
            auto bdref = [&](int code) -> bool {
                if (g_step_cap) {
                    static int seen[16] = { 0 };
                    if (code >= 0 && code < 16 && !seen[code]) {
                        seen[code] = 1;
                        fprintf(stderr, "  gdn body walk refuse L%d code=%d\n", gidx, code);
                        fflush(stderr);
                    }
                }
                return false;
            };
            // ab_dev graph: gg/be come from dgg/dbe, caller may pass null for them.
            const bool gdev = gdn_gate_dev_wanted();
            if (gidx < 0 || gidx >= g_gd.n || !h_inj) return bdref(1);
            if (!gdev && (!h_gg || !h_be)) return bdref(2);
            if (Hk <= 0 || Hv <= 0 || Sk <= 0 || hc <= 0 || hc > 8) return bdref(3);
            if (g_agPend || g_asPend) return bdref(4);
            if (!g_rcRes || !g_rcBlk || !g_rcInj) return bdref(5);
            if (ssmRows <= 0 || ssmCols <= 0 || ssmRows > (int64_t)HD_E) return bdref(5);
            if (!g_step_cap && !g_gdcg[gidx].ex) return bdref(14);   // chain graph must arm first
            if (!nat_valid(ssmSlot, ssmRows, ssmCols) || !g_nat[ssmSlot].dM) return bdref(6);
            if (!gdn_dev_o()) return bdref(7);
            GdnBodyG& G = g_gdbody[gidx];
            const void* st = gdn_dev_state(gidx); const void* hi = gdn_dev_hist(gidx);
            const void* wt = gdn_dev_wT(gidx);     const void* sn = gdn_dev_sn(gidx);
            const void* wo = g_nat[ssmSlot].dM;
            if (!st || !hi || !wt || !sn) return false;
            // D10b: during the step-capture walk the standalone body graph is
            // NOT built or replayed - its builder syncs g_natS (the captured
            // stream), which invalidates the whole capture. Record inline
            // below instead. (Found 2026-12-22: L0 capture died with
            // cudaErrorStreamCaptureInvalidated at the first combine.)
            if (G.ex && !g_step_cap) {
                // The graph bakes every pointer below; any change -> refuse.
                if (G.eps != eps || G.qsc != qsc || G.tiled != tiled ||
                    G.st != st || G.hi != hi || G.wt != wt || G.sn != sn ||
                    G.wo != wo || G.hc != hc) return false;
                } else if (!g_step_cap) {
                    // qkv/gate GEMV was issued on g_natS just before this call;
                // the capture must start from a drained stream (same rule as
                // the chain graph). The group GEMV stays in flight on the
                // PRE-capture stream and is not re-recorded; the body reads
                // its device outputs (qkv/z, device qkv buffer) at replay.
                // R-table entries created by the first uncaptured ssm GEMV:
                // if one is missing the group GEMV refuses inside the capture
                // and we fall back; the next token arms. Fail-closed.
                // (builder only: reached when !g_step_cap - see guard above)
                if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
                cudaGraph_t gr = nullptr;
                if (cudaStreamBeginCapture(g_natS, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                    cudaGetLastError(); return false;
                }
                bool body = gdn_body_enqueue(gidx, Hk, Hv, Sk, qkvD, inner, eps, qsc,
                    tiled, gdev, ssmSlot, ssmKind, ssmRows, ssmCols, hc);
                cudaGraph_t gr0 = nullptr;
                const cudaError_t ce = cudaStreamEndCapture(g_natS, &gr0);
                if (!body || ce != cudaSuccess || !gr0) {
                    if (gr0) cudaGraphDestroy(gr0);
                    cudaGetLastError(); return bdref(10);
                }
                size_t nn = 0;
                cudaGraphGetNodes(gr0, nullptr, &nn);
                if (nn == 0 || cudaGraphInstantiate(&G.ex, gr0, 0) != cudaSuccess) {
                    cudaGraphDestroy(gr0); cudaGetLastError(); G.ex = nullptr; return bdref(10);
                }
                cudaGraphDestroy(gr0);
                G.eps = eps; G.qsc = qsc; G.tiled = tiled;
                G.st = st; G.hi = hi; G.wt = wt; G.sn = sn; G.wo = wo; G.hc = hc;
                if (cudaGraphUpload(G.ex, g_natS) != cudaSuccess) cudaGetLastError();
                else if (cudaStreamSynchronize(g_natS) != cudaSuccess) cudaGetLastError();
                ++g_gd_graphs;
                printf("  graph: GDN layer %d whole-body graph, %zu nodes\n", gidx, nn);
                fflush(stdout);
            }
            // gate nodes are in the graph (ab_dev): stale host values refuse.
            if (gdev) {
                if (h_gg) return false;
            } else {
                float* pab = gd_pin_ab(gidx);
                memcpy(pab, h_gg, (size_t)Hv * 4);
                memcpy(pab + Hv, h_be, (size_t)Hv * 4);
            }
            // The combine MUST see a valid g_rcInj. On the uncaptured path
            // that is the host inj staged through pinned memory (the host
            // path's inj is NOT bit-identical to a device-chain one;
            // skipping this upload broke ids at step 9 of the 3416-token
            // greedy, found 2026-12-20). In that mode the host inj IS the
            // chain's value (the chain downloads its mirror), so the H2D is
            // the bit-exact carrier.
            // Under the STEP WALK the host array is NEVER valid - capture
            // records nodes but executes nothing, so the chain's D2H mirror
            // has not run. memcpy+H2D would freeze walk-time garbage into a
            // copy node that OVERWRITES the chain's in-graph g_rcInj write
            // (the D2D from g_hdY, see the chain recorder) at every replay:
            // that was the L0+ residual corruption in graph decode (found
            // 2026-12-24, resdump: chain outputs bit-equal eager, combine
            // not). The step graph uses the chain's device-side g_rcInj in
            // stream order - exactly what the captured MoE combine already
            // does (forward.cpp D10b branch: rc_inj_dev(), no upload).
            if (!g_step_cap) {
                float* pinj = rc_inj_pin(gidx);
                const float* isrc = h_inj;
                if (pinj) { memcpy(pinj, h_inj, (size_t)hc * 4); isrc = pinj; }
                if (cudaMemcpyAsync(g_rcInj, isrc, (size_t)hc * 4,
                    cudaMemcpyHostToDevice, g_natS) != cudaSuccess) { cudaGetLastError(); return bdref(12); }
            }
            if (g_step_cap) {   // step graph: record the body inline, no child graph
                if (!gdn_body_enqueue(gidx, Hk, Hv, Sk, qkvD, inner, eps, qsc,
                        tiled, gdev, ssmSlot, ssmKind, ssmRows, ssmCols, hc))
                    return bdref(13);
                return true;
            }
            const bool meas = gd_timer_ensure(G.t0, G.t1) && ((g_gd_body_replays % 144) < 36);
            if (meas) { gd_timer_flush(G.t0, G.t1, G.tp, g_gd_body_gpu_ns); cudaEventRecord(G.t0, g_natS); }
            const auto _l0 = std::chrono::steady_clock::now();
            const cudaError_t _lr = graph_launch(G.ex, g_natS);
            g_gd_body_launch_ns += (uint64_t)std::chrono::duration_cast<
                std::chrono::nanoseconds>(std::chrono::steady_clock::now() - _l0).count();
            if (meas) { cudaEventRecord(G.t1, g_natS); G.tp = (cudaGetLastError() == cudaSuccess); }
            if (_lr != cudaSuccess) { cudaGetLastError(); return false; }
            ++g_gd_body_replays;
            if ((g_gd_body_replays % 288) == 0)
                fprintf(stderr, "  gdn body: %lld replays, launch us=%llu, gpu us=%llu\n",
                     (long long)g_gd_body_replays,
                     (unsigned long long)(g_gd_body_launch_ns / 1000),
                     (unsigned long long)(g_gd_body_gpu_ns / 1000));
            return true;
        }

        bool native_gdn_chain_harvest(int gidx, float* h_o) {
            if (!g_gd.ok || !g_gd.pin_out || !g_natS || !h_o) return false;
            if (gidx < 0 || gidx >= g_gd.n) return false;
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
            memcpy(h_o, gd_pin_o(gidx), (size_t)g_gd.inner * 4);
            return true;
        }

        // ---- ownership of the GDN state + conv history ----------------------
        // 0 = host authoritative, 1 = device authoritative. Prefill (T>1) runs
        // the CPU path and advances the HOST copies; the device copies are
        // zeroed at reserve and would otherwise start the recurrence from zero.
        // acquire pulls host->device once when ownership transfers; release
        // pushes back before any CPU recurrence reads them.

        bool gdn_dev_acquire(int gidx, const float* h_state, const float* h_hist) {
            if (!g_gd.ok || gidx < 0 || gidx >= g_gd.n || g_gd.n > 256) return false;
            if (g_gdOwn[gidx] == 1) return true;
            if (!h_state || !h_hist) return false;
            float* ds = gdn_dev_state(gidx);
            float* dh = gdn_dev_hist(gidx);
            if (!ds || !dh) return false;
            if (cudaMemcpyAsync(ds, h_state, g_gd.st * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(dh, h_hist, g_gd.hi * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
            g_gdOwn[gidx] = 1;
            return true;
        }

        // Snapshot device -> host WITHOUT giving up ownership. park_gather needs
        // the bytes, not a transfer of authority: clearing ownership here would
        // force a 113 MB re-upload on the first decode after every checkpoint.
        void gdn_dev_mirror(int gidx, float* h_state, float* h_hist) {
            if (!g_gd.ok || gidx < 0 || gidx >= g_gd.n || g_gd.n > 256) return;
            if (g_gdOwn[gidx] != 1 || !h_state || !h_hist) return;
            float* ds = gdn_dev_state(gidx);
            float* dh = gdn_dev_hist(gidx);
            if (!ds || !dh) return;
            if (cudaMemcpyAsync(h_state, ds, g_gd.st * 4, cudaMemcpyDeviceToHost, g_natS) == cudaSuccess &&
                cudaMemcpyAsync(h_hist, dh, g_gd.hi * 4, cudaMemcpyDeviceToHost, g_natS) == cudaSuccess &&
                cudaStreamSynchronize(g_natS) == cudaSuccess) return;
            cudaGetLastError();
        }

        // Host became authoritative (park_scatter overwrote it, or reset zeroed
        // it). Drop ownership so the next acquire re-uploads. No copy.
        void gdn_dev_invalidate() {
            for (int i = 0; i < 256; ++i) g_gdOwn[i] = 0;
        }

        void gdn_dev_release(int gidx, float* h_state, float* h_hist) {
            if (!g_gd.ok || gidx < 0 || gidx >= g_gd.n || g_gd.n > 256) return;
            if (g_gdOwn[gidx] != 1) return;
            float* ds = gdn_dev_state(gidx);
            float* dh = gdn_dev_hist(gidx);
            if (!ds || !dh || !h_state || !h_hist) return;
            if (cudaMemcpyAsync(h_state, ds, g_gd.st * 4, cudaMemcpyDeviceToHost, g_natS) == cudaSuccess &&
                cudaMemcpyAsync(h_hist, dh, g_gd.hi * 4, cudaMemcpyDeviceToHost, g_natS) == cudaSuccess &&
                cudaStreamSynchronize(g_natS) == cudaSuccess) {
                g_gdOwn[gidx] = 0;
            }
            else {
                // Leave ownership on the device: the host copy is stale, so a
                // later acquire must NOT re-upload it over the good device state.
                cudaGetLastError();
            }
        }
        // True only when the workspace exists AND the step kernel passed its gate.
        // The caller must check this BEFORE submitting, or a refused kernel costs
        // a wasted device submit plus a redundant host recompute (measured +3.6 ms).
        bool gdn_dev_verified() { return g_gd.ok && g_gd_verified == 1; }

        // ================= P6e: expert dequant writers + one-expert spike =====
        // fmt: 0 IQ3_XXS(98B/256) 1 IQ2_S(82B/256) 2 IQ3_S(110B/256)
        //      3 IQ4_NL(18B/32)  4 Q2_0(18B/64)
        // Indices transcribed from vec_dot_avx2.cpp and cross-checked against
        // moe_gu_swiglu_kernel's lane math. Both agree on every field.
        // Weight expression shape preserved; the ONLY new rounding is the
        // __float2half store.
        __global__ void moe_deq_fp16_kernel(int fmt, const void* __restrict__ M,
            __half* __restrict__ out, int64_t rows, int64_t cols) {
            const int64_t total = rows * cols;
            const int64_t stride = (int64_t)gridDim.x * blockDim.x;
            const int qk = (fmt <= 2) ? 256 : (fmt == 3 ? 32 : 64);
            const int rb = (fmt == 0) ? 98 : (fmt == 1) ? 82 : (fmt == 2) ? 110 : 18;
            const int64_t nb = cols / qk;
            for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
                idx < total; idx += stride) {
                const int64_t row = idx / cols;
                const int c = (int)(idx - row * cols);
                const int b = c / qk, e = c - b * qk;
                const uint8_t* p = (const uint8_t*)M + ((size_t)row * nb + b) * rb;
                const float d = __half2float(__ushort_as_half(*(const uint16_t*)p));
                float w = 0.0f;
                if (fmt <= 2) {
                    const int ib = e >> 5, l = (e >> 3) & 3, j = e & 7;
                    if (fmt == 0) {                                  // IQ3_XXS
                        const uint8_t* qs = p + 2; const uint8_t* ss = qs + 64;
                        uint32_t aux; memcpy(&aux, ss + 4 * ib, 4);
                        const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                        const int gi = 8 * ib + 2 * l + (j >> 2);
                        const uint32_t gw = d_iq3xxs_grid[qs[gi]];
                        int v = (int)((gw >> (8 * (j & 3))) & 0xFFu);
                        const uint8_t sb = d_ksigns[(aux >> (7 * l)) & 127];
                        if (sb & (1u << j)) v = -v;
                        w = db * (float)v;
                    }
                    else if (fmt == 1) {                             // IQ2_S
                        const uint8_t* qs = p + 2; const uint8_t* qh = p + 66;
                        const uint8_t* sc = p + 74;
                        const int nib = (l < 2) ? (sc[ib] & 15) : (sc[ib] >> 4);
                        const float db = d * (0.5f + (float)nib) * 0.25f;
                        const uint32_t hi = ((uint32_t)qh[ib] << (8 - 2 * l)) & 0x300u;
                        const uint64_t g8 = d_iq2s_grid[(uint32_t)qs[4 * ib + l] | hi];
                        int v = (int)((g8 >> (8 * j)) & 0xFFull);
                        const uint8_t sb = qs[32 + 4 * ib + l];
                        if (sb & (1u << j)) v = -v;
                        w = db * (float)v;
                    }
                    else {                                           // IQ3_S
                        const uint8_t* qs = p + 2; const uint8_t* qh = p + 66;
                        const uint8_t* sg = p + 74; const uint8_t* sc = p + 106;
                        const int pr = ib >> 1, hf = ib & 1;
                        const int nib = hf ? (sc[pr] >> 4) : (sc[pr] & 15);
                        const float db = d * (float)(1 + 2 * nib);
                        const uint32_t hb = qh[2 * pr + hf];
                        const uint32_t h1 = (hb << (8 - 2 * l)) & 256u;
                        const uint32_t h2 = (hb << (7 - 2 * l)) & 256u;
                        const int qb = 16 * pr + 8 * hf + 2 * l;
                        const uint32_t wi = (j < 4) ? ((uint32_t)qs[qb] | h1)
                            : ((uint32_t)qs[qb + 1] | h2);
                        const uint32_t gw = sg ? sg[wi] : d_iq3s_grid[wi];
                        int v = (int)((gw >> (8 * (j & 3))) & 0xFFu);
                        const uint8_t sb = sg[8 * pr + 4 * hf + l];
                        if (sb & (1u << j)) v = -v;
                        w = db * (float)v;
                    }
                }
                else if (fmt == 3) {                                 // IQ4_NL
                    const uint8_t* qs = p + 2;
                    const int j = e & 15;
                    const uint8_t q = qs[j];
                    const int nib = (e >= 16) ? (q >> 4) : (q & 0x0F);
                    w = d * (float)c_iq4nl_values[nib];
                }
                else {                                               // Q2_0
                    const uint8_t* qs = p + 2;
                    const int g = e >> 3, j = e & 7;
                    uint16_t u; memcpy(&u, qs + 2 * g, 2);
                    const float qf = (float)(((u >> (2 * j)) & 3) - 1);
                    w = qf * d;
                }
                out[idx] = __float2half(w);
            }
        }

        // h = silu(g)*u, then FP16 for the down GEMM. Same expression order as
        // moe_gu_swiglu_kernel: s = 1/(1+expf(-g)); h = (g*s)*u.
        __global__ void moe_swiglu_f16_kernel(const float* __restrict__ g,
            const float* __restrict__ u, __half* __restrict__ h, size_t n) {
            const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n) return;
            const float a = g[i];
            const float s = 1.0f / (1.0f + expf(-a));
            h[i] = __float2half((a * s) * u[i]);
        }

        __global__ void moe_cvt_f16_kernel(const float* __restrict__ s,
            __half* __restrict__ d, size_t n) {
            const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) d[i] = __float2half(s[i]);
        }

        static uint8_t* g_smQ = nullptr; static size_t g_smQcap = 0;
        static __half* g_smW = nullptr; static size_t g_smWcap = 0;
        static float* g_smX = nullptr; static size_t g_smXcap = 0;
        static __half* g_smXf = nullptr; static size_t g_smXfcap = 0;
        static float* g_smY = nullptr; static size_t g_smYcap = 0;
        static __half* g_smHf = nullptr; static size_t g_smHfcap = 0;
        static float* g_smHy = nullptr; static size_t g_smHycap = 0;
        static cublasHandle_t g_sm_cublas = nullptr;

        static bool sm_buf(size_t nq, size_t nw, size_t nx, size_t ny,
            size_t nh, size_t nho) {
            if (nq > g_smQcap) {
                if (g_smQ) cudaFree(g_smQ); g_smQ = nullptr; g_smQcap = 0;
                if (cudaMalloc(&g_smQ, nq) != cudaSuccess) { cudaGetLastError(); return false; }
                g_smQcap = nq;
            }
            if (nw > g_smWcap) {
                if (g_smW) cudaFree(g_smW); g_smW = nullptr; g_smWcap = 0;
                if (cudaMalloc(&g_smW, nw * 2) != cudaSuccess) { cudaGetLastError(); return false; }
                g_smWcap = nw;
            }
            if (nx > g_smXcap) {
                if (g_smX) cudaFree(g_smX); g_smX = nullptr; g_smXcap = 0;
                if (cudaMalloc(&g_smX, nx * 4) != cudaSuccess) { cudaGetLastError(); return false; }
                g_smXcap = nx;
            }
            if (nx > g_smXfcap) {
                if (g_smXf) cudaFree(g_smXf); g_smXf = nullptr; g_smXfcap = 0;
                if (cudaMalloc(&g_smXf, nx * 2) != cudaSuccess) { cudaGetLastError(); return false; }
                g_smXfcap = nx;
            }
            if (ny > g_smYcap) {
                if (g_smY) cudaFree(g_smY); g_smY = nullptr; g_smYcap = 0;
                if (cudaMalloc(&g_smY, ny * 4) != cudaSuccess) { cudaGetLastError(); return false; }
                g_smYcap = ny;
            }
            if (nh > g_smHfcap) {
                if (g_smHf) cudaFree(g_smHf); g_smHf = nullptr; g_smHfcap = 0;
                if (cudaMalloc(&g_smHf, nh * 2) != cudaSuccess) { cudaGetLastError(); return false; }
                g_smHfcap = nh;
            }
            if (nho > g_smHycap) {
                if (g_smHy) cudaFreeHost(g_smHy); g_smHy = nullptr; g_smHycap = 0;
                if (cudaHostAlloc(&g_smHy, nho * 4, cudaHostAllocDefault) != cudaSuccess) {
                    cudaGetLastError(); return false;
                }
                g_smHycap = nho;
            }
            return true;
        }

        // One expert, K tokens. rep[0..7] = upload, dequant, x-cvt, gemm g+u,
        // swiglu, gemm down, d2h, total (ms). ys receives K*E floats.
        bool spike_moe_gemm(int gufmt, int dfmt, int64_t E, int64_t FE,
            const uint8_t* qg, const uint8_t* qu, const uint8_t* qd,
            int64_t gb, int64_t ub, int64_t db_,
            const float* xs, int K, float* ys, double* rep) {
            // The spike runs BEFORE any forward pass, so the lazy native
            // init has not happened. The dense spike reached it via
            // native_resolve -> upload; this one calls no resolve.
            //   g_natS          : created here if absent
            //   moe_tables_init : populates d_iq3xxs_grid / d_iq2s_grid /
            //                     d_iq3s_grid / d_ksigns. Without it the
            //                     tables are ZERO and every weight decodes
            //                     to 0 -- which would look like a writer
            //                     index bug in max|diff|.
            if (K < 1 || E < 1 || FE < 1 || !qg || !qu || !qd || !xs || !ys || !rep) {
                fprintf(stderr, "spike moe: bad args K=%d E=%lld FE=%lld\n",
                    K, (long long)E, (long long)FE);
                return false;
            }
            if (gufmt < 0 || gufmt > 2 || dfmt < 3 || dfmt > 4) {
                fprintf(stderr, "spike moe: bad fmt gu=%d dn=%d\n", gufmt, dfmt);
                return false;
            }
            if (!g_natS) {
                if (cudaStreamCreate(&g_natS) != cudaSuccess) {
                    fprintf(stderr, "spike moe: cudaStreamCreate failed\n");
                    cudaGetLastError(); return false;
                }
                fprintf(stderr, "spike moe: created stream (pre-forward run)\n");
            }
            if (!moe_tables_init()) {
                fprintf(stderr, "spike moe: moe_tables_init failed\n");
                return false;
            }
            const size_t nq = (size_t)(gb + ub + db_);
            const size_t nw = (size_t)(2 * FE * E + E * FE);      // Wg,Wu,Wd
            const size_t nx = (size_t)K * (size_t)E;
            const size_t nh = (size_t)K * (size_t)FE;
            const size_t ny = (size_t)(2 * FE * K + E * K);       // Yg,Yu,Yd
            if (!sm_buf(nq, nw, nx, ny, nh, (size_t)E * K)) {
                fprintf(stderr, "spike moe: sm_buf failed nq=%zu nw=%zu nx=%zu ny=%zu\n",
                    nq, nw, nx, ny);
                return false;
            }
            if (!g_sm_cublas) {
                if (cublasCreate(&g_sm_cublas) != CUBLAS_STATUS_SUCCESS) {
                    fprintf(stderr, "spike moe: cublasCreate failed\n");
                    g_sm_cublas = nullptr; return false;
                }
            }
            if (cublasSetStream(g_sm_cublas, g_natS) != CUBLAS_STATUS_SUCCESS) {
                fprintf(stderr, "spike moe: cublasSetStream failed\n");
                return false;
            }

            uint8_t* Qg = g_smQ; uint8_t* Qu = Qg + gb; uint8_t* Qd = Qu + ub;
            __half* Wg = g_smW; __half* Wu = Wg + (size_t)FE * E;
            __half* Wd = Wu + (size_t)FE * E;
            float* Yg = g_smY; float* Yu = Yg + (size_t)FE * K;
            float* Yd = Yu + (size_t)FE * K;
            const float alpha = 1.0f, beta = 0.0f;
            const int cvb = (int)((nx + 255) / 256);
            const int swb = (int)((nh + 255) / 256);
            const int dbg = (int)(((size_t)FE * E + 255) / 256);
            const int ddb = (int)(((size_t)E * FE + 255) / 256);

            typedef std::chrono::nanoseconds ns_t;
            cudaEvent_t ev[8];
            for (int i = 0; i < 8; ++i)
                if (cudaEventCreate(&ev[i]) != cudaSuccess) {
                    for (int j = 0; j < i; ++j) cudaEventDestroy(ev[j]);
                    cudaGetLastError(); return false;
                }

            // WARM-UP, UNTIMED. First cublasGemmEx on a fresh handle costs
            // ~83 ms of library load, independent of shape (measured on the
            // dense spike). Do the real shapes once so the timed pass is warm.
            {
                cudaMemcpyAsync(Qg, qg, (size_t)gb, cudaMemcpyHostToDevice, g_natS);
                cudaMemcpyAsync(Qu, qu, (size_t)ub, cudaMemcpyHostToDevice, g_natS);
                cudaMemcpyAsync(Qd, qd, (size_t)db_, cudaMemcpyHostToDevice, g_natS);
                moe_deq_fp16_kernel << <dbg, 256, 0, g_natS >> > (gufmt, Qg, Wg, FE, E);
                moe_deq_fp16_kernel << <dbg, 256, 0, g_natS >> > (gufmt, Qu, Wu, FE, E);
                moe_deq_fp16_kernel << <ddb, 256, 0, g_natS >> > (dfmt, Qd, Wd, E, FE);
                cudaMemcpyAsync(g_smX, xs, nx * 4, cudaMemcpyHostToDevice, g_natS);
                moe_cvt_f16_kernel << <cvb, 256, 0, g_natS >> > (g_smX, g_smXf, nx);
                for (int r = 0; r < 2; ++r) {
                    cublasGemmEx(g_sm_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        (int)FE, K, (int)E, &alpha, Wg, CUDA_R_16F, (int)E,
                        g_smXf, CUDA_R_16F, (int)E, &beta, Yg, CUDA_R_32F, (int)FE,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    cublasGemmEx(g_sm_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        (int)FE, K, (int)E, &alpha, Wu, CUDA_R_16F, (int)E,
                        g_smXf, CUDA_R_16F, (int)E, &beta, Yu, CUDA_R_32F, (int)FE,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    moe_swiglu_f16_kernel << <swb, 256, 0, g_natS >> > (Yg, Yu, g_smHf, nh);
                    cublasGemmEx(g_sm_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        (int)E, K, (int)FE, &alpha, Wd, CUDA_R_16F, (int)FE,
                        g_smHf, CUDA_R_16F, (int)FE, &beta, Yd, CUDA_R_32F, (int)E,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                }
                if (cudaStreamSynchronize(g_natS) != cudaSuccess) {
                    fprintf(stderr, "spike moe: warm-up sync failed: %s\n",
                        cudaGetErrorString(cudaGetLastError()));
                    for (int i = 0; i < 8; ++i) cudaEventDestroy(ev[i]);
                    return false;
                }
            }

            const auto w0 = std::chrono::steady_clock::now();
            cudaEventRecord(ev[0], g_natS);
            cudaMemcpyAsync(Qg, qg, (size_t)gb, cudaMemcpyHostToDevice, g_natS);
            cudaMemcpyAsync(Qu, qu, (size_t)ub, cudaMemcpyHostToDevice, g_natS);
            cudaMemcpyAsync(Qd, qd, (size_t)db_, cudaMemcpyHostToDevice, g_natS);
            cudaEventRecord(ev[1], g_natS);
            moe_deq_fp16_kernel << <dbg, 256, 0, g_natS >> > (gufmt, Qg, Wg, FE, E);
            moe_deq_fp16_kernel << <dbg, 256, 0, g_natS >> > (gufmt, Qu, Wu, FE, E);
            moe_deq_fp16_kernel << <ddb, 256, 0, g_natS >> > (dfmt, Qd, Wd, E, FE);
            cudaEventRecord(ev[2], g_natS);
            cudaMemcpyAsync(g_smX, xs, nx * 4, cudaMemcpyHostToDevice, g_natS);
            moe_cvt_f16_kernel << <cvb, 256, 0, g_natS >> > (g_smX, g_smXf, nx);
            cudaEventRecord(ev[3], g_natS);
            cublasGemmEx(g_sm_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                (int)FE, K, (int)E, &alpha, Wg, CUDA_R_16F, (int)E,
                g_smXf, CUDA_R_16F, (int)E, &beta, Yg, CUDA_R_32F, (int)FE,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            cublasGemmEx(g_sm_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                (int)FE, K, (int)E, &alpha, Wu, CUDA_R_16F, (int)E,
                g_smXf, CUDA_R_16F, (int)E, &beta, Yu, CUDA_R_32F, (int)FE,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            cudaEventRecord(ev[4], g_natS);
            moe_swiglu_f16_kernel << <swb, 256, 0, g_natS >> > (Yg, Yu, g_smHf, nh);
            cudaEventRecord(ev[5], g_natS);
            cublasGemmEx(g_sm_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                (int)E, K, (int)FE, &alpha, Wd, CUDA_R_16F, (int)FE,
                g_smHf, CUDA_R_16F, (int)FE, &beta, Yd, CUDA_R_32F, (int)E,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            cudaEventRecord(ev[6], g_natS);
            cudaMemcpyAsync(g_smHy, Yd, (size_t)E * K * 4, cudaMemcpyDeviceToHost, g_natS);
            cudaEventRecord(ev[7], g_natS);
            const bool ok = (cudaEventSynchronize(ev[7]) == cudaSuccess);
            const auto w1 = std::chrono::steady_clock::now();
            if (!ok) {
                cudaGetLastError();
                for (int i = 0; i < 8; ++i) cudaEventDestroy(ev[i]);
                return false;
            }
            float ms[7] = { 0,0,0,0,0,0,0 };
            for (int i = 0; i < 7; ++i) cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]);
            for (int i = 0; i < 8; ++i) cudaEventDestroy(ev[i]);
            for (int i = 0; i < 7; ++i) rep[i] = (double)ms[i];
            rep[7] = std::chrono::duration<double, std::milli>(w1 - w0).count();
            // Yd is col-major [E x K] == row-major [K x E], which is what the
            // caller's part rows expect.
            memcpy(ys, g_smHy, (size_t)E * K * 4);
            return true;
        }

        // ================= P6e: grouped expert WMMA (Strata pf_wmma port) ====
        // Constants and block layouts from Strata iq_kernels.cu.
        // WG_BM token rows x WG_BN weight rows per block; each weight
        // superblock is dequantized ONCE into shared and reused across
        // WG_MT*WG_BM = 256 token rows. NO global FP16 weight buffer.
        // smem: WK=256 -> 84992 B (83.0 KiB), WK=128 -> 52224 B (51.0 KiB).
        // Both under sm_86's 99 KiB opt-in limit; 1 block/SM at 83 KiB.
        constexpr int WG_BM = 64, WG_BN = 128, WG_THREADS = 256, WG_XK = 128, WG_MT = 4;

        // Lane-cooperative superblock dequant into shared. Transcribed from
        // moe_gu_swiglu_kernel's kind 0/1/2 branches (element = t*32 + lane),
        // which the one-expert spike validated at max|diff| 5-9e-5.
        __device__ __forceinline__ void dq3xxs_s(const void* vx, int64_t ib, __half* y, int lane) {
            const uint8_t* p = (const uint8_t*)vx + (size_t)ib * 98;
            const float d = __half2float(__ushort_as_half(*(const uint16_t*)p));
            const uint8_t* qs = p + 2; const uint8_t* ss = qs + 64;
            const int l = lane >> 3, j = lane & 7;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                uint32_t aux; memcpy(&aux, ss + 4 * t, 4);
                const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                const int gi = 8 * t + 2 * l + (j >> 2);
                const uint32_t gw = d_iq3xxs_grid[qs[gi]];
                int v = (int)((gw >> (8 * (j & 3))) & 0xFFu);
                const uint8_t sb = d_ksigns[(aux >> (7 * l)) & 127];
                if (sb & (1u << j)) v = -v;
                y[t * 32 + lane] = __float2half(db * (float)v);
            }
        }
        __device__ __forceinline__ void dq2s_s(const void* vx, int64_t ib, __half* y, int lane) {
            const uint8_t* p = (const uint8_t*)vx + (size_t)ib * 82;
            const float d = __half2float(__ushort_as_half(*(const uint16_t*)p));
            const uint8_t* qs = p + 2; const uint8_t* qh = p + 66; const uint8_t* sc = p + 74;
            const int l = lane >> 3, j = lane & 7;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int nib = (l < 2) ? (sc[t] & 15) : (sc[t] >> 4);
                const float db = d * (0.5f + (float)nib) * 0.25f;
                const uint32_t hi = ((uint32_t)qh[t] << (8 - 2 * l)) & 0x300u;
                const uint64_t g8 = d_iq2s_grid[(uint32_t)qs[4 * t + l] | hi];
                int v = (int)((g8 >> (8 * j)) & 0xFFull);
                const uint8_t sb = qs[32 + 4 * t + l];
                if (sb & (1u << j)) v = -v;
                y[t * 32 + lane] = __float2half(db * (float)v);
            }
        }
        __device__ __forceinline__ void dq3s_s(const void* vx, int64_t ib, __half* y, int lane) {
            const uint8_t* p = (const uint8_t*)vx + (size_t)ib * 110;
            const float d = __half2float(__ushort_as_half(*(const uint16_t*)p));
            const uint8_t* qs = p + 2; const uint8_t* qh = p + 66;
            const uint8_t* sg = p + 74; const uint8_t* sc = p + 106;
            const int l = lane >> 3, j = lane & 7;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int pr = t >> 1, hf = t & 1;
                const int nib = hf ? (sc[pr] >> 4) : (sc[pr] & 15);
                const float db = d * (float)(1 + 2 * nib);
                const uint32_t hb = qh[2 * pr + hf];
                const uint32_t h1 = (hb << (8 - 2 * l)) & 256u;
                const uint32_t h2 = (hb << (7 - 2 * l)) & 256u;
                const int qb = 16 * pr + 8 * hf;
                const uint32_t wi = (j < 4) ? ((uint32_t)qs[qb + 2 * l] | h1)
                    : ((uint32_t)qs[qb + 2 * l + 1] | h2);
                const uint32_t gw = d_iq3s_grid[wi];
                int v = (int)((gw >> (8 * (j & 3))) & 0xFFu);
                const uint8_t sb = sg[8 * pr + 4 * hf + l];
                if (sb & (1u << j)) v = -v;
                y[t * 32 + lane] = __float2half(db * (float)v);
            }
        }

        // IQ4_XS (type 23): 136 B / 256 vals = d(2) scales_h(2) scales_l(4) qs(128).
        // Element t*32+lane; ib=t. Transcribed from vdot_iq4_xs:
        //   ls = ((sl[t/2] >> (4*(t%2))) & 15) | (((sh >> (2*t)) & 3) << 4)
        //   dl = d * (ls - 32);  lane<16 -> low nibble of qs[16t+lane],
        //                       else      -> high nibble of qs[16t+lane-16]
        // Same non-linear grid as IQ4_NL (kvalues_iq4nl == c_iq4nl_values).
        __device__ __forceinline__ void dq4xs_s(const void* vx, int64_t ib, __half* y, int lane) {
            const uint8_t* p = (const uint8_t*)vx + (size_t)ib * 136;
            const float d = __half2float(__ushort_as_half(*(const uint16_t*)p));
            const uint16_t sh = *(const uint16_t*)(p + 2);
            const uint8_t* sl = p + 4;
            const uint8_t* qs = p + 8;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int ls = ((sl[t >> 1] >> (4 * (t & 1))) & 0x0F)
                    | (((sh >> (2 * t)) & 3) << 4);
                const float dl = d * (float)(ls - 32);
                const uint8_t b = qs[16 * t + (lane & 15)];
                const int nib = (lane < 16) ? (b & 0x0F) : (b >> 4);
                y[t * 32 + lane] = __float2half(dl * (float)c_iq4nl_values[nib]);
            }
        }

        // P10f: dense formats through the same WMMA tile kernel. Element map
        // y[t*32+lane] == the (k0/256 block, element t*32+lane) contract of the
        // dq3xxs/dq2s/dq3s/dq4xs helpers above; the value expressions are the
        // exact per-element arithmetic of the matching gemv_* kernels.
        __device__ __forceinline__ void dq6k_s(const void* vx, int64_t ib, __half* y, int lane) {
            const block_q6_K* b6 = (const block_q6_K*)vx + ib;
            const float d = __half2float(__ushort_as_half(b6->d));
            const int is = lane >> 4;
            const uint8_t a0 = b6->ql[lane], a1 = b6->ql[lane + 32];
            const uint8_t a2 = b6->ql[lane + 64], a3 = b6->ql[lane + 96];
            const uint8_t h0 = b6->qh[lane], h1 = b6->qh[lane + 32];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int h = k >> 2, g = k & 3;
                const uint8_t qb = h ? ((g & 1) ? a3 : a2) : ((g & 1) ? a1 : a0);
                const uint8_t hb = h ? h1 : h0;
                const int nib = (g < 2) ? (qb & 0x0F) : (qb >> 4);
                const int q6 = nib | (((hb >> (2 * g)) & 3) << 4);
                const int s8 = (int)b6->scales[8 * h + is + 2 * g];
                y[k * 32 + lane] = __float2half((d * (float)s8) * (float)(q6 - 32));
            }
        }
        __device__ __forceinline__ void dq5k_s(const void* vx, int64_t ib, __half* y, int lane) {
            const block_q5_k* bk = (const block_q5_k*)vx + ib;
            const float d = __half2float(__ushort_as_half(bk->d));
            const float dm = __half2float(__ushort_as_half(bk->dmin));
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                int sc0, m0, sc1, m1;
                q4k_scale_min(2 * g, bk->scales, sc0, m0);
                q4k_scale_min(2 * g + 1, bk->scales, sc1, m1);
                const float d1 = d * (float)sc0, m1f = dm * (float)m0;
                const float d2 = d * (float)sc1, m2f = dm * (float)m1;
                const uint8_t qlb = bk->qs[32 * g + lane];
                const uint8_t qhb = bk->qh[lane];
                const int qa = (qlb & 0x0F) + ((qhb >> (2 * g)) & 1) * 16;
                const int qb = (qlb >> 4) + ((qhb >> (2 * g + 1)) & 1) * 16;
                y[(2 * g) * 32 + lane] = __float2half(d1 * (float)qa - m1f);
                y[(2 * g + 1) * 32 + lane] = __float2half(d2 * (float)qb - m2f);
            }
        }
        __device__ __forceinline__ void dq4k_s(const void* vx, int64_t ib, __half* y, int lane) {
            const block_q4_K* bk = (const block_q4_K*)vx + ib;
            const float d = __half2float(__ushort_as_half(bk->d));
            const float dm = __half2float(__ushort_as_half(bk->dmin));
            const uint8_t b0 = bk->qs[lane], b1 = bk->qs[lane + 32];
            const uint8_t b2 = bk->qs[lane + 64], b3 = bk->qs[lane + 96];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int sc, m;
                q4k_scale_min(k, bk->scales, sc, m);
                const uint8_t bb = (k < 2) ? b0 : (k < 4) ? b1 : (k < 6) ? b2 : b3;
                const int nib = (k & 1) ? (bb >> 4) : (bb & 0x0F);
                y[k * 32 + lane] = __float2half((d * (float)sc) * (float)nib - (dm * (float)m));
            }
        }
        __device__ __forceinline__ void dq80_s(const void* vx, int64_t ib, __half* y, int lane) {
            const block_q8_0* bk = (const block_q8_0*)vx + ib;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float d = __half2float(__ushort_as_half(bk[t].d));
                y[t * 32 + lane] = __float2half(d * (float)bk[t].qs[lane]);
            }
        }
        __device__ __forceinline__ void dqbf16_s(const void* vx, int64_t ib, __half* y, int lane) {
            const uint16_t* p = (const uint16_t*)vx + ib * 256;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const uint32_t u = (uint32_t)p[t * 32 + lane] << 16;
                y[t * 32 + lane] = __float2half(__uint_as_float(u));
            }
        }

        // P10d: Strata's gemm_iq_f16_w2_kernel guards the mma at TWO
        // P10d: Strata's gemm_iq_f16_w2_kernel guards the mma at TWO
        // granularities -- `if (wc*32 < ncol)` (warp-uniform) and
        // `if (wc*32 + fa*16 >= ncol) break` (16-row fragment). Ours has NEITHER:
        // at T=512 crow~15 against a 64-row tile, so all four wm=1 warps compute
        // rows 32..63 of zeros. MEASURED: gemm 944.8 ms = 2.57 TFLOP/s = 3.8% of
        // the card's 68.16 TFLOP/s FP16 peak; 15/64 = 23.4% useful.
        // Skipped fragments stay 0 and the store copies only `rows` to Y, so
        // rows >= crow are never read => BIT-IDENTICAL. FNX_MC_ROWGUARD=0 restores.
        static bool mc_rowguard() {
            static int v = -1;
            if (v < 0) { const char* e = getenv("FNX_MC_ROWGUARD"); v = (e && e[0] == '0') ? 0 : 1; }
            return v != 0;
        }

        // ty: 18 IQ3_XXS, 22 IQ2_S, 21 IQ3_S, 23 IQ4_XS (WK=256);
        //     42 Q2_0, 20 IQ4_NL (WK=128)
        template<int WK, bool Q20, bool IQNL = false>
        __global__ void __launch_bounds__(WG_THREADS) moe_grouped_kernel(
            int ty, const uint8_t* __restrict__ W, size_t expert_bytes, size_t row_bytes,
            int K, const __half* __restrict__ X, int ldx,
            const int32_t* __restrict__ bounds, int ch_per_e,
            float* __restrict__ Y, int ldy, bool rowguard) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            using namespace nvcuda;
            constexpr int LDW = WK + 8, LDX = WG_XK + 8;
            extern __shared__ __align__(16) unsigned char wg_smem[];
            __half* sw = reinterpret_cast<__half*>(wg_smem);
            __half* sx = sw + WG_BN * LDW;
            const int e = blockIdx.y / ch_per_e, ch = blockIdx.y % ch_per_e;
            const int c0 = bounds[e] + ch * WG_MT * WG_BM, r1 = bounds[e + 1];
            if (c0 >= r1) return;
            const int crow = min(WG_MT * WG_BM, r1 - c0);
            const int nmt = (crow + WG_BM - 1) / WG_BM;
            const int n0 = blockIdx.x * WG_BN;
            const uint8_t* we = W + (size_t)e * expert_bytes;
            const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
            const int wm = warp >> 2, wn = warp & 3;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[WG_MT][2][2];
#pragma unroll
            for (int t = 0; t < WG_MT; ++t)
#pragma unroll
                for (int a = 0; a < 2; ++a)
#pragma unroll
                    for (int b = 0; b < 2; ++b) wmma::fill_fragment(acc[t][a][b], 0.0f);
            constexpr int XQ = WG_BM * (WG_XK / 8) / WG_THREADS;   // 4
            const int nx = WK / WG_XK, per_k = nmt * nx, total = (K / WK) * per_k;
            uint4 xr[XQ];
            auto load_x = [&](int it) {
                const int kb = it / per_k, rem = it % per_k, t = rem / nx, xh = rem % nx;
                const int rows = min(WG_BM, crow - t * WG_BM);
#pragma unroll
                for (int q = 0; q < XQ; ++q) {
                    const int i = tid + q * WG_THREADS, r = i / (WG_XK / 8), c = (i % (WG_XK / 8)) * 8;
                    xr[q] = r < rows
                        ? *reinterpret_cast<const uint4*>(X + (size_t)(c0 + t * WG_BM + r) * ldx + kb * WK + xh * WG_XK + c)
                        : make_uint4(0, 0, 0, 0);
                }
                };
            load_x(0);
            int it = 0;
            for (int k0 = 0; k0 < K; k0 += WK) {
                if constexpr (IQNL) {
                    const int r = tid >> 1, half = tid & 1;
                    const uint8_t* bp = we + (size_t)(n0 + r) * row_bytes + (size_t)(k0 / 32 + half * 2) * 18;
                    __half* o = sw + r * LDW + half * 64;
#pragma unroll
                    for (int bl = 0; bl < 2; ++bl) {
                        const uint8_t* b = bp + (size_t)bl * 18;
                        const float d = __half2float(__ushort_as_half(*(const uint16_t*)b));
                        const uint8_t* qs = b + 2;
#pragma unroll
                        for (int p = 0; p < 16; ++p) {
                            o[bl * 32 + p] = __float2half(d * (float)c_iq4nl_values[qs[p] & 0xf]);
                            o[bl * 32 + p + 16] = __float2half(d * (float)c_iq4nl_values[qs[p] >> 4]);
                        }
                    }
                }
                else if constexpr (!Q20) {
                    for (int r = warp; r < WG_BN; r += WG_THREADS / 32) {
                        const uint8_t* rp = we + (size_t)(n0 + r) * row_bytes;
                        __half* yp = sw + r * LDW;
                        if (ty == 18)      dq3xxs_s(rp, k0 / 256, yp, lane);
                        else if (ty == 22) dq2s_s(rp, k0 / 256, yp, lane);
                        else if (ty == 21) dq3s_s(rp, k0 / 256, yp, lane);
                        else               dq4xs_s(rp, k0 / 256, yp, lane);
                    }
                }
                else {
                    const int r = tid >> 1, blk = tid & 1;
                    const uint8_t* b = we + (size_t)(n0 + r) * row_bytes + (size_t)(k0 / 64 + blk) * 18;
                    const float d = __half2float(__ushort_as_half(*(const uint16_t*)b));
                    uint4 q4; memcpy(&q4, b + 2, 16);
                    const uint8_t* qb = reinterpret_cast<const uint8_t*>(&q4);
                    __half* o = sw + r * LDW + blk * 64;
#pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        const int v = qb[c];
                        *reinterpret_cast<__half2*>(o + 4 * c) =
                            __floats2half2_rn(d * (float)((v & 3) - 1), d * (float)(((v >> 2) & 3) - 1));
                        *reinterpret_cast<__half2*>(o + 4 * c + 2) =
                            __floats2half2_rn(d * (float)(((v >> 4) & 3) - 1), d * (float)(((v >> 6) & 3) - 1));
                    }
                }
#pragma unroll
                for (int t = 0; t < WG_MT; ++t) {
                    if (t >= nmt) break;
#pragma unroll 1
                    for (int xh = 0; xh < WK / WG_XK; ++xh, ++it) {
                        __syncthreads();
#pragma unroll
                        for (int q = 0; q < XQ; ++q) {
                            const int i = tid + q * WG_THREADS, r = i / (WG_XK / 8), c = (i % (WG_XK / 8)) * 8;
                            *reinterpret_cast<uint4*>(sx + r * LDX + c) = xr[q];
                        }
                        __syncthreads();
                        if (it + 1 < total) load_x(it + 1);
                        // Warp-uniform: warps whose 32 token rows start past crow
                        // contribute nothing that the store will read. Barriers
                        // above are OUTSIDE this guard, so every thread reaches them.
                        if (!rowguard || wm * 32 < crow) {
#pragma unroll
                            for (int kk = 0; kk < WG_XK; kk += 16) {
                                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
                                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
#pragma unroll
                                for (int f = 0; f < 2; ++f) {
                                    wmma::load_matrix_sync(a[f], sx + (wm * 32 + f * 16) * LDX + kk, LDX);
                                    wmma::load_matrix_sync(b[f], sw + (wn * 32 + f * 16) * LDW + xh * WG_XK + kk, LDW);
                                }
#pragma unroll
                                for (int fa = 0; fa < 2; ++fa) {
                                    if (rowguard && wm * 32 + fa * 16 >= crow) break;
#pragma unroll
                                    for (int fb = 0; fb < 2; ++fb)
                                        wmma::mma_sync(acc[t][fa][fb], a[fa], b[fb], acc[t][fa][fb]);
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
            float* so = reinterpret_cast<float*>(wg_smem);
            constexpr int LDO = WG_BN + 4;
#pragma unroll
            for (int t = 0; t < WG_MT; ++t) {
                if (t >= nmt) break;
                const int rows = min(WG_BM, crow - t * WG_BM);
#pragma unroll
                for (int fa = 0; fa < 2; ++fa)
#pragma unroll
                    for (int fb = 0; fb < 2; ++fb)
                        wmma::store_matrix_sync(so + (wm * 32 + fa * 16) * LDO + wn * 32 + fb * 16,
                            acc[t][fa][fb], LDO, wmma::mem_row_major);
                __syncthreads();
                for (int i = tid; i < rows * (WG_BN / 4); i += WG_THREADS) {
                    const int r = i / (WG_BN / 4), c = (i % (WG_BN / 4)) * 4;
                    *reinterpret_cast<float4*>(Y + (size_t)(c0 + t * WG_BM + r) * ldy + n0 + c) =
                        *reinterpret_cast<const float4*>(so + r * LDO + c);
                }
                __syncthreads();
            }
#endif
        }

        static size_t wg_smem_bytes(int wk) {
            return (size_t)WG_BN * (wk + 8) * 2 + (size_t)WG_BM * (WG_XK + 8) * 2;
        }

        // W: n_experts contiguous, stride expert_bytes. X/Y rows grouped by
        // expert; bounds[e] = first row of expert e, bounds[n_experts] = total.
        bool moe_grouped_gemm(int ty, const void* W, size_t expert_bytes, size_t row_bytes,
            int n_out, int K, const void* X, int ldx,
            const int32_t* bounds, int n_experts, int max_rows,
            float* Y, int ldy, cudaStream_t s) {
            if (!W || !X || !Y || !bounds || n_experts <= 0 || max_rows <= 0) return false;
            if (n_out % WG_BN != 0 || ldy % 4 != 0 || ldx % 8 != 0) return false;
            const bool q20 = (ty == 42), nl = (ty == 20);
            if (q20 || nl) { if (K % 128 != 0) return false; }
            else {
                if (K % 256 != 0) return false;
                if (ty != 18 && ty != 22 && ty != 21 && ty != 23) return false;
            }
            const int mt = (max_rows + WG_MT * WG_BM - 1) / (WG_MT * WG_BM);
            if ((long long)n_experts * mt > 65535) return false;
            const dim3 grid((unsigned)(n_out / WG_BN), (unsigned)(n_experts * mt));
            static bool attr[64] = {};
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
            if (!attr[dev]) {
                cudaFuncSetAttribute(moe_grouped_kernel<256, false>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)wg_smem_bytes(256));
                cudaFuncSetAttribute(moe_grouped_kernel<128, true>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)wg_smem_bytes(128));
                cudaFuncSetAttribute(moe_grouped_kernel<128, false, true>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)wg_smem_bytes(128));
                (void)cudaGetLastError();
                attr[dev] = true;
            }
            const bool rowguard = mc_rowguard();
            if (q20)
                moe_grouped_kernel<128, true> << <grid, WG_THREADS, wg_smem_bytes(128), s >> >
                (ty, (const uint8_t*)W, expert_bytes, row_bytes, K, (const __half*)X, ldx, bounds, mt, Y, ldy, rowguard);
            else if (nl)
                moe_grouped_kernel<128, false, true> << <grid, WG_THREADS, wg_smem_bytes(128), s >> >
                (ty, (const uint8_t*)W, expert_bytes, row_bytes, K, (const __half*)X, ldx, bounds, mt, Y, ldy, rowguard);
            else
                moe_grouped_kernel<256, false> << <grid, WG_THREADS, wg_smem_bytes(256), s >> >
                (ty, (const uint8_t*)W, expert_bytes, row_bytes, K, (const __half*)X, ldx, bounds, mt, Y, ldy, rowguard);
            const cudaError_t le = cudaGetLastError();
            if (le != cudaSuccess) {
                fprintf(stderr, "moe grp: launch err=%s ty=%d ne=%d maxr=%d n_out=%d K=%d ldx=%d ldy=%d\n",
                    cudaGetErrorString(le), ty, n_experts, max_rows, n_out, K, ldx, ldy);
                probe_state("moe grp launch failed");
            }
            return le == cudaSuccess;
        }

        // ---- P6e grouped spike: NG experts x K tokens, gate+up+swiglu+down ----
        static uint8_t* g_grPool = nullptr; static size_t g_grCap = 0;
        static float* g_grHy = nullptr; static size_t g_grHycap = 0;
        static bool gr_pool(size_t need, size_t host_need) {
            if (need > g_grCap) {
                if (g_grPool) cudaFree(g_grPool);
                g_grPool = nullptr; g_grCap = 0;
                if (cudaMalloc(&g_grPool, need) != cudaSuccess) { cudaGetLastError(); return false; }
                g_grCap = need;
            }
            if (host_need > g_grHycap) {
                if (g_grHy) cudaFreeHost(g_grHy);
                g_grHy = nullptr; g_grHycap = 0;
                if (cudaHostAlloc(&g_grHy, host_need * 4, cudaHostAllocDefault) != cudaSuccess) {
                    cudaGetLastError(); return false;
                }
                g_grHycap = host_need;
            }
            return true;
        }
        static size_t gr_rb(int ty, int64_t n) {
            switch (ty) {
            case 18: return (size_t)(n / 256) * 98;
            case 22: return (size_t)(n / 256) * 82;
            case 21: return (size_t)(n / 256) * 110;
            case 23: return (size_t)(n / 256) * 136;
            case 20: return (size_t)(n / 32) * 18;
            case 42: return (size_t)(n / 64) * 18;
            default: return 0;
            }
        }
        static size_t gr_al(size_t x) { return (x + 255) & ~(size_t)255; }

        // xs: NG*K rows of E floats, row r = (expert r/K, token r%K).
        // yd: NG*K rows of E floats out. rep[0..6] = upload, xcvt, gemm_gu,
        // swiglu, gemm_dn, d2h, total (ms).
        bool spike_moe_grouped(int gu_ty, int dn_ty, int64_t E, int64_t FE,
            const uint8_t* qg, const uint8_t* qu, const uint8_t* qd,
            int NG, int K, const float* xs, float* yd, double* rep) {
            if (NG < 1 || K < 1 || E < 1 || FE < 1 || !qg || !qu || !qd || !xs || !yd || !rep)
                return false;
            const size_t rbg = gr_rb(gu_ty, E), rbd = gr_rb(dn_ty, FE);
            if (!rbg || !rbd) { fprintf(stderr, "spike grp: unsupported ty %d/%d\n", gu_ty, dn_ty); return false; }
            if (!g_natS) {
                if (cudaStreamCreate(&g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
            }
            if (!moe_tables_init()) { fprintf(stderr, "spike grp: tables_init failed\n"); return false; }

            const size_t rows = (size_t)NG * K;
            const size_t eb_g = (size_t)FE * rbg, eb_d = (size_t)E * rbd;
            size_t o = 0;
            const size_t oWg = o; o = gr_al(o + (size_t)NG * eb_g);
            const size_t oWu = o; o = gr_al(o + (size_t)NG * eb_g);
            const size_t oWd = o; o = gr_al(o + (size_t)NG * eb_d);
            const size_t oX = o; o = gr_al(o + rows * (size_t)E * 2);
            const size_t oYg = o; o = gr_al(o + rows * (size_t)FE * 4);
            const size_t oYu = o; o = gr_al(o + rows * (size_t)FE * 4);
            const size_t oH = o; o = gr_al(o + rows * (size_t)FE * 2);
            const size_t oYd = o; o = gr_al(o + rows * (size_t)E * 4);
            const size_t oB = o; o = gr_al(o + ((size_t)NG + 1) * 4);
            const size_t oX32 = o; o = gr_al(o + rows * (size_t)E * 4);
            if (!gr_pool(o, rows * (size_t)E)) { fprintf(stderr, "spike grp: pool %zu B failed\n", o); return false; }

            uint8_t* Wg = g_grPool + oWg; uint8_t* Wu = g_grPool + oWu; uint8_t* Wd = g_grPool + oWd;
            __half* Xf = (__half*)(g_grPool + oX);
            float* Yg = (float*)(g_grPool + oYg); float* Yu = (float*)(g_grPool + oYu);
            __half* Hf = (__half*)(g_grPool + oH); float* Yd = (float*)(g_grPool + oYd);
            int32_t* B = (int32_t*)(g_grPool + oB); float* X32 = (float*)(g_grPool + oX32);

            std::vector<int32_t> bh((size_t)NG + 1);
            for (int e = 0; e <= NG; ++e) bh[(size_t)e] = e * K;
            cudaMemcpyAsync(B, bh.data(), bh.size() * 4, cudaMemcpyHostToDevice, g_natS);

            const int cvb = (int)((rows * (size_t)E + 255) / 256);
            const int swb = (int)((rows * (size_t)FE + 255) / 256);
            const int maxr = K;

            // WARM-UP, UNTIMED (cuBLAS-free here, but the first WMMA launch
            // carries module load; keep it out of the timed pass).
            for (int pass = 0; pass < 2; ++pass) {
                const bool timed = (pass == 1);
                cudaEvent_t ev[7];
                if (timed) for (int i = 0; i < 7; ++i) cudaEventCreate(&ev[i]);
                const auto w0 = std::chrono::steady_clock::now();
                if (timed) cudaEventRecord(ev[0], g_natS);
                cudaMemcpyAsync(Wg, qg, (size_t)NG * eb_g, cudaMemcpyHostToDevice, g_natS);
                cudaMemcpyAsync(Wu, qu, (size_t)NG * eb_g, cudaMemcpyHostToDevice, g_natS);
                cudaMemcpyAsync(Wd, qd, (size_t)NG * eb_d, cudaMemcpyHostToDevice, g_natS);
                if (timed) cudaEventRecord(ev[1], g_natS);
                cudaMemcpyAsync(X32, xs, rows * (size_t)E * 4, cudaMemcpyHostToDevice, g_natS);
                moe_cvt_f16_kernel << <cvb, 256, 0, g_natS >> > (X32, Xf, rows * (size_t)E);
                if (timed) cudaEventRecord(ev[2], g_natS);
                bool ok = moe_grouped_gemm(gu_ty, Wg, eb_g, rbg, (int)FE, (int)E,
                    Xf, (int)E, B, NG, maxr, Yg, (int)FE, g_natS);
                ok = ok && moe_grouped_gemm(gu_ty, Wu, eb_g, rbg, (int)FE, (int)E,
                    Xf, (int)E, B, NG, maxr, Yu, (int)FE, g_natS);
                if (timed) cudaEventRecord(ev[3], g_natS);
                moe_swiglu_f16_kernel << <swb, 256, 0, g_natS >> > (Yg, Yu, Hf, rows * (size_t)FE);
                if (timed) cudaEventRecord(ev[4], g_natS);
                ok = ok && moe_grouped_gemm(dn_ty, Wd, eb_d, rbd, (int)E, (int)FE,
                    Hf, (int)FE, B, NG, maxr, Yd, (int)E, g_natS);
                if (timed) cudaEventRecord(ev[5], g_natS);
                cudaMemcpyAsync(g_grHy, Yd, rows * (size_t)E * 4, cudaMemcpyDeviceToHost, g_natS);
                if (timed) cudaEventRecord(ev[6], g_natS);
                if (cudaStreamSynchronize(g_natS) != cudaSuccess || !ok) {
                    fprintf(stderr, "spike grp: run failed (pass %d): %s\n", pass,
                        cudaGetErrorString(cudaGetLastError()));
                    if (timed) for (int i = 0; i < 7; ++i) cudaEventDestroy(ev[i]);
                    return false;
                }
                if (timed) {
                    const auto w1 = std::chrono::steady_clock::now();
                    float ms[6] = { 0,0,0,0,0,0 };
                    for (int i = 0; i < 6; ++i) cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]);
                    for (int i = 0; i < 7; ++i) cudaEventDestroy(ev[i]);
                    for (int i = 0; i < 6; ++i) rep[i] = (double)ms[i];
                    rep[6] = std::chrono::duration<double, std::milli>(w1 - w0).count();
                }
            }
            memcpy(yd, g_grHy, rows * (size_t)E * 4);
            return true;
        }

        // ---- P6e grouped driver: one layer, groups of 16 experts ----
        __global__ void moe_gather_f16_kernel(const float* __restrict__ src,
            const int32_t* __restrict__ tok, __half* __restrict__ dst,
            int64_t ncr, int64_t E) {
            const int64_t total = ncr * E;
            for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
                i < total; i += (int64_t)gridDim.x * blockDim.x) {
                const int64_t r = i / E, c = i - r * E;
                dst[i] = __float2half(src[(size_t)tok[r] * (size_t)E + c]);
            }
        }

        // P6c BORROW: the grouped workspace lives in the expert cache's own
        // segments (Strata: "the prompt path borrows 776 CUDA0 cache slots
        // (1.50 GiB)" of a 911-slot / 1.76 GiB cache). No second pool, no
        // cudaMalloc, no cudaFree -- so nothing is allocated after the 44 GiB
        // pin and the cache gets every byte back at the hand-back.
        struct GlRegions {
            uint8_t* G = nullptr, * U = nullptr, * D = nullptr;
            __half* X = nullptr, * H = nullptr;
            float* Yg = nullptr, * Yu = nullptr, * Yd = nullptr, * Cu = nullptr;
            int32_t* B = nullptr, * Tk = nullptr;
        };
        static GlRegions g_gl;
        static int64_t   g_gl_ncr = -1;
        // eb_g/eb_d vary by quant type: rbg is 820 (ty22), 980 (ty18),
        // 1100 (ty21), and L47 is IQ4_XS (ty23). Keying only on ncr made
        // layer 0's smaller G/U serve every later type -> writes past G
        // into U -> NaN logits (ids all 0). MEASURED 2026-12-13.
        static size_t    g_gl_ebg = 0, g_gl_ebd = 0;

        // Hand back. MUST NOT cudaFree: the memory belongs to the slab.
        void moe_grouped_free() {
            // Refusal is the EXPECTED state at decode: cfg.need_logits is true,
            // so this runs every step while the cache owns the slab. Note once.
            if (!moe_scratch_reset()) {
                static bool noted = false;
                if (!noted) {
                    noted = true;
                    fprintf(stderr, "moe grp: hand-back skipped, cache owns the slab "
                        "(normal at decode)\n");
                }
            }
            g_gl = GlRegions{};
            g_gl_ncr = -1; g_gl_ebg = 0; g_gl_ebd = 0;
        }

        // Bit-exact GPU reduce: separate mul and add (__fmul_rn/__fadd_rn),
        // k ascending, seeded from the uploaded acc so it is correct whatever
        // acc already holds. Replaces a 52 MB D2H + a CPU loop with a 5.24 MB
        // upload, one kernel, and a 5.24 MB D2H.
        __global__ void moe_reduce_kernel(const float* __restrict__ Yd,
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
                    const float s = Yd[(size_t)rm[sl] * (size_t)E + e];
                    o = __fadd_rn(o, __fmul_rn(w, s));
                }
                acc[i] = o;
            }
        }
        static float* g_rdA = nullptr; static size_t g_rdAc = 0;
        static uint64_t* g_rdR = nullptr; static size_t g_rdRc = 0;
        static float* g_rdW = nullptr; static size_t g_rdWc = 0;
        static float* g_rdH = nullptr; static size_t g_rdHc = 0;
        // Self-contained: fa_buf/fa_host live in the FA2 block, which is
        // AFTER this point in the file. Do not reference them from here.
        template<typename T> static bool rd_buf(T*& p, size_t& cap, size_t n) {
            if (n <= cap) return true;
            if (g_ws_pinned) { ws_refused("rd_buf"); return false; }
            if (p) cudaFree(p);
            p = nullptr; cap = 0;
            if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            cap = n; return true;
        }
        // HOST landing: cudaHostAlloc, never cudaMalloc -- it is memcpy'd on
        // the host after the D2H.
        static bool rd_host(size_t n) {
            if (n <= g_rdHc) return true;
            if (g_ws_pinned) { ws_refused("rd_host"); return false; }
            if (g_rdH) cudaFreeHost(g_rdH);
            g_rdH = nullptr; g_rdHc = 0;
            if (cudaHostAlloc(&g_rdH, n * 4, cudaHostAllocDefault) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            g_rdHc = n; return true;
        }

        // Pre-pin reservation. After cudaHostRegister maps 44 GiB, WDDM has no
        // budget left for cudaMalloc: MEASURED "nat_upload: cudaMalloc(3 MB)
        // FAILED" on blk.0.hc_attn_down, then "moe grp: pool 46894080 B failed".
        // Strata allocates every device buffer before it registers.
        // No pre-pin reservation needed: the workspace is borrowed from the
        // slab, which gpu_reserve_all allocates before the pin.
        bool gl_pool_reserve(size_t bytes) { (void)bytes; return true; }
        bool rd_buf_reserve(size_t na, size_t ns) {
            return rd_buf(g_rdA, g_rdAc, na) && rd_buf(g_rdR, g_rdRc, ns)
                && rd_buf(g_rdW, g_rdWc, ns) && rd_host(na);
        }

        // reserve_workspaces() lives at the END of this file: it must see
        // fa_buf/qs_buf, which are defined after this point.
        // ---- Pre-pin reservation of every grow-only workspace ---------------

        // gbase/ubase/dbase = host arena address of expert 0; stride = per-expert
        // bytes. experts[n_experts] = active ids; cstart[n_experts+1] = cr row
        // offsets. cur = T*E floats; tok[ncr] = token index per cr row.
        // part_out receives ncr*E floats in cr order.
        bool moe_grouped_layer(int gu_ty, int dn_ty, int64_t E, int64_t FE,
            const uint8_t* gbase, const uint8_t* ubase, const uint8_t* dbase,
            int64_t gstride, int64_t ustride, int64_t dstride,
            const int32_t* experts, int n_experts, const int32_t* cstart,
            const float* cur, int T, const int32_t* tok, int64_t ncr,
            float* part_out,
            const uint64_t* rowmap, const float* sw, int64_t NU, float* acc_io) {
            if (!g_natS || n_experts <= 0 || ncr <= 0 || T <= 0) {
                fprintf(stderr, "moe grp: bad args stream=%d ne=%d ncr=%lld T=%d\n",
                    (int)(g_natS != nullptr), n_experts, (long long)ncr, T);
                return false;
            }
            if (!gbase || !ubase || !dbase || !experts || !cstart || !cur || !tok || !part_out) {
                fprintf(stderr, "moe grp: null argument\n");
                return false;
            }
            if (!moe_tables_init()) { fprintf(stderr, "moe grp: tables_init failed\n"); return false; }
            const size_t rbg = gr_rb(gu_ty, E), rbd = gr_rb(dn_ty, FE);
            if (!rbg || !rbd) {
                fprintf(stderr, "moe grp: unsupported ty gu=%d dn=%d (rb %zu/%zu) "
                    "-- raw GGUF types required, not kind indices\n",
                    gu_ty, dn_ty, rbg, rbd);
                return false;
            }

            const int NG = 16;
            const size_t eb_g = (size_t)FE * rbg, eb_d = (size_t)E * rbd;
            // ncr is T*NU, constant across layers within a chunk, so the first
            // layer borrows and the other 47 reuse. A bump allocator called
            // per layer would exhaust the slab in one layer.
            if (g_gl_ready &&
                (g_gl_ncr != ncr || g_gl_ebg != eb_g || g_gl_ebd != eb_d)) {
                // Release the previous borrow first: the allocator is a bump
                // pointer, so re-taking without a reset would double-spend.
                if (!moe_scratch_reset()) {
                    fprintf(stderr, "moe grp: re-borrow REFUSED (cache owns slab)\n");
                    return false;
                }
            }
            if (!g_gl_ready) {
                GlRegions r;
                bool ok = true;
                auto take = [&](size_t b) -> void* {
                    void* p = moe_scratch_alloc(b);
                    if (!p) ok = false;
                    return p;
                    };
                r.G = (uint8_t*)take((size_t)NG * eb_g);
                r.U = (uint8_t*)take((size_t)NG * eb_g);
                r.D = (uint8_t*)take((size_t)NG * eb_d);
                r.X = (__half*)take((size_t)ncr * (size_t)E * 2);
                r.Yg = (float*)take((size_t)ncr * (size_t)FE * 4);
                r.Yu = (float*)take((size_t)ncr * (size_t)FE * 4);
                r.H = (__half*)take((size_t)ncr * (size_t)FE * 2);
                r.Yd = (float*)take((size_t)ncr * (size_t)E * 4);
                r.B = (int32_t*)take(((size_t)NG + 1) * 4);
                r.Tk = (int32_t*)take((size_t)ncr * 4);
                r.Cu = (float*)take((size_t)T * (size_t)E * 4);
                if (!ok) {
                    fprintf(stderr, "moe grp: borrow failed at ncr=%lld "
                        "(largest region %zu B, segment %zu B)\n",
                        (long long)ncr, (size_t)ncr * (size_t)E * 4,
                        (size_t)(256ull << 20));
                    return false;
                }
                g_gl = r; g_gl_ncr = ncr;
                g_gl_ebg = eb_g; g_gl_ebd = eb_d;
                g_gl_ready = true;
            }
            uint8_t* G = g_gl.G; uint8_t* U = g_gl.U; uint8_t* D = g_gl.D;
            __half* X = g_gl.X;
            float* Yg = g_gl.Yg; float* Yu = g_gl.Yu;
            __half* H = g_gl.H; float* Yd = g_gl.Yd;
            int32_t* B = g_gl.B;
            int32_t* Tk = g_gl.Tk; float* Cu = g_gl.Cu;

            {
                GrpNs _g(G_GATHER);
                cudaMemcpyAsync(Cu, cur, (size_t)T * (size_t)E * 4, cudaMemcpyHostToDevice, g_natS);
                cudaMemcpyAsync(Tk, tok, (size_t)ncr * 4, cudaMemcpyHostToDevice, g_natS);
                {
                    const int64_t tot = ncr * E;
                    const int nb = (int)std::min<int64_t>((tot + 255) / 256, 65535);
                    moe_gather_f16_kernel << <nb, 256, 0, g_natS >> > (Cu, Tk, X, ncr, E);
                }
            }
            std::vector<int32_t> bh((size_t)NG + 1);
            grp_ev_begin();
            for (int j0 = 0; j0 < n_experts; j0 += NG) {
                const int nx = std::min(NG, n_experts - j0);
                grp_ev_types(gu_ty, dn_ty);
                grp_ev_mark();                       // copy start
                for (int q = 0; q < nx; ++q) {
                    GrpNs _c(G_COPY);
                    const int32_t e = experts[j0 + q];
                    const cudaError_t c1 = copy_host_split(G + (size_t)q * eb_g,
                        gbase + (size_t)e * gstride, eb_g, g_natS);
                    if (c1 != cudaSuccess) {
                        fprintf(stderr, "moe grp: copy G err=%s e=%d off=%zu bytes=%zu host=%p base=%p\n",
                            cudaGetErrorString(c1), e, (size_t)e * gstride, eb_g,
                            (const void*)(gbase + (size_t)e * gstride), (const void*)gbase);
                        probe_state("moe grp copy G failed");
                    }
                    const cudaError_t c2 = copy_host_split(U + (size_t)q * eb_g,
                        ubase + (size_t)e * ustride, eb_g, g_natS);
                    if (c2 != cudaSuccess)
                        fprintf(stderr, "moe grp: copy U err=%s e=%d off=%zu bytes=%zu\n",
                            cudaGetErrorString(c2), e, (size_t)e * ustride, eb_g);
                    const cudaError_t c3 = copy_host_split(D + (size_t)q * eb_d,
                        dbase + (size_t)e * dstride, eb_d, g_natS);
                    g_grp_bytes.fetch_add((uint64_t)eb_g * 2 + eb_d);
                    g_grp_experts.fetch_add(1);
                    if (c3 != cudaSuccess)
                        fprintf(stderr, "moe grp: copy D err=%s e=%d off=%zu bytes=%zu\n",
                            cudaGetErrorString(c3), e, (size_t)e * dstride, eb_d);
                }
                {
                    GrpNs _b(G_BCOPY);
                    for (int i = 0; i <= nx; ++i) bh[(size_t)i] = cstart[j0 + i];
                    const cudaError_t cb = cudaMemcpyAsync(B, bh.data(), ((size_t)nx + 1) * 4,
                        cudaMemcpyHostToDevice, g_natS);
                    if (cb != cudaSuccess)
                        fprintf(stderr, "moe grp: copy B err=%s nx=%d\n", cudaGetErrorString(cb), nx);
                }
                grp_ev_mark();                       // copy end / gemm start
                const int r0 = cstart[j0], nr = cstart[j0 + nx] - r0;
                int maxr = 0;
                for (int i = 0; i < nx; ++i)
                    maxr = std::max(maxr, cstart[j0 + i + 1] - cstart[j0 + i]);
                {
                    GrpNs _gu(G_GEMM_GU);
                    if (!moe_grouped_gemm(gu_ty, G, eb_g, rbg, (int)FE, (int)E,
                        X, (int)E, B, nx, maxr, Yg, (int)FE, g_natS)) {
                        fprintf(stderr, "moe grp: GEMM gate failed gu=%d j0=%d nx=%d maxr=%d rbg=%zu\n",
                            gu_ty, j0, nx, maxr, rbg);
                        return false;
                    }
                    if (!moe_grouped_gemm(gu_ty, U, eb_g, rbg, (int)FE, (int)E,
                        X, (int)E, B, nx, maxr, Yu, (int)FE, g_natS)) {
                        fprintf(stderr, "moe grp: GEMM up failed gu=%d j0=%d nx=%d maxr=%d rbg=%zu\n",
                            gu_ty, j0, nx, maxr, rbg);
                        return false;
                    }
                }
                {
                    GrpNs _sw(G_SWIGLU);
                    const size_t n = (size_t)nr * (size_t)FE;
                    const int nb = (int)((n + 255) / 256);
                    moe_swiglu_f16_kernel << <nb, 256, 0, g_natS >> >
                        (Yg + (size_t)r0 * FE, Yu + (size_t)r0 * FE, H + (size_t)r0 * FE, n);
                }
                grp_ev_mark();                       // gu+swiglu end
                {
                    GrpNs _dn(G_GEMM_DN);
                    if (!moe_grouped_gemm(dn_ty, D, eb_d, rbd, (int)E, (int)FE,
                        H, (int)FE, B, nx, maxr, Yd, (int)E, g_natS)) {
                        fprintf(stderr, "moe grp: GEMM down failed dn=%d j0=%d nx=%d maxr=%d rbd=%zu\n",
                            dn_ty, j0, nx, maxr, rbd);
                        return false;
                    }
                }
                grp_ev_mark();                       // gemm end
            }
            if (acc_io && rowmap && sw && NU > 0) {
                const size_t na = (size_t)T * (size_t)E;
                const size_t ns = (size_t)T * (size_t)NU;
                if (!rd_buf(g_rdA, g_rdAc, na) || !rd_buf(g_rdR, g_rdRc, ns) ||
                    !rd_buf(g_rdW, g_rdWc, ns) || !rd_host(na)) {
                    fprintf(stderr, "moe grp: reduce buffers failed\n");
                    return false;
                }
                const float* rsrc = acc_io;
                if (rd_pin_src()) {
                    GrpNs _p(G_RD_PIN);
                    memcpy(g_rdH, acc_io, na * 4);   // host -> pinned, ~5.24 MB
                    rsrc = g_rdH;
                }
                {
                    GrpNs _a(G_RD_A);
                    cudaMemcpyAsync(g_rdA, rsrc, na * 4, cudaMemcpyHostToDevice, g_natS);
                }
                {
                    GrpNs _m(G_RD_MAP);
                    cudaMemcpyAsync(g_rdR, rowmap, ns * sizeof(uint64_t),
                        cudaMemcpyHostToDevice, g_natS);
                    cudaMemcpyAsync(g_rdW, sw, ns * 4, cudaMemcpyHostToDevice, g_natS);
                }
                {
                    GrpNs _k(G_RD_KERN);
                    const int nb = (int)std::min<size_t>((na + 255) / 256, 65535);
                    moe_reduce_kernel << <nb, 256, 0, g_natS >> >
                        (Yd, g_rdR, g_rdW, g_rdA, (int64_t)T, E, NU);
                    if (cudaGetLastError() != cudaSuccess) {
                        fprintf(stderr, "moe grp: reduce launch failed: %s\n",
                            cudaGetErrorString(cudaGetLastError()));
                        return false;
                    }
                }
                {
                    GrpNs _d(G_RD_D2H);
                    cudaMemcpyAsync(g_rdH, g_rdA, na * 4, cudaMemcpyDeviceToHost, g_natS);
                }
                const bool sync_ok = [&] { GrpNs _sy(G_SYNC);
                return cudaStreamSynchronize(g_natS) == cudaSuccess; }();
                grp_ev_collect();
                if (!sync_ok) {
                    fprintf(stderr, "moe grp: reduce sync failed: %s\n",
                        cudaGetErrorString(cudaGetLastError()));
                    return false;
                }
                memcpy(acc_io, g_rdH, na * 4);
                return true;
            }
            cudaMemcpyAsync(part_out, Yd, (size_t)ncr * (size_t)E * 4,
                cudaMemcpyDeviceToHost, g_natS);
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) {
                fprintf(stderr, "moe grp: sync failed: %s\n",
                    cudaGetErrorString(cudaGetLastError()));
                return false;
            }
            return true;
        }

        // ================= P6f FA2 prefill spike ============================
        // One block per (kv_head, query). GRP query heads share ONE K/V read.
        // Online softmax per head: m, l, O[DH]. Formulas per FA2 (Dao-AILab):
        //   mn = max(m_old, max(S_tile));  sc = exp(m_old - mn)
        //   l  = l*sc + sum(exp(S_i - mn))
        //   O  = O*sc + sum_i exp(S_i - mn)*V_i ;  final O /= l
        // Masked scores use the CPU's -1e9f convention so expf underflows to
        // exactly 0.0f, matching the existing zero-skip semantics.
        // A FULLY-MASKED TILE IS SKIPPED: the first tile can be entirely masked
        // when the indexer drops pool 0, and seeding m=-1e9 there would give
        // exp(0)=1 for every masked entry and poison l and O.
        template<int DH, int GRP, int ST, bool Q8>
        __global__ void fa2_prefill_kernel(
            const float* __restrict__ q, const float* __restrict__ K,
            const float* __restrict__ V, const uint8_t* __restrict__ mk,
            int n_kv, int Hkv, int Hq, int64_t pos_start, float kqsc,
            float* __restrict__ ao,
            const uint8_t* __restrict__ K8, const uint8_t* __restrict__ V8,
            int row_bytes) {
            const int hk = blockIdx.x, t = blockIdx.y;
            const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
            const int h = hk * GRP + warp;
            const int kv_dim = Hkv * DH;
            const int64_t lim = pos_start + t;
            const int64_t nv = min((int64_t)n_kv, lim + 1);
            const int nth = blockDim.x;

            extern __shared__ float sm[];
            float* s_q = sm;
            float* s_O = s_q + GRP * DH;
            float* s_K = s_O + GRP * DH;
            float* s_V = s_K + ST * DH;
            float* s_m = s_V + ST * DH;
            float* s_l = s_m + GRP;

            for (int i = tid; i < GRP * DH; i += nth) {
                const int hh = i / DH, d = i - hh * DH;
                s_q[i] = q[(size_t)t * Hq * DH + (size_t)(hk * GRP + hh) * DH + d];
            }
            for (int i = tid; i < GRP * DH; i += nth) s_O[i] = 0.0f;
            if (tid < GRP) { s_m[tid] = -1e9f; s_l[tid] = 0.0f; }
            __syncthreads();

            const uint8_t* mrow = mk ? (mk + (size_t)t * n_kv) : nullptr;
            const float* qw = s_q + warp * DH;
            float* Ow = s_O + warp * DH;

            for (int64_t s0 = 0; s0 < nv; s0 += ST) {
                const int ns = (int)min((int64_t)ST, nv - s0);
                for (int i = tid; i < ns * DH; i += nth) {
                    const int r = i / DH, d = i - r * DH;
                    if (Q8) {
                        // One head slice is DH/32 blocks of 34 B. Block b of
                        // head hk starts at row*row_bytes + hk*(DH/32)*34 + b*34.
                        // The 32 threads sharing a block read the SAME 2 scale
                        // bytes -> one broadcast transaction, not 32.
                        const size_t base = (size_t)(s0 + r) * (size_t)row_bytes
                            + (size_t)hk * (DH / 32) * 34;
                        const size_t bo = base + (size_t)(d >> 5) * 34;
                        const uint16_t sh = (uint16_t)((uint32_t)K8[bo] | ((uint32_t)K8[bo + 1] << 8));
                        const uint16_t sv = (uint16_t)((uint32_t)V8[bo] | ((uint32_t)V8[bo + 1] << 8));
                        s_K[i] = (float)(int8_t)K8[bo + 2 + (d & 31)] * __half2float(__ushort_as_half(sh));
                        s_V[i] = (float)(int8_t)V8[bo + 2 + (d & 31)] * __half2float(__ushort_as_half(sv));
                    }
                    else {
                        const size_t off = (size_t)(s0 + r) * kv_dim + hk * DH + d;
                        s_K[i] = K[off];
                        s_V[i] = V[off];
                    }
                }
                __syncthreads();

                float sc[ST];
                bool any = false;
                for (int i = 0; i < ST; ++i) {
                    if (i >= ns) { sc[i] = -1e9f; continue; }
                    const int64_t s = s0 + i;
                    if (mrow && !mrow[s]) { sc[i] = -1e9f; continue; }
                    float a = 0.0f;
                    for (int d = lane; d < DH; d += 32) a += qw[d] * s_K[i * DH + d];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        a += __shfl_down_sync(0xffffffffu, a, off);
                    a = __shfl_sync(0xffffffffu, a, 0);
                    sc[i] = a * kqsc;
                    any = true;
                }
                // `any` depends only on (t,s), never on the head, so it is
                // BLOCK-uniform: no warp diverges at the barriers below.
                if (any) {
                    float mb = sc[0];
#pragma unroll
                    for (int i = 1; i < ST; ++i) mb = fmaxf(mb, sc[i]);
                    const float mo = s_m[warp];
                    const float mn = fmaxf(mo, mb);
                    const float scl = expf(mo - mn);
                    float p[ST], ps = 0.0f;
#pragma unroll
                    for (int i = 0; i < ST; ++i) { p[i] = expf(sc[i] - mn); ps += p[i]; }
                    // Every lane must have READ s_m[warp] before lane 0 writes it.
                    __syncwarp();
                    if (lane == 0) {
                        s_l[warp] = s_l[warp] * scl + ps;
                        s_m[warp] = mn;
                    }
                    // Bound by ns, NOT ST. s_V[ns*DH .. ST*DH) is never written
                    // on a tail tile; p[i] is 0 there, but 0 * uninitialized is
                    // NaN when those shared bytes hold a NaN pattern. That
                    // poisoned 2 of 53 query rows at T=53 and spread through
                    // attention to the whole residual by layer 4.
                    // ns is block-uniform, so no divergence, and tail tiles now
                    // do LESS work than before.
                    for (int d = lane; d < DH; d += 32) {
                        float o = Ow[d] * scl;
                        for (int i = 0; i < ns; ++i) o += p[i] * s_V[i * DH + d];
                        Ow[d] = o;
                    }
                }
                __syncthreads();
            }
            const float lv = s_l[warp];
            const float inv = (lv != 0.0f) ? 1.0f / lv : 0.0f;
            for (int d = lane; d < DH; d += 32)
                ao[(size_t)t * Hq * DH + (size_t)h * DH + d] = Ow[d] * inv;
        }

        static float* g_faQ = nullptr; static size_t g_faQc = 0;
        static float* g_faK = nullptr; static size_t g_faKc = 0;
        static float* g_faV = nullptr; static size_t g_faVc = 0;
        // Q8 KV staging: 544 B/row against 2048 B F32 at kv_dim 512.
        static uint8_t* g_faK8 = nullptr; static size_t g_faK8c = 0;
        static uint8_t* g_faV8 = nullptr; static size_t g_faV8c = 0;
        static uint8_t* g_faM = nullptr; static size_t g_faMc = 0;
        static float* g_faO = nullptr; static size_t g_faOc = 0;
        static float* g_faH = nullptr; static size_t g_faHc = 0;
        // MUST be cudaHostAlloc, not cudaMalloc: this buffer is memcpy'd on the
        // HOST after the D2H. A device pointer here kills the process with a
        // plain access violation -- no CUDA error, no log line, which is exactly
        // how the first fa2 spike run ended.
        static bool fa_host(size_t n) {
            if (n <= g_faHc) return true;
            if (g_ws_pinned) { ws_refused("fa_host"); return false; }
            if (g_faH) cudaFreeHost(g_faH);
            g_faH = nullptr; g_faHc = 0;
            if (cudaHostAlloc(&g_faH, n * 4, cudaHostAllocDefault) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            g_faHc = n; return true;
        }
        template<typename T> static bool fa_buf(T*& p, size_t& cap, size_t n) {
            if (n <= cap) return true;
            if (g_ws_pinned) {
                // Name the exact buffer: p + element size + the request that
                // exceeded it (the L3 walk refusal hunt, 2026-12-23).
                fprintf(stderr, "ws: fa_buf refused p=%p need=%zu cap=%zu esz=%zu\n",
                    (void*)p, n, cap, sizeof(T));
                return false;
            }
            if (p) cudaFree(p);
            p = nullptr; cap = 0;
            if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) { cudaGetLastError(); return false; }
            cap = n; return true;
        }

        // Spike: T queries against n_kv keys, one QSA layer. rep[0..3] =
        // upload, kernel, d2h, total ms. ao_out receives T*Hq*DH floats.
        bool spike_fa2(const float* q, const float* K, const float* V,
            const uint8_t* mk, int T, int n_kv, int Hq, int Hkv, int DH,
            int64_t pos_start, float kqsc, float* ao_out, double* rep) {
            if (!q || !K || !V || !ao_out || !rep || T < 1 || n_kv < 1) return false;
            if (DH != 256 || Hq != Hkv * 12) {
                fprintf(stderr, "spike fa2: geometry DH=%d Hq=%d Hkv=%d unsupported\n",
                    DH, Hq, Hkv);
                return false;
            }
            if (!g_natS && cudaStreamCreate(&g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            const size_t nq = (size_t)T * Hq * DH, nk = (size_t)n_kv * Hkv * DH;
            const size_t nm = (size_t)T * n_kv;
            if (!fa_buf(g_faQ, g_faQc, nq) || !fa_buf(g_faK, g_faKc, nk) ||
                !fa_buf(g_faV, g_faVc, nk) || !fa_buf(g_faO, g_faOc, nq) ||
                (mk && !fa_buf(g_faM, g_faMc, nm)) || !fa_host(nq)) {
                fprintf(stderr, "spike fa2: buffer alloc failed\n"); return false;
            }
            constexpr int GRP = 12, ST = 8;
            const size_t smem = ((size_t)GRP * DH * 2 + (size_t)ST * DH * 2 + GRP * 2) * 4;
            const dim3 grid((unsigned)Hkv, (unsigned)T), blk(GRP * 32);
            cudaEvent_t ev[4];
            for (int i = 0; i < 4; ++i) cudaEventCreate(&ev[i]);
            for (int pass = 0; pass < 2; ++pass) {
                const bool tm = (pass == 1);
                const auto w0 = std::chrono::steady_clock::now();
                if (tm) cudaEventRecord(ev[0], g_natS);
                cudaMemcpyAsync(g_faQ, q, nq * 4, cudaMemcpyHostToDevice, g_natS);
                cudaMemcpyAsync(g_faK, K, nk * 4, cudaMemcpyHostToDevice, g_natS);
                cudaMemcpyAsync(g_faV, V, nk * 4, cudaMemcpyHostToDevice, g_natS);
                if (mk) cudaMemcpyAsync(g_faM, mk, nm, cudaMemcpyHostToDevice, g_natS);
                if (tm) cudaEventRecord(ev[1], g_natS);
                fa2_prefill_kernel<256, GRP, ST, false> << <grid, blk, smem, g_natS >> >
                    (g_faQ, g_faK, g_faV, mk ? g_faM : nullptr,
                        n_kv, Hkv, Hq, pos_start, kqsc, g_faO, nullptr, nullptr, 0);
                if (cudaGetLastError() != cudaSuccess) {
                    fprintf(stderr, "spike fa2: launch failed: %s\n",
                        cudaGetErrorString(cudaGetLastError()));
                    for (int i = 0; i < 4; ++i) cudaEventDestroy(ev[i]);
                    return false;
                }
                if (tm) cudaEventRecord(ev[2], g_natS);
                cudaMemcpyAsync(g_faH, g_faO, nq * 4, cudaMemcpyDeviceToHost, g_natS);
                if (tm) cudaEventRecord(ev[3], g_natS);
                if (cudaStreamSynchronize(g_natS) != cudaSuccess) {
                    fprintf(stderr, "spike fa2: sync failed: %s\n",
                        cudaGetErrorString(cudaGetLastError()));
                    for (int i = 0; i < 4; ++i) cudaEventDestroy(ev[i]);
                    return false;
                }
                if (tm) {
                    const auto w1 = std::chrono::steady_clock::now();
                    float ms[3] = { 0,0,0 };
                    for (int i = 0; i < 3; ++i) cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]);
                    for (int i = 0; i < 3; ++i) rep[i] = (double)ms[i];
                    rep[3] = std::chrono::duration<double, std::milli>(w1 - w0).count();
                }
            }
            for (int i = 0; i < 4; ++i) cudaEventDestroy(ev[i]);
            memcpy(ao_out, g_faH, nq * 4);
            return true;
        }

        // Production entry: same kernel and staging as the spike, no timing,
        // no warm-up pass. Returns false on any failure so the caller keeps
        // the CPU path (fail-closed).
        bool fa2_prefill(const float* q, const float* K, const float* V,
            const uint8_t* mk, int T, int n_kv, int Hq, int Hkv, int DH,
            int64_t pos_start, float kqsc, float* ao_out) {
            if (!q || !K || !V || !ao_out || T < 1 || n_kv < 1) return false;
            if (DH != 256 || Hkv < 1 || Hq != Hkv * 12) return false;
            if (!g_natS) return false;
            const size_t nq = (size_t)T * Hq * DH;
            const size_t nk = (size_t)n_kv * Hkv * DH;
            const size_t nm = (size_t)T * n_kv;
            if (!fa_buf(g_faQ, g_faQc, nq) || !fa_buf(g_faK, g_faKc, nk) ||
                !fa_buf(g_faV, g_faVc, nk) || !fa_buf(g_faO, g_faOc, nq) ||
                (mk && !fa_buf(g_faM, g_faMc, nm)) || !fa_host(nq)) return false;
            constexpr int GRP = 12, ST = 8;
            const size_t smem = ((size_t)GRP * DH * 2 + (size_t)ST * DH * 2 + GRP * 2) * 4;
            const dim3 grid((unsigned)Hkv, (unsigned)T), blk(GRP * 32);
            if (cudaMemcpyAsync(g_faQ, q, nq * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(g_faK, K, nk * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(g_faV, V, nk * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            if (mk && cudaMemcpyAsync(g_faM, mk, nm,
                cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            fa2_prefill_kernel<256, GRP, ST, false> << <grid, blk, smem, g_natS >> >
                (g_faQ, g_faK, g_faV, mk ? g_faM : nullptr,
                    n_kv, Hkv, Hq, pos_start, kqsc, g_faO, nullptr, nullptr, 0);
            if (cudaGetLastError() != cudaSuccess) return false;
            if (cudaMemcpyAsync(g_faH, g_faO, nq * 4,
                cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            memcpy(ao_out, g_faH, nq * 4);
            return true;
        }

        // Q8 KV entry. Same kernel, same shared layout, same online softmax;
        // only the staging reads 34-byte blocks. Uploads n_kv*row_bytes instead
        // of n_kv*Hkv*DH*4 -- 3.76x less PCIe at kv_dim 512.
        bool fa2_prefill_q8(const float* q, const uint8_t* K8, const uint8_t* V8,
            int row_bytes, const uint8_t* mk, int T, int n_kv, int Hq, int Hkv,
            int DH, int64_t pos_start, float kqsc, float* ao_out) {
            if (!q || !K8 || !V8 || !ao_out || T < 1 || n_kv < 1) return false;
            if (DH != 256 || Hkv < 1 || Hq != Hkv * 12) return false;
            if (row_bytes != (Hkv * DH / 32) * 34) return false;
            if (!g_natS) return false;
            const size_t nq = (size_t)T * Hq * DH;
            const size_t nk8 = (size_t)n_kv * (size_t)row_bytes;
            const size_t nm = (size_t)T * n_kv;
            if (!fa_buf(g_faQ, g_faQc, nq) || !fa_buf(g_faK8, g_faK8c, nk8) ||
                !fa_buf(g_faV8, g_faV8c, nk8) || !fa_buf(g_faO, g_faOc, nq) ||
                (mk && !fa_buf(g_faM, g_faMc, nm)) || !fa_host(nq)) return false;
            constexpr int GRP = 12, ST = 8;
            const size_t smem = ((size_t)GRP * DH * 2 + (size_t)ST * DH * 2 + GRP * 2) * 4;
            const dim3 grid((unsigned)Hkv, (unsigned)T), blk(GRP * 32);
            if (cudaMemcpyAsync(g_faQ, q, nq * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(g_faK8, K8, nk8, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(g_faV8, V8, nk8, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            if (mk && cudaMemcpyAsync(g_faM, mk, nm,
                cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            fa2_prefill_kernel<256, GRP, ST, true> << <grid, blk, smem, g_natS >> >
                (g_faQ, nullptr, nullptr, mk ? g_faM : nullptr,
                    n_kv, Hkv, Hq, pos_start, kqsc, g_faO, g_faK8, g_faV8, row_bytes);
            if (cudaGetLastError() != cudaSuccess) return false;
            if (cudaMemcpyAsync(g_faH, g_faO, nq * 4,
                cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            memcpy(ao_out, g_faH, nq * 4);
            return true;
        }

        // ---- P9d.3: sparse FA prefill ---------------------------------------
        static uint32_t* g_faC = nullptr;  static size_t g_faCc = 0;
        static uint32_t* g_faCO = nullptr; static size_t g_faCOc = 0;
        bool fa2_sel_reserve(int maxT, int max_sel) {
            if (maxT < 1 || max_sel < 1) return false;
            if (!fa_buf(g_faC, g_faCc, (size_t)maxT * (size_t)max_sel)) return false;
            if (!fa_buf(g_faCO, g_faCOc, (size_t)maxT + 1)) return false;
            return true;
        }
        bool fa2_prefill_sel(const float* q, const uint8_t* K8, const uint8_t* V8,
            int row_bytes, const uint32_t* cells, const uint32_t* coff,
            int T, int n_kv, int Hq, int Hkv, int DH, int64_t pos_start,
            float kqsc, float* ao_out) {
            if (!q || !K8 || !V8 || !cells || !coff || !ao_out) return false;
            if (T < 1 || n_kv < 1) return false;
            if (DH != 256 || Hkv < 1 || Hq != Hkv * 12) return false;
            if (row_bytes != (Hkv * DH / 32) * 34) return false;
            if (!g_natS || !g_faC || !g_faCO) return false;
            const size_t ncell = (size_t)coff[T];
            if (ncell > g_faCc || (size_t)(T + 1) > g_faCOc) return false;
            const size_t nq = (size_t)T * Hq * DH;
            const size_t nk8 = (size_t)n_kv * (size_t)row_bytes;
            if (!fa_buf(g_faQ, g_faQc, nq) || !fa_buf(g_faK8, g_faK8c, nk8) ||
                !fa_buf(g_faV8, g_faV8c, nk8) || !fa_buf(g_faO, g_faOc, nq) ||
                !fa_host(nq)) return false;
            constexpr int GRP = 12, ST = 8;
            const size_t smem = ((size_t)GRP * DH * 2 + (size_t)ST * DH * 2 + GRP * 2) * 4;
            const dim3 grid((unsigned)Hkv, (unsigned)T), blk(GRP * 32);
            if (cudaMemcpyAsync(g_faQ, q, nq * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(g_faK8, K8, nk8, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(g_faV8, V8, nk8, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(g_faC, cells, ncell * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(g_faCO, coff, (size_t)(T + 1) * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            // P9d.3 WITHDRAWN. The kernel no longer takes cells/coff. This entry
            // stays as a fail-closed stub so the declaration and the call sites
            // remain valid; it is never called (the prefill call site was
            // reverted too). Re-enabling requires an isolated spike comparing
            // sparse vs dense ao under compute-sanitizer FIRST.
            (void)cells; (void)coff; (void)kqsc; (void)pos_start;
            (void)Hq; (void)Hkv; (void)DH; (void)n_kv; (void)ao_out;
            (void)q; (void)K8; (void)V8; (void)row_bytes; (void)grid; (void)blk;
            (void)smem; (void)nq; (void)nk8;
            return false;
        }

        // ---- P9d.3: sparse FA prefill kernel -------------------------------
        // SEPARATE from fa2_prefill_kernel deliberately. That kernel serves the
        // spike, the fp32 entry and the Q8 entry; adding a feature to it broke
        // all three. This is a copy with ONE change: the row index comes from a
        // per-query ascending cell list. Q8 only, no mask -- every listed cell
        // is selected and causally valid by construction.
        template<int DH, int GRP, int ST>
        __global__ void fa2_sel_kernel(
            const float* __restrict__ q,
            const uint8_t* __restrict__ K8, const uint8_t* __restrict__ V8,
            int row_bytes, int Hkv, int Hq, float kqsc,
            const uint32_t* __restrict__ cells, const uint32_t* __restrict__ coff,
            float* __restrict__ ao) {
            const int hk = blockIdx.x, t = blockIdx.y;
            const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
            const int h = hk * GRP + warp;
            const uint32_t cb = coff[t];
            const int64_t nv = (int64_t)(coff[t + 1] - cb);
            const int nth = blockDim.x;

            extern __shared__ float sm[];
            float* s_q = sm;
            float* s_O = s_q + GRP * DH;
            float* s_K = s_O + GRP * DH;
            float* s_V = s_K + ST * DH;
            float* s_m = s_V + ST * DH;
            float* s_l = s_m + GRP;

            for (int i = tid; i < GRP * DH; i += nth) {
                const int hh = i / DH, d = i - hh * DH;
                s_q[i] = q[(size_t)t * Hq * DH + (size_t)(hk * GRP + hh) * DH + d];
            }
            for (int i = tid; i < GRP * DH; i += nth) s_O[i] = 0.0f;
            if (tid < GRP) { s_m[tid] = -1e9f; s_l[tid] = 0.0f; }
            __syncthreads();

            const float* qw = s_q + warp * DH;
            float* Ow = s_O + warp * DH;

            for (int64_t s0 = 0; s0 < nv; s0 += ST) {
                const int ns = (int)min((int64_t)ST, nv - s0);
                for (int i = tid; i < ns * DH; i += nth) {
                    const int r = i / DH, d = i - r * DH;
                    const size_t row = (size_t)cells[cb + (uint32_t)s0 + (uint32_t)r];
                    const size_t base = row * (size_t)row_bytes
                        + (size_t)hk * (DH / 32) * 34;
                    const size_t bo = base + (size_t)(d >> 5) * 34;
                    const uint16_t sh = (uint16_t)((uint32_t)K8[bo] | ((uint32_t)K8[bo + 1] << 8));
                    const uint16_t sv = (uint16_t)((uint32_t)V8[bo] | ((uint32_t)V8[bo + 1] << 8));
                    s_K[i] = (float)(int8_t)K8[bo + 2 + (d & 31)] * __half2float(__ushort_as_half(sh));
                    s_V[i] = (float)(int8_t)V8[bo + 2 + (d & 31)] * __half2float(__ushort_as_half(sv));
                }
                __syncthreads();

                float sc[ST];
                for (int i = 0; i < ST; ++i) {
                    if (i >= ns) { sc[i] = -1e9f; continue; }
                    float a = 0.0f;
                    for (int d = lane; d < DH; d += 32) a += qw[d] * s_K[i * DH + d];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        a += __shfl_down_sync(0xffffffffu, a, off);
                    a = __shfl_sync(0xffffffffu, a, 0);
                    sc[i] = a * kqsc;
                }
                {
                    float mb = sc[0];
#pragma unroll
                    for (int i = 1; i < ST; ++i) mb = fmaxf(mb, sc[i]);
                    const float mo = s_m[warp];
                    const float mn = fmaxf(mo, mb);
                    const float scl = expf(mo - mn);
                    float p[ST], ps = 0.0f;
#pragma unroll
                    for (int i = 0; i < ST; ++i) { p[i] = expf(sc[i] - mn); ps += p[i]; }
                    __syncwarp();
                    if (lane == 0) {
                        s_l[warp] = s_l[warp] * scl + ps;
                        s_m[warp] = mn;
                    }
                    // ns, not ST: tail tiles leave s_V[ns*DH..) unwritten.
                    for (int d = lane; d < DH; d += 32) {
                        float o = Ow[d] * scl;
                        for (int i = 0; i < ns; ++i) o += p[i] * s_V[i * DH + d];
                        Ow[d] = o;
                    }
                }
                __syncthreads();
            }
            const float lv = s_l[warp];
            const float inv = (lv != 0.0f) ? 1.0f / lv : 0.0f;
            for (int d = lane; d < DH; d += 32)
                ao[(size_t)t * Hq * DH + (size_t)h * DH + d] = Ow[d] * inv;
        }

        // Gate: dense-with-mask vs sparse-with-list on the SAME cells. Not
        // bit-exact -- tile grouping differs -- so the bound is 1e-4 on values
        // of order 1. Runs at reserve time, pre-pin, with local allocations.
        bool fa2_sel_selftest() {
            constexpr int DH = 256, GRP = 12, ST = 8;
            const int Hkv = 2, Hq = Hkv * GRP, T = 8, NKV = 512;
            const int RB = (Hkv * DH / 32) * 34;      // 544
            const int NSEL = 61;                      // 61 % 8 = 5 -> tail tile
            const float kqsc = 1.0f / 16.0f;
            const size_t nq = (size_t)T * Hq * DH;
            std::vector<float>    q(nq), ad(nq), as(nq);
            std::vector<uint8_t>  k8((size_t)NKV * RB), v8((size_t)NKV * RB);
            std::vector<uint8_t>  mk((size_t)T * NKV, 0);
            std::vector<uint32_t> cells((size_t)T * NSEL), coff((size_t)T + 1);
            uint32_t sd = 12345u;
            auto rnd = [&]() { sd = sd * 1664525u + 1013904223u; return sd; };
            for (auto& x : q) x = (float)(int)(rnd() % 2001u) / 1000.0f - 1.0f;
            for (size_t i = 0; i < k8.size(); ++i) k8[i] = (uint8_t)(rnd() >> 16);
            for (size_t i = 0; i < v8.size(); ++i) v8[i] = (uint8_t)(rnd() >> 16);
            for (int r = 0; r < NKV; ++r)
                for (int b = 0; b < RB / 34; ++b) {
                    const size_t o = (size_t)r * RB + (size_t)b * 34;
                    k8[o] = 0x00; k8[o + 1] = 0x38;   // FP16 0.5
                    v8[o] = 0x00; v8[o + 1] = 0x38;
                }
            for (int t = 0; t < T; ++t) {
                coff[(size_t)t] = (uint32_t)(t * NSEL);
                for (int i = 0; i < NSEL; ++i) {
                    // 7*60 = 420 < 512 -> distinct, no dedupe needed.
                    const uint32_t c = (uint32_t)((i * 7 + t * 3) % NKV);
                    cells[(size_t)t * NSEL + i] = c;
                }
                std::sort(cells.begin() + (size_t)t * NSEL,
                    cells.begin() + (size_t)(t + 1) * NSEL);
                for (int i = 0; i < NSEL; ++i)
                    mk[(size_t)t * NKV + cells[(size_t)t * NSEL + i]] = 1;
            }
            coff[(size_t)T] = (uint32_t)(T * NSEL);

            // pos_start = NKV-1 so the dense arm's causal limit admits every
            // cell; the mask alone decides. The sparse arm ignores pos_start.
            if (!fa2_prefill_q8(q.data(), k8.data(), v8.data(), RB, mk.data(),
                T, NKV, Hq, Hkv, DH, (int64_t)NKV - 1, kqsc, ad.data())) {
                fprintf(stderr, "fa2_sel selftest: dense arm failed\n");
                return false;
            }
            uint32_t* dC = nullptr, * dCO = nullptr;
            bool ok = false;
            do {
                if (cudaMalloc(&dC, cells.size() * 4) != cudaSuccess) break;
                if (cudaMalloc(&dCO, coff.size() * 4) != cudaSuccess) break;
                if (cudaMemcpy(dC, cells.data(), cells.size() * 4,
                    cudaMemcpyHostToDevice) != cudaSuccess) break;
                if (cudaMemcpy(dCO, coff.data(), coff.size() * 4,
                    cudaMemcpyHostToDevice) != cudaSuccess) break;
                const size_t smem = ((size_t)GRP * DH * 2 + (size_t)ST * DH * 2 + GRP * 2) * 4;
                const dim3 grid((unsigned)Hkv, (unsigned)T), blk(GRP * 32);
                fa2_sel_kernel<DH, GRP, ST> << <grid, blk, smem, g_natS >> >
                    (g_faQ, g_faK8, g_faV8, RB, Hkv, Hq, kqsc, dC, dCO, g_faO);
                if (cudaGetLastError() != cudaSuccess) break;
                if (cudaMemcpy(g_faH, g_faO, nq * 4,
                    cudaMemcpyDeviceToHost) != cudaSuccess) break;
                memcpy(as.data(), g_faH, nq * 4);
                ok = true;
            } while (false);
            if (dC) cudaFree(dC);
            if (dCO) cudaFree(dCO);
            if (!ok) {
                fprintf(stderr, "fa2_sel selftest: sparse arm failed: %s\n",
                    cudaGetErrorString(cudaGetLastError()));
                return false;
            }
            double worst = 0.0; size_t at = 0;
            for (size_t i = 0; i < nq; ++i) {
                const double d = fabs((double)ad[i] - (double)as[i]);
                if (d > worst) { worst = d; at = i; }
            }
            fprintf(stderr, "fa2_sel selftest: T=%d n_kv=%d nsel=%d max|diff|=%.3e at %zu %s\n",
                T, NKV, NSEL, worst, at, worst < 1e-4 ? "PASS" : "FAIL");
            return worst < 1e-4;
        }

        // Production sparse entry. Uploads the full KV exactly as the dense Q8
        // entry does, plus the two lists: the win is COMPUTE, not transfer.
        // FAIL-CLOSED: g_faC is only allocated when fa2_sel_selftest() passed,
        // so a failed gate makes this return false and the caller keeps dense.
        bool fa2_prefill_sparse(const float* q, const uint8_t* K8, const uint8_t* V8,
            int row_bytes, const uint32_t* cells, const uint32_t* coff,
            int T, int n_kv, int Hq, int Hkv, int DH, float kqsc, float* ao_out) {
            if (!q || !K8 || !V8 || !cells || !coff || !ao_out) return false;
            if (T < 1 || n_kv < 1) return false;
            if (DH != 256 || Hkv < 1 || Hq != Hkv * 12) return false;
            if (row_bytes != (Hkv * DH / 32) * 34) return false;
            if (!g_natS || !g_faC || !g_faCO) return false;
            const size_t ncell = (size_t)coff[T];
            if (ncell == 0 || ncell > g_faCc || (size_t)(T + 1) > g_faCOc) return false;
            const size_t nq = (size_t)T * Hq * DH;
            const size_t nk8 = (size_t)n_kv * (size_t)row_bytes;
            if (!fa_buf(g_faQ, g_faQc, nq) || !fa_buf(g_faK8, g_faK8c, nk8) ||
                !fa_buf(g_faV8, g_faV8c, nk8) || !fa_buf(g_faO, g_faOc, nq) ||
                !fa_host(nq)) return false;
            constexpr int GRP = 12, ST = 8;
            const size_t smem = ((size_t)GRP * DH * 2 + (size_t)ST * DH * 2 + GRP * 2) * 4;
            const dim3 grid((unsigned)Hkv, (unsigned)T), blk(GRP * 32);
            if (cudaMemcpyAsync(g_faQ, q, nq * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(g_faK8, K8, nk8, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(g_faV8, V8, nk8, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(g_faC, cells, ncell * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(g_faCO, coff, (size_t)(T + 1) * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            fa2_sel_kernel<256, GRP, ST> << <grid, blk, smem, g_natS >> >
                (g_faQ, g_faK8, g_faV8, row_bytes, Hkv, Hq, kqsc, g_faC, g_faCO, g_faO);
            if (cudaGetLastError() != cudaSuccess) return false;
            if (cudaMemcpyAsync(g_faH, g_faO, nq * 4,
                cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            memcpy(ao_out, g_faH, nq * 4);
            return true;
        }

        // ---- P9a: orthonormal FWHT-256 -------------------------------------
        // Port of strata kv_q4.cu:25-69. One warp per row, 8 values per lane in
        // registers, no shared memory. Scale 1/sqrt(256)=1/16 applied ON LOAD,
        // so H is its own inverse. Element i*32+lane: low 5 index bits across
        // lanes (shfl_xor), high 3 across each lane's registers.
        // Dh must be 256 -- our QSA head_dim is exactly that.
        __global__ void fwht256_kernel(const float* __restrict__ src,
            float* __restrict__ dst, int64_t n_rows, float scale) {
            constexpr int W = 32, N = 256, EW = N / W;   // 8
            const int64_t r = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
            if (r >= n_rows) return;
            const float* rs = src + r * N;
            float* rd = dst + r * N;
            const int lane = threadIdx.x;
            float reg[EW];
#pragma unroll
            for (int i = 0; i < EW; ++i) reg[i] = rs[i * W + lane] * scale;
#pragma unroll
            for (int h = 1; h < W; h *= 2) {
#pragma unroll
                for (int j = 0; j < EW; ++j) {
                    const float v = reg[j];
                    const float v2 = __shfl_xor_sync(0xffffffffu, v, h, W);
                    reg[j] = (lane & h) == 0 ? v + v2 : v2 - v;
                }
            }
#pragma unroll
            for (int h = W; h < N; h *= 2) {
                const int step = h / W;
#pragma unroll
                for (int j = 0; j < EW; j += 2 * step) {
#pragma unroll
                    for (int k = 0; k < step; ++k) {
                        const float x = reg[j + k], y = reg[j + k + step];
                        reg[j + k] = x + y;
                        reg[j + k + step] = x - y;
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < EW; ++i) rd[i * W + lane] = reg[i];
        }

        // Host reference: normalized Sylvester-Walsh-Hadamard, H[i][j] =
        // (-1)^popcount(i&j) / 16. Naive O(N^2) -- a TEST, not a path.
        static void fwht256_host(const float* x, float* y) {
            for (int i = 0; i < 256; ++i) {
                double a = 0.0;
                for (int j = 0; j < 256; ++j) {
                    unsigned m = (unsigned)(i & j), p = 0;
                    while (m) { p ^= (m & 1u); m >>= 1; }
                    a += (p ? -(double)x[j] : (double)x[j]);
                }
                y[i] = (float)(a / 16.0);
            }
        }

        // T1 vs exact host reference, T2 self-inverse, T4 dot invariance.
        // T3 (q4_0 blocks bitwise) lands with the K8V4 arm, not here.
        bool fwht256_selftest() {
            const int R = 16;
            std::vector<float> h((size_t)R * 256), ref((size_t)R * 256);
            std::vector<float> back((size_t)R * 256), g((size_t)R * 256);
            uint32_t s = 12345u;
            for (auto& v : h) { s = s * 1664525u + 1013904223u; v = (float)((int)(s >> 8) % 2001 - 1000) * 0.001f; }
            for (int r = 0; r < R; ++r) fwht256_host(h.data() + r * 256, ref.data() + r * 256);
            float* dA = nullptr, * dB = nullptr;
            if (cudaMalloc(&dA, h.size() * 4) != cudaSuccess ||
                cudaMalloc(&dB, h.size() * 4) != cudaSuccess) {
                cudaGetLastError(); if (dA) cudaFree(dA); if (dB) cudaFree(dB); return false;
            }
            bool ok = true;
            cudaMemcpy(dA, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
            if (!fwht256_rows(dA, dB, R)) ok = false;
            cudaMemcpy(g.data(), dB, g.size() * 4, cudaMemcpyDeviceToHost);
            double w1 = 0.0;
            for (size_t i = 0; i < g.size(); ++i) w1 = std::max(w1, (double)fabsf(g[i] - ref[i]));
            if (w1 > 1e-5) { fprintf(stderr, "fwht256: T1 vs host max %.3e FAIL\n", w1); ok = false; }
            if (!fwht256_rows(dB, dA, R)) ok = false;
            cudaMemcpy(back.data(), dA, back.size() * 4, cudaMemcpyDeviceToHost);
            double w2 = 0.0;
            for (size_t i = 0; i < h.size(); ++i) w2 = std::max(w2, (double)fabsf(back[i] - h[i]));
            if (w2 > 1e-5) { fprintf(stderr, "fwht256: T2 self-inverse max %.3e FAIL\n", w2); ok = false; }
            double w4 = 0.0;
            for (int r = 0; r + 1 < R; r += 2) {
                double d0 = 0.0, d1 = 0.0;
                for (int j = 0; j < 256; ++j) {
                    d0 += (double)h[r * 256 + j] * h[(r + 1) * 256 + j];
                    d1 += (double)ref[r * 256 + j] * ref[(r + 1) * 256 + j];
                }
                w4 = std::max(w4, fabs(d0 - d1));
            }
            if (w4 > 1e-4) { fprintf(stderr, "fwht256: T4 dot invariance max %.3e FAIL\n", w4); ok = false; }
            cudaFree(dA); cudaFree(dB);
            fprintf(stderr, "fwht256 selftest: T1 %.3e T2 %.3e T4 %.3e %s\n",
                w1, w2, w4, ok ? "PASS" : "FAIL");
            return ok;
        }

        // rows_per_block 8 -> 256 threads. OUR choice, not read from Strata.
        bool fwht256_rows(const float* src, float* dst, int64_t n_rows) {
            if (!src || !dst || n_rows < 1 || !g_natS) return false;
            const int RPB = 8;
            const dim3 blk(32, RPB);
            const dim3 grd((unsigned)((n_rows + RPB - 1) / RPB));
            fwht256_kernel << <grd, blk, 0, g_natS >> > (src, dst, n_rows, 0.0625f);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            return cudaStreamSynchronize(g_natS) == cudaSuccess;
        }

        // ---- P9b: split-K decode attention ---------------------------------
        // Body COPIED from fa2_prefill_kernel (Q8 dequant, strided d=lane+=32
        // score, shfl_down 16..1, broadcast lane 0, online softmax, ns-bounded
        // V fold). Three changes only: the tile range is this split's, the
        // output is UNNORMALIZED partials, and a merge pass combines them.
        // grid (Hkv, T, nsplit). At T=1 the prefill grid is (2,1)=2 blocks on
        // 48 SMs; nsplit=24 gives 48 blocks, one wave.
        // DEVP (P11-D graph path): n_kv/pos_start/split-count come from
        // g_step (uploaded by the entry, the same pattern the QSA chains
        // use), so a captured graph needs NO per-context scalars. The
        // nsplit FUNCTION argument becomes the fixed slot stride (grid.z =
        // NSFZ); the real split count is g_step.nsplit and blocks past it
        // return without writing partials. Gated bit-exact by
        // fa2_dev_selftest() before the dev path is ever used.
        template<int DH, int GRP, int ST, bool Q8, int NSFZ = 0, bool DEVP = false>
        __global__ void fa2_decode_kernel(
            const float* __restrict__ q, const float* __restrict__ K,
            const float* __restrict__ V, const uint8_t* __restrict__ mk,
            int n_kv, int Hkv, int Hq, int64_t pos_start, float kqsc,
            int nsplit, float* __restrict__ pO, float* __restrict__ pM, float* __restrict__ pL,
            const uint8_t* __restrict__ K8, const uint8_t* __restrict__ V8,
            int row_bytes) {
            const int hk = blockIdx.x, t = blockIdx.y, z = blockIdx.z;
            const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
            const int kv_dim = Hkv * DH;
            const int nkv_g = DEVP ? (int)g_step.n_kv : n_kv;
            const int ns_g = DEVP ? (int)g_step.nsplit : nsplit;
            const int64_t pos_g = DEVP ? g_step.pos_start : pos_start;
            const int stride = DEVP ? NSFZ : nsplit;
            if (DEVP && z >= ns_g) return;
            const int64_t lim = pos_g + t;
            const int64_t nv = min((int64_t)nkv_g, lim + 1);
            const int nth = blockDim.x;
            const int slot = (hk * stride + z) * GRP + warp;

            extern __shared__ float sm[];
            float* s_q = sm;
            float* s_O = s_q + GRP * DH;
            float* s_K = s_O + GRP * DH;
            float* s_V = s_K + ST * DH;
            float* s_m = s_V + ST * DH;
            float* s_l = s_m + GRP;

            // ST-aligned so every tile but the last is full.
            const int64_t per = ((nv + ns_g - 1) / ns_g + ST - 1) / ST * ST;
            const int64_t sb = (int64_t)z * per;
            const int64_t se = min(nv, sb + per);

            for (int i = tid; i < GRP * DH; i += nth) {
                const int hh = i / DH, d = i - hh * DH;
                s_q[i] = q[(size_t)t * Hq * DH + (size_t)(hk * GRP + hh) * DH + d];
            }
            for (int i = tid; i < GRP * DH; i += nth) s_O[i] = 0.0f;
            if (tid < GRP) { s_m[tid] = -1e9f; s_l[tid] = 0.0f; }
            __syncthreads();

            const uint8_t* mrow = mk ? (mk + (size_t)t * nkv_g) : nullptr;
            const float* qw = s_q + warp * DH;
            float* Ow = s_O + warp * DH;

            for (int64_t s0 = sb; s0 < se; s0 += ST) {
                const int ns = (int)min((int64_t)ST, se - s0);
                for (int i = tid; i < ns * DH; i += nth) {
                    const int r = i / DH, d = i - r * DH;
                    if (Q8) {
                        const size_t base = (size_t)(s0 + r) * (size_t)row_bytes
                            + (size_t)hk * (DH / 32) * 34;
                        const size_t bo = base + (size_t)(d >> 5) * 34;
                        const uint16_t sh = (uint16_t)((uint32_t)K8[bo] | ((uint32_t)K8[bo + 1] << 8));
                        const uint16_t sv = (uint16_t)((uint32_t)V8[bo] | ((uint32_t)V8[bo + 1] << 8));
                        s_K[i] = (float)(int8_t)K8[bo + 2 + (d & 31)] * __half2float(__ushort_as_half(sh));
                        s_V[i] = (float)(int8_t)V8[bo + 2 + (d & 31)] * __half2float(__ushort_as_half(sv));
                    }
                    else {
                        const size_t off = (size_t)(s0 + r) * kv_dim + hk * DH + d;
                        s_K[i] = K[off];
                        s_V[i] = V[off];
                    }
                }
                __syncthreads();

                float sc[ST];
                bool any = false;
                for (int i = 0; i < ST; ++i) {
                    if (i >= ns) { sc[i] = -1e9f; continue; }
                    const int64_t s = s0 + i;
                    if (mrow && !mrow[s]) { sc[i] = -1e9f; continue; }
                    float a = 0.0f;
                    for (int d = lane; d < DH; d += 32) a += qw[d] * s_K[i * DH + d];
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        a += __shfl_down_sync(0xffffffffu, a, off);
                    a = __shfl_sync(0xffffffffu, a, 0);
                    sc[i] = a * kqsc;
                    any = true;
                }
                if (any) {
                    float mb = sc[0];
#pragma unroll
                    for (int i = 1; i < ST; ++i) mb = fmaxf(mb, sc[i]);
                    const float mo = s_m[warp];
                    const float mn = fmaxf(mo, mb);
                    const float scl = expf(mo - mn);
                    float p[ST], ps = 0.0f;
#pragma unroll
                    for (int i = 0; i < ST; ++i) { p[i] = expf(sc[i] - mn); ps += p[i]; }
                    __syncwarp();
                    if (lane == 0) {
                        s_l[warp] = s_l[warp] * scl + ps;
                        s_m[warp] = mn;
                    }
                    // ns, NOT ST: 0 * uninitialized shared is NaN (C17).
                    for (int d = lane; d < DH; d += 32) {
                        float o = Ow[d] * scl;
                        for (int i = 0; i < ns; ++i) o += p[i] * s_V[i * DH + d];
                        Ow[d] = o;
                    }
                }
                __syncthreads();
            }
            // UNNORMALIZED: the merge divides once, after combining splits.
            if (lane == 0) { pM[slot] = s_m[warp]; pL[slot] = s_l[warp]; }
            for (int d = lane; d < DH; d += 32) pO[(size_t)slot * DH + d] = Ow[d];
        }

        // Merge in split order. Sentinel -1e9f matches the kernel's init, so an
        // empty split contributes nothing (Strata's m == -FLT_MAX skip).
        // DEVP mirror of the decode kernel: split count from g_step, fixed
        // slot stride NSFZ (the captured grid.z).
        template<int DH, int GRP, int NSFZ = 0, bool DEVP = false>
        __global__ void fa2_merge_kernel(
            const float* __restrict__ pO, const float* __restrict__ pM,
            const float* __restrict__ pL, int nsplit, int Hq, float* __restrict__ ao) {
            const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
            const int hk = h / GRP, hl = h % GRP;
            const int ns_g = DEVP ? (int)g_step.nsplit : nsplit;
            const int stride = DEVP ? NSFZ : nsplit;
            float M = -1e9f;
            for (int z = 0; z < ns_g; ++z)
                M = fmaxf(M, pM[(hk * stride + z) * GRP + hl]);
            float L = 0.0f, acc = 0.0f;
            for (int z = 0; z < ns_g; ++z) {
                const int slot = (hk * stride + z) * GRP + hl;
                const float m = pM[slot];
                if (m == -1e9f) continue;
                const float w = expf(m - M);
                L += pL[slot] * w;
                acc += pO[(size_t)slot * DH + d] * w;
            }
            ao[(size_t)t * Hq * DH + (size_t)h * DH + d] = L > 0.0f ? acc / L : 0.0f;
        }

        // ---- P9c step 1: device-resident KV window --------------------------
        // Layout [(qidx*2 + is_v)][cell][row_bytes]. The KV write uploads ONE
        // row per plane per layer; decode attention reads the device copy and
        // uploads nothing. n_kv <= n_cells only -- beyond it the caller keeps
        // the bulk-upload path (step 2 is demand staging, not this).
        static uint8_t* g_kvDev = nullptr; static size_t g_kvDevc = 0;
        static int g_kvNL = 0, g_kvN = 0, g_kvRB = 0;
        // Contiguous cells mirrored per (qidx, plane). A put at cell == fill
        // advances it; any gap or failed copy stops it, so readiness can never
        // claim a row that was not written. Reset on a fresh context AND on
        // park restore -- scatter rewrites the host vectors and the device
        // copy is then stale.
        static std::vector<int64_t> g_kvFill;
        bool kv_dev_reserve(int n_layers, int n_cells, int row_bytes) {
            if (n_layers < 1 || n_cells < 1 || row_bytes < 1) return false;
            const size_t need = (size_t)n_layers * 2 * (size_t)n_cells * (size_t)row_bytes;
            if (need <= g_kvDevc && n_layers == g_kvNL && n_cells == g_kvN &&
                row_bytes == g_kvRB) return true;
            if (g_kvDev) { cudaFree(g_kvDev); g_kvDev = nullptr; g_kvDevc = 0; }
            if (cudaMalloc(&g_kvDev, need) != cudaSuccess) {
                cudaGetLastError(); g_kvNL = g_kvN = g_kvRB = 0; return false;
            }
            cudaMemset(g_kvDev, 0, need);
            g_kvDevc = need; g_kvNL = n_layers; g_kvN = n_cells; g_kvRB = row_bytes;
            g_kvFill.assign((size_t)n_layers * 2, 0);
            return true;
        }
        void kv_dev_reset() { std::fill(g_kvFill.begin(), g_kvFill.end(), 0); }
        // True only when EVERY (qidx, plane) holds cells [0, n_kv) and the
        // window is large enough. Fail-closed: the caller keeps the bulk path.
        // Per-LAYER readiness. Attention for layer L runs BEFORE layers L+1..
        // write this token's row, so an all-layers check is false for every L
        // but the last -- it silently limited the window to 1 of 12 layers.
        // P11-D D10b note: qsa_kv_row_dev's fill advance is intentionally
        // capture-aware; the row nodes precede every reader in stream order.
        bool kv_dev_ready(int qidx, int n_kv) {
            if (!g_kvDev || n_kv < 1 || n_kv > g_kvN) { FNX_REJ("kv_ready q=%d n=%d: dev=%d capN=%d", qidx, n_kv, (int)(g_kvDev != nullptr), g_kvN); return false; }
            if (qidx < 0 || qidx >= g_kvNL) { FNX_REJ("kv_ready q=%d out of %d", qidx, g_kvNL); return false; }
            if (g_kvFill.size() != (size_t)g_kvNL * 2) return false;
            // P11-D D10b: during the step walk the CURRENT token's row node
            // is recorded before every reader in this same graph, so at replay
            // the window IS filled - but a recorded node has not run, so the
            // host fill can never show that last row here. Require n-1 while
            // capturing; strict everywhere else. (Strata: readiness during a
            // graph comes from graph order, never from host state.)
            const int need = g_step_cap ? n_kv - 1 : n_kv;
            const bool okK = g_kvFill[(size_t)qidx * 2] >= need;
            const bool okV = g_kvFill[(size_t)qidx * 2 + 1] >= need;
            if (!okK || !okV) FNX_REJ("kv_ready q=%d n=%d fillK=%d fillV=%d", qidx, n_kv,
                (int)g_kvFill[(size_t)qidx * 2], (int)g_kvFill[(size_t)qidx * 2 + 1]);
            return okK && okV;
        }
        // nullptr when the geometry was not reserved, or the cell is outside
        // the window. FAIL-CLOSED: the caller must not read a missing row.
        uint8_t* kv_dev_ptr(int qidx, bool is_v, int cell) {
            if (!g_kvDev || qidx < 0 || qidx >= g_kvNL) return nullptr;
            if (cell < 0 || cell >= g_kvN) return nullptr;
            return g_kvDev + (((size_t)qidx * 2 + (is_v ? 1 : 0)) * (size_t)g_kvN
                + (size_t)cell) * (size_t)g_kvRB;
        }
        int kv_dev_cells() { return g_kvN; }
        bool kv_dev_put(int qidx, bool is_v, int cell, const uint8_t* row) {
            uint8_t* d = kv_dev_ptr(qidx, is_v, cell);
            if (!d || !row || !g_natS) return false;
            if (cudaMemcpyAsync(d, row, (size_t)g_kvRB,
                cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            const size_t fi = (size_t)qidx * 2 + (is_v ? 1 : 0);
            if (fi < g_kvFill.size() && g_kvFill[fi] == cell) g_kvFill[fi] = cell + 1;
            return true;
        }
        // P11-D D5a: quantize the head-chain row on-device, write the device
        // KV window row and mirror the bytes to the host pool. H2D-free KV
        // append; window bookkeeping matches kv_dev_put exactly. Self-gated
        // once by qsa_kv_selftest (byte-exact vs the host pipeline).
        // P11-E: host pool-row mirror bases remembered by qsa_kv_row_dev
        // (row = base + pos*rb) so the service loop can fetch window rows
        // back after a replay without any caller wiring.
        static std::vector<uint8_t*> g_kvHPK, g_kvHPV;
        static std::vector<size_t> g_kvHPRB;
        // P11-E: copy the quantized K/V bytes (rb each, contiguous in bytes)
        // into the window planes at the cell named by g_step.pos_start.
        __global__ void fnx_kv_place_row_kernel(const uint8_t* __restrict__ bytes,
            uint8_t* __restrict__ planeK, uint8_t* __restrict__ planeV,
            int ncells, int rb) {
            const long long cell = g_step.pos_start;
            if (cell < 0 || cell >= ncells) return;
            const int which = blockIdx.y;   // 0 = K plane, 1 = V plane
            const uint8_t* src = bytes + (size_t)which * (size_t)rb;
            uint8_t* dst = (which ? planeV : planeK) + (size_t)cell * (size_t)rb;
            for (int i = threadIdx.x; i < rb; i += blockDim.x) dst[i] = src[i];
        }
        bool qsa_kv_row_dev(int qidx, int cell, const float* dka, const float* dva,
            int Hkv, int Dh, uint8_t* h_poolK, uint8_t* h_poolV) {
            if (g_kvq_ok < 0) g_kvq_ok = qsa_kv_selftest() ? 1 : 0;
            if (!g_kvq_ok) return false;
            if (!g_gd.ok || !g_natS || !dka || !dva || !h_poolK || !h_poolV) return false;
            if (Hkv < 1 || Dh != 256) return false;          // Q8 rows assume 256
            const size_t nf = (size_t)Hkv * Dh;
            const size_t rb = (nf / 32) * 34;
            // d_rot = okvr holds 4*256 floats, d_byt = okvb 2176 bytes:
            // both cap Hkv at 4. Model uses 2.
            if (Hkv > 4 || rb * 2 > (size_t)544 * 4) return false;
            // P11-E: plane bases only; the row's CELL is read from g_step by
            // fnx_kv_place_row_kernel (a memcpy destination would freeze it).
            uint8_t* dKw = kv_dev_ptr(qidx, false, 0);
            uint8_t* dVw = kv_dev_ptr(qidx, true, 0);
            if (!dKw || !dVw) { FNX_REJ("kv_row_dev rej: window q=%d cell=%d qidx range=%d n=%d", qidx, cell, g_kvNL, g_kvN); return false; }                  // window not resident
            // P11-E: remember the host pool-row bases so qsa_token_stage
            // can mirror post-replay rows without caller wiring.
            if (h_poolK && h_poolV) {
                if (g_kvHPK.size() < (size_t)g_kvNL) {
                    g_kvHPK.assign((size_t)g_kvNL, nullptr);
                    g_kvHPV.assign((size_t)g_kvNL, nullptr);
                    g_kvHPRB.assign((size_t)g_kvNL, 0);
                }
                g_kvHPK[(size_t)qidx] = h_poolK - (size_t)cell * (size_t)rb;
                g_kvHPV[(size_t)qidx] = h_poolV - (size_t)cell * (size_t)rb;
                g_kvHPRB[(size_t)qidx] = (size_t)rb;
            }
            float* d_rot = g_gd.scr + g_gd.okvr;
            uint8_t* d_byt = (uint8_t*)(g_gd.scr + g_gd.okvb);
            fnx_fwht256_scalar_kernel<<<Hkv, 1, 0, g_natS>>>(dva, d_rot, Hkv);
            fnx_q8_quant_kernel<<<(int)((nf / 32 + 63) / 64), 64, 0, g_natS>>>(dka, d_byt, (int)(nf / 32));
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            fnx_q8_quant_kernel<<<(int)((nf / 32 + 63) / 64), 64, 0, g_natS>>>(d_rot, d_byt + rb, (int)(nf / 32));
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            {
                StepParams sp; sp.pos_start = cell;
                sp.n_vis = sp.n_kv = sp.nsplit = sp.pad = 0;
                if (!step_upload(sp)) {
                    FNX_REJ("kv_row_dev: step_upload failed"); return false;
                }
            }
            if (cell >= g_kvN) { FNX_REJ("kv_row_dev: cell %d >= window %d", cell, g_kvN); return false; }
            fnx_kv_place_row_kernel<<<dim3(1, 2), 128, 0, g_natS>>>(
                d_byt, dKw, dVw, g_kvN, rb);
            if (cudaGetLastError() != cudaSuccess) {
                FNX_REJ("kv_row_dev place failed: %s", cudaGetErrorName(cudaGetLastError()));
                cudaGetLastError(); return false;
            }
            // Host pool-row mirror stays eager-only; after a graph replay
            // the service loop copies the rows back (host code, no nodes).
            if (!g_step_cap &&
                (cudaMemcpyAsync(h_poolK, d_byt, rb, cudaMemcpyDeviceToHost, g_natS) != cudaSuccess ||
                 cudaMemcpyAsync(h_poolV, d_byt + rb, rb, cudaMemcpyDeviceToHost, g_natS) != cudaSuccess)) {
                FNX_REJ("kv_row_dev pool mirror failed: %s", cudaGetErrorName(cudaGetLastError())); return false;
            }
            // The caller may read the host pool rows right after (dense-exact
            // attention). The head-chain tail-sync ended before this call, so
            // make these bytes visible now. D5c (graph) removes the need.
            // D10b: during the step walk the D2H above is a RECORDED node -
            // syncing would invalidate the capture (it did: the walk died at
            // the L3 window gate because fill never advanced). The graph's
            // stream order runs the row nodes before any reader, so advance
            // the bookkeeping without the sync.
            if (!g_step_cap && cudaStreamSynchronize(g_natS) != cudaSuccess) { FNX_REJ("kv_row_dev sync failed: %s", cudaGetErrorName(cudaGetLastError())); return false; }
            const size_t fk = (size_t)qidx * 2 + 0;
            if (fk < g_kvFill.size() && g_kvFill[fk] == cell) g_kvFill[fk] = cell + 1;
            const size_t fv = fk + 1;
            if (fv < g_kvFill.size() && g_kvFill[fv] == cell) g_kvFill[fv] = cell + 1;
            static bool first = true;
            if (first) { first = false; fprintf(stderr, "  kvq dev: device row quant active\n"); }
            return true;
        }
        void kv_dev_free() {
            if (g_kvDev) { cudaFree(g_kvDev); g_kvDev = nullptr; g_kvDevc = 0; }
            g_kvNL = g_kvN = g_kvRB = 0;
        }
        // ---- P11-D D10a-1: device-resident indexer pool ---------------------
        // Strata keeps the indexer pool device-side (L.pooled in layer.hpp;
        // native_qsa_score reads it in-place). We mirror it: the host builder
        // (forward.cpp:4348-4370) stays the byte authority and feeds the ring
        // slots; the scoring arm reads device pool rows directly, so the
        // per-call H2D of n_vis x 512 B (0.52 MB/layer/token at the window
        // cap, x12 layers) disappears. Fail-closed everywhere: no mirror or
        // a short fill -> the old host-pool arm runs unchanged.
        // Layout per QSA layer: ring(KP*ID) | gamma(ID) | cs(2*half) | pool(rows*ID)
        #define QPL_ID 128
        #define QPL_KP 4
        #define QPL_HALF 64
        #define QPL_IH 4        // hp.idx_heads
        static float* g_qplDev = nullptr;
        // P11-D: pinned staging for the per-layer cs tables (cs_pool +
        // cs_tok). Graph-captured H2D copies must read from pinned memory;
        // allocated here so the chain never cudaHostAllocs mid-decode.
        // (P11-E) pinned rope-table staging lives in g_qplCsPin below.

        static int g_qplNL = 0, g_qplRows = 0;
        static std::vector<int> g_qplFill;   // completed pool rows per layer; -1 = poisoned
        static bool g_qplSelfOk = false;
        static bool g_qsMaskOk = false;   // P11-D D10b device-mask gate
        // Per-layer device layout (order is FROZEN; offset math appears in
        // qsa_pool_ptr, qsa_idx_append_dev, qsa_idx_dev_chain):
        //   ring(KP*ID) | gamma_k(ID) | cs_pool(2*QPL_HALF) | pool(rows*ID)
        // D10a-2 indexer chain block (appended):
        //   iqr(IH*ID) | ikr(ID) | iqz(VW_MAXT*IH*ID) | gamma_q(ID) | cs_tok(2*QPL_HALF)
        // P11-H: iqz is VW_MAXT rows (row r at iqz + r*IH*ID) so the window
        // scorer can read all T q-rows after the per-row chain launches.
        static size_t qplStride() {
            return (size_t)QPL_KP * QPL_ID + QPL_ID + 2 * QPL_HALF
                + (size_t)g_qplRows * QPL_ID
                + (size_t)QPL_IH * QPL_ID + QPL_ID
                + (size_t)VW_MAXT * QPL_IH * QPL_ID + QPL_ID + 2 * QPL_HALF;
        }
        static float* qplIqr(int qi) {
            return g_qplDev + (size_t)qi * qplStride()
                + (size_t)g_qplRows * QPL_ID
                + ((size_t)QPL_KP + 1) * QPL_ID + 2 * QPL_HALF;
        }
        static float* qplBase(int qi) { return g_qplDev + (size_t)qi * qplStride(); }
        // True when rows [0, n) of layer qi are device-resident.
        bool qsa_pool_ready(int qi, int64_t n) {
            if (!g_qplSelfOk || !g_qplDev || qi < 0 || qi >= g_qplNL) return false;
            if (n < 0 || n > g_qplRows) return false;
            return g_qplFill[qi] >= (int)n;
        }
        void qsa_pool_reset() {
            for (auto& f : g_qplFill) f = 0;
        }
        // Block-close kernel: exact host order. Sequential KP sum + *inv_kp,
        // then the AVX2 sq_sum order re-emitted in scalar fmaf lanes (same
        // pattern as fnx_qsa_split_norm_kernel, which is bit-exact-gated):
        // two 8-lane accumulators, lane fold t[j]=s[j]+s[j+4], sum ((t0+t1)+(t2+t3)).
        // FastMath is ON in this TU: only the _rn div/sqrt match the host.
        __global__ void fnx_qsa_pool_close_kernel(const float* __restrict__ ring,
            const float* __restrict__ gamma, float* __restrict__ out,
            float inv_kp, float eps) {
            __shared__ float val[QPL_ID + 1];
            const int i = threadIdx.x;
            float a = ring[i];
            #pragma unroll
            for (int u = 1; u < QPL_KP; ++u) a += ring[(size_t)u * QPL_ID + i];
            val[i] = a * inv_kp;
            __syncthreads();
            if (threadIdx.x == 0) {
                float a0[8], a1[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) { a0[j] = 0.f; a1[j] = 0.f; }
                #pragma unroll
                for (int ii = 0; ii < QPL_ID; ii += 16) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) a0[j] = fmaf(val[ii + j], val[ii + j], a0[j]);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) a1[j] = fmaf(val[ii + 8 + j], val[ii + 8 + j], a1[j]);
                }
                float s[8], t[4];
                #pragma unroll
                for (int j = 0; j < 8; ++j) s[j] = a0[j] + a1[j];
                #pragma unroll
                for (int j = 0; j < 4; ++j) t[j] = s[j] + s[j + 4];
                const float acc = (t[0] + t[1]) + (t[2] + t[3]);
                val[QPL_ID] = __fdiv_rn(1.0f,
                    __fsqrt_rn(__fdiv_rn(acc, (float)QPL_ID) + eps));
            }
            __syncthreads();
            const float sc = val[QPL_ID];
            out[i] = (val[i] * sc) * gamma[i];
        }
        // Pool-only rope apply: __fmul_rn/__fsub_rn forbid FMA contraction so
        // the two products round exactly like the host's unfused float
        // expressions (forward.cpp lambda: a*c - z*s, a*s + z*c). The shared
        // fnx_rope_apply_kernel may contract; fine for the head chain (its
        // baseline is device-native), not for a host-authority mirror.
        __global__ void fnx_qsa_pool_rope_apply_kernel(float* __restrict__ x,
            const float* __restrict__ cs, int half, int gj) {
            const int i = threadIdx.x;
            if (i >= half) return;
            const float c = cs[i], s = cs[half + i];
            const int ia = gj ? 2 * i : i;
            const int ib = gj ? 2 * i + 1 : i + half;
            const float a = x[ia], b = x[ib];
            x[ia] = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s));
            x[ib] = __fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c));
        }
        // Pool rows are f16-rounded AFTER rope when idx_f16 is on (host:
        // dst[i] = f16 ? f16_round(pnorm[i]) : pnorm[i]). __float2half_rn is
        // RNE; bit-equality vs the host bit-trick is proven in the q8 path.
        __global__ void fnx_qsa_f16_row_kernel(float* __restrict__ row, int n) {
            const int i = threadIdx.x;
            if (i >= n) return;
            row[i] = __half2float(__float2half_rn(row[i]));
        }
        // Fill-position contract shared by the D10a-1 appender and the
        // D10a-2 chain: positions must arrive in order per layer.
        // Returns false (and rewinds or poisons) on any discontinuity.
        static bool qpl_fill_check(int qi, long long pos) {
            if (g_qplFill[qi] == (int)(pos / QPL_KP)) return true;
            // New context: positions restarted below the mirror's fill.
            // Rewind the counter; rows are overwritten from row 0 up.
            if (g_qplFill[qi] >= 0 && pos / QPL_KP < g_qplFill[qi]) {
                g_qplFill[qi] = 0;
            } else {
                g_qplFill[qi] = -1;
                fprintf(stderr, "  qsa pool dev: layer %d fill gap at pos %lld, mirror off\n",
                    qi, pos);
                }
            return false;
        }
        // ---- P11-D D10a-2: the whole indexer chain on-device --------------
        // Copies the HOST builder (forward.cpp indexer block) bit-for-bit:
        //   ring[j] = f16round(ikr)                    (host: same round)
        //   block close: ((k0+k1)+k2)+k3, *inv_kp, rms(gamma_k), rope(b*KP),
        //                optional f16                  (existing close kernel)
        //   iqz[h] = rope_at(pos)(rms(gamma_q, iqr[h]))  NO f16 round
        // The projections themselves run through native_gemv_group_dev - the
        // identical kernel the QSA head chain already uses (bit-exactness
        // gated there), so `d_x` must be the device image of cur that the
        // head chain validated. d_x == NULL skips the GEMV (selftest).
        __global__ void fnx_qsa_ikr_ring_kernel(const float* __restrict__ ikr,
            float* __restrict__ slot, int f16) {
            const int i = threadIdx.x;
            const float v = ikr[i];
            slot[i] = f16 ? __half2float(__float2half_rn(v)) : v;
        }
        // rms_norm_w replica over RAW rows (no inv_kp scale): the reduce is
        // the same fmaf-lane order the pool close kernel proved bit-exact.
        __global__ void fnx_qsa_iqz_norm_kernel(const float* __restrict__ in,
            const float* __restrict__ gamma, float* __restrict__ out, float eps) {
            __shared__ float val[QPL_ID + 1];
            const float* src = in + (size_t)blockIdx.x * QPL_ID;
            float* dst = out + (size_t)blockIdx.x * QPL_ID;
            const int i = threadIdx.x;
            val[i] = src[i];
            __syncthreads();
            if (threadIdx.x == 0) {
                float a0[8], a1[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) { a0[j] = 0.f; a1[j] = 0.f; }
                #pragma unroll
                for (int ii = 0; ii < QPL_ID; ii += 16) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) a0[j] = fmaf(val[ii + j], val[ii + j], a0[j]);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) a1[j] = fmaf(val[ii + 8 + j], val[ii + 8 + j], a1[j]);
                }
                float s[8], t[4];
                #pragma unroll
                for (int j = 0; j < 8; ++j) s[j] = a0[j] + a1[j];
                #pragma unroll
                for (int j = 0; j < 4; ++j) t[j] = s[j] + s[j + 4];
                const float acc = (t[0] + t[1]) + (t[2] + t[3]);
                val[QPL_ID] = __fdiv_rn(1.0f,
                    __fsqrt_rn(__fdiv_rn(acc, (float)QPL_ID) + eps));
            }
            __syncthreads();
            const float sc = val[QPL_ID];
            dst[i] = (val[i] * sc) * gamma[i];
        }
        // ---- P11-E: g_step-driven chain stages (graph-safe) ----------------
        // A captured node FREEZEs its arguments; the chain's per-token j/b
        // must therefore be data, not args (Strata: "everything that varies
        // per window is read from DEVICE memory so the kernels can be
        // captured"). The chain uploads pos via ST_IDX before launching.
        __global__ void fnx_qsa_ikr_ring_dev_kernel(const float* __restrict__ ikr,
            float* __restrict__ ring, int f16, int rowoff) {
            // P11-H: rowoff is the WINDOW ROW baked into the captured node
            // (graph shape is fixed per row); pos itself stays in device
            // memory so one capture serves every replay position.
            const long long j = (g_step.pos_start + rowoff) % QPL_KP;
            float* slot = ring + (size_t)j * QPL_ID;
            const int i = threadIdx.x;
            const float v = ikr[i];
            slot[i] = f16 ? __half2float(__float2half_rn(v)) : v;
        }
        // Launched for EVERY token; the in-kernel guard replaces the host
        // j==KP-1 branch that would otherwise bake graph shape per token.
        __global__ void fnx_qsa_pool_close_dev_kernel(const float* __restrict__ ring,
            const float* __restrict__ gamma, float* __restrict__ pool,
            float inv_kp, float eps, int rowoff) {
            const long long pos = g_step.pos_start + rowoff;
            if (pos % QPL_KP != QPL_KP - 1) return;
            const int i = threadIdx.x;
            // FIXED 12-24: the ring is a KP-slot CIRCULAR buffer (the ring
            // kernel writes slot pos%KP); at a block close all KP slots hold
            // THIS block. The old base (pos/KP*KP)*QPL_ID walked linearly
            // past the 4 slots for every b>=1 - reading the gamma/pool
            // regions as if they were ring rows (selftest: pool b=1 wrong,
            // b=0 only passed because the offset was 0 there).
            const float* r0 = ring;
            float* out = pool + (size_t)(pos / QPL_KP) * QPL_ID;
            float a = r0[i];
            #pragma unroll
            for (int u = 1; u < QPL_KP; ++u) a += r0[(size_t)u * QPL_ID + i];
            float val[1];
            val[0] = a * inv_kp;
            // RMS over the pooled row needs the whole row; compute the shared
            // scalar exactly like fnx_qsa_pool_close_kernel (block-wide).
            __shared__ float sval[QPL_ID + 1];
            sval[i] = val[0];
            __syncthreads();
            if (i == 0) {
                float a0[8], a1[8];
                #pragma unroll
                for (int j2 = 0; j2 < 8; ++j2) { a0[j2] = 0.f; a1[j2] = 0.f; }
                #pragma unroll
                for (int ii = 0; ii < QPL_ID; ii += 16) {
                    #pragma unroll
                    for (int j2 = 0; j2 < 8; ++j2) a0[j2] = fmaf(sval[ii + j2], sval[ii + j2], a0[j2]);
                    #pragma unroll
                    for (int j2 = 0; j2 < 8; ++j2) a1[j2] = fmaf(sval[ii + 8 + j2], sval[ii + 8 + j2], a1[j2]);
                }
                float s[8], t[4];
                #pragma unroll
                for (int j2 = 0; j2 < 8; ++j2) s[j2] = a0[j2] + a1[j2];
                #pragma unroll
                for (int j2 = 0; j2 < 4; ++j2) t[j2] = s[j2] + s[j2 + 4];
                const float acc = (t[0] + t[1]) + (t[2] + t[3]);
                sval[QPL_ID] = __fdiv_rn(1.0f,
                    __fsqrt_rn(__fdiv_rn(acc, (float)QPL_ID) + eps));
            }
            __syncthreads();
            const float sc = sval[QPL_ID];
            out[i] = (val[0] * sc) * gamma[i];
        }
        __global__ void fnx_qsa_pool_rope_dev_kernel(float* __restrict__ pool,
            const float* __restrict__ cs, int half, int gj, int rowoff) {
            const long long pos = g_step.pos_start + rowoff;
            if (pos % QPL_KP != QPL_KP - 1) return;
            float* x = pool + (size_t)(pos / QPL_KP) * QPL_ID;
            const int i = threadIdx.x;
            if (i >= half) return;
            const float c = cs[i], s = cs[half + i];
            const int ia = gj ? 2 * i : i;
            const int ib = gj ? 2 * i + 1 : i + half;
            const float a = x[ia], b = x[ib];
            x[ia] = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s));
            x[ib] = __fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c));
        }
        __global__ void fnx_qsa_f16_row_dev_kernel(float* __restrict__ pool, int n,
            int rowoff) {
            const long long pos = g_step.pos_start + rowoff;
            if (pos % QPL_KP != QPL_KP - 1) return;
            const int i = threadIdx.x;
            if (i >= n) return;
            float* row = pool + (size_t)(pos / QPL_KP) * QPL_ID;
            row[i] = __half2float(__float2half_rn(row[i]));
        }
        // row-count version of fnx_qsa_pool_rope_apply_kernel (same
        // __f*_rn-only arithmetic, PARTIAL rotary, gptj layout flag).
        __global__ void fnx_qsa_rope_rows_kernel(float* __restrict__ x,
            const float* __restrict__ cs, int half, int gj) {
            const int i = threadIdx.x;
            if (i >= half) return;
            float* xr = x + (size_t)blockIdx.x * QPL_ID;
            const float c = cs[i], s = cs[half + i];
            const int ia = gj ? 2 * i : i;
            const int ib = gj ? 2 * i + 1 : i + half;
            const float a = xr[ia], b = xr[ib];
            xr[ia] = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s));
            xr[ib] = __fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c));
        }
        // hostRing/hostPool keep the HOST indexer mirrors current (the
        // ctx->idx_raw / ctx->idx_pooled arrays). A continuation prefill
        // at j != 0 reads the host ring, and the fallback scorer arm
        // reads the host pool - after the chain ran those copies must
        // still hold this token's bytes. Stream-ordered, async, never
        // synced here (the pick call syncs later).
        // P11-E pinned cs staging (Strata stage_inputs): the host writes the
        // rope tables with NO CUDA call; every replay's in-graph copy node
        // re-reads the pinned bytes. Slot 0 = token pos, slot 1 = b*KP.
        static float* g_qplCsPin = nullptr;
        static const int QPL_CS_TOK = 0, QPL_CS_POOL = 2 * QPL_HALF;
        static std::vector<std::pair<const float*, const float*>> g_qplGam;
        // P11-E: per-layer rope constants (for per-token cs re-staging).
        static std::vector<double> g_qplRb;
        static std::vector<int> g_qplNr;
        static void qpl_cs_pin(float* dst, long long pos, double rope_base, int nr) {
            const int half = nr / 2;
            for (int i = 0; i < half; ++i) {
                const double f = 1.0 / pow(rope_base, (double)(2 * i) / (double)nr);
                const double th = (double)pos * f;
                dst[i] = (float)cos(th);
                dst[half + i] = (float)sin(th);
            }
        }
        bool qsa_idx_dev_chain(int qi, const int* slots, const int* kinds,
            const int64_t* rows, const int64_t* cols, const float* d_x,
            const float* gamma_q, const float* gamma_k, float eps, int f16,
            double rope_base, int nr, int gj, long long pos,
            float* hostRing, float* hostPool, int rowoff) {
            // NOTE: no g_qplSelfOk here on purpose - that flag is set only
            // after this gate's selftests return, so the chain gate itself
            // could never call the chain. The mirror + stream guards below
            // are the real runtime condition.
            if (!g_qplDev || !g_natS || qi < 0 || qi >= g_qplNL) {
                fprintf(stderr, "  qsa idx dev: chain reject: state dev=%d natS=%d nlay=%d\n",
                    (int)(g_qplDev != nullptr), (int)g_natS, g_qplNL);
                return false;
            }
            if (nr < 2 || (nr & 1) || nr > QPL_ID) {
                fprintf(stderr, "  qsa idx dev: chain reject: nr=%d\n", nr);
                return false;
            }
            // P11-E: the service loop re-stages the pinned cs tables every
            // token; it needs the rope constants this layer was built with.
            if (g_qplRb.size() < (size_t)g_qplNL) {
                g_qplRb.assign((size_t)g_qplNL, 0.0);
                g_qplNr.assign((size_t)g_qplNL, 0);
            }
            g_qplRb[(size_t)qi] = rope_base;
            g_qplNr[(size_t)qi] = nr;
            const long long pos_eff = pos + rowoff;
            if (pos < 0 || pos_eff / QPL_KP >= g_qplRows) {
                fprintf(stderr, "  qsa idx dev: chain reject: pos=%lld rows=%d\n", pos_eff, (int)g_qplRows);
                return false;
            }
            if (hostRing) {
                if (!qpl_fill_check(qi, pos_eff)) {
                    fprintf(stderr, "  qsa idx dev: chain rejected at pos %lld (fill)\n", pos);
                    return false;
                }
            }
            else if (g_qplFill[qi] < 0) {
                fprintf(stderr, "  qsa idx dev: chain rejected at pos %lld (fill poisoned)\n", pos_eff);
                return false;
            }
            else if ((int)(pos_eff / QPL_KP) > g_qplFill[qi]) {
                // P11-H (device-only, no host mirror): rows must arrive in
                // order like the mirror contract, but a replay of an already
                // filled block (pos/KP < fill) is allowed: it rewrites the
                // same ring slot / pool row with deterministic values.
                fprintf(stderr, "  qsa idx dev: chain rejected at pos %lld (fill gap, fill=%d)\n",
                    pos_eff, g_qplFill[qi]);
                return false;
            }
            const int half = nr / 2;
            float* rb = g_qplDev + (size_t)qi * qplStride();
            float* csRow = g_qplCsPin + (size_t)rowoff * (4 * QPL_HALF);
            float* dGammaK = rb + (size_t)QPL_KP * QPL_ID;
            float* dCsPool = dGammaK + QPL_ID;
            float* dPool = dCsPool + 2 * QPL_HALF;
            float* dIqr = dPool + (size_t)g_qplRows * QPL_ID;
            float* dIkr = dIqr + (size_t)QPL_IH * QPL_ID;
            float* dIqz = dIkr + QPL_ID + (size_t)rowoff * QPL_IH * QPL_ID;
            float* dGammaQ = dIkr + QPL_ID + (size_t)VW_MAXT * QPL_IH * QPL_ID;
            float* dCsTok = dGammaQ + QPL_ID;
            if (d_x) {
                if (!slots || !kinds || !rows || !cols) return false;
                float* const dYs[2] = { dIqr, dIkr };
                if (!native_gemv_group_dev(2, slots, kinds, rows, cols, d_x, dYs))
                    return false;
            }
            if (!gamma_q || !gamma_k) return false;
            if (!g_qplCsPin || g_qplGam.size() < (size_t)g_qplNL) {
                FNX_REJ("idx chain: staging not reserved (cs=%d nlay=%zu)",
                    (int)(g_qplCsPin != nullptr), g_qplGam.size());
                return false;
            }
            // P11-E: the dev stages read pos from DEVICE memory - captured
            // nodes freeze arguments, replay must see THIS token's pos.
            {
                StepParams sp; sp.pos_start = pos;
                sp.n_vis = sp.n_kv = sp.nsplit = sp.pad = 0;
                if (!step_upload(sp, ST_IDX)) {
                    FNX_REJ("idx chain: step_upload failed"); return false;
                }
            }
            // gamma_q/k are model weights: uploaded ONCE per layer (the
            // eager token before any capture arms it). A different pointer
            // mid-run under capture is refused, never re-uploaded.
            if (g_qplGam[(size_t)qi].first != gamma_q ||
                g_qplGam[(size_t)qi].second != gamma_k) {
                if (g_step_cap) {
                    FNX_REJ("idx chain: gamma not pre-armed (qi=%d)", qi);
                    return false;
                }
                if (cudaMemcpyAsync(dGammaK, gamma_k, (size_t)QPL_ID * 4,
                    cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                    cudaMemcpyAsync(dGammaQ, gamma_q, (size_t)QPL_ID * 4,
                    cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                    cudaGetLastError(); return false;
                }
                g_qplGam[(size_t)qi] = { gamma_q, gamma_k };
            }
            const long long j = pos_eff % QPL_KP, b = pos_eff / QPL_KP;
            fnx_qsa_ikr_ring_dev_kernel<<<1, QPL_ID, 0, g_natS>>>(dIkr, rb, f16, rowoff);
            if (cudaGetLastError() != cudaSuccess) {
                fprintf(stderr, "  qsa idx dev: chain reject: ikr_ring launch\n");
                cudaGetLastError(); return false;
            }
            if (!g_step_cap && hostRing &&
                cudaMemcpyAsync(hostRing + (size_t)j * QPL_ID,
                    rb + (size_t)j * QPL_ID, (size_t)QPL_ID * 4,
                    cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            // q side: rms(gamma_q) + rope at the TOKEN position, no f16.
            // cs tables travel through PINNED memory: host-authority
            // (double pow/cos), and the in-graph copy node re-reads the
            // buffer every replay (Strata's copy_from_mapped pattern).
            qpl_cs_pin(csRow + QPL_CS_TOK, pos_eff, rope_base, nr);
            if (cudaMemcpyAsync(dCsTok, csRow + QPL_CS_TOK,
                (size_t)(2 * half) * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            fnx_qsa_iqz_norm_kernel << <QPL_IH, QPL_ID, 0, g_natS >> > (
                dIqr, dGammaQ, dIqz, eps);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            fnx_qsa_rope_rows_kernel << <QPL_IH, QPL_HALF, 0, g_natS >> > (
                dIqz, dCsTok, half, gj);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            // pool close at the block boundary, host-authority cs at b*KP.
            // Launched for EVERY token; the in-kernel g_step guard decides
            // (host branches would bake the graph shape per token).
            qpl_cs_pin(csRow + QPL_CS_POOL, (b * QPL_KP), rope_base, nr);
            fnx_qsa_pool_close_dev_kernel<<<1, QPL_ID, 0, g_natS>>>(
                rb, dGammaK, dPool, 1.0f / (float)QPL_KP, eps, rowoff);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            if (cudaMemcpyAsync(dCsPool, csRow + QPL_CS_POOL,
                (size_t)(2 * half) * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            fnx_qsa_pool_rope_dev_kernel<<<1, QPL_HALF, 0, g_natS>>>(
                dPool, dCsPool, half, gj, rowoff);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            if (f16) {
                fnx_qsa_f16_row_dev_kernel<<<1, QPL_ID, 0, g_natS>>>(dPool, QPL_ID, rowoff);
                if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            }
            if (!g_step_cap && j == QPL_KP - 1) {
                float* dRow = dPool + (size_t)b * QPL_ID;
                if (hostPool &&
                    cudaMemcpyAsync(hostPool + (size_t)b * QPL_ID, dRow,
                        (size_t)QPL_ID * 4, cudaMemcpyDeviceToHost,
                        g_natS) != cudaSuccess) {
                    cudaGetLastError(); return false;
                }
            }
            // P11-H: window replays may close an already-filled block; the
            // completed-row count must stay monotonic.
            if (j == QPL_KP - 1 && (int)b + 1 > g_qplFill[qi]) g_qplFill[qi] = (int)b + 1;
            static bool first = true;
            if (first) {
                first = false;
                fprintf(stderr, "  qsa idx dev: indexer chain on-device active\n");
            }
            return true;
        }
        // Device q for the scorer (dIqz row rowoff). NULL when off.
        float* qsa_idx_dev_q(int qi, int rowoff) {
            if (!g_qplDev || qi < 0 || qi >= g_qplNL) return nullptr;
            if (rowoff < 0 || rowoff >= VW_MAXT) return nullptr;
            return g_qplDev + (size_t)qi * qplStride()
                + (size_t)g_qplRows * QPL_ID
                + ((size_t)QPL_KP + 1) * QPL_ID + 2 * QPL_HALF
                + (size_t)QPL_IH * QPL_ID + QPL_ID
                + (size_t)rowoff * QPL_IH * QPL_ID;
        }
        bool qsa_idx_dev_fits(long long pos) {
            return pos >= 0 && pos / QPL_KP < g_qplRows;
        }
        // Mirror one indexer token. `ring_slot` is the HOST ring slot, already
        // f16-corrected by the host writer, so the device sees identical bytes.
        // pos must arrive in order per layer; a gap invalidates the mirror
        // (fill = -1) and the pool scoring arm stops until the next reset.
        // `nr` is hp.rope_dims: the host rope lambda is PARTIAL-rotary - it
        // rotates only the first nr elements (freq exponent 2i/nr, loop to
        // nr/2) and leaves the rest. This model has nr=64 < ID=128, so a
        // full-row rope with exponent 2i/128 differs in EVERY row (measured:
        // ids drifted at decode step 8 with the mirror active).
        bool qsa_idx_append_dev(int qi, long long pos, const float* ring_slot,
            const float* gamma, float eps, float inv_kp, int f16,
            double rope_base, int nr, int gj) {
            if (!g_qplDev || !g_natS || qi < 0 || qi >= g_qplNL) return false;
            if (!ring_slot || !gamma) return false;
            if (nr < 2 || (nr & 1) || nr > QPL_ID) return false;
            const int half = nr / 2;
            if (pos < 0 || pos / QPL_KP >= g_qplRows) return false;
            if (!qpl_fill_check(qi, pos)) return false;
            float* rb = g_qplDev + (size_t)qi * qplStride();
            float* dGamma = rb + (size_t)QPL_KP * QPL_ID;
            float* dCs = dGamma + QPL_ID;
            float* dPool = dCs + 2 * QPL_HALF;
            const long long j = pos % QPL_KP;
            if (cudaMemcpyAsync(rb + (size_t)j * QPL_ID, ring_slot,
                (size_t)QPL_ID * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(dGamma, gamma, (size_t)QPL_ID * 4,
                    cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            if (j != QPL_KP - 1) return true;   // ring slot staged; no close yet
            const long long b = pos / QPL_KP;
            float* dRow = dPool + (size_t)b * QPL_ID;
            fnx_qsa_pool_close_kernel << <1, QPL_ID, 0, g_natS >> > (
                rb, dGamma, dRow, inv_kp, eps);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            // cs table from the HOST, byte-for-byte the forward.cpp:4265-4271
            // lambda values. Rule (Strata's too: profiles/pooled data are host
            // authorities): CUDA double pow/cos differ ~1 ulp from MSVC's, so
            // computing cs on the device would make pool rows differ from the
            // host-built pool the gate compares against. Head-chain rope may
            // keep the device table (its baseline was re-cut with it); pool
            // rows may not. 2*half floats = 512 B per closed block.
            float hcs[2 * QPL_HALF];
            for (int i = 0; i < half; ++i) {
                const double f = 1.0 / pow(rope_base, (double)(2 * i) / (double)nr);
                const double th = (double)(b * QPL_KP) * f;
                hcs[i] = (float)cos(th);
                hcs[half + i] = (float)sin(th);
            }
            if (cudaMemcpyAsync(dCs, hcs, (size_t)(2 * half) * 4,
                cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            fnx_qsa_pool_rope_apply_kernel << <1, half, 0, g_natS >> > (
                dRow, dCs, half, gj);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            if (f16) {
                fnx_qsa_f16_row_kernel << <1, QPL_ID, 0, g_natS >> > (dRow, QPL_ID);
                if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            }
            g_qplFill[qi] = (int)b + 1;
            static bool first = true;
            if (first) {
                first = false;
                fprintf(stderr, "  qsa pool dev: device pool mirror active\n");
            }
            return true;
        }
        const float* qsa_pool_ptr(int qi) {
            if (!g_qplDev || qi < 0 || qi >= g_qplNL) return nullptr;
            return g_qplDev + (size_t)qi * qplStride()
                + (size_t)(QPL_KP + 1) * QPL_ID + 2 * QPL_HALF;
        }
        // P11-D D10a-1 debug: the selftest compares the device row against a
        // host REPLICA; this compares against the real builder's output in
        // forward.cpp. Reads back on the appender's stream; numerics
        // untouched, only timing (debug env only).
        int qsa_pool_cmp_row(int qi, int b, const float* hostRow) {
            if (!g_qplSelfOk || !g_qplDev || qi < 0 || qi >= g_qplNL || !g_natS)
                return -1;
            if (!hostRow || b < 0 || b >= g_qplRows || g_qplFill[qi] <= b)
                return -1;
            const float* dRow = qsa_pool_ptr(qi) + (size_t)b * QPL_ID;
            static float devRow[QPL_ID];
            if (cudaMemcpyAsync(devRow, dRow, sizeof(devRow),
                cudaMemcpyDeviceToHost, g_natS) != cudaSuccess
                || cudaStreamSynchronize(g_natS) != cudaSuccess) {
                cudaGetLastError(); return -1;
            }
            if (memcmp(devRow, hostRow, sizeof(devRow)) == 0) return 0;
            for (int i = 0; i < QPL_ID; ++i)
                if (memcmp(&devRow[i], &hostRow[i], 4) != 0) return i;
            return 0;   // unreachable
        }
        bool qsa_pool_reserve(int nQsaLayers, int poolRows) {
            if (!g_natS || nQsaLayers < 1 || poolRows < 2) return false;
            if (g_qplDev) { cudaFree(g_qplDev); g_qplDev = nullptr; }
            g_qplRows = poolRows; g_qplNL = nQsaLayers;
            const size_t need = (size_t)nQsaLayers * qplStride() * 4;
            if (cudaMalloc((void**)&g_qplDev, need) != cudaSuccess) {
                cudaGetLastError(); g_qplNL = g_qplRows = 0; return false;
            }
            cudaMemset(g_qplDev, 0, need);
            g_qplFill.assign((size_t)nQsaLayers, 0);
            g_qplGam.assign((size_t)nQsaLayers, { nullptr, nullptr });
            // P11-E: the chain's rope tables travel through pinned memory so
            // the captured copy nodes can re-read them every replay.
            // P11-H: VW_MAXT row slots (TOK+POOL each) so a T-row window
            // stages one table pair per row; row 0 = the historical pair.
            if (!g_qplCsPin) {
                const size_t csNeed =
                    (size_t)VW_MAXT * 2 * 2 * QPL_HALF * sizeof(float);
                if (cudaHostAlloc((void**)&g_qplCsPin, csNeed,
                    cudaHostAllocDefault) != cudaSuccess) {
                    cudaGetLastError();
                    cudaFree(g_qplDev); g_qplDev = nullptr;
                    g_qplNL = g_qplRows = 0; return false;
                }
            }
            fprintf(stderr, "qsa pool dev: reserved %d layers x %d rows (%.1f MB)\n",
                nQsaLayers, poolRows, (double)need / 1e6);
            return true;
        }
        // ---- P11-E: per-token staging for the graph service loop -----------
        // Strata's stage_inputs: the host writes the next token's scalars
        // into pinned memory with NO CUDA call; every in-graph copy node
        // re-reads them at replay. Every value derives from pos alone - the
        // service loop calls step_slot_write(pos) before each launch and
        // qsa_token_stage(pos) after the step retired.
        void step_slot_write(long long pos) {
            if (!g_stepMapH) return;
            const int f = (int)(sizeof(StepParams) / 4);
            StepParams p; p.pos_start = pos;
            p.n_vis = (int)((pos + 1) / QPL_KP);
            p.n_kv = (int)(pos + 1);
            // Same canonical values in every slot; nsplit matches the
            // eager arm's min(24, ceil(n_kv/64)) exactly.
            p.nsplit = std::min(24, (int)(pos + 64) / 64);
            p.pad = 0;
            memcpy(g_stepMapH + (size_t)ST_ROPE * f, &p, sizeof(StepParams));
            memcpy(g_stepMapH + (size_t)ST_IDX * f, &p, sizeof(StepParams));
            memcpy(g_stepMapH + (size_t)ST_FA2 * f, &p, sizeof(StepParams));
        }
        int kv_window_cap() { return g_kvN; }
        // Post-replay bookkeeping the in-graph kernels cannot do: pool and
        // window fill counters, cs re-stage for the NEXT launch, and the
        // host pool-row mirror copy (plain host code after the stream
        // retired - no graph nodes).
        bool qsa_token_stage(long long pos) {
            for (int qi = 0; qi < g_qplNL && qi < (int)g_qplNr.size(); ++qi) {
                const int nr = g_qplNr[(size_t)qi];
                if (nr < 2 || !g_qplCsPin) continue;
                qpl_cs_pin(g_qplCsPin + QPL_CS_TOK, pos,
                    g_qplRb[(size_t)qi], nr);
                qpl_cs_pin(g_qplCsPin + QPL_CS_POOL, (pos / QPL_KP) * QPL_KP,
                    g_qplRb[(size_t)qi], nr);
            }
            const int b1 = (int)((pos + 1) / QPL_KP);
            for (auto& f : g_qplFill) if (b1 > f) f = b1;
            for (int qidx = 0; g_kvRB > 0 && qidx < g_kvNL
                && (size_t)qidx < g_kvHPK.size(); ++qidx) {
                uint8_t* pk = g_kvHPK[(size_t)qidx];
                uint8_t* pv = g_kvHPV[(size_t)qidx];
                if (!pk || !pv) continue;
                const size_t rb = g_kvHPRB[(size_t)qidx];
                const uint8_t* dk = kv_dev_ptr(qidx, false, (int)pos);
                const uint8_t* dv = kv_dev_ptr(qidx, true, (int)pos);
                if (!dk || !dv) continue;   // cell outside the window
                if (cudaMemcpyAsync(pk + (size_t)pos * rb, dk, rb,
                    cudaMemcpyDeviceToHost, g_natS) != cudaSuccess ||
                    cudaMemcpyAsync(pv + (size_t)pos * rb, dv, rb,
                        cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) {
                    cudaGetLastError(); return false;
                }
                const size_t fk = (size_t)qidx * 2;
                if (fk < g_kvFill.size() && g_kvFill[fk] <= (int)pos) g_kvFill[fk] = (int)pos + 1;
                if (fk + 1 < g_kvFill.size() && g_kvFill[fk + 1] <= (int)pos) g_kvFill[fk + 1] = (int)pos + 1;
            }
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            return true;
        }

        // ---- P9c (b): compact selected-cell staging -------------------------
        // sel.size() <= 2051 at ANY context (dense_exact caps at 2051; above it
        // the count is top_cells + n_tail <= 2048+3). So a FIXED stage works at
        // 262K where a contiguous window never could. One buffer, reused per
        // layer: fa2_decode ends in a stream sync, so no cross-layer overlap.
        static uint8_t* g_kvStgD = nullptr;
        static uint8_t* g_kvStgH = nullptr;
        static int g_kvStgCap = 0, g_kvStgRb = 0;
        static int g_kvStgSlot = -1;
        int kv_stage_cells() { return g_kvStgCap; }
        size_t kv_stage_bytes() {
            return (size_t)g_kvStgCap * (size_t)g_kvStgRb * 2;
        }
        // P9c: the DEVICE stage is borrowed from the expert slab (plan §5),
        // not a separate cudaMalloc. Only the pinned host mirror is allocated
        // here -- host memory cannot come from the slab.
        bool kv_stage_reserve(int max_cells, int row_bytes) {
            if (max_cells < 1 || row_bytes < 1) return false;
            if (g_kvStgH && max_cells <= g_kvStgCap && row_bytes == g_kvStgRb)
                return true;
            if (g_kvStgH) { cudaFreeHost(g_kvStgH); g_kvStgH = nullptr; }
            g_kvStgD = nullptr; g_kvStgSlot = -1;
            g_kvStgCap = 0; g_kvStgRb = 0;
            const size_t need = (size_t)max_cells * (size_t)row_bytes * 2;
            if (cudaHostAlloc(&g_kvStgH, need, cudaHostAllocDefault) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            g_kvStgCap = max_cells; g_kvStgRb = row_bytes;
            return true;
        }
        // Carved at cache-build time, BEFORE the resident cache fills the slab
        // -- the same point and discipline as the PCIe ring. Re-carved after
        // any moe_slab_release(), which clears g_moe_off.
        bool kv_stage_borrow() {
            if (!g_kvStgH || g_kvStgCap < 1 || g_kvStgRb < 1) return false;
            // T6 retry guard (2026-12-29): moe_cache_build may now be called
            // more than once (an attempt that finds no ranking source returns
            // and retries later). A live slot is REUSED, never carved twice;
            // a slot id that no longer resolves (slab was shut down) falls
            // through to a fresh borrow. Leftover carving from a skipped
            // attempt is what made the chunk-7 MMQ re-borrow FATAL on
            // 2026-12-29 22:44: the slab was "owned" by a slot nobody used.
            if (g_kvStgSlot >= 0 && moe_down_offset(g_kvStgSlot) >= 0) return true;
            const int64_t need = (int64_t)kv_stage_bytes();
            const int slot = moe_down_alloc(need);
            if (slot < 0) { g_kvStgD = nullptr; g_kvStgSlot = -1; return false; }
            const int64_t addr = moe_down_offset(slot);
            if (addr < 0) { g_kvStgD = nullptr; g_kvStgSlot = -1; return false; }
            g_kvStgD = (uint8_t*)addr;
            g_kvStgSlot = slot;
            return true;
        }
        void kv_stage_free() {
            // g_kvStgD belongs to the slab. MUST NOT cudaFree -- same rule as
            // the grouped workspace hand-back.
            g_kvStgD = nullptr; g_kvStgSlot = -1;
            if (g_kvStgH) { cudaFreeHost(g_kvStgH); g_kvStgH = nullptr; }
            g_kvStgCap = 0; g_kvStgRb = 0;
        }

        // Split partials. nsplit <= 64, Hq <= 24, DH 256 -> 1.57 MB at the cap.
        // Pre-reserved: a post-pin cudaMalloc is the failure mode we keep hitting.
        static float* g_fdPO = nullptr; static size_t g_fdPOc = 0;
        static float* g_fdPM = nullptr; static size_t g_fdPMc = 0;
        static float* g_fdPL = nullptr; static size_t g_fdPLc = 0;
        static bool fd_buf(float*& p, size_t& cap, size_t n) {
            if (n <= cap) return true;
            if (g_ws_pinned) { ws_refused("fd_buf"); return false; }
            if (p) cudaFree(p);
            p = nullptr; cap = 0;
            if (cudaMalloc(&p, n * sizeof(float)) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            cap = n; return true;
        }
        bool fa2_decode_reserve(int Hq, int nsplit_max) {
            const size_t npo = (size_t)nsplit_max * (size_t)Hq * 256;
            const size_t nml = (size_t)nsplit_max * (size_t)Hq;
            return fd_buf(g_fdPO, g_fdPOc, npo) &&
                fd_buf(g_fdPM, g_fdPMc, nml) &&
                fd_buf(g_fdPL, g_fdPLc, nml);
        }
        void fa2_decode_free() {
            if (g_fdPO) { cudaFree(g_fdPO); g_fdPO = nullptr; g_fdPOc = 0; }
            if (g_fdPM) { cudaFree(g_fdPM); g_fdPM = nullptr; g_fdPMc = 0; }
            if (g_fdPL) { cudaFree(g_fdPL); g_fdPL = nullptr; g_fdPLc = 0; }
        }


        // Pinned staging for the KV source. FNX_FA2_PIN_SRC=1 copies K8/V8
        // into a persistent cudaHostAlloc buffer before the H2D. The memcpy
        // IS counted in the upload time -- it is a real cost of this route.
        // The alternative (pin the KV vectors at allocate) avoids the copy
        // entirely; this measures the ceiling of the staging approach.
        static uint8_t* g_fdPinK = nullptr; static size_t g_fdPinKc = 0;
        static uint8_t* g_fdPinV = nullptr; static size_t g_fdPinVc = 0;
        static bool fd_pin(uint8_t*& p, size_t& cap, size_t n) {
            if (n <= cap) return true;
            if (g_ws_pinned) { ws_refused("fd_pin"); return false; }
            if (p) cudaFreeHost(p);
            p = nullptr; cap = 0;
            if (cudaHostAlloc(&p, n, cudaHostAllocDefault) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            cap = n; return true;
        }
        static bool fd_pin_src() {
            static const bool v = [] {
                const char* e = getenv("FNX_FA2_PIN_SRC");
                return (e && e[0] == '1');
                }();
            return v;
        }
        // P9b entry. Same argument shape as fa2_prefill_q8 plus nsplit.
        // grid (Hkv, T, nsplit): at T=1 the prefill grid is (2,1)=2 blocks on
        // 48 SMs; nsplit=24 gives 48 blocks, one wave. smem is the prefill
        // kernel's 41,056 B unchanged, so occupancy is 1 block/SM.
        // rep[0]=upload rep[1]=kernel rep[2]=merge+d2h rep[3]=total.
        // Non-null adds two extra stream syncs; production passes nullptr.
        // dev_args (P11-D): pos/n_kv/split-count come from g_step (uploaded
        // here); grid.z and the partial slot stride stay FIXED at 24 so a
        // captured graph never bakes per-context values. Needs dev_kv.
        bool fa2_decode(const float* q, const float* K, const float* V,
            const uint8_t* K8, const uint8_t* V8, int row_bytes,
            const uint8_t* mk, int T, int n_kv, int Hq, int Hkv, int DH,
            int64_t pos_start, float kqsc, int nsplit, float* ao_out,
            double* rep, const uint8_t* dK8, const uint8_t* dV8, bool dev_args,
            bool mask_dev, const float* q_dev) {
            const auto tt0 = std::chrono::steady_clock::now();
            // P9c: device-resident KV. No bulk upload, no g_faK8/g_faV8.
            const bool dev_kv = (dK8 && dV8);
            auto mark = [&](int i) {
                // A timing sync inside a walk would invalidate the capture.
                if (!rep || g_step_cap) return;
                if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return; }
                rep[i] = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tt0).count();
                };
            if (!q || !ao_out || T < 1 || n_kv < 1 || nsplit < 1) return false;
            if (DH != 256 || Hkv < 1 || Hq != Hkv * 12) return false;
            // dev_kv supplies DEVICE pointers; K8/V8 are null in that mode.
            // Deriving q8 from the host pointers alone made every device-window
            // call return false here and fall back to CPU silently.
            const bool q8 = (K8 && V8) || dev_kv;
            if (!q8 && (!K || !V)) return false;
            if (q8 && row_bytes != (Hkv * DH / 32) * 34) return false;
            if (!g_natS) return false;
            const size_t nq = (size_t)T * Hq * DH;
            const size_t nk = q8 ? (size_t)n_kv * (size_t)row_bytes
                : (size_t)n_kv * (size_t)(Hkv * DH);
            const size_t nm = (size_t)T * n_kv;
            // P11-H: the verification-window graphs share these buffers. A
            // later grow would dangle the pointer already baked into an
            // instantiated step graph, so size at the window maximum from
            // the first call (Q/O at VW_MAXT: ~200 KB).
            const size_t nq_max = (size_t)VW_MAXT * (size_t)Hq * DH;
            const size_t nm_max = (size_t)VW_MAXT * ((nm / (size_t)T) + 4096u);
            if (!fa_buf(g_faQ, g_faQc, nq < nq_max ? nq_max : nq) ||
                !fa_buf(g_faO, g_faOc, nq < nq_max ? nq_max : nq) ||
                ((mk || mask_dev) && !fa_buf(g_faM, g_faMc, nm < nm_max ? nm_max : nm)) ||
                !fa_host(nq)) {
                size_t f = 0, t = 0; cudaMemGetInfo(&f, &t);
                fprintf(stderr, "fa2_decode: fa_buf FAILED nq=%zu nm=%zu free=%.1f MB err=%s\n",
                    nq, nm, (double)f / 1e6, cudaGetErrorString(cudaGetLastError()));
                return false;
            }
            if (q8 && !dev_kv) {
                if (!fa_buf(g_faK8, g_faK8c, nk) || !fa_buf(g_faV8, g_faV8c, nk)) {
                    fprintf(stderr, "fa2_decode: K8/V8 buf FAILED nk=%zu err=%s\n",
                        nk, cudaGetErrorString(cudaGetLastError()));
                    return false;
                }
            }
            else if (!q8) {
                if (!fa_buf(g_faK, g_faKc, nk) || !fa_buf(g_faV, g_faVc, nk)) {
                    fprintf(stderr, "fa2_decode: K/V buf FAILED nk=%zu err=%s\n",
                        nk, cudaGetErrorString(cudaGetLastError()));
                    return false;
                }
            }
            // dev_kv: the KV is already on the device. Nothing to allocate.
            if (dev_args && !dev_kv) {
                FNX_REJ("fa2 devargs without devkv dK=%d dV=%d", dK8 ? 1 : 0,
                    dV8 ? 1 : 0); return false;
            }
            // mask_dev: the mask was built into g_faM by qsa_mask_from_pick_dev.
            // D10a-4a: q_dev (optional) is the rope-applied q still resident
            // in device scratch (g_gd.oqa via dq_out). Same bytes the host
            // copy would upload; the head chain D2H's q only for the CPU
            // fallbacks. Replaces the 24 KB pageable H2D with a device copy.
            // Only legal in dev_args mode - the graph-safe window kernel.
            if (mask_dev && (!dev_args || mk)) {
                FNX_REJ("fa2 mask gate devargs=%d mk=%d maskdev=%d",
                    (int)dev_args, mk ? 1 : 0, (int)mask_dev); return false;
            }
            if (!fa2_decode_reserve(Hq, dev_args ? (nsplit > 24 ? nsplit : 24) : nsplit)) {
                size_t f = 0, t = 0; cudaMemGetInfo(&f, &t);
                fprintf(stderr, "fa2_decode: partials FAILED Hq=%d ns=%d free=%.1f MB err=%s\n",
                    Hq, nsplit, (double)f / 1e6, cudaGetErrorString(cudaGetLastError()));
                return false;
            }
            // Graph arm = fully device-resident window: device q, device KV,
            // device mask, device args. Anything else needs an H2D that would
            // silently kill the capture - refuse by name, BEFORE any memcpy
            // (the 15:09 walk log showed the q upload poisoning the capture
            // before the check below could run).
            if (g_step_cap && !(dev_args && q8 && dev_kv && !mk && q_dev)) {
                FNX_REJ("fa2 graph args devargs=%d q8=%d devkv=%d mk=%d qdev=%d",
                    (int)dev_args, (int)q8, (int)dev_kv, mk ? 1 : 0, q_dev ? 1 : 0);
                return false;
            }
            constexpr int GRP = 12, ST = 8;
            const size_t smem = ((size_t)GRP * DH * 2 + (size_t)ST * DH * 2 + GRP * 2) * 4;
            // dev mode: grid.z and the partial slot stride are FIXED (24 =
            // the ns cap in every caller). Blocks past g_step.nsplit return
            // without writing; merge only reads the real split count.
            const dim3 grid((unsigned)Hkv, (unsigned)T, (unsigned)(dev_args ? 24 : nsplit));
            const dim3 blk(GRP * 32);
            if (q_dev ? (cudaMemcpyAsync(g_faQ, q_dev, nq * 4, cudaMemcpyDeviceToDevice, g_natS) != cudaSuccess)
                      : (cudaMemcpyAsync(g_faQ, q, nq * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess)) {
                cudaGetLastError(); return false;
            }
            if (q8 && !dev_kv) {
                const uint8_t* sk = K8; const uint8_t* sv = V8;
                if (fd_pin_src()) {
                    if (!fd_pin(g_fdPinK, g_fdPinKc, nk) || !fd_pin(g_fdPinV, g_fdPinVc, nk))
                        return false;
                    memcpy(g_fdPinK, K8, nk); memcpy(g_fdPinV, V8, nk);
                    sk = g_fdPinK; sv = g_fdPinV;
                }
                if (cudaMemcpyAsync(g_faK8, sk, nk, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                    cudaMemcpyAsync(g_faV8, sv, nk, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                    cudaGetLastError(); return false;
                }
            }
            else if (!q8) {
                if (cudaMemcpyAsync(g_faK, K, nk * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                    cudaMemcpyAsync(g_faV, V, nk * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                    cudaGetLastError(); return false;
                }
            }
            if (mk && cudaMemcpyAsync(g_faM, mk, nm, cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            if (dev_args) {
                StepParams p; memset(&p, 0, sizeof(p));
                p.pos_start = pos_start; p.n_kv = n_kv; p.nsplit = nsplit;
                if (!step_upload(p, ST_FA2)) {
                    FNX_REJ("fa2: step_upload ST_FA2 refused cap=%d", (int)g_step_cap);
                    return false;
                }
            }
            mark(0);
            if (dev_args)
                fa2_decode_kernel<256, GRP, ST, true, 24, true> <<<grid, blk, smem, g_natS>>>
                (g_faQ, nullptr, nullptr, (mk || mask_dev) ? g_faM : nullptr, n_kv, Hkv, Hq,
                    pos_start, kqsc, 24, g_fdPO, g_fdPM, g_fdPL,
                    dK8, dV8, row_bytes);
            else if (q8)
                fa2_decode_kernel<256, GRP, ST, true> <<<grid, blk, smem, g_natS>>>
                (g_faQ, nullptr, nullptr, mk ? g_faM : nullptr, n_kv, Hkv, Hq,
                    pos_start, kqsc, nsplit, g_fdPO, g_fdPM, g_fdPL,
                    dev_kv ? dK8 : g_faK8, dev_kv ? dV8 : g_faV8, row_bytes);
            else
                fa2_decode_kernel<256, GRP, ST, false> << <grid, blk, smem, g_natS >> >
                (g_faQ, g_faK, g_faV, mk ? g_faM : nullptr, n_kv, Hkv, Hq,
                    pos_start, kqsc, nsplit, g_fdPO, g_fdPM, g_fdPL,
                    nullptr, nullptr, 0);
            {
                const cudaError_t le = cudaGetLastError();
                if (le != cudaSuccess) {
                    fprintf(stderr, "fa2_decode: LAUNCH failed %s (grid %u,%u,%u smem %zu dev_kv %d)\n",
                        cudaGetErrorString(le), grid.x, grid.y, grid.z, smem, (int)dev_kv);
                    return false;
                }
            }
            mark(1);
            if (dev_args)
                fa2_merge_kernel<256, GRP, 24, true> <<<dim3((unsigned)Hq, (unsigned)T), 256, 0, g_natS>>>
                (g_fdPO, g_fdPM, g_fdPL, nsplit, Hq, g_faO);
            else
                fa2_merge_kernel<256, GRP> <<<dim3((unsigned)Hq, (unsigned)T), 256, 0, g_natS>>>
                (g_fdPO, g_fdPM, g_fdPL, nsplit, Hq, g_faO);
            if (cudaGetLastError() != cudaSuccess) {
                FNX_REJ("fa2: merge launch %s cap=%d", cudaGetErrorString(cudaGetLastError()),
                    (int)g_step_cap);
                cudaGetLastError(); return false;
            }
            // D10b: under capture the output STAYS on device (g_faO). The
            // D2H + sync are host-side completion; recording them would be
            // the same invalidation as above.
            if (!g_step_cap) {
                if (cudaMemcpyAsync(g_faH, g_faO, nq * 4, cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) {
                    cudaGetLastError(); return false;
                }
                if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
                memcpy(ao_out, g_faH, nq * 4);
            }
            if (rep) {
                rep[2] = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tt0).count();
                rep[3] = rep[2];
                rep[2] -= rep[1]; rep[1] -= rep[0];
            }
            return true;
        }

        static int g_fa2_dev_ok = -1;
        // DEVP bit-exactness gate (P11-D): run the graph-safe argument form
        // and the argument form over the SAME device KV, compare BIT-EXACT.
        // Shapes cover both branches of ns = min(24, (n_kv+63)/64).
        static bool fa2_dev_selftest() {
            constexpr int Hkv = 2, Hq = 24, DH = 256;
            constexpr int RB = (Hkv * DH / 32) * 34;
            const int NK = 8540;
            uint8_t* dk = nullptr; uint8_t* dv = nullptr;
            if (cudaMalloc(&dk, (size_t)NK * RB) != cudaSuccess ||
                cudaMalloc(&dv, (size_t)NK * RB) != cudaSuccess) {
                cudaGetLastError();
                if (dk) cudaFree(dk); if (dv) cudaFree(dv);
                fprintf(stderr, "fa2 dev selftest: alloc FAIL\n");
                return false;
            }
            std::vector<uint8_t> kb((size_t)NK * RB), vb((size_t)NK * RB);
            uint32_t s = 99991u;
            auto rnd = [&s](int m) { s = s * 1664525u + 1013904233u; return (int)((s >> 16) % (unsigned)m); };
            for (size_t i = 0; i < kb.size(); ++i) {
                const size_t c = i % 32;
                kb[i] = (c == 1) ? 0x38 : (uint8_t)rnd(256);
                vb[i] = (c == 1) ? 0x39 : (uint8_t)rnd(256);
            }
            cudaMemcpy(dk, kb.data(), kb.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(dv, vb.data(), vb.size(), cudaMemcpyHostToDevice);
            std::vector<float> q((size_t)Hq * DH);
            for (auto& v : q) v = (float)(rnd(2001) - 1000) * 0.001f;
            std::vector<float> a1((size_t)Hq * DH), a2((size_t)Hq * DH);
            bool ok = true;
            const int nvs[3] = { 513, 2562, 8540 };
            for (int nkv : nvs) {
                const int ns = std::min(24, (nkv + 63) / 64);
                const bool r1 = fa2_decode(q.data(), nullptr, nullptr,
                    nullptr, nullptr, RB, nullptr, 1, nkv, Hq, Hkv, DH,
                    nkv - 1, 0.0625f, ns, a1.data(), nullptr, dk, dv, false);
                const bool r2 = fa2_decode(q.data(), nullptr, nullptr,
                    nullptr, nullptr, RB, nullptr, 1, nkv, Hq, Hkv, DH,
                    nkv - 1, 0.0625f, ns, a2.data(), nullptr, dk, dv, true);
                if (!r1 || !r2 || memcmp(a1.data(), a2.data(), a1.size() * 4) != 0) {
                    ok = false;
                    fprintf(stderr, "fa2 dev selftest: nkv=%d ns=%d args=%d devp=%d MISMATCH\n",
                        nkv, ns, (int)r1, (int)r2);
                }
            }
            cudaFree(dk); cudaFree(dv);
            fprintf(stderr, "fa2 dev selftest: T=1 n_kv 513/2562/8540 DEVP vs args %s\n",
                ok ? "BIT-EXACT PASS" : "FAIL");
            return ok;
        }
        bool fa2_dev_ready() {
            if (g_fa2_dev_ok < 0) g_fa2_dev_ok = fa2_dev_selftest() ? 1 : 0;
            return g_fa2_dev_ok == 1;
        }
        // Gather the n selected rows per plane into the pinned stage, upload
        // ONCE, then run the split-K decode over the COMPACT rows. mk is not
        // passed: every staged cell is selected and causally valid already.
        // pos_start = n-1 with T=1 makes the kernel's nv == n.
        bool fa2_decode_sel(const float* q, const uint8_t* hK8, const uint8_t* hV8,
            int row_bytes, const uint32_t* cells, int n, int Hq, int Hkv, int DH,
            float kqsc, int nsplit, float* ao_out, double* rep) {
            if (!q || !hK8 || !hV8 || !cells || n < 1 || !ao_out) return false;
            if (DH != 256 || Hkv < 1 || Hq != Hkv * 12) return false;
            if (!g_kvStgD || !g_kvStgH || !g_natS) return false;
            if (n > g_kvStgCap || row_bytes != g_kvStgRb) return false;
            const size_t rb = (size_t)row_bytes;
            const size_t plane = (size_t)n * rb;
            for (int i = 0; i < n; ++i) {
                const size_t src = (size_t)cells[i] * rb;
                memcpy(g_kvStgH + (size_t)i * rb, hK8 + src, rb);
                memcpy(g_kvStgH + plane + (size_t)i * rb, hV8 + src, rb);
            }
            if (cudaMemcpyAsync(g_kvStgD, g_kvStgH, plane * 2,
                cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            return fa2_decode(q, nullptr, nullptr, nullptr, nullptr, row_bytes,
                nullptr, 1, n, Hq, Hkv, DH, (int64_t)n - 1, kqsc, nsplit,
                ao_out, rep, g_kvStgD, g_kvStgD + plane);
        }

        // ~42 MB at T=512/n_kv=3416. Released at the same points as the
        // ================= P11-D D10a-3: device attention tail ===============
        // The walk's QSA arm is fully device-resident up to g_faO (the graph
        // arm of fa2 leaves the merged output there). This is the rest of the
        // host tail (forward.cpp run_layers), in graph-capturable form:
        //   1. un-rotate every ao row: FWHT-256 is self-inverse; scale 1/16
        //      applied ONCE (fwht256_host_inplace does scale-then-butterfly);
        //   2. multiply by the sigmoid of the chain's gate row (g_gd.ogq) --
        //      forward.cpp's sig() = 1/(1+expf(-x)), same expression;
        //   3. attn_out GEMV with x = the gated ao row, y written DIRECTLY
        //      into the device rc blk buffer (the combine node reads it).
        // One thread per row, scalar butterfly: identical op order to
        // fwht256_host_inplace, so eager and graph results are bit-identical.
        __global__ void qsa_unrot_gate_kernel(float* __restrict__ ao,
            const float* __restrict__ gate, int nrows, int Dh) {
            int r = blockIdx.x;
            if (r >= nrows) return;
            __shared__ float a[256];
            float* row = ao + (size_t)r * Dh;
            for (int j = 0; j < Dh; ++j) a[j] = row[j] * 0.0625f;
            for (int h = 1; h < Dh; h *= 2)
                for (int j = 0; j < Dh; j += 2 * h)
                    for (int k = 0; k < h; ++k) {
                        const float x = a[j + k], y = a[j + k + h];
                        a[j + k] = x + y;
                        a[j + k + h] = x - y;
                    }
            const float* g = gate + (size_t)r * Dh;
            for (int j = 0; j < Dh; ++j)
                row[j] = a[j] * (1.0f / (1.0f + expf(-g[j])));
        }

        // Captures only inside a step-graph walk (g_step_cap): the eager path
        // keeps its host tail. x is g_faO, y is rc_blk_dev(). T=1 only.
        bool qsa_attn_tail_dev(int slot, int kind, int64_t rows, int64_t cols,
            int Hq, int Dh) {
            if (!g_step_cap) { fprintf(stderr, "  qsa tail: REFUSED (not capturing)\n"); return false; }
            if (!g_gd.ok || !g_faO || Dh != 256 || Hq < 1 || Hq > 32) {
                fprintf(stderr, "  qsa tail: REFUSED (gd %d faO %d Dh %d Hq %d)\n",
                    g_gd.ok ? 1 : 0, g_faO ? 1 : 0, Dh, Hq);
                return false;
            }
            qsa_unrot_gate_kernel<<<Hq, 1, 0, g_natS>>>(g_faO, g_gd.scr + g_gd.ogq, Hq, Dh);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            float* dy_blk = rc_blk_dev();
            if (!dy_blk) return false;
            const int sl = slot, kd = kind;
            const int64_t rr = rows, cc = cols;
            float* dy[1] = { dy_blk };
            if (!native_gemv_group_dev(1, &sl, &kd, &rr, &cc, g_faO, dy)) {
                fprintf(stderr, "  qsa tail: attn_out GEMV refused (slot %d kind %d rows %lld cols %lld)\n",
                    slot, kind, (long long)rows, (long long)cols);
                return false;
            }
            return true;
        }

        // P11-H: verification-window attention tail. unrot+gate runs the
        // SAME kernel per row (row t of g_faO against row t of the W gate
        // frames); the attn_out projection is one batched GEMM writing the
        // T rc-blk rows. Same fp16-in/fp32-accum path as the T>1 prefill
        // GEMMs; capture-only like the T=1 tail (no eager fallback exists).
        bool qsa_attn_tail_dev_w(int slot, int kind, int64_t rows, int64_t cols,
            int Hq, int Dh, int T) {
            if (!g_step_cap) { fprintf(stderr, "  qsa tail_w: REFUSED (not capturing)\n"); return false; }
            if (!g_gd.ok || !g_faO || Dh != 256 || Hq < 1 || Hq > 32) {
                fprintf(stderr, "  qsa tail_w: REFUSED (gd %d faO %d Dh %d Hq %d)\n",
                    g_gd.ok ? 1 : 0, g_faO ? 1 : 0, Dh, Hq);
                return false;
            }
            if (T < 2 || T > VW_MAXT) return false;
            for (int t = 0; t < T; ++t) {
                qsa_unrot_gate_kernel<<<Hq, 1, 0, g_natS>>>(
                    g_faO + (size_t)t * Hq * Dh,
                    g_gd.scr + g_gd.owga + (size_t)t * Hq * Dh, Hq, Dh);
                if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            }
            float* dy_blk = rc_blk_dev(0);
            if (!dy_blk) return false;
            const int sl = slot, kd = kind;
            const int64_t rr = rows, cc = cols;
            float* dy[1] = { dy_blk };
            if (!native_gemm_t_dev(1, &sl, &kd, &rr, &cc, g_faO, cols, dy, T)) {
                fprintf(stderr, "  qsa tail_w: attn_out batched GEMM refused (slot %d rows %lld cols %lld T=%d)\n",
                    slot, (long long)rows, (long long)cols, T);
                return false;
            }
            return true;
        }

        // ~42 MB at T=512/n_kv=3416. Released at the same points as the
        // grouped MoE pool so the cache build sees unchanged free VRAM.
        void fa2_free() {
            // NOT fa2_decode_free(): the split partials are 1.57 MB, and
            // freeing them forces a post-pin cudaMalloc at the first decode
            // step -- the exact failure mode the pre-reservation discipline
            // exists to avoid. Keep them for the process lifetime.
            if (g_faQ) { cudaFree(g_faQ); g_faQ = nullptr; g_faQc = 0; }
            if (g_faK) { cudaFree(g_faK); g_faK = nullptr; g_faKc = 0; }
            if (g_faV) { cudaFree(g_faV); g_faV = nullptr; g_faVc = 0; }
            if (g_faK8) { cudaFree(g_faK8); g_faK8 = nullptr; g_faK8c = 0; }
            if (g_faV8) { cudaFree(g_faV8); g_faV8 = nullptr; g_faV8c = 0; }
            if (g_faM) { cudaFree(g_faM); g_faM = nullptr; g_faMc = 0; }
            if (g_faO) { cudaFree(g_faO); g_faO = nullptr; g_faOc = 0; }
            if (g_faH) { cudaFreeHost(g_faH); g_faH = nullptr; g_faHc = 0; }
        }

        // ================= P6a/P9d QSA pool-scoring spike ===================
        // One thread per pool, h ascending then i ascending, separate mul and
        // add -- exactly qsa::score_pick's order under /fp:precise (MSVC does
        // not contract). `scale` is computed on the HOST and passed in so no
        // sqrtf/division agreement is assumed.
        __global__ void qsa_score_kernel(const float* __restrict__ q,
            const float* __restrict__ pooled, float* __restrict__ s,
            int64_t n_vis, uint32_t n_head, uint32_t dim, float scale) {
            const int64_t stride = (int64_t)gridDim.x * blockDim.x;
            for (int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
                p < n_vis; p += stride) {
                const float* k = pooled + (size_t)p * (size_t)dim;
                float acc = 0.0f;
                for (uint32_t h = 0; h < n_head; ++h) {
                    const float* qh = q + (size_t)h * (size_t)dim;
                    float d = 0.0f;
                    for (uint32_t i = 0; i < dim; ++i)
                        d = __fadd_rn(d, __fmul_rn(qh[i], k[i]));
                    const float r = d > 0.0f ? d : 0.0f;
                    acc = __fadd_rn(acc, __fmul_rn(r, scale));
                }
                s[(size_t)p] = acc;
            }
        }

        static float* g_qsQ = nullptr; static size_t g_qsQc = 0;
        static float* g_qsK = nullptr; static size_t g_qsKc = 0;
        static float* g_qsS = nullptr; static size_t g_qsSc = 0;
        static float* g_qsH = nullptr; static size_t g_qsHc = 0;
        static bool qs_buf(float*& p, size_t& cap, size_t n) {
            if (n <= cap) return true;
            if (g_ws_pinned) { ws_refused("qs_buf"); return false; }
            if (p) cudaFree(p);
            p = nullptr; cap = 0;
            if (cudaMalloc(&p, n * sizeof(float)) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            cap = n; return true;
        }
        // HOST landing: cudaHostAlloc. A cudaMalloc pointer here is memcpy'd
        // on the host and kills the process with no CUDA error.
        static bool qs_host(size_t n) {
            if (n <= g_qsHc) return true;
            if (g_ws_pinned) { ws_refused("qs_host"); return false; }
            if (g_qsH) cudaFreeHost(g_qsH);
            g_qsH = nullptr; g_qsHc = 0;
            if (cudaHostAlloc(&g_qsH, n * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            g_qsHc = n; return true;
        }

        // Scores only; the caller sorts. rep[0..3] = upload, kernel, d2h, total ms.
        bool spike_qsa_score(const float* q, const float* pooled,
            int64_t n_vis, uint32_t n_head, uint32_t dim, float scale,
            float* s_out, double* rep) {
            if (!q || !pooled || !s_out || !rep || n_vis < 1 || n_head < 1 || dim < 1) {
                fprintf(stderr, "spike qsa: bad args n_vis=%lld nh=%u dim=%u\n",
                    (long long)n_vis, n_head, dim);
                return false;
            }
            if (!g_natS && cudaStreamCreate(&g_natS) != cudaSuccess) {
                fprintf(stderr, "spike qsa: stream create failed\n");
                cudaGetLastError(); return false;
            }
            const size_t nq = (size_t)n_head * (size_t)dim;
            const size_t nk = (size_t)n_vis * (size_t)dim;
            const size_t ns = (size_t)n_vis;
            if (!qs_buf(g_qsQ, g_qsQc, nq) || !qs_buf(g_qsK, g_qsKc, nk) ||
                !qs_buf(g_qsS, g_qsSc, ns) || !qs_host(ns)) {
                fprintf(stderr, "spike qsa: buffer alloc failed\n");
                return false;
            }
            const int nb = (int)((ns + 255) / 256);
            cudaEvent_t ev[4];
            for (int i = 0; i < 4; ++i) {
                if (cudaEventCreate(&ev[i]) != cudaSuccess) {
                    for (int j = 0; j < i; ++j) cudaEventDestroy(ev[j]);
                    cudaGetLastError(); return false;
                }
            }
            for (int pass = 0; pass < 2; ++pass) {
                const bool tm = (pass == 1);
                const auto w0 = std::chrono::steady_clock::now();
                if (tm) cudaEventRecord(ev[0], g_natS);
                if (cudaMemcpyAsync(g_qsQ, q, nq * sizeof(float),
                    cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                    cudaMemcpyAsync(g_qsK, pooled, nk * sizeof(float),
                        cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                    fprintf(stderr, "spike qsa: H2D failed\n");
                    cudaGetLastError();
                    for (int i = 0; i < 4; ++i) cudaEventDestroy(ev[i]);
                    return false;
                }
                if (tm) cudaEventRecord(ev[1], g_natS);
                qsa_score_kernel << <nb, 256, 0, g_natS >> >
                    (g_qsQ, g_qsK, g_qsS, n_vis, n_head, dim, scale);
                const cudaError_t le = cudaGetLastError();
                if (le != cudaSuccess) {
                    fprintf(stderr, "spike qsa: launch failed: %s\n", cudaGetErrorString(le));
                    for (int i = 0; i < 4; ++i) cudaEventDestroy(ev[i]);
                    return false;
                }
                if (tm) cudaEventRecord(ev[2], g_natS);
                if (cudaMemcpyAsync(g_qsH, g_qsS, ns * sizeof(float),
                    cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) {
                    fprintf(stderr, "spike qsa: D2H failed\n");
                    cudaGetLastError();
                    for (int i = 0; i < 4; ++i) cudaEventDestroy(ev[i]);
                    return false;
                }
                if (tm) cudaEventRecord(ev[3], g_natS);
                if (cudaStreamSynchronize(g_natS) != cudaSuccess) {
                    fprintf(stderr, "spike qsa: sync failed: %s\n",
                        cudaGetErrorString(cudaGetLastError()));
                    for (int i = 0; i < 4; ++i) cudaEventDestroy(ev[i]);
                    return false;
                }
                if (tm) {
                    const auto w1 = std::chrono::steady_clock::now();
                    float ms[3] = { 0,0,0 };
                    for (int i = 0; i < 3; ++i) cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]);
                    for (int i = 0; i < 3; ++i) rep[i] = (double)ms[i];
                    rep[3] = std::chrono::duration<double, std::milli>(w1 - w0).count();
                }
            }
            for (int i = 0; i < 4; ++i) cudaEventDestroy(ev[i]);
            memcpy(s_out, g_qsH, ns * sizeof(float));
            return true;
        }

        // T-batched: one thread per (t,p). pooled is SHARED across queries, so
        // it is uploaded once per call instead of T times. Per-(t,p) order is
        // identical to qsa_score_kernel -> still bit-exact.
        __global__ void qsa_score_T_kernel(const float* __restrict__ q,
            const float* __restrict__ pooled, float* __restrict__ s,
            int T, int64_t n_vis, uint32_t n_head, uint32_t dim, float scale) {
            const int64_t total = (int64_t)T * n_vis;
            const int64_t stride = (int64_t)gridDim.x * blockDim.x;
            for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
                i < total; i += stride) {
                const int64_t t = i / n_vis;
                const int64_t p = i - t * n_vis;
                const float* qt = q + (size_t)t * (size_t)n_head * (size_t)dim;
                const float* k = pooled + (size_t)p * (size_t)dim;
                float acc = 0.0f;
                for (uint32_t h = 0; h < n_head; ++h) {
                    const float* qh = qt + (size_t)h * (size_t)dim;
                    float d = 0.0f;
                    for (uint32_t ii = 0; ii < dim; ++ii)
                        d = __fadd_rn(d, __fmul_rn(qh[ii], k[ii]));
                    const float r = d > 0.0f ? d : 0.0f;
                    acc = __fadd_rn(acc, __fmul_rn(r, scale));
                }
                s[(size_t)i] = acc;
            }
        }

        // rep[0..3] = upload, kernel, d2h, total ms. s_out = T*n_vis floats.
        bool spike_qsa_score_T(const float* q, const float* pooled,
            int T, int64_t n_vis, uint32_t n_head, uint32_t dim, float scale,
            float* s_out, double* rep) {
            if (!q || !pooled || !s_out || !rep || T < 1 || n_vis < 1 ||
                n_head < 1 || dim < 1) {
                fprintf(stderr, "spike qsaT: bad args T=%d n_vis=%lld\n",
                    T, (long long)n_vis);
                return false;
            }
            if (!g_natS && cudaStreamCreate(&g_natS) != cudaSuccess) {
                fprintf(stderr, "spike qsaT: stream create failed\n");
                cudaGetLastError(); return false;
            }
            const size_t nq = (size_t)T * (size_t)n_head * (size_t)dim;
            const size_t nk = (size_t)n_vis * (size_t)dim;
            const size_t ns = (size_t)T * (size_t)n_vis;
            if (!qs_buf(g_qsQ, g_qsQc, nq) || !qs_buf(g_qsK, g_qsKc, nk) ||
                !qs_buf(g_qsS, g_qsSc, ns) || !qs_host(ns)) {
                fprintf(stderr, "spike qsaT: buffer alloc failed (%zu/%zu/%zu)\n",
                    nq, nk, ns);
                return false;
            }
            const int64_t tot = (int64_t)T * n_vis;
            const int nb = (int)std::min<int64_t>((tot + 255) / 256, 65535);
            cudaEvent_t ev[4];
            for (int i = 0; i < 4; ++i) {
                if (cudaEventCreate(&ev[i]) != cudaSuccess) {
                    for (int j = 0; j < i; ++j) cudaEventDestroy(ev[j]);
                    cudaGetLastError(); return false;
                }
            }
            for (int pass = 0; pass < 2; ++pass) {
                const bool tm = (pass == 1);
                const auto w0 = std::chrono::steady_clock::now();
                if (tm) cudaEventRecord(ev[0], g_natS);
                if (cudaMemcpyAsync(g_qsQ, q, nq * sizeof(float),
                    cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                    cudaMemcpyAsync(g_qsK, pooled, nk * sizeof(float),
                        cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                    fprintf(stderr, "spike qsaT: H2D failed\n");
                    cudaGetLastError();
                    for (int i = 0; i < 4; ++i) cudaEventDestroy(ev[i]);
                    return false;
                }
                if (tm) cudaEventRecord(ev[1], g_natS);
                qsa_score_T_kernel << <nb, 256, 0, g_natS >> >
                    (g_qsQ, g_qsK, g_qsS, T, n_vis, n_head, dim, scale);
                const cudaError_t le = cudaGetLastError();
                if (le != cudaSuccess) {
                    fprintf(stderr, "spike qsaT: launch failed: %s\n", cudaGetErrorString(le));
                    for (int i = 0; i < 4; ++i) cudaEventDestroy(ev[i]);
                    return false;
                }
                if (tm) cudaEventRecord(ev[2], g_natS);
                if (cudaMemcpyAsync(g_qsH, g_qsS, ns * sizeof(float),
                    cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) {
                    fprintf(stderr, "spike qsaT: D2H failed\n");
                    cudaGetLastError();
                    for (int i = 0; i < 4; ++i) cudaEventDestroy(ev[i]);
                    return false;
                }
                if (tm) cudaEventRecord(ev[3], g_natS);
                if (cudaStreamSynchronize(g_natS) != cudaSuccess) {
                    fprintf(stderr, "spike qsaT: sync failed: %s\n",
                        cudaGetErrorString(cudaGetLastError()));
                    for (int i = 0; i < 4; ++i) cudaEventDestroy(ev[i]);
                    return false;
                }
                if (tm) {
                    const auto w1 = std::chrono::steady_clock::now();
                    float ms[3] = { 0,0,0 };
                    for (int i = 0; i < 3; ++i) cudaEventElapsedTime(&ms[i], ev[i], ev[i + 1]);
                    for (int i = 0; i < 3; ++i) rep[i] = (double)ms[i];
                    rep[3] = std::chrono::duration<double, std::milli>(w1 - w0).count();
                }
            }
            for (int i = 0; i < 4; ++i) cudaEventDestroy(ev[i]);
            memcpy(s_out, g_qsH, ns * sizeof(float));
            return true;
        }

        // Production: n_vis is the CHUNK MAXIMUM, and each query only sees
        // n_visible(rank) = (rank+1)/kpool pools. Pools beyond that are set to
        // -1e9f, which sorts below every valid score (ReLU sums are >= 0), so
        // the top-np selection is unchanged. Same per-(t,p) order as the spike.
        __global__ void qsa_score_TM_kernel(const float* __restrict__ q,
            const float* __restrict__ pooled, float* __restrict__ s,
            int T, int64_t n_vis, uint32_t n_head, uint32_t dim, float scale,
            int64_t pos_start, uint32_t kpool) {
            const int64_t total = (int64_t)T * n_vis;
            const int64_t stride = (int64_t)gridDim.x * blockDim.x;
            for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
                i < total; i += stride) {
                const int64_t t = i / n_vis;
                const int64_t p = i - t * n_vis;
                const int64_t nvt = (pos_start + t + 1) / (int64_t)kpool;
                if (p >= nvt) { s[(size_t)i] = -1e9f; continue; }
                const float* qt = q + (size_t)t * (size_t)n_head * (size_t)dim;
                const float* k = pooled + (size_t)p * (size_t)dim;
                float acc = 0.0f;
                for (uint32_t h = 0; h < n_head; ++h) {
                    const float* qh = qt + (size_t)h * (size_t)dim;
                    float d = 0.0f;
                    for (uint32_t ii = 0; ii < dim; ++ii)
                        d = __fadd_rn(d, __fmul_rn(qh[ii], k[ii]));
                    const float r = d > 0.0f ? d : 0.0f;
                    acc = __fadd_rn(acc, __fmul_rn(r, scale));
                }
                s[(size_t)i] = acc;
            }
        }

        // Fail-closed. s_out = T*n_vis floats, n_vis = chunk maximum.
                // ---- P9d: two-pass exact top-k, pass 1 -------------------------------
        // tau = the np-th largest score. Scores are ReLU sums (>= 0) or -1e9
        // for masked pools, so for non-negative floats the uint32 bit pattern
        // is monotone in the value -- binary search on the pattern is exact.
        // One block per query row, 256 threads (power of two for the reduction).
        __global__ void qsa_tau_kernel(const float* __restrict__ s,
            int nv, int np, float* __restrict__ tau) {
            const int t = blockIdx.x;
            const float* sr = s + (size_t)t * nv;
            const int tid = threadIdx.x, nth = blockDim.x;
            __shared__ uint32_t sh_lo, sh_hi;
            __shared__ int sh_cnt[256];
            if (tid == 0) { sh_lo = 0u; sh_hi = 0x7F800000u; }   // [0, +inf)
            __syncthreads();
            for (int it = 0; it < 32; ++it) {
                const uint32_t lo = sh_lo, hi = sh_hi;
                if (lo >= hi) break;
                const uint32_t mid = lo + (hi - lo + 1) / 2;
                const float mv = __uint_as_float(mid);
                int c = 0;
                for (int i = tid; i < nv; i += nth) if (sr[i] >= mv) ++c;
                sh_cnt[tid] = c;
                __syncthreads();
                for (int h = nth / 2; h > 0; h >>= 1) {
                    if (tid < h) sh_cnt[tid] += sh_cnt[tid + h];
                    __syncthreads();
                }
                if (tid == 0) {
                    if (sh_cnt[0] >= np) sh_lo = mid;
                    else                 sh_hi = mid - 1;
                }
                __syncthreads();
            }
            if (tid == 0) tau[t] = __uint_as_float(sh_lo);
        }

        static float* g_qsS2 = nullptr; static size_t g_qsS2c = 0;
        static float* g_qsT2 = nullptr; static size_t g_qsT2c = 0;

        bool qsa_topk_tau(const float* s, int T, int nv, int np, float* tau_out) {
            if (!s || !tau_out || T < 1 || nv < 1 || np < 1 || np >= nv) return false;
            if (!g_natS) return false;
            const size_t ns = (size_t)T * (size_t)nv;
            if (!qs_buf(g_qsS2, g_qsS2c, ns) || !qs_buf(g_qsT2, g_qsT2c, (size_t)T))
                return false;
            if (cudaMemcpyAsync(g_qsS2, s, ns * 4,
                cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            qsa_tau_kernel << <(unsigned)T, 256, 0, g_natS >> >
                (g_qsS2, nv, np, g_qsT2);
            if (cudaGetLastError() != cudaSuccess) return false;
            if (cudaMemcpyAsync(tau_out, g_qsT2, (size_t)T * 4,
                cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            return true;
        }

        // Gate: for every row, count(> tau) < np <= count(>= tau), AND the
        // top-np of the >= tau subset equals the top-np of the full row under
        // score_pick's comparator (score desc, index asc).
        bool qsa_tau_selftest() {
            const int T = 6, NP = 512;
            const int NVS[3] = { 513, 2562, 8540 };
            uint32_t sd = 777u;
            auto rnd = [&]() { sd = sd * 1664525u + 1013904223u; return sd; };
            for (int k = 0; k < 3; ++k) {
                const int nv = NVS[k];
                std::vector<float> s((size_t)T * nv), tau((size_t)T);
                for (int t = 0; t < T; ++t)
                    for (int i = 0; i < nv; ++i) {
                        // ReLU-sum-like: non-negative, with deliberate ties.
                        const uint32_t r = rnd();
                        s[(size_t)t * nv + i] = (i % 17 == 0)
                            ? 0.25f : (float)(r % 100000u) / 100000.0f;
                    }
                if (!qsa_topk_tau(s.data(), T, nv, NP, tau.data())) {
                    fprintf(stderr, "qsa_tau selftest: entry failed nv=%d\n", nv);
                    return false;
                }
                for (int t = 0; t < T; ++t) {
                    const float* sr = s.data() + (size_t)t * nv;
                    const float tv = tau[(size_t)t];
                    int gt = 0, ge = 0;
                    for (int i = 0; i < nv; ++i) { if (sr[i] > tv) ++gt; if (sr[i] >= tv) ++ge; }
                    if (!(gt < NP && ge >= NP)) {
                        fprintf(stderr, "qsa_tau selftest: nv=%d t=%d gt=%d ge=%d np=%d\n",
                            nv, t, gt, ge, NP);
                        return false;
                    }
                    auto cmp = [&](uint32_t a, uint32_t b) {
                        if (sr[a] != sr[b]) return sr[a] > sr[b];
                        return a < b;
                        };
                    std::vector<uint32_t> full(nv), sub;
                    for (int i = 0; i < nv; ++i) full[i] = (uint32_t)i;
                    for (int i = 0; i < nv; ++i) if (sr[i] >= tv) sub.push_back((uint32_t)i);
                    std::partial_sort(full.begin(), full.begin() + NP, full.end(), cmp);
                    std::partial_sort(sub.begin(), sub.begin() + NP, sub.end(), cmp);
                    if (!std::equal(full.begin(), full.begin() + NP, sub.begin())) {
                        fprintf(stderr, "qsa_tau selftest: nv=%d t=%d ids differ\n", nv, t);
                        return false;
                    }
                }
            }
            fprintf(stderr, "qsa_tau selftest: nv 513/2562/8540 x T=6 EXACT PASS\n");
            return true;
        }

        // ---- P9d: two-pass exact top-k, pass 2 -------------------------------
// Compact candidates >= tau, then bitonic-sort by score_pick's TOTAL
// ORDER (score desc, index asc). Exactly np indices out per row.
// Ties are appended in ASCENDING index order by thread 0 and stopped
// at np, so the selected set is the lowest-index ties -- identical to
// partial_sort. That scan is per-block and blocks run concurrently.
        struct QsCand { float s; uint32_t i; };
        __device__ __forceinline__ bool qs_better(const QsCand& a, const QsCand& b) {
            if (a.s != b.s) return a.s > b.s;
            return a.i < b.i;
        }
        __global__ void qsa_pick_kernel(const float* __restrict__ s,
            const float* __restrict__ tau, int nv, int np, int npad,
            uint32_t* __restrict__ out) {
            const int t = blockIdx.x;
            const float* sr = s + (size_t)t * nv;
            uint32_t* orow = out + (size_t)t * np;
            const float tv = tau[t];
            const int tid = threadIdx.x, nth = blockDim.x;
            __shared__ QsCand c[1024];
            __shared__ int sh_cnt[256];
            __shared__ int sh_gt, sh_w;
            int cnt = 0;
            for (int i = tid; i < nv; i += nth) if (sr[i] > tv) ++cnt;
            sh_cnt[tid] = cnt;
            __syncthreads();
            for (int h = nth / 2; h > 0; h >>= 1) {
                if (tid < h) sh_cnt[tid] += sh_cnt[tid + h];
                __syncthreads();
            }
            if (tid == 0) { sh_gt = sh_cnt[0]; sh_w = 0; }
            __syncthreads();
            const int gt = sh_gt;
            for (int i = tid; i < nv; i += nth) {
                if (sr[i] > tv) {
                    const int k = atomicAdd(&sh_w, 1);
                    if (k < gt && k < npad) { c[k].s = sr[i]; c[k].i = (uint32_t)i; }
                }
            }
            __syncthreads();
            if (tid == 0) {
                int w = gt;
                for (int i = 0; i < nv && w < np; ++i)
                    if (sr[i] == tv) { c[w].s = tv; c[w].i = (uint32_t)i; ++w; }
                for (int k = w; k < npad; ++k) { c[k].s = -1e30f; c[k].i = 0xFFFFFFFFu; }
            }
            __syncthreads();
            // Bitonic sort ascending under qs_better == our desired order.
            for (int k = 2; k <= npad; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    for (int i = tid; i < npad; i += nth) {
                        const int l = i ^ j;
                        if (l > i) {
                            const bool up = ((i & k) == 0);
                            if (qs_better(c[l], c[i]) == up) {
                                const QsCand tmp = c[i]; c[i] = c[l]; c[l] = tmp;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
            for (int i = tid; i < np; i += nth) orow[i] = c[i].i;
        }

        // Gate: GPU pick vs std::partial_sort with the SAME comparator, on
        // distinct scores, many ties, and all-equal. Index-for-index.
        bool qsa_pick_selftest() {
            const int T = 4, NP = 512;
            const int NVS[3] = { 513, 2562, 8540 };
            uint32_t sd = 4242u;
            auto rnd = [&]() { sd = sd * 1664525u + 1013904223u; return sd; };
            for (int mode = 0; mode < 3; ++mode) {
                for (int k = 0; k < 3; ++k) {
                    const int nv = NVS[k];
                    std::vector<float> s((size_t)T * nv), tau((size_t)T);
                    std::vector<uint32_t> got((size_t)T * NP);
                    for (int t = 0; t < T; ++t)
                        for (int i = 0; i < nv; ++i) {
                            float v;
                            if (mode == 0) v = (float)(rnd() % 1000000u) / 1000000.0f;
                            else if (mode == 1) v = (i % 17 == 0) ? 0.25f
                                : (float)(rnd() % 100000u) / 100000.0f;
                            else v = 0.5f;                       // all equal
                            s[(size_t)t * nv + i] = v;
                        }
                    if (!qsa_topk_tau(s.data(), T, nv, NP, tau.data())) {
                        fprintf(stderr, "qsa_pick selftest: tau failed\n"); return false;
                    }
                    float* dS = nullptr; float* dT = nullptr; uint32_t* dI = nullptr;
                    bool ok = false;
                    do {
                        if (cudaMalloc(&dS, s.size() * 4) != cudaSuccess) break;
                        if (cudaMalloc(&dT, tau.size() * 4) != cudaSuccess) break;
                        if (cudaMalloc(&dI, got.size() * 4) != cudaSuccess) break;
                        if (cudaMemcpy(dS, s.data(), s.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) break;
                        if (cudaMemcpy(dT, tau.data(), tau.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) break;
                        qsa_pick_kernel << <(unsigned)T, 256, 0, g_natS >> >
                            (dS, dT, nv, NP, 512, dI);
                        if (cudaGetLastError() != cudaSuccess) break;
                        if (cudaMemcpy(got.data(), dI, got.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) break;
                        ok = true;
                    } while (false);
                    if (dS) cudaFree(dS);
                    if (dT) cudaFree(dT);
                    if (dI) cudaFree(dI);
                    if (!ok) {
                        fprintf(stderr, "qsa_pick selftest: launch failed: %s\n",
                            cudaGetErrorString(cudaGetLastError()));
                        return false;
                    }
                    for (int t = 0; t < T; ++t) {
                        const float* sr = s.data() + (size_t)t * nv;
                        auto cmp = [&](uint32_t a, uint32_t b) {
                            if (sr[a] != sr[b]) return sr[a] > sr[b];
                            return a < b;
                            };
                        std::vector<uint32_t> ref(nv);
                        for (int i = 0; i < nv; ++i) ref[i] = (uint32_t)i;
                        std::partial_sort(ref.begin(), ref.begin() + NP, ref.end(), cmp);
                        for (int i = 0; i < NP; ++i) {
                            if (got[(size_t)t * NP + i] != ref[i]) {
                                fprintf(stderr, "qsa_pick selftest: mode=%d nv=%d t=%d "
                                    "pos=%d got=%u want=%u\n", mode, nv, t, i,
                                    got[(size_t)t * NP + i], ref[i]);
                                return false;
                            }
                        }
                    }
                }
            }
            fprintf(stderr, "qsa_pick selftest: 3 modes x nv 513/2562/8540 x T=4 EXACT PASS\n");
            return true;
        }

        // float* because qs_buf's signature is (float*&, size_t&, size_t).
        // Used as ni*4 raw bytes holding uint32 indices; cast at the kernel.
        static float* g_qsI = nullptr; static size_t g_qsIc = 0;

        // RESERVE (pre-pin rule, 2026-12-28): qsa score/top-k/pick scratch must
        // exist BEFORE the ws-pin gate closes; growth after the pin is refused by
        // design (MEASURED: "ws: post-pin allocation refused (qs_buf)" x8 at
        // pos>=2048 -> pick arms and qsa score fell to CPU). The startup rw
        // block sizes these for DECODE (n_head=32, n_vis=ctx/kpool+1, no T);
        // the prefill shape (T x nv) needs its own worst-case reserve.
        // Geometry cache for the prefill region (P3): the region carves the
        // QSA planes with the CONSUMER's formulas, and it runs long before
        // any QSA call - so the geometry must be captured at reserve time.
        // Zero = feature never reserved = region skips QSA.
        struct WsQsaGeom { int nh, dim, nv, tp; };
        static WsQsaGeom g_ws_qsa = {};
        bool qsa_reserve(int T, int64_t nv_max, uint32_t n_head, uint32_t dim,
                         uint32_t top_pool) {
            if (T < 1 || nv_max < 1 || n_head < 1 || dim < 1 || top_pool < 1) return false;
            g_ws_qsa = { (int)n_head, (int)dim, (int)nv_max, (int)top_pool };
            const size_t nq = (size_t)T * n_head * dim;
            const size_t nk = (size_t)nv_max * dim;
            const size_t ns = (size_t)T * (size_t)nv_max;
            const size_t ni = (size_t)T * top_pool;      // pick indices (g_qsI)
            return qs_buf(g_qsQ, g_qsQc, nq) && qs_buf(g_qsK, g_qsKc, nk) &&
                   qs_buf(g_qsS, g_qsSc, ns) && qs_host(ns > ni ? ns : ni) &&
                   qs_buf(g_qsS2, g_qsS2c, ns) && qs_buf(g_qsT2, g_qsT2c, (size_t)T) &&
                   qs_buf(g_qsI, g_qsIc, ni);
        }
        // Fused score -> tau -> pick, entirely on device. Only T*np indices
        // return. Removes the T*nv D2H, the host memcpy, the T*nv H2D, the CPU
        // O(nv) scan and the CPU O(np log np) sort in one step.
        bool qsa_score_pick(const float* q, const float* pooled,
            int T, int64_t n_vis, uint32_t n_head, uint32_t dim, float scale,
            int64_t pos_start, uint32_t kpool, int np, uint32_t* pick_out) {
            if (!q || !pooled || !pick_out || T < 1 || n_vis < 1) return false;
            if (n_head < 1 || dim < 1 || kpool < 1 || !g_natS) return false;
            if (np < 1 || np > 1024 || (np & (np - 1)) != 0) return false;
            if ((int64_t)np >= n_vis) return false;
            const size_t nq = (size_t)T * (size_t)n_head * (size_t)dim;
            const size_t nk = (size_t)n_vis * (size_t)dim;
            const size_t ns = (size_t)T * (size_t)n_vis;
            const size_t ni = (size_t)T * (size_t)np;
            if (!qs_buf(g_qsQ, g_qsQc, nq) || !qs_buf(g_qsK, g_qsKc, nk) ||
                !qs_buf(g_qsS, g_qsSc, ns) ||
                !qs_buf(g_qsT2, g_qsT2c, (size_t)T) ||
                !qs_buf(g_qsI, g_qsIc, ni) || !qs_host(ni)) return false;
            const int64_t tot = (int64_t)T * n_vis;
            const int nb = (int)std::min<int64_t>((tot + 255) / 256, 65535);
            if (cudaMemcpyAsync(g_qsQ, q, nq * sizeof(float),
                cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(g_qsK, pooled, nk * sizeof(float),
                    cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            qsa_score_TM_kernel << <nb, 256, 0, g_natS >> >
                (g_qsQ, g_qsK, g_qsS, T, n_vis, n_head, dim, scale, pos_start, kpool);
            if (cudaGetLastError() != cudaSuccess) return false;
            qsa_tau_kernel << <(unsigned)T, 256, 0, g_natS >> >
                (g_qsS, (int)n_vis, np, g_qsT2);
            if (cudaGetLastError() != cudaSuccess) return false;
            qsa_pick_kernel << <(unsigned)T, 256, 0, g_natS >> >
                (g_qsS, g_qsT2, (int)n_vis, np, np, (uint32_t*)g_qsI);
            if (cudaGetLastError() != cudaSuccess) return false;
            if (cudaMemcpyAsync(g_qsH, g_qsI, ni * sizeof(uint32_t),
                cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            memcpy(pick_out, g_qsH, ni * sizeof(uint32_t));
            return true;
        }

        // ---- P11-D step 2: device-scalar QSA chain ----------------------------
        // Copies of score_TM/tau/pick that read the per-token scalars
        // (n_vis, pos_start) from g_step instead of kernel args. The row
        // STRIDE stays a kernel arg: graph capture freezes arguments, so it
        // must be a capacity the caller reserves for the whole captured run
        // (n_stride >= n_vis always). Bounds come from the device; every
        // element is still written and scanned exactly once, in the same
        // order -> bit-exact against the argument path. This is what makes
        // the QSA chain capturable without node-param updates.
        __global__ void qsa_score_TM_dev_kernel(const float* __restrict__ q,
            const float* __restrict__ pooled, float* __restrict__ s,
            int T, int n_stride, uint32_t n_head, uint32_t dim, float scale,
            uint32_t kpool) {
            const int64_t nvb = g_step.n_vis;
            const int64_t pos_start = g_step.pos_start;
            const int64_t total = (int64_t)T * nvb;
            const int64_t stride = (int64_t)gridDim.x * blockDim.x;
            for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
                i < total; i += stride) {
                const int64_t t = i / nvb;
                const int64_t p = i - t * nvb;
                const int64_t nvt = (pos_start + t + 1) / (int64_t)kpool;
                const int64_t si = t * (int64_t)n_stride + p;
                if (p >= nvt) { s[si] = -1e9f; continue; }
                const float* qt = q + (size_t)t * (size_t)n_head * (size_t)dim;
                const float* k = pooled + (size_t)p * (size_t)dim;
                float acc = 0.0f;
                for (uint32_t h = 0; h < n_head; ++h) {
                    const float* qh = qt + (size_t)h * (size_t)dim;
                    float d = 0.0f;
                    for (uint32_t ii = 0; ii < dim; ++ii)
                        d = __fadd_rn(d, __fmul_rn(qh[ii], k[ii]));
                    const float r = d > 0.0f ? d : 0.0f;
                    acc = __fadd_rn(acc, __fmul_rn(r, scale));
                }
                s[si] = acc;
            }
        }
        __global__ void qsa_tau_dev_kernel(const float* __restrict__ s,
            int n_stride, int np, float* __restrict__ tau) {
            const int t = blockIdx.x;
            const float* sr = s + (size_t)t * (size_t)n_stride;
            const int nvb = g_step.n_vis;
            const int tid = threadIdx.x, nth = blockDim.x;
            __shared__ uint32_t sh_lo, sh_hi;
            __shared__ int sh_cnt[256];
            if (tid == 0) { sh_lo = 0u; sh_hi = 0x7F800000u; }   // [0, +inf)
            __syncthreads();
            for (int it = 0; it < 32; ++it) {
                const uint32_t lo = sh_lo, hi = sh_hi;
                if (lo >= hi) break;
                const uint32_t mid = lo + (hi - lo + 1) / 2;
                const float mv = __uint_as_float(mid);
                int c = 0;
                for (int i = tid; i < nvb; i += nth) if (sr[i] >= mv) ++c;
                sh_cnt[tid] = c;
                __syncthreads();
                for (int h = nth / 2; h > 0; h >>= 1) {
                    if (tid < h) sh_cnt[tid] += sh_cnt[tid + h];
                    __syncthreads();
                }
                if (tid == 0) {
                    if (sh_cnt[0] >= np) sh_lo = mid;
                    else                 sh_hi = mid - 1;
                }
                __syncthreads();
            }
            if (tid == 0) tau[t] = __uint_as_float(sh_lo);
        }
        __global__ void qsa_pick_dev_kernel(const float* __restrict__ s,
            const float* __restrict__ tau, int n_stride, int np, int npad,
            uint32_t* __restrict__ out) {
            const int t = blockIdx.x;
            const float* sr = s + (size_t)t * (size_t)n_stride;
            uint32_t* orow = out + (size_t)t * np;
            const int nvb = g_step.n_vis;
            const int tid = threadIdx.x, nth = blockDim.x;
            const float tv = tau[t];
            __shared__ QsCand c[1024];
            __shared__ int sh_cnt[256];
            __shared__ int sh_gt, sh_w;
            int cnt = 0;
            for (int i = tid; i < nvb; i += nth) if (sr[i] > tv) ++cnt;
            sh_cnt[tid] = cnt;
            __syncthreads();
            for (int h = nth / 2; h > 0; h >>= 1) {
                if (tid < h) sh_cnt[tid] += sh_cnt[tid + h];
                __syncthreads();
            }
            if (tid == 0) { sh_gt = sh_cnt[0]; sh_w = 0; }
            __syncthreads();
            const int gt = sh_gt;
            for (int i = tid; i < nvb; i += nth) {
                if (sr[i] > tv) {
                    const int k = atomicAdd(&sh_w, 1);
                    if (k < gt && k < npad) { c[k].s = sr[i]; c[k].i = (uint32_t)i; }
                }
            }
            __syncthreads();
            if (tid == 0) {
                int w = gt;
                for (int i = 0; i < nvb && w < np; ++i)
                    if (sr[i] == tv) { c[w].s = tv; c[w].i = (uint32_t)i; ++w; }
                for (int k = w; k < npad; ++k) { c[k].s = -1e30f; c[k].i = 0xFFFFFFFFu; }
            }
            __syncthreads();
            for (int k = 2; k <= npad; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    for (int i = tid; i < npad; i += nth) {
                        const int l = i ^ j;
                        if (l > i) {
                            const bool up = ((i & k) == 0);
                            if (qs_better(c[l], c[i]) == up) {
                                const QsCand tmp = c[i]; c[i] = c[l]; c[l] = tmp;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
            for (int i = tid; i < np; i += nth) orow[i] = c[i].i;
        }

        static bool g_qsa_dev_ok = false;
        // Mirrors qsa_score_pick exactly; only the scalar plumbing differs.
        bool qsa_score_pick_dev(const float* q, const float* pooled,
            int T, int64_t n_vis, int64_t n_stride, uint32_t n_head,
            uint32_t dim, float scale, int64_t pos_start, uint32_t kpool,
            int np, uint32_t* pick_out) {
            if (!g_qsa_dev_ok) return false;
            if (!q || !pooled || !pick_out || T < 1 || n_vis < 1) return false;
            // This arm uploads q and the pool (H2D) - illegal during capture.
            // The graph arm is qdev_keep (all inputs already device-resident).
            if (g_step_cap) return false;
            if (n_head < 1 || dim < 1 || kpool < 1 || !g_natS) return false;
            if (np < 1 || n_stride < n_vis) return false;
            if ((int64_t)np >= n_vis) return false;
            const size_t nq = (size_t)T * (size_t)n_head * (size_t)dim;
            const size_t nk = (size_t)n_vis * (size_t)dim;
            const size_t ns = (size_t)T * (size_t)n_stride;
            const size_t ni = (size_t)T * (size_t)np;
            if (!qs_buf(g_qsQ, g_qsQc, nq) || !qs_buf(g_qsK, g_qsKc, nk) ||
                !qs_buf(g_qsS, g_qsSc, ns) ||
                !qs_buf(g_qsT2, g_qsT2c, (size_t)T) ||
                !qs_buf(g_qsI, g_qsIc, ni) || !qs_host(ni)) return false;
            StepParams sp;
            sp.pos_start = pos_start; sp.n_vis = (int)n_vis;
            sp.n_kv = 0; sp.nsplit = 0; sp.pad = 0;
            if (!step_upload(sp, ST_IDX)) return false;
            const int64_t tot = (int64_t)T * n_vis;
            const int nb = (int)std::min<int64_t>((tot + 255) / 256, 65535);
            if (cudaMemcpyAsync(g_qsQ, q, nq * sizeof(float),
                cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(g_qsK, pooled, nk * sizeof(float),
                    cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            qsa_score_TM_dev_kernel << <nb, 256, 0, g_natS >> >
                (g_qsQ, g_qsK, g_qsS, T, (int)n_stride, n_head, dim, scale, kpool);
            if (cudaGetLastError() != cudaSuccess) return false;
            qsa_tau_dev_kernel << <(unsigned)T, 256, 0, g_natS >> >
                (g_qsS, (int)n_stride, np, g_qsT2);
            if (cudaGetLastError() != cudaSuccess) return false;
            qsa_pick_dev_kernel << <(unsigned)T, 256, 0, g_natS >> >
                (g_qsS, g_qsT2, (int)n_stride, np, np, (uint32_t*)g_qsI);
            if (cudaGetLastError() != cudaSuccess) return false;
            if (cudaMemcpyAsync(g_qsH, g_qsI, ni * sizeof(uint32_t),
                cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            memcpy(pick_out, g_qsH, ni * sizeof(uint32_t));
            return true;
        }

        // P11-D D10a-1: same chain, but the pool rows are ALREADY on device
        // (the mirror). Only q is uploaded (T*4*128*4 = 2 KB per token).
        // Bit-identical to qsa_score_pick_dev: the score kernel reads the
        // same float bytes contiguously at the same row stride.
        bool qsa_score_pick_dev_pool(const float* q, int qi,
            int T, int64_t n_vis, int64_t n_stride, uint32_t n_head,
            uint32_t dim, float scale, int64_t pos_start, uint32_t kpool,
            int np, uint32_t* pick_out) {
            if (!g_qsa_dev_ok) return false;
            const float* dPooled = qsa_pool_ptr(qi);
            if (!dPooled || !qsa_pool_ready(qi, n_vis)) return false;
            if (!q || !pick_out || T < 1 || n_vis < 1) return false;
            // This arm uploads q (H2D) - illegal during capture.
            if (g_step_cap) return false;
            if (n_head < 1 || dim < 1 || kpool < 1 || !g_natS) return false;
            if (np < 1 || n_stride < n_vis) return false;
            if ((int64_t)np >= n_vis) return false;
            if (dim != QPL_ID) return false;   // the mirror is ID=128-shaped
            const size_t nq = (size_t)T * (size_t)n_head * (size_t)dim;
            const size_t ns = (size_t)T * (size_t)n_stride;
            const size_t ni = (size_t)T * (size_t)np;
            if (!qs_buf(g_qsQ, g_qsQc, nq) || !qs_buf(g_qsS, g_qsSc, ns) ||
                !qs_buf(g_qsT2, g_qsT2c, (size_t)T) ||
                !qs_buf(g_qsI, g_qsIc, ni) || !qs_host(ni)) return false;
            StepParams sp;
            sp.pos_start = pos_start; sp.n_vis = (int)n_vis;
            sp.n_kv = sp.nsplit = sp.pad = 0;
            if (!step_upload(sp, ST_IDX)) return false;
            const int64_t tot = (int64_t)T * (int64_t)n_vis;
            const int nb = (int)std::min<int64_t>((tot + 255) / 256, 65535);
            if (cudaMemcpyAsync(g_qsQ, q, nq * 4,
                cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            qsa_score_TM_dev_kernel << <nb, 256, 0, g_natS >> > (
                g_qsQ, dPooled, g_qsS, T, (int)n_stride, n_head, dim, scale, kpool);
            if (cudaGetLastError() != cudaSuccess) return false;
            qsa_tau_dev_kernel << <(unsigned)T, 256, 0, g_natS >> > (
                g_qsS, (int)n_stride, np, g_qsT2);
            if (cudaGetLastError() != cudaSuccess) return false;
            qsa_pick_dev_kernel << <(unsigned)T, 256, 0, g_natS >> > (
                g_qsS, g_qsT2, (int)n_stride, np, np, (uint32_t*)g_qsI);
            if (cudaGetLastError() != cudaSuccess) return false;
            if (cudaMemcpyAsync(g_qsH, g_qsI, ni * sizeof(uint32_t),
                cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            memcpy(pick_out, g_qsH, ni * sizeof(uint32_t));
            return true;
        }

        // P11-D D10a-2: q is ALSO device-resident (qsa_idx_dev_chain wrote
        // dQ = the rope'd iqz rows). No upload at all. Bit-identical to the
        // pool arm - the score kernel reads the same float bytes.
        // P11-D D10a: the _keep arm drops the D2H tail - the pick stays in
        // g_qsI for the device mask builder below. qdev = keep + fetch, so
        // the old arm stays bit-identical by construction.
        bool qsa_score_pick_dev_qdev_keep(const float* dQ, int qi,
            int T, int64_t n_vis, int64_t n_stride, uint32_t n_head,
            uint32_t dim, float scale, int64_t pos_start, uint32_t kpool,
            int np) {
            if (!g_qsa_dev_ok) return false;
            const float* dPooled = qsa_pool_ptr(qi);
            if (!dPooled || !qsa_pool_ready(qi, n_vis)) return false;
            // P11-H: the verification window feeds T rows at once; dQ rows
            // are the contiguous iqz block (qsa_idx_dev_q(qi,0)..+t*IH*ID).
            if (!dQ || T < 1 || T > VW_MAXT || n_vis < 1) return false;
            if (n_head < 1 || dim < 1 || kpool < 1 || !g_natS) return false;
            if (np < 1 || n_stride < n_vis) return false;
            if ((int64_t)np >= n_vis) return false;
            if (dim != QPL_ID) return false;   // the mirror is ID=128-shaped
            const size_t ns = (size_t)T * (size_t)n_stride;
            const size_t ni = (size_t)T * (size_t)np;
            if (!qs_buf(g_qsS, g_qsSc, ns) ||
                !qs_buf(g_qsT2, g_qsT2c, (size_t)T) ||
                !qs_buf(g_qsI, g_qsIc, ni) || !qs_host(ni)) return false;
            StepParams sp;
            sp.pos_start = pos_start; sp.n_vis = (int)n_vis;
            sp.n_kv = sp.nsplit = sp.pad = 0;
            if (!step_upload(sp, ST_IDX)) return false;
            const int64_t tot = (int64_t)T * (int64_t)n_vis;
            const int nb = (int)std::min<int64_t>((tot + 255) / 255, 65535);
            qsa_score_TM_dev_kernel << <nb, 256, 0, g_natS >> > (
                dQ, dPooled, g_qsS, T, (int)n_stride, n_head, dim, scale, kpool);
            if (cudaGetLastError() != cudaSuccess) return false;
            qsa_tau_dev_kernel << <(unsigned)T, 256, 0, g_natS >> > (
                g_qsS, (int)n_stride, np, g_qsT2);
            if (cudaGetLastError() != cudaSuccess) return false;
            qsa_pick_dev_kernel << <(unsigned)T, 256, 0, g_natS >> > (
                g_qsS, g_qsT2, (int)n_stride, np, np, (uint32_t*)g_qsI);
            if (cudaGetLastError() != cudaSuccess) return false;
            return true;
        }

        bool qsa_score_pick_dev_qdev(const float* dQ, int qi,
            int T, int64_t n_vis, int64_t n_stride, uint32_t n_head,
            uint32_t dim, float scale, int64_t pos_start, uint32_t kpool,
            int np, uint32_t* pick_out) {
            if (!pick_out) return false;
            if (!qsa_score_pick_dev_qdev_keep(dQ, qi, T, n_vis, n_stride,
                n_head, dim, scale, pos_start, kpool, np)) return false;
            return qsa_pick_dev_fetch(1, (int)np, pick_out);
        }

        // Pull a kept pick back to the host (fallback path only).
        bool qsa_pick_dev_fetch(int T, int np, uint32_t* out) {
            FNX_TRC("qsa_pick_dev_fetch enter");
            if (!g_qsa_dev_ok || !g_natS || !out || T < 1 || np < 1) { FNX_REJ("qsa_pick_dev_fetch rej: gate T=%d np=%d ok=%d", T, np, (int)g_qsa_dev_ok); return false; }
            const size_t ni = (size_t)T * (size_t)np;
            if (g_qsIc < ni) { FNX_REJ("qsa_pick_dev_fetch rej: cap %zu < %zu", g_qsIc, ni); return false; }
            if (cudaMemcpyAsync(g_qsH, g_qsI, ni * sizeof(uint32_t),
                cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) {
                FNX_REJ("qsa_pick_dev_fetch D2H failed: %s", cudaGetErrorName(cudaGetLastError())); return false;
            }
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) {
                FNX_REJ("qsa_pick_dev_fetch sync failed: %s", cudaGetErrorName(cudaGetLastError())); return false;
            }
            memcpy(out, g_qsH, ni * sizeof(uint32_t));
            return true;
        }

        // Feed g_qsI from the host (device-mask selftest only).
        bool qsa_pick_dev_upload(int T, int np, const uint32_t* pick) {
            if (!g_qsa_dev_ok || !g_natS || !pick || T < 1 || np < 1) return false;
            const size_t ni = (size_t)T * (size_t)np;
            if (!qs_buf(g_qsI, g_qsIc, ni) || !qs_host(ni)) return false;
            memcpy(g_qsH, pick, ni * sizeof(uint32_t));
            if (cudaMemcpyAsync(g_qsI, g_qsH, ni * sizeof(uint32_t),
                cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            return true;
        }

        // ---- P11-D D10a: the selection mask built on device --------------
        bool qsa_mask_dev_ok() { return g_qsMaskOk; }

        // EXACT replica of qsa::fill_mask (src/core/qsa_pool.cpp) for one
        // row (T==1): picked pools cover the prefix [0, nv*kpool); the
        // query's own open block [rank-nt+1, rank] is always kept; c > rank
        // is 0. The identity nv*kpool + nt == rank+1 is CHECKED, not
        // assumed. The mask lands in g_faM - the very buffer fa2 reads.
        static uint8_t* g_qsBM = nullptr; static size_t g_qsBMc = 0;

        // P11-E: per-token values (rank, nv, nt, dense) come from g_step;
        // np/kpool are graph constants. The grid is sized to the fixed
        // window capacity, cells past the rank are written 0, so replay
        // with a grown n_kv stays correct inside that capacity.
        __global__ void qs_bm_build_kernel(const uint32_t* __restrict__ pick,
            uint8_t* __restrict__ bm, int np, int gridcap) {
            const int nv = (int)((g_step.pos_start + 1) / (long long)QPL_KP);
            for (int i = threadIdx.x; i < nv; i += blockDim.x) bm[i] = 0;
            __syncthreads();
            for (int i = threadIdx.x; i < np; i += blockDim.x) bm[pick[i]] = 1;
        }
        __global__ void qs_mask_kernel(uint8_t* __restrict__ m, int gridcap,
            int np, uint32_t kpool, const uint8_t* __restrict__ bm) {
            const int c = blockIdx.x * blockDim.x + threadIdx.x;
            if (c >= gridcap) return;
            const long long rank = g_step.pos_start;
            if ((long long)c > rank) { m[c] = 0; return; }
            const uint32_t nv = (uint32_t)((rank + 1) / kpool);
            const uint32_t nt = (uint32_t)((rank + 1) % kpool);
            if ((long long)c >= rank + 1ll - (long long)nt) { m[c] = 1; return; }
            if ((uint32_t)c >= nv * kpool) { m[c] = 0; return; }
            m[c] = (nv <= (uint32_t)np) ? (uint8_t)1 : bm[c / kpool];
        }
        bool qsa_mask_from_pick_dev(int n_kv, int64_t pos_start, uint32_t kpool,
            uint32_t np, uint32_t nv, uint32_t nt) {
            if (!g_qsa_dev_ok || !g_natS) { FNX_REJ("mask_dev rej: dev_off (ok=%d natS=%d)", (int)g_qsa_dev_ok, (int)(g_natS != nullptr)); return false; }
            if (n_kv < 1 || kpool < 1 || np < 1 || pos_start < 0) {
                FNX_REJ("mask_dev rej: args n_kv=%d kpool=%u np=%u pos=%lld", n_kv, kpool, np, (long long)pos_start);
                return false;
            }
            if ((uint64_t)pos_start + 1 > (uint64_t)n_kv) {
                FNX_REJ("mask_dev rej: pos_start=%lld > n_kv=%d", (long long)pos_start, n_kv);
                return false;
            }
            // Strata identity rule (qsar kernel contract): the picked pools
            // must cover exactly [0, nv*kpool) and nt is the open block's
            // phase. A mismatch means the caller's nv/nt disagree with the
            // position - never silent (run-F L3 debug cost one full round).
            if ((uint64_t)nv * kpool + nt != (uint64_t)pos_start + 1) {
                FNX_REJ("mask_dev rej: identity nv=%u kpool=%u nt=%u pos_start=%lld n_kv=%d",
                    nv, kpool, nt, (long long)pos_start, n_kv);
                return false;
            }
            if (nv > 65536u || np > 65536u) { FNX_REJ("mask_dev rej: nv=%u np=%u too large", nv, np); return false; }   // single-block bitmap
            if (g_qsIc < (size_t)np) { FNX_REJ("mask_dev rej: pick cap %llu < np=%u", (unsigned long long)g_qsIc, np); return false; }   // pick must be kept
            // Graph safety (D10b): n_kv grows by 1 every token. Exact-size
            // fa_buf would cudaFree+cudaMalloc inside a capture (refused)
            // and, worse, dangle the pointer baked into an instantiated
            // step graph. Grow these two with 1.5x slack: the reallocation
            // happens on an eager step BEFORE any capture, and baked
            // addresses stay stable while a graph is alive.
            // Block-rounded, NOT proportional: slack=n+n/2 grew on EVERY
            // token (slack(3419) > slack(3417)) - caught in the next run.
            const auto slack = [](size_t n) {
                const size_t r = (n + 4095u) & ~(size_t)4095u;
                return r * 2u; };
            // P11-E: the mask kernels read rank/nv/nt/dense from g_step.
            // The grid is FIXED at the window capacity (the mask path only
            // runs with a live device window), so replaying with a grown
            // n_kv stays correct; cells past the rank are written zero.
            if (g_kvN < 1 || (uint64_t)n_kv > (uint64_t)g_kvN) {
                FNX_REJ("mask_dev rej: window cap %d n_kv=%d", g_kvN, n_kv);
                return false;
            }
            {
                StepParams sp; sp.pos_start = pos_start;
                sp.n_vis = (int)nv; sp.n_kv = n_kv; sp.nsplit = 0; sp.pad = 0;
                if (!step_upload(sp, ST_IDX)) {
                    FNX_REJ("mask_dev rej: step_upload"); return false;
                }
            }
            if (!fa_buf(g_qsBM, g_qsBMc, slack((size_t)g_kvN / kpool + 64))) { FNX_REJ("mask_dev rej: bitmap buf nv=%u", nv); return false; }
            // P11-H: size the mask for the whole window (VW_MAXT rows) from
            // the first use so a later window never reallocates a pointer
            // baked into an instantiated graph.
            if (!fa_buf(g_faM, g_faMc, (size_t)VW_MAXT * slack((size_t)g_kvN))) { FNX_REJ("mask_dev rej: mask buf cap=%d", g_kvN); return false; }
            const int gridcap = g_kvN;
            qs_bm_build_kernel <<<1, 512, 0, g_natS >>> (
                (const uint32_t*)g_qsI, g_qsBM, (int)np, gridcap);
            if (cudaGetLastError() != cudaSuccess) { FNX_REJ("mask_dev rej: bm_build launch failed (np=%u nv=%u)", np, nv); cudaGetLastError(); return false; }
            const int nb = (gridcap + 255) / 256;
            qs_mask_kernel <<<nb, 256, 0, g_natS >>> (
                g_faM, gridcap, (int)np, kpool, g_qsBM);
            if (cudaGetLastError() != cudaSuccess) {
                FNX_REJ("mask_dev rej: mask launch failed (n_kv=%d nb=%d nv=%u nt=%u)", n_kv, nb, nv, nt);
                cudaGetLastError(); return false;
            }
            return true;
        }
        bool qsa_mask_dev_fetch(uint8_t* out, int n_kv) {
            if (!g_natS || !out || n_kv < 1 || g_faMc < (size_t)n_kv) return false;
            if (!qs_host((size_t)n_kv / 4 + 8)) return false;
            if (cudaMemcpyAsync(g_qsH, g_faM, (size_t)n_kv,
                cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            memcpy(out, g_qsH, (size_t)n_kv);
            return true;
        }

        // P11-H: verification-window mask row (rowoff). Same contract as
        // qs_bm_build_kernel/qs_mask_kernel with rank/nv/nt taken at
        // pos_start + rowoff; mask row lands at g_faM + rowoff*n_kv so the
        // T-row fa2 window (mask stride = n_kv) reads its own row.
        __global__ void qs_bm_build_w_kernel(const uint32_t* __restrict__ pick,
            uint8_t* __restrict__ bm, int np, int gridcap, int rowoff) {
            const int nv = (int)((g_step.pos_start + rowoff + 1)
                / (long long)QPL_KP);
            for (int i = threadIdx.x; i < nv; i += blockDim.x) bm[i] = 0;
            __syncthreads();
            for (int i = threadIdx.x; i < np; i += blockDim.x) bm[pick[i]] = 1;
        }
        __global__ void qs_mask_w_kernel(uint8_t* __restrict__ m, int gridcap,
            int np, uint32_t kpool, const uint8_t* __restrict__ bm,
            int rowoff) {
            const int c = blockIdx.x * blockDim.x + threadIdx.x;
            if (c >= gridcap) return;
            const long long rank = g_step.pos_start + rowoff;
            if ((long long)c > rank) { m[c] = 0; return; }
            const uint32_t nv = (uint32_t)((rank + 1) / kpool);
            const uint32_t nt = (uint32_t)((rank + 1) % kpool);
            if ((long long)c >= rank + 1ll - (long long)nt) { m[c] = 1; return; }
            if ((uint32_t)c >= nv * kpool) { m[c] = 0; return; }
            m[c] = (nv <= (uint32_t)np) ? (uint8_t)1 : bm[c / kpool];
        }
        bool qsa_mask_from_pick_dev_w(int n_kv, int64_t pos_start, uint32_t kpool,
            uint32_t np, uint32_t nv, uint32_t nt, int rowoff) {
            if (!g_qsa_dev_ok || !g_natS) { FNX_REJ("mask_w rej: dev_off"); return false; }
            if (n_kv < 1 || kpool < 1 || np < 1 || pos_start < 0) return false;
            if (rowoff < 0 || rowoff >= VW_MAXT) return false;
            const int64_t pos_eff = pos_start + rowoff;
            if ((uint64_t)pos_eff + 1 > (uint64_t)n_kv) {
                FNX_REJ("mask_w rej: pos_eff=%lld > n_kv=%d", (long long)pos_eff, n_kv);
                return false;
            }
            if ((uint64_t)nv * kpool + nt != (uint64_t)pos_eff + 1) {
                FNX_REJ("mask_w rej: identity nv=%u kpool=%u nt=%u pos_eff=%lld",
                    nv, kpool, nt, (long long)pos_eff);
                return false;
            }
            if (nv > 65536u || np > 65536u) return false;
            const size_t ni = (size_t)(rowoff + 1) * np;
            if (g_qsIc < ni) { FNX_REJ("mask_w rej: pick cap %zu < %zu", g_qsIc, ni); return false; }
            if (g_kvN < 1 || (uint64_t)n_kv > (uint64_t)g_kvN) {
                FNX_REJ("mask_w rej: window cap %d n_kv=%d", g_kvN, n_kv);
                return false;
            }
            {
                // One upload per window: pos_start = window start; every
                // kernel derives its row from pos_start + rowoff.
                StepParams sp; sp.pos_start = pos_start;
                sp.n_vis = (int)nv; sp.n_kv = n_kv; sp.nsplit = 0; sp.pad = 0;
                if (!step_upload(sp, ST_IDX)) { FNX_REJ("mask_w rej: step_upload"); return false; }
            }
            if (!fa_buf(g_qsBM, g_qsBMc, (size_t)g_kvN / kpool + 4096u)) { FNX_REJ("mask_w rej: bitmap buf"); return false; }
            // Window: the mask buffer holds VW_MAXT rows of n_kv; reserve
            // for the full window at first use so the baked pointer is stable.
            if (!fa_buf(g_faM, g_faMc, (size_t)VW_MAXT * (size_t)g_kvN)) { FNX_REJ("mask_w rej: mask buf cap=%d", g_kvN); return false; }
            uint8_t* mrow = g_faM + (size_t)rowoff * (size_t)n_kv;
            const uint32_t* pickrow = (const uint32_t*)g_qsI + (size_t)rowoff * np;
            qs_bm_build_w_kernel <<<1, 512, 0, g_natS >>> (
                pickrow, g_qsBM, (int)np, n_kv, rowoff);
            if (cudaGetLastError() != cudaSuccess) { FNX_REJ("mask_w rej: bm_build"); cudaGetLastError(); return false; }
            const int nb = (n_kv + 255) / 256;
            qs_mask_w_kernel <<<nb, 256, 0, g_natS >>> (
                mrow, n_kv, (int)np, kpool, g_qsBM, rowoff);
            if (cudaGetLastError() != cudaSuccess) { FNX_REJ("mask_w rej: mask"); cudaGetLastError(); return false; }
            return true;
        }
        // P11-D D10b gate: the device mask must byte-equal a host replica
        // of qsa::fill_mask for every tail phase (nt = (rank+1)%kpool:
        // 0,1,2,3), across the dense ceiling, and above it. The Strata
        // rule the kernel implements: picked pools cover [0, nv*kpool)
        // (identity nv*kpool + nt == rank+1, CHECKED here), the query's
        // own open block [rank-nt+1, rank] is always kept, cells beyond
        // rank stay 0.
        static bool qsa_mask_dev_selftest() {
            if (!g_qsa_dev_ok || !g_natS) return false;
            const uint32_t KP = 4, TP = 512;
            const int64_t RK[8] = { 2047, 2048, 2049, 2050, 2051, 2052, 3416, 4094 };
            for (int c = 0; c < 8; ++c) {
                const int64_t rank = RK[c];
                const uint32_t nv = (uint32_t)((rank + 1) / KP);
                const uint32_t nt = (uint32_t)((rank + 1) % KP);
                if ((uint64_t)nv * KP + nt != (uint64_t)rank + 1) return false;
                // host replica of qsa::fill_mask (unordered pick included)
                std::vector<uint8_t> hm((size_t)rank + 1, 0);
                std::vector<uint32_t> pick(nv);
                for (uint32_t i = 0; i < nv; ++i) pick[i] = i;
                if (nv > 512u) {
                    uint32_t sd = (uint32_t)(rank * 2654435617u + 17u);
                    auto rnd = [&]() { sd = sd * 1664525u + 1013904223u; return sd; };
                    for (uint32_t i = nv - 1; i > 0; --i) {
                        const uint32_t j = rnd() % (i + 1);
                        std::swap(pick[i], pick[j]);
                    }
                }
                for (uint32_t i = 0; i < 512u && i < nv; ++i) {
                    const uint32_t base = pick[i] * KP;
                    for (uint32_t k = 0; k < KP; ++k) hm[base + k] = 1;
                }
                for (uint32_t j = 0; j < nt; ++j) hm[(size_t)(rank - j)] = 1;
                if (!qsa_pick_dev_upload(1, (int)pick.size(), pick.data())) return false;
                if (!qsa_mask_from_pick_dev((int)rank + 1, rank, KP, 512u, nv, nt))
                    return false;
                std::vector<uint8_t> dm((size_t)rank + 1, 0);
                if (!qsa_mask_dev_fetch(dm.data(), (int)rank + 1)) return false;
                if (std::memcmp(dm.data(), hm.data(), (size_t)rank + 1) != 0) {
                    fprintf(stderr, "qsa mask dev: MISMATCH rank=%lld nv=%u nt=%u\n",
                        (long long)rank, nv, nt);
                    return false;
                }
            }
            return true;
        }

        // Gate for the full chain (D10a-2). Skips the projection gemv (no
        // weight slots in ktest/early init): synthetic iq/ik are uploaded
        // straight into the device gemv outputs, then the chain's ring
        // copy, pool close, iqz norm + rope and the scorer feed are all
        // compared bit-exact against a host replica of forward.cpp.
        static bool qsa_idx_dev_selftest() {
            if (!g_qplDev || g_qplNL < 1 || !g_natS) return false;
            // The chain feeds step_upload; its staging is a pre-pin (reserve)
            // allocation. Warm it exactly like engine startup does, otherwise
            // the refused-allocation guard fails the chain (ktest has no
            // reserve phase).
            if (!step_mapped_init()) return false;
            const float eps = 1e-6f;
            const double base = 1000000.0;
            const int NB = 9;
            const int NR = 64, nhalf = NR / 2;
            double freq[nhalf];
            for (int i = 0; i < nhalf; ++i)
                freq[i] = 1.0 / pow(base, (double)(2 * i) / (double)NR);
            std::vector<float> gq(QPL_ID), gk(QPL_ID);
            uint32_t sd = 20261221u;
            auto rnd = [&]() { sd = sd * 1664525u + 1013904223u; return sd; };
            for (auto& x : gq) x = ((float)(rnd() % 2001u) - 1000.0f) / 1000.0f;
            for (auto& x : gk) x = ((float)(rnd() % 2001u) - 1000.0f) / 1000.0f;
            // host rms replica, same op order as fnx_qsa_iqz_norm_kernel
            auto rmsRep = [&](const float* in, float* out, const float* gam) {
                float a0[8], a1[8];
                for (int j = 0; j < 8; ++j) { a0[j] = 0.f; a1[j] = 0.f; }
                for (int i2 = 0; i2 + 16 <= QPL_ID; i2 += 16) {
                    for (int j = 0; j < 8; ++j)
                        a0[j] = fmaf(in[i2 + j], in[i2 + j], a0[j]);
                    for (int j = 0; j < 8; ++j)
                        a1[j] = fmaf(in[i2 + 8 + j], in[i2 + 8 + j], a1[j]);
                }
                float t[4];
                for (int j = 0; j < 4; ++j)
                    t[j] = (a0[j] + a1[j]) + (a0[j + 4] + a1[j + 4]);
                const float acc = (t[0] + t[1]) + (t[2] + t[3]);
                const float sc = 1.0f / sqrtf(acc / (float)QPL_ID + eps);
                for (int i = 0; i < QPL_ID; ++i) out[i] = (in[i] * sc) * gam[i];
            };
            float* dIqr = qplIqr(0);
            float* dIkr = dIqr + (size_t)QPL_IH * QPL_ID;
            size_t bad = 0, tested = 0;
            for (int arm = 0; arm < 4 && !bad; ++arm) {
                const int f16 = arm & 1, gj = (arm >> 1) & 1;
                qsa_pool_reset();
                std::vector<float> hRing((size_t)QPL_KP * QPL_ID, 0.f);
                std::vector<float> shRing(hRing), shPool((size_t)g_qplRows * QPL_ID, 0.f);
                for (long long pos = 0; pos < (long long)NB * QPL_KP && !bad; ++pos) {
                    const long long b = pos / QPL_KP, j = pos % QPL_KP;
                    std::vector<float> iq((size_t)QPL_IH * QPL_ID), ik(QPL_ID);
                    for (auto& x : iq) x = ((float)(rnd() % 4001u) - 2000.0f) / 1000.0f;
                    for (auto& x : ik) x = ((float)(rnd() % 4001u) - 2000.0f) / 1000.0f;
                    if (cudaMemcpy(dIqr, iq.data(), (size_t)QPL_IH * QPL_ID * 4,
                        cudaMemcpyHostToDevice) != cudaSuccess ||
                        cudaMemcpy(dIkr, ik.data(), (size_t)QPL_ID * 4,
                            cudaMemcpyHostToDevice) != cudaSuccess) {
                        cudaGetLastError(); bad = 1; break;
                    }
                    for (int i = 0; i < QPL_ID; ++i)
                        hRing[(size_t)j * QPL_ID + i] =
                            f16 ? __half2float(__float2half_rn(ik[i])) : ik[i];
                    if (!qsa_idx_dev_chain(0, nullptr, nullptr, nullptr, nullptr,
                        nullptr, gq.data(), gk.data(), eps, f16, base, NR, gj, pos,
                        shRing.data(), shPool.data())) {
                        bad = 1; break;
                    }
                    if (memcmp(shRing.data() + (size_t)j * QPL_ID,
                        hRing.data() + (size_t)j * QPL_ID,
                        (size_t)QPL_ID * 4) != 0) {
                        if (!bad)
                            fprintf(stderr, "  idx chain selftest: host ring mirror mismatch at pos %lld\n", pos);
                        bad = 1; break;
                    }
                    // q side: rms of the RAW projection, rope at pos, no f16.
                    // FIXED 12-24: the cs table is built with qpl_cs_pin -
                    // the SAME staging the production chain uses - not with
                    // the local freq[] table. At NR(64) < QPL_ID(128) the
                    // kernel rotates with entries [32,64) of the STAGED
                    // table, which hold the pos-table values of i=32..63
                    // (qpl_cs_pin writes half=nr/2=32 pairs and the rest
                    // stays zero); the old inline cos(double*freq[i]) used
                    // those i's own frequencies - different bits wherever
                    // the real cos/sin != 0 (arm 0 pos 7: pos 0..6 passed
                    // only because sin was 0 there).
                    std::vector<float> hCs((size_t)QPL_HALF * 2, 0.f);
                    qpl_cs_pin(hCs.data(), pos, base, NR);
                    std::vector<float> hQz((size_t)QPL_IH * QPL_ID);
                    for (int h = 0; h < QPL_IH; ++h) {
                        rmsRep(&iq[(size_t)h * QPL_ID],
                            &hQz[(size_t)h * QPL_ID], gq.data());
                        for (int i = 0; i < nhalf; ++i) {
                            const float c = hCs[i], s = hCs[nhalf + i];
                            const int ia = gj ? 2 * i : i;
                            const int ib = gj ? 2 * i + 1 : i + nhalf;
                            float* pr = &hQz[(size_t)h * QPL_ID];
                            const float a = pr[ia], z = pr[ib];
                            // plain IEEE float ops: bit-equal to the
                            // kernel's __fsub_rn/__fmul_rn chain.
                            pr[ia] = a * c - z * s;
                            pr[ib] = a * s + z * c;
                        }
                    }
                    std::vector<float> dQz((size_t)QPL_IH * QPL_ID);
                    if (cudaMemcpy(dQz.data(), qsa_idx_dev_q(0),
                        (size_t)QPL_IH * QPL_ID * 4,
                        cudaMemcpyDeviceToHost) != cudaSuccess) {
                        cudaGetLastError(); bad = 1; break;
                    }
                    ++tested;
                    for (size_t i = 0; i < dQz.size(); ++i)
                        if (!(dQz[i] == hQz[i])) {
                            if (bad < 4)
                                fprintf(stderr, "  idx chain selftest: arm %d pos %lld q i %zu host 0x%08X dev 0x%08X\n",
                                    arm, pos, i, *(unsigned*)&hQz[i], *(unsigned*)&dQz[i]);
                            ++bad;
                        }
                    if (j != QPL_KP - 1) continue;
                    // pool row replica (identical to qsa_pool_selftest's)
                    std::vector<float> pnorm(QPL_ID);
                    {
                        float psum[QPL_ID];
                        for (int i = 0; i < QPL_ID; ++i) {
                            float a = hRing[i];
                            for (int u = 1; u < QPL_KP; ++u)
                                a += hRing[(size_t)u * QPL_ID + i];
                            psum[i] = a * 0.25f;
                        }
                        float a0[8], a1[8];
                        for (int j2 = 0; j2 < 8; ++j2) { a0[j2] = 0.f; a1[j2] = 0.f; }
                        for (int i2 = 0; i2 + 16 <= QPL_ID; i2 += 16) {
                            for (int j2 = 0; j2 < 8; ++j2)
                                a0[j2] = fmaf(psum[i2 + j2], psum[i2 + j2], a0[j2]);
                            for (int j2 = 0; j2 < 8; ++j2)
                                a1[j2] = fmaf(psum[i2 + 8 + j2], psum[i2 + 8 + j2], a1[j2]);
                        }
                        float t[4];
                        for (int j2 = 0; j2 < 4; ++j2)
                            t[j2] = (a0[j2] + a1[j2]) + (a0[j2 + 4] + a1[j2 + 4]);
                        const float acc = (t[0] + t[1]) + (t[2] + t[3]);
                        const float sc = 1.0f / sqrtf(acc / (float)QPL_ID + eps);
                        for (int i = 0; i < QPL_ID; ++i)
                            pnorm[i] = (psum[i] * sc) * gk[i];
                        {   // rope exactly as the chain stages it (qpl_cs_pin at b*KP)
                            std::vector<float> hCs((size_t)2 * QPL_HALF, 0.f);
                            qpl_cs_pin(hCs.data(), b * QPL_KP, base, NR);
                            for (int i = 0; i < nhalf; ++i) {
                            const float c = hCs[i], s = hCs[nhalf + i];
                            const int ia = gj ? 2 * i : i;
                            const int ib = gj ? 2 * i + 1 : i + nhalf;
                            const float a = pnorm[ia], z = pnorm[ib];
                            pnorm[ia] = a * c - z * s;
                            pnorm[ib] = a * s + z * c;
                            }
                        }
                        if (f16)
                            for (int i = 0; i < QPL_ID; ++i)
                                pnorm[i] = __half2float(__float2half_rn(pnorm[i]));
                    }
                    std::vector<float> drow(QPL_ID);
                    if (cudaMemcpy(drow.data(),
                        qsa_pool_ptr(0) + (size_t)b * QPL_ID,
                        (size_t)QPL_ID * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                        cudaGetLastError(); bad = 1; break;
                    }
                    for (int i = 0; i < QPL_ID; ++i) if (!(drow[i] == pnorm[i])) {
                        if (bad < 4)
                            fprintf(stderr, "  idx chain selftest: arm %d pos %lld pool i %d host 0x%08X dev 0x%08X\n",
                                arm, pos, i, *(unsigned*)&pnorm[i], *(unsigned*)&drow[i]);
                        if (bad == 0) {   // one-shot pool-cs forensics
                            std::vector<float> dcs((size_t)2 * QPL_HALF, -1.f), hcs((size_t)2 * QPL_HALF, -2.f);
                            float* rb0 = g_qplDev;
                            float* dCsP0 = rb0 + (size_t)QPL_KP * QPL_ID + QPL_ID;
                            if (cudaMemcpy(dcs.data(), dCsP0, (size_t)2 * QPL_HALF * 4,
                                cudaMemcpyDeviceToHost) != cudaSuccess) cudaGetLastError();
                            qpl_cs_pin(hcs.data(), b * QPL_KP, base, NR);
                            for (int t = 0; t < 6; ++t)
                                fprintf(stderr, "  pool cs dev 0x%08X host 0x%08X | rawpool i=%d dev 0x%08X\n",
                                    *(unsigned*)&dcs[t], *(unsigned*)&hcs[t], t, *(unsigned*)&drow[t]);
                        }
                        ++bad;
                    }
                    // the HOST pool mirror must carry the same bytes (the
                    // fallback scorer arm and continuation prefills read it).
                    for (int i = 0; i < QPL_ID; ++i) if (!(shPool[(size_t)b * QPL_ID + i] == pnorm[i])) {
                        if (bad < 4)
                            fprintf(stderr, "  idx chain selftest: host pool mirror i %d 0x%08X != 0x%08X\n",
                                i, *(unsigned*)&shPool[(size_t)b * QPL_ID + i], *(unsigned*)&pnorm[i]);
                        ++bad;
                    }
                }
            }
            qsa_pool_reset();
            fprintf(stderr, "  qsa idx chain selftest: %s (%llu tokens x 4 arms)\n",
                bad ? "FAIL" : "PASS", (unsigned long long)tested);
            return bad == 0;
        }

        // Gate: device pool builder BIT-EXACT vs a host copy of the
        // forward.cpp indexer pool pipeline (ring, sequential sum, *inv_kp,
        // AVX2-order rms with fmaf lanes, rope at b*KP, optional f16).
        // Covers several closed blocks per arm, f16 off/on, rope gptj both.
        static bool qsa_pool_selftest() {
            if (!g_qplDev || g_qplNL < 1 || !g_natS) return false;
            const float eps = 1e-6f;
            const float inv_kp = 1.0f / (float)QPL_KP;
            const double base = 1000000.0;
            const int NB = 9;
            std::vector<float> gamma(QPL_ID);
            uint32_t sd = 20251221u;
            auto rnd = [&]() { sd = sd * 1664525u + 1013904223u; return sd; };
            for (auto& x : gamma)
                x = ((float)(rnd() % 2001u) - 1000.0f) / 1000.0f;
            // host freq for the rope replica (same double chain as
            // forward.cpp): PARTIAL rotary - only the first NR elements are
            // rotated, freq exponent 2i/NR. The model has rope_dims=64.
            const int NR = 64;
            const int nhalf = NR / 2;
            double freq[nhalf];
            for (int i = 0; i < nhalf; ++i)
                freq[i] = 1.0 / pow(base, (double)(2 * i) / (double)NR);
            size_t bad = 0, tested = 0;
            for (int arm = 0; arm < 4 && !bad; ++arm) {
                const int f16 = arm & 1, gj = (arm >> 1) & 1;
                qsa_pool_reset();   // fresh fill counters per arm
                std::vector<float> hRing((size_t)QPL_KP * QPL_ID, 0.f);
                for (long long pos = 0; pos < (long long)NB * QPL_KP && !bad; ++pos) {
                    const long long b = pos / QPL_KP, j = pos % QPL_KP;
                    std::vector<float> slot(QPL_ID);
                    for (int i = 0; i < QPL_ID; ++i) {
                        const float r = ((float)(rnd() % 2001u) - 1000.0f) / 1000.0f;
                        slot[i] = f16 ? __half2float(__float2half_rn(r)) : r;
                        hRing[(size_t)j * QPL_ID + i] = slot[i];
                    }
                    if (!qsa_idx_append_dev(0, pos, slot.data(), gamma.data(),
                        eps, inv_kp, f16, base, NR, gj)) { bad = 1; break; }
                    if (j != QPL_KP - 1) continue;
                    // host pipeline for this block (same order, same ops)
                    std::vector<float> pnorm(QPL_ID);
                    {
                        float psum[QPL_ID];
                        for (int i = 0; i < QPL_ID; ++i) {
                            float a = hRing[i];
                            for (int u = 1; u < QPL_KP; ++u)
                                a += hRing[(size_t)u * QPL_ID + i];
                            psum[i] = a * inv_kp;
                        }
                        float a0[8], a1[8];
                        for (int j2 = 0; j2 < 8; ++j2) { a0[j2] = 0.f; a1[j2] = 0.f; }
                        for (int i2 = 0; i2 + 16 <= QPL_ID; i2 += 16) {
                            for (int j2 = 0; j2 < 8; ++j2)
                                a0[j2] = fmaf(psum[i2 + j2], psum[i2 + j2], a0[j2]);
                            for (int j2 = 0; j2 < 8; ++j2)
                                a1[j2] = fmaf(psum[i2 + 8 + j2], psum[i2 + 8 + j2], a1[j2]);
                        }
                        float t[4];
                        for (int j2 = 0; j2 < 4; ++j2)
                            t[j2] = (a0[j2] + a1[j2]) + (a0[j2 + 4] + a1[j2 + 4]);
                        const float acc = (t[0] + t[1]) + (t[2] + t[3]);
                        const float sc = 1.0f / sqrtf(acc / (float)QPL_ID + eps);
                        for (int i = 0; i < QPL_ID; ++i)
                            pnorm[i] = (psum[i] * sc) * gamma[i];
                        // rope replica: the forward.cpp lambda form exactly
                        // (double th, float casts of double cos/sin), and
                        // PARTIAL rotary: first NR elements only.
                        for (int i = 0; i < nhalf; ++i) {
                            const double thd = (double)(b * QPL_KP) * freq[i];
                            const float c = (float)cos(thd), s = (float)sin(thd);
                            const int ia = gj ? 2 * i : i;
                            const int ib = gj ? 2 * i + 1 : i + nhalf;
                            const float a = pnorm[ia], z = pnorm[ib];
                            pnorm[ia] = a * c - z * s;
                            pnorm[ib] = a * s + z * c;
                        }
                        if (f16)
                            for (int i = 0; i < QPL_ID; ++i)
                                pnorm[i] = __half2float(__float2half_rn(pnorm[i]));
                    }
                    // the device row for this block must match bit-for-bit
                    {
                        std::vector<float> drow(QPL_ID);
                        if (cudaMemcpy(drow.data(),
                            qsa_pool_ptr(0) + (size_t)b * QPL_ID,
                            (size_t)QPL_ID * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                            cudaGetLastError(); bad = 1; break;
                        }
                        ++tested;
                        for (int i = 0; i < QPL_ID; ++i) if (!(drow[i] == pnorm[i])) {
                            if (bad < 4)
                                fprintf(stderr, "  qsa pool selftest: arm %d pos %lld i %d host 0x%08X dev 0x%08X\n",
                                    arm, pos, i, *(unsigned*)&pnorm[i], *(unsigned*)&drow[i]);
                            ++bad;
                        }
                    }
                }
            }
            qsa_pool_reset();
            fprintf(stderr, "  qsa pool selftest: %s (%llu rows x 4 arms)\n",
                bad ? "FAIL" : "PASS", (unsigned long long)tested);
            cudaGetLastError();
            return bad == 0;
        }
        // ktest smoke: reserve + selftest combined. The engine keeps its
        // inline gated sequence (needs the g_qsa_dev_ok ordering).
        bool qsa_pool_gate(int nQsaLayers, int poolRows) {
            if (!g_natS && cudaStreamCreate(&g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
                }
            if (!qsa_pool_reserve(nQsaLayers, poolRows)) return false;
            if (!qsa_pool_selftest()) return false;
            return qsa_idx_dev_selftest();
        }
        // Gate: dev-scalar chain vs the argument chain, SAME data, bitwise.
        // Scores compared float-bitwise; tau float-bitwise; ids exact.
        bool qsa_dev_selftest() {
            const int T = 4, NP = 512, NSTR = 8544;
            const uint32_t NH = 4, DIM = 128, KPOOL = 4;
            const int NVS[3] = { 513, 2562, 8540 };
            uint32_t sd = 20251217u;
            auto rnd = [&]() { sd = sd * 1664525u + 1013904223u; return sd; };
            for (int k = 0; k < 3; ++k) {
                const int nv = NVS[k];
                const long long pos_start = 1234567ll + 17 * k;
                std::vector<float> q((size_t)T * NH * DIM), pooled((size_t)nv * DIM);
                for (auto& v : q) v = ((float)(rnd() % 2001u) - 1000.0f) / 1000.0f;
                for (auto& v : pooled) v = ((float)(rnd() % 2001u) - 1000.0f) / 1000.0f;
                float *dQ = nullptr, *dK = nullptr, *dS1 = nullptr, *dS2 = nullptr;
                float *dT1 = nullptr, *dT2 = nullptr;
                uint32_t *dI1 = nullptr, *dI2 = nullptr;
                std::vector<float> s1((size_t)T * nv), s2((size_t)T * NSTR);
                std::vector<float> t1(T), t2(T);
                std::vector<uint32_t> i1((size_t)T * NP), i2((size_t)T * NP);
                bool ok = false;
                do {
                    if (cudaMalloc(&dQ, q.size() * 4) != cudaSuccess) break;
                    if (cudaMalloc(&dK, pooled.size() * 4) != cudaSuccess) break;
                    if (cudaMalloc(&dS1, s1.size() * 4) != cudaSuccess) break;
                    if (cudaMalloc(&dS2, s2.size() * 4) != cudaSuccess) break;
                    if (cudaMalloc(&dT1, T * 4) != cudaSuccess) break;
                    if (cudaMalloc(&dT2, T * 4) != cudaSuccess) break;
                    if (cudaMalloc(&dI1, i1.size() * 4) != cudaSuccess) break;
                    if (cudaMalloc(&dI2, i2.size() * 4) != cudaSuccess) break;
                    if (cudaMemcpy(dQ, q.data(), q.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) break;
                    if (cudaMemcpy(dK, pooled.data(), pooled.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) break;
                    const float sc = 1.0f / std::sqrt((float)DIM);
                    const int64_t tot = (int64_t)T * nv;
                    const int nb = (int)std::min<int64_t>((tot + 255) / 256, 65535);
                    qsa_score_TM_kernel << <nb, 256, 0, g_natS >> >
                        (dQ, dK, dS1, T, nv, NH, DIM, sc, pos_start, KPOOL);
                    if (cudaGetLastError() != cudaSuccess) break;
                    StepParams sp;
                    sp.pos_start = pos_start; sp.n_vis = nv;
                    sp.n_kv = 0; sp.nsplit = 0; sp.pad = 0;
                    if (!step_upload(sp)) break;
                    qsa_score_TM_dev_kernel << <nb, 256, 0, g_natS >> >
                        (dQ, dK, dS2, T, NSTR, NH, DIM, sc, KPOOL);
                    if (cudaGetLastError() != cudaSuccess) break;
                    if (cudaMemcpy(s1.data(), dS1, s1.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) break;
                    if (cudaMemcpy(s2.data(), dS2, s2.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) break;
                    // tau + pick on the produced scores, both chains.
                    qsa_tau_kernel << <T, 256, 0, g_natS >> >
                        (dS1, nv, NP, dT1);
                    if (cudaGetLastError() != cudaSuccess) break;
                    if (!step_upload(sp)) break;
                    qsa_tau_dev_kernel << <T, 256, 0, g_natS >> >
                        (dS2, NSTR, NP, dT2);
                    if (cudaGetLastError() != cudaSuccess) break;
                    qsa_pick_kernel << <T, 256, 0, g_natS >> >
                        (dS1, dT1, nv, NP, NP, dI1);
                    if (cudaGetLastError() != cudaSuccess) break;
                    if (!step_upload(sp)) break;
                    qsa_pick_dev_kernel << <T, 256, 0, g_natS >> >
                        (dS2, dT2, NSTR, NP, NP, dI2);
                    if (cudaGetLastError() != cudaSuccess) break;
                    if (cudaMemcpy(t1.data(), dT1, T * 4, cudaMemcpyDeviceToHost) != cudaSuccess) break;
                    if (cudaMemcpy(t2.data(), dT2, T * 4, cudaMemcpyDeviceToHost) != cudaSuccess) break;
                    if (cudaMemcpy(i1.data(), dI1, i1.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) break;
                    if (cudaMemcpy(i2.data(), dI2, i2.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) break;
                    ok = true;
                } while (false);
                cudaFree(dQ); cudaFree(dK); cudaFree(dS1); cudaFree(dS2);
                cudaFree(dT1); cudaFree(dT2); cudaFree(dI1); cudaFree(dI2);
                if (!ok) {
                    fprintf(stderr, "qsa_dev selftest: nv=%d run failed: %s\n",
                        nv, cudaGetErrorString(cudaGetLastError()));
                    return false;
                }
                for (int t = 0; t < T; ++t) {
                    for (int i = 0; i < nv; ++i) {
                        uint32_t a, b;
                        memcpy(&a, &s1[(size_t)t * nv + i], 4);
                        memcpy(&b, &s2[(size_t)t * NSTR + i], 4);
                        if (a != b) {
                            fprintf(stderr, "qsa_dev selftest: nv=%d score bit diff at t=%d i=%d "
                                "%08x != %08x\n", nv, t, i, a, b);
                            return false;
                        }
                    }
                    uint32_t a, b;
                    memcpy(&a, &t1[t], 4); memcpy(&b, &t2[t], 4);
                    if (a != b) {
                        fprintf(stderr, "qsa_dev selftest: nv=%d tau bit diff t=%d %08x != %08x\n",
                            nv, t, a, b);
                        return false;
                    }
                    for (int i = 0; i < NP; ++i)
                        if (i1[(size_t)t * NP + i] != i2[(size_t)t * NP + i]) {
                            fprintf(stderr, "qsa_dev selftest: nv=%d id diff t=%d pos=%d %u != %u\n",
                                nv, t, i, i1[(size_t)t * NP + i], i2[(size_t)t * NP + i]);
                            return false;
                        }
                }
            }
            fprintf(stderr, "qsa_dev selftest: score/tau/pick dev-scalar == arg path "
                "BIT-EXACT PASS (nv 513/2562/8540 x T=4)\n");
            return true;
        }

        bool qsa_score_T(const float* q, const float* pooled,
            int T, int64_t n_vis, uint32_t n_head, uint32_t dim, float scale,
            int64_t pos_start, uint32_t kpool, float* s_out) {
            if (!q || !pooled || !s_out || T < 1 || n_vis < 1 || n_head < 1 ||
                dim < 1 || kpool < 1 || !g_natS) return false;
            const size_t nq = (size_t)T * (size_t)n_head * (size_t)dim;
            const size_t nk = (size_t)n_vis * (size_t)dim;
            const size_t ns = (size_t)T * (size_t)n_vis;
            if (!qs_buf(g_qsQ, g_qsQc, nq) || !qs_buf(g_qsK, g_qsKc, nk) ||
                !qs_buf(g_qsS, g_qsSc, ns) || !qs_host(ns)) return false;
            const int64_t tot = (int64_t)T * n_vis;
            const int nb = (int)std::min<int64_t>((tot + 255) / 256, 65535);
            if (cudaMemcpyAsync(g_qsQ, q, nq * sizeof(float),
                cudaMemcpyHostToDevice, g_natS) != cudaSuccess ||
                cudaMemcpyAsync(g_qsK, pooled, nk * sizeof(float),
                    cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            qsa_score_TM_kernel << <nb, 256, 0, g_natS >> >
                (g_qsQ, g_qsK, g_qsS, T, n_vis, n_head, dim, scale, pos_start, kpool);
            if (cudaGetLastError() != cudaSuccess) return false;
            if (cudaMemcpyAsync(g_qsH, g_qsS, ns * sizeof(float),
                cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            memcpy(s_out, g_qsH, ns * sizeof(float));
            return true;
        }

        void qsa_score_free() {
            if (g_qsQ) { cudaFree(g_qsQ); g_qsQ = nullptr; g_qsQc = 0; }
            if (g_qsK) { cudaFree(g_qsK); g_qsK = nullptr; g_qsKc = 0; }
            if (g_qsS) { cudaFree(g_qsS); g_qsS = nullptr; g_qsSc = 0; }
            if (g_qsH) { cudaFreeHost(g_qsH); g_qsH = nullptr; g_qsHc = 0; }
        }

        // ================= P5b: T-batched HC mix ============================
        // MEASURED: 327,936 graph replays x 45.00 us = 14.76 s, 88% of the dense
        // launch term. cudaGraphUpload was neutral (44.16 -> 45.00), and CUDA
        // 13.4 already has constant-time straight-line launch, so the per-launch
        // cost is a driver floor. The lever is the COUNT.
        //
        // Tokens are independent here: native_hc_mix takes one token's x and
        // writes out/inj with no cross-token state, and forward.cpp calls it per
        // res.at(t). Unlike the GDN recurrence, T-batching is valid.
        //
        // Buffers are laid out PER STAGE, contiguous T x rows, because that is
        // launch_kind_t's contract (dX[t*cols], dY[t*rows]).
        __global__ void hc_norm_T_kernel(const float* __restrict__ x,
            const float* __restrict__ nw, float* __restrict__ xn,
            int E, int Wr, float eps) {
            extern __shared__ double s_ss[];
            const int h = blockIdx.x, t = blockIdx.y;
            const float* xs = x + (size_t)t * Wr + (size_t)h * E;
            float* ys = xn + (size_t)t * Wr + (size_t)h * E;
            const float* g = nw + (size_t)h * E;
            const int tid = threadIdx.x, nth = blockDim.x;
            double ss = 0.0;
            for (int i = tid; i < E; i += nth) {
                const double v = (double)xs[i];
                ss += v * v;
            }
            s_ss[tid] = ss;
            __syncthreads();
            for (int s = nth / 2; s > 0; s >>= 1) {
                if (tid < s) s_ss[tid] += s_ss[tid + s];
                __syncthreads();
            }
            const float sc = (float)(1.0 / sqrt(s_ss[0] / (double)E + (double)eps));
            for (int i = tid; i < E; i += nth) {
                const float v = xs[i] * sc;
                ys[i] = v * g[i];
            }
        }

        __global__ void hc_comb_T_kernel(const float* __restrict__ xn,
            const float* __restrict__ gate, float* __restrict__ out,
            int E, int Wr, int hc, float inv_hc) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= E) return;
            const int t = blockIdx.y;
            const float* xg = xn + (size_t)t * Wr;
            const float* gg = gate + (size_t)t * Wr;
            float a = 0.0f;
            for (int h = 0; h < hc; ++h) {
                const float gv = gg[(size_t)h * E + i];
                const float s = 1.0f / (1.0f + expf(-gv));
                a += xg[(size_t)h * E + i] * s;
            }
            out[(size_t)t * E + i] = a * inv_hc;
        }

        static float* g_htX = nullptr;   static size_t g_htXc = 0;   // T*Wr
        static float* g_htN = nullptr;   static size_t g_htNc = 0;   // T*Wr
        static float* g_htL = nullptr;   static size_t g_htLc = 0;   // T*lr
        static float* g_htJ = nullptr;   static size_t g_htJc = 0;   // T*hc
        static float* g_htU = nullptr;   static size_t g_htUc = 0;   // T*Wr
        static float* g_htO = nullptr;   static size_t g_htOc = 0;   // T*E
        static float* g_htHx = nullptr;  static size_t g_htHxc = 0;  // pinned T*Wr
        static float* g_htHy = nullptr;  static size_t g_htHyc = 0;  // pinned T*(E+hc)

        template<typename T> static bool ht_dev(T*& p, size_t& cap, size_t n) {
            if (n <= cap) return true;
            if (g_ws_pinned) { ws_refused("ht_dev"); return false; }
            if (p) cudaFree(p);
            p = nullptr; cap = 0;
            if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) { cudaGetLastError(); return false; }
            cap = n; return true;
        }
        static bool ht_host(float*& p, size_t& cap, size_t n) {
            if (n <= cap) return true;
            if (g_ws_pinned) { ws_refused("ht_host"); return false; }
            if (p) cudaFreeHost(p);
            p = nullptr; cap = 0;
            if (cudaHostAlloc(&p, n * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            cap = n; return true;
        }
        void hc_T_free() {
            if (g_htX) { cudaFree(g_htX); g_htX = nullptr; g_htXc = 0; }
            if (g_htN) { cudaFree(g_htN); g_htN = nullptr; g_htNc = 0; }
            if (g_htL) { cudaFree(g_htL); g_htL = nullptr; g_htLc = 0; }
            if (g_htJ) { cudaFree(g_htJ); g_htJ = nullptr; g_htJc = 0; }
            if (g_htU) { cudaFree(g_htU); g_htU = nullptr; g_htUc = 0; }
            if (g_htO) { cudaFree(g_htO); g_htO = nullptr; g_htOc = 0; }
            if (g_htHx) { cudaFreeHost(g_htHx); g_htHx = nullptr; g_htHxc = 0; }
            if (g_htHy) { cudaFreeHost(g_htHy); g_htHy = nullptr; g_htHyc = 0; }
        }

        // T tokens, one graph-equivalent chain. x is T*Wr, out T*E, inj T*hc.
        // Same kernels, same per-token order -> bit-exact vs T single calls.
        bool native_hc_mix_T(int sg, int kg, int si, int ki, int su, int ku,
            const char* key, const float* nw_host, const float* x, float* out, float* inj,
            int64_t lr, int64_t Wr, int64_t E, int64_t hc,
            float eps, float inv_hc, int T) {
            if (!key || !nw_host || !x || !out || !inj || T < 1) return false;
            if (lr <= 0 || Wr <= 0 || E <= 0 || hc <= 0 || !g_natS) return false;
            if (!nat_valid(sg, lr, Wr) || !nat_valid(si, hc, Wr) || !nat_valid(su, Wr, lr))
                return false;
            if (!g_nat[sg].dM || !g_nat[si].dM || !g_nat[su].dM) return false;
            const size_t nX = (size_t)T * Wr, nL = (size_t)T * lr;
            const size_t nJ = (size_t)T * hc, nO = (size_t)T * E;
            if (!ht_dev(g_htX, g_htXc, nX) || !ht_dev(g_htN, g_htNc, nX) ||
                !ht_dev(g_htL, g_htLc, nL) || !ht_dev(g_htJ, g_htJc, nJ) ||
                !ht_dev(g_htU, g_htUc, nX) || !ht_dev(g_htO, g_htOc, nO) ||
                !ht_host(g_htHx, g_htHxc, nX) || !ht_host(g_htHy, g_htHyc, nO + nJ))
                return false;
            // Same device norm cache as the per-token path, keyed by prefix.
            float* nw_dev = hd_norm_dev(key, nw_host, Wr);
            if (!nw_dev) return false;
            const int Rg = r_pick(kg, lr, Wr, g_nat[sg].dM);
            const int Ri = r_pick(ki, hc, Wr, g_nat[si].dM);
            const int Ru = r_pick(ku, Wr, lr, g_nat[su].dM);
            // P1b: this path had NO stage accounting, so its whole cost sat in
            // `dense` and in none of h2d/launch/sync/d2h -- which is why those
            // buckets never summed to dense. Same four-way split as gemm_t.
            typedef std::chrono::nanoseconds ht_ns;
            const auto ht0 = std::chrono::steady_clock::now();
            memcpy(g_htHx, x, nX * 4);
            const auto ht1 = std::chrono::steady_clock::now();
            if (cudaMemcpyAsync(g_htX, g_htHx, nX * 4,
                cudaMemcpyHostToDevice, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            hc_norm_T_kernel << <dim3((unsigned)hc, (unsigned)T), 256,
                256 * sizeof(double), g_natS >> > (g_htX, nw_dev, g_htN, (int)E, (int)Wr, eps);
            launch_kind_t(kg, g_nat[sg].dM, g_htN, g_htL, (int)lr, (int)Wr, Rg, T, g_natS);
            launch_kind_t(ki, g_nat[si].dM, g_htN, g_htJ, (int)hc, (int)Wr, Ri, T, g_natS);
            // elementwise: contiguous T*lr needs no kernel change
            hc_silu_scale_kernel << <(int)((nL + 255) / 256), 256, 0, g_natS >> >
                (g_htL, (int)nL, inv_hc);
            launch_kind_t(ku, g_nat[su].dM, g_htL, g_htU, (int)Wr, (int)lr, Ru, T, g_natS);
            hc_comb_T_kernel << <dim3((unsigned)((E + 255) / 256), (unsigned)T), 256, 0, g_natS >> >
                (g_htN, g_htU, g_htO, (int)E, (int)Wr, (int)hc, inv_hc);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            if (cudaMemcpyAsync(g_htHy, g_htO, nO * 4,
                cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            if (cudaMemcpyAsync(g_htHy + nO, g_htJ, nJ * 4,
                cudaMemcpyDeviceToHost, g_natS) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            const auto ht2 = std::chrono::steady_clock::now();
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
            const auto ht3 = std::chrono::steady_clock::now();
            memcpy(out, g_htHy, nO * 4);
            memcpy(inj, g_htHy + nO, nJ * 4);
            const auto ht4 = std::chrono::steady_clock::now();
            g_ns_h2d += std::chrono::duration_cast<ht_ns>(ht1 - ht0).count();
            g_ns_launch += std::chrono::duration_cast<ht_ns>(ht2 - ht1).count();
            g_ns_sync += std::chrono::duration_cast<ht_ns>(ht3 - ht2).count();
            g_ns_d2h += std::chrono::duration_cast<ht_ns>(ht4 - ht3).count();
            static double s_ht[4] = { 0,0,0,0 };
            static int64_t s_htn = 0;
            s_ht[0] += (double)std::chrono::duration_cast<ht_ns>(ht1 - ht0).count() / 1e6;
            s_ht[1] += (double)std::chrono::duration_cast<ht_ns>(ht2 - ht1).count() / 1e6;
            s_ht[2] += (double)std::chrono::duration_cast<ht_ns>(ht3 - ht2).count() / 1e6;
            s_ht[3] += (double)std::chrono::duration_cast<ht_ns>(ht4 - ht3).count() / 1e6;
            if ((++s_htn % 96) == 0)
                fprintf(stderr, "  hc_T: %lld sites | stage-in %.1f launch %.1f sync %.1f "
                    "stage-out %.1f ms | %.2f GB host memcpy\n",
                    (long long)s_htn, s_ht[0], s_ht[1], s_ht[2], s_ht[3],
                    (double)(s_htn * (nX + nO + nJ) * 4) / 1e9);
            return true;
        }

        // ---- Pre-pin reservation of EVERY grow-only workspace ---------------
        // After cudaHostRegister maps the arena, WDDM has no budget for a
        // cudaMalloc. The FIRST lazy init fails and cudaGetLastError() is
        // STICKY, so every later copy/launch reports the same "out of memory":
        // MEASURED gemm_t's warm-up line vanished, then 48 spurious
        // "moe grp: copy G/U/D err=out of memory" from a poisoned error state.
        // Every helper is grow-only, so one call at the maximum size reserves
        // it for the whole run. Placed last so all statics are visible.
        //
        // P11-B: the chunk rung is chosen by try-fit, so a failed attempt must
        // hand its partial allocations back before the next rung is reserved.
        // Only the T-SCALED buffers are freed; the constant reservations
        // (ev_pool, probe/tune, as/ag/hd, mt fixed size, gt W, kv window)
        // stay. Safe only BEFORE the arena pin -- a cudaFree after the pin can
        // fail the same way a late cudaMalloc can. gpu_reserve_all is the only
        // caller and it runs before the caller pins.
        void release_grown_workspaces() {
            if (g_mtX) { cudaFree(g_mtX); g_mtX = nullptr; } g_mtXcap = 0;
            if (g_mtY) { cudaFree(g_mtY); g_mtY = nullptr; } g_mtYcap = 0;
            if (g_mtYP) { cudaFreeHost(g_mtYP); g_mtYP = nullptr; } g_mtYPcap = 0;
            if (g_gtW) { cudaFree(g_gtW); g_gtW = nullptr; } g_gtWcap = 0;
            if (g_gtX32) { cudaFree(g_gtX32); g_gtX32 = nullptr; } g_gtX32cap = 0;
            if (g_gtXf) { cudaFree(g_gtXf); g_gtXf = nullptr; } g_gtXfcap = 0;
            if (g_gtY) { cudaFree(g_gtY); g_gtY = nullptr; } g_gtYcap = 0;
            if (g_gtHy) { cudaFreeHost(g_gtHy); g_gtHy = nullptr; } g_gtHycap = 0;
            if (g_moe_bx) { cudaFree(g_moe_bx); g_moe_bx = nullptr; } g_moe_bxcap = 0;
            if (g_moe_by) { cudaFree(g_moe_by); g_moe_by = nullptr; } g_moe_bycap = 0;
            if (g_mx_stgd) { cudaFree(g_mx_stgd); g_mx_stgd = nullptr; }
            if (g_mx_stgh) { cudaFreeHost(g_mx_stgh); g_mx_stgh = nullptr; }
            g_mx_stgcap = 0; g_mx_cap = MOE_MAX_BATCH;
            if (g_mx_h) { cudaFree(g_mx_h); g_mx_h = nullptr; } g_mx_hcap = 0;
            if (g_mx_o) { cudaFree(g_mx_o); g_mx_o = nullptr; } g_mx_ocap = 0;
            if (g_mx_y) { cudaFreeHost(g_mx_y); g_mx_y = nullptr; } g_mx_ycap = 0;
            if (g_faQ) { cudaFree(g_faQ); g_faQ = nullptr; } g_faQc = 0;
            if (g_faK) { cudaFree(g_faK); g_faK = nullptr; } g_faKc = 0;
            if (g_faV) { cudaFree(g_faV); g_faV = nullptr; } g_faVc = 0;
            if (g_faO) { cudaFree(g_faO); g_faO = nullptr; } g_faOc = 0;
            if (g_faK8) { cudaFree(g_faK8); g_faK8 = nullptr; } g_faK8c = 0;
            if (g_faV8) { cudaFree(g_faV8); g_faV8 = nullptr; } g_faV8c = 0;
            if (g_faM) { cudaFree(g_faM); g_faM = nullptr; } g_faMc = 0;
            if (g_faH) { cudaFreeHost(g_faH); g_faH = nullptr; } g_faHc = 0;
            if (g_rdA) { cudaFree(g_rdA); g_rdA = nullptr; } g_rdAc = 0;
            if (g_rdR) { cudaFree(g_rdR); g_rdR = nullptr; } g_rdRc = 0;
            if (g_rdW) { cudaFree(g_rdW); g_rdW = nullptr; } g_rdWc = 0;
            if (g_rdH) { cudaFreeHost(g_rdH); g_rdH = nullptr; } g_rdHc = 0;
            d_cur_free();
            gdn_dev_free();
            cudaGetLastError();
        }

        // P11-G2b: reserved below; real definition near the router itself.
        static bool router_ensure();

        // ---- P2 prefill region: chunk scratch carved from the LENT slab ----
        // (row 1.3 A3, §6.4: "the largest chunk whose buffers the expert
        // cache can lend"; restored from the P2 design, Progress.md
        // "P2/P3 DESIGN DECISIONS".)
        // The T-scaled dense workspace family (gemm_t X/Xf/Y, FA2 Q/O/M,
        // the device residual dCur, the reduce planes, the HC chain, the
        // GDN scratch) is persistently sized for the default 512-token
        // chunk; those pointers NEVER move while the arena is pinned - the
        // graphs bake them. When the planned chunk is larger, the FULL
        // buffers for that chunk are carved from the LENT cache tail
        // (moe_scratch_alloc, P6c) - never cudaMalloc, nothing is
        // allocated after the 44 GiB pin - and the backing pointers are
        // swapped for the duration of the prefill, then restored.
        // ws_region_bytes() is the exact count mirror of
        // ws_region_acquire() (Strata's bytes_needed/carve invariant;
        // prefill_region_selftest pins count == carved bytes, and that a
        // failed acquire restores every pointer and every segment cursor).
        // At T <= the persistent size every buffer already fits: both are
        // strict no-ops and the default path stays bit-identical.
        // ORDERING with the T6 borrow: forward.cpp rolls the cache tail
        // back (mark) for need = ws_region_bytes + moe_mmq_borrow_bytes,
        // THEN acquires the region (its bytes sit just above the mark),
        // then the MMQ borrows land above the region. moe_scratch_reset
        // rewinds to max(mark, region low-water) while a region is live,
        // so per-chunk MMQ re-borrow can never free region bytes. The
        // QSA planes are NOT region-swapped: qsa_reserve sized them to
        // the PLANNED chunk at startup (forward.cpp, P2.4b-era block)
        // and those pointers are stable.
        struct WsSwapRec { void* old_p; size_t old_c; void** pp; size_t* pc; };
        static std::vector<WsSwapRec> g_ws_sw;
        static void*   g_ws_dc_old_p = nullptr;   // d_cur is bounded by ints
        static int     g_ws_dc_old_T = 0;
        static bool    g_ws_dc_live = false;
        static float*  g_ws_gdn_old_scr = nullptr;  // GDN re-layout is special
        static int     g_ws_gdn_old_maxT = 0;
        static bool    g_ws_gdn_live = false;
        // Cursors as they were when the region was acquired (g_ws_used0 is
        // declared above, next to the borrow mark: moe_scratch_reset reads
        // it). ws_region_release rewinds to this snapshot, so repeated
        // acquire/borrow/release cycles re-carve the SAME bytes.
        static bool ws_region_live() {
            return !g_ws_sw.empty() || g_ws_dc_live || g_ws_gdn_live;
        }
        // A4 (Strata prefill.cpp:2688-2702): the region's sub-cursor
        // allocator. Each phase set gets its own WsSubCtx over the ONE
        // region block; the MQ taker takes through it instead of a second
        // moe_scratch_alloc bump. The cursor was sized by the count pass,
        // so it cannot run out.
        struct WsSubCtx { char* base; size_t off; };
        static void* ws_suballoc(size_t nb, void* ctx) {
            WsSubCtx* c = (WsSubCtx*)ctx;
            void* p = c->base + c->off;
            c->off += nb;
            return p;
        }
        static void ws_region_restore() {
            for (auto it = g_ws_sw.rbegin(); it != g_ws_sw.rend(); ++it) {
                *it->pp = it->old_p; *it->pc = it->old_c;
            }
            g_ws_sw.clear();
        }
        // One walk, two modes: acquire=false counts (bytes, aligned exactly
        // like moe_scratch_alloc), acquire=true carves and swaps. Counting
        // never allocates and never mutates any static.
        // A3 one-layout: the MMQ layout taker (moe_mmq_layer registers it).
        static MqRegionTaker g_mq_taker = nullptr;
        void mq_region_register(MqRegionTaker fn) { g_mq_taker = fn; }
        static bool ws_region_run(int T, int64_t E, int64_t FE, int64_t NU,
            int64_t max_kv, bool acquire, size_t* counted) {
            if (T <= 0 || E <= 0 || NU <= 0) return false;
            const size_t TT = (size_t)T;
            size_t bytes = 0;
            bool ok = true;
            // Slab rollback snapshot: the region is carved right after the
            // borrow mark, so a failed acquire rewinds every segment cursor
            // to these values - a failed acquire leaves NOTHING carved.
            std::vector<size_t> used0;
            size_t used0_sum = 0;
            if (acquire) for (auto& s : g_moe_segs) {
                used0.push_back(s.used); used0_sum += s.used;
            }
            auto one = [&](void** slot, size_t* pc, size_t n, size_t es) {
                if (!ok || n <= *pc) return;
                const size_t nb = (n * es + 255) & ~(size_t)255;   // as moe_scratch_alloc
                if (!acquire) { bytes += nb; return; }
                void* p = moe_scratch_alloc(nb);
                if (!p) { ok = false; return; }
                g_ws_sw.push_back({ *slot, *pc, slot, pc });
                *slot = p; *pc = n;
            };
            // gemm_t: X (fp16 ONLY - the fp32 original is a fixed 16 MB H2D
            // slice staging, never a T-sized buffer: Strata's layout has no
            // fp32 GEMM input, bytes_needed_impl:3547) and Y (fp32
            // accumulator). Cross-phase: kept OUTSIDE the region exactly as
            // Strata keeps GEMM_SCRATCH outside the layout.
            const size_t nx = TT * 10240ull, ny = 12288ull * TT;
            one((void**)&g_gtXf, &g_gtXfcap, nx, 2);
            one((void**)&g_gtY, &g_gtYcap, ny, 4);
            // Device residual chain: bounds are ints (g_dCurT), so d_cur is
            // swapped through its own record.
            if (g_dCur && (size_t)g_dCurT < TT) {
                const size_t nb = (TT * (size_t)E * 4 + 255) & ~(size_t)255;
                if (!acquire) bytes += nb;
                else if (ok) {
                    void* p = moe_scratch_alloc(nb);
                    if (!p) ok = false;
                    else {
                        g_ws_dc_old_p = g_dCur; g_ws_dc_old_T = g_dCurT;
                        g_ws_dc_live = true;
                        g_dCur = (float*)p; g_dCurT = T; g_dCurBytes = nb;
                        if (!g_dCurE) g_dCurE = (int)E;
                    }
                }
            }
            // ---- A4 SHARED PHASE REGION (Strata prefill.cpp:2679-2731):
            // ONE block sized as the MAX of the phase sets that never run
            // concurrently; each set is carved by its own sub-cursor from
            // the same base (their Alloc a/b/c/h). Sets:
            //   a: GDN scratch (one blob)   b: FA2 planes (Q/O/M/C/CO)
            //   c: HC chain (X/N/L/J/U/O)   d: MQ layout + reduce (rd*)
            // rd* lives on the MQ cursor: moe_reduce_kernel reads the MQ
            // Dm plane while writing rdA, so they must not alias.
            // A buffer whose persistent backing already fits is skipped in
            // BOTH passes - the T<=base arm stays a strict no-op (P11-B).
            auto nb_of = [](size_t n, size_t es) {
                return (n * es + 255) & ~(size_t)255;   // as moe_scratch_alloc
            };
            const size_t nq = TT * 12288ull;
            const int64_t kvm = (max_kv > 0 && max_kv < 32768) ? max_kv : 32768;
            size_t set_a = 0, set_b = 0, set_c = 0, set_d = 0;
            // Set b: FA2 planes (kvm clamped exactly as reserve_workspaces;
            // P9d.3 sparse planes only when that feature is armed).
            if (nq > g_faQc) set_b += nb_of(nq, 4);
            if (nq > g_faOc) set_b += nb_of(nq, 4);
            if (TT * (size_t)kvm > g_faMc) set_b += nb_of(TT * (size_t)kvm, 1);
            if (g_faC) {
                if (TT * 2051ull > g_faCc) set_b += nb_of(TT * 2051ull, 4);
                if (TT + 1ull > g_faCOc) set_b += nb_of(TT + 1ull, 4);
            }
            // Set c: HC chain (Wr = 4*E, lr = E, hcn = 64 - the same
            // reserve constants as the persistent backing).
            if (TT * 4ull * (size_t)E > g_htXc) set_c += nb_of(TT * 4ull * (size_t)E, 4);
            if (TT * 4ull * (size_t)E > g_htNc) set_c += nb_of(TT * 4ull * (size_t)E, 4);
            if (TT * (size_t)E > g_htLc) set_c += nb_of(TT * (size_t)E, 4);
            if (TT * 64ull > g_htJc) set_c += nb_of(TT * 64ull, 4);
            if (TT * 4ull * (size_t)E > g_htUc) set_c += nb_of(TT * 4ull * (size_t)E, 4);
            if (TT * (size_t)E > g_htOc) set_c += nb_of(TT * (size_t)E, 4);
            // GDN scratch: the layout is a pure function of TT; counting
            // sizes at TT then restores the persistent layout.
            if (g_gd.ok && (size_t)T > g_gd.maxT) {
                const int keepT = g_gd.maxT;
                gdn_dev_layout(TT);
                set_a = nb_of(g_gd.scr_elems, 4);
                gdn_dev_layout((size_t)keepT);
            }
            // A3 ONE layout: the MMQ group buffers belong to this chunk's
            // layout - Strata's bytes_needed counts them in the SAME sequence
            // relayout carves (prefill.cpp:1671 "the one device allocation
            // the layout buffers are carved from", :1882 "the one size used
            // by carve, bytes_needed_impl..."). Count mode only adds the
            // price; acquire mode carves them in this same pass and binds
            // them to moe_mmq_layer - no second borrower, no fragmentation.
            // Set d: MQ layout (ONLY through the taker - price == carve,
            // one order, no second borrower) + the reduce buffers.
            size_t mq_b = 0;
            if (g_mq_taker && FE > 0) {
                if (!g_mq_taker(T, E, FE, NU, false, &mq_b, nullptr, nullptr))
                    ok = false;
            }
            set_d = mq_b;
            if (TT * (size_t)E > g_rdAc) set_d += nb_of(TT * (size_t)E, 4);
            if (TT * (size_t)NU > g_rdRc) set_d += nb_of(TT * (size_t)NU, 8);
            if (TT * (size_t)NU > g_rdWc) set_d += nb_of(TT * (size_t)NU, 4);
            size_t region = set_a;
            if (set_b > region) region = set_b;
            if (set_c > region) region = set_c;
            if (set_d > region) region = set_d;
            if (!acquire) {
                bytes += region;   // the price: exactly what acquire carves
            } else if (region > 0 && ok) {
                void* rbase = moe_scratch_alloc(region);
                if (!rbase) ok = false;
                else {
                    bytes += region;
                    char* rb = (char*)rbase;
                    // bind(): the region-backed twin of one() - same swap
                    // record, pointer from the set cursor.
                    auto bind = [&](void** slot, size_t* pc, size_t n,
                                   size_t es, size_t& off) {
                        if (n <= *pc) return;
                        g_ws_sw.push_back({ *slot, *pc, slot, pc });
                        *slot = rb + off; *pc = n;
                        off += nb_of(n, es);
                    };
                    if (set_a > 0) {
                        g_ws_gdn_old_scr = g_gd.scr; g_ws_gdn_old_maxT = g_gd.maxT;
                        g_ws_gdn_live = true;
                        g_gd.scr = (float*)rb; g_gd.maxT = T;
                        gdn_dev_layout(TT);
                    }
                    size_t off_b = 0;
                    bind((void**)&g_faQ, &g_faQc, nq, 4, off_b);
                    bind((void**)&g_faO, &g_faOc, nq, 4, off_b);
                    bind((void**)&g_faM, &g_faMc, TT * (size_t)kvm, 1, off_b);
                    if (g_faC) {
                        bind((void**)&g_faC, &g_faCc, TT * 2051ull, 4, off_b);
                        bind((void**)&g_faCO, &g_faCOc, TT + 1ull, 4, off_b);
                    }
                    size_t off_c = 0;
                    bind((void**)&g_htX, &g_htXc, TT * 4ull * (size_t)E, 4, off_c);
                    bind((void**)&g_htN, &g_htNc, TT * 4ull * (size_t)E, 4, off_c);
                    bind((void**)&g_htL, &g_htLc, TT * (size_t)E, 4, off_c);
                    bind((void**)&g_htJ, &g_htJc, TT * 64ull, 4, off_c);
                    bind((void**)&g_htU, &g_htUc, TT * 4ull * (size_t)E, 4, off_c);
                    bind((void**)&g_htO, &g_htOc, TT * (size_t)E, 4, off_c);
                    WsSubCtx mq_ctx{ rb, 0 };
                    size_t mq_taken = 0;
                    if (g_mq_taker && FE > 0) {
                        if (!g_mq_taker(T, E, FE, NU, true, &mq_taken,
                                ws_suballoc, &mq_ctx)) ok = false;
                    }
                    size_t off_d = mq_ctx.off;
                    bind((void**)&g_rdA, &g_rdAc, TT * (size_t)E, 4, off_d);
                    bind((void**)&g_rdR, &g_rdRc, TT * (size_t)NU, 8, off_d);
                    bind((void**)&g_rdW, &g_rdWc, TT * (size_t)NU, 4, off_d);
                }
            }
            if (!ok) {
                // Capture the failed carve size BEFORE the rewind, then run
                // the COUNT for the same arguments on the restored state.
                // count != actual means the two paths diverge - that is the
                // A3 bug to find, and this line names it.
                size_t used_hi = 0, cap_hi = 0;
                moe_scratch_pool(used_hi, cap_hi);
                const size_t carved = used_hi - used0_sum;
                ws_region_restore();
                if (g_ws_dc_live) {
                    g_dCur = (float*)g_ws_dc_old_p; g_dCurT = g_ws_dc_old_T;
                    g_ws_dc_live = false;
                }
                if (g_ws_gdn_live) {
                    g_gd.scr = g_ws_gdn_old_scr; g_gd.maxT = g_ws_gdn_old_maxT;
                    gdn_dev_layout((size_t)g_ws_gdn_old_maxT);
                    g_ws_gdn_live = false;
                    // chainT graphs bake the swapped scr: drop the cache so
                    // the next prefill captures against the current backing.
                    for (auto& kv : g_gdcgT) if (kv.second.ex) cudaGraphExecDestroy(kv.second.ex);
                    g_gdcgT.clear();
                }
                for (size_t i = 0; i < g_moe_segs.size() && i < used0.size(); ++i)
                    g_moe_segs[i].used = used0[i];
                size_t cb = 0;
                ws_region_run(T, E, FE, NU, max_kv, false, &cb);
                fprintf(stderr, "ws region: acquire T=%d FAILED (slab full) - "
                    "carved %.1f MB, count %.1f MB, free at entry %.1f of "
                    "%.1f MB - restored\n", T, (double)carved / 1e6,
                    (double)cb / 1e6, (double)(cap_hi - used0_sum) / 1e6,
                    (double)cap_hi / 1e6);
            }
            // Success: keep the pre-acquire cursors for release, but ONLY
            // when bytes were actually carved (at T <= base nothing was
            // taken, and release must not rewind or bump the generation).
            if (ok && acquire) {
                bool carved = false;
                size_t carved_mb = 0;
                for (size_t i = 0; i < g_moe_segs.size() && i < used0.size(); ++i)
                    if (g_moe_segs[i].used != used0[i]) {
                        carved = true;
                        carved_mb += g_moe_segs[i].used - used0[i];
                    }
                if (carved) g_ws_used0 = std::move(used0);
                if (carved) {
                    size_t used_all = 0, cap_all = 0;
                    for (auto& s : g_moe_segs) { used_all += s.used; cap_all += MOE_SEG_SIZE; }
                    fprintf(stderr, "ws region: T=%d carved %.1f MB (region %.1f MB) "
                        "pool used %.1f of %.1f MB\n", T,
                        (double)carved_mb / 1e6, (double)bytes / 1e6,
                        (double)used_all / 1e6, (double)cap_all / 1e6);
                }
            }
            if (counted) *counted = bytes;
            return ok;
        }
        // The §6.4 scan's price for a chunk: exactly the bytes
        // ws_region_acquire would carve from the lent tail.
        size_t ws_region_bytes(int T, int64_t E, int64_t FE, int64_t NU, int64_t max_kv) {
            size_t b = 0;
            ws_region_run(T, E, FE, NU, max_kv, false, &b);
            return b;
        }
        // Swap in region buffers for a chunk of T tokens. The cache tail is
        // already rolled back (borrow mark set) by the caller; the region
        // lands just above it. Fail-closed: on failure everything is
        // already restored and no cursor moved.
        bool ws_region_acquire(int T, int64_t E, int64_t FE, int64_t NU, int64_t max_kv) {
            if (ws_region_live()) {
                fprintf(stderr, "ws region: acquire while a region is live - refused\n");
                return false;
            }
            return ws_region_run(T, E, FE, NU, max_kv, true, nullptr);
        }
        void ws_region_release() {
            if (!ws_region_live()) return;
            ws_region_restore();
            if (g_ws_dc_live) {
                g_dCur = (float*)g_ws_dc_old_p; g_dCurT = g_ws_dc_old_T;
                g_ws_dc_live = false;
            }
            if (g_ws_gdn_live) {
                g_gd.scr = g_ws_gdn_old_scr; g_gd.maxT = g_ws_gdn_old_maxT;
                gdn_dev_layout((size_t)g_ws_gdn_old_maxT);
                g_ws_gdn_live = false;
                // Same reason as in the failure path: cached chainT graphs
                // reference the region backing that is now dead. (The T=1
                // g_gdcg graphs bake the PERSISTENT scr restored here -
                // decode replays them unchanged, no rebuild needed.)
                for (auto& kv : g_gdcgT) if (kv.second.ex) cudaGraphExecDestroy(kv.second.ex);
                g_gdcgT.clear();
            }
            if (!g_ws_used0.empty()) {
                for (size_t i = 0; i < g_moe_segs.size() && i < g_ws_used0.size(); ++i)
                    g_moe_segs[i].used = g_ws_used0[i];
                g_ws_used0.clear();
                bool any = false;
                for (auto& s : g_moe_segs) if (s.used) { any = true; break; }
                g_moe_scratch_live = any;
                ++g_moe_gen;        // MMQ region holders re-borrow
                g_gl_ready = false;
            }
        }
        // Guard for other consumers: a region swap is in effect.
        bool ws_region_active() { return ws_region_live(); }
        // proves the ALLOCATOR half: after rolling the bump back to a freed
        // resident tail, (1) the tail is borrowable while the cache lives,
        // (2) moe_scratch_reset rewinds to the MARK (not zero) so a re-borrow
        // is POSITION-EXACT - refill re-uploads into the same slots, which is
        // what keeps the graph-MoE address tables valid across prompts, and
        // (3) unmarking restores the no-mark rule (cache owns the slab).
        bool moe_lend_selftest() {
            auto bad = [](const char* what) { fprintf(stderr, "moe lend selftest: FAIL %s\n", what); return false; };
            if (g_moe_segs.empty() && !moe_down_init(512ull << 20)) return bad("moe_down_init");
            if (g_moe_segs.size() < 2) return bad("slab segments");
            if (!moe_scratch_reset()) return bad("clean reset");
            const int64_t gb = 1 << 20, ub = 1 << 20, db = 1 << 19, gd = 256;
            int a_g, a_u, a_d, b_g, b_u, b_d, c_g, c_u, c_d;
            if (moe_down_alloc3(gb, ub, db, gd, &a_g, &a_u, &a_d) != 0) return bad("alloc A");
            if (moe_down_alloc3(gb, ub, db, gd, &b_g, &b_u, &b_d) != 0) return bad("alloc B");
            if (moe_down_alloc3(gb, ub, db, gd, &c_g, &c_u, &c_d) != 0) return bad("alloc C");
            const uint64_t a_addr = (uint64_t)g_moe_off[a_g];
            const uint64_t c_addr = (uint64_t)g_moe_off[c_g];
            // Lend: caller released C from its map; roll the bump back to C.
            if (!moe_slab_rollback(c_addr)) return bad("rollback");
            if (!moe_slab_marked()) return bad("mark not set");
            const uint64_t gen0 = moe_scratch_gen();
            void* p = moe_scratch_alloc(1 << 20);
            if (!p) return bad("borrow into lent tail");
            if ((uint64_t)p < c_addr) return bad("borrow below the mark base");
            if (!moe_scratch_reset()) return bad("marked rewind refused");
            if (moe_scratch_gen() == gen0) return bad("gen not bumped");
            void* q = moe_scratch_alloc(1 << 20);
            if (!q || (uint64_t)q != (uint64_t)p) return bad("rewind not position-exact");
            // Prompt end: unmark -> the no-mark rule (cache owns the slab).
            moe_slab_unmark();
            if (moe_slab_marked()) return bad("unmark failed");
            if (moe_scratch_reset()) return bad("reset must refuse after unmark");
            if ((uint64_t)g_moe_off[a_g] != a_addr) return bad("kept slot moved");
            if ((uint64_t)g_moe_off[c_g] != c_addr) return bad("lent slot moved");
            moe_slab_release();
            fprintf(stderr, "moe lend selftest: PASS\n");
            return true;
        }
        // ktest: the A3 lend->region scenario at the ENGINE's structure
        // (row 1.3 A3, run 8 failed this in vivo): kv stage borrows first,
        // the cache fills the slab, the prompt lends the tail above the
        // kept head and IMMEDIATELY carves the WHOLE chunk layout (ws +
        // MMQ through the registered taker) from that tail in ONE acquire.
        // Scaled to the 512 MB ktest slab (same segment count geometry,
        // same order), so the mechanism bug reproduces without the engine.
        bool moe_region_lend_scenario_selftest() {
            auto bad = [](const char* what) {
                fprintf(stderr, "region lend scenario: FAIL %s\n", what);
                return false; };
            struct Guard { ~Guard() {
                ws_region_release();
                if (moe_slab_marked()) moe_slab_unmark();
            } } guard;
            if (g_moe_segs.empty() && !moe_down_init(512ull << 20)) return bad("init");
            if (!moe_scratch_reset()) return bad("clean reset");   // no cache yet
            const int E = 2560; const int64_t FE = 640, NU = 10, KVM = 4096;
            // The taker: the region price/carve must include the MMQ layout
            // (moe_mmq_reserve registers it - engine order).
            if (!moe_mmq_reserve(E, FE)) return bad("mmq reserve (taker)");
            // 1. kv stage FIRST (engine order, before the fill).
            int k_g, k_u, k_d;
            if (moe_down_alloc3(14 << 20, 14 << 20, 16 << 10, 256, &k_g, &k_u, &k_d) != 0)
                return bad("kv borrow");
            // 2. the cache fills the slab (engine: 1278 pairs; here 100).
            const int NP = 100;
            std::vector<int> sg((size_t)NP), su((size_t)NP), sd((size_t)NP);
            for (int i = 0; i < NP; ++i)
                if (moe_down_alloc3(700000, 700000, 670000, 256,
                        &sg[(size_t)i], &su[(size_t)i],
                        &sd[(size_t)i]) != 0) return bad("pair fill");
            // 3. the lend: keep the 20 lowest-address pairs, roll back to
            // pair 20 (the engine's keep-128 + floor_addr).
            const uint64_t floor_addr = (uint64_t)g_moe_off[sg[20]];
            if (!moe_slab_rollback(floor_addr)) return bad("rollback");
            size_t used0 = 0, cap0 = 0;
            moe_scratch_pool(used0, cap0);
            if (used0 > (size_t)(28u << 20) + 21ull * 2100000ull)
                return bad("rollback left the tail resident");
            // 4. the region acquire: the WHOLE layout from the lent tail -
            // the run-8 failure point. T sized to the scaled free space.
            const int Tt = 448;
            const size_t price = ws_region_bytes(Tt, E, FE, NU, KVM);
            if (!price) return bad("price");
            if (price + (1u << 20) > cap0 - used0) return bad("scenario sizing");
            if (!ws_region_acquire(Tt, E, FE, NU, KVM)) {
                moe_scratch_segments();
                return bad("region acquire after lend");
            }
            // The MQ layout must be BOUND by the acquire (the walk never
            // allocates for a live region - the A3 invariant).
            int64_t mqT = 0;
            if (!moe_mmq_bound(&mqT) || mqT < Tt) return bad("layout not bound");
            ws_region_release();
            // 5. prompt end: rewind to the mark, unmark, free everything.
            if (!moe_scratch_reset()) return bad("rewind to mark");
            moe_slab_unmark();
            for (int i = 0; i < NP; ++i)
                moe_down_free3(sg[(size_t)i], su[(size_t)i],
                    sd[(size_t)i], 700000, 700000, 670000, 256);
            moe_down_free3(k_g, k_u, k_d, 14 << 20, 14 << 20, 16 << 10, 256);
            fprintf(stderr, "region lend scenario: PASS (layout %.0f MB from "
                "the tail, kept head %.0f MB)\n", (double)price / 1e6,
                (double)used0 / 1e6);
            return true;
        }
        // ktest: the region contract (fnx_ktest). Runs on a private 512 MB
        // slab (no model, no pin): count monotone; acquire swaps and the
        // swapped d_cur is usable and data-correct with bounds following the
        // swap; a failed acquire restores EVERY pointer and leaves the
        // cursors untouched; count == carve (the Strata invariant); and the
        // T6 composition: with a borrow mark set, moe_scratch_reset keeps
        // the region's bytes and frees only what sits above them.
        bool prefill_region_selftest() {
            auto bad = [](const char* what) { fprintf(stderr, "region selftest: FAIL %s\n", what); return false; };
            // Isolation: whatever a failing check leaves swapped is handed
            // back on scope exit (release is a strict no-op when inactive),
            // so the moe_lend_selftest that runs next sees a clean slab.
            struct Guard { ~Guard() { ws_region_release(); } } guard;
            if (g_moe_segs.empty() && !moe_down_init(512ull << 20)) return bad("moe_down_init");
            if (g_moe_segs.size() < 2) return bad("slab segments");
            if (!moe_scratch_reset()) return bad("scratch reset");
            const int E = 2560; const int64_t NU = 10; const int64_t KVM = 4096;
            // The d_cur swap needs a PERSISTENT d_cur smaller than the
            // region to prove the bounds follow the swap (the engine
            // reserves it at the default chunk; ktest sizes its own).
            // Reserve BEFORE counting: the d_cur plane is part of the
            // price once it exists (count == carve must include it).
            if (!d_cur_reserve(16, E)) return bad("d_cur_reserve");
            if (!d_cur_ptr(15)) return bad("d_cur reserve bounds");
            // FE=0: the selftest runs without an MMQ context (no taker);
            // the region contract itself is MMQ-independent.
            const size_t b128 = ws_region_bytes(128, E, 0, NU, KVM);
            if (!(ws_region_bytes(64, E, 0, NU, KVM) > 0 && b128 > ws_region_bytes(64, E, 0, NU, KVM)))
                return bad("count not monotone");
            if (d_cur_ptr(63)) return bad("d_cur bounds leaked");
            if (!ws_region_acquire(64, E, 0, NU, KVM)) return bad("acquire 64");
            if (!d_cur_ptr(63)) return bad("swapped d_cur bounds");
            {
                std::vector<float> h((size_t)E), g((size_t)E);
                for (int i = 0; i < E; ++i) h[i] = (float)(i % 977) * 0.25f;
                if (!d_cur_upload(63, h.data())) return bad("upload region d_cur");
                if (cudaMemcpy(g.data(), d_cur_ptr(63), (size_t)E * 4,
                        cudaMemcpyDeviceToHost) != cudaSuccess) return bad("read region d_cur");
                for (int i = 0; i < E; ++i) if (g[i] != h[i]) return bad("region d_cur data");
            }
            ws_region_release();
            if (d_cur_ptr(63)) return bad("release did not restore bounds");
            if (!moe_scratch_reset()) return bad("reset");
            // A failed acquire must leave nothing swapped and no cursor moved.
            {
                const size_t fill = MOE_SEG_SIZE - 64;
                const size_t fill_r = (fill + 255) & ~(size_t)255;   // moe_scratch_alloc rounds up
                for (size_t i = 0; i < g_moe_segs.size(); ++i)
                    if (!moe_scratch_alloc(fill)) return bad("fill seg");
                if (ws_region_acquire(128, E, 0, NU, KVM)) { ws_region_release(); return bad("acquire should fail"); }
                if (d_cur_ptr(63)) return bad("failed acquire left a swap");
                if (!d_cur_ptr(15)) return bad("failed acquire lost the persistent d_cur");
                for (auto& s : g_moe_segs) if (s.used != fill_r) return bad("failed acquire moved cursor");
                if (!moe_scratch_reset()) return bad("reset after fail");
            }
            // count == carve.
            {
                if (!ws_region_acquire(128, E, 0, NU, KVM)) return bad("acquire 128");
                size_t used = 0; for (auto& s : g_moe_segs) used += s.used;
                if (used != b128) { ws_region_release();
                    fprintf(stderr, "region selftest: FAIL count != carve: used=%zu counted=%zu\n", used, b128);
                    return bad("count != carve"); }
                ws_region_release();
                size_t used2 = 0; for (auto& s : g_moe_segs) used2 += s.used;
                if (used2 != 0) return bad("release did not rewind");
            }
            // T6 composition: mark below, region above; a reset frees only
            // what sits above the region's low-water.
            {
                if (!moe_slab_rollback((uint64_t)g_moe_segs[0].ptr)) return bad("mark");
                if (!moe_scratch_alloc(1 << 20)) return bad("pre-region scratch");
                const size_t preA = g_moe_segs[0].used;   // region low-water
                if (!ws_region_acquire(128, E, 0, NU, KVM)) return bad("acquire over mark");
                if (g_moe_segs[0].used <= preA) return bad("acquire carved nothing");
                if (!moe_scratch_alloc(1 << 20)) return bad("mmq above region");
                if (!moe_scratch_reset()) return bad("reset above region");
                // The marked re-borrow rewind frees the MMQ bytes but STOPS
                // at the region's low-water = the pre-acquire cursor.
                if (g_moe_segs[0].used != preA)
                    return bad("reset did not stop at the region low-water");
                // Release hands the REGION bytes back (same low-water); the
                // pre-region alloc is not region bytes and stays held until
                // the next marked reset, which then reaches the mark.
                ws_region_release();
                if (g_moe_segs[0].used != preA) return bad("release left bytes");
                if (!moe_scratch_reset()) return bad("final reset");
                if (g_moe_segs[0].used != 0) return bad("marked reset must reach the mark");
                g_moe_marked = false; g_moe_mark_used.clear();
            }
            fprintf(stderr, "region selftest: PASS\n");
            return true;
        }
        // ---- P2.4b: pinned host staging for the PLANNED chunk ----------------
        // The device T-scaled ws is reserved once at the PLANNED chunk
        // (P2 rework); the PINNED host staging (ht_host, fa_host, GDN
        // pin_in/pin_out) is cudaHostAlloc'd outside that reserve, so it
        // must be sized to the same planned chunk here.
        // forward.cpp calls this ONCE per run right after the chunk plan
        // is decided and before the arena cudaHostRegister. Sized to the
        // ceiling at startup instead, the pinned buffers ate 0.42 GB of the
        // WDDM pin budget, the arena pin target dropped 43.97 -> 43.55 GiB
        // and prefill lost 7% (measured 2026-12-29) - so only the planned
        // chunk is paid for. Grow-only; a smaller rows is a no-op.
        bool reserve_pinned_staging(int64_t E, int rows) {
            if (E <= 0 || rows <= 0) return false;
            if (g_ws_pinned) { ws_refused("pinned staging"); return false; }
            const size_t TT = (size_t)rows;
            if (!fa_host(TT * 12288ull)) return false;   // Hkv4 GRP12 DH256, as fa2 reserve
            // gt Hy: the pinned landing of the GEMM-T epilogue (nh = 16384
            // floats/row - same formula as reserve_workspaces). The device
            // X/Y/Xf/W args use the reserve minimums, which the reserved
            // 512-arm caps already satisfy, so only Hy can grow here.
            if (!gt_buf(31457280u, 3145728u, 6291456u, 16384ull * TT)) return false;
            if (!ht_host(g_htHx, g_htHxc, TT * 4ull * (size_t)E)) return false;
            if (!ht_host(g_htHy, g_htHyc, TT * ((size_t)E + 64ull))) return false;
            if (g_gd.ok && TT > g_gd.pin_rows) {
                // Re-alloc both pins together; the per-layer slots keep
                // their [maxT..maxT+n) offsets, still inside the new rows.
                cudaFreeHost(g_gd.pin_in); cudaFreeHost(g_gd.pin_out);
                g_gd.pin_in = g_gd.pin_out = nullptr;
                const bool ok =
                    cudaHostAlloc(&g_gd.pin_in, (TT + g_gd.n) * (size_t)(2 * g_gd.Hv) * 4,
                        cudaHostAllocDefault) == cudaSuccess
                    && cudaHostAlloc(&g_gd.pin_out, (TT + g_gd.n) * (size_t)g_gd.inner * 4,
                        cudaHostAllocDefault) == cudaSuccess;
                if (!ok) {
                    cudaGetLastError();
                    fprintf(stderr, "pinned staging: gdn pin grow to %d FAILED\n", rows);
                    return false;
                }
                g_gd.pin_rows = TT;
            }
            return true;
        }
        bool reserve_workspaces(int64_t E, int64_t FE, int64_t NU,
            int maxT, int64_t max_kv, const MgInit* mg) {
            if (maxT <= 0 || max_kv <= 0) return false;
            if (!nat_init())  return false;   // stream + g_natX/g_natY
            // cudaDeviceSetLimit REALLOCATES the per-thread stack backing store.
            // It ran unchecked at forward_run entry -- the FIRST CUDA call after
            // the pin -- and a failure there latches a sticky OOM that every
            // later copy/launch then reports.
            if (cudaDeviceSetLimit(cudaLimitStackSize, 0) != cudaSuccess) {
                cudaGetLastError(); return false;
            }
            if (!ev_pool_init(8)) return false;        // events are driver allocs
            vram_mark("rw: after ev_pool_init");
            // P9a gate. Default ON while the transform is new; FNX_FWHT_CHECK=0
            // skips it once proven. ~2 ms: 16 rows x 65536 host MACs.
            {
                static const bool chk = [] {
                    const char* e = getenv("FNX_FWHT_CHECK");
                    return !(e && e[0] == '0');
                    }();
                if (chk && !fwht256_selftest()) return false;
            }
            if (!probe_buf(2ull << 20)) return false;  // h2d probe destination
            if (!tune_buf())  return false;   // 2 * NAT_PREALLOC * 4
            if (!as_ensure()) return false;   // async submit pinned pair
            if (!ag_ensure()) return false;   // async group pinned pair
            if (!hd_ensure()) return false;   // HC dev, fixed HD_* sizes
            if (!rc_ensure()) return false;   // P11-D D2 device residual chain
            db_init_all();                    // P11-D D3c (mapped pinned, pre-pin only)
            // D10b: step control plane + L5 parameter map. Every pinned
            // allocation must be created HERE: after the arena's
            // cudaHostRegister even a 2 KB cudaHostAlloc fails on this box
            // and the failure corrupts the engine (p11d10g: walk refused at
            // L0, code=12). step_mapped_init / step_go_init / step_out_init
            // were lazily called at decode entry before this fix.
            if (!step_mapped_init()) return false;
            if (!step_go_init()) return false;
            if (!step_out_init()) return false;
            // D10b: the two lazy pinned allocs that used to fail silently
            // post-pin and quietly disable their feature (the logs never
            // checked): the device residual chain's injection pin and the
            // sampler's top-1 pin. Pre-create them like everything else.
            rc_inj_pin_ensure();
            top1_ready();
            // P11-G2b: these two were dropped from the reserve list while the
            // Lazy_Allocs inventory drifted. Both do pinned/host allocs on FIRST USE:
            // pin_xy = g_pinX/g_pinY (1 MB pinned pair), router_ensure =
            // 3 cudaMalloc + 2 cudaHostAlloc for the device router. The
            // token capture at the first decode token hit the router one
            // ("graph-moe: device router refused L0"). Pre-size both HERE.
            if (!pin_xy(NAT_PREALLOC, NAT_PREALLOC)) return false;
            if (!router_ensure()) return false;

            // multi-column scratch: mt_buf(TILE*C, TILE*sumrows), TILE <= 64.
            // Sized for the P10e 2-deep pipeline (2 * per-tile buffers) plus
            // the pinned D2H sink, so the first prefill never allocates.
            if (!mt_buf((size_t)64 * 10240, (size_t)64 * 16384)) return false;
            if (!mt_stage((size_t)64 * 16384 * 2)) return false;
            vram_mark("rw: after fixed bufs + mt_buf");

            // gemm_t. Floors from native_gemm_t; documented real maxima are
            // maxrows 12288 / C 2560 -> 31.46M weights, HC down/inject
            // (P11-A) C = Wr = hc*E = 10240, landing sumrows 16384.
            {
                const size_t nw = (size_t)12288 * 2560;
                const size_t nx = (size_t)maxT * 10240;
                const size_t ny = (size_t)12288 * (size_t)maxT;
                const size_t nh = (size_t)16384 * (size_t)maxT;
                // Element counts, NOT bytes -- the mark delta gives the bytes.
                fprintf(stderr, "gt_buf: maxT=%lld elems W=%zu X=%zu Y=%zu H=%zu\n",
                    (long long)maxT, nw, nx, ny, nh);
                vram_mark("before gt_buf");
                if (!gt_buf(nw < 31457280u ? 31457280u : nw,
                    nx < 3145728u ? 3145728u : nx,
                    ny < 6291456u ? 6291456u : ny,
                    nh < 8388608u ? 8388608u : nh)) return false;
                vram_mark("after gt_buf");
                // cublasCreate allocates its own workspace -- post-pin it fails.
                if (!g_gt_cublas) {
                    if (cublasCreate(&g_gt_cublas) != CUBLAS_STATUS_SUCCESS) {
                        g_gt_cublas = nullptr; return false;
                    }
                }
                if (cublasSetStream(g_gt_cublas, g_natS) != CUBLAS_STATUS_SUCCESS) return false;
            }

            // MoE x4 staging + h/o/y. cap grows to T*NU so a layer is one submit.
            if (!moe_pin_ensure(E, FE, (int64_t)maxT,
                (int)((size_t)maxT * (size_t)NU))) return false;
            vram_mark("rw: after moe_pin_ensure");

            // P11-G token graph: device plan, residency tables, staging
            // regions, mailbox and the selftest row - reserved HERE like
            // everything else. mg_init is idempotent; the MoE cache build
            // only arms the tables afterwards.
            if (mg) {
                std::string mge;
                if (!mg_init(*mg, mge)) {
                    fprintf(stderr, "rw: mg_init refused (%s)\n", mge.c_str());
                    return false;
                }
                vram_mark("rw: after mg_init");
            }

            // MoE batch submit scratch (inline alloc in moe_gu_batch_submit).
            {
                const size_t nx = (size_t)MOE_MAX_BATCH * (size_t)E;
                const size_t ny = (size_t)MOE_MAX_BATCH * (size_t)FE;
                if (nx > g_moe_bxcap) {
                    if (g_moe_bx) { cudaFree(g_moe_bx); g_moe_bx = nullptr; g_moe_bxcap = 0; }
                    if (cudaMalloc(&g_moe_bx, nx * 4) != cudaSuccess) { cudaGetLastError(); return false; }
                    g_moe_bxcap = nx;
                }
                if (ny > g_moe_bycap) {
                    if (g_moe_by) { cudaFree(g_moe_by); g_moe_by = nullptr; g_moe_bycap = 0; }
                    if (cudaMalloc(&g_moe_by, ny * 4) != cudaSuccess) { cudaGetLastError(); return false; }
                    g_moe_bycap = ny;
                }
            }
            vram_mark("rw: after moe batch scratch");

            // FA2 attention: nq = T*Hq*DH, nk = n_kv*Hkv*DH, nm = T*n_kv,
            // with DH=256 and Hq=Hkv*12 (asserted at the fa2 entry). Hkv=4 is
            // CONSERVATIVE -- over-reserving is cheap and never under-reserves.
            // K8/V8 are only touched when kv_q8 is enabled (P9); not reserved.
            {
                const size_t Hkv = 4, DH = 256, GRP = 12;
                const size_t nq = (size_t)maxT * Hkv * GRP * DH;
                // P9: Q8 is the production KV format, so K8/V8 must be reserved
                // HERE -- they were being allocated lazily by fa2_prefill_q8
                // AFTER the 44 GiB pin, which is the failure mode this whole
                // function exists to prevent. 544 B is OUR row size (Hkv 2 x
                // Dh 256); any other geometry grows fa_buf and fails closed.
                const size_t rb = 544;
                const size_t nk8 = (size_t)max_kv * rb;
                // fp32 K/V serve only the spike and fa2_prefill with kv_q8 OFF.
                // At max_kv 262144 they would be 1073 MB EACH and are never
                // read under Q8. Bound them; fp32 long context is unsupported.
                const int64_t kv32 = std::min<int64_t>(max_kv, 4096);
                const size_t nk = (size_t)kv32 * Hkv * DH;
                // The mask is read only by DENSE prefill -- sparse never
                // uploads it. Bound the dense fallback window likewise.
                const int64_t kvm = std::min<int64_t>(max_kv, 32768);
                const size_t nm = (size_t)maxT * (size_t)kvm;
                if (!fa_buf(g_faQ, g_faQc, nq) || !fa_buf(g_faK, g_faKc, nk) ||
                    !fa_buf(g_faV, g_faVc, nk) || !fa_buf(g_faO, g_faOc, nq) ||
                    !fa_buf(g_faK8, g_faK8c, nk8) || !fa_buf(g_faV8, g_faV8c, nk8) ||
                    !fa_buf(g_faM, g_faMc, nm) || !fa_host(nq)) return false;
                fprintf(stderr, "fa2: maxT=%lld max_kv=%lld nq=%zu nk8=%zu nk=%zu nm=%zu\n",
                    (long long)maxT, (long long)max_kv, nq, nk8, nk, nm);
            }
            // P9b split partials: 64 splits x Hq 24 x 256 = 1.57 MB. Reserved
            // here because a post-pin cudaMalloc fails on this box.
            if (!fa2_decode_reserve(24, 64)) return false;
            // P10a: device-resident residual. Taken from REST, not the expert cache.
            {
                const size_t nb = (size_t)maxT * (size_t)E * 4;
                if (cudaMalloc(&g_dCur, nb) != cudaSuccess) {
                    cudaGetLastError(); return false;
                }
                g_dCurT = maxT; g_dCurE = (int)E;
                cudaMemset(g_dCur, 0, nb);
                vram_mark("rw: after d_cur");
            }
            // P9c window. OUR geometry: 12 QSA layers, Hkv 2 x Dh 256 ->
            // kv_dim 512 -> 544 B/row, 4096 cells = 53.5 MB. The slab ceiling
            // absorbs it (ceil 9.86 and ceil 9.66 both give 10 segs), so the
            // expert count is unchanged. kv_dev_ptr returns nullptr for any
            // other geometry -- fail-closed, the caller keeps the bulk path.
            if (!kv_dev_reserve(12, 4096, 544)) return false;
            // P9c: sized for MAX VERIFY WIDTH, not T=1 (plan 7c.12). Per query
            // the selected set is <= 2051 cells at ANY context (dense_exact
            // caps at 2051; above it top_cells + n_tail <= 2048+3). Width 12 is
            // Strata's largest graph width. 12 x 2051 x 544 x 2 = 26.78 MB
            // device + the same pinned host. Constant at any context.
            // The T=1 consumer uses offset 0; the verify-width consumer lands
            // with P10 and slices [w*2051, (w+1)*2051) per query.
            if (!kv_stage_reserve(12 * 2051, 544)) return false;
            // P9d.3: gate first, reserve only on PASS. A failed gate leaves
            // g_faC null, so fa2_prefill_sparse refuses and dense is used.
            // P2-rework fix (2026-12-29): sized to maxT = the PLANNED chunk.
            // The hardcoded 512 made fa2_prefill_sparse refuse at any chunk
            // above 512 (T+1 > g_faCOc) - the dense fallback showed up in
            // the 18:34 test_long log. ws_region_bytes counts these planes
            // at maxT whenever g_faC is armed, so the mirror and the
            // reservation must agree.
            if (fa2_sel_selftest() && !fa2_sel_reserve(maxT, 2051)) return false;
            g_fa2_dev_ok = fa2_dev_selftest() ? 1 : 0;
            vram_mark("rw: after FA2 + decode partials");

            // P9d two-pass top-k gate. Nothing consumes tau until this passes.
            if (!qsa_tau_selftest()) return false;
            if (!qsa_pick_selftest()) return false;
            // P11-D: device-scalar QSA arm. Fail-closed: the selftest result
            // gates the consumer, which falls back to the argument path.
            g_qsa_dev_ok = qsa_dev_selftest();
            // P11-D D10a-1 / rebuild: device pool mirror sized from the
            // reserve ctx (rows = max_kv/QPL_KP + 1). 262K rows cost
            // ~335 MB of device and would take it out of the expert slab,
            // so the default cap covers the 36K-class graph tests;
            // FNX_QSA_ROWS raises it explicitly when the fa2 window scales.
            // Above the cap the consumer falls back to the H2D arm.
            if (g_qsa_dev_ok) {
                int64_t rows64 = (max_kv > 0 ? max_kv : 4096) / QPL_KP + 1;
                if (const char* e = getenv("FNX_QSA_ROWS")) {
                    const long v = atol(e);
                    if (v >= 2) rows64 = v;
                }
                const int64_t rowsCap = 9216;         // 36,864 tokens
                if (rows64 > rowsCap) rows64 = rowsCap;
                if (qsa_pool_reserve(12, (int)rows64)) {
                g_qplSelfOk = qsa_pool_selftest() && qsa_idx_dev_selftest();
                // P11-D D10b: device mask. Separate flag: a failure here
                // must not disable the chain, it only keeps the host mask.
                g_qsMaskOk = g_qplSelfOk && qsa_mask_dev_selftest();
                printf("  qsa mask dev selftest: %s (8 ranks)\n",
                    g_qsMaskOk ? "PASS" : "FAIL");
                }
            }
            if (!gemv_q6kMC_selftest()) return false;
            if (!gemv_q8MC_selftest()) return false;
            if (!gemv_q5MC_selftest()) return false;
            // QSA pool scoring: nq = n_head*dim, nk = n_vis*dim, ns = n_vis,
            // n_vis = pool rows = ctx/QPL_KP + 1. The old fixed 2048 grew
            // inside decode at any ctx > 8K (post-pin lazy allocation,
            // docs/Lazy_Allocs.md). Size everything from the reserve ctx:
            // 262K -> ns 262 KB, nk 33.5 MB. g_qsI/g_qsT2/g_qsS2 and the
            // mask bitmap (g_qsBM, g_faM) get the same treatment; mask_dev
            // caps np/nv at 65536, faM covers the full ctx with the
            // slack() rounding the runtime requests.
            {
                const size_t n_head = 32, dim = 128;
                const int64_t ctx = (max_kv > 0 ? max_kv : 262144);
                const size_t n_vis = (size_t)ctx / QPL_KP + 1;
                const size_t nq = n_head * dim, nk = n_vis * dim, ns = n_vis;
                if (!qs_buf(g_qsQ, g_qsQc, nq) || !qs_buf(g_qsK, g_qsKc, nk) ||
                    !qs_buf(g_qsS, g_qsSc, ns) ||
                    !qs_buf(g_qsS2, g_qsS2c, ns) ||
                    !qs_buf(g_qsT2, g_qsT2c, ns > (size_t)maxT ? ns : (size_t)maxT) ||
                    !qs_buf(g_qsI, g_qsIc, 65536) ||
                    !qs_host(ns + 65536)) return false;
                // g_faM and fa_host are already sized by the fa2 block above
                // (nm = maxT*max_kv covers the mask's n_kv). Only the pick
                // bitmap belongs here.
                const size_t bm = (65536u + 4095u) & ~4095u;
                if (!fa_buf(g_qsBM, g_qsBMc, bm * 2u)) return false;
            }
            vram_mark("rw: after QSA scoring");

            // HC T-batched chain (native_hc_mix_T). nX = T*Wr, nL = T*lr,
            // nJ = T*hc, nO = T*E; host lands nX and nO+nJ.
            // Wr = HC*E with HC=4 (log: hc=4 W=10240). lr and hc are bounded
            // CONSERVATIVELY by E and 64 -- over-reserving costs ~20 MB and
            // can never under-reserve.
            {
                const size_t Wr = 4 * (size_t)E;
                const size_t lr = (size_t)E;
                const size_t hcn = 64;
                const size_t nX = (size_t)maxT * Wr;
                const size_t nL = (size_t)maxT * lr;
                const size_t nJ = (size_t)maxT * hcn;
                const size_t nO = (size_t)maxT * (size_t)E;
                if (!ht_dev(g_htX, g_htXc, nX) || !ht_dev(g_htN, g_htNc, nX) ||
                    !ht_dev(g_htL, g_htLc, nL) || !ht_dev(g_htJ, g_htJc, nJ) ||
                    !ht_dev(g_htU, g_htUc, nX) || !ht_dev(g_htO, g_htOc, nO) ||
                    !ht_host(g_htHx, g_htHxc, nX) ||
                    !ht_host(g_htHy, g_htHyc, nO + nJ)) return false;
            }

            // P11-H: verify-window graph buffers are reserved HERE, never
            // on the first window call (coding_rules: reserves happen in
            // reserve_workspaces only; a post-pin allocation corrupts the
            // graph silently - measured with the capture-time NaN flag).
            // P11-H is gated OFF by default (owner decision 2026-12-25);
            // these debug buffers exist only for the FNX_VW_DUMP/FNX_VW_NAN
            // tooling, so they are reserved only when that env is set.
            if (getenv("FNX_VW_DUMP") || getenv("FNX_VW_NAN")) {
                if (!vw_nan_reserve()) return false;
                if (!vw_hash_reserve((int)E)) return false;
            }
            if (!g_rdev_reserve()) return false;

            // §23 row 1.2: create the mmq Context and warm its stream-k fixup
            // pool NOW - a cudaMalloc after the 44 GiB arena pin can fail. Not
            // fatal: the WMMA grouped path stays available. FNX_MQ=0 opts out.
            const char* mqenv = getenv("FNX_MQ");
            if (!mqenv || *mqenv != '0') {
                // type ids are GGUF/ggml enum values (fixture: 18=IQ3_XXS, 20=IQ4_NL)
                if (moe_mmq_supported(18, 20, E, FE)) {
                    if (!moe_mmq_reserve(E, FE)) fprintf(stderr, "cuda: moe_mmq_reserve FAILED (mmq off)\n");
                }
            }

            probe_state("reserve_workspaces end (PRE-pin)");
            fprintf(stderr, "cuda: workspaces reserved maxT=%d max_kv=%lld "
                "(E=%lld FE=%lld NU=%lld)\n", maxT, (long long)max_kv,
                (long long)E, (long long)FE, (long long)NU);
            return true;
        }

        // ---- P5a: MoE router on device ----
        // Port of Strata router_top10_kernel (bit-exact to CPU softmax+partial_sort).
        // 512 experts, top-10, 256 threads. Smem: 512 (taken) + 4096 (s_ex) + 2048 (s_p) = 6656 bytes.
        static constexpr int RT_NT = 256;
        static constexpr int RT_N = 512;
        static constexpr int RT_K = 10;

        __global__ void fnx_router_top10_kernel(const float* __restrict__ logits,
            int* __restrict__ ids, float* __restrict__ weights) {
            extern __shared__ unsigned char s_raw[];
            const size_t taken_bytes = ((size_t)RT_N + 15u) & ~(size_t)15u;
            unsigned char* s_taken = s_raw;
            double* s_ex = (double*)(s_raw + taken_bytes);
            __shared__ float s_red[RT_NT / 32];
            __shared__ int s_rid[RT_NT / 32];
            __shared__ double s_sum;

            const int tid = threadIdx.x;
            const float* l = logits;

            // max via fmaxf tree (exact, order-independent)
            float mx = -INFINITY;
            for (int e = tid; e < RT_N; e += RT_NT) mx = fmaxf(mx, l[e]);
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
            if ((tid & 31) == 0) s_red[tid >> 5] = mx;
            __syncthreads();
            if (tid < 32) {
                const int nw = RT_NT / 32;
                float v = (tid < nw) ? s_red[tid] : -INFINITY;
                for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
                if (tid == 0) s_red[0] = v;
            }
            __syncthreads();
            mx = s_red[0];

            // exp in double, parallel
            for (int e = tid; e < RT_N; e += RT_NT) s_ex[e] = exp((double)l[e] - (double)mx);
            __syncthreads();

            // sum on one thread (matches CPU reference)
            if (tid == 0) {
                double sum = 0.0;
                for (int e = 0; e < RT_N; ++e) sum += s_ex[e];
                s_sum = sum;
            }
            __syncthreads();
            const float inv = (float)(1.0 / s_sum);

            // probabilities once
            float* s_p = (float*)(s_ex + RT_N);
            for (int e = tid; e < RT_N; e += RT_NT) s_p[e] = (float)(s_ex[e] * inv);
            __syncthreads();

            // k passes of argmax, strict > keeps lowest index on tie
            for (int e = tid; e < RT_N; e += RT_NT) s_taken[e] = 0;
            __syncthreads();

            for (int i = 0; i < RT_K; ++i) {
                float bv = -INFINITY;
                int bi = RT_N;
                for (int e = tid; e < RT_N; e += RT_NT) {
                    if (s_taken[e]) continue;
                    const float pe = s_p[e];
                    if (pe > bv) { bv = pe; bi = e; }
                }
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                    const int oi = __shfl_down_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if ((tid & 31) == 0) { s_red[tid >> 5] = bv; s_rid[tid >> 5] = bi; }
                __syncthreads();
                if (tid < 32) {
                    const int nw = RT_NT / 32;
                    float v = (tid < nw) ? s_red[tid] : -INFINITY;
                    int ix = (tid < nw) ? s_rid[tid] : RT_N;
                    for (int off = 16; off > 0; off >>= 1) {
                        const float ov = __shfl_down_sync(0xffffffffu, v, off);
                        const int oi = __shfl_down_sync(0xffffffffu, ix, off);
                        if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
                    }
                    if (tid == 0 && ix < RT_N) {
                        ids[i] = ix;
                        weights[i] = v;
                        s_taken[ix] = 1;
                    }
                }
                __syncthreads();
            }

            // renormalize with 2^-14 clamp
            if (tid == 0) {
                double s = 0.0;
                for (int i = 0; i < RT_K; ++i) s += (double)weights[i];
                const double sc = fmax(s, 6.103515625e-05);
                for (int i = 0; i < RT_K; ++i) weights[i] = (float)((double)weights[i] / sc);
            }
        }

        static float* g_rt_d_logits = nullptr;
        static int* g_rt_d_ids = nullptr;
        static float* g_rt_d_weights = nullptr;
        static bool g_rt_ready = false;

        // P10a: fixed pinned staging + ONE graph for all 48 layers. Same pattern
        // as the HC device chain (g_hdHx/g_hdHy + cudaGraphUpload once).
        static float* g_rtHx = nullptr;   // pinned in:  RT_N floats
        static float* g_rtHy = nullptr;   // pinned out: RT_K ids + RT_K weights
        static cudaGraphExec_t g_rtEx = nullptr;
        static int64_t  g_rt_replays = 0, g_rt_graphs = 0;
        static uint64_t g_rt_launch_ns = 0;

        static bool rt_graph_wanted() {
            static int v = -1;
            if (v < 0) { const char* e = getenv("FNX_RT_GRAPH"); v = (e && e[0] == '0') ? 0 : 1; }
            return v != 0;
        }

        static bool router_ensure() {
            if (g_rt_ready) return true;
            if (cudaMalloc(&g_rt_d_logits, RT_N * 4) != cudaSuccess) { cudaGetLastError(); return false; }
            if (cudaMalloc(&g_rt_d_ids, RT_K * 4) != cudaSuccess) { cudaGetLastError(); return false; }
            if (cudaMalloc(&g_rt_d_weights, RT_K * 4) != cudaSuccess) { cudaGetLastError(); return false; }
            if (cudaHostAlloc(&g_rtHx, RT_N * 4, cudaHostAllocDefault) != cudaSuccess) {
                cudaGetLastError(); g_rtHx = nullptr; return false;
            }
            if (cudaHostAlloc(&g_rtHy, 2 * RT_K * 4, cudaHostAllocDefault) != cudaSuccess) {
                cudaGetLastError(); g_rtHy = nullptr; return false;
            }
            g_rt_ready = true;
            return true;
        }

        static void rt_tail(size_t smem);
        // P11-H: row-slice wrapper. The verify window runs T rows; each row's
        // router writes its own id/weight slice. No host mirror, no graph -
        // the window publishes through its own doorbell kernel.
        bool native_router_top10_row(const float* d_logits, int32_t* d_ids,
            float* d_weights) {
            if (!g_natS || !d_logits || !d_ids || !d_weights) return false;
            const size_t smem = 512 + RT_N * 8 + RT_N * 4;
            fnx_router_top10_kernel << <1, RT_NT, smem, g_natS >> > (
                d_logits, (int*)d_ids, d_weights);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            return true;
        }
        // The captured body. NO sync, NO allocation, fixed addresses only.
        // Device-fed head node (C2): logits come from a device buffer, for the
        // step graph where no host row exists at record time. The D2H mirror
        // to g_rtHy + publish are identical to rt_enqueue.
        static bool rt_enqueue_dev(const float* d_logits, size_t smem) {
            if (cudaMemcpyAsync(g_rt_d_logits, d_logits, RT_N * 4,
                cudaMemcpyDeviceToDevice, g_natS) != cudaSuccess) return false;
            rt_tail(smem);
            return true;
        }
        static void rt_tail(size_t smem) {
            fnx_router_top10_kernel << <1, RT_NT, smem, g_natS >> > (
                g_rt_d_logits, g_rt_d_ids, g_rt_d_weights);
            cudaMemcpyAsync(g_rtHy, g_rt_d_ids, RT_K * 4, cudaMemcpyDeviceToHost, g_natS);
            cudaMemcpyAsync(g_rtHy + RT_K, g_rt_d_weights, RT_K * 4, cudaMemcpyDeviceToHost, g_natS);
            // D3c: same protocol as the mix graphs - publish after both D2H
            // edges; the caller's wait proves the ids/weights mirror is set.
            if (db_wanted() && g_rt_db.mapped) doorbell_publish(g_rt_db.d_seq, g_natS);
        }
        static void rt_enqueue(size_t smem) {
            cudaMemcpyAsync(g_rt_d_logits, g_rtHx, RT_N * 4, cudaMemcpyHostToDevice, g_natS);
            rt_tail(smem);
        }

        // P11-G: the graph MoE planner reads the rt graph's device outputs.
        const int32_t* native_router_dev_ids() { return g_rt_d_ids; }
        const float* native_router_dev_weights() { return g_rt_d_weights; }
        // C2 walk entry: record the router body fed from device logits.
        bool native_router_top10_dev(const float* d_logits) {
            if (!router_ensure()) return false;
            const size_t smem = 512 + RT_N * 8 + RT_N * 4;  // same as host path
            return rt_enqueue_dev(d_logits, smem);
        }

        bool native_router_top10(const float* h_logits, int32_t* h_ids, float* h_weights) {
            // D10b: the rt graph launches on g_natS, which the whole-step graph
            // owns; both graph phases decline this host-fed path. During graph
            // service the caller takes the bit-exact host softmax/top-10 branch.
            if (g_step_cap || g_step_svc) return false;
            if (!router_ensure()) return false;
            if (!g_natS) return false;
            const size_t smem = 512 + RT_N * 8 + RT_N * 4;  // taken + s_ex + s_p

            if (rt_graph_wanted() && g_rtHx && g_rtHy) {
                if (!g_rtEx) {
                    // Capture on g_natS itself, ThreadLocal, then upload ONCE.
                    // Zero the device input first: capture must not read
                    // uninitialized memory (HC's hd_seed_xn lesson).
                    cudaMemsetAsync(g_rt_d_logits, 0, RT_N * 4, g_natS);
                    if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
                    cudaGraph_t gr = nullptr;
                    if (cudaStreamBeginCapture(g_natS, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                        cudaGetLastError(); return false;
                    }
                    rt_enqueue(smem);
                    if (cudaStreamEndCapture(g_natS, &gr) != cudaSuccess) {
                        cudaGetLastError(); return false;
                    }
                    size_t nn = 0;
                    cudaGraphGetNodes(gr, nullptr, &nn);
                    if (nn == 0) { cudaGraphDestroy(gr); return false; }
                    if (cudaGraphInstantiate(&g_rtEx, gr, 0) != cudaSuccess) {
                        cudaGraphDestroy(gr); cudaGetLastError(); g_rtEx = nullptr; return false;
                    }
                    cudaGraphDestroy(gr);
                    if (cudaGraphUpload(g_rtEx, g_natS) != cudaSuccess) cudaGetLastError();
                    else if (cudaStreamSynchronize(g_natS) != cudaSuccess) cudaGetLastError();
                    ++g_rt_graphs;
                    fprintf(stderr, "  rt graph: captured %zu nodes (FNX_RT_GRAPH=0 to disable)\n", nn);

                    // P10a.0: is the ~32 us launch a FIXED per-launch cost, or the
                    // WDDM submission flush paid once per sync? A launches NP times
                    // with ONE sync; B syncs after every launch. Same graph, same
                    // data, so the probe cannot change any result -- the real call
                    // below re-stages and relaunches afterwards.
                    if (getenv("FNX_RT_PROBE")) {
                        memset(g_rtHx, 0, RT_N * 4);
                        const int NP = 16;
                        const auto a0 = std::chrono::steady_clock::now();
                        for (int i = 0; i < NP; ++i) graph_launch(g_rtEx, g_natS);
                        const auto a1 = std::chrono::steady_clock::now();
                        cudaStreamSynchronize(g_natS);
                        const auto a2 = std::chrono::steady_clock::now();
                        const auto b0 = std::chrono::steady_clock::now();
                        for (int i = 0; i < NP; ++i) {
                            graph_launch(g_rtEx, g_natS);
                            cudaStreamSynchronize(g_natS);
                        }
                        const auto b1 = std::chrono::steady_clock::now();
                        const double aL = (double)std::chrono::duration_cast<
                            std::chrono::nanoseconds>(a1 - a0).count() / 1e3 / NP;
                        const double aT = (double)std::chrono::duration_cast<
                            std::chrono::nanoseconds>(a2 - a0).count() / 1e3 / NP;
                        const double bE = (double)std::chrono::duration_cast<
                            std::chrono::nanoseconds>(b1 - b0).count() / 1e3 / NP;
                        fprintf(stderr,
                            "  rt probe N=%d: batched launch %.2f us (with sync %.2f) | "
                            "launch+sync each %.2f us\n", NP, aL, aT, bE);
                        cudaGetLastError();
                    }
                }
                memcpy(g_rtHx, h_logits, RT_N * 4);
                const auto t0 = std::chrono::steady_clock::now();
                // D3c: the graph carries its publish node (rt_enqueue); the
                // probe replays above also published, so read `want` now,
                // immediately before this launch.
                const bool use_db = db_wanted() && g_rt_db.mapped;
                const uint32_t want = use_db ? (uint32_t)*g_rt_db.h_seq + 1u : 0u;
                const bool ok = (graph_launch(g_rtEx, g_natS) == cudaSuccess);
                g_rt_launch_ns += (uint64_t)std::chrono::duration_cast<
                    std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
                ++g_rt_replays;
                if (!ok) { cudaGetLastError(); return false; }
                bool db_ok = false;
                if (use_db) {
                    ++g_rt_db.waits;
                    db_ok = doorbell_wait(g_rt_db, want, g_natS, 500);
                    if (!db_ok) {
                        ++g_db_timeouts;
                        fprintf(stderr, "  db: rt timeout (want=%u have=%u) -> streamSync fallback\n",
                            want, (unsigned)*g_rt_db.h_seq);
                    }
                }
                if (!db_ok && cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
                memcpy(h_ids, g_rtHy, RT_K * 4);
                memcpy(h_weights, g_rtHy + RT_K, RT_K * 4);
                if (g_rt_replays % 1536 == 0) {
                    fprintf(stderr, "  rt graph: %lld replays, launch %.1f ms (%.2f us/replay)\n",
                        (long long)g_rt_replays, (double)g_rt_launch_ns / 1e6,
                        (double)g_rt_launch_ns / 1e3 / (double)g_rt_replays);
                }
                return true;
            }

            // Direct path, unchanged. FNX_RT_GRAPH=0 selects it.
            if (cudaMemcpyAsync(g_rt_d_logits, h_logits, RT_N * 4, cudaMemcpyHostToDevice, g_natS) != cudaSuccess)
                return false;
            fnx_router_top10_kernel << <1, RT_NT, smem, g_natS >> > (g_rt_d_logits, g_rt_d_ids, g_rt_d_weights);
            if (cudaGetLastError() != cudaSuccess) return false;
            if (cudaMemcpyAsync(h_ids, g_rt_d_ids, RT_K * 4, cudaMemcpyDeviceToHost, g_natS) != cudaSuccess)
                return false;
            if (cudaMemcpyAsync(h_weights, g_rt_d_weights, RT_K * 4, cudaMemcpyDeviceToHost, g_natS) != cudaSuccess)
                return false;
            if (cudaStreamSynchronize(g_natS) != cudaSuccess) { cudaGetLastError(); return false; }
            return true;
        }

        // =================================================================
        // P11-H: verification-window primitives. DESIGN section in
        // progress.md: a T-row window graph NEVER mutates persistent
        // model state; per-row inputs are staged and a per-width COMMIT
        // graph advances the accepted prefix r. r is read from DEVICE
        // memory at replay (rdev) so ONE capture serves every r (the
        // graph-capture rule: nothing host-side may vary per replay).
        // Arithmetic is bit-identical to the T=1/step_T kernels by
        // construction (same expression order per row).
        // =================================================================

        // Window conv: reads history, produces every row's silu(conv)
        // row, does NOT touch hist (the commit does). Same per-row math
        // as fnx_gdn_conv_silu_T_kernel.
        __global__ void fnx_gdn_conv_win_kernel(const float* __restrict__ hist,
            const float* __restrict__ in, const float* __restrict__ wT,
            float* __restrict__ out, int C, int T) {
            const int c = blockIdx.x * blockDim.x + threadIdx.x;
            if (c >= C) return;
            float h0 = hist[c], h1 = hist[C + c], h2 = hist[2 * C + c];
            const float w0 = wT[c], w1 = wT[C + c], w2 = wT[2 * C + c], w3 = wT[3 * C + c];
            for (int t = 0; t < T; ++t) {
                const float x = in[(size_t)t * C + c];
                const float s = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
                out[(size_t)t * C + c] = s / (1.0f + expf(-s));
                h0 = h1; h1 = h2; h2 = x;
            }
        }
        // Commit conv history: exactly R=min(T,*rdev) rows advance it.
        __global__ void fnx_gdn_hist_commit_kernel(float* __restrict__ hist,
            const float* __restrict__ in, const int* __restrict__ rdev,
            int C, int T) {
            const int c = blockIdx.x * blockDim.x + threadIdx.x;
            if (c >= C) return;
            const int R = rdev ? (*rdev < T ? *rdev : T) : T;
            if (R <= 0) return;
            float h0 = hist[c], h1 = hist[C + c], h2 = hist[2 * C + c];
            for (int t = 0; t < R; ++t) {
                const float x = in[(size_t)t * C + c];
                h0 = h1; h1 = h2; h2 = x;
            }
            hist[c] = h0; hist[C + c] = h1; hist[2 * C + c] = h2;
        }
        // Bounded step: identical recurrence to fnx_gdn_step_T_kernel,
        // but the loop bound is R=min(T,*rdev) and the state writeback
        // is conditional (window arm: writeback=0, the register state
        // still evolves across rows so every row's output is correct).
        __global__ void __launch_bounds__(128, 2)
        fnx_gdn_step_TR_kernel(float* __restrict__ state,
            const float* __restrict__ q, const float* __restrict__ k,
            const float* __restrict__ v, const float* __restrict__ a,
            const float* __restrict__ beta, float* __restrict__ out,
            int h_k, int h_v, int T, int tiled, size_t v_stride,
            const int* __restrict__ rdev, int writeback) {
            const int h = blockIdx.x;
            const int lane = threadIdx.x;
            const int j = blockIdx.z * blockDim.y + threadIdx.y;
            const int qh = tiled ? h / (h_v / h_k) : h % h_k;
            const int R = rdev ? (*rdev < T ? *rdev : T) : T;
            if (R <= 0) return;
            float* const Sh = state + (size_t)h * GDN_S * GDN_S + (size_t)j * GDN_S;
            float s_sh[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) s_sh[r] = Sh[r * 32 + lane];
            const size_t qkstride = (size_t)h_k * GDN_S;
            const size_t ostride = (size_t)h_v * GDN_S;
            for (int t = 0; t < R; ++t) {
                const float* kt = k + (size_t)t * qkstride + (size_t)qh * GDN_S;
                const float* qt = q + (size_t)t * qkstride + (size_t)qh * GDN_S;
                float k_r[4], q_r[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int i = r * 32 + lane;
                    k_r[r] = kt[i]; q_r[r] = qt[i];
                }
                const float dec = expf(a[(size_t)t * h_v + h]);
                const float bet = beta[(size_t)t * h_v + h];
                float kv = 0.0f;
#pragma unroll
                for (int r = 0; r < 4; ++r) kv += s_sh[r] * k_r[r];
                kv = fnx_gdn_wsum(kv);
                const float dj = (v[(size_t)t * v_stride + (size_t)h * GDN_S + j] - dec * kv) * bet;
                float at = 0.0f;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    s_sh[r] = dec * s_sh[r] + k_r[r] * dj;
                    at += s_sh[r] * q_r[r];
                }
                at = fnx_gdn_wsum(at);
                if (lane == 0)
                    out[(size_t)t * h_v * GDN_S + (size_t)h * GDN_S + j] = at;
            }
            if (writeback) {
#pragma unroll
                for (int r = 0; r < 4; ++r) Sh[r * 32 + lane] = s_sh[r];
            }
        }
        bool native_gdn_conv_win(const float* d_hist, const float* d_rows,
            const float* d_wT, float* d_out, int C, int T) {
            if (!g_natS || C <= 0 || T <= 0 || T > VW_MAXT) return false;
            if (!d_hist || !d_rows || !d_wT || !d_out) return false;
            fnx_gdn_conv_win_kernel << <(C + 255) / 256, 256, 0, g_natS >> > (
                d_hist, d_rows, d_wT, d_out, C, T);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            return true;
        }
        bool native_gdn_hist_commit(float* d_hist, const float* d_rows,
            const int* d_rdev, int C, int T) {
            if (!g_natS || C <= 0 || T <= 0 || T > VW_MAXT) return false;
            if (!d_hist || !d_rows) return false;
            fnx_gdn_hist_commit_kernel << <(C + 255) / 256, 256, 0, g_natS >> > (
                d_hist, d_rows, d_rdev, C, T);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            return true;
        }
        bool native_gdn_step_TR(float* d_state, const float* d_q,
            const float* d_k, const float* d_v, const float* d_a,
            const float* d_beta, float* d_out, int h_k, int h_v, int T,
            int tiled, size_t v_stride, const int* d_rdev, int writeback) {
            if (!g_natS || T <= 0 || T > VW_MAXT || h_k <= 0 || h_v <= 0 ||
                h_v % h_k != 0) return false;
            if (!d_state || !d_q || !d_k || !d_v || !d_a || !d_beta || !d_out)
                return false;
            fnx_gdn_step_TR_kernel << <dim3(h_v, 1, GDN_S / 4), dim3(32, 4), 0,
                g_natS >> > (d_state, d_q, d_k, d_v, d_a, d_beta, d_out,
                    h_k, h_v, T, tiled, v_stride, d_rdev, writeback);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            return true;
        }
        // Per-row argmax into a HOST-MAPPED int array: after the stream
        // retires the host reads ids directly, no D2H (the T=1 top1 path
        // keeps its own single-id buffer; this is the T-row arm).
        __global__ void argmax_rows_kernel(const float* __restrict__ v, int n,
            int32_t* __restrict__ ids) {
            const int row = blockIdx.y;
            const float* const vr = v + (size_t)row * (size_t)n;
            float bv = 0.0f; int bi = -1;
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                const float f = vr[i];
                if (argmax_better(f, i, bv, bi)) { bv = f; bi = i; }
            }
            const unsigned m = 0xffffffffu;
            for (int off = 16; off > 0; off >>= 1) {
                const float of = __shfl_down_sync(m, bv, off);
                const int oi = __shfl_down_sync(m, bi, off);
                if (argmax_better(of, oi, bv, bi)) { bv = of; bi = oi; }
            }
            __shared__ float sf[32]; __shared__ int si[32];
            const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
            if (lane == 0) { sf[wid] = bv; si[wid] = bi; }
            __syncthreads();
            if (wid == 0) {
                bv = 0.0f; bi = -1;
                const int nw = (int)(blockDim.x >> 5);
                if (lane < nw) { bv = sf[lane]; bi = si[lane]; }
                for (int off = 16; off > 0; off >>= 1) {
                    const float of = __shfl_down_sync(m, bv, off);
                    const int oi = __shfl_down_sync(m, bi, off);
                    if (argmax_better(of, oi, bv, bi)) { bv = of; bi = oi; }
                }
                if (lane == 0 && ids) ids[row] = bi;
            }
        }
        bool native_argmax_rows(const float* d_logits, int* d_idsMapped,
            int V, int T) {
            if (!g_natS || V <= 0 || V > 0x7FFFFFFF || T <= 0 || T > VW_MAXT)
                return false;
            if (!d_logits || !d_idsMapped) return false;
            argmax_rows_kernel << <dim3(1, T), 1024, 0, g_natS >> > (
                d_logits, V, (int32_t*)d_idsMapped);
            if (cudaGetLastError() != cudaSuccess) { cudaGetLastError(); return false; }
            return true;
        }
        static int32_t* g_vwIdsH = nullptr;
        static int32_t* g_vwIdsD = nullptr;
        bool vw_ids_pin(int** hostOut, int** devOut) {
            if (!g_vwIdsH) {
                if (cudaHostAlloc((void**)&g_vwIdsH,
                        (size_t)VW_MAXT * sizeof(int32_t),
                        cudaHostAllocDefault) != cudaSuccess) {
                    cudaGetLastError(); g_vwIdsH = nullptr; return false;
                }
                if (cudaHostGetDevicePointer((void**)&g_vwIdsD, g_vwIdsH, 0)
                    != cudaSuccess) {
                    cudaGetLastError(); cudaFreeHost(g_vwIdsH);
                    g_vwIdsH = nullptr; g_vwIdsD = nullptr; return false;
                }
            }
            if (hostOut) *hostOut = (int*)g_vwIdsH;
            if (devOut) *devOut = (int*)g_vwIdsD;
            return true;
        }

        // ---- P11-H primitive selftests (ktest) --------------------------
        static bool vw_t_conv() {
            // C channels, T rows: conv_win + hist_commit must be
            // bit-identical to T sequential conv steps; window must not
            // touch hist; bounded commit must match R sequential steps.
            const int C = 128, T = 4;
            float *hA, *hB, *rows, *wT, *o1, *o2; int* rdev;
            if (!g_natS) return false;
            if (cudaMalloc(&hA, C * 3 * 4) || cudaMalloc(&hB, C * 3 * 4) ||
                cudaMalloc(&rows, C * T * 4) ||
                cudaMalloc(&wT, C * 4 * 4) || cudaMalloc(&o1, C * T * 4) ||
                cudaMalloc(&o2, C * T * 4) || cudaMalloc(&rdev, 4)) {
                cudaGetLastError(); return false;
            }
            std::vector<float> hh(C * 3), rw(C * T), ww(C * 4);
            uint64_t s = 99991u;
            auto rnd = [&s](int lo, int hi) {
                s = s * 6364136223846793005ull + 1442695040888963407ull;
                return (float)(lo + (int)((s >> 33) % (uint64_t)(hi - lo + 1)) * 0.25f);
            };
            for (auto& x : hh) x = rnd(-20, 20);
            for (auto& x : rw) x = rnd(-30, 30);
            for (auto& x : ww) x = rnd(-40, 40) * 0.25f;
            cudaMemcpy(hA, hh.data(), hh.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(hB, hh.data(), hh.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(rows, rw.data(), rw.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(wT, ww.data(), ww.size() * 4, cudaMemcpyHostToDevice);
            bool ok = true;
            // sequential reference (the production T=1 wrapper)
            for (int t = 0; t < T && ok; ++t) {
                float* rin = rows + (size_t)t * C;
                if (!native_gdn_conv_silu(hA, rin, wT, o1 + (size_t)t * C, C))
                    ok = false;
            }
            if (ok && !native_gdn_conv_win(hB, rows, wT, o2, C, T)) ok = false;
            if (ok && !native_gdn_hist_commit(hB, rows, nullptr, C, T)) ok = false;
            cudaStreamSynchronize(g_natS);
            std::vector<float> ha(hA ? C * 3 : 1), hb(C * 3);
            std::vector<float> oa((size_t)C * T), ob((size_t)C * T);
            cudaMemcpy(ha.data(), hA, C * 3 * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hb.data(), hB, C * 3 * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(oa.data(), o1, (size_t)C * T * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(ob.data(), o2, (size_t)C * T * 4, cudaMemcpyDeviceToHost);
            if (memcmp(ha.data(), hb.data(), C * 3 * 4) != 0) ok = false;
            if (memcmp(oa.data(), ob.data(), (size_t)C * T * 4) != 0) ok = false;
            // window-only arm must NOT touch hist: hBk vs rows applied
            // zero times -> compare against the untouched copy
            float* hC; cudaMalloc(&hC, C * 3 * 4);
            cudaMemcpy(hC, hh.data(), hh.size() * 4, cudaMemcpyHostToDevice);
            float* o3; cudaMalloc(&o3, (size_t)C * T * 4);
            if (native_gdn_conv_win(hC, rows, wT, o3, C, T)) {
                std::vector<float> hc(C * 3);
                cudaStreamSynchronize(g_natS);
                cudaMemcpy(hc.data(), hC, C * 3 * 4, cudaMemcpyDeviceToHost);
                if (memcmp(hc.data(), hh.data(), C * 3 * 4) != 0) ok = false;
            } else ok = false;
            // bounded commit: R=2
            const int rv = 2;
            cudaMemcpy(rdev, &rv, 4, cudaMemcpyHostToDevice);
            float* hD; cudaMalloc(&hD, C * 3 * 4);
            cudaMemcpy(hD, hh.data(), hh.size() * 4, cudaMemcpyHostToDevice);
            if (native_gdn_hist_commit(hD, rows, rdev, C, T)) {
                float* hE; cudaMalloc(&hE, C * 3 * 4);
                cudaMemcpy(hE, hh.data(), hh.size() * 4, cudaMemcpyHostToDevice);
                for (int t = 0; t < 2; ++t)
                    if (!native_gdn_conv_silu(hE, rows + (size_t)t * C, wT, o1, C))
                        ok = false;
                cudaStreamSynchronize(g_natS);
                std::vector<float> hd(C * 3), he(C * 3);
                cudaMemcpy(hd.data(), hD, C * 3 * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(he.data(), hE, C * 3 * 4, cudaMemcpyDeviceToHost);
                if (memcmp(hd.data(), he.data(), C * 3 * 4) != 0) ok = false;
                cudaFree(hE);
            } else ok = false;
            fprintf(stderr, "  vw conv selftest: %s\n",
                ok ? "BIT-EXACT PASS" : "FAIL");
            cudaFree(hA); cudaFree(hB); cudaFree(rows);
            cudaFree(wT); cudaFree(o1); cudaFree(o2); cudaFree(rdev);
            cudaFree(hC); cudaFree(o3); cudaFree(hD);
            return ok;
        }
        static bool vw_t_step() {
            const int h_k = 2, h_v = 4, T = 4;
            const size_t SS = (size_t)h_v * GDN_S * GDN_S;
            float *sA, *sB, *q, *k, *v, *a, *b, *o1, *o2; int* rdev;
            if (!g_natS) return false;
            if (cudaMalloc(&sA, SS * 4) || cudaMalloc(&sB, SS * 4) ||
                cudaMalloc(&q, (size_t)T * h_k * GDN_S * 4) ||
                cudaMalloc(&k, (size_t)T * h_k * GDN_S * 4) ||
                cudaMalloc(&v, (size_t)T * h_v * GDN_S * 4) ||
                cudaMalloc(&a, (size_t)T * h_v * 4) ||
                cudaMalloc(&b, (size_t)T * h_v * 4) ||
                cudaMalloc(&o1, (size_t)T * h_v * GDN_S * 4) ||
                cudaMalloc(&o2, (size_t)T * h_v * GDN_S * 4) ||
                cudaMalloc(&rdev, 4)) {
                cudaGetLastError(); return false;
            }
            std::vector<float> st(SS), qq((size_t)T * h_k * GDN_S),
                kk(qq.size()), vv((size_t)T * h_v * GDN_S),
                aa((size_t)T * h_v), bb((size_t)T * h_v);
            uint64_t s = 1234567u;
            auto rnd = [&s](float lo, float hi) {
                s = s * 6364136223846793005ull + 1442695040888963407ull;
                return lo + (float)((s >> 33) % 100000u) / 100000.0f * (hi - lo);
            };
            for (auto& x : st) x = rnd(-0.3f, 0.3f);
            for (auto& x : qq) x = rnd(-1.f, 1.f);
            for (auto& x : kk) x = rnd(-1.f, 1.f);
            for (auto& x : vv) x = rnd(-1.f, 1.f);
            for (auto& x : aa) x = rnd(-4.f, -0.1f);
            for (auto& x : bb) x = rnd(0.f, 1.f);
            cudaMemcpy(sA, st.data(), SS * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(sB, st.data(), SS * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(q, qq.data(), qq.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(k, kk.data(), kk.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(v, vv.data(), vv.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(a, aa.data(), aa.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(b, bb.data(), bb.size() * 4, cudaMemcpyHostToDevice);
            bool ok = true;
            // reference: the existing production T=4 batch step
            if (!native_gdn_step_T(sA, q, k, v, a, b, o1, h_k, h_v, T, 1,
                (size_t)h_v * GDN_S)) ok = false;
            // arm 1: full R=T, writeback=1 -> must match bit-for-bit
            if (ok && !native_gdn_step_TR(sB, q, k, v, a, b, o2, h_k, h_v, T, 1,
                (size_t)h_v * GDN_S, nullptr, 1)) ok = false;
            cudaStreamSynchronize(g_natS);
            if (ok) {
                std::vector<float> a1(SS), a2(SS), oa((size_t)T * h_v * GDN_S),
                    ob(oa.size());
                cudaMemcpy(a1.data(), sA, SS * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(a2.data(), sB, SS * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(oa.data(), o1, oa.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(ob.data(), o2, ob.size() * 4, cudaMemcpyDeviceToHost);
                if (a1 != a2) ok = false;
                if (oa != ob) ok = false;
            }
            // arm 2: window arm (rdev=null, writeback=0) on a COPY of the
            // state: state bytes must be UNCHANGED, out rows identical
            float* sC; cudaMalloc(&sC, SS * 4);
            cudaMemcpy(sC, st.data(), SS * 4, cudaMemcpyHostToDevice);
            float* o3; cudaMalloc(&o3, (size_t)T * h_v * GDN_S * 4);
            if (ok && !native_gdn_step_TR(sC, q, k, v, a, b, o3, h_k, h_v, T, 1,
                (size_t)h_v * GDN_S, nullptr, 0)) ok = false;
            cudaStreamSynchronize(g_natS);
            if (ok) {
                std::vector<float> sc(SS), oa((size_t)T * h_v * GDN_S), ob(oa.size());
                cudaMemcpy(sc.data(), sC, SS * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(oa.data(), o1, oa.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(ob.data(), o3, ob.size() * 4, cudaMemcpyDeviceToHost);
                if (sc != st) ok = false;
                if (oa != ob) ok = false;
            }
            // arm 3: bounded R=2 writeback=1 -> state == 2-step reference
            const int rv = 2;
            cudaMemcpy(rdev, &rv, 4, cudaMemcpyHostToDevice);
            float* sD; cudaMalloc(&sD, SS * 4);
            cudaMemcpy(sD, st.data(), SS * 4, cudaMemcpyHostToDevice);
            float* o4; cudaMalloc(&o4, (size_t)T * h_v * GDN_S * 4);
            if (ok && !native_gdn_step_TR(sD, q, k, v, a, b, o4, h_k, h_v, T, 1,
                (size_t)h_v * GDN_S, rdev, 1)) ok = false;
            float* sE; cudaMalloc(&sE, SS * 4);
            cudaMemcpy(sE, st.data(), SS * 4, cudaMemcpyHostToDevice);
            // two-step reference via two batch calls of T=2 (rows 0,1)
            if (ok && !native_gdn_step_T(sE, q, k, v, a, b, o1, h_k, h_v, 2, 1,
                (size_t)h_v * GDN_S)) ok = false;
            cudaStreamSynchronize(g_natS);
            if (ok) {
                std::vector<float> sd(SS), se(SS);
                cudaMemcpy(sd.data(), sD, SS * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(se.data(), sE, SS * 4, cudaMemcpyDeviceToHost);
                if (sd != se) ok = false;
            }
            fprintf(stderr, "  vw step_TR selftest: %s\n",
                ok ? "BIT-EXACT PASS" : "FAIL");
            cudaFree(sA); cudaFree(sB); cudaFree(sC); cudaFree(sD); cudaFree(sE);
            cudaFree(q); cudaFree(k); cudaFree(v); cudaFree(a); cudaFree(b);
            cudaFree(o1); cudaFree(o2); cudaFree(o3); cudaFree(o4);
            cudaFree(rdev);
            return ok;
        }
        static bool vw_t_argmax() {
            const int T = 4, V = 151936;
            float* dl; int* idH = nullptr; int* idD = nullptr;
            if (!g_natS || !vw_ids_pin(&idH, &idD)) return false;
            if (cudaMalloc(&dl, (size_t)T * V * 4)) {
                cudaGetLastError(); return false;
            }
            std::vector<float> lv((size_t)T * V);
            uint64_t s = 777u;
            for (auto& x : lv) {
                s = s * 6364136223846793005ull + 1442695040888963407ull;
                x = (float)(int64_t)(s >> 32) / 4.294967296e9f;
            }
            // plant clear winners, and one exact tie (lower index wins)
            const int win[T] = { 17, 151935, 40000, 0 };
            for (int t = 0; t < T; ++t) lv[(size_t)t * V + win[t]] = 100.f;
            lv[(size_t)2 * V + 9] = 100.f;   // tie with row 2's winner 40000? no: 9<40000 -> 9 wins
            cudaMemcpy(dl, lv.data(), lv.size() * 4, cudaMemcpyHostToDevice);
            bool ok = native_argmax_rows(dl, idD, V, T);
            cudaStreamSynchronize(g_natS);
            if (ok) {
                const int exp[T] = { 17, 151935, 9, 0 };
                for (int t = 0; t < T; ++t)
                    if (idH[t] != exp[t]) { ok = false; break; }
            }
            fprintf(stderr, "  vw argmax_rows selftest: %s\n",
                ok ? "PASS" : "FAIL");
            cudaFree(dl);
            return ok;
        }
        static bool vw_t_chain() {
            // Requires qsa_pool_gate() (ktest runs it before). Proves the
            // rowoff window arm is byte-identical to sequential single-row
            // chain calls at pos, pos+1, ... (device ring, pool rows and
            // host mirrors all compared).
            if (!g_qplDev || g_qplNL < 1 || !g_natS) return false;
            const int qi = 0, T = 4;
            const long long P0 = 4;   // window sits on the block-1 boundary
            const float eps = 1e-6f;
            const double base = 1000000.0;
            const int NR = 64;
            std::vector<float> gq(QPL_ID), gk(QPL_ID);
            uint64_t s = 555u;
            for (auto& x : gq) { s = s * 6364136223846793005ull + 1; x = (float)((s >> 40) % 4001) * 0.001f - 2.f; }
            for (auto& x : gk) { s = s * 6364136223846793005ull + 1; x = (float)((s >> 40) % 4001) * 0.001f - 2.f; }
            // A fresh context each run (qsa_pool_reset), warm block b=0,
            // then run the window (rowoff arm) or the same positions as
            // sequential single-row calls. Mirrors + device pool rows and
            // ring must be byte-identical between the two forms.
            auto run = [&](int rowoffMode, std::vector<float>& ring,
                std::vector<float>& pool, std::vector<float>& devPool,
                std::vector<float>& devRing) -> bool {
                qsa_pool_reset();
                std::vector<float> wr((size_t)QPL_KP * QPL_ID),
                    wp((size_t)g_qplRows * QPL_ID);
                for (long long p = 0; p < QPL_KP; ++p)
                    if (!qsa_idx_dev_chain(qi, nullptr, nullptr, nullptr,
                        nullptr, nullptr, gq.data(), gk.data(), eps, 1,
                        base, NR, 1, p, wr.data(), wp.data()))
                        return false;
                ring.assign((size_t)QPL_KP * QPL_ID, 0.f);
                pool.assign((size_t)g_qplRows * QPL_ID, 0.f);
                for (int t = 0; t < T; ++t) {
                    const long long pos = rowoffMode ? P0 : P0 + t;
                    const int rowoff = rowoffMode ? t : 0;
                    if (!qsa_idx_dev_chain(qi, nullptr, nullptr, nullptr,
                        nullptr, nullptr, gq.data(), gk.data(), eps, 1,
                        base, NR, 1, pos, ring.data(), pool.data(), rowoff))
                        return false;
                }
                cudaStreamSynchronize(g_natS);
                devPool.clear();
                for (long long b = P0 / QPL_KP; b <= (P0 + T - 1) / QPL_KP; ++b) {
                    std::vector<float> row(QPL_ID);
                    cudaMemcpy(row.data(), qsa_pool_ptr(qi) + (size_t)b * QPL_ID,
                        QPL_ID * 4, cudaMemcpyDeviceToHost);
                    devPool.insert(devPool.end(), row.begin(), row.end());
                }
                // device ring lives at the head of the layer block (rb)
                devRing.assign((size_t)QPL_KP * QPL_ID, 0.f);
                cudaMemcpy(devRing.data(), g_qplDev + (size_t)qi * qplStride(),
                    (size_t)QPL_KP * QPL_ID * 4, cudaMemcpyDeviceToHost);
                return true;
            };
            std::vector<float> rA, pA, dA, dRA, rB, pB, dB, dRB;
            bool ok = run(1, rA, pA, dA, dRA) && run(0, rB, pB, dB, dRB);
            if (ok) ok = (rA == rB) && (pA == pB) && (dA == dB) && (dRA == dRB);
            fprintf(stderr, "  vw chain rowoff selftest: %s\n",
                ok ? "BYTE-EXACT PASS" : "FAIL");
            return ok;
        }
        bool vw_selftest() {
            bool ok = true;
            ok = vw_t_conv() && ok;
            ok = vw_t_step() && ok;
            ok = vw_t_argmax() && ok;
            ok = vw_t_chain() && ok;
            fprintf(stderr, "  vw_selftest: %s\n", ok ? "ALL PASS" : "FAILED");
            return ok;
        }
} // namespace cuda
} // namespace fnx