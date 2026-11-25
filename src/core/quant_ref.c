// quant_ref.c - self-contained ggml dequantization reference. Compiled as C.
// Includes ONLY ggml-common.h. No ggml.h, no ggml-impl.h, no ggml-quants.h.
// Written without shift operators and without paired asterisks so that
// transport layers cannot mangle it.

#ifndef GGML_COMMON_DECL_C
#define GGML_COMMON_DECL_C
#endif
#ifndef GGML_COMMON_IMPL_C
#define GGML_COMMON_IMPL_C
#endif
#include "ggml-common.h"

#include <string.h>
#include <stdint.h>

static const uint32_t P2[32] = {
    1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
    256u, 512u, 1024u, 2048u, 4096u, 8192u, 16384u, 32768u,
    65536u, 131072u, 262144u, 524288u, 1048576u, 2097152u, 4194304u, 8388608u,
    16777216u, 33554432u, 67108864u, 134217728u, 268435456u, 536870912u,
    1073741824u, 2147483648u
};

#define SHL(x, n) ((uint32_t)(x) * P2[(n)])
#define SHR(x, n) ((uint32_t)(x) / P2[(n)])

typedef const block_q2_0*    pq2_0;
typedef const block_q8_0*    pq8_0;
typedef const block_q4_K*    pq4k;
typedef const block_q5_K*    pq5k;
typedef const block_q6_K*    pq6k;
typedef const block_iq2_xxs* piq2xxs;
typedef const block_iq2_xs*  piq2xs;
typedef const block_iq2_s*   piq2s;
typedef const block_iq3_xxs* piq3xxs;
typedef const block_iq3_s*   piq3s;
typedef const block_iq4_nl*  piq4nl;
typedef const block_iq4_xs*  piq4xs;
typedef const uint8_t*       pu8;
typedef const uint16_t*      pu16;
typedef const int8_t*        pi8;
typedef float*               pf32;

static float f16f32(uint16_t h) {
    uint32_t sg = SHR(h, 15) * 2147483648u;
    uint32_t ex = SHR(h, 10) % 32u;
    uint32_t mt = (uint32_t)(h % 1024u);
    uint32_t bits;
    if (ex == 0) {
        if (mt == 0) {
            bits = sg;
        } else {
            int e = -1;
            do { mt = mt * 2u; e++; } while (mt < 1024u);
            mt = mt % 1024u;
            bits = sg + SHL((uint32_t)(112 - e), 23) + SHL(mt, 13);
        }
    } else if (ex == 31) {
        bits = sg + 2139095040u + SHL(mt, 13);
    } else {
        bits = sg + SHL(ex + 112u, 23) + SHL(mt, 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static void scale_min_k4(int j, pu8 q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        d[0] = (uint8_t)(q[j] % 64u);
        m[0] = (uint8_t)(q[j + 4] % 64u);
    } else {
        uint8_t a = (uint8_t)(q[j + 4] % 16u);
        uint8_t b = (uint8_t)(SHR(q[j - 4], 6) * 16u);
        uint8_t c = (uint8_t)SHR(q[j + 4], 4);
        uint8_t e = (uint8_t)(SHR(q[j], 6) * 16u);
        d[0] = (uint8_t)(a + b);
        m[0] = (uint8_t)(c + e);
    }
}

static void dq_f32(const void* x, pf32 y, int64_t k) {
    memcpy(y, x, (size_t)k * sizeof(float));
}

static void dq_f16(const void* x, pf32 y, int64_t k) {
    pu16 s = (pu16)x;
    for (int64_t i = 0; i < k; ++i) y[i] = f16f32(s[i]);
}

static void dq_bf16(const void* x, pf32 y, int64_t k) {
    pu16 s = (pu16)x;
    for (int64_t i = 0; i < k; ++i) {
        uint32_t f = SHL(s[i], 16);
        memcpy(&y[i], &f, 4);
    }
}

static void dq_q2_0(pq2_0 x, pf32 y, int64_t k) {
    const int nb = (int)(k / QK2_0);
    for (int i = 0; i < nb; i++) {
        const float d = f16f32(x[i].d);
        for (int j = 0; j < QK2_0; ++j) {
            uint32_t q = SHR(x[i].qs[j / 4], (j % 4) * 2) % 4u;
            y[i * QK2_0 + j] = ((int)q - 1) * d;
        }
    }
}

static void dq_q8_0(pq8_0 x, pf32 y, int64_t k) {
    const int nb = (int)(k / QK8_0);
    for (int i = 0; i < nb; i++) {
        const float d = f16f32(x[i].d);
        for (int j = 0; j < QK8_0; ++j) y[i * QK8_0 + j] = d * x[i].qs[j];
    }
}

static void dq_q4_K(pq4k x, pf32 y, int64_t k) {
    const int nb = (int)(k / QK_K);
    for (int i = 0; i < nb; i++) {
        pu8 q = x[i].qs;
        const float d = f16f32(x[i].d);
        const float mn = f16f32(x[i].dmin);
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < QK_K; j += 64) {
            scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = mn * m;
            scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = mn * m;
            for (int l = 0; l < 32; ++l) y[l] = d1 * (q[l] % 16u) - m1;
            y += 32;
            for (int l = 0; l < 32; ++l) y[l] = d2 * SHR(q[l], 4) - m2;
            y += 32;
            q += 32;
            is += 2;
        }
    }
}

static void dq_q5_K(pq5k x, pf32 y, int64_t k) {
    const int nb = (int)(k / QK_K);
    for (int i = 0; i < nb; i++) {
        pu8 ql = x[i].qs;
        pu8 qh = x[i].qh;
        const float d = f16f32(x[i].d);
        const float mn = f16f32(x[i].dmin);
        int is = 0;
        uint8_t sc, m;
        uint32_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = mn * m;
            scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = mn * m;
            for (int l = 0; l < 32; ++l) {
                uint32_t hi = (qh[l] & u1) ? 16u : 0u;
                y[l] = d1 * ((ql[l] % 16u) + hi) - m1;
            }
            y += 32;
            for (int l = 0; l < 32; ++l) {
                uint32_t hi = (qh[l] & u2) ? 16u : 0u;
                y[l] = d2 * (SHR(ql[l], 4) + hi) - m2;
            }
            y += 32;
            ql += 32;
            is += 2;
            u1 = u1 * 4u;
            u2 = u2 * 4u;
        }
    }
}

static void dq_q6_K(pq6k x, pf32 y, int64_t k) {
    const int nb = (int)(k / QK_K);
    for (int i = 0; i < nb; i++) {
        const float d = f16f32(x[i].d);
        pu8 ql = x[i].ql;
        pu8 qh = x[i].qh;
        pi8 sc = x[i].scales;
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int q1 = (int)((ql[l] % 16u) + (SHR(qh[l], 0) % 4u) * 16u) - 32;
                int q2 = (int)((ql[l + 32] % 16u) + (SHR(qh[l], 2) % 4u) * 16u) - 32;
                int q3 = (int)(SHR(ql[l], 4) + (SHR(qh[l], 4) % 4u) * 16u) - 32;
                int q4 = (int)(SHR(ql[l + 32], 4) + (SHR(qh[l], 6) % 4u) * 16u) - 32;
                y[l + 0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

static void dq_iq2_xxs(piq2xxs x, pf32 y, int64_t k) {
    const int nb = (int)(k / QK_K);
    uint32_t aux32[2];
    pu8 aux8 = (pu8)aux32;
    for (int i = 0; i < nb; i++) {
        const float d = f16f32(x[i].d);
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            memcpy(aux32, x[i].qs + 4 * ib, 8);
            const float db = d * (0.5f + SHR(aux32[1], 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                pu8 grid = (pu8)(iq2xxs_grid + aux8[l]);
                uint8_t sg = ksigns_iq2xs[SHR(aux32[1], 7 * l) % 128u];
                for (int j = 0; j < 8; ++j) {
                    float s = (sg & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                    y[j] = db * grid[j] * s;
                }
                y += 8;
            }
        }
    }
}

static void dq_iq2_xs(piq2xs x, pf32 y, int64_t k) {
    const int nb = (int)(k / QK_K);
    float db[2];
    for (int i = 0; i < nb; i++) {
        const float d = f16f32(x[i].d);
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            db[0] = d * (0.5f + (x[i].scales[ib] % 16u)) * 0.25f;
            db[1] = d * (0.5f + SHR(x[i].scales[ib], 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                uint32_t v = x[i].qs[4 * ib + l];
                pu8 grid = (pu8)(iq2xs_grid + (v % 512u));
                uint8_t sg = ksigns_iq2xs[SHR(v, 9)];
                for (int j = 0; j < 8; ++j) {
                    float s = (sg & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                    y[j] = db[l / 2] * grid[j] * s;
                }
                y += 8;
            }
        }
    }
}

static void dq_iq2_s(piq2s x, pf32 y, int64_t k) {
    const int nb = (int)(k / QK_K);
    float db[2];
    for (int i = 0; i < nb; i++) {
        const float d = f16f32(x[i].d);
        pu8 qs = x[i].qs;
        pu8 qh = x[i].qh;
        pu8 signs = qs + QK_K / 8;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            db[0] = d * (0.5f + (x[i].scales[ib] % 16u)) * 0.25f;
            db[1] = d * (0.5f + SHR(x[i].scales[ib], 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                uint32_t hi = SHL(qh[ib], 8 - 2 * l) % 1024u;
                hi = hi - (hi % 256u);
                pu8 grid = (pu8)(iq2s_grid + (qs[l] + hi));
                for (int j = 0; j < 8; ++j) {
                    float s = (signs[l] & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                    y[j] = db[l / 2] * grid[j] * s;
                }
                y += 8;
            }
            qs += 4;
            signs += 4;
        }
    }
}

static void dq_iq3_xxs(piq3xxs x, pf32 y, int64_t k) {
    const int nb = (int)(k / QK_K);
    uint32_t aux32;
    for (int i = 0; i < nb; i++) {
        const float d = f16f32(x[i].d);
        pu8 qs = x[i].qs;
        pu8 ss = qs + QK_K / 4;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            memcpy(&aux32, ss + 4 * ib, 4);
            const float db = d * (0.5f + SHR(aux32, 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                uint8_t sg = ksigns_iq2xs[SHR(aux32, 7 * l) % 128u];
                pu8 g1 = (pu8)(iq3xxs_grid + qs[2 * l + 0]);
                pu8 g2 = (pu8)(iq3xxs_grid + qs[2 * l + 1]);
                for (int j = 0; j < 4; ++j) {
                    float s1 = (sg & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f;
                    float s2 = (sg & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
                    y[j + 0] = db * g1[j] * s1;
                    y[j + 4] = db * g2[j] * s2;
                }
                y += 8;
            }
            qs += 8;
        }
    }
}

static void dq_iq3_s(piq3s x, pf32 y, int64_t k) {
    const int nb = (int)(k / QK_K);
    for (int i = 0; i < nb; i++) {
        const float d = f16f32(x[i].d);
        pu8 qs = x[i].qs;
        pu8 qh = x[i].qh;
        pu8 signs = x[i].signs;
        for (int ib = 0; ib < QK_K / 32; ib += 2) {
            uint32_t sc = x[i].scales[ib / 2];
            const float db1 = d * (1 + 2 * (sc % 16u));
            const float db2 = d * (1 + 2 * SHR(sc, 4));
            for (int l = 0; l < 4; ++l) {
                uint32_t h1 = SHL(qh[0], 8 - 2 * l) % 512u;
                uint32_t h2 = SHL(qh[0], 7 - 2 * l) % 512u;
                h1 = h1 - (h1 % 256u);
                h2 = h2 - (h2 % 256u);
                pu8 g1 = (pu8)(iq3s_grid + (qs[2 * l + 0] + h1));
                pu8 g2 = (pu8)(iq3s_grid + (qs[2 * l + 1] + h2));
                for (int j = 0; j < 4; ++j) {
                    float s1 = (signs[l] & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f;
                    float s2 = (signs[l] & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
                    y[j + 0] = db1 * g1[j] * s1;
                    y[j + 4] = db1 * g2[j] * s2;
                }
                y += 8;
            }
            qs += 8;
            signs += 4;
            for (int l = 0; l < 4; ++l) {
                uint32_t h1 = SHL(qh[1], 8 - 2 * l) % 512u;
                uint32_t h2 = SHL(qh[1], 7 - 2 * l) % 512u;
                h1 = h1 - (h1 % 256u);
                h2 = h2 - (h2 % 256u);
                pu8 g1 = (pu8)(iq3s_grid + (qs[2 * l + 0] + h1));
                pu8 g2 = (pu8)(iq3s_grid + (qs[2 * l + 1] + h2));
                for (int j = 0; j < 4; ++j) {
                    float s1 = (signs[l] & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f;
                    float s2 = (signs[l] & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
                    y[j + 0] = db2 * g1[j] * s1;
                    y[j + 4] = db2 * g2[j] * s2;
                }
                y += 8;
            }
            qh += 2;
            qs += 8;
            signs += 4;
        }
    }
}

static void dq_iq4_nl(piq4nl x, pf32 y, int64_t k) {
    const int nb = (int)(k / QK4_NL);
    for (int i = 0; i < nb; i++) {
        pu8 qs = x[i].qs;
        const float d = f16f32(x[i].d);
        for (int j = 0; j < QK4_NL / 2; ++j) {
            y[j] = d * kvalues_iq4nl[qs[j] % 16u];
            y[j + QK4_NL / 2] = d * kvalues_iq4nl[SHR(qs[j], 4)];
        }
        y += QK4_NL;
    }
}

static void dq_iq4_xs(piq4xs x, pf32 y, int64_t k) {
    const int nb = (int)(k / QK_K);
    for (int i = 0; i < nb; i++) {
        pu8 qs = x[i].qs;
        const float d = f16f32(x[i].d);
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            uint32_t lo = SHR(x[i].scales_l[ib / 2], 4 * (ib % 2)) % 16u;
            uint32_t hi = (SHR(x[i].scales_h, 2 * ib) % 4u) * 16u;
            const float dl = d * ((int)(lo + hi) - 32);
            for (int j = 0; j < 16; ++j) {
                y[j + 0] = dl * kvalues_iq4nl[qs[j] % 16u];
                y[j + 16] = dl * kvalues_iq4nl[SHR(qs[j], 4)];
            }
            y += 32;
            qs += 16;
        }
    }
}

void quant_ref_dequant(uint32_t type, const void* src, float* dst, int64_t n) {
    switch (type) {
        case 0:  dq_f32(src, dst, n); break;
        case 1:  dq_f16(src, dst, n); break;
        case 8:  dq_q8_0((pq8_0)src, dst, n); break;
        case 12: dq_q4_K((pq4k)src, dst, n); break;
        case 13: dq_q5_K((pq5k)src, dst, n); break;
        case 14: dq_q6_K((pq6k)src, dst, n); break;
        case 16: dq_iq2_xxs((piq2xxs)src, dst, n); break;
        case 17: dq_iq2_xs((piq2xs)src, dst, n); break;
        case 18: dq_iq3_xxs((piq3xxs)src, dst, n); break;
        case 20: dq_iq4_nl((piq4nl)src, dst, n); break;
        case 21: dq_iq3_s((piq3s)src, dst, n); break;
        case 22: dq_iq2_s((piq2s)src, dst, n); break;
        case 23: dq_iq4_xs((piq4xs)src, dst, n); break;
        case 30: dq_bf16(src, dst, n); break;
        case 42: dq_q2_0((pq2_0)src, dst, n); break;
        default: break;
    }
}

int64_t quant_ref_block_size(uint32_t type) {
    switch (type) {
        case 0: case 1: case 30: return 1;
        case 8:  return QK8_0;
        case 42: return QK2_0;
        case 20: return QK4_NL;
        default: return QK_K;
    }
}