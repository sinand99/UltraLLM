// quant_ref.cpp - self-contained ggml dequantization reference (single C++ TU).
// Includes ggml-common.h in IMPL-only mode for the lookup tables.
// Block layouts are defined locally (byte-identical to ggml) so we do not
// depend on ggml.h / ggml-impl.h / ggml-quants.h / ggml-cpu headers.

#define GGML_COMMON_IMPL_CPP
#include "../vendor/ggml/ggml-common.h"

#include "quant_ref.h"
#include <cstring>
#include <cstdint>

namespace {

    struct fq2_0 { uint16_t d; uint8_t qs[16]; };
    struct fq8_0 { uint16_t d; int8_t  qs[32]; };
    struct fq4_K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
    struct fq5_K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
    struct fq6_K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
    struct fiq2xxs { uint16_t d; uint16_t qs[32]; };
    struct fiq2xs { uint16_t d; uint16_t qs[32]; uint8_t scales[8]; };
    struct fiq2s { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t scales[8]; };
    struct fiq3xxs { uint16_t d; uint8_t qs[96]; };
    struct fiq3s { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; };
    struct fiq4nl { uint16_t d; uint8_t qs[16]; };
    struct fiq4xs { uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };

    static_assert(sizeof(fq2_0) == 18, "q2_0 layout");
    static_assert(sizeof(fq8_0) == 34, "q8_0 layout");
    static_assert(sizeof(fq4_K) == 144, "q4_K layout");
    static_assert(sizeof(fq5_K) == 176, "q5_K layout");
    static_assert(sizeof(fq6_K) == 210, "q6_K layout");
    static_assert(sizeof(fiq2xxs) == 66, "iq2_xxs layout");
    static_assert(sizeof(fiq2xs) == 74, "iq2_xs layout");
    static_assert(sizeof(fiq2s) == 82, "iq2_s layout");
    static_assert(sizeof(fiq3xxs) == 98, "iq3_xxs layout");
    static_assert(sizeof(fiq3s) == 110, "iq3_s layout");
    static_assert(sizeof(fiq4nl) == 18, "iq4_nl layout");
    static_assert(sizeof(fiq4xs) == 136, "iq4_xs layout");

    float f16f32(uint16_t h) {
        uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
        uint32_t expo = (h >> 10) & 0x1F;
        uint32_t mant = h & 0x3FF;
        uint32_t f;
        if (expo == 0) {
            if (mant == 0) { f = sign; }
            else {
                int e = -1;
                do { mant <<= 1; e++; } while (!(mant & 0x400u));
                mant &= 0x3FFu;
                f = sign | ((uint32_t)(127 - 15 - e) << 23) | (mant << 13);
            }
        }
        else if (expo == 31) {
            f = sign | 0x7F800000u | (mant << 13);
        }
        else {
            f = sign | ((expo + 112) << 23) | (mant << 13);
        }
        float out;
        memcpy(&out, &f, sizeof(out));
        return out;
    }

    void scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
        if (j < 4) {
            *d = q[j] & 63;
            *m = q[j + 4] & 63;
        }
        else {
            *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
            *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        }
    }

    void dq_f32(const void* x, float* y, int64_t k) {
        memcpy(y, x, (size_t)k * sizeof(float));
    }

    void dq_f16(const void* x, float* y, int64_t k) {
        const uint16_t* s = (const uint16_t*)x;
        for (int64_t i = 0; i < k; ++i) y[i] = f16f32(s[i]);
    }

    void dq_bf16(const void* x, float* y, int64_t k) {
        const uint16_t* s = (const uint16_t*)x;
        for (int64_t i = 0; i < k; ++i) {
            uint32_t f = ((uint32_t)s[i]) << 16;
            memcpy(&y[i], &f, sizeof(f));
        }
    }

    void dq_q2_0(const fq2_0* x, float* y, int64_t k) {
        const int nb = (int)(k / 64);
        for (int i = 0; i < nb; i++) {
            const float d = f16f32(x[i].d);
            for (int j = 0; j < 64; ++j) {
                const uint8_t q = (x[i].qs[j / 4] >> ((j % 4) * 2)) & 0x03;
                y[i * 64 + j] = ((int)q - 1) * d;
            }
        }
    }

    void dq_q8_0(const fq8_0* x, float* y, int64_t k) {
        const int nb = (int)(k / 32);
        for (int i = 0; i < nb; i++) {
            const float d = f16f32(x[i].d);
            for (int j = 0; j < 32; ++j) y[i * 32 + j] = d * x[i].qs[j];
        }
    }

    void dq_q4_K(const fq4_K* x, float* y, int64_t k) {
        const int nb = (int)(k / 256);
        for (int i = 0; i < nb; i++) {
            const uint8_t* q = x[i].qs;
            const float d = f16f32(x[i].d);
            const float mn = f16f32(x[i].dmin);
            int is = 0;
            uint8_t sc, m;
            for (int j = 0; j < 256; j += 64) {
                scale_min_k4(is + 0, x[i].scales, &sc, &m);
                const float d1 = d * sc, m1 = mn * m;
                scale_min_k4(is + 1, x[i].scales, &sc, &m);
                const float d2 = d * sc, m2 = mn * m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
                q += 32; is += 2;
            }
        }
    }

    void dq_q5_K(const fq5_K* x, float* y, int64_t k) {
        const int nb = (int)(k / 256);
        for (int i = 0; i < nb; i++) {
            const uint8_t* ql = x[i].qs;
            const uint8_t* qh = x[i].qh;
            const float d = f16f32(x[i].d);
            const float mn = f16f32(x[i].dmin);
            int is = 0;
            uint8_t sc, m;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                scale_min_k4(is + 0, x[i].scales, &sc, &m);
                const float d1 = d * sc, m1 = mn * m;
                scale_min_k4(is + 1, x[i].scales, &sc, &m);
                const float d2 = d * sc, m2 = mn * m;
                for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
                for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
                ql += 32; is += 2;
                u1 <<= 2; u2 <<= 2;
            }
        }
    }

    void dq_q6_K(const fq6_K* x, float* y, int64_t k) {
        const int nb = (int)(k / 256);
        for (int i = 0; i < nb; i++) {
            const float d = f16f32(x[i].d);
            const uint8_t* ql = x[i].ql;
            const uint8_t* qh = x[i].qh;
            const int8_t* sc = x[i].scales;
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    const int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l + 0] = d * sc[is + 0] * q1;
                    y[l + 32] = d * sc[is + 2] * q2;
                    y[l + 64] = d * sc[is + 4] * q3;
                    y[l + 96] = d * sc[is + 6] * q4;
                }
                y += 128; ql += 64; qh += 32; sc += 8;
            }
        }
    }

    void dq_iq2_xxs(const fiq2xxs* x, float* y, int64_t k) {
        const int nb = (int)(k / 256);
        uint32_t aux32[2];
        const uint8_t* aux8 = (const uint8_t*)aux32;
        for (int i = 0; i < nb; i++) {
            const float d = f16f32(x[i].d);
            for (int ib = 0; ib < 8; ++ib) {
                memcpy(aux32, x[i].qs + 4 * ib, 8);
                const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t* grid = (const uint8_t*)(iq2xxs_grid + aux8[l]);
                    const uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
                    for (int j = 0; j < 8; ++j)
                        y[j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                    y += 8;
                }
            }
        }
    }

    void dq_iq2_xs(const fiq2xs* x, float* y, int64_t k) {
        const int nb = (int)(k / 256);
        for (int i = 0; i < nb; i++) {
            const float d = f16f32(x[i].d);
            for (int ib = 0; ib < 8; ++ib) {
                const float db0 = d * (0.5f + (x[i].scales[ib] & 0xf)) * 0.25f;
                const float db1 = d * (0.5f + (x[i].scales[ib] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint16_t v = x[i].qs[4 * ib + l];
                    const uint8_t* grid = (const uint8_t*)(iq2xs_grid + (v & 511));
                    const uint8_t signs = ksigns_iq2xs[v >> 9];
                    const float dl = (l < 2) ? db0 : db1;
                    for (int j = 0; j < 8; ++j)
                        y[j] = dl * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                    y += 8;
                }
            }
        }
    }

    void dq_iq2_s(const fiq2s* x, float* y, int64_t k) {
        const int nb = (int)(k / 256);
        for (int i = 0; i < nb; i++) {
            const float d = f16f32(x[i].d);
            const uint8_t* qs = x[i].qs;
            const uint8_t* qh = x[i].qh;
            const uint8_t* signs = x[i].qs + 32;
            for (int ib = 0; ib < 8; ++ib) {
                const float db0 = d * (0.5f + (x[i].scales[ib] & 0xf)) * 0.25f;
                const float db1 = d * (0.5f + (x[i].scales[ib] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const float dl = (l < 2) ? db0 : db1;
                    const uint32_t hi = ((uint32_t)qh[ib] << (8 - 2 * l)) & 0x300;
                    const uint8_t* grid = (const uint8_t*)(iq2s_grid + (qs[l] | hi));
                    for (int j = 0; j < 8; ++j)
                        y[j] = dl * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
                    y += 8;
                }
                qs += 4; signs += 4;
            }
        }
    }

    void dq_iq3_xxs(const fiq3xxs* x, float* y, int64_t k) {
        const int nb = (int)(k / 256);
        for (int i = 0; i < nb; i++) {
            const float d = f16f32(x[i].d);
            const uint8_t* qs = x[i].qs;
            const uint8_t* ss = x[i].qs + 64;
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t aux32;
                memcpy(&aux32, ss + 4 * ib, 4);
                const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                    const uint8_t* g1 = (const uint8_t*)(iq3xxs_grid + qs[2 * l + 0]);
                    const uint8_t* g2 = (const uint8_t*)(iq3xxs_grid + qs[2 * l + 1]);
                    for (int j = 0; j < 4; ++j) {
                        y[j + 0] = db * g1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                        y[j + 4] = db * g2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                    }
                    y += 8;
                }
                qs += 8;
            }
        }
    }

    void dq_iq3_s(const fiq3s* x, float* y, int64_t k) {
        const int nb = (int)(k / 256);
        for (int i = 0; i < nb; i++) {
            const float d = f16f32(x[i].d);
            const uint8_t* qs = x[i].qs;
            const uint8_t* qh = x[i].qh;
            const uint8_t* signs = x[i].signs;
            for (int ib = 0; ib < 8; ib += 2) {
                const float db1 = d * (1 + 2 * (x[i].scales[ib / 2] & 0xf));
                const float db2 = d * (1 + 2 * (x[i].scales[ib / 2] >> 4));
                for (int l = 0; l < 4; ++l) {
                    const uint32_t h1 = ((uint32_t)qh[0] << (8 - 2 * l)) & 256;
                    const uint32_t h2 = ((uint32_t)qh[0] << (7 - 2 * l)) & 256;
                    const uint8_t* g1 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 0] | h1));
                    const uint8_t* g2 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 1] | h2));
                    for (int j = 0; j < 4; ++j) {
                        y[j + 0] = db1 * g1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                        y[j + 4] = db1 * g2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                    }
                    y += 8;
                }
                qs += 8; signs += 4;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t h1 = ((uint32_t)qh[1] << (8 - 2 * l)) & 256;
                    const uint32_t h2 = ((uint32_t)qh[1] << (7 - 2 * l)) & 256;
                    const uint8_t* g1 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 0] | h1));
                    const uint8_t* g2 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 1] | h2));
                    for (int j = 0; j < 4; ++j) {
                        y[j + 0] = db2 * g1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                        y[j + 4] = db2 * g2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                    }
                    y += 8;
                }
                qh += 2; qs += 8; signs += 4;
            }
        }
    }

    void dq_iq4_nl(const fiq4nl* x, float* y, int64_t k) {
        const int nb = (int)(k / 32);
        for (int i = 0; i < nb; i++) {
            const uint8_t* qs = x[i].qs;
            const float d = f16f32(x[i].d);
            for (int j = 0; j < 16; ++j) {
                y[j] = d * kvalues_iq4nl[qs[j] & 0xf];
                y[j + 16] = d * kvalues_iq4nl[qs[j] >> 4];
            }
            y += 32;
        }
    }

    void dq_iq4_xs(const fiq4xs* x, float* y, int64_t k) {
        const int nb = (int)(k / 256);
        for (int i = 0; i < nb; i++) {
            const uint8_t* qs = x[i].qs;
            const float d = f16f32(x[i].d);
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((x[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf)
                    | (((x[i].scales_h >> (2 * ib)) & 3) << 4);
                const float dl = d * (ls - 32);
                for (int j = 0; j < 16; ++j) {
                    y[j] = dl * kvalues_iq4nl[qs[j] & 0xf];
                    y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
                }
                y += 32; qs += 16;
            }
        }
    }

} // anonymous namespace

namespace fnx {

    const char* quant_ref_backend() {
        return "self-contained ggml reference dequant (single-TU, ggml-common.h tables)";
    }

    int64_t type_block_size(uint32_t type) {
        switch (type) {
        case 0: case 1: case 30: return 1;
        case 8:  return 32;
        case 20: return 32;
        case 42: return 64;
        case 12: case 13: case 14:
        case 16: case 17: case 18:
        case 21: case 22: case 23: return 256;
        default: return 0;
        }
    }

    bool dequantize_row(uint32_t type, const void* src, float* dst, int64_t n) {
        const int64_t bs = type_block_size(type);
        if (bs == 0 || n % bs != 0) return false;
        switch (type) {
        case 0:  dq_f32(src, dst, n); return true;
        case 1:  dq_f16(src, dst, n); return true;
        case 8:  dq_q8_0((const fq8_0*)src, dst, n); return true;
        case 12: dq_q4_K((const fq4_K*)src, dst, n); return true;
        case 13: dq_q5_K((const fq5_K*)src, dst, n); return true;
        case 14: dq_q6_K((const fq6_K*)src, dst, n); return true;
        case 16: dq_iq2_xxs((const fiq2xxs*)src, dst, n); return true;
        case 17: dq_iq2_xs((const fiq2xs*)src, dst, n); return true;
        case 18: dq_iq3_xxs((const fiq3xxs*)src, dst, n); return true;
        case 20: dq_iq4_nl((const fiq4nl*)src, dst, n); return true;
        case 21: dq_iq3_s((const fiq3s*)src, dst, n); return true;
        case 22: dq_iq2_s((const fiq2s*)src, dst, n); return true;
        case 23: dq_iq4_xs((const fiq4xs*)src, dst, n); return true;
        case 30: dq_bf16(src, dst, n); return true;
        case 42: dq_q2_0((const fq2_0*)src, dst, n); return true;
        default: return false;
        }
    }

} // namespace fnx