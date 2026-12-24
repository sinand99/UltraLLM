#include "vec_dot_avx2.h"
#include "iq_grids.h"
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <array>
#include <cstdio>
#include <vector>

namespace fnx {

    // ============================================================ helpers
    static inline float h2f(uint16_t h) {
        const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
        const uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
        const uint32_t man = (uint32_t)(h & 0x03FFu);
        uint32_t u;
        if (exp == 0) {
            if (man == 0) u = sign;
            else {
                uint32_t m = man; int e = -1;
                do { m <<= 1; ++e; } while ((m & 0x400u) == 0);
                m &= 0x3FFu;
                u = sign | ((uint32_t)(112 - e) << 23) | (m << 13);
            }
        }
        else if (exp == 31) {
            u = sign | 0x7F800000u | (man << 13);
        }
        else {
            u = sign | ((exp + 112u) << 23) | (man << 13);
        }
        float f; memcpy(&f, &u, 4);
        return f;
    }

    static inline float hsum256_single(__m256 a) {
        __m128 t = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        t = _mm_hadd_ps(t, t);
        t = _mm_hadd_ps(t, t);
        return _mm_cvtss_f32(t);
    }

    // sign byte -> 8 bytes of +1 / -1, for _mm256_sign_epi8.
    // (+1, not 0: sign_epi8 zeroes its input where the control byte is 0.)
    static const uint64_t* sgn_pm1() {
        static const std::array<uint64_t, 256> t = [] {
            std::array<uint64_t, 256> a{};
            for (int i = 0; i < 256; ++i) {
                uint64_t v = 0;
                for (int j = 0; j < 8; ++j)
                    v |= ((i & (1u << j)) ? 0xFFull : 0x01ull) << (8 * j);
                a[i] = v;
            }
            return a;
            }();
        return t.data();
    }

    // 32 signed bytes -> four 8-lane float vectors, lane order preserved.
    static inline void cvt32_i8_f32(__m256i v, __m256& f0, __m256& f1, __m256& f2, __m256& f3) {
        const __m128i lo = _mm256_castsi256_si128(v);
        const __m128i hi = _mm256_extracti128_si256(v, 1);
        f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
        f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
        f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
        f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
    }

    // sign byte -> 8 lanes of (+1/-1). 256 entries x 16 B = 4 KB, L1 resident.
    // Replaces the per-element (signs & kmask[j]) ? -1 : 1 branch.
    namespace {
        struct SgnTab {
            alignas(16) int8_t v[256][16];
            SgnTab() {
                for (int s = 0; s < 256; ++s)
                    for (int j = 0; j < 16; ++j)
                        v[s][j] = (j < 8 && (s & (1 << j))) ? -1 : 1;
            }
        };
        static const SgnTab g_sgn;
    }
    static inline __m128i sgn8(uint8_t s) {
        return _mm_load_si128((const __m128i*)g_sgn.v[s]);
    }

    // acc += (db * signed_grid_bytes) * x  over 8 consecutive elements.
    // grid8 = the 8 grid bytes, low byte first (element order preserved).
    // (db*g)*sign == db*(signed g) exactly, so this is bit-identical to the
    // scalar decode it replaces.
    static inline void iq8(__m256& acc, uint64_t grid8, uint8_t sb, float db, const float* xp) {
        __m128i b = _mm_cvtsi64_si128((long long)grid8);
        b = _mm_sign_epi8(b, sgn8(sb));                       // negate lanes in place
        const __m256 q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b));
        acc = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(db), q),
            _mm256_loadu_ps(xp), acc);
    }


    // ============================================================ IQ4_XS (type 23)
    static float vdot_iq4_xs(const uint8_t* row, const float* x, int64_t n) {
        using namespace iq;
        const int64_t nb = n / QK_K;
        const __m128i lut = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
        const __m128i m4 = _mm_set1_epi8(0x0F);
        __m256 acc = _mm256_setzero_ps();

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * BLOCK_IQ4_XS_SIZE;
            const float d = h2f(*(const uint16_t*)p);
            const uint16_t scales_h = *(const uint16_t*)(p + 2);
            const uint8_t* scales_l = p + 4;
            const uint8_t* qs = p + 8;
            const float* xb = x + (size_t)b * QK_K;

            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
                    | (((scales_h >> (2 * ib)) & 3) << 4);
                const float dl = d * (float)(ls - 32);
                const __m256 vd = _mm256_set1_ps(dl);
                const uint8_t* q = qs + 16 * ib;

                __m128i raw = _mm_loadu_si128((const __m128i*)q);
                __m128i lo_nib = _mm_and_si128(raw, m4);
                __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);
                __m128i v0 = _mm_shuffle_epi8(lut, lo_nib);
                __m128i v1 = _mm_shuffle_epi8(lut, hi_nib);

                __m256 qf0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0));
                __m256 qf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0, 8)));
                __m256 qf2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v1));
                __m256 qf3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v1, 8)));

                const float* xp = xb + 32 * ib;
                acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, qf0), _mm256_loadu_ps(xp + 0), acc);
                acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, qf1), _mm256_loadu_ps(xp + 8), acc);
                acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, qf2), _mm256_loadu_ps(xp + 16), acc);
                acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, qf3), _mm256_loadu_ps(xp + 24), acc);
            }
        }
        return hsum256_single(acc);
    }

    // ============================================================ Q6_K (type 14)
    static float vdot_q6_k(const uint8_t* row, const float* x, int64_t n) {
        using namespace iq;
        const int64_t nb = n / QK_K;
        float sum = 0.0f;

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * BLOCK_Q6_K_SIZE;
            const uint8_t* ql = p;
            const uint8_t* qh = p + 128;
            const int8_t* sc = (const int8_t*)(p + 192);
            const float d = h2f(*(const uint16_t*)(p + 208));
            const float* xb = x + (size_t)b * QK_K;

            float decoded[QK_K];

            for (int half = 0; half < 2; ++half) {
                const uint8_t* qlh = ql + 64 * half;
                const uint8_t* qhh = qh + 32 * half;
                const int8_t* sch = sc + 8 * half;
                float* dh = decoded + 128 * half;

                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    // q1: elements 0-31 (low nibble of ql[l], qh bits 0-1)
                    const int q1 = (int)((qlh[l] & 0xF) | (((qhh[l] >> 0) & 3) << 4)) - 32;
                    dh[l + 0] = d * (float)sch[is + 0] * (float)q1;
                    // q2: elements 32-63 (low nibble of ql[l+32], qh bits 2-3)
                    const int q2 = (int)((qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4)) - 32;
                    dh[l + 32] = d * (float)sch[is + 2] * (float)q2;
                    // q3: elements 64-95 (high nibble of ql[l], qh bits 4-5)
                    const int q3 = (int)((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32;
                    dh[l + 64] = d * (float)sch[is + 4] * (float)q3;
                    // q4: elements 96-127 (high nibble of ql[l+32], qh bits 6-7)
                    const int q4 = (int)((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32;
                    dh[l + 96] = d * (float)sch[is + 6] * (float)q4;
                }
            }

            // AVX2 dot product over all 256 decoded elements
            __m256 acc = _mm256_setzero_ps();
            for (int i = 0; i < QK_K; i += 8) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(decoded + i),
                    _mm256_loadu_ps(xb + i), acc);
            }
            sum += hsum256_single(acc);
        }
        return sum;
    }

    // ============================================================ grid helpers (SIMD)
    // Sign byte -> 8-lane float sign mask (bit j flips lane j).
    static inline __m256 iq_sign_mask8(uint8_t signs, __m128i bit_sel, __m256i sgn_bit) {
        const __m128i sb = _mm_set1_epi8((char)signs);
        const __m128i hit = _mm_cmpeq_epi8(_mm_and_si128(sb, bit_sel), bit_sel);
        return _mm256_castsi256_ps(_mm256_and_si256(_mm256_cvtepi8_epi32(hit), sgn_bit));
    }
    // 8 packed grid bytes -> 8 floats (grid values are small positive ints).
    static inline __m256 iq_grid64_f32(uint64_t g8) {
        const __m128i gb = _mm_cvtsi64_si128((long long)g8);
        return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(gb));
    }
    // Two 4-byte grid words -> 8 floats: lanes 0..3 = g1[0..3], lanes 4..7 = g2[0..3].
    static inline __m256 iq_grid2x32_f32(uint32_t g1, uint32_t g2) {
        return iq_grid64_f32((uint64_t)g1 | ((uint64_t)g2 << 32));
    }

    // ============================================================ IQ2_S (type 22)
    static float vdot_iq2_s(const uint8_t* row, const float* x, int64_t n) {
        using namespace iq;
        const int64_t nb = n / QK_K;
        float sum = 0.0f;
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * BLOCK_IQ2_S_SIZE;
            const float d = h2f(*(const uint16_t*)p);
            const uint8_t* qs = p + 2;
            const uint8_t* qh = p + 66;
            const uint8_t* sc = p + 74;
            const uint8_t* sg = qs + 32;      // sign bytes live in qs[32..63]
            const float* xb = x + (size_t)b * QK_K;
            __m256 acc = _mm256_setzero_ps();
            for (int ib = 0; ib < 8; ++ib) {
                const float db0 = d * (0.5f + (float)(sc[ib] & 0x0f)) * 0.25f;
                const float db1 = d * (0.5f + (float)(sc[ib] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t hi = ((uint32_t)qh[ib] << (8 - 2 * l)) & 0x300u;
                    const uint64_t g8 = iq2s_grid[qs[4 * ib + l] | hi];
                    iq8(acc, g8, sg[4 * ib + l], (l < 2) ? db0 : db1,
                        xb + ib * 32 + l * 8);
                }
            }
            sum += hsum256_single(acc);
        }
        return sum;
    }

    // ============================================================ IQ3_XXS (type 18)
    static float vdot_iq3_xxs(const uint8_t* row, const float* x, int64_t n) {
        using namespace iq;
        const int64_t nb = n / QK_K;
        float sum = 0.0f;
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * BLOCK_IQ3_XXS_SIZE;
            const float d = h2f(*(const uint16_t*)p);
            const uint8_t* qs = p + 2;
            const uint8_t* ss = qs + 64;
            const float* xb = x + (size_t)b * QK_K;
            __m256 acc = _mm256_setzero_ps();
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t aux; memcpy(&aux, ss + 4 * ib, 4);
                const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t  sb = ksigns_iq2xs[(aux >> (7 * l)) & 127];
                    const uint32_t g1 = iq3xxs_grid[qs[8 * ib + 2 * l + 0]];
                    const uint32_t g2 = iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
                    iq8(acc, (uint64_t)g1 | ((uint64_t)g2 << 32), sb, db,
                        xb + ib * 32 + l * 8);
                }
            }
            sum += hsum256_single(acc);
        }
        return sum;
    }

    // ============================================================ IQ3_S (type 21)
    static float vdot_iq3_s(const uint8_t* row, const float* x, int64_t n) {
        using namespace iq;
        const int64_t nb = n / QK_K;
        float sum = 0.0f;
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * BLOCK_IQ3_S_SIZE;
            const float d = h2f(*(const uint16_t*)p);
            const uint8_t* qs = p + 2;
            const uint8_t* qh = p + 66;
            const uint8_t* sg = p + 74;
            const uint8_t* sc = p + 106;
            const float* xb = x + (size_t)b * QK_K;
            __m256 acc = _mm256_setzero_ps();
            for (int pr = 0; pr < 4; ++pr) {
                const float db1 = d * (float)(1 + 2 * (sc[pr] & 0x0f));
                const float db2 = d * (float)(1 + 2 * (sc[pr] >> 4));
                for (int hf = 0; hf < 2; ++hf) {
                    const float    db = hf ? db2 : db1;
                    const uint32_t hb = qh[2 * pr + hf];
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t h1 = (hb << (8 - 2 * l)) & 256u;
                        const uint32_t h2 = (hb << (7 - 2 * l)) & 256u;
                        const int qb = 16 * pr + 8 * hf + 2 * l;
                        const uint32_t g1 = iq3s_grid[qs[qb + 0] | h1];
                        const uint32_t g2 = iq3s_grid[qs[qb + 1] | h2];
                        iq8(acc, (uint64_t)g1 | ((uint64_t)g2 << 32),
                            sg[8 * pr + 4 * hf + l], db,
                            xb + (2 * pr + hf) * 32 + l * 8);
                    }
                }
            }
            sum += hsum256_single(acc);
        }
        return sum;
    }


    // ============================================================ IQ4_NL (type 20) - kept from before
    static float vdot_iq4_nl(const uint8_t* row, const float* x, int64_t n) {
        using namespace iq;
        const int64_t nb = n / 32;
        const __m128i lut = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
        const __m128i m4 = _mm_set1_epi8(0x0F);
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();

        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * BLOCK_IQ4_NL_SIZE;
            const float d = h2f(*(const uint16_t*)p);
            const __m256 vd = _mm256_set1_ps(d);
            const __m128i qs = _mm_loadu_si128((const __m128i*)(p + 2));
            const __m128i lo = _mm_and_si128(qs, m4);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(qs, 4), m4);
            const __m128i v0 = _mm_shuffle_epi8(lut, lo);
            const __m128i v1 = _mm_shuffle_epi8(lut, hi);
            const float* xb = x + (size_t)b * 32;

            __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0));
            __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0, 8)));
            __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v1));
            __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v1, 8)));

            acc0 = _mm256_fmadd_ps(_mm256_mul_ps(vd, q0), _mm256_loadu_ps(xb + 0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_mul_ps(vd, q1), _mm256_loadu_ps(xb + 8), acc1);
            acc0 = _mm256_fmadd_ps(_mm256_mul_ps(vd, q2), _mm256_loadu_ps(xb + 16), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_mul_ps(vd, q3), _mm256_loadu_ps(xb + 24), acc1);
        }
        __m256 s = _mm256_add_ps(acc0, acc1);
        return hsum256_single(s);
    }

    // ============================================================ Q2_0 (type 42)
    static float vdot_q2_0(const uint8_t* row, const float* x, int64_t n) {
        const int64_t nb = n / 64;
        const __m256i sh = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i m3 = _mm256_set1_epi32(3);
        const __m256  one = _mm256_set1_ps(1.0f);
        float sum = 0.0f;
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 18;
            const float d = h2f(*(const uint16_t*)p);
            const uint8_t* qs = p + 2;
            const float* xb = x + (size_t)b * 64;
            const __m256 vd = _mm256_set1_ps(d);
            __m256 acc = _mm256_setzero_ps();
            for (int g = 0; g < 8; ++g) {
                uint16_t u; memcpy(&u, qs + 2 * g, 2);
                const __m256i q = _mm256_and_si256(
                    _mm256_srlv_epi32(_mm256_set1_epi32((int)u), sh), m3);
                const __m256 qf = _mm256_sub_ps(_mm256_cvtepi32_ps(q), one);
                acc = _mm256_fmadd_ps(_mm256_mul_ps(qf, vd),
                    _mm256_loadu_ps(xb + 8 * g), acc);
            }
            sum += hsum256_single(acc);
        }
        return sum;
    }

    // ============================================================ x4: one decode, four dots
    // w is computed EXACTLY as in iq8 above -- same sign table, same
    // cvt chain, same (db * q) multiply -- then reused for four FMAs.
    // Per-column accumulation order and hsum position are unchanged,
    // so each out4[j] is bit-identical to vec_dot_fused(type,row,xj,n).
    static inline void iq8_x4(__m256* acc, uint64_t grid8, uint8_t sb, float db,
        const float* x0, const float* x1,
        const float* x2, const float* x3) {
        __m128i b = _mm_cvtsi64_si128((long long)grid8);
        b = _mm_sign_epi8(b, sgn8(sb));
        const __m256 q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b));
        const __m256 w = _mm256_mul_ps(_mm256_set1_ps(db), q);
        acc[0] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x0), acc[0]);
        acc[1] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x1), acc[1]);
        acc[2] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x2), acc[2]);
        acc[3] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x3), acc[3]);
    }

#define X4_ZERO __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), \
                                  _mm256_setzero_ps(), _mm256_setzero_ps() }

    static void vdot_iq3_xxs_x4(const uint8_t* row,
        const float* x0, const float* x1, const float* x2, const float* x3,
        int64_t n, float* out) {
        using namespace iq;
        const int64_t nb = n / QK_K;
        float sum[4] = { 0.f, 0.f, 0.f, 0.f };
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * BLOCK_IQ3_XXS_SIZE;
            const float d = h2f(*(const uint16_t*)p);
            const uint8_t* qs = p + 2;
            const uint8_t* ss = qs + 64;
            const size_t off = (size_t)b * QK_K;
            X4_ZERO;
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t aux; memcpy(&aux, ss + 4 * ib, 4);
                const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t  sb = ksigns_iq2xs[(aux >> (7 * l)) & 127];
                    const uint32_t g1 = iq3xxs_grid[qs[8 * ib + 2 * l + 0]];
                    const uint32_t g2 = iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
                    const size_t o = off + ib * 32 + l * 8;
                    iq8_x4(acc, (uint64_t)g1 | ((uint64_t)g2 << 32), sb, db,
                        x0 + o, x1 + o, x2 + o, x3 + o);
                }
            }
            for (int j = 0; j < 4; ++j) sum[j] += hsum256_single(acc[j]);
        }
        for (int j = 0; j < 4; ++j) out[j] = sum[j];
    }

    static void vdot_iq2_s_x4(const uint8_t* row,
        const float* x0, const float* x1, const float* x2, const float* x3,
        int64_t n, float* out) {
        using namespace iq;
        const int64_t nb = n / QK_K;
        float sum[4] = { 0.f, 0.f, 0.f, 0.f };
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * BLOCK_IQ2_S_SIZE;
            const float d = h2f(*(const uint16_t*)p);
            const uint8_t* qs = p + 2;
            const uint8_t* qh = p + 66;
            const uint8_t* sc = p + 74;
            const uint8_t* sg = qs + 32;
            const size_t off = (size_t)b * QK_K;
            X4_ZERO;
            for (int ib = 0; ib < 8; ++ib) {
                const float db0 = d * (0.5f + (float)(sc[ib] & 0x0f)) * 0.25f;
                const float db1 = d * (0.5f + (float)(sc[ib] >> 4)) * 0.25f;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t hi = ((uint32_t)qh[ib] << (8 - 2 * l)) & 0x300u;
                    const uint64_t g8 = iq2s_grid[qs[4 * ib + l] | hi];
                    const size_t o = off + ib * 32 + l * 8;
                    iq8_x4(acc, g8, sg[4 * ib + l], (l < 2) ? db0 : db1,
                        x0 + o, x1 + o, x2 + o, x3 + o);
                }
            }
            for (int j = 0; j < 4; ++j) sum[j] += hsum256_single(acc[j]);
        }
        for (int j = 0; j < 4; ++j) out[j] = sum[j];
    }

    static void vdot_iq3_s_x4(const uint8_t* row,
        const float* x0, const float* x1, const float* x2, const float* x3,
        int64_t n, float* out) {
        using namespace iq;
        const int64_t nb = n / QK_K;
        float sum[4] = { 0.f, 0.f, 0.f, 0.f };
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * BLOCK_IQ3_S_SIZE;
            const float d = h2f(*(const uint16_t*)p);
            const uint8_t* qs = p + 2;
            const uint8_t* qh = p + 66;
            const uint8_t* sg = p + 74;
            const uint8_t* sc = p + 106;
            const size_t off = (size_t)b * QK_K;
            X4_ZERO;
            for (int pr = 0; pr < 4; ++pr) {
                const float db1 = d * (float)(1 + 2 * (sc[pr] & 0x0f));
                const float db2 = d * (float)(1 + 2 * (sc[pr] >> 4));
                for (int hf = 0; hf < 2; ++hf) {
                    const float    db = hf ? db2 : db1;
                    const uint32_t hb = qh[2 * pr + hf];
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t h1 = (hb << (8 - 2 * l)) & 256u;
                        const uint32_t h2 = (hb << (7 - 2 * l)) & 256u;
                        const int qb = 16 * pr + 8 * hf + 2 * l;
                        const uint32_t g1 = iq3s_grid[qs[qb + 0] | h1];
                        const uint32_t g2 = iq3s_grid[qs[qb + 1] | h2];
                        const size_t o = off + (2 * pr + hf) * 32 + l * 8;
                        iq8_x4(acc, (uint64_t)g1 | ((uint64_t)g2 << 32),
                            sg[8 * pr + 4 * hf + l], db,
                            x0 + o, x1 + o, x2 + o, x3 + o);
                    }
                }
            }
            for (int j = 0; j < 4; ++j) sum[j] += hsum256_single(acc[j]);
        }
        for (int j = 0; j < 4; ++j) out[j] = sum[j];
    }

#undef X4_ZERO

    bool vec_dot_fused_x4_supported(uint32_t type, int64_t n) {
        if (n <= 0 || (n % 256) != 0) return false;
        return type == 18 || type == 21 || type == 22;
    }

    bool vec_dot_fused_x4(uint32_t type, const uint8_t* row,
        const float* x0, const float* x1,
        const float* x2, const float* x3,
        int64_t n, float* out4) {
        if (!row || !x0 || !x1 || !x2 || !x3 || !out4) return false;
        if (!vec_dot_fused_x4_supported(type, n)) return false;
        switch (type) {
        case 18: vdot_iq3_xxs_x4(row, x0, x1, x2, x3, n, out4); return true;
        case 21: vdot_iq3_s_x4(row, x0, x1, x2, x3, n, out4);   return true;
        case 22: vdot_iq2_s_x4(row, x0, x1, x2, x3, n, out4);   return true;
        default: return false;
        }
    }

    // ============================================================ dn4: phase B
    // One 8-lane weight vector, four FMAs. w is computed EXACTLY as in
    // vdot_iq4_nl: mul(vd, cvtepi32_ps(cvtepi8_epi32(v))). Only one q
    // vector is live at a time to keep 8 accumulators + vd + w inside
    // the 16 ymm registers.
    static inline void iq4nl_q4(__m256* acc, __m256 vd, __m128i v,
        const float* x0, const float* x1,
        const float* x2, const float* x3, size_t o) {
        const __m256 w = _mm256_mul_ps(vd,
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)));
        acc[0] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x0 + o), acc[0]);
        acc[1] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x1 + o), acc[1]);
        acc[2] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x2 + o), acc[2]);
        acc[3] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x3 + o), acc[3]);
    }

    static void vdot_iq4_nl_dn4(const uint8_t* row,
        const float* x0, const float* x1,
        const float* x2, const float* x3,
        int64_t n, float* out) {
        using namespace iq;
        const int64_t nb = n / 32;
        const __m128i lut = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);
        const __m128i m4 = _mm_set1_epi8(0x0F);
        // TWO accumulators per column, matching vdot_iq4_nl exactly.
        __m256 a0[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(),
                         _mm256_setzero_ps(), _mm256_setzero_ps() };
        __m256 a1[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(),
                         _mm256_setzero_ps(), _mm256_setzero_ps() };
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * BLOCK_IQ4_NL_SIZE;
            const float d = h2f(*(const uint16_t*)p);
            const __m256 vd = _mm256_set1_ps(d);
            const __m128i qs = _mm_loadu_si128((const __m128i*)(p + 2));
            const __m128i lo = _mm_and_si128(qs, m4);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(qs, 4), m4);
            const __m128i v0 = _mm_shuffle_epi8(lut, lo);
            const __m128i v1 = _mm_shuffle_epi8(lut, hi);
            const size_t off = (size_t)b * 32;
            // single-x order: q0->acc0@+0, q1->acc1@+8, q2->acc0@+16, q3->acc1@+24
            iq4nl_q4(a0, vd, v0, x0, x1, x2, x3, off + 0);
            iq4nl_q4(a1, vd, _mm_srli_si128(v0, 8), x0, x1, x2, x3, off + 8);
            iq4nl_q4(a0, vd, v1, x0, x1, x2, x3, off + 16);
            iq4nl_q4(a1, vd, _mm_srli_si128(v1, 8), x0, x1, x2, x3, off + 24);
        }
        out[0] = hsum256_single(_mm256_add_ps(a0[0], a1[0]));
        out[1] = hsum256_single(_mm256_add_ps(a0[1], a1[1]));
        out[2] = hsum256_single(_mm256_add_ps(a0[2], a1[2]));
        out[3] = hsum256_single(_mm256_add_ps(a0[3], a1[3]));
    }

    static void vdot_q2_0_dn4(const uint8_t* row,
        const float* x0, const float* x1,
        const float* x2, const float* x3,
        int64_t n, float* out) {
        const int64_t nb = n / 64;
        const __m256i sh = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i m3 = _mm256_set1_epi32(3);
        const __m256  one = _mm256_set1_ps(1.0f);
        float sum[4] = { 0.f, 0.f, 0.f, 0.f };
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* p = row + (size_t)b * 18;
            const float d = h2f(*(const uint16_t*)p);
            const uint8_t* qs = p + 2;
            const size_t off = (size_t)b * 64;
            const __m256 vd = _mm256_set1_ps(d);
            __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(),
                              _mm256_setzero_ps(), _mm256_setzero_ps() };
            for (int g = 0; g < 8; ++g) {
                uint16_t u; memcpy(&u, qs + 2 * g, 2);
                const __m256i q = _mm256_and_si256(
                    _mm256_srlv_epi32(_mm256_set1_epi32((int)u), sh), m3);
                // same order as single-x: sub(cvt(q),one) THEN mul(...,vd)
                const __m256 w = _mm256_mul_ps(
                    _mm256_sub_ps(_mm256_cvtepi32_ps(q), one), vd);
                const size_t o = off + (size_t)(8 * g);
                acc[0] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x0 + o), acc[0]);
                acc[1] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x1 + o), acc[1]);
                acc[2] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x2 + o), acc[2]);
                acc[3] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x3 + o), acc[3]);
            }
            // per-block hsum + scalar accumulate, exactly as single-x
            sum[0] += hsum256_single(acc[0]);
            sum[1] += hsum256_single(acc[1]);
            sum[2] += hsum256_single(acc[2]);
            sum[3] += hsum256_single(acc[3]);
        }
        out[0] = sum[0]; out[1] = sum[1]; out[2] = sum[2]; out[3] = sum[3];
    }

    bool vec_dot_fused_dn4_supported(uint32_t type, int64_t n) {
        if (n <= 0) return false;
        if (type == 20) return (n % 32) == 0;   // IQ4_NL
        if (type == 42) return (n % 64) == 0;   // Q2_0
        return false;
    }

    bool vec_dot_fused_dn4(uint32_t type, const uint8_t* row,
        const float* x0, const float* x1,
        const float* x2, const float* x3,
        int64_t n, float* out4) {
        if (!row || !x0 || !x1 || !x2 || !x3 || !out4) return false;
        if (!vec_dot_fused_dn4_supported(type, n)) return false;
        if (type == 20) { vdot_iq4_nl_dn4(row, x0, x1, x2, x3, n, out4); return true; }
        vdot_q2_0_dn4(row, x0, x1, x2, x3, n, out4);
        return true;
    }


    // ============================================================ dispatch
    bool vec_dot_fused_supported(uint32_t type, int64_t n) {
        if (n <= 0) return false;
        switch (type) {
        case 14: return (n % 256) == 0; // Q6_K
        case 18: return (n % 256) == 0; // IQ3_XXS
        case 20: return (n % 32) == 0;  // IQ4_NL
        case 21: return (n % 256) == 0; // IQ3_S
        case 22: return (n % 256) == 0; // IQ2_S
        case 23: return (n % 256) == 0; // IQ4_XS
        case 42: return (n % 64) == 0;  // Q2_0
        default: return false;
        }
    }

    bool vec_dot_fused(uint32_t type, const uint8_t* row, const float* x, int64_t n, float& out) {
        if (!row || !x || !vec_dot_fused_supported(type, n)) return false;
        switch (type) {
        case 14: out = vdot_q6_k(row, x, n);   return true;
        case 18: out = vdot_iq3_xxs(row, x, n); return true;
        case 20: out = vdot_iq4_nl(row, x, n);  return true;
        case 21: out = vdot_iq3_s(row, x, n);   return true;
        case 22: out = vdot_iq2_s(row, x, n);   return true;
        case 23: out = vdot_iq4_xs(row, x, n);  return true;
        case 42: out = vdot_q2_0(row, x, n); return true;
        default: return false;
        }
    }

    // ============================================================ P11-G4
    // Q8_K/Q8_0 activation dots for the MoE CPU tier. The model's expert
    // weights are IQ3_XXS (gate/up, n=2560) and IQ4_NL (down, n=640); the
    // kernels below are the VERBATIM llama.cpp ggml_vec_dot_* AVX2 bodies
    // from Strata's pinned ggml (third_party/strata-ggml
    // ggml/src/ggml-cpu/arch/x86/quants.c, mirrored in Strata
    // src/quant/x86/x86_dots.inc), so CPU-tier numbers equal the ones
    // Strata's CPU expert lane produces for the same bytes.
    struct q8K_blk { int8_t qs[256]; float d; };              // block_q8_K (prefix)
    struct q80_blk { uint16_t d; int8_t qs[32]; };            // block_q8_0, vendor layout
    static inline __m256i q8_sgn_half(const uint8_t* m8, int half) {
        const __m256i sb = _mm256_shuffle_epi8(
            _mm256_set1_epi64x((long long)*(const uint64_t*)m8),
            half ? _mm256_setr_epi8(4,4,4,4,4,4,4,4, 5,5,5,5,5,5,5,5, 6,6,6,6,6,6,6,6, 7,7,7,7,7,7,7,7)
                 : _mm256_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3));
        const __m256i sel = _mm256_set1_epi64x((long long)0x8040201008040201ull);
        return _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sb, sel), sel),
                               _mm256_set1_epi8(1));
    }
    // Fmt32<121>: IQ3_S gather decode, one gather per 32-value half.
    static inline void q8_decode121(const uint8_t* b, int j, int half,
        __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t h = b[66 + 2 * j + half];
        const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)q));
        const __m256i hb = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32((int)h),
            _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1)), _mm256_set1_epi32(0x100));
        g = _mm256_i32gather_epi32((const int*)iq::iq3s_grid,
            _mm256_or_si256(lo, hb), 4);
        sgn = q8_sgn_half(b + 74 + 8 * j, half);
        const uint8_t s = b[106 + j];
        sc = _mm256_set1_epi16((short)(half ? 2 * (s >> 4) + 1 : 2 * (s & 15) + 1));
    }
    // row_dot_ggml_one (TY=21/121): integer maddubs/madd against the q8_K act.
    static float q8_row_dot_121(const uint8_t* row, int nblocks, const q8K_blk* y) {
        __m256 accum = _mm256_setzero_ps();
        for (int i = 0; i < nblocks; ++i) {
            const uint8_t* blk = row + (size_t)i * 110;
            __m256i sums[2] = { _mm256_setzero_si256(), _mm256_setzero_si256() };
            for (int j = 0; j < 4; ++j)
                for (int half = 0; half < 2; ++half) {
                    __m256i g, sgn, sc;
                    q8_decode121(blk, j, half, g, sgn, sc);
                    const __m256i act = _mm256_loadu_si256(
                        (const __m256i*)(y[i].qs + 64 * j + 32 * half));
                    sums[half] = _mm256_add_epi32(sums[half], _mm256_madd_epi16(
                        _mm256_maddubs_epi16(g, _mm256_sign_epi8(act, sgn)), sc));
                }
            const float d = h2f((uint16_t)blk[0] | ((uint16_t)blk[1] << 8)) * y[i].d;
            accum = _mm256_fmadd_ps(_mm256_set1_ps(d),
                _mm256_cvtepi32_ps(_mm256_add_epi32(sums[0], sums[1])), accum);
        }
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(accum), _mm256_extractf128_ps(accum, 1));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_movehdup_ps(s));
        return _mm_cvtss_f32(s);
    }

    // The integer row kernel needs no n % 256: each IQ3(x) block decodes to
    // a fixed number of values per step (16 per 2-bit code for IQ3_XXS,
    // 32 per half for IQ3_S) and the matching activation slice is always
    // 32 int8 within one 256-value q8_K block. n must be a whole number of
    // blocks: IQ3_XXS block=32 (model: 2560 cols), IQ3_S block=256.
    bool vdf_q8_dot_supported(uint32_t type, int64_t n) {
        // q8_K activation blocks (QK=256) match IQ3_XXS and IQ3_S blocks.
        return (type == 18 || type == 21) && n > 0 && (n % 256) == 0;
    }
    size_t vdf_q8_bytes(int64_t n) {
        // q8_K blocks of 256: ceil over IQ3_XXS n % 256 (tail never read)
        return n > 0 ? (size_t)((n + 255) / 256) * sizeof(q8K_blk) : 0;
    }
    // ggml q8_K quantization (256-value blocks, float scale), Strata's ref form.
    void vdf_q8_quant(const float* x, int64_t n, uint8_t* y) {
        q8K_blk* out = (q8K_blk*)y;
        for (int64_t b = 0; b < (n + 255) / 256; ++b) {
            const int64_t rem = n - b * 256;           // IQ3_XXS tails
            const int len = rem < 256 ? (int)rem : 256;
            float amax = 0.f; int mi = 0;
            for (int k = 0; k < 256; ++k) {
                float a = fabsf(x[b * 256 + k]);
                if (a > amax) { amax = a; mi = k; }
            }
            if (!amax) { out[b].d = 0.f; memset(out[b].qs, 0, 256); continue; }
            const float iscale = -127.f / x[b * 256 + mi];
            for (int k = 0; k < len; ++k) {
                int v = (int)lrintf(x[b * 256 + k] * iscale);
                out[b].qs[k] = (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v);
            }
            memset(out[b].qs + len, 0, (size_t)(256 - len));   // never read
            out[b].d = amax / 127.0f;
        }
    }
    // ggml_vec_dot_iq3_xxs_q8_K, AVX2 body VERBATIM (strata-ggml
    // ggml/src/ggml-cpu/arch/x86/quants.c:3260): 98 B blocks (2 d + qs[64]
    // + 32 B scale words), 8 super-blocks of 32 values, q8_K activation.
    // The only substitution is keven_signs_q2xs as a constexpr table (same
    // bytes; static_assert pins entries 0/1).
    struct Q8EvenSigns {
        uint64_t v[128];
        constexpr Q8EvenSigns() : v{} {
            for (int i = 0; i < 128; ++i) {
                int par = 0;
                for (int k = 0; k < 7; ++k) par ^= (i >> k) & 1;
                const int s = i | (par << 7);              // == ksigns_iq2xs[i]
                uint64_t r = 0;
                for (int k = 0; k < 8; ++k) r |= (uint64_t)((s >> k) & 1 ? 0xFF : 0x01) << (8 * k);
                v[i] = r;
            }
        }
    };
    static constexpr Q8EvenSigns q8_esigns{};
    static_assert(q8_esigns.v[0] == 0x0101010101010101ull && q8_esigns.v[1] == 0xFF010101010101FFull,
                  "keven_signs_q2xs: byte k = 0xFF when bit k of ksigns_iq2xs[i] is set");

    static float vdot_iq3_xxs_q8k(const uint8_t* vx, int nb, const q8K_blk* y) {
        using namespace iq;
        const uint64_t* signs64 = (const uint64_t*)q8_esigns.v;
        uint32_t aux32[2];
        __m256 accumf = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* xb = vx + (size_t)i * 98;
            uint16_t dh; memcpy(&dh, xb, 2);
            const float d = h2f(dh) * y[i].d;
            const uint8_t* q3 = xb + 2;                  // qs[64]
            const uint8_t* gas = xb + 2 + 64;             // 32 B scale words
            const int8_t* q8 = y[i].qs;
            __m256i sumi1 = _mm256_setzero_si256();
            __m256i sumi2 = _mm256_setzero_si256();
            for (int ib32 = 0; ib32 < 8; ib32 += 2) {     // 8 super-blocks / 2
                const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                const __m256i q2_1 = _mm256_set_epi32(
                    (int)iq::iq3xxs_grid[q3[7]], (int)iq::iq3xxs_grid[q3[6]], (int)iq::iq3xxs_grid[q3[5]], (int)iq::iq3xxs_grid[q3[4]],
                    (int)iq::iq3xxs_grid[q3[3]], (int)iq::iq3xxs_grid[q3[2]], (int)iq::iq3xxs_grid[q3[1]], (int)iq::iq3xxs_grid[q3[0]]);
                q3 += 8;
                const __m256i q2_2 = _mm256_set_epi32(
                    (int)iq3xxs_grid[q3[7]], (int)iq3xxs_grid[q3[6]], (int)iq3xxs_grid[q3[5]], (int)iq3xxs_grid[q3[4]],
                    (int)iq3xxs_grid[q3[3]], (int)iq3xxs_grid[q3[2]], (int)iq3xxs_grid[q3[1]], (int)iq3xxs_grid[q3[0]]);
                q3 += 8;
                memcpy(aux32, gas, 8); gas += 8;
                const __m256i s2_1 = _mm256_set_epi64x(
                    (long long)signs64[(aux32[0] >> 21) & 127], (long long)signs64[(aux32[0] >> 14) & 127],
                    (long long)signs64[(aux32[0] >> 7) & 127], (long long)signs64[(aux32[0] >> 0) & 127]);
                const __m256i s2_2 = _mm256_set_epi64x(
                    (long long)signs64[(aux32[1] >> 21) & 127], (long long)signs64[(aux32[1] >> 14) & 127],
                    (long long)signs64[(aux32[1] >> 7) & 127], (long long)signs64[(aux32[1] >> 0) & 127]);
                const __m256i q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
                const __m256i q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
                const __m256i dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
                const __m256i dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
                const uint16_t ls1 = (uint16_t)(aux32[0] >> 28);
                const uint16_t ls2 = (uint16_t)(aux32[1] >> 28);
                const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16((short)(2 * ls1 + 1)));
                const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16((short)(2 * ls2 + 1)));
                sumi1 = _mm256_add_epi32(sumi1, p1);
                sumi2 = _mm256_add_epi32(sumi2, p2);
            }
            accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
        }
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(accumf), _mm256_extractf128_ps(accumf, 1));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_movehdup_ps(s));
        return 0.25f * _mm_cvtss_f32(s);
    }
    bool vdf_q8_dot(uint32_t type, const uint8_t* row, int64_t n, const uint8_t* y, float& out) {
        if (!vdf_q8_dot_supported(type, n) || !row || !y) return false;
        out = type == 18 ? vdot_iq3_xxs_q8k(row, (int)(n / 256), (const q8K_blk*)y)
                         : q8_row_dot_121(row, (int)(n / 256), (const q8K_blk*)y);
        return true;
    }

    // ---- ggml_vec_dot_iq4_nl_q8_0, AVX2 body verbatim (Strata
    // x86_dots.inc:432 = strata-ggml arch/x86/quants.c), q8_0 layout from
    // vendor ggml-common.h: { uint16 d(f16); int8 qs[32]; }.
    static float vdot_iq4_nl_q80(const uint8_t* vx, int nb, const uint8_t* vy) {
        const q80_blk* y = (const q80_blk*)vy;
        int ib = 0;
        float sumf = 0.0f;
        const __m128i values128 = _mm_loadu_si128((const __m128i*)iq::kvalues_iq4nl);
        const __m128i m4b = _mm_set1_epi8(0x0f);
        const __m256i mone = _mm256_set1_epi16(1);
        __m256 accum1 = _mm256_setzero_ps();
        __m256 accum2 = _mm256_setzero_ps();
        for (; ib + 1 < nb; ib += 2) {
            const __m128i q4bits_1 = _mm_loadu_si128((const __m128i*)(vx + (size_t)(ib + 0) * 18 + 2));
            const __m128i q4bits_2 = _mm_loadu_si128((const __m128i*)(vx + (size_t)(ib + 1) * 18 + 2));
            const __m256i q8b_1 = _mm256_loadu_si256((const __m256i*)y[ib + 0].qs);
            const __m256i q8b_2 = _mm256_loadu_si256((const __m256i*)y[ib + 1].qs);
            const __m256i q4b_1 = _mm256_set_m128i(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b)),
                                                   _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b)));
            const __m256i q4b_2 = _mm256_set_m128i(_mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b)),
                                                   _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b)));
            const __m256i p16_1 = _mm256_maddubs_epi16(_mm256_sign_epi8(q4b_1, q4b_1), _mm256_sign_epi8(q8b_1, q4b_1));
            const __m256i p16_2 = _mm256_maddubs_epi16(_mm256_sign_epi8(q4b_2, q4b_2), _mm256_sign_epi8(q8b_2, q4b_2));
            const __m256i p_1 = _mm256_madd_epi16(p16_1, mone);
            const __m256i p_2 = _mm256_madd_epi16(p16_2, mone);
            uint16_t d1, d2;
            memcpy(&d1, vx + (size_t)(ib + 0) * 18, 2);
            memcpy(&d2, vx + (size_t)(ib + 1) * 18, 2);
            accum1 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(y[ib + 0].d) * h2f(d1)), _mm256_cvtepi32_ps(p_1), accum1);
            accum2 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(y[ib + 1].d) * h2f(d2)), _mm256_cvtepi32_ps(p_2), accum2);
        }
        {
            const __m256 acc = _mm256_add_ps(accum1, accum2);
            __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            s = _mm_add_ss(s, _mm_movehdup_ps(s));
            sumf = _mm_cvtss_f32(s);
        }
        for (; ib < nb; ++ib) {
            const uint8_t* xb = vx + (size_t)ib * 18;
            uint16_t db; memcpy(&db, xb, 2);
            const float d = h2f(y[ib].d) * h2f(db);
            int sumi1 = 0, sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += y[ib].qs[j] * iq::kvalues_iq4nl[xb[2 + j] & 0xf];
                sumi2 += y[ib].qs[j + 16] * iq::kvalues_iq4nl[xb[2 + j] >> 4];
            }
            sumf += d * (float)(sumi1 + sumi2);   // unfused: ggml's contract
        }
        return sumf;
    }
    bool vdf_q80_dot(uint32_t type, const uint8_t* row, int64_t n, const uint8_t* y, float& out) {
        if (type != 20 || n <= 0 || (n % 32) != 0 || !row || !y) return false;   // IQ4_NL
        out = vdot_iq4_nl_q80(row, (int)(n / 32), y);
        return true;
    }
    size_t vdf_q80_bytes(int64_t n) { return (n > 0 && n % 32 == 0) ? (size_t)(n / 32) * 34 : 0; }
    static uint16_t f2h_local(float f) {   // RN f32 -> f16, subnormal-safe
        uint32_t b; memcpy(&b, &f, 4);
        uint16_t s = (uint16_t)((b >> 16) & 0x8000u);
        int e = (int)((b >> 23) & 0xFFu) - 127 + 15;
        uint32_t m = b & 0x7FFFFFu;
        if (e >= 31) return s | 0x7C00u;                       // inf/nan range
        if (e <= 0) {                                          // subnormal
            m |= 0x800000u;
            uint32_t r = m >> (14 - e);
            if ((m >> (13 - e)) & 1u) r++;                     // RN
            return s | (uint16_t)r;
        }
        uint16_t r = (uint16_t)((e << 10) | (m >> 13));
        if ((m & 0x1000u) && ((m & 0xFFFu) || (r & 1u))) r++;  // RN tie-to-even
        return s | r;
    }
    void vdf_q80_quant(const float* x, int64_t n, uint8_t* y) {   // ggml quantize_row_q8_0
        q80_blk* out = (q80_blk*)y;
        for (int64_t b = 0; b < n / 32; ++b) {
            float amax = 0.f;
            for (int j = 0; j < 32; ++j) { float a = fabsf(x[b * 32 + j]); if (a > amax) amax = a; }
            const float amaxd = amax / 127.0f;
            float rn; { __m128 vv = _mm_set_ss(amaxd); _mm_store_ss(&rn, vv); }  // RN via FPU state
            out[b].d = f2h_local(rn);
            const float rd = h2f(out[b].d);
            const float id = rd ? 1.0f / rd : 0.0f;
            for (int j = 0; j < 32; ++j) out[b].qs[j] = (int8_t)lrintf(x[b * 32 + j] * id);
        }
    }

    // Selftest: the integer paths must match vec_dot_fused fed the
    // DEQUANTIZED activation (same real-valued products, only float
    // accumulation order may differ, rel < 1e-5). Catches wrong
    // grid/shift/sign/scale wiring for every model format: 18/21 q8_K, 20 q8_0.
    static bool vdf_q8_selftest_fmt(uint32_t type) {
        const int64_t n = type == 20 ? 640 : 512;
        const size_t bsize = type == 20 ? 18 : (type == 18 ? 98 : 110);
        std::vector<float> x((size_t)n), xd((size_t)n);
        std::vector<uint8_t> row((size_t)(n / (type == 20 ? 32 : 256)) * bsize),
            y(type == 20 ? vdf_q80_bytes(n) : vdf_q8_bytes(n));
        uint32_t sd = 20261224u;
        auto rnd = [&]() { sd = sd * 1664525u + 1013904223u; return sd; };
        for (int64_t i = 0; i < n; ++i) x[i] = ((float)(rnd() % 2001u) - 1000.0f) / 1000.0f;
        for (size_t i = 0; i < row.size(); ++i) row[i] = (uint8_t)rnd();
        // normal (non-subnormal, non-inf) weight scales so both paths decode
        // identical values: d bits 0x2C00 (~0.0039) per block
        for (size_t b = 0; b * bsize < row.size(); ++b) { row[b * bsize] = 0x00; row[b * bsize + 1] = 0x2C; }
        float a = 0.f, r = 0.f;
        if (type == 20) {
            vdf_q80_quant(x.data(), n, y.data());
            const q80_blk* y8 = (const q80_blk*)y.data();
            for (int64_t i = 0; i < n; ++i) xd[i] = (float)y8[i / 32].qs[i % 32] * h2f(y8[i / 32].d);
            if (!vdf_q80_dot(20, row.data(), n, y.data(), a)) return false;
        } else {
            vdf_q8_quant(x.data(), n, y.data());
            const q8K_blk* yb = (const q8K_blk*)y.data();
            for (int64_t i = 0; i < n; ++i) xd[i] = (float)yb[i / 256].qs[i % 256] * yb[i / 256].d;
            if (!vdf_q8_dot(type, row.data(), n, y.data(), a)) return false;
        }
        if (!vec_dot_fused(type, row.data(), xd.data(), n, r)) return false;
        const float scale = fabsf(r) > 1.0f ? fabsf(r) : 1.0f;
        if (fabsf(a - r) / scale > 1e-5f) {
            fprintf(stderr, "vdf_q8 selftest t=%u: int=%.6f ref=%.6f rel=%.3e\n",
                type, a, r, fabsf(a - r) / scale);
            return false;
        }
        return true;
    }
    bool vdf_q8_selftest() {
        return vdf_q8_selftest_fmt(18) && vdf_q8_selftest_fmt(20) && vdf_q8_selftest_fmt(21);
    }

} // namespace fnx