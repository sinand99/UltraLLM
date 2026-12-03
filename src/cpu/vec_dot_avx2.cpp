#include "vec_dot_avx2.h"
#include "iq_grids.h"
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <array>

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

} // namespace fnx