#pragma once
// ============================================================================
// fnx_conv.h — P2a: transposed + vectorized causal conv for GDN and PLE.
//
// The current loop is channel-major:
//     for c in 0..C:  for t:  for k in 0..K:  acc += w[c*K+k] * src_k[c]
// With C=10240 and K=4 that is 4 loads per channel with a C*4-byte stride
// between taps: 40,960 cache lines per layer, 1.47M per token, single-threaded.
//
// Transposing the weight to [K][C] ONCE at load turns the inner loop into K
// contiguous 8-wide multiply-adds per channel block. Same operands, same
// k-ascending order, so the result can be bit-identical.
//
// BIT-EXACTNESS CAVEAT: MSVC contracts `acc += w*x` into an FMA under
// /fp:fast with /arch:AVX2. Whether the existing scalar loop is mul+add or
// FMA depends on the flags it was compiled with. Both variants are provided
// and fnx_convtest reports which one matches. Do not assume.
//
// Header-only. No ModelSpec, no CUDA, no Win32.
// ============================================================================

#include <cstdint>
#include <cstddef>
#include <vector>
#include <immintrin.h>

namespace fnx {
namespace conv {

// ---------------------------------------------------------------- layout
// w is [C][K] (K contiguous per channel, as flat_load produces).
// returns [K][C].
inline std::vector<float> transpose(const float* w, int64_t C, int64_t K) {
    std::vector<float> t((size_t)C * (size_t)K);
    for (int64_t k = 0; k < K; ++k)
        for (int64_t c = 0; c < C; ++c)
            t[(size_t)k * (size_t)C + (size_t)c] = w[(size_t)c * (size_t)K + (size_t)k];
    return t;
}

// ---------------------------------------------------------------- taps
// One formula for both mixers:
//   GDN (dil = 1): t - (K-1-k)*1  ==  t + k - (K-1)
//   PLE (dil = n): t - (K-1-k)*n
// Negative result means "history"; the caller resolves it to a pointer or
// nullptr when the history slot does not exist.
inline int64_t tap_src(int64_t t, int64_t k, int64_t K, int64_t dil) {
    return t - (K - 1 - k) * dil;
}

// ---------------------------------------------------------------- reference
// EXACTLY the current forward.cpp shape: original [C][K] weight, c outer,
// k inner, float multiply then float add, null taps contribute nothing.
inline void rows_scalar_orig(const float* w, int64_t C, int64_t K,
                             const float* const* srcs, float* dst) {
    for (int64_t c = 0; c < C; ++c) {
        const float* wk = w + (size_t)c * (size_t)K;
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            if (srcs[k]) acc += wk[k] * srcs[k][c];
        }
        dst[c] = acc;
    }
}

// Same arithmetic on the transposed layout. Used to isolate "did the
// transpose change anything" from "did vectorization change anything".
inline void rows_scalar_T(const float* wT, int64_t C, int64_t K,
                          const float* const* srcs, float* dst) {
    for (int64_t c = 0; c < C; ++c) {
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            if (srcs[k]) acc += wT[(size_t)k * (size_t)C + (size_t)c] * srcs[k][c];
        }
        dst[c] = acc;
    }
}

// ---------------------------------------------------------------- vectorized
// use_fma = false : add_ps(acc, mul_ps(w, x))   — separate rounding
// use_fma = true  : fmadd_ps(w, x, acc)         — fused rounding
// The branch is outside the channel loop, so there is no per-iteration test.
// Tail (C % 8) falls back to the scalar expression in the same order.
inline void rows_avx2(const float* wT, int64_t C, int64_t K,
                      const float* const* srcs, float* dst, bool use_fma) {
    int64_t c = 0;
    if (use_fma) {
        for (; c + 8 <= C; c += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int64_t k = 0; k < K; ++k) {
                if (!srcs[k]) continue;
                const __m256 w = _mm256_loadu_ps(wT + (size_t)k * (size_t)C + (size_t)c);
                const __m256 x = _mm256_loadu_ps(srcs[k] + c);
                acc = _mm256_fmadd_ps(w, x, acc);
            }
            _mm256_storeu_ps(dst + c, acc);
        }
    }
    else {
        for (; c + 8 <= C; c += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int64_t k = 0; k < K; ++k) {
                if (!srcs[k]) continue;
                const __m256 w = _mm256_loadu_ps(wT + (size_t)k * (size_t)C + (size_t)c);
                const __m256 x = _mm256_loadu_ps(srcs[k] + c);
                acc = _mm256_add_ps(acc, _mm256_mul_ps(w, x));
            }
            _mm256_storeu_ps(dst + c, acc);
        }
    }
    for (; c < C; ++c) {
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            if (srcs[k]) acc += wT[(size_t)k * (size_t)C + (size_t)c] * srcs[k][c];
        }
        dst[c] = acc;
    }
}

} // namespace conv
} // namespace fnx