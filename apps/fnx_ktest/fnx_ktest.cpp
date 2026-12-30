// apps/ktest/ktest.cpp - small CUDA-enabled test exe (no model, no engine
// boot). Purpose: iterate on kernel correctness and fast-math behaviour in
// seconds. Links fnx_core, so the kernel selftests here are the ENGINE's
// selftest functions - no duplicated code. This never touches the model
// files or the arena; it is safe to run while the engine is not running.
//
//   bin\ktest.exe            probes + kernel selftests
//
// exit code: number of failed tests (0 = all pass).
#include "probe.cuh"
#include "act_q81_selftest.cuh"
#include "mmq_selftest.cuh"
#include "graph_step.cuh"
#include "gemv_quant.cuh"
#include "gdn_ab.cuh"
#include "../../src/core/verify.h"

namespace prules { bool stream_floor_rule_test(); bool switch_point_rule_test(); }
namespace prules2 { bool equal_cut_rule_test(); bool fit_out_rule_test(); bool loan_rules_test();
                   bool plain_floor_rule_test(); bool share_own_rule_test(); bool staged_fo_rule_test();
                   bool staged_group_rule_test(); }
namespace prules3 { bool small_card_rule_test(); }
#include "../../src/cpu/vec_dot_avx2.h"
#include "../../src/cpu/iq_grids.h"

#include <cstdio>
#include <cstring>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>

// P11-G4 port-bench: Strata's IQ3_S q8-activation row kernel
// (src/kernels/cpu/iq_avx2.cpp Fmt32<121> gather decode +
// iq_avx2_rows.inl row_dot_ggml_one, NT=1) vs our fp32-x
// vec_dot_iq3_s, same bytes, same x. Speed only.
namespace stq {
    struct q8K { int8_t qs[256]; float d; };
    static inline uint16_t u16(const uint8_t* p) { uint16_t v; memcpy(&v, p, 2); return v; }
    static inline float h2f(const uint8_t* p) {
        uint16_t h = u16(p);
        uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023, f;
        if (e == 0) f = s;                       // subnormal weights: 0 for bench
        else if (e == 31) f = s | 0x7F800000u | (m << 13);
        else f = s | ((e - 15 + 127) << 23) | (m << 13);
        float r; memcpy(&r, &f, 4); return r;
    }
    static inline __m256i sc32(int v) { return _mm256_set1_epi16((short)v); }
    static inline __m256i sgn_half(const uint8_t* m8, int half) {
        const __m256i sb = _mm256_shuffle_epi8(
            _mm256_set1_epi64x((long long) *(const uint64_t*)m8),
            half ? _mm256_setr_epi8(4,4,4,4,4,4,4,4, 5,5,5,5,5,5,5,5, 6,6,6,6,6,6,6,6, 7,7,7,7,7,7,7,7)
                 : _mm256_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3));
        const __m256i sel = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
        return _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sb, sel), sel),
                               _mm256_set1_epi8(1));
    }
    // Fmt32<121>: IQ3_S gather decode (one gather per 32-value half).
    static inline void decode121(const uint8_t* b, int j, int half,
                                 __m256i& g, __m256i& sgn, __m256i& sc) {
        const uint8_t* q = b + 2 + 16 * j + 8 * half;
        const uint32_t h = b[66 + 2 * j + half];
        const __m256i lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q));
        const __m256i hb = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32((int) h),
            _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1)), _mm256_set1_epi32(0x100));
        g = _mm256_i32gather_epi32((const int*) fnx::iq::iq3s_grid,
                                   _mm256_or_si256(lo, hb), 4);
        sgn = sgn_half(b + 74 + 8 * j, half);
        const uint8_t s = b[106 + j];
        sc = sc32(half ? 2 * (s >> 4) + 1 : 2 * (s & 15) + 1);
    }
    // row_dot_ggml_one (TY=21/121): integer maddubs+madd vs q8_K act.
    static inline float row_dot_121(const uint8_t* row, int nblocks, const q8K* y) {
        __m256 accum = _mm256_setzero_ps();
        for (int i = 0; i < nblocks; ++i) {
            const uint8_t* blk = row + (size_t) i * 110;
            __m256i sums[2] = { _mm256_setzero_si256(), _mm256_setzero_si256() };
            for (int j = 0; j < 4; ++j)
                for (int half = 0; half < 2; ++half) {
                    __m256i g, sgn, sc;
                    decode121(blk, j, half, g, sgn, sc);
                    const __m256i act = _mm256_loadu_si256(
                        (const __m256i*) (y[i].qs + 64 * j + 32 * half));
                    sums[half] = _mm256_add_epi32(sums[half], _mm256_madd_epi16(
                        _mm256_maddubs_epi16(g, _mm256_sign_epi8(act, sgn)), sc));
                }
            const float d = h2f(blk) * y[i].d;
            accum = _mm256_fmadd_ps(_mm256_set1_ps(d),
                _mm256_cvtepi32_ps(_mm256_add_epi32(sums[0], sums[1])), accum);
        }
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(accum), _mm256_extractf128_ps(accum, 1));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_movehdup_ps(s));
        return _mm_cvtss_f32(s);
    }
    // ggml q8_K quant (ref form), simple scalar (the act is quantized once
    // per layer x and shared by every row: bench reports it separately).
    static inline void q8k(const float* x, q8K* y, int n) {
        for (int b = 0; b < n / 256; ++b) {
            float amax = 0.f; int mi = 0;
            for (int k = 0; k < 256; ++k) { float a = fabsf(x[b * 256 + k]); if (a > amax) { amax = a; mi = k; } }
            if (!amax) { y[b].d = 0.f; memset(y[b].qs, 0, 256); continue; }
            float iscale = -127.f / x[b * 256 + mi];
            for (int k = 0; k < 256; ++k) {
                int v = (int)lrintf(x[b * 256 + k] * iscale);
                y[b].qs[k] = (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v);
            }
            y[b].d = amax / 127.0f;
        }
    }
} // namespace stq

int main(int argc, char** argv) {
    int fails = 0;
    const bool mmq_only = argc > 1 && !strcmp(argv[1], "--mmq");
    if (mmq_only) return ktest::mmq_selftest() ? 0 : 1;
    const bool region_only = argc > 1 && !strcmp(argv[1], "--region");
    if (region_only) return fnx::cuda::prefill_region_selftest() ? 0 : 1;
    // §23 row 1.3: pure-C++ policy rule ports (Strata tests/prefill, verbatim).
    if (!prules::stream_floor_rule_test()) ++fails;
    if (!prules::switch_point_rule_test()) ++fails;
    if (!prules2::equal_cut_rule_test()) ++fails;
    if (!prules2::fit_out_rule_test()) ++fails;
    if (!prules2::loan_rules_test()) ++fails;
    if (!prules2::plain_floor_rule_test()) ++fails;
    if (!prules2::share_own_rule_test()) ++fails;
    if (!prules2::staged_fo_rule_test()) ++fails;
    if (!prules2::staged_group_rule_test()) ++fails;
    if (!prules3::small_card_rule_test()) ++fails;   // row 1.3 A3 small-card path
    ktest::probe_fastmath();
    if (!fnx::cuda::prefill_region_selftest()) ++fails;  // P2 region contract
    if (!fnx::cuda::moe_lend_selftest()) ++fails;        // T6 lend/refill allocator contract
    if (!fnx::cuda::moe_region_lend_scenario_selftest()) ++fails;  // A3 lend->region one-layout
    if (!ktest::act_q81_selftest()) ++fails;   // §23 row 1.1 q8_1 activation contract
    if (!ktest::mmq_selftest()) ++fails;       // §23 row 1.2 grouped IQ MMQ path
    if (!fnx::cuda::hc_combine_selftest()) ++fails;
    if (!fnx::cuda::graph_step_selftest()) ++fails;
    if (!fnx::cuda::doorbell_selftest()) ++fails;
    // Capability probe (not counted): nesting a captured child graph into a
    // larger capture was refused on this CUDA 13 runtime (2026-12-31); the
    // line it prints records the outcome either way.
    fnx::cuda::inline_step_graph_selftest();
    if (!fnx::verify::step_graph_selftest()) ++fails;  // D10b C1 step plumbing
    if (!fnx::cuda::qsa_head_selftest()) ++fails;
    if (!fnx::cuda::qsa_pool_gate(12, 1025)) ++fails;
    if (!fnx::cuda::gdn_ab_selftest()) ++fails;
    if (!fnx::cuda::vw_selftest()) ++fails;   // P11-H window primitives
    if (!fnx::vdf_q8_selftest()) ++fails;   // P11-G4 integer dots (20 q8_0, 21 q8_K)
    // Expert-row dot bench on the MODEL format (informational, not counted):
    // the svc CPU-tier down-projection contract. down rows = IQ4_NL n=640
    // (18 B per 32 values). FP32 path vs the iq4_nl/q8_0 integer path, cold
    // streaming + hot 4 MB passes. (gate/up are the 98 B GSQ IQ3_XXS variant
    // - no compatible q8 kernel; not benched.)
    auto bench_fmt = [&](uint32_t type, int64_t N, size_t bsize, const char* tag) {
        const size_t ROWB = (size_t)(N / (type == 20 ? 32 : 256)) * bsize;
        const size_t BYTES = (size_t)64 << 20;
        std::vector<uint8_t> buf(BYTES);
        std::vector<float> x((size_t)N);
        for (size_t i = 0; i < BYTES; ++i) buf[i] = (uint8_t)(rand() & 0xff);
        for (int64_t i = 0; i < N; ++i) x[i] = (float)((rand() & 1023) - 512) / 512.0f;
        float acc = 0.f;
        const int64_t rows_total = (int64_t)(BYTES / ROWB);
        std::vector<uint8_t> yq(type == 20 ? fnx::vdf_q80_bytes(N) : fnx::vdf_q8_bytes(N));
        auto tq0 = std::chrono::steady_clock::now();
            for (int rep = 0; rep < 100; ++rep) {   // once per layer-token / expert
                if (type == 20) fnx::vdf_q80_quant(x.data(), N, yq.data());
                else fnx::vdf_q8_quant(x.data(), N, yq.data());
            }
            auto tq1 = std::chrono::steady_clock::now();
            printf("vdot %s act-quant: %.2f us per %lld-col x\n", tag,
                std::chrono::duration<double, std::micro>(tq1 - tq0).count() / 100.0,
                (long long)N);
            auto t0 = std::chrono::steady_clock::now();
            for (int64_t r = 0; r < rows_total; ++r) {
                float o; fnx::vec_dot_fused(type, buf.data() + (size_t)r * ROWB, x.data(), N, o); acc += o;
            }
            auto t1 = std::chrono::steady_clock::now();
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            printf("vdot %s FP32 cold: %.2f us/row(%lld), %.2f GB/s (acc=%g)\n", tag,
                us / (double)rows_total, (long long)N,
                (double)rows_total * (double)ROWB / (us * 1e-6) / 1e9, acc);
            t0 = std::chrono::steady_clock::now();
            for (int64_t r = 0; r < rows_total; ++r) {
                float o;
                bool ok = type == 20
                    ? fnx::vdf_q80_dot(type, buf.data() + (size_t)r * ROWB, N, yq.data(), o)
                    : fnx::vdf_q8_dot(type, buf.data() + (size_t)r * ROWB, N, yq.data(), o);
                if (ok) acc += o;
            }
            t1 = std::chrono::steady_clock::now();
            us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            printf("vdot %s q8 cold: %.2f us/row(%lld), %.2f GB/s (acc=%g)\n", tag,
                us / (double)rows_total, (long long)N,
                (double)rows_total * (double)ROWB / (us * 1e-6) / 1e9, acc);
            const int64_t hot_rows = (int64_t)((size_t)4 << 20) / (int64_t)ROWB;
            t0 = std::chrono::steady_clock::now();
            for (int rep = 0; rep < 40; ++rep)
                for (int64_t r = 0; r < hot_rows; ++r) {
                    float o;
                    bool ok = type == 20
                        ? fnx::vdf_q80_dot(type, buf.data() + (size_t)r * ROWB, N, yq.data(), o)
                        : fnx::vdf_q8_dot(type, buf.data() + (size_t)r * ROWB, N, yq.data(), o);
                    if (ok) acc += o;
                }
            t1 = std::chrono::steady_clock::now();
            us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            printf("vdot %s q8 hot : %.2f us/row(%lld), %.2f GB/s (acc=%g)\n", tag,
                us / (double)(hot_rows * 40), (long long)N,
                (double)(hot_rows * 40) * (double)ROWB / (us * 1e-6) / 1e9, acc);
    };
    // Engine-locality check: full gate/up/down expert triplets (like the
    // graph-svc CPU tier: 2x640 rows IQ3_XXS 2560-col + 2560 rows IQ4_NL
    // 640-col) at RANDOM offsets in a 768 MB arena. Separates memory
    // locality (TLB/prefetch over a huge working set) from kernel speed.
    auto bench_scattered = [&]() {
        const int64_t NE = 4096;                       // expert slots
        const size_t GB = 640 * 98, UB = 640 * 98, DB = 2560 * 18;
        const size_t EB = GB + UB + DB;                // ~175 KB per expert
        std::vector<uint8_t> buf((size_t)NE * EB);
        for (size_t i = 0; i < buf.size(); ++i) buf[i] = (uint8_t)(rand() & 0xff);
        std::vector<float> x(2560), hb(640);
        for (int64_t i = 0; i < 2560; ++i) x[i] = (float)((rand() & 1023) - 512) / 512.0f;
        std::vector<int64_t> ord((size_t)NE);
        for (int64_t i = 0; i < NE; ++i) ord[i] = i;
        for (int64_t i = NE - 1; i > 0; --i)
            std::swap(ord[i], ord[rand() % (i + 1)]);
        std::vector<uint8_t> yq(fnx::vdf_q8_bytes(2560));
        fnx::vdf_q8_quant(x.data(), 2560, yq.data());
        auto run = [&](bool q8) {
            for (int64_t k = 0; k < NE; ++k) {
                const uint8_t* pg = buf.data() + (size_t)ord[k] * EB;
                const uint8_t* pu = pg + GB;
                const uint8_t* pd = pu + UB;
                for (int64_t r = 0; r < 640; ++r) {
                    float g = 0.f, u = 0.f;
                    bool ok = q8
                        ? fnx::vdf_q8_dot(18, pg + (size_t)r * 98, 2560, yq.data(), g)
                          && fnx::vdf_q8_dot(18, pu + (size_t)r * 98, 2560, yq.data(), u)
                        : fnx::vec_dot_fused(18, pg + (size_t)r * 98, x.data(), 2560, g)
                          && fnx::vec_dot_fused(18, pu + (size_t)r * 98, x.data(), 2560, u);
                    if (!ok) return false;
                    hb[(size_t)r] = g * (1.0f / (1.0f + expf(-g))) * u;
                }
                for (int64_t r = 0; r < 2560; ++r) {
                    float s = 0.f;
                    if (!fnx::vec_dot_fused(20, pd + (size_t)r * 18, hb.data(), 640, s)) return false;
                }
            }
            return true;
        };
        if (!run(false)) { printf("vdot scattered: FAIL fp32\n"); ++fails; return; }
        auto t0 = std::chrono::steady_clock::now();
        if (!run(false)) { printf("vdot scattered: FAIL fp32\n"); ++fails; return; }
        auto t1 = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        printf("vdot iq3xxs scattered FP32: %.1f us/expert (%.2f GB/s)\n", us / NE,
            (double)NE * EB / (us * 1e-6) / 1e9);
        t0 = std::chrono::steady_clock::now();
        if (!run(true)) { printf("vdot scattered: FAIL q8\n"); ++fails; return; }
        t1 = std::chrono::steady_clock::now();
        us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        printf("vdot iq3xxs scattered q8  : %.1f us/expert (%.2f GB/s)\n", us / NE,
            (double)NE * EB / (us * 1e-6) / 1e9);
    };
    srand(1234);
    bench_scattered();
    bench_fmt(18, 2560, 98, "iq3xxs-gateup");
    bench_fmt(21, 2560, 110, "iq3s-2560");
    bench_fmt(20, 640, 18, "iq4nl-down");
    printf("ktest: %s (%d failed)\n", fails ? "FAIL" : "PASS", fails);
    return fails;
}
