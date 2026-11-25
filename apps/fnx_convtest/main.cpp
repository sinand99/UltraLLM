// ============================================================================
// fnx_convtest — P2a proof + measurement, with no model and no CUDA.
//
// Answers three questions before we touch forward.cpp:
//   1. Does transposing the weight change any bit?            (must be no)
//   2. Which vector form matches the compiled scalar loop?    (mul+add or FMA)
//   3. How much faster is it, on the real shapes?
//
// If NEITHER vector form matches, the scalar loop was compiled with different
// contraction settings than this TU — report that, do not wire the kernel.
//
// exit: 0 a variant matched | 8 none matched | 1 usage
// ============================================================================

#include "fnx_conv.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <chrono>
#include <string>

using namespace fnx;

struct Diff {
    double max_abs = 0.0;
    size_t worst = 0;
    float  a = 0.0f, b = 0.0f;
    size_t ndiff = 0;
};

static Diff diff_of(const std::vector<float>& a, const std::vector<float>& b) {
    Diff d;
    for (size_t i = 0; i < a.size(); ++i) {
        const double e = std::fabs((double)a[i] - (double)b[i]);
        if (e != 0.0) ++d.ndiff;
        if (e > d.max_abs) { d.max_abs = e; d.worst = i; d.a = a[i]; d.b = b[i]; }
    }
    return d;
}

struct Shape { const char* name; int64_t C, K, dil; };

static bool run_shape(const Shape& s, int reps, bool& any_matched) {
    const size_t CN = (size_t)s.C, KN = (size_t)s.K;

    std::mt19937 rng(12345u + (unsigned)s.C + (unsigned)s.K * 7u);
    std::uniform_real_distribution<float> uw(-0.35f, 0.35f);
    std::uniform_real_distribution<float> ux(-2.5f, 2.5f);

    std::vector<float> w(CN * KN);
    for (auto& v : w) v = uw(rng);

    // Source rows contiguous, exactly like gdn_conv history: row k at k*C.
    std::vector<float> src(KN * CN);
    for (auto& v : src) v = ux(rng);

    std::vector<const float*> srcs(KN, nullptr);
    for (int64_t k = 0; k < s.K; ++k) srcs[(size_t)k] = src.data() + (size_t)k * CN;

    const std::vector<float> wT = conv::transpose(w.data(), s.C, s.K);

    // transpose sanity
    for (int64_t k = 0; k < s.K; ++k)
        for (int64_t c = 0; c < s.C; ++c)
            if (wT[(size_t)k * CN + (size_t)c] != w[(size_t)c * KN + (size_t)k]) {
                printf("%-22s TRANSPOSE BROKEN at k=%lld c=%lld\n",
                       s.name, (long long)k, (long long)c);
                return false;
            }

    std::vector<float> ref(CN), tsc(CN), vma(CN), vfm(CN);

    conv::rows_scalar_orig(w.data(),  s.C, s.K, srcs.data(), ref.data());
    conv::rows_scalar_T   (wT.data(), s.C, s.K, srcs.data(), tsc.data());
    conv::rows_avx2       (wT.data(), s.C, s.K, srcs.data(), vma.data(), false);
    conv::rows_avx2       (wT.data(), s.C, s.K, srcs.data(), vfm.data(), true);

    const Diff dt = diff_of(ref, tsc);
    const Diff dm = diff_of(ref, vma);
    const Diff df = diff_of(ref, vfm);

    const bool ok_t = (dt.ndiff == 0);
    const bool ok_m = (dm.ndiff == 0);
    const bool ok_f = (df.ndiff == 0);
    if (ok_m || ok_f) any_matched = true;

    printf("%-22s C=%-6lld K=%lld dil=%lld\n",
           s.name, (long long)s.C, (long long)s.K, (long long)s.dil);
    printf("  transpose+scalar : ndiff=%-7zu max_abs=%.6e %s\n",
           dt.ndiff, dt.max_abs, ok_t ? "EXACT" : "DIFFER");
    printf("  avx2 mul+add     : ndiff=%-7zu max_abs=%.6e %s\n",
           dm.ndiff, dm.max_abs, ok_m ? "EXACT" : "differ");
    printf("  avx2 fma         : ndiff=%-7zu max_abs=%.6e %s\n",
           df.ndiff, df.max_abs, ok_f ? "EXACT" : "differ");
    if (!ok_m && !ok_f) {
        printf("  !! neither vector form matches. worst mul+add [%zu] %.9g vs %.9g\n",
               dm.worst, dm.a, dm.b);
        printf("  !! worst fma       [%zu] %.9g vs %.9g\n", df.worst, df.a, df.b);
    }

    // tap formula unification check (GDN form vs PLE form at dil=1)
    for (int64_t t = 0; t < 4; ++t)
        for (int64_t k = 0; k < s.K; ++k) {
            const int64_t a = conv::tap_src(t, k, s.K, 1);
            const int64_t b = t + k - (s.K - 1);
            if (a != b) { printf("  TAP FORMULA BROKEN t=%lld k=%lld\n",
                                 (long long)t, (long long)k); return false; }
        }

    // null-tap path: drop tap 0 and tap 1, re-verify the chosen variant
    if (s.K >= 3) {
        std::vector<const float*> sp = srcs;
        sp[0] = nullptr; sp[1] = nullptr;
        std::vector<float> r2(CN), v2(CN);
        conv::rows_scalar_orig(w.data(), s.C, s.K, sp.data(), r2.data());
        conv::rows_avx2(wT.data(), s.C, s.K, sp.data(), v2.data(), ok_f && !ok_m);
        const Diff d2 = diff_of(r2, v2);
        printf("  null taps        : ndiff=%-7zu max_abs=%.6e %s\n",
               d2.ndiff, d2.max_abs, d2.ndiff == 0 ? "EXACT" : "DIFFER");
        if (d2.ndiff != 0) return false;
    }

    // timing
    const bool use_fma = (ok_f && !ok_m);
    volatile float sink = 0.0f;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) {
        conv::rows_scalar_orig(w.data(), s.C, s.K, srcs.data(), ref.data());
        sink += ref[0];
    }
    auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) {
        conv::rows_avx2(wT.data(), s.C, s.K, srcs.data(), vma.data(), use_fma);
        sink += vma[0];
    }
    auto t2 = std::chrono::steady_clock::now();

    const double ms_s = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ms_v = std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double elems = (double)s.C * (double)reps;
    printf("  scalar %8.2f ms (%.3f ns/elem)   avx2 %8.2f ms (%.3f ns/elem)   %.2fx  [%s]\n",
           ms_s, ms_s * 1e6 / elems, ms_v, ms_v * 1e6 / elems,
           ms_v > 0.0 ? ms_s / ms_v : 0.0, use_fma ? "fma" : "mul+add");
    printf("  per-token estimate (36 GDN layers): scalar %.2f ms -> avx2 %.2f ms\n",
           ms_s / reps * 36.0, ms_v / reps * 36.0);
    (void)sink;
    return ok_t;
}

int main(int argc, char** argv) {
    int reps = 2000;
    for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--reps")) reps = atoi(argv[++i]);
    if (reps < 1) reps = 1;

    const Shape shapes[] = {
        { "GDN conv1d",      10240, 4, 1 },
        { "PLE conv1d",      10240, 4, 3 },
        { "GDN odd tail",    10237, 4, 1 },
        { "K=3",              2560, 3, 1 },
        { "K=5",              2560, 5, 1 },
        { "small C",            37, 4, 1 }
    };

    printf("=== fnx_convtest (reps=%d) ===\n", reps);
    bool all_transpose_ok = true, any_matched = false;
    for (const auto& s : shapes) {
        if (!run_shape(s, reps, any_matched)) all_transpose_ok = false;
        printf("\n");
    }

    if (!all_transpose_ok) { printf("VERDICT: TRANSPOSE/TAP BROKEN\n"); return 8; }
    if (!any_matched)      { printf("VERDICT: NO BIT-EXACT VECTOR VARIANT\n"); return 8; }
    printf("VERDICT: PASS — use the variant marked EXACT above when wiring P2a.\n");
    return 0;
}