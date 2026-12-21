// gdn_ab.cu - P11-D D9: device-side GDN alpha/beta dots.
//
// Why: the 2xHv row dots (alpha/beta) run on the host every decode token
// (measured 1.1 ms/step in the p11d8 "sub ms: gdn ab" line) and they sit
// BETWEEN the qkv GEMV group and the GDN body graph, so the qkv/gate GEMV
// cannot be baked into the body graph ("bake-into-body DELAYED", D3c note).
// Moving them to the device removes the glue and unblocks the bake.
//
// Bit-exactness is the hard requirement: the ids parity gate. The host
// contract is forward.cpp dot() (FNX_DOT_FP32=1 arm, default build):
//   - 16-column blocks: two 8-lane float accumulator sets, s0 for cols
//     i..i+7, s1 for cols i+8..i+15, each lane a serial fp32 vfmadd chain;
//   - then 8-column blocks into s0;
//   - combine s=s0+s1 lane-wise, fold 8->4, then ((t0+t1)+(t2+t3));
//   - scalar tail accumulates in DOUBLE from the float partial sum.
// IEEE fp32 fma.rn on device == AVX2 vfmadd, and each lane's add order is
// reproduced exactly, so a scalar replica is bit-identical.
//
// The sig/splus probe answers phase-B question: are CUDA's device expf /
// log1pf bit-identical to the MSVC CRT versions used by forward.cpp?
// If yes, the gg/be transform moves too and NO D2H is needed.
#include "gdn_ab.cuh"

#include <immintrin.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>

namespace fnx { namespace cuda {

// ---------------------------------------------------------------------------
// Host references - MUST stay verbatim-identical to forward.cpp:393-411 and
// forward.cpp:319/321. ktest compares the kernels against these bit-for-bit;
// if forward.cpp's dot changes arm, this file must follow or the selftest
// fails by construction.
static inline double host_dot_ref(const float* a, const float* b, int64_t n) {
    int64_t i = 0;
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    for (; i + 8 <= n; i += 8)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    __m256 s = _mm256_add_ps(s0, s1);
    __m128 t = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    t = _mm_hadd_ps(t, t); t = _mm_hadd_ps(t, t);
    double r = (double)_mm_cvtss_f32(t);
    for (; i < n; ++i) r += (double)a[i] * (double)b[i];
    return r;
}
static inline float host_sig_ref(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float host_splus_ref(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// ---------------------------------------------------------------------------
// Kernels. One thread per output row (Hv*2 <= 96 rows, cols=2560: one row
// per thread, no reduction - matches the row-parallel host partition, whose
// comment guarantees values are identical at any partition).
__device__ __forceinline__ float ab_dot_row(const float* __restrict__ a,
    const float* __restrict__ x, int64_t n) {
    float s0[8], s1[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) { s0[k] = 0.f; s1[k] = 0.f; }
    int64_t i = 0;
    for (; i + 16 <= n; i += 16)
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            s0[k] = fmaf(a[i + k], x[i + k], s0[k]);
            s1[k] = fmaf(a[i + 8 + k], x[i + 8 + k], s1[k]);
        }
    for (; i + 8 <= n; i += 8)
#pragma unroll
        for (int k = 0; k < 8; ++k)
            s0[k] = fmaf(a[i + k], x[i + k], s0[k]);
    // t[j] = s[j] + s[j+4], s=s0+s1 lane-wise; r32 = ((t0+t1)+(t2+t3)).
    const float t0 = (s0[0] + s1[0]) + (s0[4] + s1[4]);
    const float t1 = (s0[1] + s1[1]) + (s0[5] + s1[5]);
    const float t2 = (s0[2] + s1[2]) + (s0[6] + s1[6]);
    const float t3 = (s0[3] + s1[3]) + (s0[7] + s1[7]);
    double r = (double)((t0 + t1) + (t2 + t3));
    for (; i < n; ++i) r += (double)a[i] * (double)x[i];
    return (float)r;
}

__global__ void gdn_ab_dot_kernel(const float* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ out, int rows, int64_t n) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    out[row] = ab_dot_row(w + (int64_t)row * n, x, n);
}

// Engine entry: both weight matrices in ONE launch (2*Hv threads).
__global__ void gdn_ab_pair_kernel(const float* __restrict__ wa, const float* __restrict__ wb,
    const float* __restrict__ x, float* __restrict__ oa, float* __restrict__ ob,
    int Hv, int cols) {
    const int r = threadIdx.x;
    if (r >= 2 * Hv) return;
    if (r < Hv) oa[r] = ab_dot_row(wa + (int64_t)r * cols, x, cols);
    else        ob[r - Hv] = ab_dot_row(wb + (int64_t)(r - Hv) * cols, x, cols);
}

bool gdn_ab_pair_submit(cudaStream_t s, const float* wa, const float* wb, const float* x,
    float* oa, float* ob, int Hv, int cols) {
    if (!wa || !wb || !x || !oa || !ob || Hv <= 0 || cols <= 0 || 2 * Hv > 1024) return false;
    gdn_ab_pair_kernel<<<1, (unsigned)(2 * Hv), 0, s>>>(wa, wb, x, oa, ob, Hv, cols);
    return cudaGetLastError() == cudaSuccess;
}

// Phase-B probe: the sig/splus transform only (source-copied from the host).
__global__ void gdn_ab_math_kernel(const float* __restrict__ x, float* __restrict__ o1,
    float* __restrict__ o2, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    o1[i] = 1.0f / (1.0f + expf(-v));
    o2[i] = v > 20.0f ? v : log1pf(expf(v));
}

// ---------------------------------------------------------------------------
static uint32_t lcg(uint32_t& s) { s = s * 1664525u + 1013904223u; return s; }
static float rndf(uint32_t& s) { return (float)((double)(int32_t)lcg(s) / 2147483648.0) * 10.0f; }

bool gdn_ab_selftest() {
    bool ok = true;

    // --- dot: bit-exact over product-relevant and awkward lengths.
    const int64_t lens[] = { 2560, 2048, 2559, 2551, 24, 8, 17, 3, 1, 0 };
    const int rows = 256;
    uint32_t st = 0xC0FFEEu;
    for (int64_t n : lens) {
        std::vector<float> w((size_t)rows * (n ? n : 1)), x((size_t)(n ? n : 1));
        for (auto& f : w) f = lcg(st) * 0.001f;          // ~[0,4.3] magnitudes
        for (auto& f : x) f = lcg(st) * 0.001f;
        std::vector<float> ref(rows), got(rows);
        for (int r = 0; r < rows; ++r)
            ref[r] = (float)host_dot_ref(w.data() + (size_t)r * n, x.data(), n);
        float *dw, *dx, *do_;
        if (cudaMalloc(&dw, w.size() * 4) != cudaSuccess) return false;
        if (cudaMalloc(&dx, x.size() * 4) != cudaSuccess) { cudaFree(dw); return false; }
        if (cudaMalloc(&do_, rows * 4) != cudaSuccess) { cudaFree(dw); cudaFree(dx); return false; }
        cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        gdn_ab_dot_kernel<<<(rows + 63) / 64, 64>>>(dw, dx, do_, rows, n);
        cudaMemcpy(got.data(), do_, rows * 4, cudaMemcpyDeviceToHost);
        cudaError_t e = cudaDeviceSynchronize();
        int bad = 0;
        if (ok && (bad = memcmp(got.data(), ref.data(), rows * 4) != 0 ? 1 : 0)) {
            // find first difference for the report
            for (int r = 0; r < rows; ++r) if (got[r] != ref[r]) {
                printf("gdn ab: dot MISMATCH n=%lld row=%d host=%.9g dev=%.9g\n",
                    (long long)n, r, (double)ref[r], (double)got[r]);
                ok = false; break;
            }
        }
        cudaFree(dw); cudaFree(dx); cudaFree(do_);
        if (ok && cudaGetLastError() != cudaSuccess) { printf("gdn ab: kernel error n=%lld\n", (long long)n); ok = false; }
    }
    printf("gdn ab: dot bit-exact over %d lengths x %d rows: %s\n",
        (int)(sizeof(lens) / sizeof(lens[0])), rows, ok ? "PASS" : "FAIL");

    // --- sig/splus device-vs-MSVC probe (does NOT gate; decides phase B).
    const int NS = 1 << 21;
    std::vector<float> xs(NS);
    for (int i = 0; i < NS; ++i) {
        float u = (float)((double)(int32_t)lcg(st) / 2147483648.0); // [-1,1)
        if (i & 1) xs[i] = u * 60.0f;                                // wide
        else       xs[i] = 20.0f + (u * 0.2f);                       // splus branch edge
    }
    std::vector<float> r1(NS), r2(NS);
    float *mx, *m1, *m2;
    if (cudaMalloc(&mx, xs.size() * 4) == cudaSuccess &&
        cudaMalloc(&m1, r1.size() * 4) == cudaSuccess &&
        cudaMalloc(&m2, r2.size() * 4) == cudaSuccess) {
        cudaMemcpy(mx, xs.data(), xs.size() * 4, cudaMemcpyHostToDevice);
        gdn_ab_math_kernel<<<(NS + 255) / 256, 256>>>(mx, m1, m2, NS);
        cudaMemcpy(r1.data(), m1, r1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(r2.data(), m2, r2.size() * 4, cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();
        int bad_sig = 0, bad_sp = 0; float fx = 0, fa = 0, fy = 0;
        for (int i = 0; i < NS; ++i) {
            const float hs = host_sig_ref(xs[i]), hp = host_splus_ref(xs[i]);
            if (bad_sig < 1 && r1[i] != hs) { bad_sig = 1; fx = xs[i]; fa = r1[i]; fy = hs; }
            else if (r1[i] != hs) ++bad_sig;
            if (bad_sp == 0 && r2[i] != hp) { bad_sp = 1; fx = xs[i]; fa = r2[i]; fy = hp; }
            else if (r2[i] != hp) ++bad_sp;
        }
        printf("gdn ab: math probe %d samples: sig mism=%d splus mism=%d",
            NS, bad_sig >= 1 ? bad_sig : 0, bad_sp >= 1 ? bad_sp : 0);
        if (bad_sig || bad_sp) printf(" (first x=%.6g dev=%.9g host=%.9g)", (double)fx, (double)fa, (double)fy);
        printf("\n");
        cudaFree(mx); cudaFree(m1); cudaFree(m2);
    } else printf("gdn ab: math probe skipped (alloc)\n");
    return ok;
}

}} // namespace fnx::cuda
