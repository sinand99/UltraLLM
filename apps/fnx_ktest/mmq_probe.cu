// P11-E: verbatim-ported llama.cpp MMQ kernel vs engine CPU-tier dots.
// Covers the four GGUF expert formats the model stores (IQ3_XXS/IQ2_S/IQ3_S/
// IQ4_XS) on both expert shapes (gate/up 640 rows x K=2560, down 2560 rows x
// K=640). Correctness: quantize_mmq_q8_1 -> mul_mat_q vs the engine's own
// vec_dot_fused run on the DEQUANTIZED q8_1 buffer the GPU actually produced
// (identical quantized operands on both tiers, so only kernel math differs).
// Timing is informational while Strata shares the GPU (upper bound).
#include "mmq_probe.cuh"

#include "../../src/cuda/mmq_port/mmq.cuh"
#include "../../src/cuda/mmq_port/moe_mmq_tab.cuh"
#include "../../src/cuda/mmq_port/quantize_mmq.cuh"
#include "../../src/cpu/vec_dot_avx2.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// The extern declarations in mmq.cuh make this the only instantiation site
// (llama.cpp builds these in mmq.cu; we need exactly the model's formats).
template void mul_mat_q_case<GGML_TYPE_IQ3_XXS>(
    ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_IQ2_S>(
    ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_IQ3_S>(
    ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_IQ4_XS>(
    ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_IQ4_NL>(
    ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_Q2_0>(
    ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);

// Table variant (Strata moe_mmq_tab port): same instantiation policy.
namespace fnx_mmq {
template bool mul_mat_q_tab_case<GGML_TYPE_IQ3_XXS>(
    ggml_backend_cuda_context &, const mmq_args &, const mmq_x_tab &, cudaStream_t);
template bool mul_mat_q_tab_case<GGML_TYPE_IQ2_S>(
    ggml_backend_cuda_context &, const mmq_args &, const mmq_x_tab &, cudaStream_t);
template bool mul_mat_q_tab_case<GGML_TYPE_IQ3_S>(
    ggml_backend_cuda_context &, const mmq_args &, const mmq_x_tab &, cudaStream_t);
template bool mul_mat_q_tab_case<GGML_TYPE_IQ4_XS>(
    ggml_backend_cuda_context &, const mmq_args &, const mmq_x_tab &, cudaStream_t);
template bool mul_mat_q_tab_case<GGML_TYPE_IQ4_NL>(
    ggml_backend_cuda_context &, const mmq_args &, const mmq_x_tab &, cudaStream_t);
template bool mul_mat_q_tab_case<GGML_TYPE_Q2_0>(
    ggml_backend_cuda_context &, const mmq_args &, const mmq_x_tab &, cudaStream_t);
}

namespace {

int64_t blck(ggml_type t) { return ggml_blck_size(t); }

// One (format, shape) case. Returns max relative error vs the CPU tier and
// prints per-launch time at decode width (NT=1).
template <ggml_type T>
bool run_one(ggml_backend_cuda_context & ctx, int64_t NR, int64_t K,
             int dot_kind, const char * name, std::mt19937 & rng) {
    printf("mmq-probe: begin %s %lldx%lld\n", name, (long long)NR, (long long)K); fflush(stdout);
    const int64_t nb_per_row = K / blck(T);            // x blocks per row
    const size_t ts = ggml_type_size(T);
    const int64_t KP = GGML_PAD(K, 512);

    std::vector<uint8_t> hrow((size_t)NR * nb_per_row * ts);
    for (auto & v : hrow) v = (uint8_t)(rng() & 0xff);
    // All model formats store the block f16 scale d in bytes 0..1; keep it in
    // the sane range a GGUF would contain (model scales are never denormal/inf).
    for (size_t b = 0; b * ts < hrow.size(); ++b) {
        uint16_t * p = (uint16_t *)&hrow[b * ts];
        const float v = 0.01f + 0.1f * (float)(rng() & 0xffffu) / 65535.0f;
        __half hh = __float2half(v);
        std::memcpy(p, &hh, 2);
    }
    std::vector<float> hx((size_t)K);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    for (auto & v : hx) v = uni(rng);

    const size_t ybytes = (size_t)KP * sizeof(block_q8_1) / QK8_1
        + (size_t)ggml_cuda_mmq_get_J_max(T, false, 860, 1) * sizeof(block_q8_1_mmq);

    char *d_y = nullptr; float *d_x = nullptr; float *d_dst = nullptr; char *d_w = nullptr;
    if (cudaMalloc((void **)&d_y, ybytes) != cudaSuccess) return false;
    // quantize reads ne11=KP values per column: d_x must be KP-sized and
    // zero-padded past K or the tail quantization reads uninitialized VRAM.
    if (cudaMalloc((void **)&d_x, (size_t)KP * sizeof(float)) != cudaSuccess) return false;
    cudaMemset(d_x, 0, (size_t)KP * sizeof(float));
    if (cudaMalloc((void **)&d_dst, (size_t)NR * sizeof(float)) != cudaSuccess) return false;
    if (cudaMalloc((void **)&d_w, hrow.size()) != cudaSuccess) return false;
    cudaMemcpy(d_w, hrow.data(), hrow.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice);

    quantize_mmq_q8_1_cuda(d_x, nullptr, d_y, T, K, 0, 0, 0, KP, 1, 1, 1, 0);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        printf("mmq-probe: %s %zux%lld: quantize failed\n", name, ts, (long long)K);
        cudaFree(d_w); cudaFree(d_dst); cudaFree(d_x); cudaFree(d_y);
        return false;
    }

    mmq_args args = {
        d_w, T, (const int *)d_y, nullptr, nullptr, d_dst, nullptr,
        // Field semantics per this mmq.cuh (Strata moe_mmq.cu:371 fill): the y
        // side (xq) carries one column per token; ncols_dst = token count
        // (= column mask tile_y_max_j), ncols_y = y columns, nrows_dst serves
        // as stride_col_dst = output-row count. Old fill passed ncols_dst=NR,
        // which unmasked J-column garbage writes over valid outputs.
        K, NR, 1, K / blck(T), 1, NR,
        1, 1, 0, 0, 0,
        1, 1, 0, 0, 0,
        1, 1,
    };
    mul_mat_q_case<T>(ctx, args, 0);
    fflush(stdout);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        printf("mmq-probe: %s %zux%lld: kernel error: %s\n", name, ts, (long long)K,
            cudaGetErrorString(cudaGetLastError()));
        cudaFree(d_w); cudaFree(d_dst); cudaFree(d_x); cudaFree(d_y);
        return false;
    }
    {
        std::vector<char> hy0(16);
        cudaMemcpy(hy0.data(), d_y, 16, cudaMemcpyDeviceToHost);
        printf("  hy0 meta: f32 d0=%g  half d=%g s=%g\n", *(const float *)hy0.data(),
            __half2float(*(const __half *)hy0.data()),
            __half2float(((const __half *)hy0.data())[1]));
    }
    std::vector<float> dst((size_t)NR);
    cudaMemcpy(dst.data(), d_dst, dst.size() * sizeof(float), cudaMemcpyDeviceToHost);

    // Two references:
    //  refq  = CPU dot on the EXACT dequantized q8_1_mmq activations the kernel
    //          actually consumed (D4 layout: 144 B per 128 vals = float d4[4] +
    //          int8 qs[128], confirmed by hy dump). Kernel must match this to
    //          fp32 roundoff -> the real correctness gate.
    //  refx  = CPU dot on the exact float x. Difference = accepted q8_1
    //          activation-quantization noise (informational only).
    std::vector<char> hy((size_t)KP / 128 * 144);
    cudaMemcpy(hy.data(), d_y, hy.size(), cudaMemcpyDeviceToHost);
    std::vector<float> xq((size_t)K);
    for (int64_t k = 0; k < K; ++k) {
        const int64_t b = k / 128, o = k % 128;
        const char * blk = hy.data() + b * 144;
        const float d = ((const float *)blk)[o / 32];
        xq[k] = d * (float)blk[16 + o];
    }
    const float * hxq = hx.data();
    double max_rel = 0.0, max_noise = 0.0;
    int64_t worst = -1;
    int okdots = 0;
    for (int64_t r = 0; r < NR; ++r) {
        const uint8_t * row = &hrow[(size_t)r * nb_per_row * ts];
        float ref = 0.0f, refx = 0.0f;
        if (!fnx::vec_dot_fused((uint32_t)dot_kind, row, xq.data(), K, ref) ||
            !fnx::vec_dot_fused((uint32_t)dot_kind, row, hxq, K, refx)) {
            printf("mmq-probe: %s: CPU dot kind %d unsupported\n", name, dot_kind);
            break;
        }
        ++okdots;
        const double got = dst[r], want = ref;
        const double rel = fabs(got - want);
        if (rel > max_rel) { max_rel = rel; worst = r; }
        const double renoise = fabs(got - (double)refx);
        if (renoise > max_noise) max_noise = renoise;
    }
    // Gate: kernel vs CPU dot over the exact same q8_1 activations (fp32
    // roundoff only). Informational: deviation vs exact float x = quant noise.
    const bool pass = okdots == NR && max_rel < 0.1;
    printf("mmq-probe: %s (%zu B/blk) %lldx%lld: max abs vs q8_1-ref %.3e, vs exact-x %.3e -> %s\n",
        name, ts, (long long)NR, (long long)K, max_rel, max_noise, pass ? "OK" : "BAD");
    if (!pass && okdots > 0) {
        std::vector<char> hy(32);
        cudaMemcpy(hy.data(), d_y, 32, cudaMemcpyDeviceToHost);
        printf("  hy[0..31]:"); for (int i = 0; i < 32; ++i) printf(" %02x", (uint8_t)hy[i]);
        printf("\n  hy meta f32: d0=%g d1=%g d2=%g d3=%g\n",
            *(const float*)&hy[0], *(const float*)&hy[4], *(const float*)&hy[8], *(const float*)&hy[12]);
        printf("  hrow[0..17]:"); for (int i = 0; i < 18; ++i) printf(" %02x", hrow[i]);
        printf("\n  xq[0..7]:"); for (int i = 0; i < 8; ++i) printf(" %g", xq[i]);
        printf("\n  x[0..7]:"); for (int i = 0; i < 8; ++i) printf(" %g", hx[i]);
        printf("\n");
        for (int64_t r = 0; r < NR && r < 4; ++r) {
            float ref = 0.0f;
            fnx::vec_dot_fused((uint32_t)dot_kind, &hrow[(size_t)r * nb_per_row * ts],
                xq.data(), K, ref);
            printf("  row %lld: got %.4f want %.4f\n", (long long)r, dst[r], ref);
        }
        if (worst >= 4) {
            float ref = 0.0f;
            fnx::vec_dot_fused((uint32_t)dot_kind, &hrow[(size_t)worst * nb_per_row * ts],
                xq.data(), K, ref);
            printf("  WORST row %lld: got %.4f want %.4f\n", (long long)worst, dst[worst], ref);
        }
    }

    if (!pass) {
        cudaFree(d_w); cudaFree(d_dst); cudaFree(d_x); cudaFree(d_y);
        return false;
    }

    // ---- table variant (Strata moe_mmq_tab port). The engine's grouped decode
    // launches use the pointer table; single-expert tab must be bit-identical
    // to the direct path, two-expert tab must match per-expert CPU refs. ----
    bool tab_ok = true;
    {
        fnx_mmq::mmq_x_tab tab1{};
        for (int i = 0; i < 16; ++i) tab1.p[i] = (const char *)d_w;
        mmq_args a1 = args;                    // args.dst == d_dst (device); reuse it
        if (!fnx_mmq::mul_mat_q_tab_case<T>(ctx, a1, tab1, 0)) tab_ok = false;
        else if (cudaDeviceSynchronize() != cudaSuccess) { cudaGetLastError(); tab_ok = false; }
        else {
            std::vector<float> dtab((size_t)NR);
            cudaMemcpy(dtab.data(), d_dst, (size_t)NR * sizeof(float), cudaMemcpyDeviceToHost);
            if (memcmp(dtab.data(), dst.data(), (size_t)NR * sizeof(float)) != 0) tab_ok = false;
        }
        printf("mmq-probe: %s tab1 vs plain: %s\n", name, tab_ok ? "bit-exact" : "MISMATCH");
        fflush(stdout);
    }
    {
        std::vector<uint8_t> hrow2 = hrow;   // second expert: same block scales, different payload
        for (size_t b = 0; b * ts < hrow2.size(); ++b)
            for (size_t o = 2; o < ts; ++o) hrow2[b * ts + o] ^= 0xA5;
        char * d_w2 = nullptr;
        if (cudaMalloc((void **)&d_w2, hrow2.size()) != cudaSuccess) tab_ok = false;
        cudaMemcpy(d_w2, hrow2.data(), hrow2.size(), cudaMemcpyHostToDevice);
        fnx_mmq::mmq_x_tab tab2{};
        for (int i = 0; i < 16; ++i) tab2.p[i] = (i == 0) ? (const char *)d_w : (const char *)d_w2;
        float * d_dtab2 = nullptr;
        if (cudaMalloc((void **)&d_dtab2, (size_t)2 * NR * sizeof(float)) != cudaSuccess) tab_ok = false;
        mmq_args a2 = args;
        a2.dst = d_dtab2;
        a2.nchannels_x = 2;                    // ratio 1: expert z -> tab.p[z]
        a2.nchannels_y = 2;
        a2.stride_channel_dst = (int64_t)NR;   // xq column shared (stride_channel_y stays 0)
        double m0 = 0.0, m1 = 0.0;
        if (!d_dtab2) tab_ok = false;
        else if (!fnx_mmq::mul_mat_q_tab_case<T>(ctx, a2, tab2, 0)) tab_ok = false;
        else if (cudaDeviceSynchronize() != cudaSuccess) { cudaGetLastError(); tab_ok = false; }
        else {
            std::vector<float> dtab2((size_t)2 * NR);
            cudaMemcpy(dtab2.data(), d_dtab2, (size_t)2 * NR * sizeof(float), cudaMemcpyDeviceToHost);
            for (int64_t r = 0; r < NR; ++r) {
                float ref0 = 0.0f, ref1 = 0.0f;
                fnx::vec_dot_fused((uint32_t)dot_kind, &hrow[(size_t)r * nb_per_row * ts], xq.data(), K, ref0);
                fnx::vec_dot_fused((uint32_t)dot_kind, &hrow2[(size_t)r * nb_per_row * ts], xq.data(), K, ref1);
                const double e0 = fabs((double)dtab2[r] - ref0);
                const double e1 = fabs((double)dtab2[NR + r] - ref1);
                if (e0 > m0) m0 = e0;
                if (e1 > m1) m1 = e1;
            }
            if (m0 >= 0.1 || m1 >= 0.1) tab_ok = false;
        }
        printf("mmq-probe: %s tab2 two-expert: max abs e0=%.3e e1=%.3e -> %s\n",
            name, m0, m1, tab_ok ? "OK" : "BAD");
        fflush(stdout);
        cudaFree(d_w2);
        cudaFree(d_dtab2);
    }
    if (!tab_ok) {
        cudaFree(d_w); cudaFree(d_dst); cudaFree(d_x); cudaFree(d_y);
        return false;
    }

    // Informational timing (Strata may share the GPU: treat as an upper bound).
    for (int i = 0; i < 50; ++i) mul_mat_q_case<T>(ctx, args, 0);
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int REP = 300;
    for (int i = 0; i < REP; ++i) mul_mat_q_case<T>(ctx, args, 0);
    cudaDeviceSynchronize();
    const double us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - t0).count() / REP;
    printf("mmq-probe: %s %zux%lld x1: %.2f us/launch (%.1f MiB weights)\n",
        name, (unsigned long long)NR, (long long)K, us,
        (double)hrow.size() / (1024.0 * 1024.0));

    cudaFree(d_w); cudaFree(d_dst); cudaFree(d_x); cudaFree(d_y);
    return pass;
}

} // namespace

namespace ktest {

bool mmq_selftest() {
    printf("mmq-probe: enter\n"); fflush(stdout);
    ggml_backend_cuda_context ctx{};
    ctx.pool_buf.reserve((size_t)16 << 20); // stream-k fixup scratch (pre-reserved)
    printf("mmq-probe: pool ok\n"); fflush(stdout);

    std::mt19937 rng(20261225u);
    bool ok = true;
    // gate/up matrices: 640 rows x K=2560; down projections: 2560 rows x K=640.
    ok &= run_one<GGML_TYPE_IQ3_XXS>(ctx, 640, 2560, 18, "IQ3_XXS", rng);
    ok &= run_one<GGML_TYPE_IQ2_S>(ctx, 640, 2560, 22, "IQ2_S", rng);
    ok &= run_one<GGML_TYPE_IQ3_S>(ctx, 640, 2560, 21, "IQ3_S", rng);
    ok &= run_one<GGML_TYPE_IQ4_XS>(ctx, 640, 2560, 23, "IQ4_XS", rng);
    // Down projections per moe_dn_kind(): IQ4_NL(20) and Q2_0(42) only.
    ok &= run_one<GGML_TYPE_IQ4_NL>(ctx, 2560, 640, 20, "IQ4_NL-down", rng);
    ok &= run_one<GGML_TYPE_Q2_0>(ctx, 2560, 640, 42, "Q2_0-down", rng);

    printf("mmq-probe: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace ktest
