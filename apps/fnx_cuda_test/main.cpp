#include "../../src/cuda/gemm.cuh"
#include <cstdio>
#include <vector>
#include <cmath>
#include <chrono>

using namespace fnx;

int main() {
    printf("=== CUDA Plumbing Test ===\n");

    if (!cuda::init()) {
        printf("FAIL: CUDA init failed.\n");
        return 1;
    }

    // Test dimensions: typical HC down-projection or QSA projection
    const int64_t rows = 320;
    const int64_t cols = 10240;

    std::vector<float> M(rows * cols);
    std::vector<float> x(cols);
    std::vector<float> y_cuda(rows, 0.0f);
    std::vector<float> y_cpu(rows, 0.0f);

    // Fill with deterministic pseudo-random data
    for (int64_t i = 0; i < rows * cols; ++i) M[i] = ((i * 13) % 100) / 100.0f - 0.5f;
    for (int64_t i = 0; i < cols; ++i)        x[i] = ((i * 7) % 100) / 100.0f - 0.5f;

    // 1. CPU Reference
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int64_t r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (int64_t c = 0; c < cols; ++c) {
            sum += (double)M[r * cols + c] * (double)x[c];
        }
        y_cpu[r] = (float)sum;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // 2. CUDA GEMV
    t0 = std::chrono::high_resolution_clock::now();
    bool ok = cuda::gemv_fp32(M.data(), x.data(), y_cuda.data(), rows, cols);
    t1 = std::chrono::high_resolution_clock::now();
    double cuda_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (!ok) {
        printf("FAIL: cuBLAS GEMV returned error.\n");
        cuda::shutdown();
        return 2;
    }

    // 3. Verify correctness
    double max_err = 0.0;
    for (int64_t r = 0; r < rows; ++r) {
        double err = fabs((double)y_cuda[r] - (double)y_cpu[r]);
        if (err > max_err) max_err = err;
    }

    printf("CPU time:  %.3f ms\n", cpu_ms);
    printf("CUDA time: %.3f ms (includes PCIe H2D + D2H)\n", cuda_ms);
    printf("Max L-inf error vs CPU: %e\n", max_err);

    if (max_err < 1e-3) { // FP32 accumulation differences are normal
        printf("SUCCESS: CUDA plumbing is verified.\n");
    }
    else {
        printf("FAIL: Error too large. Check matrix layout.\n");
    }

    cuda::shutdown();
    return 0;
}