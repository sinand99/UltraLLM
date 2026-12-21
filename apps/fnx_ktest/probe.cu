// apps/ktest/probe.cu - see probe.cuh. Measures what -use_fast_math actually
// costs on this box for the primitives the engine's device elementwise uses
// (hc combine gate 2*sigmoid(x/hc), softmax denominators). One kernel, three
// variants per x, compared against a host double reference.
#include "probe.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cmath>

namespace ktest {
    namespace {
        constexpr int N = 40001;          // x = -40.0 .. 40.0, step 0.002
        constexpr float X0 = -40.0f;
        constexpr float DX = 80.0f / (N - 1);

        __global__ void sigmoid_err_kernel(float* err_proj, float* err_expf,
            float* err_div) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= N) return;
            const float x = X0 + DX * i;
            // 1) exactly what the engine compiles under FastMath=true:
            const float a = 2.0f * (1.0f / (1.0f + expf(-x)));
            // 2) explicit fast intrinsic (what native_hc_mix could use):
            const float b = 2.0f * (1.0f / (1.0f + __expf(-x)));
            // 3) fast division, precise expf:
            const float c = __fdividef(2.0f, 1.0f + expf(-x));
            err_proj[i] = a; err_expf[i] = b; err_div[i] = c;
        }
    }

    int probe_fastmath() {
        std::vector<float> pa(N), pb(N), pc(N);
        float* da = nullptr; float* db = nullptr; float* dc = nullptr;
        if (cudaMalloc((void**)&da, N * 4) != cudaSuccess ||
            cudaMalloc((void**)&db, N * 4) != cudaSuccess ||
            cudaMalloc((void**)&dc, N * 4) != cudaSuccess) {
            printf("fastmath probe: FAIL alloc\n"); return 0;
        }
        sigmoid_err_kernel<<<(N + 255) / 256, 256>>>(da, db, dc);
        bool ok = cudaGetLastError() == cudaSuccess
            && cudaDeviceSynchronize() == cudaSuccess;
        cudaMemcpy(pa.data(), da, N * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(pb.data(), db, N * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(pc.data(), dc, N * 4, cudaMemcpyDeviceToHost);
        cudaFree(da); cudaFree(db); cudaFree(dc);
        if (!ok) { printf("fastmath probe: FAIL kernel\n"); return 0; }

        double m1 = 0, m2 = 0, m3 = 0;   // max abs error of w in [0,2]
        double r1 = 0, r2 = 0, r3 = 0;   // max rel error at x in [-20,20]
        for (int i = 0; i < N; ++i) {
            const double x = X0 + DX * i;
            const double ref = 2.0 / (1.0 + std::exp(-x));
            const double d1 = std::fabs(pa[i] - ref);
            const double d2 = std::fabs(pb[i] - ref);
            const double d3 = std::fabs(pc[i] - ref);
            if (d1 > m1) m1 = d1;
            if (d2 > m2) m2 = d2;
            if (d3 > m3) m3 = d3;
            if (x >= -20.0 && x <= 20.0 && ref > 1e-3) {
                if (d1 / ref > r1) r1 = d1 / ref;
                if (d2 / ref > r2) r2 = d2 / ref;
                if (d3 / ref > r3) r3 = d3 / ref;
            }
        }
        printf("fastmath probe (sm_86, project flags): max|w-ref| proj=%.3e "
            "__expf=%.3e __fdividef=%.3e | max rel|x|<=20 proj=%.3e "
            "__expf=%.3e __fdividef=%.3e\n", m1, m2, m3, r1, r2, r3);
        return 0;
    }

} // namespace ktest
