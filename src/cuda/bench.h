#pragma once
#include <cuda_runtime.h>
#include <cstdint>
namespace fnx {
bool cuda_ok(const char* what);
double bench_vram_read_gb_s(uint64_t bytes, int reps);
double bench_host_read_gb_s(uint64_t bytes, int reps);   // zero-copy: our KV-gather path
double bench_pcie_h2d_gb_s(uint64_t bytes, int reps);
double bench_pcie_d2h_gb_s(uint64_t bytes, int reps);
double bench_mma_tflops(int kind, int iters);            // 0=f16,1=bf16,2=tf32 (FP32 accumulate)
} // namespace fnx