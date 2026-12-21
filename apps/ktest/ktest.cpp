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
#include "graph_step.cuh"
#include "gemv_quant.cuh"
#include "gdn_ab.cuh"

#include <cstdio>

int main() {
    int fails = 0;
    ktest::probe_fastmath();
    if (!fnx::cuda::hc_combine_selftest()) ++fails;
    if (!fnx::cuda::graph_step_selftest()) ++fails;
    if (!fnx::cuda::doorbell_selftest()) ++fails;
    if (!fnx::cuda::qsa_head_selftest()) ++fails;
    if (!fnx::cuda::qsa_pool_gate(12, 1025)) ++fails;
    if (!fnx::cuda::gdn_ab_selftest()) ++fails;
    printf("ktest: %s (%d failed)\n", fails ? "FAIL" : "PASS", fails);
    return fails;
}
