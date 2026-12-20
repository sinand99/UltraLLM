// graph_step.cuh - P11-D whole-step graph boundary nodes (plan v8 §2d).
//
// These are the only host<->GPU handshakes that may live INSIDE a captured
// graph. Every launcher records identically under capture and eager; every
// pointer they touch must stay at a fixed address for the life of the graph
// (mapped pinned host memory, or a permanent device buffer - graph_capture
// reserves nothing, the caller owns the addresses, Strata graph.hpp NOTE 3).
//
// Contract transcribed from Strata: src/kernels/cuda/verify_kernels.cu
// (wait_flag_ge, doorbell publish) and src/kernels/cuda/elementwise.cu
// (copy_i32_from_mapped).
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace fnx {
    namespace cuda {

        // One 1x1 spin node: blocks until *flag >= value.
        // `flag` lives in mapped pinned memory. The host resets it to 0 before
        // each window launch, then raises it monotonically within the window
        // (Strata's "ring": a window-relative group counter). The waited value
        // is baked in at capture, so nodes of one graph wait for 1,2,3,... and
        // the host may serve ahead of the GPU within a window.
        void wait_flag_ge(const uint32_t* flag, uint32_t value, cudaStream_t stream);

        // Device node: dst[0,n) = src[0,n), src read volatile from mapped
        // pinned host memory. Token ids / positions / step ints enter the
        // graph this way - never as kernel arguments (capture freezes args,
        // plan §2d "Inputs cross into the graph as kernels").
        void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, cudaStream_t stream);

        // Device node: system fence, then (*seq)++ in mapped pinned memory.
        // A GPU-published plan reaches the host without any host sync; the
        // host spins *seq (poking the driver per Strata graph.hpp NOTE 1 -
        // under WDDM a pure memory spin never advances submitted work).
        // The row payload itself travels by copy_i32_from_mapped nodes.
        void doorbell_publish(volatile uint32_t* seq, cudaStream_t stream);

        // Layer residual merge: res[h*E+i] += blk[i] * 2*sig(inj[h]/hc), the
        // exact float expression of forward.cpp hc_combine (fp32, same op
        // order). NOT wired into the layer loop yet: that loop is host-cursor
        // and Act buffers are PAGEABLE by default (act_pinned_wanted default
        // off, forward.cpp:2622), so a UVA node over res/blk/inj is illegal
        // until the residual chain is device-resident - that conversion is
        // the real P11-D enabler; this kernel is its node. The host
        // elementwise it replaces is forward.cpp:4831 and :5805. expf here is
        // CUDA's, not MSVC's, and FastMath makes it ~1e-6 off on w (measured
        // by apps/ktest probe); that is the same tolerance the default-on
        // device chains already accept (native_hc_mix). Selftest leg 1 bounds
        // the error on the PRODUCT (|diff|/(1+|blk|) <= 1e-5; ulp of the SUM
        // is meaningless where res cancels the product - the p11d1 run
        // false-failed at max_ulp 1584 that way), leg 2 requires bit-identical
        // through mapped-pinned, leg 3 bit-identical after capture ->
        // instantiate -> replay. ids parity stays the engine-level gate.
        bool hc_combine_dev(float* res, const float* blk, const float* inj,
            int64_t E, int hc, cudaStream_t stream);

        // One-shot start-up check of that kernel against the host formula.
        // Prints "hc combine selftest: PASS/FAIL (...)"; latched.
        // FNX_GRAPH_STEP=0 skips (same switch as graph_step_selftest).
        bool hc_combine_selftest();

        // The WDDM proof the plan names as the first step of P11-D (clone of
        // Strata tests/core/host_graph_launch_test.cu): capture a 4096-node
        // graph whose first node waits on a host flag, upload it, launch it
        // from a helper thread (an instrumented cudaGraphLaunch can block
        // behind the graph's own in-graph waits), service the flag, prove all
        // nodes ran, then prove an early-returning launcher releases the
        // GPU-side waits instead of deadlocking. Prints one line; latched.
        // Returns true on PASS. FNX_GRAPH_STEP=0 skips the run (returns true).
        bool graph_step_selftest();

    } // namespace cuda
} // namespace fnx
