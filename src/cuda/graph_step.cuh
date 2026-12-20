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
