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
#include <atomic>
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

        // Device node, reverse direction: dst = mapped pinned, src = device.
        // PLE host-island boundary (plan D10.4 shape): [copy res out]
        // [publish][host services][wait go][copy res back].
        void copy_f32_to_mapped(void* dst_mapped, const float* src, int64_t n, cudaStream_t stream);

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

        // P11-H debug: in-graph per-layer NaN scan of window res rows.
        bool vw_nan_reserve();   // one-shot; called from reserve_workspaces ONLY
        bool vw_nan_rec(int L, int row, int n, cudaStream_t s, bool afterMoe);
        bool vw_hash_reserve(int E);
        float* vw_hash_pin();
        bool vw_hash_rec(int L, int row, const float* d_src, cudaStream_t s,
            bool postAttn);
        bool gdnh_reserve(int wmax);
        float* gdnh_pin();
        int gdnh_width();
        bool gdnh_rec(int gidx, int row, int region, const float* d_src,
            cudaStream_t s);
        bool vw_nan_rec_buf(int L, int row, const float* p, int n, int variant,
            cudaStream_t s);
        bool vw_nan_fetch(unsigned* host, int nl);   // SYNCS; host [2*64][8]

        // ---- mapped-pinned doorbell (plan v8 2d; D3a) -----------------------
        // GPU publishes payload into host-visible memory and increments seq;
        // the host spins instead of paying a stream-sync round trip. Same
        // shape as Strata's doorbell_publish/seq (verify.cpp:2270).
        struct Doorbell {
            void* mapped = nullptr;          // cudaHostAlloc(Mapped) block
            volatile uint32_t* h_seq = nullptr;
            int32_t* h_ids = nullptr;
            float* h_weights = nullptr;
            uint32_t* d_seq = nullptr;       // device views of the same block
            int32_t* d_ids = nullptr;
            float* d_weights = nullptr;
            int n_ids = 0;
            // host-side observability (filled by doorbell_wait callers)
            uint64_t waits = 0, pokes = 0;
            uint64_t spin_ns_sum = 0, spin_ns_max = 0;
        };
        bool doorbell_init(Doorbell& db, int n_ids);
        void doorbell_free(Doorbell& db);

        // Capture-safe: copy ids/weights (device buffers) into the mapped
        // block, THEN increment seq (fenced). Publish order == stream order.
        // (Separate from the bare doorbell_publish(seq) boundary node.)
        void doorbell_publish_ids(const Doorbell& db, const int32_t* ids_dev,
            const float* weights_dev, cudaStream_t stream);

        // Spin until seq >= want. Every ~2 ms poke the driver with a stream
        // query - a pure memory spin never runs the GPU work under WDDM
        // (Strata graph.cpp NOTE 1). Returns false on timeout, no sync.
        bool doorbell_wait(Doorbell& db, uint32_t want, cudaStream_t poke_stream,
            int timeout_ms);

        // One-shot proof: capture+replay of publish, host spin sees every
        // payload exactly. Runs at engine start (fnx_fwd) and in ktest.
        bool doorbell_selftest();
        // ---- P11-D gap attribution counters (self-accounting; forward.cpp
        // reads these for its deep-diag line). After the window graph lands
        // the targets are: g_gl_count == O(width) per token, and the host
        // wait on GPU plans fully inside g_db_wait_ns.
        extern std::atomic<int64_t> g_db_wait_ns; // host spin time in doorbell_wait
        extern std::atomic<int64_t> g_db_calls;   // doorbell_wait invocations
        extern std::atomic<int64_t> g_db_pokes;   // driver pokes issued while spinning
        extern std::atomic<int64_t> g_gl_count;   // cudaGraphLaunch calls
        void db_reset_counters();

        // Counted cudaGraphLaunch wrapper - every graph submit goes through
        // this from P11-D on (HostGraphLaunch's internal launch stays
        // uncounted; it is only used by the selftest).
        inline cudaError_t graph_launch(cudaGraphExec_t ex, cudaStream_t s) {
            g_gl_count.fetch_add(1, std::memory_order_relaxed);
            return cudaGraphLaunch(ex, s);
        }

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

        // P11-D D10.7 (revised): an in-CUDA-capture child graph (graph_launch
        // inside a capture) is REFUSED on this runtime - measured 2026-12-31.
        // Strata composes no child graphs either: the whole-step verify graph
        // records module bodies INLINE. This probe proves that shape: two
        // wait-flag nodes + work kernels recorded in ONE capture, waiting on
        // ONE monotonic mapped flag (values 1 then 2 baked at capture - the
        // Strata ring); the host raises the flag AFTER launching the graph;
        // window A is observed (separate peek stream) while window B is still
        // held. Replayed twice. Prints one line; latched; FNX_GRAPH_STEP=0
        // skips.
        bool inline_step_graph_selftest();

    } // namespace cuda
} // namespace fnx
