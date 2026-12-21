// graph.h - P11-D D10b: whole-step graph plumbing (plan v8 §2d, D10.6).
// Strata counterpart: src/core/graph.cpp (upload/evict, wait_ms, refuse).
//
// One capture walk -> one instantiated exec -> replay per token. Every
// address the walk touches must be fixed for the life of the graph:
// mapped pinned host memory or a permanent device buffer. There are NO
// child graphs on this runtime (measured REFUSED 2026-12-31) - module
// bodies record INLINE, the shape proven by cuda::inline_step_graph_selftest.
//
// Fail-closed: any error while recording or instantiating abandons the
// capture and latches `refused`; the caller runs the eager path for the
// rest of the run. One retry at most (D10.6).
#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <functional>
#include <string>

namespace fnx {
    namespace gstep {

        struct StepGraph {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            size_t nodes = 0;
            bool refused = false;      // sticky: eager fallback for the run
            std::string err;
        };

        // Record `walk` on `stream` (the native decode stream, D10.1),
        // instantiate. On any failure: destroy the partial graph, set
        // refused + err, return false. Never leaves capture active.
        bool capture(StepGraph& sg, cudaStream_t stream,
            const std::function<void()>& walk, std::string& err);

        // Counted launch (g_gl_count) - every graph submit goes through here.
        bool replay(const StepGraph& sg, cudaStream_t stream, std::string& err);

        void drop(StepGraph& sg);

    } // namespace gstep
} // namespace fnx
