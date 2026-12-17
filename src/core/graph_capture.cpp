#include "graph_capture.h"
#include "log.h"
#include "../cuda/gemv_quant.cuh"

#include <chrono>
#include <cstdio>
#include <cstdlib>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace fnx {
    namespace {

        bool fail(std::string& err, const char* what, cudaError_t e) {
            err = std::string(what) + ": " + cudaGetErrorString(e);
            return false;
        }

        inline void cpu_pause() {
#if defined(_MSC_VER)
            _mm_pause();
#else
            __builtin_ia32_pause();
#endif
        }

    }  // namespace

    CapturedGraph& CapturedGraph::operator=(CapturedGraph&& o) noexcept {
        if (this != &o) {
            reset();
            graph_ = o.graph_;
            exec_ = o.exec_;
            done_ = o.done_;
            nodes_ = o.nodes_;
            o.graph_ = nullptr;
            o.exec_ = nullptr;
            o.done_ = nullptr;
            o.nodes_ = 0;
        }
        return *this;
    }

    void CapturedGraph::reset() {
        if (exec_) { cudaGraphExecDestroy(exec_); exec_ = nullptr; }
        if (graph_) { cudaGraphDestroy(graph_); graph_ = nullptr; }
        if (done_) { cudaEventDestroy(done_); done_ = nullptr; }
        nodes_ = 0;
    }

    bool CapturedGraph::begin(void* stream, std::string& err) {
        if (graph_ || exec_) { err = "begin: already recorded"; return false; }
        const cudaError_t e = cudaStreamBeginCapture((cudaStream_t)stream,
            cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) return fail(err, "cudaStreamBeginCapture", e);
        return true;
    }

    bool CapturedGraph::end(void* stream, std::string& err) {
        cudaError_t e = cudaStreamEndCapture((cudaStream_t)stream, &graph_);
        if (e != cudaSuccess) { graph_ = nullptr; return fail(err, "cudaStreamEndCapture", e); }

        nodes_ = 0;
        e = cudaGraphGetNodes(graph_, nullptr, &nodes_);
        if (e != cudaSuccess) return fail(err, "cudaGraphGetNodes", e);

        if (nodes_ == 0) {
            err = "end: capture recorded ZERO nodes";
            reset();
            return false;
        }

        e = cudaGraphInstantiate(&exec_, graph_, nullptr, nullptr, 0);
        if (e != cudaSuccess) return fail(err, "cudaGraphInstantiate", e);

        e = cudaEventCreateWithFlags(&done_, cudaEventDisableTiming);
        if (e != cudaSuccess) return fail(err, "cudaEventCreateWithFlags", e);
        return true;
    }

    bool CapturedGraph::launch(void* stream, std::string& err) const {
        if (!exec_) { err = "launch: not recorded"; return false; }
        cudaError_t e = cudaGraphLaunch(exec_, (cudaStream_t)stream);
        if (e != cudaSuccess) return fail(err, "cudaGraphLaunch", e);
        e = cudaEventRecord(done_, (cudaStream_t)stream);
        if (e != cudaSuccess) return fail(err, "cudaEventRecord", e);
        return true;
    }

    bool CapturedGraph::wait_ms(int timeout_ms) const {
        if (!done_) return false;
        const auto deadline = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(timeout_ms);
        for (;;) {
            const cudaError_t q = cudaEventQuery(done_);
            if (q == cudaSuccess) return true;
            if (q != cudaErrorNotReady) return false;
            if (std::chrono::steady_clock::now() >= deadline) return false;
            for (int i = 0; i < 64; ++i) cpu_pause();
        }
    }

    // ---- GraphRegistry ----

    GraphRegistry& GraphRegistry::instance() {
        static GraphRegistry reg;
        return reg;
    }

    bool GraphRegistry::record(GraphPhase phase, int n_tokens,
        const std::function<void()>& body, std::string& err) {
        const Key k{ (int)phase, n_tokens };
        if (graphs_.count(k)) return true;  // already recorded

        // Get the CUDA stream from the native GEMV layer
        cudaStream_t s = cuda::native_stream();
        stream_ = (void*)s;

        CapturedGraph g;
        if (!g.begin(stream_, err)) return false;
        body();

        const cudaError_t body_err = cudaGetLastError();
        if (body_err != cudaSuccess) {
            cudaGraph_t junk = nullptr;
            cudaStreamEndCapture(s, &junk);
            if (junk) cudaGraphDestroy(junk);
            return fail(err, "capture body left CUDA error", body_err);
        }
        if (!g.end(stream_, err)) return false;

        graphs_.emplace(k, std::move(g));
        ++captures_;
        LOGI("graph: captured %s n=%d (%zu nodes)", to_string(phase), n_tokens,
            graphs_[k].nodes());
        return true;
    }

    const CapturedGraph* GraphRegistry::find(GraphPhase phase, int n_tokens) const {
        const auto it = graphs_.find(Key{ (int)phase, n_tokens });
        return it == graphs_.end() ? nullptr : &it->second;
    }

    bool GraphRegistry::launch(GraphPhase phase, int n_tokens,
        int timeout_ms, std::string& err) const {
        const CapturedGraph* g = find(phase, n_tokens);
        if (!g) {
            err = std::string("launch: no graph for ") + to_string(phase) +
                " n=" + std::to_string(n_tokens);
            return false;
        }
        if (!g->launch(stream_, err)) return false;
        if (!g->wait_ms(timeout_ms)) {
            err = "launch: timed out";
            return false;
        }
        return true;
    }

    // ---- Environment helpers ----

    bool graph_capture_enabled() {
        static int v = -1;
        if (v < 0) { const char* e = getenv("FNX_GRAPH_CAPTURE"); v = (e && e[0] == '1') ? 1 : 0; }
        return v != 0;
    }

    bool graph_replay_enabled() {
        static int v = -1;
        if (v < 0) { const char* e = getenv("FNX_GRAPH_REPLAY"); v = (e && e[0] == '1') ? 1 : 0; }
        return v != 0;
    }

} // namespace fnx