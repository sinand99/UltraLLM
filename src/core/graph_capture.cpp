#include "graph_capture.h"
#include "log.h"
#include "../cuda/graph_step.cuh"   // P11-D counted graph_launch wrapper
#include <chrono>
#include <cstdlib>

namespace fnx {

    const char* to_string(GraphPhase phase) {
        switch (phase) {
        case GraphPhase::Decode: return "Decode";
        case GraphPhase::Prefill: return "Prefill";
        default: return "Unknown";
        }
    }

    GraphState::~GraphState() {
        reset();
    }

    GraphState::GraphState(GraphState&& other) noexcept {
        graph = other.graph;
        exec = other.exec;
        done = other.done;
        nodes = other.nodes;
        other.graph = nullptr;
        other.exec = nullptr;
        other.done = nullptr;
        other.nodes = 0;
    }

    GraphState& GraphState::operator=(GraphState&& other) noexcept {
        if (this != &other) {
            reset();
            graph = other.graph;
            exec = other.exec;
            done = other.done;
            nodes = other.nodes;
            other.graph = nullptr;
            other.exec = nullptr;
            other.done = nullptr;
            other.nodes = 0;
        }
        return *this;
    }

    void GraphState::reset() {
        if (exec) {
            cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
        if (graph) {
            cudaGraphDestroy(graph);
            graph = nullptr;
        }
        if (done) {
            cudaEventDestroy(done);
            done = nullptr;
        }
        nodes = 0;
    }

    GraphRegistry::GraphRegistry() {
        if (cudaStreamCreate(&capture_stream_) != cudaSuccess) {
            capture_stream_ = nullptr;
        }
    }

    GraphRegistry::~GraphRegistry() {
        graphs_.clear();
        if (capture_stream_) {
            cudaStreamDestroy(capture_stream_);
        }
    }

    GraphRegistry& GraphRegistry::instance() {
        static GraphRegistry registry;
        return registry;
    }

    bool GraphRegistry::record(GraphPhase phase, int n_tokens,
        const std::function<void()>& body,
        std::string& err) {
        Key key{ phase, n_tokens };

        if (graphs_.find(key) != graphs_.end()) {
            return true;
        }

        if (!capture_stream_) {
            err = "capture stream not available";
            return false;
        }

        GraphState state;

        cudaError_t cuda_err = cudaStreamBeginCapture(
            capture_stream_, cudaStreamCaptureModeGlobal);
        if (cuda_err != cudaSuccess) {
            err = std::string("cudaStreamBeginCapture failed: ") +
                cudaGetErrorString(cuda_err);
            return false;
        }

        try {
            body();
        }
        catch (const std::exception& e) {
            cudaGraph_t junk = nullptr;
            cudaStreamEndCapture(capture_stream_, &junk);
            if (junk) cudaGraphDestroy(junk);
            err = std::string("capture body threw: ") + e.what();
            return false;
        }

        cuda_err = cudaGetLastError();
        if (cuda_err != cudaSuccess) {
            cudaGraph_t junk = nullptr;
            cudaStreamEndCapture(capture_stream_, &junk);
            if (junk) cudaGraphDestroy(junk);
            err = std::string("capture body left CUDA error: ") +
                cudaGetErrorString(cuda_err);
            return false;
        }

        cuda_err = cudaStreamEndCapture(capture_stream_, &state.graph);
        if (cuda_err != cudaSuccess) {
            err = std::string("cudaStreamEndCapture failed: ") +
                cudaGetErrorString(cuda_err);
            return false;
        }

        cuda_err = cudaGraphGetNodes(state.graph, nullptr, &state.nodes);
        if (cuda_err != cudaSuccess) {
            cudaGraphDestroy(state.graph);
            state.graph = nullptr;
            err = std::string("cudaGraphGetNodes failed: ") +
                cudaGetErrorString(cuda_err);
            return false;
        }

        if (state.nodes == 0) {
            cudaGraphDestroy(state.graph);
            state.graph = nullptr;
            err = "capture recorded ZERO nodes";
            return false;
        }

        // Strata capture discipline (graph.cpp:4556): instantiate, and on an
        // OOM evict the OTHER cached graphs and retry once. Multiple width
        // families coexist; the budget can fail any single one.
        cuda_err = cudaGraphInstantiate(&state.exec, state.graph, nullptr, nullptr, 0);
        if (cuda_err == cudaErrorMemoryAllocation) {
            size_t freed = 0;
            for (auto& kv : graphs_) {
                if (kv.second.exec) { cudaGraphExecDestroy(kv.second.exec); ++freed; }
                if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
            }
            graphs_.clear();
            cudaGetLastError();
            if (freed)
                fprintf(stderr, "graph registry: instantiate OOM, evicted %zu "
                    "cached graphs, retrying\n", freed);
            cuda_err = cudaGraphInstantiate(&state.exec, state.graph, nullptr, nullptr, 0);
        }
        if (cuda_err != cudaSuccess) {
            cudaGraphDestroy(state.graph);
            state.graph = nullptr;
            err = std::string("cudaGraphInstantiate failed: ") +
                cudaGetErrorString(cuda_err);
            return false;
        }
        // Upload once so the first launch does not pay the copy (Strata:
        // instantiate then GraphUpload+sync at build time).
        if (cudaGraphUpload(state.exec, capture_stream_) == cudaSuccess)
            cudaStreamSynchronize(capture_stream_);
        cudaGetLastError();

        cuda_err = cudaEventCreateWithFlags(&state.done, cudaEventDisableTiming);
        if (cuda_err != cudaSuccess) {
            cudaGraphExecDestroy(state.exec);
            cudaGraphDestroy(state.graph);
            state.exec = nullptr;
            state.graph = nullptr;
            err = std::string("cudaEventCreateWithFlags failed: ") +
                cudaGetErrorString(cuda_err);
            return false;
        }

        LOGI("graph: captured %s n_tokens=%d (%zu nodes)",
            to_string(phase), n_tokens, state.nodes);

        graphs_[key] = std::move(state);
        return true;
    }

    const GraphState* GraphRegistry::find(GraphPhase phase, int n_tokens) const {
        Key key{ phase, n_tokens };
        auto it = graphs_.find(key);
        return it != graphs_.end() ? &it->second : nullptr;
    }

    bool GraphRegistry::launch(GraphPhase phase, int n_tokens,
        cudaStream_t stream, int timeout_ms,
        std::string& err) {
        Key key{ phase, n_tokens };
        auto it = graphs_.find(key);

        if (it == graphs_.end()) {
            err = "no graph recorded for this configuration";
            return false;
        }

        GraphState& state = it->second;

        cudaError_t cuda_err = cuda::graph_launch(state.exec, stream);
        if (cuda_err != cudaSuccess) {
            err = std::string("cudaGraphLaunch failed: ") +
                cudaGetErrorString(cuda_err);
            return false;
        }

        cuda_err = cudaEventRecord(state.done, stream);
        if (cuda_err != cudaSuccess) {
            err = std::string("cudaEventRecord failed: ") +
                cudaGetErrorString(cuda_err);
            return false;
        }

        if (!wait_ms(state.done, timeout_ms)) {
            err = "graph execution timed out";
            return false;
        }

        return true;
    }

    bool GraphRegistry::wait_ms(cudaEvent_t event, int timeout_ms) {
        if (!event) return false;

        auto deadline = std::chrono::steady_clock::now() +
            std::chrono::milliseconds(timeout_ms);

        while (true) {
            cudaError_t status = cudaEventQuery(event);

            if (status == cudaSuccess) {
                return true;
            }

            if (status != cudaErrorNotReady) {
                return false;
            }

            if (std::chrono::steady_clock::now() >= deadline) {
                return false;
            }

#if defined(_MSC_VER)
            _mm_pause();
#else
            __builtin_ia32_pause();
#endif
        }
    }

    GraphRegistry& get_graph_registry() {
        static GraphRegistry registry;
        return registry;
    }

    bool graph_capture_enabled() {
        const char* env = std::getenv("FNX_GRAPH_CAPTURE");
        return env && env[0] == '1';
    }

    bool graph_replay_enabled() {
        const char* env = std::getenv("FNX_GRAPH_REPLAY");
        return env && env[0] == '1';
    }

} // namespace fnx