#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace fnx {

    enum class GraphPhase : int { Decode = 0, Prefill = 1 };

    inline const char* to_string(GraphPhase t) {
        return t == GraphPhase::Decode ? "Decode" : "Prefill";
    }

    // One recorded graph. Move-only.
    class CapturedGraph {
    public:
        CapturedGraph() = default;
        ~CapturedGraph() { reset(); }
        CapturedGraph(const CapturedGraph&) = delete;
        CapturedGraph& operator=(const CapturedGraph&) = delete;
        CapturedGraph(CapturedGraph&& o) noexcept { *this = std::move(o); }
        CapturedGraph& operator=(CapturedGraph&& o) noexcept;

        bool begin(void* stream, std::string& err);
        bool end(void* stream, std::string& err);
        bool launch(void* stream, std::string& err) const;
        bool wait_ms(int timeout_ms) const;

        size_t nodes() const { return nodes_; }
        bool valid() const { return exec_ != nullptr; }

    private:
        void reset();
        cudaGraph_t graph_ = nullptr;
        cudaGraphExec_t exec_ = nullptr;
        cudaEvent_t done_ = nullptr;
        size_t nodes_ = 0;
    };

    // Capture-once, replay-many, keyed by (phase, n_tokens).
    class GraphRegistry {
    public:
        static GraphRegistry& instance();

        bool record(GraphPhase phase, int n_tokens,
            const std::function<void()>& body, std::string& err);

        const CapturedGraph* find(GraphPhase phase, int n_tokens) const;

        bool launch(GraphPhase phase, int n_tokens, int timeout_ms, std::string& err) const;

        size_t size() const { return graphs_.size(); }
        size_t captures() const { return captures_; }

    private:
        GraphRegistry() = default;
        using Key = std::pair<int, int>;
        void* stream_ = nullptr;
        std::map<Key, CapturedGraph> graphs_;
        size_t captures_ = 0;
    };

    // Environment-controlled graph enablement
    bool graph_capture_enabled();
    bool graph_replay_enabled();

} // namespace fnx