#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <functional>
#include <unordered_map>

namespace fnx {

    enum class GraphPhase : int {
        Decode = 0,
        Prefill = 1
    };

    const char* to_string(GraphPhase phase);

    struct GraphState {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        cudaEvent_t done = nullptr;
        size_t nodes = 0;

        GraphState() = default;
        ~GraphState();

        GraphState(const GraphState&) = delete;
        GraphState& operator=(const GraphState&) = delete;
        GraphState(GraphState&& other) noexcept;
        GraphState& operator=(GraphState&& other) noexcept;

        void reset();
    };

    class GraphRegistry {
    public:
        GraphRegistry();
        ~GraphRegistry();

        static GraphRegistry& instance();

        bool record(GraphPhase phase, int n_tokens,
            const std::function<void()>& body,
            std::string& err);

        const GraphState* find(GraphPhase phase, int n_tokens) const;

        bool launch(GraphPhase phase, int n_tokens,
            cudaStream_t stream, int timeout_ms,
            std::string& err);

        size_t graph_count() const { return graphs_.size(); }

        static bool wait_ms(cudaEvent_t event, int timeout_ms);

    private:
        struct Key {
            GraphPhase phase;
            int n_tokens;

            bool operator==(const Key& other) const {
                return phase == other.phase && n_tokens == other.n_tokens;
            }
        };

        struct KeyHash {
            size_t operator()(const Key& k) const {
                return std::hash<int>()(static_cast<int>(k.phase)) ^
                    (std::hash<int>()(k.n_tokens) << 1);
            }
        };

        std::unordered_map<Key, GraphState, KeyHash> graphs_;
        cudaStream_t capture_stream_ = nullptr;
    };

    GraphRegistry& get_graph_registry();

    bool graph_capture_enabled();
    bool graph_replay_enabled();

} // namespace fnx