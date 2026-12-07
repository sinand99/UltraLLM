#pragma once
#include "engine.h"
#include "core/model_spec.h"
#include "core/expert_arena.h"
#include "core/tokenizer.h"
#include "core/infer_context.h"
#include <memory>

namespace ultra {

    struct FnxEngine : Engine {
        fnx::ModelSpec m;
        fnx::ExpertArena arena;
        fnx::Tokenizer tk;
        std::unique_ptr<fnx::InferContext> ctx;
        std::string id = "ultrallm-qwen3.8-flash-next";
        int ctx_max = 4096;
        int threads = 11;
        std::vector<int32_t> stop_ids;
        uint64_t prompt_tokens = 0, completion_tokens = 0, cached_tokens = 0;
        fnx::ConvCache cc;
        std::string live_key;
        std::vector<std::string> stop_strings;   // set per request by the server
        std::vector<int32_t> gen_ids;            // last generation, for the export
        bool thinking_on = true;
        int  thinking_budget = 0;
        int  forced_closes = 0;
        void set_thinking(bool on, int budget) override { thinking_on = on; thinking_budget = budget; }
        std::vector<int32_t> last_gen_ids() const override { return gen_ids; }

        bool load(const std::string& shard1, const std::string& shard2,
            int max_ctx, int nthreads, std::string& err);
        void set_stop_strings(const std::vector<std::string>& s) override { stop_strings = s; }

        std::string model_id() const override { return id; }
        int context_window() const override { return ctx_max; }
        std::vector<int32_t> encode(const std::string& text) const override {
            const std::vector<int> v = tk.encode(text);
            return std::vector<int32_t>(v.begin(), v.end());
        }
        bool generate(const std::vector<int32_t>& prompt, int max_tokens,
            const TextSink& sink, std::string& err) override;
        uint64_t last_prompt_tokens() const override { return prompt_tokens; }
        uint64_t last_completion_tokens() const override { return completion_tokens; }
        uint64_t last_cached_tokens() const override { return cached_tokens; }
    };

} // namespace ultra