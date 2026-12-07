#pragma once
#include <string>
#include <vector>
#include <functional>
#include <cstdint>

namespace ultra {

    // Sink returns false to abort (client disconnect).
    using TextSink = std::function<bool(const std::string&)>;
    using DiagFn = std::function<void(const std::string&)>;

    struct Engine {
        virtual ~Engine() = default;
        virtual std::string model_id() const = 0;
        virtual int context_window() const = 0;
        virtual std::vector<int32_t> encode(const std::string& text) const = 0;
        virtual uint64_t last_prompt_tokens() const = 0;
        virtual uint64_t last_completion_tokens() const = 0;
        virtual uint64_t last_cached_tokens() const = 0;
        virtual void set_stop_strings(const std::vector<std::string>&) = 0;
        // 0 = unlimited. thinking_on tells the engine whether the prompt opened
        // a think block, so it does not force a close on a thinking-off turn.
        virtual void set_thinking(bool on, int budget) = 0;
        virtual void set_diag(DiagFn) = 0;
        virtual bool last_hit_length() const = 0;
        // Only a real disconnect may roll back. A stop string also returns
        // false from the sink, and rolling back a completed turn would be wrong.
        virtual void mark_client_gone() = 0;
        virtual std::vector<int32_t> last_gen_ids() const = 0;
        virtual bool generate(const std::vector<int32_t>& prompt, int max_tokens,
            const TextSink& sink, std::string& err) = 0;
    };

    // P8a step 2: canned output through the real splitter. Replaced by a
    // forward_run-backed implementation once the wire format is verified.
    struct StubEngine : Engine {
        std::string id = "ultrallm-qwen3.8-flash-next";
        int ctx = 4096;
        std::string model_id() const override { return id; }
        int context_window() const override { return ctx; }
        std::vector<int32_t> encode(const std::string&) const override { return { 1, 2, 3 }; }
        uint64_t last_prompt_tokens() const override { return 0; }
        uint64_t last_completion_tokens() const override { return 0; }
        uint64_t last_cached_tokens() const override { return 0; }
        void set_stop_strings(const std::vector<std::string>&) override {}
        void set_thinking(bool, int) override {}
        void set_diag(DiagFn) override {}
        bool last_hit_length() const override { return false; }
        void mark_client_gone() override {}
        std::vector<int32_t> last_gen_ids() const override { return {}; }
        bool generate(const std::vector<int32_t>& prompt, int max_tokens,
            const TextSink& sink, std::string& err) override {
            (void)prompt; (void)max_tokens; (void)err;
            // Deliberately split across pieces so the hold-back buffer is tested.
            const char* parts[] = {
                "The user asks ", "for 2+2. That is ", "4.\n</th", "ink>\n\n2", "+2 = 4."
            };
            for (const char* p : parts) if (!sink(p)) return true;
            return true;
        }
    };

} // namespace ultra