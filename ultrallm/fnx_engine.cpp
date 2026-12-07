#include "fnx_engine.h"
#include "core/forward.h"
#include "core/log.h"
#include <algorithm>
#include <cstring>

namespace ultra {

    // Longest prefix of s that is complete UTF-8. decode() returns raw bytes,
    // so a codepoint split across tokens leaves a partial tail; handing that to
    // ordered_json::dump() throws and kills the stream.
    static size_t utf8_safe_len(const std::string& s) {
        size_t i = 0, good = 0;
        while (i < s.size()) {
            const unsigned char c = (unsigned char)s[i];
            size_t need;
            if (c < 0x80) need = 1;
            else if ((c & 0xE0) == 0xC0) need = 2;
            else if ((c & 0xF0) == 0xE0) need = 3;
            else if ((c & 0xF8) == 0xF0) need = 4;
            else { ++i; good = i; continue; }      // stray continuation byte
            if (i + need > s.size()) break;        // incomplete: hold back
            i += need; good = i;
        }
        return good;
    }

    bool FnxEngine::load(const std::string& s1, const std::string& s2,
        int max_ctx, int nthreads, std::string& err) {
        ctx_max = max_ctx; threads = nthreads;
        LOGI("engine: step 1 m.load  s1=%s  s2=%s", s1.c_str(), s2.c_str());
        if (!m.load({ s1, s2 }, err)) { LOGE("engine: m.load FAILED: %s", err.c_str()); return false; }
        LOGI("engine: step 2 validate");
        std::vector<std::string> probs, notes;
        if (!m.validate(probs, notes)) {
            err = "spec validate failed";
            for (const auto& p : probs) LOGE("spec: %s", p.c_str());
            return false;
        }
        LOGI("engine: step 3 arena.init");
        if (!arena.init((size_t)48 * 1024 * 1024 * 1024))
            LOGW("arena: 48 GiB unavailable, continuing without pinning");
        else {
            std::string aerr;
            if (!m.pin_experts(arena, aerr)) LOGW("pin_experts: %s", aerr.c_str());
            arena.finalize();
        }
        LOGI("engine: step 4 tokenizer");
        if (!tk.load_gguf_tokenizer(s1, err)) { LOGE("engine: tokenizer FAILED: %s", err.c_str()); return false; }
        LOGI("engine: step 5 context");

        // Same stop set as fnx_fwd: GGUF eos + <|endoftext|> + <|im_end|>.
        stop_ids.clear();
        if (m.hp.eos_id >= 0) stop_ids.push_back(m.hp.eos_id);
        for (const char* nm : { "<|endoftext|>", "<|im_end|>" }) {
            auto it = tk.token_to_id.find(nm);
            if (it != tk.token_to_id.end()) stop_ids.push_back(it->second);
        }
        std::sort(stop_ids.begin(), stop_ids.end());
        stop_ids.erase(std::unique(stop_ids.begin(), stop_ids.end()), stop_ids.end());

        ctx.reset(new fnx::InferContext());
        if (!ctx->allocate(m, ctx_max)) { err = "InferContext allocate failed"; return false; }
        cc.init((size_t)4096 * 1024 * 1024);
        LOGI("ultrallm engine: ctx=%d threads=%d stops=%zu", ctx_max, threads, stop_ids.size());
        return true;
    }

    bool FnxEngine::generate(const std::vector<int32_t>& prompt, int max_tokens,
        const TextSink& sink, std::string& err) {
        prompt_tokens = prompt.size(); completion_tokens = 0;
        if (prompt.empty()) { err = "empty prompt"; return false; }
        if ((int64_t)prompt.size() + max_tokens > ctx_max) {
            err = "prompt " + std::to_string(prompt.size()) + " + " +
                std::to_string(max_tokens) + " exceeds context " + std::to_string(ctx_max);
            return false;
        }
        fnx::FwdConfig cfg;
        cfg.gdn_tiled = false;      // VERIFIED strided; set explicitly, never rely on default
        cfg.threads = threads;
        cfg.verbose = false;
        cfg.need_logits = true;

        // P8a step 3: one context, reset per request. No prefix reuse yet --
        // ConvCache lands in step 4, which is what makes omp turns fast.
        // ---- prefix reuse ----
        // GDN is recurrent: n_ctx cannot be rewound. Reuse is valid ONLY when
        // the held token history is a PREFIX of the new prompt.
        auto cprefix = [&](const std::vector<int32_t>& held) {
            const size_t n = std::min(held.size(), prompt.size());
            size_t i = 0; while (i < n && held[i] == prompt[i]) ++i;
            return i;
            };
        auto key_of = [&]() {
            uint64_t h = 1469598103934665603ull;
            const size_t n = std::min<size_t>(64, prompt.size());
            for (size_t i = 0; i < n; ++i) { h ^= (uint32_t)prompt[i]; h *= 1099511628211ull; }
            return std::to_string(h);
            };
        const std::string key = key_of();
        const std::string pre = key + ":pre";
        bool resumed = false;
        if (live_key == key && ctx->n_ctx > 0 &&
            cprefix(ctx->tok_hist) == (size_t)ctx->n_ctx) resumed = true;
        if (!resumed && cc.has(key) && cc.get(key, *ctx)) {
            live_key = key;
            if (cprefix(ctx->tok_hist) == (size_t)ctx->n_ctx) resumed = true;
        }
        if (!resumed && cc.has(pre) && cc.get(pre, *ctx)) {
            live_key = pre;
            if (cprefix(ctx->tok_hist) == (size_t)ctx->n_ctx) resumed = true;
        }
        size_t skip = 0;
        if (resumed && (size_t)ctx->n_ctx < prompt.size()) {
            skip = (size_t)ctx->n_ctx;
        }
        else {
            ctx->reset();
            live_key.clear();
            skip = 0;
        }
        cached_tokens = skip;
        LOGI("ultrallm: prefix %s  held=%lld reuse=%zu fresh=%zu",
            resumed ? "HIT" : "MISS", (long long)ctx->n_ctx, skip, prompt.size() - skip);

        // Dump the exact prompt ids
        {
            FILE* f = nullptr;
            fopen_s(&f, "logs/last_prompt_ids.txt", "wb");
            if (f) {
                for (size_t i = 0; i < prompt.size(); ++i)
                    fprintf(f, "%d%s", prompt[i], i + 1 < prompt.size() ? "," : "");
                fclose(f);
            }
            std::string s;
            for (size_t i = 0; i < prompt.size(); ++i) {
                s += std::to_string(prompt[i]);
                if (i + 1 < prompt.size()) s += ",";
            }
            LOGI("ultrallm: prompt ids (%zu): %s", prompt.size(), s.c_str());
        }

        fnx::FwdOutput fo;
        const std::vector<int32_t> suffix(prompt.begin() + skip, prompt.end());
        if (!fnx::forward_run(m, suffix, cfg, fo, err, ctx.get())) return false;
        // Park at the prompt boundary: this is the resume point when the client
        // strips the reply's reasoning and diverges at the assistant header.
        cc.put(pre, *ctx, ctx_max);
        live_key = pre;

        std::vector<int32_t> gen;
        std::string emitted;
        size_t sent = 0;
        auto is_stop = [&](int32_t t) {
            return std::binary_search(stop_ids.begin(), stop_ids.end(), t);
        };

        for (int step = 0; step < max_tokens; ++step) {
            if (!fo.finished || fo.logits.empty()) { err = "no logits"; return false; }
            int32_t best = 0; float bv = fo.logits[0];
            for (size_t i = 1; i < fo.logits.size(); ++i)
                if (fo.logits[i] > bv) { bv = fo.logits[i]; best = (int32_t)i; }
            if (is_stop(best)) break;
            gen.push_back(best);
            ++completion_tokens;

            const std::string full = tk.decode(std::vector<int>(gen.begin(), gen.end()));
            const size_t safe = utf8_safe_len(full);
            if (safe > sent) {
                const std::string piece = full.substr(sent, safe - sent);
                sent = safe;
                if (!sink(piece)) return true;      // client aborted
            }
            std::vector<int32_t> one = { best };
            fo.logits.clear();
            if (!fnx::forward_run(m, one, cfg, fo, err, ctx.get())) return false;
        }
        // Flush any held-back tail (only reachable if generation ended mid-char).
        const std::string full = tk.decode(std::vector<int>(gen.begin(), gen.end()));
        if (full.size() > sent) sink(full.substr(sent));
        {
            std::string s;
            for (size_t i = 0; i < gen.size(); ++i) {
                s += std::to_string(gen[i]);
                if (i + 1 < gen.size()) s += ",";
            }
            LOGI("ultrallm: greedy ids (%zu): %s", gen.size(), s.c_str());
        }
        // Park at the generation end: append-only resume when the client sends
        // the reply back verbatim.
        cc.put(key, *ctx, ctx_max);
        live_key = key;
        LOGI("ultrallm: conv cache %zu held, %.2f MB, hits %llu misses %llu evict %llu",
            cc.count(), (double)cc.bytes() / 1e6,
            (unsigned long long)cc.hits, (unsigned long long)cc.misses,
            (unsigned long long)cc.evictions);
        return true;
    }

} // namespace ultra