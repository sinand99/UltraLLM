// windows.h defines min/max macros that break std::min. Must be defined before
// ANY include, since a core header may pull windows.h in first.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include "fnx_engine.h"
#include "core/forward.h"
#include "core/log.h"
#include "cuda/graph_step.cuh"
#include <algorithm>
#include <cstring>
#include <cmath>
#include <windows.h>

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

        LOGI("engine: step 2b gpu_reserve_all");
        // 512, NOT 2048. MEASURED 2026-12-13: the T-scaled workspaces cost
        // +719.4 MB at 2048 (gt_buf +132.1, moe_pin +211.8, FA2 +157.4,
        // rd_buf/HC-T +218.1), taken directly from the expert cache.
        // Shrinking the MoE cache is forbidden -- more hits is more speed.
        // Revisit after P9, by tiling those four buffers, not by shrinking cache.
        if (!fnx::gpu_reserve_all(m, 512, max_ctx, err)) {
            LOGE("engine: gpu_reserve_all FAILED: %s", err.c_str()); return false;
        }
        LOGI("engine: step 3 arena.init");
        if (!arena.init((size_t)48 * 1024 * 1024 * 1024))
            LOGW("arena: 48 GiB unavailable, continuing without pinning");
        else {
            std::string aerr;
            if (!m.pin_experts(arena, aerr)) LOGW("pin_experts: %s", aerr.c_str());
            if (!m.finalize_arena(arena)) {
                err = "arena: shard view restore failed after registration";
                LOGE("engine: %s", err.c_str()); return false;
            }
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
        if (!fnx::sha256_selftest()) { err = "sha256 selftest failed"; return false; }
        if (!fnx::crc32_selftest()) { err = "crc32 selftest failed"; return false; }
        if (!fnx::kv_q8_selftest()) { err = "kv_q8 selftest failed"; return false; }
        // P11-D first step (plan §2d): prove this box can capture, upload and
        // launch a graph with in-graph host-flag waits under WDDM before any
        // graph path depends on it. Not fatal while the eager path is the only
        // consumer; the line in the log is the gate. FNX_GRAPH_STEP=0 skips.
        fnx::cuda::graph_step_selftest();
        // P11-D D10.7: inline-recorded step-graph probe. Same gate as
        // fnx_fwd (everything fnx_fwd validates, the server must too).
        fnx::cuda::inline_step_graph_selftest();
        ctx->set_model_fp({ s1, s2 }, "IQ3_S");
        {   // Per-layer expert types: decides which layers can take the fused
            // staged kernels (sw_on: IQ3_XXS/IQ3_S/IQ4_XS) and which keep MMQ.
            int nf = 0, nm = 0;
            for (uint32_t L = 0; L < m.hp.n_layers; ++L) {
                const auto* tg = m.blk(L, "ffn_gate_exps.weight");
                const auto* td = m.blk(L, "ffn_down_exps.weight");
                if (!tg || !td) continue;
                const uint32_t g = tg->type, d = td->type;
                const bool staged = (g == 18 || g == 21 || g == 23);
                const bool dok = (d == 20 || d == 42);
                if (staged && dok) ++nf; else ++nm;
                note("expert L%02u gu=%u down=%u -> %s",
                    L, g, d, (staged && dok) ? "FUSED-staged" : "MMQ");
            }
            note("expert split: %d fused-staged, %d MMQ (sm_86, 48 SMs)", nf, nm);
        }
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
        // Key is a STORAGE LABEL, not an identity test. Hashing the first
        // min(64,n) tokens made it length-dependent: a 13-token prompt and a
        // 43-token prompt got different keys and every turn reset. Match by
        // CONTENT instead, longest park first.
        auto hash_all = [&]() {
            uint64_t h = 1469598103934665603ull;
            for (int32_t t : prompt) { h ^= (uint32_t)t; h *= 1099511628211ull; }
            return std::to_string(h);
            };
        const std::string key = hash_all();
        const std::string pre = key + ":pre";

        bool resumed = false;
        // 1. the live context, if its history is a strict prefix of the prompt
        if (ctx->n_ctx > 0 && (size_t)ctx->n_ctx < prompt.size() &&
            cprefix(ctx->tok_hist) == (size_t)ctx->n_ctx) resumed = true;
        // 2. otherwise scan parks, longest first
        if (!resumed) {
            std::vector<std::pair<int64_t, std::string>> cand;
            for (const auto& k : cc.keys()) {
                const int64_t n = cc.parked_n_ctx(k);
                if (n > 0 && (size_t)n < prompt.size()) cand.push_back({ n, k });
            }
            std::sort(cand.begin(), cand.end(),
                [](const std::pair<int64_t, std::string>& a,
                    const std::pair<int64_t, std::string>& b) { return a.first > b.first; });
            for (const auto& c : cand) {
                if (!cc.get(c.second, *ctx)) continue;
                live_key = c.second;
                if ((size_t)ctx->n_ctx < prompt.size() &&
                    cprefix(ctx->tok_hist) == (size_t)ctx->n_ctx) {
                    resumed = true; break;
                }
            }
        }
        // Exact-length match: the held state IS the whole prompt. Nothing to
        // prefill, so reuse the parked logits instead of re-running the model.
        std::string exact_key;
        if (!resumed) {
            if (ctx->n_ctx > 0 && (size_t)ctx->n_ctx == prompt.size() &&
                cprefix(ctx->tok_hist) == (size_t)ctx->n_ctx &&
                logits_map.count(live_key)) {
                exact_key = live_key; resumed = true;
            }
            else {
                for (const auto& k : cc.keys()) {
                    if (cc.parked_n_ctx(k) != (int64_t)prompt.size()) continue;
                    if (!logits_map.count(k)) continue;
                    if (!cc.get(k, *ctx)) continue;
                    live_key = k;
                    if (cprefix(ctx->tok_hist) == (size_t)ctx->n_ctx) {
                        exact_key = k; resumed = true; break;
                    }
                }
            }
        }
        size_t skip = 0;
        if (resumed) skip = (size_t)ctx->n_ctx;
        else { ctx->reset(); live_key.clear(); }
        cached_tokens = skip;
        note("prefix %s  held=%lld reuse=%zu fresh=%zu parks=%zu",
            resumed ? "HIT" : "MISS", (long long)ctx->n_ctx, skip,
            prompt.size() - skip, cc.count());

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
        if (!exact_key.empty()) {
            fo.logits = logits_map[exact_key];
            fo.finished = true;
            note("exact resume: %zu tokens, 0 prefilled", prompt.size());
        }
        else {
            const std::vector<int32_t> suffix(prompt.begin() + skip, prompt.end());
            if (!fnx::forward_run(m, suffix, cfg, fo, err, ctx.get())) return false;
        }

        // The cache fills whatever cap it is given. Derive the cap from LIVE
        // free RAM minus a reserve, so it can never drive the box into paging.
        // `need` is the bytes THIS turn's park requires. The cap must never
        // fall below bytes()+need: a zero cap makes every put fail, so no
        // park is ever stored and every request re-prefills the whole prompt.
        // The reserve still bounds growth; the floor only guarantees the
        // current conversation fits, with LRU evicting older parks to make room.
        auto fit_budget = [&](size_t need) {
            MEMORYSTATUSEX ms; ms.dwLength = sizeof ms;
            uint64_t avail = 0;
            if (GlobalMemoryStatusEx(&ms)) avail = (uint64_t)ms.ullAvailPhys;
            const uint64_t reserve = 3ull << 30;          // 3 GiB headroom
            const uint64_t room = avail > reserve ? avail - reserve : 0;
            uint64_t cap = (uint64_t)cc.bytes() + room;
            const uint64_t floor_ = (uint64_t)cc.bytes() + (uint64_t)need;
            if (cap < floor_) cap = floor_;
            cc.set_budget((size_t)std::min<uint64_t>(cap, (uint64_t)4096 << 20));
            };
        fit_budget(ctx->park_bytes_for((int64_t)prompt.size()));
        if (!cc.put(pre, *ctx, (int64_t)prompt.size()))
            note("park PRE refused for n_ctx=%lld -- prefix reuse will miss",
                (long long)ctx->n_ctx);
        live_key = pre;
        if (exact_key.empty()) logits_map[pre] = fo.logits;
        // Drop logits whose park was evicted, so the map cannot grow unbounded.
        for (auto it = logits_map.begin(); it != logits_map.end(); ) {
            if (cc.has(it->first)) ++it;
            else it = logits_map.erase(it);
        }

        std::vector<int32_t> gen;
        gen_ids.clear();
        std::string emitted;
        size_t sent = 0;
        const std::string TCLOSE = std::string("</") + "think>";
        bool think_closed = !thinking_on;
        int  think_tokens = 0;
        forced_closes = 0;
        auto is_stop = [&](int32_t t) {
            return std::binary_search(stop_ids.begin(), stop_ids.end(), t);
        };

        hit_length = false;
        client_gone = false;
        // Client gone: restore the prompt-boundary park
        // appends instead of re-prefilling. The post-generation park is NOT
        // written on this path, so no partial output is ever parked.
        auto abort_now = [&]() {
            if (cc.has(pre) && cc.get(pre, *ctx)) {
                live_key = pre;
                note("abort: rolled back to n_ctx=%lld", (long long)ctx->n_ctx);
            }
            else {
                ctx->reset();
                live_key.clear();
                note("abort: no pre-park, context reset");
            }
            return true;
            };
        int step = 0;
        for (; step < max_tokens; ++step) {
            if (!fo.finished || fo.logits.empty()) { err = "no logits"; return false; }
            // A NaN logits[0] makes every '>' false, so argmax silently returns
            // token 0 ('!'). Detect it rather than stream garbage.
            {
                size_t nbad = 0; float mx = -INFINITY, mn = INFINITY;
                for (float v : fo.logits) {
                    if (!std::isfinite(v)) { ++nbad; continue; }
                    if (v > mx) mx = v;
                    if (v < mn) mn = v;
                }
                if (step < 3 || nbad)
                    LOGI("ultrallm: step %d logits n=%zu nonfinite=%zu min=%.6g max=%.6g",
                        step, fo.logits.size(), nbad, (double)mn, (double)mx);
                if (nbad) {
                    err = "non-finite logits: " + std::to_string(nbad) + " of "
                        + std::to_string(fo.logits.size()) + " at step " + std::to_string(step);
                    LOGE("ultrallm: %s", err.c_str());
                    return false;
                }
                if (mx == mn) {
                    err = "degenerate logits: all equal (" + std::to_string((double)mx)
                        + ") at step " + std::to_string(step);
                    LOGE("ultrallm: %s", err.c_str());
                    return false;
                }
            }
            // P10-T4: device argmax when available; host scan is the fallback.
            int32_t best = fo.top1;
            if (best < 0) {
                best = 0; float bv = fo.logits[0];
                for (size_t i = 1; i < fo.logits.size(); ++i)
                    if (fo.logits[i] > bv) { bv = fo.logits[i]; best = (int32_t)i; }
            }
            if (is_stop(best)) break;
            gen.push_back(best);
            gen_ids.push_back(best);
            ++completion_tokens;

            const std::string full = tk.decode(std::vector<int>(gen.begin(), gen.end()));
            const size_t safe = utf8_safe_len(full);
            if (safe > sent) {
                const std::string piece = full.substr(sent, safe - sent);
                sent = safe;
                if (!sink(piece)) { if (client_gone) return abort_now(); break; }
            }
            // Thinking budget: when spent, force the think block closed by
            // injecting its closing tokens, then continue into content. The
            // injected text goes to the sink so the splitter switches too.
            if (thinking_budget > 0 && thinking_on && !think_closed) {
                if (full.find(TCLOSE) != std::string::npos) think_closed = true;
                else if (++think_tokens >= thinking_budget) {
                    const std::string forced = "\n" + TCLOSE + "\n\n";
                    const std::vector<int> fi = tk.encode(forced);
                    const std::vector<int32_t> inj(fi.begin(), fi.end());
                    if (!inj.empty()) {
                        for (int32_t t : inj) { gen.push_back(t); gen_ids.push_back(t); ++completion_tokens; }
                        if (!sink(forced)) { if (client_gone) return abort_now(); break; }
                        sent = tk.decode(std::vector<int>(gen.begin(), gen.end())).size();
                        think_closed = true;
                        ++forced_closes;
                        note("thinking budget %d spent, forced close (%zu tokens injected)",
                            thinking_budget, inj.size());
                        fo.logits.clear();
                        if (!fnx::forward_run(m, inj, cfg, fo, err, ctx.get())) return false;
                        continue;
                    }
                    think_closed = true;
                }
            }
            std::vector<int32_t> one = { best };
            fo.logits.clear();
            if (!fnx::forward_run(m, one, cfg, fo, err, ctx.get())) return false;
        }
        hit_length = (step >= max_tokens);
        // Flush any held-back tail (only reachable if generation ended mid-char).
        const std::string full = tk.decode(std::vector<int>(gen.begin(), gen.end()));
        if (full.size() > sent) {
            if (!sink(full.substr(sent)) && client_gone) return abort_now();
        }
        {
            std::string s;
            for (size_t i = 0; i < gen.size(); ++i) {
                s += std::to_string(gen[i]);
                if (i + 1 < gen.size()) s += ",";
            }
            note("greedy ids (%zu): %s", gen.size(), s.c_str());
        }

        fit_budget(ctx->park_bytes_for((int64_t)(prompt.size() + gen.size())));
        if (!cc.put(key, *ctx, (int64_t)(prompt.size() + gen.size())))
            note("park POST refused for n_ctx=%lld", (long long)ctx->n_ctx);
        live_key = key;
        LOGI("ultrallm: conv cache %zu held, %.2f MB, hits %llu misses %llu evict %llu",
            cc.count(), (double)cc.bytes() / 1e6,
            (unsigned long long)cc.hits, (unsigned long long)cc.misses,
            (unsigned long long)cc.evictions);
        return true;
    }

} // namespace ultra