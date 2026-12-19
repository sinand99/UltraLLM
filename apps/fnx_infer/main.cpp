#include "forward.h"
#include "tokenizer.h"
#include "log.h"
#include "../core/expert_arena.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>

using namespace fnx;

static const int32_t PROMPT_IDS[] = {
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13,
    5044, 1683, 15060, 1472, 279, 3274, 11, 9307, 1328, 30800, 11, 2814,
    47675, 25605, 11, 321, 60445, 55404, 11, 27224, 11, 321, 30246, 303,
    279, 1534, 4087, 13, 248046, 198, 248045, 846, 198, 5834, 248046, 198,
    248045, 74455, 198, 248068, 198
};

static int32_t argmax(const std::vector<float>& logits) {
    int32_t best = 0;
    float mx = logits[0];
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > mx) { mx = logits[i]; best = (int32_t)i; }
    }
    return best;
}

int main(int argc, char** argv) {
    Log::inst().open("infer");
    if (argc < 3) {
        printf("usage: fnx_infer <shard1> <shard2> [--tokens N] [--threads N] "
            "[--max-ctx N] [--compare \"text\"]\n");
        Log::inst().close();
        return 1;
    }

    int max_tokens = 32;
    int threads = fnx::default_cpu_threads();
    int64_t max_ctx = 4096;
    std::string expected;
    std::vector<std::string> paths;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--tokens") && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-ctx") && i + 1 < argc) max_ctx = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--compare") && i + 1 < argc) expected = argv[++i];
        else paths.push_back(argv[i]);
    }

    ModelSpec m;
    std::string err;
    if (!m.load(paths, err)) {
        LOGE("spec: %s", err.c_str());
        Log::inst().close();
        return 2;
    }

    // 512, NOT 2048. MEASURED 2026-12-13: the T-scaled workspaces cost
    // +719.4 MB at 2048 (gt_buf +132.1, moe_pin +211.8, FA2 +157.4,
    // rd_buf/HC-T +218.1), taken directly from the expert cache.
    // Shrinking the MoE cache is forbidden -- more hits is more speed.
    // Revisit after P9, by tiling those four buffers, not by shrinking cache.
    if (!fnx::gpu_reserve_all(m, 512, max_ctx, err)) {
        LOGE("gpu_reserve_all: %s", err.c_str()); Log::inst().close(); return 7;
    }
    fnx::ExpertArena arena;
    if (!arena.init((size_t)48 * 1024 * 1024 * 1024)) {
        printf("Warning: Failed to allocate 48GB host arena.\n");
    }
    else {
        std::string arena_err;
        if (!m.pin_experts(arena, arena_err)) {
            printf("Warning: pin_experts failed: %s\n", arena_err.c_str());
        }
        if (!m.finalize_arena(arena)) {
            LOGE("arena: shard view restore failed after registration");
            Log::inst().close(); return 6;
        }
    }

    Tokenizer tok;
    if (!tok.load_gguf_tokenizer(paths[0], err)) {
        LOGE("tokenizer: %s", err.c_str());
        Log::inst().close();
        return 3;
    }

    // Allocate inference context with state caches
    InferContext ictx;
    if (!ictx.allocate(m, max_ctx)) {
        LOGE("failed to allocate InferContext");
        Log::inst().close();
        return 4;
    }

    std::vector<int32_t> tokens(PROMPT_IDS, PROMPT_IDS + sizeof(PROMPT_IDS) / sizeof(PROMPT_IDS[0]));
    LOGI("prompt: %zu tokens", tokens.size());

    FwdConfig cfg;
    cfg.threads = threads;
    cfg.n_layers = -1;
    cfg.verbose = false;

    // === PREFILL ===
    LOGI("=== prefill (%zu tokens) ===", tokens.size());
    FwdOutput out;
    if (!forward_run(m, tokens, cfg, out, err, &ictx)) {
        LOGE("prefill failed: %s", err.c_str());
        Log::inst().close();
        return 5;
    }
    LOGI("prefill done, n_ctx=%lld", (long long)ictx.n_ctx);

    // === DECODE ===
    LOGI("=== generating up to %d tokens ===", max_tokens);
    for (int step = 0; step < max_tokens; ++step) {
        int32_t next_id = argmax(out.logits);
        tokens.push_back(next_id);

        std::string text = tok.decode(tokens);
        LOGI("step %d: id=%d  total=%zu  text='%s'",
            step, next_id, tokens.size(), text.c_str());

        if (next_id == tok.eos_id) {
            LOGI("generated EOS, stopping");
            break;
        }

        // Decode 1 token using cache
        std::vector<int32_t> single = { next_id };
        out.logits.clear();
        if (!forward_run(m, single, cfg, out, err, &ictx)) {
            LOGE("decode step %d failed: %s", step, err.c_str());
            Log::inst().close();
            return 6;
        }
    }

    std::string final_text = tok.decode(tokens);
    LOGI("=== final generated text ===");
    LOGI("%s", final_text.c_str());

    if (!expected.empty()) {
        LOGI("=== comparison ===");
        LOGI("expected: %s", expected.c_str());
        LOGI("got:      %s", final_text.c_str());
        size_t match_len = 0;
        for (size_t i = 0; i < expected.size() && i < final_text.size(); ++i) {
            if (expected[i] == final_text[i]) ++match_len;
            else break;
        }
        LOGI("prefix match: %zu / %zu chars (%.1f%%)",
            match_len, expected.size(), 100.0 * match_len / expected.size());
    }

    Log::inst().close();
    return 0;
}