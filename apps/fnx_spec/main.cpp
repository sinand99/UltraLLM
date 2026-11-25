#include "model_spec.h"
#include "log.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace fnx;

int main(int argc, char** argv) {
    Log::inst().open("spec");
    if (argc < 2) {
        printf("usage: fnx_spec <shard1.gguf> [shard2.gguf ...] [--rows]\n");
        Log::inst().close();
        return 1;
    }
    bool show_rows = false;
    std::vector<std::string> paths;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--rows") == 0) show_rows = true;
        else paths.push_back(argv[i]);
    }

    ModelSpec m;
    std::string err;
    if (!m.load(paths, err)) {
        LOGE("load failed: %s", err.c_str());
        Log::inst().close();
        return 2;
    }

    const ModelSpec::HP& h = m.hp;
    LOGI("=== hyperparameters ===");
    LOGI("  arch=%s  layers=%u  n_embd=%u  n_vocab=%u  ctx_train=%u",
         h.architecture.c_str(), h.n_layers, h.n_embd, h.n_vocab, h.n_ctx_train);
    LOGI("  heads=%u kv=%u head_dim=%u v_dim=%u  rope_dims=%u base=%.0f sections=[%d,%d,%d,%d]",
         h.n_head, h.n_head_kv, h.head_dim, h.v_head_dim, h.rope_dims, h.rope_base,
         h.rope_sections[0], h.rope_sections[1], h.rope_sections[2], h.rope_sections[3]);
    LOGI("  rms_eps=%.9g  full_attn_interval=%u", h.rms_eps, h.full_attn_interval);
    LOGI("  experts=%u used=%u ff_exp=%u ff_shexp=%u",
         h.n_expert, h.n_expert_used, h.n_ff_exp, h.n_ff_shexp);
    LOGI("  ssm: conv=%u state=%u groups=%u dt_rank=%u inner=%u",
         h.ssm_conv, h.ssm_state, h.ssm_groups, h.ssm_dt_rank, h.ssm_inner);
    LOGI("  indexer: heads=%u dim=%u top_k=%u", h.idx_heads, h.idx_head_dim, h.idx_top_k);
    LOGI("  hc: count=%u low_rank=%u -> width=%u", h.hc_count, h.hc_low_rank, h.hc_width());
    LOGI("  ple: ngram=%u heads_per_ngram=%u conv=%u embd=%u eos=%u img=%u",
         h.ple_ngram, h.ple_heads_per_ngram, h.ple_conv, h.n_embd_ple, h.ple_eos, h.ple_image_token);
    LOGI("  ple layers: %zu   table rows=%llu   heads=%zu",
         h.ple_layers.size(), (unsigned long long)h.ple_table_rows, h.ple_vocab.size());
    LOGI("  bos=%d eos=%d pad=%d add_bos=%d  file_type=%u qver=%u",
         h.bos_id, h.eos_id, h.pad_id, (int)h.add_bos, h.file_type, h.quant_version);

    LOGI("=== layer map ===");
    for (uint32_t L = 0; L < h.n_layers; ++L) {
        LOGI("  blk.%2u  %s%s", L,
             h.is_full_attn(L) ? "QSA" : "GDN",
             h.has_ple(L) ? " +PLE" : "");
    }

    LOGI("=== validation ===");
    std::vector<std::string> problems, notes;
    bool ok = m.validate(problems, notes);
    for (const auto& s : notes)    LOGI("  note: %s", s.c_str());
    for (const auto& s : problems) LOGE("  %s", s.c_str());
    LOGI("  %zu problems, %zu notes -> %s",
         problems.size(), notes.size(), ok ? "PASS" : "FAIL");

    if (show_rows) {
        LOGI("=== row addressing spot-checks ===");
        struct Probe { const char* name; int64_t i1; int64_t i2; };
        const Probe probes[] = {
            { "token_embd.weight",           248045, 0 },
            { "token_embd.weight",           8678,   0 },
            { "output.weight",               0,      0 },
            { "blk.0.attn_qkv.weight",       0,      0 },
            { "blk.0.attn_qkv.weight",       10239,  0 },
            { "blk.0.ffn_gate_exps.weight",  0,      0 },
            { "blk.0.ffn_gate_exps.weight",  639,    511 },
            { "blk.0.ffn_down_exps.weight",  2559,   511 },
            { "blk.3.attn_q.weight",         12287,  0 },
            { "blk.1.ple_key.weight",        10239,  0 },
            { "per_layer_token_embd.weight", 0,      0 },
            { "per_layer_token_embd.weight", 320001535, 0 },
        };
        for (const auto& p : probes) {
            const ModelSpec::Tensor* t = m.find(p.name);
            if (!t) { LOGW("  %s : MISSING", p.name); continue; }
            const uint8_t* r = m.row(*t, p.i1, p.i2);
            if (!r) { LOGW("  %s [%lld,%lld] : out of range", p.name,
                           (long long)p.i1, (long long)p.i2); continue; }
            uint64_t va = (uint64_t)(r - m.shards[(size_t)t->shard].base);
            LOGI("  %-32s %-8s ne=[%lld,%lld,%lld] row_bytes=%llu  [%lld,%lld] -> shard%d +0x%llx  first=%02x %02x %02x %02x",
                 p.name, spec_type_name(t->type),
                 (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2],
                 (unsigned long long)t->row_bytes,
                 (long long)p.i1, (long long)p.i2, t->shard,
                 (unsigned long long)va, r[0], r[1], r[2], r[3]);
        }
    }

    LOGI("=== totals ===");
    LOGI("  tensors=%zu  weights=%.2f GiB  mapped=%.2f GiB",
         m.tensors.size(),
         (double)m.total_weight_bytes() / (1024.0*1024.0*1024.0),
         (double)m.total_mapped_bytes() / (1024.0*1024.0*1024.0));

    int rc = ok ? 0 : 3;
    LOGI("exit code %d", rc);
    m.close();
    Log::inst().close();
    return rc;
}